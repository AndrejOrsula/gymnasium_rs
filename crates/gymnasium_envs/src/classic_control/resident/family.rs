//! The resident family lifecycle, written once over a per-environment kernel description.
//!
//! [`ResidentFamily`] is what one resident environment supplies: its lane layout (state width,
//! counter slots, action domain, constructor preflight extents), its `#[cube(launch)]` entry points
//! (the autoreset step, the observation or render pass, and the optional boundary classification)
//! and its published provider-boundary labels. Everything else is generic here: construction, the
//! parameter setters, the all-lanes reset launch, the step launch and its end-flag boundary, the
//! observation/render output leases, the checked/unchecked step doors and the per-lane scene
//! decode.
//!
//! Every kernel argument a family launch binds goes through [`bind`], a thin wrapper over the
//! resident area's one checked raw-handle binder (`kernel_array`), so the family launch path holds
//! no `unsafe` block of its own: the binder checks each element extent against the byte extent
//! the handle itself records.
//!
//! Nothing here is public. Every public method stays on its concrete type, inherent or in a
//! public trait impl, as a one-line delegate: the public traits gain no supertrait, and each
//! type keeps its own inherent `pub unsafe fn step_device_unchecked` because its safety contract
//! names that family's exact action domain (see the parent module's doc).

use cubecl::prelude::*;
use cubecl::server::Handle;
use gymnasium_core::{
    CubeClBackend, CubeClBuffer, DeviceDType, EnvParams, EnvironmentOperation, GymnasiumError,
    GymnasiumResult, Scene,
};

#[cfg(test)]
use super::ResidentFailureStage;
use super::{
    ActionValidationSpec, DeviceStep, ResidentCore, catch_provider_panic, check_resident_params,
    kernel_array, launch_dims, read_device_values, resident_lease,
    validate_device_continuous_action_buffer, validate_device_continuous_action_buffer_async,
    validate_device_discrete_action_buffer, validate_device_discrete_action_buffer_async,
    validate_f32_buffer, validate_host_discrete_action_row,
};

/// Units per cube for every resident family launch; bounds the CubeCL thread count. CartPole's
/// host-state physics backends share the value through their own `CARTPOLE_CUBE_BLOCK`.
pub(in crate::classic_control) const RESIDENT_CUBE_BLOCK: u32 = 64;

/// Every array a resident family kernel binds holds 4-byte `f32` or `u32` values.
const _: () = assert!(size_of::<f32>() == size_of::<u32>());

/// The safe `launch` entry point `#[cube(launch)]` generates for a resident autoreset step kernel
/// `(in_state, in_action, seed, counters, params, out_state, out_terminated, out_reward)`; see
/// `StepBuffers` for the buffer protocol and its binding budget.
pub(in crate::classic_control) type StepKernel<R> = fn(
    &ComputeClient<R>,
    CubeCount,
    CubeDim,
    ArrayArg<R>,
    ArrayArg<R>,
    u32,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
);

/// The `launch` entry point of a `(state, out)` observation pack kernel.
pub(in crate::classic_control) type PackKernel<R> =
    fn(&ComputeClient<R>, CubeCount, CubeDim, ArrayArg<R>, ArrayArg<R>);

/// A `(state, params, out)` output launch over `num_envs` lanes that dimensions its own grid
/// (a render whose unit shape depends on the provider).
pub(in crate::classic_control) type ParamOutputLaunch<R> =
    fn(&ComputeClient<R>, usize, ArrayArg<R>, ArrayArg<R>, ArrayArg<R>);

/// The `launch` entry point of a boundary classification kernel that reads the lane parameters:
/// `(state, done, counters, params, out_terminated, out_truncated, out_obs)`.
pub(in crate::classic_control) type ParamClassifyKernel<R> = fn(
    &ComputeClient<R>,
    CubeCount,
    CubeDim,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
);

/// The `launch` entry point of a boundary classification kernel without parameters:
/// `(state, done, counters, out_terminated, out_truncated, out_obs)`.
pub(in crate::classic_control) type ClassifyKernel<R> = fn(
    &ComputeClient<R>,
    CubeCount,
    CubeDim,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
    ArrayArg<R>,
);

/// A fresh `[N, row..]` `f32` output a family derives from its resident state: a state-vector
/// observation pack or a pixel render.
pub(in crate::classic_control) struct OutputPass<R: Runtime> {
    /// Provider-boundary label of the allocation and launch, part of the published error text.
    pub label: &'static str,
    /// Per-lane output shape: `[OBS_DIM]` for a state-vector observation, `[C, H, W]` for pixels.
    pub row: &'static [usize],
    /// The kernel launch that writes the output.
    pub launch: OutputLaunch<R>,
}

/// How an [`OutputPass`] launches its kernel.
pub(in crate::classic_control) enum OutputLaunch<R: Runtime> {
    /// A `(state, out)` pack over `units_per_lane · N` units: 1 when a unit packs one lane's row,
    /// the row width when a unit copies one element.
    Pack {
        kernel: PackKernel<R>,
        units_per_lane: usize,
    },
    /// A `(state, params, out)` launch that dimensions its own grid.
    WithParams(ParamOutputLaunch<R>),
}

/// How a family's kernel `done` flag becomes the transition's end flags.
pub(in crate::classic_control) enum Boundary<R: Runtime> {
    /// `done` is a terminal state: published as `terminated`, with `truncated` all zero.
    Terminal,
    /// The family never terminates; `done` is its step-cap TimeLimit, published as `truncated`
    /// with `terminated` all zero.
    TimeLimit,
    /// A second launch after every step (including the reset launch) splits `done` into
    /// `terminated` and `truncated` and packs the observation, so the step door attaches no
    /// separate observation pass.
    Classified {
        /// Provider-boundary label of the classification launch.
        label: &'static str,
        /// The classification kernel.
        kernel: Classifier<R>,
    },
}

/// A boundary classification kernel, by whether it reads the lane parameters.
pub(in crate::classic_control) enum Classifier<R: Runtime> {
    WithParams(ParamClassifyKernel<R>),
    WithoutParams(ClassifyKernel<R>),
}

/// What one resident family supplies to the shared lifecycle.
///
/// Implemented by the seven resident families next to their kernels, once per CubeCL runtime. The
/// label constants carry the family's provider-boundary labels verbatim, because they are part of
/// the published error text.
pub(in crate::classic_control) trait ResidentFamily {
    /// The CubeCL runtime the family's kernels run on.
    type Runtime: CubeClBackend;
    /// The parameter set the family's kernels read, one row per lane.
    type Params: EnvParams;
    /// Per-lane packed state width: the resident state is `[N, STATE_DIM]` `f32`, lane-major.
    const STATE_DIM: usize;
    /// Per-lane `u32` counter slots: 1 (episode only) or 2 (plus the family's second counter).
    const COUNTER_SLOTS: usize;
    /// The action domain the checked doors validate and the reset launch zero-fills.
    const ACTION: ActionValidationSpec;
    /// Per-lane `f32` output widths the constructor admits, in order, before the runtime is
    /// acquired, each with its published preflight label.
    const OUTPUT_EXTENTS: &'static [(usize, &'static str)];
    /// The autoreset step kernel.
    const STEP: StepKernel<Self::Runtime>;
    /// How the step's `done` flag becomes the transition's end flags.
    const BOUNDARY: Boundary<Self::Runtime>;
    /// The family's observation: attached to each step-door transition (unless
    /// [`Boundary::Classified`] packs it already) and leased by the observation/render door.
    const OBSERVATION: OutputPass<Self::Runtime>;
    /// Provider-boundary label of the all-lanes reset launch.
    const RESET_LABEL: &'static str;
    /// Provider-boundary label of the unchecked step launch.
    const UNCHECKED_STEP_LABEL: &'static str;
    /// Provider-boundary label of the test-only post-commit failure hook.
    #[cfg(test)]
    const POST_COMMIT_LABEL: &'static str;

    /// Wrap freshly built shared resident plumbing.
    fn from_core(core: ResidentCore<Self::Runtime>) -> Self;

    /// The shared resident plumbing this family embeds.
    fn core(&self) -> &ResidentCore<Self::Runtime>;

    /// Mutable access to the shared resident plumbing.
    fn core_mut(&mut self) -> &mut ResidentCore<Self::Runtime>;
}

/// The checked continuous action spec of a family whose per-dimension bound slices hold
/// `act_dim` finite, ordered (`low <= high`) values each; evaluated in a constant, so a
/// disagreeing layout or an invalid bound fails to compile.
pub(in crate::classic_control) const fn continuous_action(
    act_dim: usize,
    low: &'static [f32],
    high: &'static [f32],
) -> ActionValidationSpec {
    assert!(act_dim > 0 && low.len() == act_dim && high.len() == act_dim);
    let mut dimension = 0;
    while dimension < act_dim {
        let (lower, upper) = (low[dimension], high[dimension]);
        assert!(lower.is_finite() && upper.is_finite() && lower <= upper);
        dimension += 1;
    }
    ActionValidationSpec::Continuous { low, high }
}

/// Bind the first `elements` values of `handle` as one resident family kernel array.
///
/// Every family array holds 4-byte `f32` or `u32` values, so one width covers them all; the
/// extent check and the one `unsafe` conversion live in `kernel_array`.
///
/// # Panics
///
/// Panics if `elements` 4-byte values do not fit in `handle`'s in-use bytes. Every caller runs
/// inside a `catch_provider_panic` boundary, which turns the panic into a gating provider failure.
fn bind<R: Runtime>(handle: Handle, elements: usize) -> ArrayArg<R> {
    kernel_array::<f32, R>(handle, elements)
}

/// `[num_envs, row..]`.
fn lane_shape(num_envs: usize, row: &[usize]) -> Vec<usize> {
    let mut shape = Vec::with_capacity(1 + row.len());
    shape.push(num_envs);
    shape.extend_from_slice(row);
    shape
}

/// Build a family for `num_envs` lanes with every lane at `params`: the parameter-domain check,
/// the family's output-extent preflight in order, then the shared state, counters, parameters and
/// action-validation scratch.
pub(in crate::classic_control) fn try_new_with_params_on<F: ResidentFamily>(
    num_envs: usize,
    seed: u64,
    params: &F::Params,
    device: <F::Runtime as Runtime>::Device,
) -> GymnasiumResult<F> {
    check_resident_params(params)?;
    for &(width, label) in F::OUTPUT_EXTENTS {
        validate_f32_buffer(num_envs, width, label)?;
    }
    let core = ResidentCore::try_new_on(
        num_envs,
        F::STATE_DIM,
        F::COUNTER_SLOTS,
        &params.to_f32_values(),
        seed,
        device,
        F::ACTION,
    )?;
    Ok(F::from_core(core))
}

/// Give every lane the same parameters, taking effect on the next launch.
pub(in crate::classic_control) fn set_params<F: ResidentFamily>(
    env: &mut F,
    params: F::Params,
) -> GymnasiumResult<()> {
    check_resident_params(&params)?;
    env.core_mut().set_all_params(&params.to_f32_values())
}

/// Give one lane its own parameters, leaving every other lane untouched.
pub(in crate::classic_control) fn set_lane_params<F: ResidentFamily>(
    env: &mut F,
    lane: usize,
    params: F::Params,
) -> GymnasiumResult<()> {
    check_resident_params(&params)?;
    env.core_mut()
        .set_lane_params(lane, &params.to_f32_values())
}

/// Change selected lanes with one replacement parameter upload. Unlike the single-row setters,
/// the batch door gates on provider health before validating any candidate.
pub(in crate::classic_control) fn set_lanes_params<F: ResidentFamily>(
    env: &mut F,
    updates: &[(usize, F::Params)],
) -> GymnasiumResult<()> {
    env.core().ensure_ready(EnvironmentOperation::SetParams)?;
    let rows = updates
        .iter()
        .map(|(lane, params)| {
            check_resident_params(params)?;
            Ok((*lane, params.to_f32_values()))
        })
        .collect::<GymnasiumResult<Vec<_>>>()?;
    env.core_mut().set_lanes_params(&rows)
}

/// Launch one on-device autoreset step from an already-on-device action handle, commit the
/// resident state, and return the transition with the family's end flags.
///
/// The shared plumbing (output allocation, grid, state commit, `DeviceStep` assembly) lives in
/// [`ResidentCore::step`]; this binds the family's step kernel to its buffers at the extents the
/// core and the action layout define. A [`Boundary::Classified`] family's classification launch
/// follows here, so it also runs on the reset launch.
fn launch_step<F: ResidentFamily>(
    env: &mut F,
    action: Handle,
) -> GymnasiumResult<DeviceStep<F::Runtime>> {
    let num_envs = env.core().num_envs;
    let action_len = num_envs * F::ACTION.lane_width();
    let step = env
        .core_mut()
        .step(RESIDENT_CUBE_BLOCK, |client, cubes, dim, buffers| {
            (F::STEP)(
                client,
                cubes,
                dim,
                bind(buffers.in_state.clone(), buffers.state_len),
                bind(action, action_len),
                buffers.seed,
                bind(buffers.counters.clone(), buffers.counter_len),
                bind(buffers.params.clone(), buffers.params_len),
                bind(buffers.out_state.clone(), buffers.state_len),
                bind(buffers.out_terminated.clone(), num_envs),
                bind(buffers.out_reward.clone(), num_envs),
            );
        })?;
    #[cfg(test)]
    let step = env
        .core_mut()
        .finish_family_step(step, F::POST_COMMIT_LABEL)?;
    match F::BOUNDARY {
        Boundary::Terminal => Ok(step),
        Boundary::TimeLimit => {
            let truncated = step.terminated.clone();
            Ok(step.with_end_flags(env.core().zero_flags(), truncated))
        }
        Boundary::Classified { label, kernel } => {
            let shape = lane_shape(num_envs, F::OBSERVATION.row);
            let observation_len = shape.iter().product();
            let (step, observation) =
                classify(env.core_mut(), step, label, &kernel, observation_len)?;
            Ok(step.with_observation(observation, shape, DeviceDType::F32))
        }
    }
}

/// Split a committed step's `done` flags into `terminated`/`truncated` and pack the
/// `observation_len`-value observation in one launch. The state is already committed, so a
/// failure here poisons the environment.
fn classify<R: CubeClBackend>(
    core: &mut ResidentCore<R>,
    step: DeviceStep<R>,
    label: &str,
    kernel: &Classifier<R>,
    observation_len: usize,
) -> GymnasiumResult<(DeviceStep<R>, Handle)> {
    let num_envs = core.num_envs;
    let finished = catch_provider_panic(label, || {
        let client = core.client();
        let out_terminated = client.empty(num_envs * size_of::<u32>());
        let out_truncated = client.empty(num_envs * size_of::<u32>());
        let out_obs = client.empty(observation_len * size_of::<f32>());
        let (cubes, dim) = launch_dims(&client, num_envs as u32, RESIDENT_CUBE_BLOCK);
        let state = bind(core.state.clone(), core.state_len());
        let done = bind(step.terminated.clone(), num_envs);
        // The lane counters lead the buffer; the autoreset flags after them are not read here.
        let counters = bind(core.counters.clone(), core.lane_counters_len());
        let terminated = bind(out_terminated.clone(), num_envs);
        let truncated = bind(out_truncated.clone(), num_envs);
        let observation = bind(out_obs.clone(), observation_len);
        match kernel {
            Classifier::WithParams(launch) => launch(
                &client,
                cubes,
                dim,
                state,
                done,
                counters,
                bind(core.params.clone(), core.params_len()),
                terminated,
                truncated,
                observation,
            ),
            Classifier::WithoutParams(launch) => launch(
                &client,
                cubes,
                dim,
                state,
                done,
                counters,
                terminated,
                truncated,
                observation,
            ),
        }
        #[cfg(test)]
        assert!(
            !core.take_failure_if(ResidentFailureStage::ClassificationPanic),
            "resident classification failure injection"
        );
        Ok((out_terminated, out_truncated, out_obs))
    });
    let (terminated, truncated, observation) =
        finished.map_err(|source| core.poisoned_failure(EnvironmentOperation::Step, source))?;
    Ok((step.with_end_flags(terminated, truncated), observation))
}

/// Reset every lane on-device with one all-lanes-done autoreset launch and no host read. The
/// launch's transition handles are dropped; a caller reads the fresh state later through a lease.
pub(in crate::classic_control) fn try_reset_device<F: ResidentFamily>(
    env: &mut F,
) -> GymnasiumResult<()> {
    env.core_mut().reset_flags()?;
    let result = catch_provider_panic(F::RESET_LABEL, || {
        let client = env.core().client();
        let num_envs = env.core().num_envs;
        // The autoreset ignores a done lane's action, but the kernel still binds the buffer at
        // its exact action extent and dtype.
        let reset_actions = match F::ACTION {
            ActionValidationSpec::Discrete { .. } => {
                client.create_from_slice(u32::as_bytes(&vec![0u32; num_envs]))
            }
            ActionValidationSpec::Continuous { low, .. } => {
                client.create_from_slice(f32::as_bytes(&vec![0.0f32; num_envs * low.len()]))
            }
        };
        launch_step(env, reset_actions)
    });
    result
        .map(drop)
        .map_err(|source| env.core_mut().reset_failure(source))
}

/// One step driven by a host `[N]` discrete action row, for a family's host-row doors: the row is
/// validated against `n_actions`, uploaded and stepped inside one provider boundary, with no
/// observation attached (the caller reads the committed state).
pub(in crate::classic_control) fn launch_host_step<F: ResidentFamily>(
    env: &mut F,
    actions: &[u32],
    n_actions: usize,
    name: &str,
    label: &str,
) -> GymnasiumResult<DeviceStep<F::Runtime>> {
    validate_host_discrete_action_row(actions, env.core().num_envs, n_actions, name)?;
    let result = catch_provider_panic(label, || {
        let client = env.core().client();
        let action = client.create_from_slice(u32::as_bytes(actions));
        launch_step(env, action)
    });
    env.core_mut()
        .provider_result(EnvironmentOperation::Step, result)
}

/// Allocate and write a fresh `[N, pass.row..]` `f32` output from the current resident state,
/// independent of it, so reading the output never blocks a later step.
pub(in crate::classic_control) fn output_handle<F: ResidentFamily>(
    env: &F,
    pass: &OutputPass<F::Runtime>,
) -> GymnasiumResult<Handle> {
    let core = env.core();
    catch_provider_panic(pass.label, || {
        let client = core.client();
        let num_envs = core.num_envs;
        let elements = num_envs * pass.row.iter().product::<usize>();
        let out = client.empty(elements * size_of::<f32>());
        let state = bind(core.state.clone(), core.state_len());
        match pass.launch {
            OutputLaunch::Pack {
                kernel,
                units_per_lane,
            } => {
                let units = num_envs * units_per_lane;
                let (cubes, dim) = launch_dims(&client, units as u32, RESIDENT_CUBE_BLOCK);
                kernel(&client, cubes, dim, state, bind(out.clone(), elements));
            }
            OutputLaunch::WithParams(launch) => launch(
                &client,
                num_envs,
                state,
                bind(core.params.clone(), core.params_len()),
                bind(out.clone(), elements),
            ),
        }
        Ok(out)
    })
}

/// The typed `[N, pass.row..]` `f32` lease over a fresh [`output_handle`], gated as a render.
pub(in crate::classic_control) fn output_lease<F: ResidentFamily>(
    env: &F,
    pass: &OutputPass<F::Runtime>,
) -> GymnasiumResult<CubeClBuffer<F::Runtime>> {
    let core = env.core();
    core.ensure_ready(EnvironmentOperation::Render)?;
    let handle = output_handle(env, pass).map_err(|source| {
        ResidentCore::<F::Runtime>::unchanged_failure(EnvironmentOperation::Render, source)
    })?;
    // SAFETY: `output_handle` allocated `handle` from `core.client()`, whose selector is
    // `core.device()`, the device the lease records (see `resident_lease`).
    unsafe {
        resident_lease(
            handle,
            lane_shape(core.num_envs, pass.row),
            DeviceDType::F32,
            core.device(),
        )
    }
}

/// The typed lease over the family's [`ResidentFamily::OBSERVATION`].
pub(in crate::classic_control) fn observation_lease<F: ResidentFamily>(
    env: &F,
) -> GymnasiumResult<CubeClBuffer<F::Runtime>> {
    output_lease(env, &F::OBSERVATION)
}

/// One checked resident step: gate on provider health, validate the lease's metadata and values
/// with a synchronous flag readback, then run the unchecked step on the validator's fresh copy.
pub(in crate::classic_control) fn step_device<F: ResidentFamily>(
    env: &mut F,
    action: CubeClBuffer<F::Runtime>,
) -> GymnasiumResult<DeviceStep<F::Runtime>> {
    let core = env.core();
    core.ensure_ready(EnvironmentOperation::Step)?;
    let validated = match F::ACTION {
        ActionValidationSpec::Discrete { .. } => validate_device_discrete_action_buffer(
            &action,
            &[core.num_envs],
            core.device(),
            core.action_validation(),
        ),
        ActionValidationSpec::Continuous { low, .. } => validate_device_continuous_action_buffer(
            &action,
            &[core.num_envs, low.len()],
            core.device(),
            core.action_validation(),
        ),
    }
    .map_err(|source| env.core_mut().validation_failure(source))?;
    // SAFETY: the checked validator established all action metadata and values, and returned a
    // fresh copy of them, so a later write to the caller's buffer cannot reach the step.
    unsafe { step_device_unchecked(env, validated) }
}

/// [`step_device`] with the validation readback awaited instead of blocking.
pub(in crate::classic_control) async fn step_device_async<F: ResidentFamily>(
    env: &mut F,
    action: CubeClBuffer<F::Runtime>,
) -> GymnasiumResult<DeviceStep<F::Runtime>> {
    let core = env.core();
    core.ensure_ready(EnvironmentOperation::Step)?;
    let validated = match F::ACTION {
        ActionValidationSpec::Discrete { .. } => {
            validate_device_discrete_action_buffer_async(
                &action,
                &[core.num_envs],
                core.device(),
                core.action_validation(),
            )
            .await
        }
        ActionValidationSpec::Continuous { low, .. } => {
            validate_device_continuous_action_buffer_async(
                &action,
                &[core.num_envs, low.len()],
                core.device(),
                core.action_validation(),
            )
            .await
        }
    }
    .map_err(|source| env.core_mut().validation_failure(source))?;
    // SAFETY: the checked validator established all action metadata and values, and returned a
    // fresh copy of them, so a later write to the caller's buffer cannot reach the step.
    unsafe { step_device_unchecked(env, validated) }
}

/// One checked step driven by a host `[N]` discrete action row.
///
/// The body of the inherent `step_host_actions` door on the discrete state-space families
/// (MountainCar, Acrobot), whose public trait has no host-action method: the same shape
/// refusals and panic-contained upload as `ResidentPixelEnv::step_host_actions`, then the
/// checked device door, which refuses an out-of-range action before any state change.
pub(in crate::classic_control) fn step_host_discrete_actions<F: ResidentFamily>(
    env: &mut F,
    actions: &[u32],
) -> GymnasiumResult<DeviceStep<F::Runtime>> {
    let num_envs = env.core().num_envs;
    super::runtime::validate_host_shape(&[num_envs], DeviceDType::U32, "host action")?;
    if actions.len() != num_envs {
        return Err(GymnasiumError::ValueError(format!(
            "a resident host action row must hold {num_envs} actions, got {}",
            actions.len()
        )));
    }
    let lease = super::upload_action_lease(
        actions,
        vec![actions.len()],
        DeviceDType::U32,
        env.core().device(),
    )?;
    step_device(env, lease)
}

/// One resident step without validation or flag readback, with the family's observation
/// attached. Any failure, including the post-commit observation pass, poisons the environment.
///
/// # Safety
///
/// The caller discharges the calling family's inherent `step_device_unchecked` contract:
/// `action`'s raw handle comes from this environment's device client, has the family's exact
/// action extent and dtype, holds only in-domain values, aliases no environment-owned buffer,
/// and stays alive and unmodified until the launch has run.
pub(in crate::classic_control) unsafe fn step_device_unchecked<F: ResidentFamily>(
    env: &mut F,
    action: CubeClBuffer<F::Runtime>,
) -> GymnasiumResult<DeviceStep<F::Runtime>> {
    let result = catch_provider_panic(F::UNCHECKED_STEP_LABEL, || {
        let step = launch_step(env, action.into_handle())?;
        if matches!(F::BOUNDARY, Boundary::Classified { .. }) {
            return Ok(step);
        }
        let observation = output_handle(env, &F::OBSERVATION).map_err(|source| {
            env.core_mut()
                .poisoned_failure(EnvironmentOperation::Step, source)
        })?;
        let shape = lane_shape(env.core().num_envs, F::OBSERVATION.row);
        Ok(step.with_observation(observation, shape, DeviceDType::F32))
    });
    result.map_err(|source| {
        env.core_mut()
            .poisoned_failure(EnvironmentOperation::Step, source)
    })
}

/// Read the packed `[N, width]` resident state back for a host view, gated as a render.
pub(in crate::classic_control) fn state_values<R: CubeClBackend>(
    core: &ResidentCore<R>,
    width: usize,
    label: &str,
) -> GymnasiumResult<Vec<f32>> {
    core.ensure_ready(EnvironmentOperation::Render)?;
    read_device_values::<_, f32>(
        &core.client(),
        core.state.clone(),
        core.num_envs * width,
        label,
    )
}

/// One scene per lane: decode each `width`-value row with the family's shared decoder (the same
/// one the stateless `scene_from_obs` door uses) and draw it with that lane's OWN parameters, so
/// a retargeted lane is drawn as the world it simulates.
///
/// The rows are split at the decoder's width, so the decode error is a guard, not a path.
pub(in crate::classic_control) fn lane_scenes<'a, R, P, S, Row>(
    core: &ResidentCore<R>,
    label: &str,
    width: usize,
    rows: impl IntoIterator<Item = &'a Row>,
    decode: fn(&[f32]) -> Option<S>,
    draw: fn(S, &P) -> Scene,
) -> GymnasiumResult<Vec<Scene>>
where
    R: CubeClBackend,
    P: EnvParams,
    Row: AsRef<[f32]> + ?Sized + 'a,
{
    rows.into_iter()
        .enumerate()
        .map(|(lane, row)| {
            let row = row.as_ref();
            let params = P::from_values(&core.lane_params_f64(lane)?)?;
            let state = decode(row).ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "{label} lane {lane} state row has {} values, expected {width}",
                    row.len(),
                ))
            })?;
            Ok(draw(state, &params))
        })
        .collect()
}
