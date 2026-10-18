//! The resident door bodies every family shares, written once.
//!
//! The free functions here hold the parameter setters, the all-lanes reset launch, the typed
//! output lease, the checked/unchecked step doors and the per-lane scene decode. Only the kernel
//! launch, the observation producer and a few labels differ between families, so
//! [`ResidentFamily`] names exactly those.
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

use super::{
    DeviceStep, ResidentCore, catch_provider_panic, check_resident_params, read_device_values,
    resident_lease, validate_device_continuous_action_buffer,
    validate_device_continuous_action_buffer_async, validate_device_discrete_action_buffer,
    validate_device_discrete_action_buffer_async,
};

/// How a family's device action lease is shaped and validated.
#[derive(Clone, Copy)]
pub(in crate::classic_control) enum ResidentAction {
    /// One `u32` action per lane: an `[N]` lease.
    Discrete,
    /// `act_dim` `f32` values per lane: an `[N, act_dim]` lease.
    Continuous { act_dim: usize },
}

/// What one resident family supplies to the shared door bodies.
///
/// Implemented by the seven resident families next to their kernels, once per CubeCL runtime. The
/// constants carry the family's provider-boundary labels verbatim, because they are part of the published
/// error text.
pub(in crate::classic_control) trait ResidentFamily {
    /// The CubeCL runtime the family's kernels run on.
    type Runtime: CubeClBackend;
    /// The parameter set the family's kernels read, one row per lane.
    type Params: EnvParams;
    /// The action lease layout the checked doors validate and the reset launch zero-fills.
    const ACTION: ResidentAction;
    /// Per-lane shape of the observation attached to each transition: `[OBS_DIM]` for a
    /// state-vector family, `[C, H, W]` for a pixel family.
    const OBSERVATION_ROW: &'static [usize];
    /// Provider-boundary label of the all-lanes reset launch.
    const RESET_LABEL: &'static str;
    /// Provider-boundary label of the unchecked step launch.
    const UNCHECKED_STEP_LABEL: &'static str;

    /// The shared resident plumbing this family embeds.
    fn core(&self) -> &ResidentCore<Self::Runtime>;

    /// Mutable access to the shared resident plumbing.
    fn core_mut(&mut self) -> &mut ResidentCore<Self::Runtime>;

    /// Launch one on-device autoreset step from an already-on-device action handle, commit the
    /// resident state, and return the transition signals.
    fn launch_step_handle(&mut self, action: Handle) -> GymnasiumResult<DeviceStep<Self::Runtime>>;

    /// A fresh `[N, OBSERVATION_ROW..]` `f32` observation buffer, allocated from
    /// `self.core().client()`.
    fn observation_handle(&self) -> GymnasiumResult<Handle>;

    /// Attach this transition's observation after a committed launch.
    ///
    /// A failure here is post-commit, so it poisons the environment. A family whose launch
    /// already attaches the observation (MountainCarContinuous packs it alongside its boundary
    /// classification) overrides this to return the step unchanged.
    fn attach_observation(
        &mut self,
        step: DeviceStep<Self::Runtime>,
    ) -> GymnasiumResult<DeviceStep<Self::Runtime>> {
        let observation = self.observation_handle().map_err(|source| {
            self.core_mut()
                .poisoned_failure(EnvironmentOperation::Step, source)
        })?;
        let shape = lane_shape(self.core().num_envs, Self::OBSERVATION_ROW);
        Ok(step.with_observation(observation, shape, DeviceDType::F32))
    }
}

/// `[num_envs, row..]`.
fn lane_shape(num_envs: usize, row: &[usize]) -> Vec<usize> {
    let mut shape = Vec::with_capacity(1 + row.len());
    shape.push(num_envs);
    shape.extend_from_slice(row);
    shape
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
            ResidentAction::Discrete => {
                client.create_from_slice(u32::as_bytes(&vec![0u32; num_envs]))
            }
            ResidentAction::Continuous { act_dim } => {
                client.create_from_slice(f32::as_bytes(&vec![0.0f32; num_envs * act_dim]))
            }
        };
        env.launch_step_handle(reset_actions)
    });
    result
        .map(drop)
        .map_err(|source| env.core_mut().reset_failure(source))
}

/// Mint the typed `f32` lease over a freshly produced output buffer, gated as a render.
///
/// # Safety
///
/// `produce` must return a handle allocated from `core.client()`, whose selector is
/// `core.device()`: that is the device the lease records (see `resident_lease`).
pub(in crate::classic_control) unsafe fn fresh_output_lease<R: CubeClBackend>(
    core: &ResidentCore<R>,
    shape: Vec<usize>,
    produce: impl FnOnce() -> GymnasiumResult<Handle>,
) -> GymnasiumResult<CubeClBuffer<R>> {
    core.ensure_ready(EnvironmentOperation::Render)?;
    let handle = produce().map_err(|source| {
        ResidentCore::<R>::unchanged_failure(EnvironmentOperation::Render, source)
    })?;
    // SAFETY: forwarded to this function's caller contract on `produce`.
    unsafe { resident_lease(handle, shape, DeviceDType::F32, core.device()) }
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
        ResidentAction::Discrete => validate_device_discrete_action_buffer(
            &action,
            &[core.num_envs],
            core.device(),
            core.action_validation(),
        ),
        ResidentAction::Continuous { act_dim } => validate_device_continuous_action_buffer(
            &action,
            &[core.num_envs, act_dim],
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
        ResidentAction::Discrete => {
            validate_device_discrete_action_buffer_async(
                &action,
                &[core.num_envs],
                core.device(),
                core.action_validation(),
            )
            .await
        }
        ResidentAction::Continuous { act_dim } => {
            validate_device_continuous_action_buffer_async(
                &action,
                &[core.num_envs, act_dim],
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

/// One resident step without validation or flag readback. Any failure, including the
/// post-commit observation attachment, poisons the environment.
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
        let step = env.launch_step_handle(action.into_handle())?;
        env.attach_observation(step)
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
