//! A fully device-resident discrete MountainCar: the discrete twin of the resident
//! [`super::mountain_car_continuous_cubecl::ResidentMountainCarContinuous`], and with resident
//! CartPole and Acrobot one of the [`ResidentDiscreteEnv`] families a state-space policy drives
//! on-device. State (`position`, `velocity`) and the per-lane counters live as device handles
//! held across steps; [`ResidentDiscreteEnv::step_device`] takes an `[N]` `u32` action lease
//! (`0` push left, `1` no push, `2` push right) and runs physics, reward and autoreset on-device.
//! The checked door synchronously reads reusable validation flags;
//! [`ResidentMountainCar::step_device_unchecked`] omits that readback when the caller proves the
//! action contract. [`ResidentDiscreteEnv::obs_packed_buffer`] emits `[N, 2] = [position,
//! velocity]` (the observation IS the state).
//!
//! Autoreset fires on EITHER the goal (`position >= goal_position` and `velocity >=
//! goal_velocity`) OR the 200-step cap (Gymnasium's `MountainCar` `max_episode_steps`), the
//! `done`-driven NextStep autoreset every resident family uses; fresh states (`position` in
//! `[reset_low, reset_high)`, by default `[-0.6, -0.4)`; `velocity = 0`) are drawn on-device by
//! the shared in-kernel murmur3. The goal sets `terminated` and the cap `truncated`; a goal on the
//! capped step reports both, as Gymnasium's TimeLimit does.
//!
//! Physics mirrors the host [`super::mountain_car::MountainCarEnv`] lane step, with its
//! `v + ((a - 1)·force + cos(3p)·(-gravity))` grouping, velocity clamp, position clamp and
//! left-wall inelastic stop, but in f32 (WGSL has no f64): seed-stable and within tolerance of an
//! f32 scalar oracle, not bit-exact with the f64 host. Every step rewards `-1`. Constructors check
//! element/byte extents and the u32 index limit; kernels tile across a `CubeCount` grid, and
//! provider memory limits still apply.

use cubecl::prelude::*;
use cubecl::server::Handle;
use gymnasium_core::{CubeClBackend, CubeClBuffer, DeviceDType, EnvParams, GymnasiumResult};

use super::mountain_car_params as param_layout;
use super::mountain_car_params::{MOUNTAIN_CAR_PARAM_COUNT, MountainCarParams};
#[cfg(test)]
use super::resident::ResidentFailureStage;
use super::resident::family::{self, ResidentAction, ResidentFamily};
use super::resident::{
    ActionValidationSpec, DeviceStep, ResidentCore, ResidentDiscreteEnv, ResidentSceneEnv,
    autoreset_flag_index, catch_provider_panic, check_resident_params, hash_draw, launch_dims,
    validate_f32_buffer,
};

/// Units per cube (mirrors the other resident blocks); bounds the CubeCL thread count.
const MC_CUBE_BLOCK: u32 = 64;

/// The step cap at which a non-terminating lane autoresets, derived from the host env's
/// registered TimeLimit so the two cannot drift apart.
const MC_STEP_CAP: u32 = super::mountain_car::MOUNTAIN_CAR_MAX_EPISODE_STEPS as u32;
const _: () = assert!(super::mountain_car::MOUNTAIN_CAR_MAX_EPISODE_STEPS <= u32::MAX as u64);

/// MountainCar's per-lane scene: the hill, the car, and the lane's own goal position.
impl<R: CubeClBackend> ResidentSceneEnv for ResidentMountainCar<R> {
    fn lane_scenes(&self) -> GymnasiumResult<Vec<gymnasium_core::Scene>> {
        let values = family::state_values(&self.core, 2, "MountainCar scene state")?;
        family::lane_scenes(
            &self.core,
            "MountainCar",
            2,
            values.as_chunks::<2>().0,
            super::scene::mountain_car_state,
            super::visual::mountain_car_scene,
        )
    }
}

/// Fully on-device discrete MountainCar step WITH autoreset. A live lane steps the physics and
/// rewards `-1`; a lane whose autoreset flag is set (it reached the goal or the cap last step) is
/// RESET instead: fresh `position` in the lane's `[reset_low, reset_high)`, `velocity = 0`,
/// `reward = 0`, `episode` (counter slot 0) advanced and `step_count` (slot 1) zeroed.
///
/// `in_state`/`out_state` are packed `[N, 2]` lane-major (`position`, `velocity`). The kernel
/// binds 7 arrays; with CubeCL's metadata buffer, which also carries the scalar seed, that is 8
/// storage buffers, WebGPU's default per-stage limit (see `resident::StepBuffers`).
#[cube(launch)]
#[expect(
    clippy::too_many_arguments,
    reason = "a CubeCL kernel binds each buffer as its own argument"
)]
fn mc_autoreset_step(
    in_state: &Array<f32>,
    in_action: &Array<u32>,
    seed: u32,
    counters: &mut Array<u32>,
    params: &Array<f32>,
    out_state: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
) {
    if ABSOLUTE_POS < in_action.len() {
        let idx = ABSOLUTE_POS;
        let p = idx * MOUNTAIN_CAR_PARAM_COUNT;
        let flag = autoreset_flag_index(idx, out_reward.len(), 2);
        if counters[flag] == 1u32 {
            let ep = counters[idx * 2];
            let lane = u32::cast_from(idx);
            let base = seed ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            let low = params[p + param_layout::IDX_RESET_LOW];
            out_state[idx * 2] = hash_draw(
                base ^ 1u32,
                low,
                params[p + param_layout::IDX_RESET_HIGH] - low,
            );
            out_state[idx * 2 + 1] = 0.0f32;
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            counters[flag] = 0u32;
            counters[idx * 2] = ep + 1u32;
            counters[idx * 2 + 1] = 0u32;
        } else {
            let pos = in_state[idx * 2];
            let vel = in_state[idx * 2 + 1];
            let force = params[p + param_layout::IDX_FORCE];
            let gravity = params[p + param_layout::IDX_GRAVITY];
            // Host grouping: v + ((a - 1) * force + cos(3p) * -gravity).
            let nv0 = vel
                + ((f32::cast_from(in_action[idx]) - 1.0f32) * force
                    + (3.0f32 * pos).cos() * (0.0f32 - gravity));
            let max_speed = params[p + param_layout::IDX_MAX_SPEED];
            let nv1 = select(
                nv0 < 0.0f32 - max_speed,
                0.0f32 - max_speed,
                select(nv0 > max_speed, max_speed, nv0),
            );
            let min_pos = params[p + param_layout::IDX_MIN_POSITION];
            let max_pos = params[p + param_layout::IDX_MAX_POSITION];
            let np0 = pos + nv1;
            let np = select(np0 < min_pos, min_pos, select(np0 > max_pos, max_pos, np0));
            let nv = select(np <= min_pos, select(nv1 < 0.0f32, 0.0f32, nv1), nv1);
            let speed_ok = select(
                nv >= params[p + param_layout::IDX_GOAL_VELOCITY],
                1u32,
                0u32,
            );
            let goal = select(
                np >= params[p + param_layout::IDX_GOAL_POSITION],
                speed_ok,
                0u32,
            );
            let count = counters[idx * 2 + 1] + 1u32;
            let capped = select(count >= MC_STEP_CAP, 1u32, 0u32);
            let done = select(goal == 1u32, 1u32, capped);
            out_state[idx * 2] = np;
            out_state[idx * 2 + 1] = nv;
            out_terminated[idx] = done;
            out_reward[idx] = -1.0f32;
            counters[flag] = done;
            counters[idx * 2 + 1] = count;
        }
    }
}

/// Copy the packed `[N, 2]` state into a FRESH `[N, 2]` observation buffer, on-device.
#[cube(launch)]
fn pack_obs_mc(state: &Array<f32>, out: &mut Array<f32>) {
    if ABSOLUTE_POS < state.len() / 2 {
        let i = ABSOLUTE_POS * 2;
        out[i] = state[i];
        out[i + 1] = state[i + 1];
    }
}

/// Split the step kernel's internal `done = goal || cap` into Gymnasium's terminated/truncated
/// channels and pack the post-step observation, without adding storage buffers to the step
/// kernel. The goal test reads the same post-step state and per-lane parameter slots the step
/// kernel read, so a retargeted lane cannot report a cap truncation for an episode that reached
/// its goal; the retained step counter identifies the cap. Seven arrays plus CubeCL's metadata:
/// eight storage buffers.
#[cube(launch)]
fn classify_and_pack_mc(
    state: &Array<f32>,
    done: &Array<u32>,
    counters: &Array<u32>,
    params: &Array<f32>,
    out_terminated: &mut Array<u32>,
    out_truncated: &mut Array<u32>,
    out_obs: &mut Array<f32>,
) {
    if ABSOLUTE_POS < done.len() {
        let i = ABSOLUTE_POS;
        let p = i * MOUNTAIN_CAR_PARAM_COUNT;
        let pos = state[i * 2];
        let vel = state[i * 2 + 1];
        let speed_ok = select(
            vel >= params[p + param_layout::IDX_GOAL_VELOCITY],
            1u32,
            0u32,
        );
        let goal = select(
            pos >= params[p + param_layout::IDX_GOAL_POSITION],
            speed_ok,
            0u32,
        );
        let terminal = select(done[i] == 1u32, goal, 0u32);
        let capped = select(counters[i * 2 + 1] >= MC_STEP_CAP, 1u32, 0u32);
        out_terminated[i] = terminal;
        out_truncated[i] = select(
            done[i] == 1u32,
            select(terminal == 1u32, capped, 1u32),
            0u32,
        );
        out_obs[i * 2] = pos;
        out_obs[i * 2 + 1] = vel;
    }
}

/// A device-resident batched discrete MountainCar on CubeCL runtime `R`. State lives as device
/// handles held across steps; [`ResidentDiscreteEnv::step_device`] runs one on-device step
/// (physics, reward, goal/step-cap autoreset) driven by a `u32` action lease, and
/// [`ResidentDiscreteEnv::obs_packed_buffer`] emits the `[N, 2]` observation without a host
/// round-trip. The checked action door still reads reusable validation flags.
///
/// f32 → seed-stable and within tolerance, not bit-exact. Constructors check lane extents and the
/// u32 index limit; provider memory limits still apply.
#[derive(Debug)]
pub struct ResidentMountainCar<R: CubeClBackend> {
    /// Packed per-lane [position, velocity] state, counters, parameters and provider handles.
    /// The per-lane step counter that drives the 200-step-cap autoreset lives in this core's
    /// merged counter buffer, in slot 1.
    core: ResidentCore<R>,
}

/// [`ResidentMountainCar`] on CubeCL's WGPU runtime (feature `cubecl-wgpu`).
#[cfg(feature = "cubecl-wgpu")]
pub type WgpuResidentMountainCar = ResidentMountainCar<cubecl::wgpu::WgpuRuntime>;

/// [`ResidentMountainCar`] on CubeCL's CPU runtime (feature `cubecl-cpu`): the same kernels JIT-compiled
/// through MLIR/LLVM and run on host threads.
#[cfg(feature = "cubecl-cpu")]
pub type CpuResidentMountainCar = ResidentMountainCar<cubecl::cpu::CpuRuntime>;

impl<R: CubeClBackend> ResidentMountainCar<R> {
    /// One checked step driven by a HOST action row (`[N]` actions in `0..3`).
    ///
    /// The host-side counterpart of [`ResidentDiscreteEnv::step_device`], for a viewer or a
    /// script that holds its actions on the host: the row is uploaded on this environment's
    /// device and stepped through the checked door, so an out-of-range action is refused before
    /// any state change. An inherent method because [`ResidentDiscreteEnv`] has no host-action
    /// door. The step behind it blocks on the validation readback, so this door is native-only;
    /// a browser caller uploads its row and awaits [`ResidentDiscreteEnv::step_device_async`].
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `actions.len()` differs from the lane count and
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while uploading the row, both before
    /// any state change. Otherwise returns the errors of [`ResidentDiscreteEnv::step_device`],
    /// which refuses an action outside `0..3` before any state change.
    ///
    /// [`GymnasiumError::DependencyError`]: gymnasium_core::GymnasiumError::DependencyError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    pub fn step_host_actions(&mut self, actions: &[u32]) -> GymnasiumResult<DeviceStep<R>> {
        family::step_host_discrete_actions(self, actions)
    }

    /// Build on the default device selector, retaining the original panic-on-invalid-config
    /// constructor for compatibility.
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    pub fn new(num_envs: usize, seed: u64) -> Self {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident MountainCar configuration: {error}"))
    }

    /// Fallible constructor using the runtime's default device selector.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::try_new_on`].
    pub fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self> {
        Self::try_new_on(num_envs, seed, R::Device::default())
    }

    /// Fallible constructor with an explicit device selector.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::try_new_with_params_on`], called with the default
    /// [`MountainCarParams`].
    pub fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self> {
        Self::try_new_with_params_on(num_envs, seed, MountainCarParams::defaults(), device)
    }

    /// Fallible constructor that gives every lane an explicit parameter set.
    ///
    /// The parameters are the same [`MountainCarParams`] the host environment takes,
    /// cast once to `f32` for the device, and every lane starts at the same level.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if a field of `params` is outside its schema domain
    /// or a `Static` field differs from its schema default, if `num_envs` is zero, or if the lane
    /// layout overflows `usize` or the `u32` kernel-index limit, and returns the cross-field
    /// [`GymnasiumError::InvalidConfigError`] of [`EnvParams::validate`]. Returns
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while acquiring the runtime or
    /// allocating the initial buffers.
    ///
    /// [`GymnasiumError::DependencyError`]: gymnasium_core::GymnasiumError::DependencyError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    pub fn try_new_with_params_on(
        num_envs: usize,
        seed: u64,
        params: MountainCarParams,
        device: R::Device,
    ) -> GymnasiumResult<Self> {
        check_resident_params(&params)?;
        validate_f32_buffer(num_envs, Self::OBS_DIM, "MountainCar observation")?;
        let core = ResidentCore::try_new_on(
            num_envs,
            2,
            2,
            &params.to_f32_values(),
            seed,
            device,
            ActionValidationSpec::Discrete { n_actions: 3 },
        )?;
        Ok(Self { core })
    }

    /// device selector used by this environment.
    pub const fn device(&self) -> &R::Device {
        self.core.device()
    }

    /// Give every lane the same parameters, taking effect on the next launch.
    ///
    /// A lane that autoresets on that launch draws its fresh state from the new bounds in the
    /// kernel, with no host synchronisation: the parameters never leave the device between the
    /// write and the draw.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if a field of `params` is outside its schema domain,
    /// a `Static` field differs from its schema default, or a value is not finite once narrowed to
    /// `f32`, and the cross-field [`GymnasiumError::InvalidConfigError`] of
    /// [`EnvParams::validate`]. Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::SetParams`] wrapping a [`GymnasiumError::EnvLifecycleError`] if an
    /// earlier provider failure left the environment terminally gated (see [`Self::disposition`]),
    /// or with [`MutationDisposition::ProviderUnknown`] if CubeCL panics during the upload, which
    /// gates the environment. On error no lane has changed.
    ///
    /// [`EnvironmentOperation::SetParams`]: gymnasium_core::EnvironmentOperation::SetParams
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_params(&mut self, params: MountainCarParams) -> GymnasiumResult<()> {
        family::set_params(self, params)
    }

    /// Give one lane its own level, leaving every other lane untouched.
    ///
    /// CubeCL 0.10 exposes no sub-range device write through `ComputeClient`, so this uploads the
    /// whole `[N, P]` buffer from the host mirror. That is one allocation and no readback, which
    /// is why the mirror exists.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below the lane count or if a field
    /// of `params` is outside its schema domain, a `Static` field differs from its schema default,
    /// or a value is not finite once narrowed to `f32`, and the cross-field
    /// [`GymnasiumError::InvalidConfigError`] of [`EnvParams::validate`]. Returns
    /// [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::SetParams`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (see [`Self::disposition`]), or with
    /// [`MutationDisposition::ProviderUnknown`] if CubeCL panics during the upload, which gates the
    /// environment. On error no lane has changed.
    ///
    /// [`EnvironmentOperation::SetParams`]: gymnasium_core::EnvironmentOperation::SetParams
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_lane_params(
        &mut self,
        lane: usize,
        params: MountainCarParams,
    ) -> GymnasiumResult<()> {
        family::set_lane_params(self, lane, params)
    }

    /// Change selected lanes with one replacement parameter upload.
    ///
    /// All candidates and lane indices are validated before installation. Duplicate indices
    /// are rejected; an empty batch performs no upload. Previously retained leases remain valid.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::SetParams`] wrapping a [`GymnasiumError::EnvLifecycleError`] if an
    /// earlier provider failure left the environment terminally gated (see [`Self::disposition`]),
    /// before any candidate is checked. Returns [`GymnasiumError::ValueError`] if a lane index is
    /// out of range or repeated, or if a candidate's field is outside its schema domain, a `Static`
    /// field differs from its schema default, or a value is not finite once narrowed to `f32`, and
    /// the cross-field [`GymnasiumError::InvalidConfigError`] of [`EnvParams::validate`] for a
    /// candidate that fails it. Returns [`GymnasiumError::EnvironmentOperationError`] with
    /// [`MutationDisposition::ProviderUnknown`] if CubeCL panics during the upload, which gates the
    /// environment. On error no lane has changed.
    ///
    /// [`EnvironmentOperation::SetParams`]: gymnasium_core::EnvironmentOperation::SetParams
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_lanes_params(
        &mut self,
        updates: &[(usize, MountainCarParams)],
    ) -> GymnasiumResult<()> {
        family::set_lanes_params(self, updates)
    }

    /// Last known resident mutation disposition. Provider failures are terminally gated as
    /// `ProviderUnknown` or `Poisoned`; invalid caller actions leave this unchanged.
    /// This runtime query also observes failed readbacks drained after cancellation.
    pub fn disposition(&self) -> gymnasium_core::MutationDisposition {
        self.core.disposition()
    }

    #[cfg(test)]
    pub(crate) fn inject_failure(&mut self, stage: ResidentFailureStage) {
        self.core.inject_failure(stage);
    }

    fn launch_step_handle(&mut self, action_h: Handle) -> GymnasiumResult<DeviceStep<R>> {
        let n = self.core.num_envs;
        let step = self
            .core
            // SAFETY: each extent is the element count its handle holds. `ResidentCore::step` sizes
            // the `StepBuffers` for this env's N lanes of 2 state values, `counter_len` counters
            // and `MOUNTAIN_CAR_PARAM_COUNT` parameters per lane, and both `launch_step_handle`
            // callers (the all-lanes reset and `step_device_unchecked`) pass an exact `[N]` action.
            .step(MC_CUBE_BLOCK, move |client, cubes, dim, b| unsafe {
                mc_autoreset_step::launch::<R>(
                    client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(b.in_state.clone(), n * 2),
                    ArrayArg::from_raw_parts(action_h, n),
                    b.seed,
                    ArrayArg::from_raw_parts(b.counters.clone(), b.counter_len),
                    ArrayArg::from_raw_parts(b.params.clone(), n * MOUNTAIN_CAR_PARAM_COUNT),
                    ArrayArg::from_raw_parts(b.out_state.clone(), n * 2),
                    ArrayArg::from_raw_parts(b.out_terminated.clone(), n),
                    ArrayArg::from_raw_parts(b.out_reward.clone(), n),
                );
            })?;
        #[cfg(test)]
        let step = self
            .core
            .finish_family_step(step, "MountainCar post-commit output boundary")?;
        let finished = catch_provider_panic(
            "MountainCar boundary classification and observation pack",
            || {
                let client = self.core.client();
                let out_terminated = client.empty(n * size_of::<u32>());
                let out_truncated = client.empty(n * size_of::<u32>());
                let out_obs = client.empty(n * 2 * size_of::<f32>());
                let (cubes, dim) = launch_dims(&client, n as u32, MC_CUBE_BLOCK);
                // SAFETY: the resident state holds N·2 values, the step's terminated flags N values
                // and the counters N·3 (two slots plus autoreset flags), covering the N·2 read
                // here, the params hold N·`MOUNTAIN_CAR_PARAM_COUNT` values; each output was just
                // allocated above for the length passed.
                unsafe {
                    classify_and_pack_mc::launch::<R>(
                        &client,
                        cubes,
                        dim,
                        ArrayArg::from_raw_parts(self.core.state.clone(), n * 2),
                        ArrayArg::from_raw_parts(step.terminated.clone(), n),
                        ArrayArg::from_raw_parts(self.core.counters.clone(), n * 2),
                        ArrayArg::from_raw_parts(
                            self.core.params.clone(),
                            n * MOUNTAIN_CAR_PARAM_COUNT,
                        ),
                        ArrayArg::from_raw_parts(out_terminated.clone(), n),
                        ArrayArg::from_raw_parts(out_truncated.clone(), n),
                        ArrayArg::from_raw_parts(out_obs.clone(), n * 2),
                    );
                }
                #[cfg(test)]
                if self
                    .core
                    .take_failure_if(ResidentFailureStage::ClassificationPanic)
                {
                    panic!("MountainCar classification failure injection");
                }
                Ok((out_terminated, out_truncated, out_obs))
            },
        );
        let (terminated, truncated, obs) = finished.map_err(|source| {
            self.core
                .poisoned_failure(gymnasium_core::EnvironmentOperation::Step, source)
        })?;
        Ok(step.with_end_flags(terminated, truncated).with_observation(
            obs,
            vec![n, 2],
            DeviceDType::F32,
        ))
    }

    fn obs_packed_handle(&self) -> GymnasiumResult<Handle> {
        catch_provider_panic("MountainCar observation pack", || {
            let client = self.core.client();
            let n = self.core.num_envs;
            let out = client.empty(n * 2 * size_of::<f32>());
            let (cubes, dim) = launch_dims(&client, n as u32, MC_CUBE_BLOCK);
            // SAFETY: the resident state holds N·2 values and `out` was just allocated above for
            // the N·2 values the launch writes.
            unsafe {
                pack_obs_mc::launch::<R>(
                    &client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(self.core.state.clone(), n * 2),
                    ArrayArg::from_raw_parts(out.clone(), n * 2),
                );
            }
            Ok(out)
        })
    }

    /// Reset every lane to a fresh on-device init state WITHOUT any host read — the browser-safe
    /// counterpart of a host reset (mirrors the resident CartPole's
    /// `reset_device`). `launch_step` advances the resident state on-device (autoreset with every
    /// lane `done`) and the returned transition handles are dropped, so nothing crosses to the
    /// host and this never triggers the wasm-unsafe blocking `read_one_unchecked`. A wasm caller
    /// reads the fresh state later via [`ResidentDiscreteEnv::obs_packed_buffer`].
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Reset`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (see [`Self::disposition`]), or if replacing the autoreset
    /// flags or the reset launch fails; that failure is classified
    /// [`MutationDisposition::ProviderUnknown`] (or [`MutationDisposition::Poisoned`] once the
    /// launch has committed state) and gates the environment until it is reconstructed.
    ///
    /// [`EnvironmentOperation::Reset`]: gymnasium_core::EnvironmentOperation::Reset
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn try_reset_device(&mut self) -> GymnasiumResult<()> {
        family::try_reset_device(self)
    }

    /// Compatibility reset convenience. Use [`Self::try_reset_device`] for a typed provider
    /// error; this method records a failure in the resident health owner and returns nothing.
    pub fn reset_device(&mut self) {
        let _ = self.try_reset_device();
    }
}

impl<R: CubeClBackend> ResidentDiscreteEnv<R> for ResidentMountainCar<R> {
    /// Two-value state observation.
    const OBS_DIM: usize = 2;
    /// Discrete action count.
    const N_ACTIONS: usize = 3;
    /// Build a resident MountainCar for `num_envs` lanes with RNG `seed`. All lanes start
    /// "done", so the first [`Self::try_reset_device`] draws a fresh state.
    fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self> {
        Self::try_new_on(num_envs, seed, device)
    }

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize {
        self.core.num_envs
    }

    fn device(&self) -> &R::Device {
        self.core.device()
    }

    fn try_reset_device(&mut self) -> GymnasiumResult<()> {
        Self::try_reset_device(self)
    }

    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        // SAFETY: `obs_packed_handle` allocates its output from THIS env's own
        // `self.core.client()`, whose selector is `self.core.device()` — the device recorded.
        unsafe {
            family::fresh_output_lease(&self.core, vec![self.core.num_envs, Self::OBS_DIM], || {
                self.obs_packed_handle()
            })
        }
    }

    /// One checked resident step driven by a device `[N]` `u32` action lease.
    /// The action payload stays on-device, but validation is synchronous: reusable validity flags
    /// cross to the host before physics launches. An invalid action therefore leaves resident
    /// state unchanged; a valid call still pays that validation readback. The transition signals
    /// and packed observation remain device leases.
    fn step_device(&mut self, action: CubeClBuffer<R>) -> GymnasiumResult<DeviceStep<R>> {
        family::step_device(self, action)
    }

    async fn step_device_async(
        &mut self,
        action: CubeClBuffer<R>,
    ) -> GymnasiumResult<DeviceStep<R>> {
        family::step_device_async(self, action).await
    }
}

impl<R: CubeClBackend> ResidentFamily for ResidentMountainCar<R> {
    type Runtime = R;
    type Params = MountainCarParams;
    const ACTION: ResidentAction = ResidentAction::Discrete;
    const OBSERVATION_ROW: &'static [usize] = &[<Self as ResidentDiscreteEnv<R>>::OBS_DIM];
    const RESET_LABEL: &'static str = "MountainCar reset allocation and launch";
    const UNCHECKED_STEP_LABEL: &'static str = "MountainCar unchecked resident step launch";

    fn core(&self) -> &ResidentCore<R> {
        &self.core
    }

    fn core_mut(&mut self) -> &mut ResidentCore<R> {
        &mut self.core
    }

    fn launch_step_handle(&mut self, action: Handle) -> GymnasiumResult<DeviceStep<R>> {
        Self::launch_step_handle(self, action)
    }

    fn observation_handle(&self) -> GymnasiumResult<Handle> {
        self.obs_packed_handle()
    }

    /// The launch already packed this transition's observation alongside its boundary
    /// classification, so there is nothing left to attach.
    fn attach_observation(&mut self, step: DeviceStep<R>) -> GymnasiumResult<DeviceStep<R>> {
        Ok(step)
    }
}

impl<R: CubeClBackend> ResidentMountainCar<R> {
    /// Run one resident step without validation or flag readback.
    ///
    /// This is the genuinely resident/deferred-validation door. Physics, boundary
    /// classification, reward, autoreset, and packed observation stay on the selected CubeCL
    /// device; this method performs no host validation or device-to-host readback. Transition
    /// outputs remain fresh so existing [`DeviceStep`] leases stay valid after later steps.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Step`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (see [`Self::disposition`]); with
    /// [`MutationDisposition::ProviderUnknown`] if CubeCL fails while allocating or launching the
    /// step; or with [`MutationDisposition::Poisoned`] if a failure follows the state commit
    /// (assembling the transition's end flags or observation). The last two gate the environment
    /// until it is reconstructed. Action values are not checked, so an invalid action is not
    /// reported.
    ///
    /// [`EnvironmentOperation::Step`]: gymnasium_core::EnvironmentOperation::Step
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    ///
    /// # Safety
    ///
    /// The caller must prove that `action`'s raw handle came from the same
    /// `R::client(self.device())` (CubeCL exposes no raw-handle origin/device identity),
    /// has the actual contiguous `[self.num_envs()]` `u32` extent and dtype described by its
    /// typed lease, contains only values in `[0, 3)`, does not alias any environment-owned state
    /// or scratch allocation, and remains alive and unmodified for the launch. The typed lease metadata can itself be forged
    /// through its unsafe constructor, so the caller owns these raw-handle, shape, dtype, and value
    /// proofs. Violating them can bind foreign memory or propagate invalid values through physics.
    ///
    /// "Alive for the launch" lasts until the step has run, not until this call returns: this
    /// environment queues its work on the CubeCL stream of the thread that built it, and CubeCL
    /// does not keep a queued launch's inputs reserved. An action allocated from any other thread
    /// must be kept until a read of this step's output has submitted the step.
    ///
    /// The checked doors meet the aliasing rule by passing a fresh copy that their validation
    /// launch wrote and nothing else retains.
    pub unsafe fn step_device_unchecked(
        &mut self,
        action: CubeClBuffer<R>,
    ) -> GymnasiumResult<DeviceStep<R>> {
        // SAFETY: forwarded to this method's caller contract above.
        unsafe { family::step_device_unchecked(self, action) }
    }
}
