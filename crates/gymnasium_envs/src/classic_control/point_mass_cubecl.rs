//! PointMass2D resident environments keep state and per-lane step counters on the selected device.
//! This is the first resident continuous-control task with `ACT_DIM > 1` and independently bounded
//! actions (`ax ∈ [-1, 1]`, `ay ∈ [-2, 2]`). Its kernel reads the lane-major `[N, 2]` action lease
//! through `in_action[idx * 2 + k]`. [`ResidentPointMass::step_device`] runs physics, reward, and
//! step-cap autoreset on-device. The checked method reads reusable validation flags synchronously.
//! [`ResidentPointMass::step_device_unchecked`] skips that read when the caller proves the action
//! contract. [`ResidentContinuousEnv::obs_packed_buffer`] returns `[N, 4] = [x, y, vx, vy]`, which
//! is also the environment state.
//!
//! PointMass never self-terminates, so a lane resets at a fixed step cap (200) via the same
//! `done`-driven NextStep autoreset the resident Pendulum uses (the public transition maps the
//! internal done signal to `truncated`); fresh init states are drawn on-device via the shared
//! in-kernel murmur3 (`‖p‖ ∈ [reset_radius_low, reset_radius_high)`, by default `[1.5, 2.5)`;
//! angle `∈ [-π, π)`; `v = 0`).
//!
//! The physics follows [`super::point_mass::PointMassEnv`] in `f32` (WGSL has no `f64`). Each
//! action component is clipped to its own bounds before the dynamics and the
//! `-0.05·‖a‖²` reward penalty. Drag-damped integration uses
//! `v' = v + a·dt - 0.1·v·dt`, clamped per component to `±5`. Position is clamped to the `[-3, 3]²`
//! arena, with an inelastic wall stop on each axis. Reward `-(‖p'‖ + 0.05·‖a‖²)` uses the post-step
//! position. All runtimes use `f32`, so runs are seed-stable and within tolerance of the
//! host scalar implementation, but not bit-exact. Constructors check element and byte extents and
//! the `u32` index limit. Kernels tile across a `CubeCount` grid and guard each lane by buffer
//! length, subject to provider memory limits.

#[cfg(feature = "cubecl-cpu")]
use cubecl::cpu::CpuRuntime;
use cubecl::prelude::*;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::WgpuRuntime;
use gymnasium_core::{
    CubeClBackend, CubeClBuffer, EnvParams, GymnasiumResult, MutationDisposition, Scene,
};

use super::point_mass_params as param_layout;
use super::point_mass_params::{POINT_MASS_PARAM_COUNT, PointMassParams};
use super::resident::ResidentSceneEnv;

/// PointMass's per-lane scene: the arena and the mass, sized by the lane's own arena bound.
impl<R: CubeClBackend> ResidentSceneEnv for ResidentPointMass<R> {
    fn lane_scenes(&self) -> GymnasiumResult<Vec<Scene>> {
        let observations = <Self as ResidentContinuousEnv<R>>::lane_observations(self)?;
        family::lane_scenes(
            &self.core,
            "PointMass",
            Self::OBS_DIM,
            &observations,
            super::scene::point_mass_state,
            super::visual::point_mass_scene,
        )
    }
}

use super::resident;
#[cfg(test)]
use super::resident::ResidentFailureStage;
use super::resident::family::{
    self, Boundary, OutputLaunch, OutputPass, ResidentFamily, StepKernel,
};
use super::resident::{ActionValidationSpec, DeviceStep, ResidentContinuousEnv, ResidentCore};

/// Step cap for the resident PointMass autoreset, derived from the CPU environment's
/// `POINT_MASS_MAX_EPISODE_STEPS`. The kernel and
/// [`ResidentContinuousEnv::MAX_EPISODE_STEPS`] use this constant, keeping the resident cap equal
/// to the registered `TimeLimit`.
const PM_STEP_CAP: u32 = super::point_mass::POINT_MASS_MAX_EPISODE_STEPS as u32;
const _: () = assert!(
    super::point_mass::POINT_MASS_MAX_EPISODE_STEPS <= u32::MAX as u64,
    "PointMass episode limit must fit the resident u32 step counter"
);

/// Fully on-device PointMass step with step-cap autoreset. The bounds and coefficients below are
/// defaults. The kernel reads each lane's values from `params`. A live lane advances the physics
/// by clipping `ax` to `[-1, 1]` and `ay` to `[-2, 2]`, then updating drag-damped velocity
/// clamped per component to `[-5, 5]`, position clamped to the `[-3, 3]²` arena with an
/// inelastic wall stop on each axis. It computes reward `-(‖p'‖ + 0.05·‖a‖²)` from the
/// post-step position and clipped action. If a lane reached the 200-step cap on the previous step,
/// it instead draws a fresh state on-device. The draw uses `‖p‖` in the lane's reset-radius range
/// (default `[1.5, 2.5)`), angle `∈ [-π, π)`, and `v = 0`. The reset reward is zero. The episode
/// counter (slot 0) advances, and the step counter (slot 1) resets. Autoreset flags follow the
/// counters in `counters`, and each step writes its value to `out_terminated`.
///
/// Actions use a lane-major `[N, 2]` buffer. Lane `i`'s thrust components are at
/// `in_action[i*2 + k]`.
#[cube(launch)]
// π baked as an f32 literal: `#[cube]` compiles to WGSL and does not expand
// `f32::consts::PI` through the macro.
#[expect(
    clippy::too_many_arguments,
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "a CubeCL kernel binds each buffer as its own argument, and its literals mirror the host oracle's digits"
)]
fn point_mass_autoreset_step(
    in_state: &[f32],
    in_action: &[f32],
    seed: u32,
    counters: &mut [u32],
    params: &[f32],
    out_state: &mut [f32],
    out_terminated: &mut [u32],
    out_reward: &mut [f32],
) {
    // `in_state`/`out_state` are packed `[N, 4]` lane-major (lane `i`'s dims at
    // `state[i*4 + d]`, d = 0:x, 1:y, 2:vx, 3:vy). `in_action` is `[N, 2]` lane-major, so the
    // lane guard is `in_action.len() / 2 == N` (NOT `in_action.len()` — the 1-dim envs' guard).
    let n = in_action.len() / 2;
    if ABSOLUTE_POS < n {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        // Per-lane parameters, one flat row of POINT_MASS_PARAM_COUNT slots per lane. The
        // indices are the ones `point_mass_params` publishes; the host test pins them against
        // the schema.
        let p = idx * POINT_MASS_PARAM_COUNT;
        let flag = resident::autoreset_flag_index(idx, out_reward.len(), 2);
        if counters[flag] == 1u32 {
            // RESET PATH: draw a fresh init state on-device — radius in the outer ring, angle in
            // [-π, π), zero velocity.
            let ep = counters[idx * 2];
            let base = seed ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            let radius_low = params[p + param_layout::IDX_RESET_RADIUS_LOW];
            let radius = resident::hash_draw(
                base ^ 1u32,
                radius_low,
                params[p + param_layout::IDX_RESET_RADIUS_HIGH] - radius_low,
            );
            let angle = resident::hash_draw(base ^ 2u32, -3.14159265f32, 6.2831853f32);
            out_state[idx * 4] = radius * angle.cos();
            out_state[idx * 4 + 1] = radius * angle.sin();
            out_state[idx * 4 + 2] = 0.0f32;
            out_state[idx * 4 + 3] = 0.0f32;
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            counters[flag] = 0u32;
            counters[idx * 2] = ep + 1u32;
            counters[idx * 2 + 1] = 0u32;
        } else {
            let drag = params[p + param_layout::IDX_DRAG];
            let action_cost = params[p + param_layout::IDX_ACTION_COST];
            let arena = params[p + param_layout::IDX_ARENA_BOUND];
            let max_speed = params[p + param_layout::IDX_MAX_SPEED];
            let dt = params[p + param_layout::IDX_DT];
            // Per-dimension action bounds — DIFFERENT per dimension (the point of this env).
            let ax_low = params[p + param_layout::IDX_ACTION_LOW_X];
            let ay_low = params[p + param_layout::IDX_ACTION_LOW_Y];
            let ax_high = params[p + param_layout::IDX_ACTION_HIGH_X];
            let ay_high = params[p + param_layout::IDX_ACTION_HIGH_Y];

            let x = in_state[idx * 4];
            let y = in_state[idx * 4 + 1];
            let vx = in_state[idx * 4 + 2];
            let vy = in_state[idx * 4 + 3];
            // ACT_DIM = 2 indexing: lane `idx`'s thrust dims are adjacent.
            let a0 = in_action[idx * 2];
            let a1 = in_action[idx * 2 + 1];
            // Thrust clipped per dimension into ITS OWN bounds; the dynamics and the reward
            // penalty both see the clipped thrust, as the host does.
            let fx = select(a0 < ax_low, ax_low, select(a0 > ax_high, ax_high, a0));
            let fy = select(a1 < ay_low, ay_low, select(a1 > ay_high, ay_high, a1));

            // v' = clamp(v + a·dt - drag·v·dt, ±max_speed), per component.
            let nvx0 = vx + fx * dt - drag * vx * dt;
            let nvx1 = select(
                nvx0 < 0.0f32 - max_speed,
                0.0f32 - max_speed,
                select(nvx0 > max_speed, max_speed, nvx0),
            );
            let nvy0 = vy + fy * dt - drag * vy * dt;
            let nvy1 = select(
                nvy0 < 0.0f32 - max_speed,
                0.0f32 - max_speed,
                select(nvy0 > max_speed, max_speed, nvy0),
            );

            // p' = clamp(p + v'·dt, ±arena); a wall contact zeroes THAT component's velocity if
            // it still points into the wall (nested selects — no boolean `&&` in the kernel).
            let nx0 = x + nvx1 * dt;
            let nx = select(
                nx0 < 0.0f32 - arena,
                0.0f32 - arena,
                select(nx0 > arena, arena, nx0),
            );
            let vx_low_wall = select(nvx1 < 0.0f32, 0.0f32, nvx1);
            let vx_walled = select(nx <= 0.0f32 - arena, vx_low_wall, nvx1);
            let vx_high_wall = select(vx_walled > 0.0f32, 0.0f32, vx_walled);
            let nvx = select(nx >= arena, vx_high_wall, vx_walled);

            let ny0 = y + nvy1 * dt;
            let ny = select(
                ny0 < 0.0f32 - arena,
                0.0f32 - arena,
                select(ny0 > arena, arena, ny0),
            );
            let vy_low_wall = select(nvy1 < 0.0f32, 0.0f32, nvy1);
            let vy_walled = select(ny <= 0.0f32 - arena, vy_low_wall, nvy1);
            let vy_high_wall = select(vy_walled > 0.0f32, 0.0f32, vy_walled);
            let nvy = select(ny >= arena, vy_high_wall, vy_walled);

            // Dense, always <= 0: `-(‖p'‖ + 0.05·‖a‖²)` on the POST-step position and the clipped
            // action.
            let reward = 0.0f32 - ((nx * nx + ny * ny).sqrt() + action_cost * (fx * fx + fy * fy));

            let sc = counters[idx * 2 + 1] + 1u32;
            out_state[idx * 4] = nx;
            out_state[idx * 4 + 1] = ny;
            out_state[idx * 4 + 2] = nvx;
            out_state[idx * 4 + 3] = nvy;
            let ended = select(sc >= PM_STEP_CAP, 1u32, 0u32);
            out_terminated[idx] = ended;
            out_reward[idx] = reward;
            counters[flag] = ended;
            counters[idx * 2 + 1] = sc;
        }
    }
}

/// Pack the resident state into one row-major `[N, 4]` obs buffer `[x, y, vx, vy]` (the
/// PointMass observation IS the state), entirely on-device.
#[cube(launch)]
fn pack_obs_point_mass(state: &[f32], out: &mut [f32]) {
    // `state` is packed `[N, 4]` lane-major; a straight per-lane copy into the FRESH obs buffer.
    let n = state.len() / 4;
    if ABSOLUTE_POS < n {
        let i = ABSOLUTE_POS;
        let base = i * 4;
        out[base] = state[base];
        out[base + 1] = state[base + 1];
        out[base + 2] = state[base + 2];
        out[base + 3] = state[base + 3];
    }
}

/// A device-resident batch of PointMass2D environments on CubeCL runtime `R`. State and lane
/// counters remain in device buffers between steps. [`Self::step_device`] runs physics, reward,
/// and step-cap autoreset from a continuous `[N, 2]` `f32` thrust lease. The checked method reads
/// reusable action-validity flags. [`ResidentContinuousEnv::obs_packed_buffer`] returns the
/// `[N, 4]` observation without reading it back to the host.
///
/// This environment implements [`ResidentContinuousEnv`] with `ACT_DIM = 2` and separate bounds
/// for each action dimension. Generic trainers should use `ACTION_LOW_PER_DIM` and
/// `ACTION_HIGH_PER_DIM` because scalar bounds cannot represent this action space. Runs use `f32`
/// on all runtimes. They are seed-stable and within tolerance, but not bit-exact. Constructors
/// check lane extents and the `u32` index limit. Provider memory limits also apply.
#[derive(Debug)]
pub struct ResidentPointMass<R: CubeClBackend> {
    /// Shared resident plumbing: the packed `[N, 4]` lane-major state (lane `i`'s dims at
    /// `state[i*4 + d]`, d = 0:x, 1:y, 2:vx, 3:vy), the `done`/`episode` autoreset flags and the
    /// RNG seed.
    /// The per-lane step counter that drives the 200-step-cap autoreset lives in this core's
    /// merged counter buffer, in slot 1.
    core: ResidentCore<R>,
}

/// [`ResidentPointMass`] on CubeCL's WGPU runtime (feature `cubecl-wgpu`).
#[cfg(feature = "cubecl-wgpu")]
pub type WgpuResidentPointMass = ResidentPointMass<WgpuRuntime>;

/// [`ResidentPointMass`] on CubeCL's CPU runtime (feature `cubecl-cpu`): the same kernels JIT-compiled
/// through MLIR/LLVM and run on host threads.
#[cfg(feature = "cubecl-cpu")]
pub type CpuResidentPointMass = ResidentPointMass<CpuRuntime>;

impl<R: CubeClBackend> ResidentPointMass<R> {
    /// Build on the default device selector, retaining the panic-on-invalid-config
    /// constructor the other resident envs offer.
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    #[must_use = "retain the resident environment for subsequent operations"]
    pub fn new(num_envs: usize, seed: u64) -> Self {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident PointMass configuration: {error}"))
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
    /// [`PointMassParams`].
    pub fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self> {
        Self::try_new_with_params_on(num_envs, seed, PointMassParams::defaults(), device)
    }

    /// Fallible constructor that gives every lane an explicit parameter set.
    ///
    /// The parameters are the same [`PointMassParams`] the host environment takes, cast once to
    /// `f32` for the device, and every lane starts at the same level.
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
        params: PointMassParams,
        device: R::Device,
    ) -> GymnasiumResult<Self> {
        family::try_new_with_params_on(num_envs, seed, &params, device)
    }

    /// Device selector used by this environment.
    #[must_use]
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
    pub fn set_params(&mut self, params: PointMassParams) -> GymnasiumResult<()> {
        family::set_params(self, params)
    }

    /// Give one lane its own level, leaving every other lane untouched.
    ///
    /// CubeCL 0.11 exposes no sub-range device write through `Client`, so this uploads the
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
    pub fn set_lane_params(&mut self, lane: usize, params: PointMassParams) -> GymnasiumResult<()> {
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
        updates: &[(usize, PointMassParams)],
    ) -> GymnasiumResult<()> {
        family::set_lanes_params(self, updates)
    }

    /// Last known resident mutation disposition. Provider failures are terminally gated as
    /// `ProviderUnknown` or `Poisoned`; invalid caller actions leave this unchanged.
    /// This runtime query also observes failed readbacks drained after cancellation.
    #[must_use]
    pub fn disposition(&self) -> MutationDisposition {
        self.core.disposition()
    }

    #[cfg(test)]
    pub(crate) fn inject_failure(&mut self, stage: ResidentFailureStage) {
        self.core.inject_failure(stage);
    }

    /// Reset every lane to a fresh on-device init state WITHOUT any host read — the browser-safe
    /// counterpart of [`ResidentContinuousEnv::reset`] (mirrors the resident Pendulum's
    /// `reset_device`). Nothing crosses to the host; a wasm caller reads the fresh state later
    /// via [`ResidentContinuousEnv::obs_packed_buffer`].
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

impl<R: CubeClBackend> ResidentContinuousEnv<R> for ResidentPointMass<R> {
    /// Observation dimensionality (`[x, y, vx, vy]`).
    const OBS_DIM: usize = 4;
    /// Number of continuous action dimensions.
    const ACT_DIM: usize = 2;
    /// Legacy scalar bounds span both action dimensions (`[-2, 2]`). Use
    /// [`Self::ACTION_LOW_PER_DIM`] and [`Self::ACTION_HIGH_PER_DIM`] for the actual bounds,
    /// `[-1, 1]` for x and `[-2, 2]` for y. [`ResidentContinuousEnv::action_bounds`] returns those
    /// bounds, and `step_device` validates each action component against its own interval.
    const ACTION_LOW: f32 =
        param_layout::DEFAULT_ACTION_LOW[0].min(param_layout::DEFAULT_ACTION_LOW[1]);
    const ACTION_HIGH: f32 =
        param_layout::DEFAULT_ACTION_HIGH[0].max(param_layout::DEFAULT_ACTION_HIGH[1]);
    /// Per-dimension action bounds: thrust `ax ∈ [-1, 1]`, `ay ∈ [-2, 2]`, from the parameter
    /// schema's default action bounds, which are `Static` for a resident env.
    const ACTION_LOW_PER_DIM: &'static [f32] = &param_layout::DEFAULT_ACTION_LOW;
    const ACTION_HIGH_PER_DIM: &'static [f32] = &param_layout::DEFAULT_ACTION_HIGH;
    /// PointMass never self-terminates; the resident kernel resets at this fixed step cap.
    /// Defined from the in-kernel `PM_STEP_CAP` so the two cannot drift.
    const MAX_EPISODE_STEPS: usize = PM_STEP_CAP as usize;

    /// Build a resident PointMass for `num_envs` lanes with RNG `seed`. All lanes start "done",
    /// so the first [`Self::reset`] draws a fresh on-device init state per lane.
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

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step). No
    /// host read — the next `obs_packed_buffer`/`step_device` sees the fresh states.
    fn reset(&mut self) {
        let _ = self.try_reset_device();
    }

    fn try_reset(&mut self) -> GymnasiumResult<()> {
        self.try_reset_device()
    }

    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        family::observation_lease(self)
    }

    /// One checked resident step driven by a DEVICE `f32` action lease (`[N, 2]` thrust values,
    /// lane-major). The action payload stays on-device, but validation is synchronous: reusable
    /// validity flags cross to the host before physics launches. An invalid action therefore leaves
    /// resident state unchanged; a valid call still pays that validation readback. The differing
    /// per-dimension bounds remain immutable device data, and the transition signals/observation
    /// remain device leases.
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

/// The resident PointMass's kernels and layout: a packed `[N, 4]` `(x, y, vx, vy)` state, the
/// episode counter plus the step counter, a lane-major `[N, 2]` thrust action, and the `[N, 4]`
/// observation packed after each step. The step cap is the kernel's done signal, published as a
/// TimeLimit truncation because PointMass has no terminal state.
impl<R: CubeClBackend> ResidentFamily for ResidentPointMass<R> {
    type Runtime = R;
    type Params = PointMassParams;
    const STATE_DIM: usize = 4;
    const COUNTER_SLOTS: usize = 2;
    const ACTION: ActionValidationSpec = family::continuous_action(
        <Self as ResidentContinuousEnv<R>>::ACT_DIM,
        <Self as ResidentContinuousEnv<R>>::ACTION_LOW_PER_DIM,
        <Self as ResidentContinuousEnv<R>>::ACTION_HIGH_PER_DIM,
    );
    const OUTPUT_EXTENTS: &'static [(usize, &'static str)] = &[
        (
            <Self as ResidentContinuousEnv<R>>::OBS_DIM,
            "PointMass observation",
        ),
        (
            <Self as ResidentContinuousEnv<R>>::ACT_DIM,
            "PointMass action",
        ),
    ];
    const STEP: StepKernel = point_mass_autoreset_step::launch;
    const BOUNDARY: Boundary = Boundary::TimeLimit;
    const OBSERVATION: OutputPass = OutputPass {
        label: "PointMass observation allocation and pack",
        row: &[<Self as ResidentContinuousEnv<R>>::OBS_DIM],
        launch: OutputLaunch::Pack {
            kernel: pack_obs_point_mass::launch,
            units_per_lane: 1,
        },
    };
    const RESET_LABEL: &'static str = "PointMass reset allocation and launch";
    const UNCHECKED_STEP_LABEL: &'static str = "PointMass unchecked resident step launch";
    #[cfg(test)]
    const POST_COMMIT_LABEL: &'static str = "PointMass post-commit output boundary";

    fn from_core(core: ResidentCore<R>) -> Self {
        Self { core }
    }

    fn core(&self) -> &ResidentCore<R> {
        &self.core
    }

    fn core_mut(&mut self) -> &mut ResidentCore<R> {
        &mut self.core
    }
}

impl<R: CubeClBackend> ResidentPointMass<R> {
    /// Run one resident step without validation or flag readback.
    ///
    /// This is the genuinely resident/deferred-validation door. Physics, reward, autoreset, and
    /// packed observation stay on the selected device; this method performs no host
    /// validation or device-to-host readback. Transition outputs remain fresh so existing
    /// [`DeviceStep`] leases stay valid after later steps.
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
    /// has the actual contiguous `[self.num_envs(), Self::ACT_DIM]` `f32` extent and dtype
    /// described by its typed lease, contains only finite values in each inclusive per-dimension
    /// action interval (`[-1, 1]` for x and `[-2, 2]` for y), does not alias any environment-owned
    /// state or scratch allocation, and remains alive and unmodified for the launch. The typed
    /// lease metadata can itself be forged through its unsafe constructor, so the caller owns
    /// these raw-handle, shape, dtype, and value proofs. Violating them can bind foreign memory or
    /// propagate invalid values through physics.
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
