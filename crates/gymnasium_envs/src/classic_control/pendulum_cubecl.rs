//! A fully device-resident continuous Pendulum — the CONTINUOUS resident env
//! for on-device actor-critic collection (the continuous sibling of the resident CartPole). State
//! (`theta`, `theta_dot`) + a per-lane step counter live as device handles held across steps;
//! [`ResidentPendulum::step_device`] takes a CONTINUOUS `f32` torque action handle (straight
//! from an on-device policy) and runs physics + reward + step-cap autoreset on-device. Its checked
//! door synchronously reads reusable validation flags; [`ResidentPendulum::step_device_unchecked`]
//! omits that readback when the caller proves the action contract. [`ResidentContinuousEnv::obs_packed_buffer`]
//! emits `[N, 3] = [cos θ, sin θ, θ̇]`.
//!
//! Pendulum never self-terminates, so a lane resets at a fixed step cap (200) via the same
//! `done`-driven NextStep autoreset the CartPole uses; fresh init states are drawn on-device
//! (in-kernel murmur3).
//!
//! ANGLE SEMANTICS (the CPU/GPU crossing contract): this resident env keeps `theta` WRAPPED in
//! `[-π, π]` by a single conditional ±2π wrap each step (valid because the per-step change
//! `|θ̇·dt| ≤ 0.4 < π` — at most one wrap is ever needed, no `floor`), and computes the cost on
//! that stored, already-normalized angle. The CPU [`super::pendulum::PendulumEnv`] instead keeps
//! `theta` UNWRAPPED (accumulating, like the Python Gymnasium reference) and normalizes only
//! inside the reward. The two representations describe the SAME environment because every
//! consumer of the angle is representation-invariant: the observation trig-encodes it
//! (`cos`/`sin`), the dynamics consume only `sin θ`, and the reward squares the normalized angle
//! (even at the ±π seam, where the CPU's half-open `[-π, π)` and this env's closed `[-π, π]`
//! wrap ranges may land on opposite signs of the boundary). Crossing parity is pinned by
//! `cpu_and_gpu_pendulum_agree_across_pi_boundary_crossings` below.
//! Reset draws outside this interval are normalized through `atan2(sin θ, cos θ)` before
//! storage. This supports the full `reset_theta_bound` parameter domain while leaving in-range
//! draws unchanged, so the first live reward describes the angle represented by the observation.
//!
//! f32/wgpu → seed-stable + within-tolerance, not bit-exact (WGSL has no f64). Dynamic parameters
//! use the per-lane device buffer. Constructors admit lane counts against element/byte extents
//! and the u32 kernel-index limit; provider memory limits still apply.

use cubecl::prelude::*;
use cubecl::server::Handle;
use gymnasium_core::{CubeClBackend, CubeClBuffer, EnvParams, GymnasiumResult};

use super::pendulum_params as param_layout;
use super::pendulum_params::{PENDULUM_PARAM_COUNT, PendulumParams};

/// Pendulum's per-lane scene: the rod length comes from the lane's own parameters, so a lane
/// retargeted to a longer rod is drawn with one.
impl<R: CubeClBackend> super::resident::ResidentSceneEnv for ResidentPendulum<R> {
    fn lane_scenes(&self) -> GymnasiumResult<Vec<gymnasium_core::Scene>> {
        let observations = <Self as ResidentContinuousEnv<R>>::lane_observations(self)?;
        family::lane_scenes(
            &self.core,
            "Pendulum",
            Self::OBS_DIM,
            &observations,
            super::scene::pendulum_state,
            super::visual::pendulum_scene,
        )
    }
}

#[cfg(test)]
use super::resident::ResidentFailureStage;
use super::resident::family::{self, ResidentAction, ResidentFamily};
use super::resident::{
    ActionValidationSpec, DeviceStep, ResidentContinuousEnv, ResidentCore, autoreset_flag_index,
    catch_provider_panic, check_resident_params, hash_draw, launch_dims, validate_f32_buffer,
};

/// Units per cube (mirrors the CartPole resident block); bounds the cubecl thread count.
const PENDULUM_CUBE_BLOCK: u32 = 64;

/// The step cap at which the never-terminating Pendulum autoresets — Gymnasium's `Pendulum-v1`
/// `max_episode_steps`. Baked into the kernel AND re-exported as
/// [`ResidentContinuousEnv::MAX_EPISODE_STEPS`] from the SAME const (the resident MCC's pattern),
/// so the two can never drift. The kernel's done signal drives autoreset internally; the public
/// [`DeviceStep`] maps it to `truncated` because Pendulum has no terminal state. Derived from the
/// host env's [`super::pendulum::PENDULUM_MAX_EPISODE_STEPS`], so the resident cap and the
/// registered TimeLimit cannot drift apart either.
const PENDULUM_STEP_CAP: u32 = super::pendulum::PENDULUM_MAX_EPISODE_STEPS as u32;
const _: () = assert!(super::pendulum::PENDULUM_MAX_EPISODE_STEPS <= u32::MAX as u64);

/// Fully on-device Pendulum step WITH step-cap autoreset. A live lane steps the physics (torque
/// clamped to `[-2, 2]`, `θ̇` clamped to `[-8, 8]`) + the dense cost reward `-(θ² + 0.1·θ̇² +
/// 0.001·u²)` on the current (normalised) state; a lane whose autoreset flag is set (it hit the
/// 200-step cap last step) is RESET instead — fresh `θ` within `±reset_theta_bound` and `θ̇` within
/// `±reset_thetadot_bound` (by default `[-π, π]` and `[-1, 1]`) drawn on-device, `reward = 0`,
/// per-lane `episode` (counter slot 0) advanced + `step_count` (slot 1) zeroed. The flags follow
/// the counters in `counters` and each step stores the value it writes to its internal
/// `out_terminated`, so a K-step rollout resets capped lanes with ZERO host sync. The public
/// transition exposes that internal done signal as `truncated`.
#[cube(launch)]
// The π / 2π constants are baked as f32 literals: a `#[cube]` kernel compiles to WGSL and does not
// take `f32::consts::{PI, TAU}` (they don't expand through the macro), so the literal form is
// deliberate here.
#[expect(
    clippy::too_many_arguments,
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "a CubeCL kernel binds each buffer as its own argument, and its literals mirror the host oracle's digits"
)]
fn pendulum_autoreset_step(
    in_state: &Array<f32>,
    in_action: &Array<f32>,
    seed: u32,
    counters: &mut Array<u32>,
    params: &Array<f32>,
    out_state: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
) {
    // `in_state`/`out_state` are packed `[N, 2]` lane-major (lane `i`'s dims at
    // `state[i*2 + d]`, d = 0:theta, 1:theta_dot). `in_action` is `[N]`, so its len is N —
    // the correct loop bound now that state is 2·N long.
    if ABSOLUTE_POS < in_action.len() {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        // Per-lane parameters, one flat row of PENDULUM_PARAM_COUNT slots per lane. The indices
        // are the ones `pendulum_params` publishes; the host test pins them against the schema.
        let p = idx * PENDULUM_PARAM_COUNT;
        let flag = autoreset_flag_index(idx, out_reward.len(), 2);
        if counters[flag] == 1u32 {
            let ep = counters[idx * 2];
            let base = seed ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            let theta_bound = params[p + param_layout::IDX_RESET_THETA_BOUND];
            let thetadot_bound = params[p + param_layout::IDX_RESET_THETADOT_BOUND];
            let mut theta = hash_draw(base ^ 1u32, 0.0f32 - theta_bound, 2.0f32 * theta_bound);
            // A Dynamic reset bound can exceed pi. Restore the stored-angle invariant before
            // either reward evaluation or the live step's single-wrap update. Trig reduction
            // avoids cancellation in a large f32 quotient/product; ordinary draws stay exact.
            if theta.abs() > 3.14159265f32 {
                theta = theta.sin().atan2(theta.cos());
            }
            out_state[idx * 2] = theta;
            out_state[idx * 2 + 1] = hash_draw(
                base ^ 2u32,
                0.0f32 - thetadot_bound,
                2.0f32 * thetadot_bound,
            );
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            counters[flag] = 0u32;
            counters[idx * 2] = ep + 1u32;
            counters[idx * 2 + 1] = 0u32;
        } else {
            let g = params[p + param_layout::IDX_GRAVITY];
            let m = params[p + param_layout::IDX_MASS];
            let l = params[p + param_layout::IDX_LENGTH];
            let dt = params[p + param_layout::IDX_DT];
            let max_speed = params[p + param_layout::IDX_MAX_SPEED];
            let max_torque = params[p + param_layout::IDX_MAX_TORQUE];
            let pi = 3.14159265f32;
            let two_pi = 6.2831853f32;
            let theta = in_state[idx * 2];
            let theta_dot = in_state[idx * 2 + 1];
            let a0 = in_action[idx];
            let u = select(
                a0 < 0.0f32 - max_torque,
                0.0f32 - max_torque,
                select(a0 > max_torque, max_torque, a0),
            );
            // Cost on the current (already-normalised) state, mirroring gymnasium's Pendulum.
            let reward =
                0.0f32 - (theta * theta + 0.1f32 * theta_dot * theta_dot + 0.001f32 * u * u);
            let newthdot0 = theta_dot
                + (3.0f32 * g / (2.0f32 * l) * theta.sin() + 3.0f32 / (m * l * l) * u) * dt;
            let newthdot = select(
                newthdot0 < 0.0f32 - max_speed,
                0.0f32 - max_speed,
                select(newthdot0 > max_speed, max_speed, newthdot0),
            );
            // θ' = θ + θ̇'·dt, wrapped into [-π, π] with a single conditional (|Δθ| ≤ 0.4 ≤ 2π).
            let nth0 = theta + newthdot * dt;
            let nth1 = select(nth0 > pi, nth0 - two_pi, nth0);
            let nth = select(nth1 < 0.0f32 - pi, nth1 + two_pi, nth1);
            let sc = counters[idx * 2 + 1] + 1u32;
            out_state[idx * 2] = nth;
            out_state[idx * 2 + 1] = newthdot;
            let ended = select(sc >= PENDULUM_STEP_CAP, 1u32, 0u32);
            out_terminated[idx] = ended;
            out_reward[idx] = reward;
            counters[flag] = ended;
            counters[idx * 2 + 1] = sc;
        }
    }
}

/// Pack the resident state into one row-major `[N, 3]` obs buffer `[cos θ, sin θ, θ̇]` (the
/// gymnasium Pendulum observation), entirely on-device — the obs `Handle` a policy net wraps.
#[cube(launch)]
fn pack_obs_pendulum(state: &Array<f32>, out: &mut Array<f32>) {
    // `state` is packed `[N, 2]` lane-major: lane `i`'s dims at `state[i*2 + d]`,
    // d = 0:theta, 1:theta_dot. The launch grids over the N obs rows, so the guard is on
    // `out.len() / 3 == N` — expressed via the packed-state length `state.len() / 2 == N`.
    let n = state.len() / 2;
    if ABSOLUTE_POS < n {
        let i = ABSOLUTE_POS;
        let theta = state[i * 2];
        let theta_dot = state[i * 2 + 1];
        let base = i * 3;
        out[base] = theta.cos();
        out[base + 1] = theta.sin();
        out[base + 2] = theta_dot;
    }
}

/// A device-resident batched continuous Pendulum on CubeCL runtime `R` — the continuous resident
/// collector env. State (`theta`, `theta_dot`, and the per-lane counters) lives as device handles held across
/// steps; [`Self::step_device`] runs one on-device step (physics + dense reward + step-cap
/// autoreset) driven by a CONTINUOUS `f32` action lease, and
/// [`ResidentContinuousEnv::obs_packed_buffer`] emits the
/// `[N, 3]` cos/sin/θ̇ observation without an observation host round-trip. The checked action door
/// still reads validation flags; the continuous analogue of
/// [`super::cart_pole_cubecl::ResidentCartPole`] (whose action is a discrete `u32`).
///
/// f32/wgpu → seed-stable + within-tolerance, not bit-exact. Lane counts must pass the
/// constructor's checked extents and the u32 kernel-index limit; provider memory limits apply.
#[derive(Debug)]
pub struct ResidentPendulum<R: CubeClBackend> {
    /// Shared resident plumbing: the packed `[N, 2]` lane-major state (lane `i`'s dims at
    /// `state[i*2 + d]`, d = 0:theta, 1:theta_dot), the `done`/`episode` autoreset flags and the RNG
    /// seed. Packing the two per-dim arrays into one buffer drops the autoreset kernel's
    /// storage-buffer count toward the adapter's per-stage limit (see `ResidentCore::counters`;
    /// native Vulkan allowed the 12-buffer per-dim form).
    /// The per-lane step counter that drives the 200-step-cap autoreset lives in this core's
    /// merged counter buffer, in slot 1.
    core: ResidentCore<R>,
}

/// [`ResidentPendulum`] on CubeCL's WGPU runtime (feature `cubecl-wgpu`).
#[cfg(feature = "cubecl-wgpu")]
pub type WgpuResidentPendulum = ResidentPendulum<cubecl::wgpu::WgpuRuntime>;

/// [`ResidentPendulum`] on CubeCL's CPU runtime (feature `cubecl-cpu`): the same kernels JIT-compiled
/// through MLIR/LLVM and run on host threads.
#[cfg(feature = "cubecl-cpu")]
pub type CpuResidentPendulum = ResidentPendulum<cubecl::cpu::CpuRuntime>;

impl<R: CubeClBackend> ResidentPendulum<R> {
    /// Build on the default device selector, retaining the original panic-on-invalid-config
    /// constructor for compatibility.
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    pub fn new(num_envs: usize, seed: u64) -> Self {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident Pendulum configuration: {error}"))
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
    /// [`PendulumParams`].
    pub fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self> {
        Self::try_new_with_params_on(num_envs, seed, PendulumParams::defaults(), device)
    }

    /// Fallible constructor that gives every lane an explicit parameter set.
    ///
    /// The parameters are the same [`PendulumParams`] the host environment takes, cast once to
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
        params: PendulumParams,
        device: R::Device,
    ) -> GymnasiumResult<Self> {
        check_resident_params(&params)?;
        validate_f32_buffer(num_envs, Self::OBS_DIM, "Pendulum observation")?;
        let (low, high) = <Self as ResidentContinuousEnv<R>>::action_bounds()?;
        let core = ResidentCore::try_new_on(
            num_envs,
            2,
            2,
            &params.to_f32_values(),
            seed,
            device,
            ActionValidationSpec::Continuous { low, high },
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
    pub fn set_params(&mut self, params: PendulumParams) -> GymnasiumResult<()> {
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
    pub fn set_lane_params(&mut self, lane: usize, params: PendulumParams) -> GymnasiumResult<()> {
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
    pub fn set_lanes_params(&mut self, updates: &[(usize, PendulumParams)]) -> GymnasiumResult<()> {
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

    /// Launch one on-device autoreset step from an already-on-device `f32` action handle (`[N]`
    /// f32 bytes), advance the resident state + `done` in place, and return this transition's
    /// reward/terminated/truncated/first device signals.
    fn launch_step_handle(&mut self, action_h: Handle) -> GymnasiumResult<DeviceStep<R>> {
        // The shared plumbing (output-buffer alloc, grid dimensioning, state+done commit,
        // `DeviceStep` assembly) lives in [`ResidentCore::step`]; only this kernel call — with the
        // The ONE packed `[N, 2]` lane-major output buffer and the merged counter buffer
        // together keep the kernel at 7 arrays, including the per-lane parameter buffer; CubeCL
        // adds its read-only metadata binding, so the pipeline needs 8 storage buffers per stage,
        // WebGPU's default limit (see `StepBuffers`).
        let n = self.core.num_envs;
        let step = self
            .core
            // SAFETY: each extent is the element count its handle holds. `ResidentCore::step` sizes
            // the `StepBuffers` for this env's N lanes of 2 state values, `counter_len` counters
            // and `PENDULUM_PARAM_COUNT` parameters per lane, and both `launch_step_handle` callers
            // (the all-lanes reset and `step_device_unchecked`) pass an exact `[N, 1]` action.
            .step(PENDULUM_CUBE_BLOCK, move |client, cubes, dim, b| unsafe {
                pendulum_autoreset_step::launch::<R>(
                    client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(b.in_state.clone(), n * 2),
                    ArrayArg::from_raw_parts(action_h, n),
                    b.seed,
                    ArrayArg::from_raw_parts(b.counters.clone(), b.counter_len),
                    ArrayArg::from_raw_parts(b.params.clone(), n * PENDULUM_PARAM_COUNT),
                    ArrayArg::from_raw_parts(b.out_state.clone(), n * 2),
                    ArrayArg::from_raw_parts(b.out_terminated.clone(), n),
                    ArrayArg::from_raw_parts(b.out_reward.clone(), n),
                );
            })?;
        #[cfg(test)]
        let step = self
            .core
            .finish_family_step(step, "Pendulum post-commit output boundary")?;
        // Pendulum has no terminal state. The kernel's done signal is solely the 200-step
        // TimeLimit boundary retained by `ResidentCore` for NextStep autoreset.
        let truncated = step.terminated.clone();
        Ok(step.with_end_flags(self.core.zero_flags(), truncated))
    }

    /// The CURRENT resident state as one row-major `[N, 3]` device obs buffer `[cos θ, sin θ, θ̇]`,
    /// packed on-device via `pack_obs_pendulum` — no host read. A fresh buffer independent of the
    /// resident state, so reading it never blocks a later step.
    ///
    /// Private producer detail: consumers take the typed
    /// [`ResidentContinuousEnv::obs_packed_buffer`] lease, which attaches the shape/dtype/device
    /// this bare handle cannot carry.
    fn obs_packed_handle(&self) -> GymnasiumResult<Handle> {
        catch_provider_panic("Pendulum observation allocation and pack", || {
            let client = self.core.client();
            let n = self.core.num_envs;
            let obs_dim = <Self as ResidentContinuousEnv<R>>::OBS_DIM;
            let out = client.empty(n * obs_dim * size_of::<f32>());
            let (cubes, dim) = launch_dims(&client, n as u32, PENDULUM_CUBE_BLOCK);
            // SAFETY: the resident state holds N·2 values and `out` was just allocated above for
            // the N·`OBS_DIM` values the launch writes.
            unsafe {
                pack_obs_pendulum::launch::<R>(
                    &client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(self.core.state.clone(), n * 2),
                    ArrayArg::from_raw_parts(out.clone(), n * obs_dim),
                );
            }
            Ok(out)
        })
    }

    /// Reset every lane to a fresh on-device init state WITHOUT any host read — the browser-safe
    /// counterpart of [`ResidentContinuousEnv::reset`] (mirrors the resident CartPole's
    /// `reset_device`). `launch_step` advances the resident state on-device (autoreset with every
    /// lane `done`) and the returned transition handles are dropped, so nothing crosses to the
    /// host and this never triggers the wasm-unsafe blocking `read_one_unchecked`. A wasm caller
    /// reads the fresh state later via [`ResidentContinuousEnv::obs_packed_buffer`].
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

impl<R: CubeClBackend> ResidentContinuousEnv<R> for ResidentPendulum<R> {
    /// Pendulum observation dimensionality (`[cos θ, sin θ, θ̇]`).
    const OBS_DIM: usize = 3;
    /// Continuous action dimensionality (a single torque).
    const ACT_DIM: usize = 1;
    /// Per-dimension action bounds (torque in `[-2, 2]`), from the parameter schema's default
    /// `max_torque`, which is `Static` for a resident env.
    const ACTION_LOW: f32 = -param_layout::DEFAULT_MAX_TORQUE;
    const ACTION_HIGH: f32 = param_layout::DEFAULT_MAX_TORQUE;
    const ACTION_LOW_PER_DIM: &'static [f32] = &[-param_layout::DEFAULT_MAX_TORQUE];
    const ACTION_HIGH_PER_DIM: &'static [f32] = &[param_layout::DEFAULT_MAX_TORQUE];
    /// Pendulum never self-terminates; the resident kernel resets at this fixed step cap. Defined
    /// from the in-kernel `PENDULUM_STEP_CAP` so the two cannot drift (see that const for the
    /// host-side mirroring that depends on the identity).
    const MAX_EPISODE_STEPS: usize = PENDULUM_STEP_CAP as usize;

    /// Build a resident Pendulum for `num_envs` lanes with RNG `seed`. All lanes start "done", so
    /// the first [`Self::reset`] draws a fresh on-device init state per lane.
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
        // SAFETY: `obs_packed_handle` allocates its output from THIS env's own
        // `self.core.client()`, whose selector is `self.core.device()` — the device recorded.
        unsafe {
            family::fresh_output_lease(&self.core, vec![self.core.num_envs, Self::OBS_DIM], || {
                self.obs_packed_handle()
            })
        }
    }

    /// One checked resident step driven by a DEVICE `f32` action lease (`[N, 1]` torque values).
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

impl<R: CubeClBackend> ResidentFamily for ResidentPendulum<R> {
    type Runtime = R;
    type Params = PendulumParams;
    const ACTION: ResidentAction = ResidentAction::Continuous {
        act_dim: <Self as ResidentContinuousEnv<R>>::ACT_DIM,
    };
    const OBSERVATION_ROW: &'static [usize] = &[<Self as ResidentContinuousEnv<R>>::OBS_DIM];
    const RESET_LABEL: &'static str = "Pendulum reset allocation and launch";
    const UNCHECKED_STEP_LABEL: &'static str = "Pendulum unchecked resident step launch";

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
}

impl<R: CubeClBackend> ResidentPendulum<R> {
    /// Run one resident step without validation or flag readback.
    ///
    /// This is the genuinely resident/deferred-validation door. Physics, termination, reward,
    /// autoreset, and packed observation stay on the selected device; this method performs
    /// no host validation or device-to-host readback. Transition outputs remain fresh so existing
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
    /// action interval, does not alias any environment-owned state or scratch allocation, and
    /// remains alive and unmodified for the launch. The typed lease metadata can itself be forged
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classic_control::pendulum::{PendulumConfig, PendulumEnv, PendulumState};
    use gymnasium_core::{DeviceDType, Env};
    use std::f64::consts::{PI, TAU};
    // One runtime per feature profile: WGPU when enabled, else CubeCL CPU; the feature matrix
    // runs both.
    #[cfg(feature = "cubecl-wgpu")]
    type Rt = cubecl::wgpu::WgpuRuntime;
    #[cfg(not(feature = "cubecl-wgpu"))]
    type Rt = cubecl::cpu::CpuRuntime;
    type Lease = CubeClBuffer<Rt>;
    type TestEnv = ResidentPendulum<Rt>;

    /// Read a `[len]`/`[N, D]` f32 device lease back to the host.
    fn read_f32(client: &ComputeClient<Rt>, lease: GymnasiumResult<Lease>) -> Vec<f32> {
        f32::from_bytes(
            &client.read_one_unchecked(lease.expect("typed resident lease").into_handle()),
        )
        .to_vec()
    }

    /// One resident step through the public typed door, from a host torque.
    fn gpu_step(env: &mut TestEnv, torque: f32) -> DeviceStep<Rt> {
        let client = env.core.client();
        let handle = client.create_from_slice(f32::as_bytes(&[torque]));
        // SAFETY: the handle was just allocated by this env's own client, whose selector is
        // `env.core.device()`.
        let action = unsafe {
            Lease::try_from_handle(
                handle,
                vec![1, TestEnv::ACT_DIM],
                DeviceDType::F32,
                env.core.device().clone(),
            )
        }
        .expect("typed torque lease");
        env.step_device(action).expect("typed resident step")
    }

    /// The signed minimal angular distance between two angles (result in `[-π, π)`).
    fn angular_distance(a: f64, b: f64) -> f64 {
        (a - b + PI).rem_euclid(TAU) - PI
    }

    /// CPU/GPU Pendulum ANGLE-SEMANTICS contract, pinned across ±π boundary crossings.
    ///
    /// The two implementations deliberately REPRESENT the angle differently:
    /// - CPU ([`PendulumEnv`], f64): `theta` is UNWRAPPED — it accumulates across steps exactly
    ///   like the Python Gymnasium reference; only the reward normalizes it into `[-π, π)` via
    ///   `angle_normalize`.
    /// - GPU ([`ResidentPendulum`], f32): `theta` is kept WRAPPED in `[-π, π]` by a single
    ///   conditional ±2π wrap each step (valid because `|θ̇·dt| ≤ 0.4 < π`), and the reward uses
    ///   the stored (already-normalized) angle directly.
    ///
    /// The contract: both are the SAME environment because every consumer of the angle is
    /// representation-invariant — the observation trig-encodes it (`cos`/`sin` are 2π-periodic),
    /// the dynamics consume it only through `sin θ`, and the reward squares the normalized angle
    /// (even at the ±π seam, where the CPU's half-open `[-π, π)` and the GPU's closed `[-π, π]`
    /// wrap ranges can land on opposite signs of the same boundary angle). This test drives both
    /// implementations from the same state through the same torque schedule ACROSS repeated ±π
    /// crossings in both directions and asserts per-step observation, reward, and
    /// angle-modulo-2π agreement within f32/f64 cross-precision tolerance, plus the GPU's wrapped
    /// invariant itself. It pins current behavior — a parity regression in either implementation
    /// (e.g. a wrap at the wrong boundary, a double wrap, or a reward on unnormalized state)
    /// breaks it loudly.
    #[test]
    fn cpu_and_gpu_pendulum_agree_across_pi_boundary_crossings() {
        // Both directions of the seam: start just below +π moving up, and just above -π moving
        // down. 60 steps stay under the 200-step cap, so no autoreset interferes.
        for (theta0, thetadot0) in [(3.1f32, 1.0f32), (-3.1f32, -1.0f32)] {
            // GPU lane engineered mid-episode at the chosen state (done = 0 skips the on-device
            // init draw; step_count is fresh-all-0 from construction).
            let mut gpu = TestEnv::new(1, 9);
            let client = gpu.core.client();
            gpu.core.state = client.create_from_slice(f32::as_bytes(&[theta0, thetadot0]));
            gpu.core.engineer_mid_episode(&[0u32, 0u32]);

            // CPU env pinned to the identical initial state.
            let mut cpu = PendulumEnv::new(
                PendulumConfig::default().with_initial_state(PendulumState::new(
                    f64::from(theta0),
                    f64::from(thetadot0),
                )),
            )
            .expect("valid CPU Pendulum config");
            cpu.reset().expect("CPU Pendulum reset");

            // Deterministic torque schedule inside the [-2, 2] action domain, including both
            // bounds (the GPU rejects out-of-domain device actions instead of clamping, so the
            // clamp-parity domain is exactly [-2, 2]).
            let torques = [0.0f32, 1.5, -2.0, 0.5, -1.0, 2.0];

            let mut crossings = 0usize;
            let mut prev_winding = ((f64::from(theta0) + PI) / TAU).floor();
            let (mut max_obs_delta, mut max_reward_delta, mut max_angle_delta) = (0f64, 0f64, 0f64);
            for step_index in 0..60 {
                let torque = torques[step_index % torques.len()];

                let gpu_transition = gpu_step(&mut gpu, torque);
                let gpu_obs = read_f32(&client, gpu_transition.observation_buffer());
                let gpu_reward = read_f32(&client, gpu_transition.reward_buffer())[0];
                let gpu_theta = f64::from(
                    f32::from_bytes(&client.read_one_unchecked(gpu.core.state.clone()))[0],
                );

                let cpu_transition = cpu
                    .step(PendulumEnv::action(torque).expect("torque tensor"))
                    .expect("CPU Pendulum step");
                let cpu_obs = cpu_transition
                    .observation
                    .as_slice_memory_order()
                    .expect("contiguous CPU observation");
                let cpu_state = cpu.state().expect("CPU Pendulum state after step");

                // The GPU's wrapped-angle invariant: a single conditional wrap must keep the
                // stored angle inside [-π, π] (up to f32(π) rounding above π itself).
                assert!(
                    gpu_theta.abs() <= PI + 1e-6,
                    "GPU theta {gpu_theta} left the wrapped [-π, π] range at step {step_index}"
                );

                // Same angle modulo 2π (the representation-invariant comparison; the CPU state is
                // unwrapped, so compare through the minimal angular distance).
                let angle_delta = angular_distance(cpu_state.theta, gpu_theta).abs();
                // Identical observation encoding and reward within cross-precision tolerance.
                let obs_delta = (0..3)
                    .map(|d| (f64::from(cpu_obs[d]) - f64::from(gpu_obs[d])).abs())
                    .fold(0f64, f64::max);
                let reward_delta = (f64::from(cpu_transition.reward) - f64::from(gpu_reward)).abs();
                max_angle_delta = max_angle_delta.max(angle_delta);
                max_obs_delta = max_obs_delta.max(obs_delta);
                max_reward_delta = max_reward_delta.max(reward_delta);

                let winding = ((cpu_state.theta + PI) / TAU).floor();
                if winding != prev_winding {
                    crossings += 1;
                    prev_winding = winding;
                }
            }

            println!(
                "pendulum parity from ({theta0}, {thetadot0}): {crossings} crossings, \
                 max deltas: angle {max_angle_delta:.3e}, obs {max_obs_delta:.3e}, \
                 reward {max_reward_delta:.3e}"
            );
            // The run must actually exercise the seam, in this direction, repeatedly.
            assert!(
                crossings >= 2,
                "torque schedule from ({theta0}, {thetadot0}) must cross ±π at least twice, got \
                 {crossings}"
            );
            // Cross-precision parity bounds: >100x above the deltas measured on the wgpu runtime
            // (angle ≤ 8.2e-7, obs ≤ 3.3e-6, reward ≤ 5.8e-6 over 60 steps, both directions), and
            // orders of magnitude below any real crossing defect (a wrong wrap shifts the reward
            // by up to 2π·|θ| ≈ 39 and the angle by 2π).
            assert!(
                max_angle_delta < 5e-4,
                "CPU/GPU angle (mod 2π) diverged: {max_angle_delta}"
            );
            assert!(
                max_obs_delta < 5e-4,
                "CPU/GPU observation diverged: {max_obs_delta}"
            );
            assert!(
                max_reward_delta < 5e-3,
                "CPU/GPU reward diverged: {max_reward_delta}"
            );
        }
    }
}
