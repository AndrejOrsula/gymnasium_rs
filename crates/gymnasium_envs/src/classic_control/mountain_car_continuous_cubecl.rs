//! A fully device-resident continuous MountainCar — the SECOND continuous
//! resident env (after the resident Pendulum), so a Burn policy net can drive continuous collection
//! fully on-device on a genuinely different task (sparse-reward energy-pumping, not dense
//! stabilisation). State (`position`, `velocity`) + a per-lane step counter live as device handles
//! held across steps; [`ResidentMountainCarContinuous::step_device`] takes a CONTINUOUS `f32`
//! force action handle and runs physics + reward + autoreset on-device. Its checked door
//! synchronously reads reusable validation flags; [`ResidentMountainCarContinuous::step_device_unchecked`]
//! omits that readback when the caller proves the action contract.
//! [`ResidentContinuousEnv::obs_packed_buffer`] emits `[N, 2] = [position, velocity]`
//! (the observation IS the state, unlike Pendulum's `[cos θ, sin θ, θ̇]`).
//!
//! Autoreset fires on EITHER a true goal termination (`position ≥ 0.45 ∧ velocity ≥ goal_velocity`)
//! OR the 999-step cap (Gymnasium's `MountainCarContinuous` `max_episode_steps`) — the same
//! `done`-driven NextStep autoreset the resident Pendulum/CartPole use; fresh init states
//! (`position ∈ [reset_low, reset_high)`, by default `[-0.6, -0.4)`; `velocity = 0`) are drawn
//! on-device via the shared in-kernel murmur3.
//! Transition signals preserve Gymnasium's boundary distinction: reaching the goal sets
//! `terminated`, while the 999-step TimeLimit sets `truncated`. Classification stays on-device.
//!
//! Physics mirrors the CPU [`super::mountain_car_continuous::MountainCarContinuousEnv`] exactly,
//! but in f32 (WGSL has no f64): the force is clipped to `[-1, 1]` before the dynamics while the
//! `-0.1·a²` reward penalty uses the RAW action, and the left-wall inelastic stop zeroes a
//! still-negative velocity at `position == -1.2`. f32 on every runtime → seed-stable + within-tolerance of an
//! f32 scalar oracle, not bit-exact. Constructors check element/byte extents and the u32 index
//! limit; kernels tile across a `CubeCount` grid, and provider memory limits still apply.

use cubecl::prelude::*;
use cubecl::server::Handle;
use gymnasium_core::{CubeClBackend, CubeClBuffer, EnvParams, GymnasiumResult};

use super::mountain_car_continuous_params as param_layout;
use super::mountain_car_continuous_params::{
    MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT, MountainCarContinuousParams,
};

/// MountainCarContinuous's per-lane scene: the hill, the car, and the lane's own goal position.
impl<R: CubeClBackend> super::resident::ResidentSceneEnv for ResidentMountainCarContinuous<R> {
    fn lane_scenes(&self) -> GymnasiumResult<Vec<gymnasium_core::Scene>> {
        let observations = <Self as ResidentContinuousEnv<R>>::lane_observations(self)?;
        family::lane_scenes(
            &self.core,
            "MountainCarContinuous",
            Self::OBS_DIM,
            &observations,
            super::scene::mountain_car_continuous_state,
            super::visual::mountain_car_continuous_scene,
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

/// Units per cube (mirrors the resident Pendulum block); bounds the cubecl thread count.
const MCC_CUBE_BLOCK: u32 = 64;

/// The step cap at which a non-terminating lane autoresets — Gymnasium's
/// `MountainCarContinuous` `max_episode_steps`. Baked into the kernel, and derived from the host
/// env's [`super::mountain_car_continuous::MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS`] so the
/// resident cap and the registered TimeLimit cannot drift apart.
const MCC_STEP_CAP: u32 =
    super::mountain_car_continuous::MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS as u32;
const _: () = assert!(
    super::mountain_car_continuous::MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS <= u32::MAX as u64
);

/// Fully on-device continuous MountainCar step WITH autoreset. A live lane steps the physics (force
/// clipped to `[-1, 1]`, velocity clamped to `[-0.07, 0.07]`, position clamped to `[-1.2, 0.6]` with
/// the left-wall inelastic stop) + the reward (`+100` on a goal terminal, always minus `0.1·a²` on
/// the RAW action); a lane whose autoreset flag is set (it terminated / hit the step cap last
/// step) is RESET instead — fresh `position` in the lane's `[reset_low, reset_high)` (by default
/// `[-0.6, -0.4)`), `velocity = 0` drawn on-device, `reward = 0`, per-lane `episode` (counter
/// slot 0) advanced + `step_count` (slot 1) zeroed. The flags follow the counters in `counters`
/// and each step stores the value it writes to `out_terminated`, so a K-step rollout resets ended
/// lanes with ZERO host sync.
#[cube(launch)]
#[expect(
    clippy::too_many_arguments,
    reason = "a CubeCL kernel binds each buffer as its own argument"
)]
fn mcc_autoreset_step(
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
    // `state[i*2 + d]`, d = 0:position, 1:velocity). `in_action` is `[N]`, so its len is N —
    // the correct loop bound now that state is 2·N long.
    if ABSOLUTE_POS < in_action.len() {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        // Per-lane parameters, one flat row of MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT slots per
        // lane. The indices are the ones `mountain_car_continuous_params` publishes; the host
        // test pins them against the schema.
        let p = idx * MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT;
        let flag = autoreset_flag_index(idx, out_reward.len(), 2);
        if counters[flag] == 1u32 {
            // RESET PATH: draw a fresh init state on-device (position in the reset range,
            // velocity 0).
            let ep = counters[idx * 2];
            let base = seed ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            let reset_low = params[p + param_layout::IDX_RESET_LOW];
            out_state[idx * 2] = hash_draw(
                base ^ 1u32,
                reset_low,
                params[p + param_layout::IDX_RESET_HIGH] - reset_low,
            );
            out_state[idx * 2 + 1] = 0.0f32;
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            counters[flag] = 0u32;
            counters[idx * 2] = ep + 1u32;
            counters[idx * 2 + 1] = 0u32;
        } else {
            let power = params[p + param_layout::IDX_POWER];
            let gravity = params[p + param_layout::IDX_GRAVITY];
            let goal_pos = params[p + param_layout::IDX_GOAL_POSITION];
            let goal_velocity = params[p + param_layout::IDX_GOAL_VELOCITY];
            let min_pos = params[p + param_layout::IDX_MIN_POSITION];
            let max_pos = params[p + param_layout::IDX_MAX_POSITION];
            let max_speed = params[p + param_layout::IDX_MAX_SPEED];
            let min_action = params[p + param_layout::IDX_MIN_ACTION];
            let max_action = params[p + param_layout::IDX_MAX_ACTION];

            let position = in_state[idx * 2];
            let velocity = in_state[idx * 2 + 1];
            let a0 = in_action[idx];
            // Force clipped into the action bounds before the dynamics (the reward penalty below
            // deliberately uses the RAW a0, so the clip and the penalty see different values).
            let force = select(
                a0 < min_action,
                min_action,
                select(a0 > max_action, max_action, a0),
            );

            // velocity' = clamp(velocity + force·power - gravity·cos(3·position), ±max_speed)
            let newvel0 = velocity + force * power - gravity * (3.0f32 * position).cos();
            let newvel1 = select(
                newvel0 < 0.0f32 - max_speed,
                0.0f32 - max_speed,
                select(newvel0 > max_speed, max_speed, newvel0),
            );

            // position' = clamp(position + velocity', [min_pos, max_pos])
            let newpos0 = position + newvel1;
            let newpos1 = select(
                newpos0 < min_pos,
                min_pos,
                select(newpos0 > max_pos, max_pos, newpos0),
            );

            // Left-wall inelastic stop: at position == min_pos a still-negative velocity is zeroed
            // (expressed as nested selects — no boolean `&&` in the kernel).
            let vel_if_wall = select(newvel1 < 0.0f32, 0.0f32, newvel1);
            let newvel = select(newpos1 <= min_pos, vel_if_wall, newvel1);

            // Goal termination: position ≥ goal_pos ∧ velocity ≥ goal_velocity (post-stop velocity).
            let term_if_pos = select(newvel >= goal_velocity, 1u32, 0u32);
            let goal = select(newpos1 >= goal_pos, term_if_pos, 0u32);

            let sc = counters[idx * 2 + 1] + 1u32;
            let capped = select(sc >= MCC_STEP_CAP, 1u32, 0u32);
            // `done` drives the next-step autoreset (goal OR cap); the `+100` bonus is the GOAL
            // terminal only — a step-cap truncation carries no bonus.
            let done = select(goal == 1u32, 1u32, capped);
            let goal_bonus = select(goal == 1u32, 100.0f32, 0.0f32);
            let reward = goal_bonus - a0 * a0 * 0.1f32;

            out_state[idx * 2] = newpos1;
            out_state[idx * 2 + 1] = newvel;
            out_terminated[idx] = done;
            out_reward[idx] = reward;
            counters[flag] = done;
            counters[idx * 2 + 1] = sc;
        }
    }
}

/// Pack the resident state into one row-major `[N, 2]` obs buffer `[position, velocity]` (the
/// gymnasium MountainCarContinuous observation IS the state), entirely on-device.
#[cube(launch)]
fn pack_obs_mcc(state: &Array<f32>, out: &mut Array<f32>) {
    // `state` is packed `[N, 2]` lane-major: lane `i`'s dims at `state[i*2 + d]`,
    // d = 0:position, 1:velocity. The gymnasium MountainCarContinuous observation IS the state,
    // so this is a straight per-lane copy into the FRESH `[N, 2]` obs buffer.
    let n = state.len() / 2;
    if ABSOLUTE_POS < n {
        let i = ABSOLUTE_POS;
        let base = i * 2;
        out[base] = state[i * 2];
        out[base + 1] = state[i * 2 + 1];
    }
}

/// Split the autoreset kernel's internal `done = goal || cap` signal into Gymnasium's public
/// terminated/truncated channels, and pack the post-step observation, without adding storage
/// buffers to that kernel, which already binds 7 arrays plus CubeCL's metadata buffer. The
/// post-step state identifies a goal and the retained step counter identifies the cap. A goal on
/// the capped step reports both, matching Gymnasium's TimeLimit, which sets `truncated` at the
/// budget whatever the inner environment reported.
///
/// Packing here saves the step a separate `pack_obs_mcc` launch over the same lanes. The kernel
/// binds 7 arrays plus the metadata buffer: 8 storage buffers, WebGPU's default per-stage limit.
#[cube(launch)]
fn classify_and_pack_mcc(
    state: &Array<f32>,
    done: &Array<u32>,
    counters: &Array<u32>,
    params: &Array<f32>,
    out_terminated: &mut Array<u32>,
    out_truncated: &mut Array<u32>,
    out_obs: &mut Array<f32>,
) {
    if ABSOLUTE_POS < done.len() {
        let idx = ABSOLUTE_POS;
        // The goal test MUST read the same two slots the step kernel reads. A baked copy here
        // would disagree with the kernel's own `done` the moment a lane was retargeted, and the
        // environment would report a step-cap truncation for an episode that reached its goal.
        let p = idx * MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT;
        let position = state[idx * 2];
        let velocity = state[idx * 2 + 1];
        let velocity_ok = select(
            velocity >= params[p + param_layout::IDX_GOAL_VELOCITY],
            1u32,
            0u32,
        );
        let goal = select(
            position >= params[p + param_layout::IDX_GOAL_POSITION],
            velocity_ok,
            0u32,
        );
        let ended_at_goal = select(done[idx] == 1u32, goal, 0u32);
        // A lane that stepped keeps its step count until the next launch resets it, so the cap
        // is still visible here.
        let capped = select(counters[idx * 2 + 1] >= MCC_STEP_CAP, 1u32, 0u32);
        out_terminated[idx] = ended_at_goal;
        out_truncated[idx] = select(
            done[idx] == 1u32,
            select(ended_at_goal == 1u32, capped, 1u32),
            0u32,
        );
        // The observation IS the state: the same per-lane copy `pack_obs_mcc` makes, into the
        // FRESH `[N, 2]` obs buffer.
        out_obs[idx * 2] = position;
        out_obs[idx * 2 + 1] = velocity;
    }
}

/// A device-resident batched continuous MountainCar on CubeCL runtime `R` — the second continuous
/// resident collector env. State (`position`, `velocity`, and the per-lane counters) lives as device handles held
/// across steps; [`Self::step_device`] runs one on-device step (physics + reward + goal/step-cap
/// autoreset) driven by a CONTINUOUS `f32` force lease, and
/// [`ResidentContinuousEnv::obs_packed_buffer`] emits the
/// `[N, 2]` `[position, velocity]` observation without an observation host round-trip. The checked
/// action door still reads reusable validation flags. Implements
/// [`ResidentContinuousEnv`], so oniro's resident SAC/PPO/TD-MPC2 trainers are monomorphised over it
/// exactly as over [`super::pendulum_cubecl::ResidentPendulum`].
///
/// f32 on every runtime → seed-stable + within-tolerance, not bit-exact. Constructors check lane extents
/// and the u32 index limit; provider memory limits still apply.
#[derive(Debug)]
pub struct ResidentMountainCarContinuous<R: CubeClBackend> {
    /// Shared resident plumbing: the packed `[N, 2]` lane-major state (lane `i`'s dims at
    /// `state[i*2 + d]`, d = 0:position, 1:velocity), the `done`/`episode` autoreset flags and the
    /// RNG seed. Packing the two per-dim arrays into one buffer drops the autoreset kernel's
    /// storage-buffer count toward the adapter's per-stage limit (see `ResidentCore::counters`;
    /// native Vulkan allowed the 12-buffer per-dim form).
    /// The per-lane step counter that drives the 999-step-cap autoreset lives in this core's
    /// merged counter buffer, in slot 1.
    core: ResidentCore<R>,
}

/// [`ResidentMountainCarContinuous`] on CubeCL's WGPU runtime (feature `cubecl-wgpu`).
#[cfg(feature = "cubecl-wgpu")]
pub type WgpuResidentMountainCarContinuous =
    ResidentMountainCarContinuous<cubecl::wgpu::WgpuRuntime>;

/// [`ResidentMountainCarContinuous`] on CubeCL's CPU runtime (feature `cubecl-cpu`): the same kernels JIT-compiled
/// through MLIR/LLVM and run on host threads.
#[cfg(feature = "cubecl-cpu")]
pub type CpuResidentMountainCarContinuous = ResidentMountainCarContinuous<cubecl::cpu::CpuRuntime>;

impl<R: CubeClBackend> ResidentMountainCarContinuous<R> {
    /// Build on the default device selector, retaining the original panic-on-invalid-config
    /// constructor for compatibility.
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    pub fn new(num_envs: usize, seed: u64) -> Self {
        Self::try_new(num_envs, seed).unwrap_or_else(|error| {
            panic!("invalid resident MountainCarContinuous configuration: {error}")
        })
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
    /// [`MountainCarContinuousParams`].
    pub fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self> {
        Self::try_new_with_params_on(
            num_envs,
            seed,
            MountainCarContinuousParams::defaults(),
            device,
        )
    }

    /// Fallible constructor that gives every lane an explicit parameter set.
    ///
    /// The parameters are the same [`MountainCarContinuousParams`] the host environment takes,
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
        params: MountainCarContinuousParams,
        device: R::Device,
    ) -> GymnasiumResult<Self> {
        check_resident_params(&params)?;
        validate_f32_buffer(num_envs, Self::OBS_DIM, "MountainCarContinuous observation")?;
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
    pub fn set_params(&mut self, params: MountainCarContinuousParams) -> GymnasiumResult<()> {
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
        params: MountainCarContinuousParams,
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
        updates: &[(usize, MountainCarContinuousParams)],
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

    /// Launch one on-device autoreset step from an already-on-device `f32` action handle (`[N]`
    /// f32 bytes), advance the resident state + `done` in place, and return this transition's
    /// reward/terminated/truncated/first device signals plus its fresh packed `[N, 2]`
    /// observation (a reset discards all of them).
    fn launch_step_handle(&mut self, action_h: Handle) -> GymnasiumResult<DeviceStep<R>> {
        // The shared plumbing (output-buffer alloc, grid dimensioning, state+done commit,
        // `DeviceStep` assembly) lives in [`ResidentCore::step`]; only this kernel call — with the
        // step-cap counter shares the core's merged counter buffer, which with the ONE packed
        // `[N, 2]` lane-major output buffer keeps the kernel at 7 arrays, including the per-lane
        // parameter buffer; CubeCL adds its read-only metadata binding, so the pipeline needs 8
        // storage buffers per stage, WebGPU's default limit (see `StepBuffers`).
        let n = self.core.num_envs;
        let step = self
            .core
            // SAFETY: each extent is the element count its handle holds. `ResidentCore::step` sizes
            // the `StepBuffers` for this env's N lanes of 2 state values, `counter_len` counters
            // and `MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT` parameters per lane, and both
            // `launch_step_handle` callers (the all-lanes reset and `step_device_unchecked`) pass
            // an exact `[N, 1]` action.
            .step(MCC_CUBE_BLOCK, move |client, cubes, dim, b| unsafe {
                mcc_autoreset_step::launch::<R>(
                    client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(b.in_state.clone(), n * 2),
                    ArrayArg::from_raw_parts(action_h, n),
                    b.seed,
                    ArrayArg::from_raw_parts(b.counters.clone(), b.counter_len),
                    ArrayArg::from_raw_parts(
                        b.params.clone(),
                        n * MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT,
                    ),
                    ArrayArg::from_raw_parts(b.out_state.clone(), n * 2),
                    ArrayArg::from_raw_parts(b.out_terminated.clone(), n),
                    ArrayArg::from_raw_parts(b.out_reward.clone(), n),
                );
            })?;
        #[cfg(test)]
        let step = self
            .core
            .finish_family_step(step, "MountainCarContinuous post-commit output boundary")?;

        let finished = catch_provider_panic(
            "MountainCarContinuous boundary classification and observation pack",
            || {
                let client = self.core.client();
                let obs_dim = <Self as ResidentContinuousEnv<R>>::OBS_DIM;
                let out_terminated = client.empty(n * size_of::<u32>());
                let out_truncated = client.empty(n * size_of::<u32>());
                let out_obs = client.empty(n * obs_dim * size_of::<f32>());
                let (cubes, dim) = launch_dims(&client, n as u32, MCC_CUBE_BLOCK);
                // SAFETY: the resident state holds N·2 values, the step's terminated flags N values
                // and the counters N·3 (two slots plus autoreset flags), covering the N·2 read
                // here, the params hold N·`MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT` values; each output
                // was just allocated above for the length passed.
                unsafe {
                    classify_and_pack_mcc::launch::<R>(
                        &client,
                        cubes,
                        dim,
                        ArrayArg::from_raw_parts(self.core.state.clone(), n * 2),
                        ArrayArg::from_raw_parts(step.terminated.clone(), n),
                        // The step counters lead the buffer; the autoreset flags after them
                        // are not read here.
                        ArrayArg::from_raw_parts(self.core.counters.clone(), n * 2),
                        ArrayArg::from_raw_parts(
                            self.core.params.clone(),
                            n * MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT,
                        ),
                        ArrayArg::from_raw_parts(out_terminated.clone(), n),
                        ArrayArg::from_raw_parts(out_truncated.clone(), n),
                        ArrayArg::from_raw_parts(out_obs.clone(), n * obs_dim),
                    );
                }

                #[cfg(test)]
                if self
                    .core
                    .take_failure_if(ResidentFailureStage::ClassificationPanic)
                {
                    panic!("MountainCarContinuous classification failure injection");
                }
                Ok((out_terminated, out_truncated, out_obs))
            },
        );
        let (out_terminated, out_truncated, out_obs) = match finished {
            Ok(buffers) => buffers,
            Err(source) => {
                return Err(self
                    .core
                    .poisoned_failure(gymnasium_core::EnvironmentOperation::Step, source));
            }
        };
        Ok(step
            .with_end_flags(out_terminated, out_truncated)
            .with_observation(
                out_obs,
                vec![n, <Self as ResidentContinuousEnv<R>>::OBS_DIM],
                gymnasium_core::DeviceDType::F32,
            ))
    }

    /// The CURRENT resident state as one row-major `[N, 2]` device obs buffer
    /// `[position, velocity]`, packed on-device via `pack_obs_mcc` — no host read. A fresh buffer
    /// independent of the resident state, so reading it never blocks a later step.
    ///
    /// Private producer detail: consumers take the typed
    /// [`ResidentContinuousEnv::obs_packed_buffer`] lease, which attaches the shape/dtype/device
    /// this bare handle cannot carry.
    fn obs_packed_handle(&self) -> GymnasiumResult<Handle> {
        catch_provider_panic(
            "MountainCarContinuous observation allocation and pack",
            || {
                let client = self.core.client();
                let n = self.core.num_envs;
                let obs_dim = <Self as ResidentContinuousEnv<R>>::OBS_DIM;
                let out = client.empty(n * obs_dim * size_of::<f32>());
                let (cubes, dim) = launch_dims(&client, n as u32, MCC_CUBE_BLOCK);
                // SAFETY: the resident state holds N·2 values and `out` was just allocated above
                // for the N·`OBS_DIM` values the launch writes.
                unsafe {
                    pack_obs_mcc::launch::<R>(
                        &client,
                        cubes,
                        dim,
                        ArrayArg::from_raw_parts(self.core.state.clone(), n * 2),
                        ArrayArg::from_raw_parts(out.clone(), n * obs_dim),
                    );
                }
                Ok(out)
            },
        )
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

impl<R: CubeClBackend> ResidentContinuousEnv<R> for ResidentMountainCarContinuous<R> {
    /// Observation dimensionality (`[position, velocity]`).
    const OBS_DIM: usize = 2;
    /// Continuous action dimensionality (a single force).
    const ACT_DIM: usize = 1;
    /// Per-dimension action bounds (force in `[-1, 1]`), from the parameter schema's default
    /// `min_action`/`max_action`, which are `Static` for a resident env.
    const ACTION_LOW: f32 = param_layout::DEFAULT_MIN_ACTION;
    const ACTION_HIGH: f32 = param_layout::DEFAULT_MAX_ACTION;
    const ACTION_LOW_PER_DIM: &'static [f32] = &[param_layout::DEFAULT_MIN_ACTION];
    const ACTION_HIGH_PER_DIM: &'static [f32] = &[param_layout::DEFAULT_MAX_ACTION];
    /// The goal-or-cap autoreset horizon (Gymnasium's `max_episode_steps`); matches the in-kernel
    /// `MCC_STEP_CAP`.
    const MAX_EPISODE_STEPS: usize = MCC_STEP_CAP as usize;

    /// Build a resident MountainCarContinuous for `num_envs` lanes with RNG `seed`. All lanes start
    /// "done", so the first [`Self::reset`] draws a fresh on-device init state per lane.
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

    /// One checked resident step driven by a DEVICE `f32` action lease (`[N, 1]` force values).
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

impl<R: CubeClBackend> ResidentFamily for ResidentMountainCarContinuous<R> {
    type Runtime = R;
    type Params = MountainCarContinuousParams;
    const ACTION: ResidentAction = ResidentAction::Continuous {
        act_dim: <Self as ResidentContinuousEnv<R>>::ACT_DIM,
    };
    const OBSERVATION_ROW: &'static [usize] = &[<Self as ResidentContinuousEnv<R>>::OBS_DIM];
    const RESET_LABEL: &'static str = "MountainCarContinuous reset allocation and launch";
    const UNCHECKED_STEP_LABEL: &'static str =
        "MountainCarContinuous unchecked resident step launch";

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

impl<R: CubeClBackend> ResidentMountainCarContinuous<R> {
    /// Run one resident step without validation or flag readback.
    ///
    /// This is the genuinely resident/deferred-validation door. Physics, boundary
    /// classification, reward, autoreset, and packed observation stay on the selected WGPU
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
