//! A fully GPU-resident continuous Pendulum (feature `cubecl-wgpu`) — the CONTINUOUS resident env
//! for on-device actor-critic collection (the continuous sibling of the resident CartPole). State
//! (`theta`, `theta_dot`) + a per-lane step counter live as device handles held across steps;
//! [`WgpuResidentPendulum::step_device`] takes a CONTINUOUS `f32` torque action handle (straight
//! from an on-device policy) and runs physics + reward + step-cap autoreset on-device. Its checked
//! door synchronously reads reusable validation flags; [`WgpuResidentPendulum::step_device_unchecked`]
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
//!
//! f32/wgpu → seed-stable + within-tolerance, not bit-exact (WGSL has no f64). Constants are baked
//! into the kernels; `num_envs` is unbounded (kernels tile across a `CubeCount` grid + length-guard).

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
use gymnasium_core::{CubeClWgpuBuffer, GymnasiumResult};

#[cfg(test)]
use super::resident::ResidentFailureStage;
use super::resident::{
    catch_provider_panic, fresh_u32_flag_buffer, hash_draw, launch_dims, resident_lease,
    validate_buffer_bytes, validate_device_continuous_action_buffer, validate_launch_elements,
    ActionValidationSpec, DeviceStep, ResidentContinuousEnv, ResidentCore,
};

/// Units per cube (mirrors the CartPole resident block); bounds the cubecl thread count.
const PENDULUM_CUBE_BLOCK: u32 = 64;

/// The step cap at which the never-terminating Pendulum autoresets — Gymnasium's `Pendulum-v1`
/// `max_episode_steps`. Baked into the kernel AND re-exported as
/// [`ResidentContinuousEnv::MAX_EPISODE_STEPS`] from the SAME const (the resident MCC's pattern),
/// so the two can never drift. The kernel's done signal drives autoreset internally; the public
/// [`DeviceStep`] maps it to `truncated` because Pendulum has no terminal state.
const PENDULUM_STEP_CAP: u32 = 200;

/// Fully on-device Pendulum step WITH step-cap autoreset. A live lane steps the physics (torque
/// clamped to `[-2, 2]`, `θ̇` clamped to `[-8, 8]`) + the dense cost reward `-(θ² + 0.1·θ̇² +
/// 0.001·u²)` on the current (normalised) state; a lane whose `in_done` is set (it hit the 200-step
/// cap last step) is RESET instead — fresh `θ ∈ [-π, π]`, `θ̇ ∈ [-1, 1]` drawn on-device, `reward =
/// 0`, `first = 1`, per-lane `episode` advanced + `step_count` zeroed. `in_done` is the prior step's
/// internal `out_terminated`, so a K-step rollout resets capped lanes with ZERO host sync. The
/// public transition exposes that internal done signal as `truncated`.
#[cube(launch)]
// The π / 2π constants are baked as f32 literals: a `#[cube]` kernel compiles to WGSL and does not
// take `f32::consts::{PI, TAU}` (they don't expand through the macro), so the literal form is
// deliberate here.
#[allow(
    clippy::too_many_arguments,
    clippy::approx_constant,
    clippy::excessive_precision
)]
fn pendulum_autoreset_step(
    in_state: &Array<f32>,
    in_action: &Array<f32>,
    in_done: &Array<u32>,
    seed: &Array<u32>,
    episode: &mut Array<u32>,
    step_count: &mut Array<u32>,
    out_state: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
    out_first: &mut Array<u32>,
) {
    // `in_state`/`out_state` are packed `[N, 2]` lane-major (lane `i`'s dims at
    // `state[i*2 + d]`, d = 0:theta, 1:theta_dot). `in_action` is `[N]`, so its len is N —
    // the correct loop bound now that state is 2·N long.
    if ABSOLUTE_POS < in_action.len() {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        if in_done[idx] == 1u32 {
            let ep = episode[idx];
            let base = seed[0] ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            out_state[idx * 2] = hash_draw(base ^ 1u32, -3.14159265f32, 6.2831853f32);
            out_state[idx * 2 + 1] = hash_draw(base ^ 2u32, -1.0f32, 2.0f32);
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            out_first[idx] = 1u32;
            episode[idx] = ep + 1u32;
            step_count[idx] = 0u32;
        } else {
            let g = 10.0f32;
            let m = 1.0f32;
            let l = 1.0f32;
            let dt = 0.05f32;
            let max_torque = 2.0f32;
            let max_speed = 8.0f32;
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
            let sc = step_count[idx] + 1u32;
            out_state[idx * 2] = nth;
            out_state[idx * 2 + 1] = newthdot;
            out_terminated[idx] = select(sc >= PENDULUM_STEP_CAP, 1u32, 0u32);
            out_reward[idx] = reward;
            out_first[idx] = 0u32;
            step_count[idx] = sc;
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

/// A fully GPU-RESIDENT batched continuous Pendulum on the wgpu runtime — the continuous resident
/// collector env. State (`theta`, `theta_dot`, `step_count`) lives as device handles held across
/// steps; [`Self::step_device`] runs one on-device step (physics + dense reward + step-cap
/// autoreset) driven by a CONTINUOUS `f32` action lease, and
/// [`ResidentContinuousEnv::obs_packed_buffer`] emits the
/// `[N, 3]` cos/sin/θ̇ observation without an observation host round-trip. The checked action door
/// still reads validation flags; the continuous analogue of
/// [`super::cart_pole_cubecl::WgpuResidentCartPole`] (whose action is a discrete `u32`).
///
/// f32/wgpu → seed-stable + within-tolerance, not bit-exact. `num_envs` is unbounded (kernels tile
/// across a `CubeCount` grid + length-guard every lane).
pub struct WgpuResidentPendulum {
    /// Shared resident plumbing: the packed `[N, 2]` lane-major state (lane `i`'s dims at
    /// `state[i*2 + d]`, d = 0:theta, 1:theta_dot), the `done`/`episode` autoreset flags and the RNG
    /// seed. Packing the two per-dim arrays into one buffer drops the autoreset kernel's
    /// storage-buffer count so it fits WebGPU's 10-per-stage limit (native Vulkan allowed the
    /// 12-buffer per-dim form).
    core: ResidentCore,
    /// `[N]` per-lane step counter (Pendulum-specific: drives the 200-step-cap autoreset). Kept out
    /// of [`ResidentCore`] because the pixel envs have no step cap.
    step_count: Handle,
}

impl WgpuResidentPendulum {
    /// Build on the default WGPU device selector, retaining the original panic-on-invalid-config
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

    /// Fallible constructor using the default WGPU device selector.
    pub fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self> {
        Self::try_new_on(num_envs, seed, WgpuDevice::default())
    }

    /// Fallible constructor with an explicit WGPU device selector.
    pub fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> GymnasiumResult<Self> {
        let obs_elements =
            validate_launch_elements(num_envs, Self::OBS_DIM, "Pendulum observation")?;
        validate_buffer_bytes(
            obs_elements,
            core::mem::size_of::<f32>(),
            "Pendulum observation",
        )?;
        let (low, high) = <Self as ResidentContinuousEnv>::action_bounds()?;
        let core = ResidentCore::try_new_on(
            num_envs,
            2,
            seed,
            device,
            ActionValidationSpec::Continuous { low, high },
        )?;
        let step_count = catch_provider_panic("Pendulum auxiliary allocation", || {
            let client = core.client();
            Ok(fresh_u32_flag_buffer(&client, num_envs, 0))
        })?;
        Ok(Self { core, step_count })
    }

    /// WGPU device selector used by this environment.
    pub const fn device(&self) -> &WgpuDevice {
        self.core.device()
    }

    /// Last known resident mutation disposition. Provider failures are terminally gated as
    /// `ProviderUnknown` or `Poisoned`; checked action-validation errors leave this unchanged.
    pub const fn disposition(&self) -> gymnasium_core::MutationDisposition {
        self.core.disposition()
    }

    #[cfg(test)]
    pub(crate) fn inject_failure(&mut self, stage: ResidentFailureStage) {
        self.core.inject_failure(stage);
    }

    /// Launch one on-device autoreset step from an already-on-device `f32` action handle (`[N]`
    /// f32 bytes), advance the resident state + `done` in place, and return this transition's
    /// reward/terminated/truncated/first device signals.
    fn launch_step_handle(&mut self, action_h: Handle) -> GymnasiumResult<DeviceStep> {
        // The shared plumbing (output-buffer alloc, grid dimensioning, state+done commit,
        // `DeviceStep` assembly) lives in [`ResidentCore::step`]; only this kernel call — with the
        // Pendulum-specific `step_count` extra (10th storage buffer) — stays here. The ONE packed
        // `[N, 2]` lane-major output buffer keeps the kernel at 10 storage buffers (WebGPU's limit).
        let n = self.core.num_envs;
        let step_count = self.step_count.clone();
        let step = self
            .core
            .step(PENDULUM_CUBE_BLOCK, move |client, cubes, dim, b| unsafe {
                pendulum_autoreset_step::launch::<WgpuRuntime>(
                    client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(b.in_state.clone(), n * 2),
                    ArrayArg::from_raw_parts(action_h, n),
                    ArrayArg::from_raw_parts(b.in_done.clone(), n),
                    ArrayArg::from_raw_parts(b.seed.clone(), 1),
                    ArrayArg::from_raw_parts(b.episode.clone(), n),
                    ArrayArg::from_raw_parts(step_count.clone(), n),
                    ArrayArg::from_raw_parts(b.out_state.clone(), n * 2),
                    ArrayArg::from_raw_parts(b.out_terminated.clone(), n),
                    ArrayArg::from_raw_parts(b.out_reward.clone(), n),
                    ArrayArg::from_raw_parts(b.out_first.clone(), n),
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
            let obs_dim = <Self as ResidentContinuousEnv>::OBS_DIM;
            let out = client.empty(n * obs_dim * core::mem::size_of::<f32>());
            let (cubes, dim) = launch_dims(n as u32, PENDULUM_CUBE_BLOCK);
            unsafe {
                pack_obs_pendulum::launch::<WgpuRuntime>(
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
    pub fn try_reset_device(&mut self) -> GymnasiumResult<()> {
        self.core.reset_flags()?;
        let result = catch_provider_panic("Pendulum reset allocation and launch", || {
            let client = self.core.client();
            self.step_count = fresh_u32_flag_buffer(&client, self.core.num_envs, 0);
            // The autoreset action buffer is [N, ACT_DIM] wide (byte-identical at ACT_DIM = 1).
            let reset_actions =
                vec![0.0f32; self.core.num_envs * <Self as ResidentContinuousEnv>::ACT_DIM];
            self.launch_step_handle(client.create_from_slice(f32::as_bytes(&reset_actions)))
        });
        match result {
            Ok(_) => Ok(()),
            Err(source) => Err(self.core.reset_failure(source)),
        }
    }

    /// Compatibility reset convenience. Use [`Self::try_reset_device`] for a typed provider
    /// error; this method records a failure in the resident health owner and returns nothing.
    pub fn reset_device(&mut self) {
        let _ = self.try_reset_device();
    }
}

impl ResidentContinuousEnv for WgpuResidentPendulum {
    /// Pendulum observation dimensionality (`[cos θ, sin θ, θ̇]`).
    const OBS_DIM: usize = 3;
    /// Continuous action dimensionality (a single torque).
    const ACT_DIM: usize = 1;
    /// Per-dimension action bounds (torque in `[-2, 2]`).
    const ACTION_LOW: f32 = -2.0;
    const ACTION_HIGH: f32 = 2.0;
    const ACTION_LOW_PER_DIM: &'static [f32] = &[-2.0];
    const ACTION_HIGH_PER_DIM: &'static [f32] = &[2.0];
    /// Pendulum never self-terminates; the resident kernel resets at this fixed step cap. Defined
    /// from the in-kernel `PENDULUM_STEP_CAP` so the two cannot drift (see that const for the
    /// host-side mirroring that depends on the identity).
    const MAX_EPISODE_STEPS: usize = PENDULUM_STEP_CAP as usize;

    /// Build a resident Pendulum for `num_envs` lanes with RNG `seed`. All lanes start "done", so
    /// the first [`Self::reset`] draws a fresh on-device init state per lane.
    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> GymnasiumResult<Self> {
        WgpuResidentPendulum::try_new_on(num_envs, seed, device)
    }

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize {
        self.core.num_envs
    }

    fn device(&self) -> &WgpuDevice {
        self.core.device()
    }

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step). No
    /// host read — the next `obs_packed_buffer`/`step_device` sees the fresh states.
    fn reset(&mut self) {
        let _ = self.try_reset_device();
    }

    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::Render)?;
        let handle = self.obs_packed_handle().map_err(|source| {
            ResidentCore::unchanged_failure(gymnasium_core::EnvironmentOperation::Render, source)
        })?;
        // SAFETY (`resident_lease`): `obs_packed_handle` allocates its output from THIS env's own
        // `self.core.client()`, whose selector is `self.core.device()` — the device passed here.
        unsafe {
            resident_lease(
                handle,
                vec![self.core.num_envs, Self::OBS_DIM],
                gymnasium_core::DeviceDType::F32,
                self.core.device(),
            )
        }
    }

    /// One checked resident step driven by a DEVICE `f32` action lease (`[N, 1]` torque values).
    /// The action payload stays on-device, but validation is synchronous: reusable validity flags
    /// cross to the host before physics launches. An invalid action therefore leaves resident
    /// state unchanged; a valid call still pays that validation readback. The transition signals
    /// and packed observation remain device leases.
    fn step_device(&mut self, action: CubeClWgpuBuffer) -> GymnasiumResult<DeviceStep> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::Step)?;
        validate_device_continuous_action_buffer(
            &action,
            &[self.core.num_envs, Self::ACT_DIM],
            self.core.device(),
            self.core.action_validation(),
        )
        .map_err(|source| {
            ResidentCore::unchanged_failure(gymnasium_core::EnvironmentOperation::Step, source)
        })?;
        // SAFETY: the checked validator above established all action metadata and values.
        unsafe { self.step_device_unchecked(action) }
    }
}

#[cfg(feature = "cubecl-wgpu")]
impl WgpuResidentPendulum {
    /// Run one resident step without validation or flag readback.
    ///
    /// This is the genuinely resident/deferred-validation door. Physics, termination, reward,
    /// autoreset, and packed observation stay on the selected WGPU device; this method performs
    /// no host validation or device-to-host readback. Transition outputs remain fresh so existing
    /// [`DeviceStep`] leases stay valid after later steps.
    ///
    /// # Safety
    ///
    /// The caller must prove that `action`'s raw handle came from the same
    /// `WgpuRuntime::client(self.device())` (CubeCL exposes no raw-handle origin/device identity),
    /// has the actual contiguous `[self.num_envs(), Self::ACT_DIM]` `f32` extent and dtype
    /// described by its typed lease, contains only finite values in each inclusive per-dimension
    /// action interval, does not alias any environment-owned state or scratch allocation, and
    /// remains alive and unmodified for the launch. The typed lease metadata can itself be forged
    /// through its unsafe constructor, so the caller owns these raw-handle, shape, dtype, and value
    /// proofs. Violating them can bind foreign memory or propagate invalid values through physics.
    pub unsafe fn step_device_unchecked(
        &mut self,
        action: CubeClWgpuBuffer,
    ) -> GymnasiumResult<DeviceStep> {
        let result = catch_provider_panic("Pendulum unchecked resident step launch", || {
            let step = self.launch_step_handle(action.into_handle())?;
            let observation = self.obs_packed_handle().map_err(|source| {
                self.core
                    .poisoned_failure(gymnasium_core::EnvironmentOperation::Step, source)
            })?;
            Ok(step.with_observation(
                observation,
                vec![self.core.num_envs, Self::OBS_DIM],
                gymnasium_core::DeviceDType::F32,
            ))
        });
        match result {
            Ok(step) => Ok(step),
            Err(source) => Err(self
                .core
                .poisoned_failure(gymnasium_core::EnvironmentOperation::Step, source)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classic_control::pendulum::{PendulumConfig, PendulumEnv, PendulumState};
    use gymnasium_core::{DeviceDType, Env};
    use std::f64::consts::{PI, TAU};

    /// Read a `[len]`/`[N, D]` f32 device lease back to the host.
    fn read_f32(
        client: &ComputeClient<WgpuRuntime>,
        lease: GymnasiumResult<CubeClWgpuBuffer>,
    ) -> Vec<f32> {
        f32::from_bytes(
            &client.read_one_unchecked(lease.expect("typed resident lease").into_handle()),
        )
        .to_vec()
    }

    /// One resident step through the public typed door, from a host torque.
    fn gpu_step(env: &mut WgpuResidentPendulum, torque: f32) -> DeviceStep {
        let client = env.core.client();
        let handle = client.create_from_slice(f32::as_bytes(&[torque]));
        // SAFETY: the handle was just allocated by this env's own client, whose selector is
        // `env.core.device()`.
        let action = unsafe {
            CubeClWgpuBuffer::try_from_handle(
                handle,
                vec![1, WgpuResidentPendulum::ACT_DIM],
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
    /// - GPU ([`WgpuResidentPendulum`], f32): `theta` is kept WRAPPED in `[-π, π]` by a single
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
            let mut gpu = WgpuResidentPendulum::new(1, 9);
            let client = gpu.core.client();
            gpu.core.state = client.create_from_slice(f32::as_bytes(&[theta0, thetadot0]));
            gpu.core.done = client.create_from_slice(u32::as_bytes(&[0u32]));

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
