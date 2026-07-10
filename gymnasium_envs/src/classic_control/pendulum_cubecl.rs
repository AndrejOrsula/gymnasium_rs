//! A fully GPU-resident continuous Pendulum (feature `cubecl-wgpu`) — the CONTINUOUS resident env
//! for on-device actor-critic collection (the continuous sibling of the resident CartPole). State
//! (`theta`, `theta_dot`) + a per-lane step counter live as device handles held across steps;
//! [`WgpuResidentPendulum::step_device`] takes a CONTINUOUS `f32` torque action handle (straight
//! from an on-device policy) and runs physics + reward + step-cap autoreset on-device with zero
//! host sync. [`WgpuResidentPendulum::obs_packed_handle`] emits `[N, 3] = [cos θ, sin θ, θ̇]`.
//!
//! Pendulum never self-terminates, so a lane resets at a fixed step cap (200) via the same
//! `done`-driven NextStep autoreset the CartPole uses; fresh init states are drawn on-device
//! (in-kernel murmur3). The state `theta` is kept in `[-π, π]` by a single conditional wrap each
//! step (the per-step change `|θ̇·dt| ≤ 0.4`, so at most one 2π wrap is ever needed — no `floor`).
//!
//! f32/wgpu → seed-stable + within-tolerance, not bit-exact (WGSL has no f64). Constants are baked
//! into the kernels; `num_envs` is unbounded (kernels tile across a `CubeCount` grid + length-guard).

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::WgpuRuntime;

use super::cart_pole_cubecl::cube_grid;
use super::resident::{DeviceStep, ResidentContinuousEnv};

/// Units per cube (mirrors the CartPole resident block); bounds the cubecl thread count.
const PENDULUM_CUBE_BLOCK: u32 = 64;

/// A uniform draw in `[lo, lo+span)` from a hashed counter — the in-kernel murmur3 PRNG (u32-only;
/// WGSL has no u64), drawing a fresh init state on-device at each episode reset. Shared with the
/// sibling resident continuous env ([`super::mountain_car_continuous_cubecl`]).
#[cube]
pub(super) fn hash_draw(counter: u32, lo: f32, span: f32) -> f32 {
    let mut h = counter;
    h ^= h >> 16u32;
    h *= 0x85ebca6bu32;
    h ^= h >> 13u32;
    h *= 0xc2b2ae35u32;
    h ^= h >> 16u32;
    let masked = h & 0x00FFFFFFu32;
    lo + (f32::cast_from(masked) / 16777216.0f32) * span
}

/// Fully on-device Pendulum step WITH step-cap autoreset. A live lane steps the physics (torque
/// clamped to `[-2, 2]`, `θ̇` clamped to `[-8, 8]`) + the dense cost reward `-(θ² + 0.1·θ̇² +
/// 0.001·u²)` on the current (normalised) state; a lane whose `in_done` is set (it hit the 200-step
/// cap last step) is RESET instead — fresh `θ ∈ [-π, π]`, `θ̇ ∈ [-1, 1]` drawn on-device, `reward =
/// 0`, `first = 1`, per-lane `episode` advanced + `step_count` zeroed. `in_done` is the prior step's
/// `out_terminated`, so a K-step rollout resets capped lanes with ZERO host sync.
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
    in_theta: &Array<f32>,
    in_theta_dot: &Array<f32>,
    in_action: &Array<f32>,
    in_done: &Array<u32>,
    seed: &Array<u32>,
    episode: &mut Array<u32>,
    step_count: &mut Array<u32>,
    out_theta: &mut Array<f32>,
    out_theta_dot: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
    out_first: &mut Array<u32>,
) {
    if ABSOLUTE_POS < in_theta.len() {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        if in_done[idx] == 1u32 {
            let ep = episode[idx];
            let base = seed[0] ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            out_theta[idx] = hash_draw(base ^ 1u32, -3.14159265f32, 6.2831853f32);
            out_theta_dot[idx] = hash_draw(base ^ 2u32, -1.0f32, 2.0f32);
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
            let theta = in_theta[idx];
            let theta_dot = in_theta_dot[idx];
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
            out_theta[idx] = nth;
            out_theta_dot[idx] = newthdot;
            out_terminated[idx] = select(sc >= 200u32, 1u32, 0u32);
            out_reward[idx] = reward;
            out_first[idx] = 0u32;
            step_count[idx] = sc;
        }
    }
}

/// Pack the resident state into one row-major `[N, 3]` obs buffer `[cos θ, sin θ, θ̇]` (the
/// gymnasium Pendulum observation), entirely on-device — the obs `Handle` a policy net wraps.
#[cube(launch)]
fn pack_obs_pendulum(theta: &Array<f32>, theta_dot: &Array<f32>, out: &mut Array<f32>) {
    if ABSOLUTE_POS < theta.len() {
        let i = ABSOLUTE_POS;
        let base = i * 3;
        out[base] = theta[i].cos();
        out[base + 1] = theta[i].sin();
        out[base + 2] = theta_dot[i];
    }
}

/// A fully GPU-RESIDENT batched continuous Pendulum on the wgpu runtime — the continuous resident
/// collector env. State (`theta`, `theta_dot`, `step_count`) lives as device handles held across
/// steps; [`Self::step_device`] runs one on-device step (physics + dense reward + step-cap
/// autoreset) driven by a CONTINUOUS `f32` action handle, and [`Self::obs_packed_handle`] emits the
/// `[N, 3]` cos/sin/θ̇ observation — both without a host round-trip. The continuous analogue of
/// [`super::cart_pole_cubecl::WgpuResidentCartPole`] (whose action is a discrete `u32`).
///
/// f32/wgpu → seed-stable + within-tolerance, not bit-exact. `num_envs` is unbounded (kernels tile
/// across a `CubeCount` grid + length-guard every lane).
pub struct WgpuResidentPendulum {
    num_envs: usize,
    theta: Handle,
    theta_dot: Handle,
    done: Handle,
    episode: Handle,
    step_count: Handle,
    seed_handle: Handle,
}

impl WgpuResidentPendulum {
    /// Launch one on-device autoreset step from an already-on-device `f32` action handle (`[N]`
    /// f32 bytes), advance the resident state + `done` in place, and return this transition's
    /// reward/terminated/first device signals.
    fn launch_step_handle(&mut self, action_h: Handle) -> DeviceStep {
        let client = WgpuRuntime::client(&Default::default());
        let n = self.num_envs;
        let bf = n * core::mem::size_of::<f32>();
        let bu = n * core::mem::size_of::<u32>();
        let oth = client.empty(bf);
        let othd = client.empty(bf);
        let oterm = client.empty(bu);
        let orew = client.empty(bf);
        let ofirst = client.empty(bu);
        let block = (n as u32).clamp(1, PENDULUM_CUBE_BLOCK);
        let num_cubes = (n as u32).div_ceil(block);
        unsafe {
            pendulum_autoreset_step::launch::<WgpuRuntime>(
                &client,
                cube_grid(num_cubes),
                CubeDim::new_1d(block),
                ArrayArg::from_raw_parts(self.theta.clone(), n),
                ArrayArg::from_raw_parts(self.theta_dot.clone(), n),
                ArrayArg::from_raw_parts(action_h, n),
                ArrayArg::from_raw_parts(self.done.clone(), n),
                ArrayArg::from_raw_parts(self.seed_handle.clone(), 1),
                ArrayArg::from_raw_parts(self.episode.clone(), n),
                ArrayArg::from_raw_parts(self.step_count.clone(), n),
                ArrayArg::from_raw_parts(oth.clone(), n),
                ArrayArg::from_raw_parts(othd.clone(), n),
                ArrayArg::from_raw_parts(oterm.clone(), n),
                ArrayArg::from_raw_parts(orew.clone(), n),
                ArrayArg::from_raw_parts(ofirst.clone(), n),
            );
        }
        self.theta = oth;
        self.theta_dot = othd;
        self.done = oterm.clone();
        DeviceStep {
            reward: orew,
            terminated: oterm,
            first: ofirst,
        }
    }

    /// [`Self::launch_step_handle`] with a host-provided action slice (uploads it first).
    fn launch_step(&mut self, actions: &[f32]) -> DeviceStep {
        assert_eq!(
            actions.len(),
            self.num_envs,
            "actions len must equal num_envs"
        );
        let client = WgpuRuntime::client(&Default::default());
        let action_h = client.create_from_slice(f32::as_bytes(actions));
        self.launch_step_handle(action_h)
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

    /// Build a resident Pendulum for `num_envs` lanes with RNG `seed`. All lanes start "done", so
    /// the first [`Self::reset`] draws a fresh on-device init state per lane.
    fn new(num_envs: usize, seed: u64) -> Self {
        assert!(num_envs >= 1, "num_envs must be >= 1");
        let client = WgpuRuntime::client(&Default::default());
        let zeros_f = vec![0u8; num_envs * core::mem::size_of::<f32>()];
        let ones_u: Vec<u32> = vec![1; num_envs];
        let zeros_u: Vec<u32> = vec![0; num_envs];
        Self {
            num_envs,
            theta: client.create_from_slice(&zeros_f),
            theta_dot: client.create_from_slice(&zeros_f),
            done: client.create_from_slice(u32::as_bytes(&ones_u)),
            episode: client.create_from_slice(u32::as_bytes(&zeros_u)),
            step_count: client.create_from_slice(u32::as_bytes(&zeros_u)),
            seed_handle: client.create_from_slice(u32::as_bytes(&[seed as u32])),
        }
    }

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step). No
    /// host read — the next `obs_packed_handle`/`step_device` sees the fresh states.
    fn reset(&mut self) {
        let client = WgpuRuntime::client(&Default::default());
        let ones_u: Vec<u32> = vec![1; self.num_envs];
        let zeros_u: Vec<u32> = vec![0; self.num_envs];
        self.done = client.create_from_slice(u32::as_bytes(&ones_u));
        self.episode = client.create_from_slice(u32::as_bytes(&zeros_u));
        self.step_count = client.create_from_slice(u32::as_bytes(&zeros_u));
        let _ = self.launch_step(&vec![0.0f32; self.num_envs]);
    }

    /// The CURRENT resident state as one row-major `[N, 3]` device obs buffer `[cos θ, sin θ, θ̇]`,
    /// packed on-device via [`pack_obs_pendulum`] — no host read. A fresh buffer independent of the
    /// resident state, so reading it never blocks a later step.
    fn obs_packed_handle(&self) -> Handle {
        let client = WgpuRuntime::client(&Default::default());
        let n = self.num_envs;
        let out = client.empty(n * Self::OBS_DIM * core::mem::size_of::<f32>());
        let block = (n as u32).clamp(1, PENDULUM_CUBE_BLOCK);
        let num_cubes = (n as u32).div_ceil(block);
        unsafe {
            pack_obs_pendulum::launch::<WgpuRuntime>(
                &client,
                cube_grid(num_cubes),
                CubeDim::new_1d(block),
                ArrayArg::from_raw_parts(self.theta.clone(), n),
                ArrayArg::from_raw_parts(self.theta_dot.clone(), n),
                ArrayArg::from_raw_parts(out.clone(), n * Self::OBS_DIM),
            );
        }
        out
    }

    /// One resident step driven by a DEVICE `f32` action handle (`[N]` torque bytes), for the
    /// fully-on-device wedge: the action comes straight from an on-device policy and never touches
    /// the host. Advances the resident state + `done` in place; returns this transition's
    /// reward/terminated/first handles (device — batch-read at rollout end).
    fn step_device(&mut self, action: Handle) -> DeviceStep {
        self.launch_step_handle(action)
    }
}
