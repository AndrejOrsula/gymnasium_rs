//! A fully GPU-resident continuous MountainCar (feature `cubecl-wgpu`) — the SECOND continuous
//! resident env (after the resident Pendulum), so a Burn policy net can drive continuous collection
//! fully on-device on a genuinely different task (sparse-reward energy-pumping, not dense
//! stabilisation). State (`position`, `velocity`) + a per-lane step counter live as device handles
//! held across steps; [`WgpuResidentMountainCarContinuous::step_device`] takes a CONTINUOUS `f32`
//! force action handle and runs physics + reward + autoreset on-device with zero host sync.
//! [`WgpuResidentMountainCarContinuous::obs_packed_handle`] emits `[N, 2] = [position, velocity]`
//! (the observation IS the state, unlike Pendulum's `[cos θ, sin θ, θ̇]`).
//!
//! Autoreset fires on EITHER a true goal termination (`position ≥ 0.45 ∧ velocity ≥ goal_velocity`)
//! OR the 999-step cap (Gymnasium's `MountainCarContinuous` `max_episode_steps`) — the same
//! `done`-driven NextStep autoreset the resident Pendulum/CartPole use; fresh init states
//! (`position ∈ [-0.6, -0.4)`, `velocity = 0`) are drawn on-device via the shared in-kernel murmur3.
//! Like the resident Pendulum, the terminated flag lumps the goal terminal and the step-cap
//! truncation (an on-device autoreset carries no truncation channel) — the same minor bootstrap
//! bias the resident Pendulum already lives with.
//!
//! Physics mirrors the CPU [`super::mountain_car_continuous::MountainCarContinuousEnv`] exactly,
//! but in f32 (WGSL has no f64): the force is clipped to `[-1, 1]` before the dynamics while the
//! `-0.1·a²` reward penalty uses the RAW action, and the left-wall inelastic stop zeroes a
//! still-negative velocity at `position == -1.2`. f32/wgpu → seed-stable + within-tolerance of an
//! f32 scalar oracle, not bit-exact; `num_envs` is unbounded (kernels tile across a `CubeCount`
//! grid + length-guard).

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::WgpuRuntime;

use super::resident::{
    cube_grid, fresh_u32_flag_buffer, hash_draw, DeviceStep, ResidentContinuousEnv,
};

/// Units per cube (mirrors the resident Pendulum block); bounds the cubecl thread count.
const MCC_CUBE_BLOCK: u32 = 64;

/// The step cap at which a non-terminating lane autoresets — Gymnasium's
/// `MountainCarContinuous` `max_episode_steps`. Baked into the kernel.
const MCC_STEP_CAP: u32 = 999;

/// Fully on-device continuous MountainCar step WITH autoreset. A live lane steps the physics (force
/// clipped to `[-1, 1]`, velocity clamped to `[-0.07, 0.07]`, position clamped to `[-1.2, 0.6]` with
/// the left-wall inelastic stop) + the reward (`+100` on a goal terminal, always minus `0.1·a²` on
/// the RAW action); a lane whose `in_done` is set (it terminated / hit the step cap last step) is
/// RESET instead — fresh `position ∈ [-0.6, -0.4)`, `velocity = 0` drawn on-device, `reward = 0`,
/// `first = 1`, per-lane `episode` advanced + `step_count` zeroed. `in_done` is the prior step's
/// `out_terminated`, so a K-step rollout resets ended lanes with ZERO host sync.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn mcc_autoreset_step(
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
    // `state[i*2 + d]`, d = 0:position, 1:velocity). `in_action` is `[N]`, so its len is N —
    // the correct loop bound now that state is 2·N long.
    if ABSOLUTE_POS < in_action.len() {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        if in_done[idx] == 1u32 {
            // RESET PATH: draw a fresh init state on-device (position ∈ [-0.6, -0.4), velocity 0).
            let ep = episode[idx];
            let base = seed[0] ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            out_state[idx * 2] = hash_draw(base ^ 1u32, -0.6f32, 0.2f32);
            out_state[idx * 2 + 1] = 0.0f32;
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            out_first[idx] = 1u32;
            episode[idx] = ep + 1u32;
            step_count[idx] = 0u32;
        } else {
            let min_pos = -1.2f32;
            let max_pos = 0.6f32;
            let max_speed = 0.07f32;
            let goal_pos = 0.45f32;
            let power = 0.0015f32;
            let gravity = 0.0025f32;
            let min_action = -1.0f32;
            let max_action = 1.0f32;
            let goal_velocity = 0.0f32;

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

            let sc = step_count[idx] + 1u32;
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
            out_first[idx] = 0u32;
            step_count[idx] = sc;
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

/// A fully GPU-RESIDENT batched continuous MountainCar on the wgpu runtime — the second continuous
/// resident collector env. State (`position`, `velocity`, `step_count`) lives as device handles held
/// across steps; [`Self::step_device`] runs one on-device step (physics + reward + goal/step-cap
/// autoreset) driven by a CONTINUOUS `f32` force handle, and [`Self::obs_packed_handle`] emits the
/// `[N, 2]` `[position, velocity]` observation — both without a host round-trip. Implements
/// [`ResidentContinuousEnv`], so oniro's resident SAC/PPO/TD-MPC2 trainers are monomorphised over it
/// exactly as over [`super::pendulum_cubecl::WgpuResidentPendulum`].
///
/// f32/wgpu → seed-stable + within-tolerance, not bit-exact. `num_envs` is unbounded (kernels tile
/// across a `CubeCount` grid + length-guard every lane).
pub struct WgpuResidentMountainCarContinuous {
    num_envs: usize,
    /// Packed resident state: one `[N, 2]` lane-major device buffer (lane `i`'s dims at
    /// `state[i*2 + d]`, d = 0:position, 1:velocity). Packing the two per-dim arrays into one
    /// buffer drops the autoreset kernel's storage-buffer count so it fits WebGPU's 10-per-stage
    /// limit (native Vulkan allowed the 12-buffer per-dim form).
    state: Handle,
    done: Handle,
    episode: Handle,
    step_count: Handle,
    seed_handle: Handle,
}

impl WgpuResidentMountainCarContinuous {
    /// Launch one on-device autoreset step from an already-on-device `f32` action handle (`[N]`
    /// f32 bytes), advance the resident state + `done` in place, and return this transition's
    /// reward/terminated/first device signals.
    fn launch_step_handle(&mut self, action_h: Handle) -> DeviceStep {
        let client = WgpuRuntime::client(&Default::default());
        let n = self.num_envs;
        let bf = n * core::mem::size_of::<f32>();
        let bu = n * core::mem::size_of::<u32>();
        // ONE packed `[N, 2]` lane-major output buffer replaces the two per-dim arrays, dropping
        // the autoreset kernel to 10 storage buffers (fits WebGPU's 10-per-stage limit).
        let out_state = client.empty(n * 2 * core::mem::size_of::<f32>());
        let oterm = client.empty(bu);
        let orew = client.empty(bf);
        let ofirst = client.empty(bu);
        let block = (n as u32).clamp(1, MCC_CUBE_BLOCK);
        let num_cubes = (n as u32).div_ceil(block);
        unsafe {
            mcc_autoreset_step::launch::<WgpuRuntime>(
                &client,
                cube_grid(num_cubes),
                CubeDim::new_1d(block),
                ArrayArg::from_raw_parts(self.state.clone(), n * 2),
                ArrayArg::from_raw_parts(action_h, n),
                ArrayArg::from_raw_parts(self.done.clone(), n),
                ArrayArg::from_raw_parts(self.seed_handle.clone(), 1),
                ArrayArg::from_raw_parts(self.episode.clone(), n),
                ArrayArg::from_raw_parts(self.step_count.clone(), n),
                ArrayArg::from_raw_parts(out_state.clone(), n * 2),
                ArrayArg::from_raw_parts(oterm.clone(), n),
                ArrayArg::from_raw_parts(orew.clone(), n),
                ArrayArg::from_raw_parts(ofirst.clone(), n),
            );
        }
        self.state = out_state;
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

    /// Reset every lane to a fresh on-device init state WITHOUT any host read — the browser-safe
    /// counterpart of [`ResidentContinuousEnv::reset`] (mirrors the resident CartPole's
    /// `reset_device`). `launch_step` advances the resident state on-device (autoreset with every
    /// lane `done`) and the returned transition handles are dropped, so nothing crosses to the
    /// host and this never triggers the wasm-unsafe blocking `read_one_unchecked`. A wasm caller
    /// reads the fresh state later via [`ResidentContinuousEnv::obs_packed_handle`].
    pub fn reset_device(&mut self) {
        let client = WgpuRuntime::client(&Default::default());
        self.done = fresh_u32_flag_buffer(&client, self.num_envs, 1);
        self.episode = fresh_u32_flag_buffer(&client, self.num_envs, 0);
        self.step_count = fresh_u32_flag_buffer(&client, self.num_envs, 0);
        let _ = self.launch_step(&vec![0.0f32; self.num_envs]);
    }
}

impl ResidentContinuousEnv for WgpuResidentMountainCarContinuous {
    /// Observation dimensionality (`[position, velocity]`).
    const OBS_DIM: usize = 2;
    /// Continuous action dimensionality (a single force).
    const ACT_DIM: usize = 1;
    /// Per-dimension action bounds (force in `[-1, 1]`).
    const ACTION_LOW: f32 = -1.0;
    const ACTION_HIGH: f32 = 1.0;
    /// The goal-or-cap autoreset horizon (Gymnasium's `max_episode_steps`); matches the in-kernel
    /// [`MCC_STEP_CAP`].
    const MAX_EPISODE_STEPS: usize = MCC_STEP_CAP as usize;

    /// Build a resident MountainCarContinuous for `num_envs` lanes with RNG `seed`. All lanes start
    /// "done", so the first [`Self::reset`] draws a fresh on-device init state per lane.
    fn new(num_envs: usize, seed: u64) -> Self {
        assert!(num_envs >= 1, "num_envs must be >= 1");
        let client = WgpuRuntime::client(&Default::default());
        // Packed `[N, 2]` lane-major state buffer (2·N f32).
        let zeros_state = vec![0u8; num_envs * 2 * core::mem::size_of::<f32>()];
        Self {
            num_envs,
            state: client.create_from_slice(&zeros_state),
            done: fresh_u32_flag_buffer(&client, num_envs, 1),
            episode: fresh_u32_flag_buffer(&client, num_envs, 0),
            step_count: fresh_u32_flag_buffer(&client, num_envs, 0),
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
        self.done = fresh_u32_flag_buffer(&client, self.num_envs, 1);
        self.episode = fresh_u32_flag_buffer(&client, self.num_envs, 0);
        self.step_count = fresh_u32_flag_buffer(&client, self.num_envs, 0);
        let _ = self.launch_step(&vec![0.0f32; self.num_envs]);
    }

    /// The CURRENT resident state as one row-major `[N, 2]` device obs buffer `[position, velocity]`,
    /// packed on-device via [`pack_obs_mcc`] — no host read. A fresh buffer independent of the
    /// resident state, so reading it never blocks a later step.
    fn obs_packed_handle(&self) -> Handle {
        let client = WgpuRuntime::client(&Default::default());
        let n = self.num_envs;
        let out = client.empty(n * Self::OBS_DIM * core::mem::size_of::<f32>());
        let block = (n as u32).clamp(1, MCC_CUBE_BLOCK);
        let num_cubes = (n as u32).div_ceil(block);
        unsafe {
            pack_obs_mcc::launch::<WgpuRuntime>(
                &client,
                cube_grid(num_cubes),
                CubeDim::new_1d(block),
                ArrayArg::from_raw_parts(self.state.clone(), n * 2),
                ArrayArg::from_raw_parts(out.clone(), n * Self::OBS_DIM),
            );
        }
        out
    }

    /// One resident step driven by a DEVICE `f32` action handle (`[N]` force bytes), for the
    /// fully-on-device wedge: the action comes straight from an on-device policy and never touches
    /// the host. Advances the resident state + `done` in place; returns this transition's
    /// reward/terminated/first handles (device — batch-read at rollout end).
    fn step_device(&mut self, action: Handle) -> DeviceStep {
        self.launch_step_handle(action)
    }
}
