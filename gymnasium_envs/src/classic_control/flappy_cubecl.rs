//! A fully GPU-resident "Flappy"/dodge environment (feature `cubecl-wgpu`) — the first *real
//! image* env in the wedge: unlike the CartPole pixel render (whose channel-1 bakes
//! `x + x_dot·dt`, handing the policy its velocity), this env renders a SINGLE honest frame, so
//! bird velocity is recoverable only by differencing frames over time (the consumer supplies a
//! frame-stack). Physics + render + reward all run on-device; the observation never leaves the
//! GPU.
//!
//! Dynamics (a 16×16 frame doubling as the coordinate system): a bird at a fixed column falls
//! under gravity; the `flap` action sets an upward velocity. One pipe scrolls in from the right
//! with a vertical gap; clearing it (pipe exits the left edge) respawns a fresh pipe with a new
//! gap drawn on-device (in-kernel murmur3, keyed on `(seed, lane, episode)`). Reward is a DENSE
//! `+1` per surviving step (so episodes lengthen as the policy improves, like CartPole);
//! termination is a collision with the pipe body or the floor/ceiling. NextStep autoreset is
//! on-device (a terminated lane resets next step with ZERO host sync), mirroring
//! [`super::cart_pole_cubecl::WgpuResidentCartPole`].
//!
//! f32/wgpu → seed-stable + within-tolerance, not bit-exact (WGSL has no f64). All constants are
//! baked into the kernels. Like the resident CartPole, [`WgpuResidentFlappy`] tiles its kernels
//! across a `CubeCount` grid so `num_envs` is unbounded (every lane length-guarded).

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::WgpuRuntime;

use super::cart_pole_cubecl::cube_grid;
use super::resident::{DeviceStep, ResidentPixelEnv};

/// Units per cube (mirrors the CartPole resident block); bounds the cubecl thread count and stays
/// valid on capped-block GPU backends. Lanes/pixels tile across a `CubeCount` grid.
const FLAPPY_CUBE_BLOCK: u32 = 64;

// ---- Baked world constants (16×16 frame == coordinate system). --------------------------------
// Kept in one place as kernel-local `let`s below; these comments document them.
//   FRAME = 16 (H == W);  BIRD_COL = 4;  GRAVITY = 0.5;  FLAP_VY = -2.0 (y grows downward);
//   SCROLL = 1.0;  PIPE_HALF_W ≈ 1.5;  GAP_HALF = 3.0;  GAP range = [3, 13];  bird radius ≈ 1.

/// One uniform gap-center draw in `[3, 13)` from a hashed counter — the in-kernel murmur3 PRNG
/// (u32-only; WGSL has no u64), mirroring the CartPole resident `reset_draw` but mapped to the
/// pipe-gap range. Draws a fresh pipe gap entirely on-device at each respawn / episode reset.
#[cube]
fn gap_draw(counter: u32) -> f32 {
    let mut h = counter;
    h ^= h >> 16u32;
    h *= 0x85ebca6bu32;
    h ^= h >> 13u32;
    h *= 0xc2b2ae35u32;
    h ^= h >> 16u32;
    let masked = h & 0x00FFFFFFu32;
    // [0, 1) → [3, 13): a 10-wide band of gap centres, clear of the 16-row edges.
    3.0f32 + (f32::cast_from(masked) / 16777216.0f32) * 10.0f32
}

/// Fully on-device Flappy step WITH NextStep autoreset (the resident collector's core). Live lanes
/// step physics (gravity + flap, pipe scroll + respawn), termination (pipe / floor / ceiling), and
/// a dense `+1` reward; a lane whose `in_done` is set (it terminated last step) is RESET instead —
/// fresh init drawn on-device (`bird` centred at rest, new gap via [`gap_draw`]), `reward = 0`,
/// `first = 1`, per-lane `episode` advanced. `in_done` is the prior step's `out_terminated` handle,
/// so a K-step rollout resets terminated lanes with ZERO host sync.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn flappy_autoreset_step(
    in_bird_y: &Array<f32>,
    in_bird_vy: &Array<f32>,
    in_pipe_x: &Array<f32>,
    in_gap_y: &Array<f32>,
    in_action: &Array<u32>,
    in_done: &Array<u32>,
    seed: &Array<u32>,
    episode: &mut Array<u32>,
    out_bird_y: &mut Array<f32>,
    out_bird_vy: &mut Array<f32>,
    out_pipe_x: &mut Array<f32>,
    out_gap_y: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
    out_first: &mut Array<u32>,
) {
    if ABSOLUTE_POS < in_bird_y.len() {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        if in_done[idx] == 1u32 {
            let ep = episode[idx];
            let base = seed[0] ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            out_bird_y[idx] = 8.0f32;
            out_bird_vy[idx] = 0.0f32;
            out_pipe_x[idx] = 16.0f32;
            out_gap_y[idx] = gap_draw(base ^ 5u32);
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            out_first[idx] = 1u32;
            episode[idx] = ep + 1u32;
        } else {
            let gravity = 0.5f32;
            let bird_y = in_bird_y[idx];
            let bird_vy = in_bird_vy[idx];
            let pipe_x = in_pipe_x[idx];
            let gap_y = in_gap_y[idx];

            // Flap sets an upward velocity; otherwise gravity accrues (y grows downward).
            let vy = select(in_action[idx] == 1u32, -2.0f32, bird_vy + gravity);
            let ny = bird_y + vy;

            // Pipe scrolls left; on exit it respawns at the right edge with a fresh gap.
            let npx = pipe_x - 1.0f32;
            let passed = npx < 0.0f32;
            let rpx = select(passed, 16.0f32, npx);
            let rgap = select(
                passed,
                gap_draw((seed[0] ^ (lane * 2654435761u32)) ^ 7u32),
                gap_y,
            );

            // Collision: bird overlaps the pipe column band AND is outside the gap.
            let dxr = rpx - 4.0f32;
            let adx = select(dxr < 0.0f32, 0.0f32 - dxr, dxr);
            let in_x = select(adx < 1.5f32, 1u32, 0u32);
            let outside_gap =
                select(ny < rgap - 3.0f32, 1u32, 0u32) + select(ny > rgap + 3.0f32, 1u32, 0u32);
            let hit_pipe = in_x * select(outside_gap > 0u32, 1u32, 0u32);
            let hit_bound = select(ny < 0.0f32, 1u32, 0u32) + select(ny > 16.0f32, 1u32, 0u32);
            let crashed = hit_pipe + hit_bound;

            out_bird_y[idx] = ny;
            out_bird_vy[idx] = vy;
            out_pipe_x[idx] = rpx;
            out_gap_y[idx] = rgap;
            out_terminated[idx] = select(crashed > 0u32, 1u32, 0u32);
            out_reward[idx] = 1.0f32; // dense: survived this step
            out_first[idx] = 0u32;
        }
    }
}

/// Render each lane's state to a `[C, H, W]` grayscale frame on-device (C = 1: a SINGLE honest
/// frame — no baked velocity), packed into one `[N, 1, 16, 16]` row-major buffer. The bird is a
/// bright dot at a fixed column tracking `bird_y`; the pipe is a bright vertical bar at `pipe_x`
/// with a hole at the gap `[gap_y ± 3]`. Velocity is deliberately NOT drawn, so the consumer must
/// stack frames to recover it (the wedge's real-image regime). Baked 16×16×1 (must match
/// `WgpuResidentFlappy::RENDER_{C,H,W}`).
#[cube(launch)]
fn render_flappy(
    bird_y: &Array<f32>,
    pipe_x: &Array<f32>,
    gap_y: &Array<f32>,
    out: &mut Array<f32>,
) {
    if ABSOLUTE_POS < out.len() {
        let idx = ABSOLUTE_POS;
        let w = 16usize;
        let h = 16usize;
        let hw = h * w; // 256 per channel; C = 1
        let i = idx / hw; // lane
        let pix = idx - i * hw;
        let r = pix / w; // row
        let col = pix - r * w; // col
        let rf = f32::cast_from(u32::cast_from(r));
        let cf = f32::cast_from(u32::cast_from(col));

        let by = bird_y[i];
        let px = pipe_x[i];
        let gy = gap_y[i];

        // Bird: a dot near column 4 at row `by`.
        let dbx0 = cf - 4.0f32;
        let dbx = select(dbx0 < 0.0f32, 0.0f32 - dbx0, dbx0);
        let dby0 = rf - by;
        let dby = select(dby0 < 0.0f32, 0.0f32 - dby0, dby0);
        let is_bird = select(dbx < 1.5f32, select(dby < 1.5f32, 1.0f32, 0.0f32), 0.0f32);

        // Pipe: a vertical bar at column `px`, with a hole where the row is inside the gap.
        let dpx0 = cf - px;
        let dpx = select(dpx0 < 0.0f32, 0.0f32 - dpx0, dpx0);
        let in_gap = select(rf >= gy - 3.0f32, 1u32, 0u32) * select(rf <= gy + 3.0f32, 1u32, 0u32);
        let pipe_col = select(dpx < 1.5f32, 1.0f32, 0.0f32);
        let is_pipe = select(in_gap > 0u32, 0.0f32, pipe_col);

        out[idx] = select(is_bird > is_pipe, is_bird, is_pipe);
    }
}

/// A fully GPU-RESIDENT batched Flappy/dodge on the wgpu runtime — the real-image wedge env. State
/// (`bird_y, bird_vy, pipe_x, gap_y`) lives as device handles held across steps;
/// [`Self::step_device`] runs one on-device step (physics + termination + dense reward + on-device
/// NextStep autoreset via an in-kernel murmur3 PRNG) and [`Self::render_packed_handle`] renders a
/// single honest frame — both without a host round-trip. Implements [`ResidentPixelEnv`], so
/// oniro's generic conv-DQN collector drives it exactly like the resident CartPole.
///
/// f32/wgpu → seed-stable + within-tolerance, not bit-exact (WGSL has no f64). Flappy constants and
/// the `[3, 13]` gap range are baked into the kernels. `num_envs` is unbounded — the kernels
/// length-guard every lane (`ABSOLUTE_POS < len`) and tile across a `CubeCount` grid.
pub struct WgpuResidentFlappy {
    num_envs: usize,
    bird_y: Handle,
    bird_vy: Handle,
    pipe_x: Handle,
    gap_y: Handle,
    done: Handle,
    episode: Handle,
    seed_handle: Handle,
}

impl WgpuResidentFlappy {
    /// Build a resident Flappy for `num_envs` lanes with RNG `seed`. All lanes start "done", so
    /// the first [`Self::reset_env`] draws a fresh on-device init state per lane.
    pub fn new(num_envs: usize, seed: u64) -> Self {
        assert!(num_envs >= 1, "num_envs must be >= 1");
        let client = WgpuRuntime::client(&Default::default());
        let zeros_f = vec![0u8; num_envs * core::mem::size_of::<f32>()];
        let ones_u: Vec<u32> = vec![1; num_envs];
        let zeros_u: Vec<u32> = vec![0; num_envs];
        Self {
            num_envs,
            bird_y: client.create_from_slice(&zeros_f),
            bird_vy: client.create_from_slice(&zeros_f),
            pipe_x: client.create_from_slice(&zeros_f),
            gap_y: client.create_from_slice(&zeros_f),
            done: client.create_from_slice(u32::as_bytes(&ones_u)),
            episode: client.create_from_slice(u32::as_bytes(&zeros_u)),
            seed_handle: client.create_from_slice(u32::as_bytes(&[seed as u32])),
        }
    }

    /// Launch one on-device autoreset step driven by an already-on-device action handle (`[N]` u32
    /// bytes; the caller guarantees length N), advance the resident state + `done` in place, and
    /// return this transition's reward/terminated/first device signals.
    fn launch_step_handle(&mut self, action_h: Handle) -> DeviceStep {
        let client = WgpuRuntime::client(&Default::default());
        let n = self.num_envs;
        let bf = n * core::mem::size_of::<f32>();
        let bu = n * core::mem::size_of::<u32>();
        let oby = client.empty(bf);
        let obvy = client.empty(bf);
        let opx = client.empty(bf);
        let ogy = client.empty(bf);
        let oterm = client.empty(bu);
        let orew = client.empty(bf);
        let ofirst = client.empty(bu);
        let block = (n as u32).clamp(1, FLAPPY_CUBE_BLOCK);
        let num_cubes = (n as u32).div_ceil(block);
        unsafe {
            flappy_autoreset_step::launch::<WgpuRuntime>(
                &client,
                cube_grid(num_cubes),
                CubeDim::new_1d(block),
                ArrayArg::from_raw_parts(self.bird_y.clone(), n),
                ArrayArg::from_raw_parts(self.bird_vy.clone(), n),
                ArrayArg::from_raw_parts(self.pipe_x.clone(), n),
                ArrayArg::from_raw_parts(self.gap_y.clone(), n),
                ArrayArg::from_raw_parts(action_h, n),
                ArrayArg::from_raw_parts(self.done.clone(), n),
                ArrayArg::from_raw_parts(self.seed_handle.clone(), 1),
                ArrayArg::from_raw_parts(self.episode.clone(), n),
                ArrayArg::from_raw_parts(oby.clone(), n),
                ArrayArg::from_raw_parts(obvy.clone(), n),
                ArrayArg::from_raw_parts(opx.clone(), n),
                ArrayArg::from_raw_parts(ogy.clone(), n),
                ArrayArg::from_raw_parts(oterm.clone(), n),
                ArrayArg::from_raw_parts(orew.clone(), n),
                ArrayArg::from_raw_parts(ofirst.clone(), n),
            );
        }
        self.bird_y = oby;
        self.bird_vy = obvy;
        self.pipe_x = opx;
        self.gap_y = ogy;
        self.done = oterm.clone();
        DeviceStep {
            reward: orew,
            terminated: oterm,
            first: ofirst,
        }
    }

    /// [`Self::launch_step_handle`] with a host-provided action slice (uploads it first).
    fn launch_step(&mut self, actions: &[u32]) -> DeviceStep {
        assert_eq!(
            actions.len(),
            self.num_envs,
            "actions len must equal num_envs"
        );
        let client = WgpuRuntime::client(&Default::default());
        let action_h = client.create_from_slice(u32::as_bytes(actions));
        self.launch_step_handle(action_h)
    }
}

impl ResidentPixelEnv for WgpuResidentFlappy {
    const N_ACTIONS: usize = 2;
    // A single honest frame (RENDER_C = 1) with no baked velocity → stack 4 to recover motion.
    const FRAME_STACK: usize = 4;
    const RENDER_C: usize = 1;
    const RENDER_H: usize = 16;
    const RENDER_W: usize = 16;

    fn new(num_envs: usize, seed: u64) -> Self {
        WgpuResidentFlappy::new(num_envs, seed)
    }

    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn reset_env(&mut self) {
        let client = WgpuRuntime::client(&Default::default());
        let ones_u: Vec<u32> = vec![1; self.num_envs];
        let zeros_u: Vec<u32> = vec![0; self.num_envs];
        self.done = client.create_from_slice(u32::as_bytes(&ones_u));
        self.episode = client.create_from_slice(u32::as_bytes(&zeros_u));
        // One all-lanes-done autoreset draws every lane's fresh init state on-device; discard the
        // output handles (no host read — the next render/step sees the fresh states).
        let _ = self.launch_step(&vec![0u32; self.num_envs]);
    }

    fn render_packed_handle(&self) -> Handle {
        let client = WgpuRuntime::client(&Default::default());
        let n = self.num_envs;
        let elems = n * Self::RENDER_C * Self::RENDER_H * Self::RENDER_W;
        let out = client.empty(elems * core::mem::size_of::<f32>());
        let block = (elems as u32).clamp(1, FLAPPY_CUBE_BLOCK);
        let num_cubes = (elems as u32).div_ceil(block);
        unsafe {
            render_flappy::launch::<WgpuRuntime>(
                &client,
                cube_grid(num_cubes),
                CubeDim::new_1d(block),
                ArrayArg::from_raw_parts(self.bird_y.clone(), n),
                ArrayArg::from_raw_parts(self.pipe_x.clone(), n),
                ArrayArg::from_raw_parts(self.gap_y.clone(), n),
                ArrayArg::from_raw_parts(out.clone(), elems),
            );
        }
        out
    }

    fn step_device(&mut self, action: Handle) -> DeviceStep {
        self.launch_step_handle(action)
    }
}
