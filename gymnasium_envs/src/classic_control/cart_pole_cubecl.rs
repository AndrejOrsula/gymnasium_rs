//! CubeCL-backed batched CartPole — the opt-in perf-tier mirror of the scalar
//! [`super::cart_pole::CartPoleEnv`].
//!
//! The `#[cube]` kernel performs ONLY the f64 physics step; termination, reward,
//! observation narrowing (f64->f32) and NextStep autoreset are orchestrated
//! host-side using the SAME constants as the scalar env, so those parts are
//! bit-identical. Reset states are drawn host-side with the same `SmallRng` as
//! the scalar env, so seeded runs reproduce exactly (run-to-run determinism is
//! bit-exact).
//!
//! PARITY vs the scalar oracle is WITHIN-TOLERANCE, not bit-exact. The kernel's
//! arithmetic mirrors the scalar integrator operation-for-operation (explicit
//! Euler, identical f64 constants, no FMA contraction), so the SOLE divergence
//! is the in-kernel `cos`/`sin` (an LLVM intrinsic vs the scalar's libm). On a
//! libm-matching CPU it is effectively bit-identical, but CartPole is a chaotic
//! inverted pendulum: any ULP-level trig difference compounds exponentially, so
//! kernel and scalar trajectories may diverge over long (hundreds-of-step)
//! horizons. That is expected dynamical sensitivity, not an integrator bug. Trig
//! is kept in-kernel deliberately so the SAME kernel runs on a GPU backend later
//! (single source); the parity test validates the within-tolerance regime.
//!
//! Like the bare scalar env, `step` never truncates: the CartPole-v1 500-step
//! cap lives in the `EnvSpec`/TimeLimit wrapper, not here, so a balanced episode
//! runs until a physical termination.
//!
//! First real `cubecl-cpu` use in the workspace; gated behind the `cubecl-cpu`
//! feature so the default build never compiles or links cubecl. The launch tiles
//! a fixed `CubeDim` block across a `CubeCount` grid (indexed by `ABSOLUTE_POS`
//! with a length guard) so the cubecl-cpu thread count stays bounded regardless
//! of `num_envs` and the kernel stays valid on capped-block GPU backends.

#[cfg(feature = "cubecl-cpu")]
use cubecl::cpu::CpuRuntime;
use cubecl::prelude::*;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::server::Handle;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::WgpuRuntime;
use gymnasium_core::{
    batch_tensors,
    space::{BoxSpace, DiscreteSpace, Space},
    split_batched_tensor, BatchSpace, GymnasiumError, GymnasiumResult, Info, RenderOutput,
    VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions, VectorResetReturn,
    VectorStepReturn,
};
use rand::{rngs::SmallRng, Rng};

use super::cart_pole::{CartPoleConfig, CartPoleState};
use super::{observation, seeded_rng, DiscreteAction, Observation};

// MUST mirror super::cart_pole exactly (the parity test is the drift guard).
const X_THRESHOLD: f64 = 2.4;
const THETA_THRESHOLD_RADIANS: f64 = 12.0 * 2.0 * std::f64::consts::PI / 360.0;

/// Units per cube. cubecl-cpu maps one OS thread per unit, so a fixed block
/// bounds the thread count regardless of `num_envs`; <=1024 keeps it valid on
/// capped-block GPU backends. Lanes are tiled across a `CubeCount` grid.
const CARTPOLE_CUBE_BLOCK: u32 = 64;

/// Split `num_cubes` into a (possibly 2D) cube grid so no dimension exceeds wgpu's 65535 max
/// cubes-per-dimension — a 1D grid overflows for the large element counts the pixel render
/// produces (`N·C·H·W / block`). `ABSOLUTE_POS` linearizes across the whole grid, so the
/// kernels' `ABSOLUTE_POS < len` guard still covers the rounded-up excess.
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub(super) fn cube_grid(num_cubes: u32) -> CubeCount {
    const MAX: u32 = 65_535;
    if num_cubes <= MAX {
        CubeCount::Static(num_cubes, 1, 1)
    } else {
        // A 2D grid covers up to MAX*MAX cubes; beyond that a dimension would exceed MAX.
        // Unreachable in practice (MAX^2 cubes ≈ 2.7e11 elements) but assert rather than emit
        // an out-of-range grid the driver would reject cryptically. Would need a 3D grid.
        assert!(
            num_cubes <= MAX * MAX,
            "cube count {num_cubes} exceeds the 2D grid capacity (65535^2)"
        );
        let cy = num_cubes.div_ceil(MAX);
        let cx = num_cubes.div_ceil(cy);
        CubeCount::Static(cx, cy, 1)
    }
}

/// Pure f64 CartPole physics step, one unit per environment.
///
/// Arithmetic + association mirror `CartPoleEnv::step` (explicit Euler: position
/// uses the OLD velocity). Constants are f64 literals equal to the scalar env's
/// compile-time-derived constants (`1.0+0.1==1.1`, `0.1*0.5==0.05` in f64).
#[cfg(feature = "cubecl-cpu")]
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn cartpole_step_kernel(
    in_x: &Array<f64>,
    in_x_dot: &Array<f64>,
    in_theta: &Array<f64>,
    in_theta_dot: &Array<f64>,
    in_action: &Array<u32>,
    out_x: &mut Array<f64>,
    out_x_dot: &mut Array<f64>,
    out_theta: &mut Array<f64>,
    out_theta_dot: &mut Array<f64>,
) {
    // Tiled launch: ABSOLUTE_POS is the global lane index across the CubeCount
    // grid; lanes past num_envs (the block remainder) are guarded out.
    if ABSOLUTE_POS < in_x.len() {
        let idx = ABSOLUTE_POS;

        let gravity = 9.8f64;
        let masspole = 0.1f64;
        let total_mass = 1.1f64;
        let length = 0.5f64;
        let polemass_length = 0.05f64;
        let tau = 0.02f64;

        let x = in_x[idx];
        let x_dot = in_x_dot[idx];
        let theta = in_theta[idx];
        let theta_dot = in_theta_dot[idx];
        let force = select(in_action[idx] == 1u32, 10.0f64, -10.0f64);

        let costheta = theta.cos();
        let sintheta = theta.sin();

        let temp = (force + polemass_length * (theta_dot * theta_dot) * sintheta) / total_mass;
        let thetaacc = (gravity * sintheta - costheta * temp)
            / (length * (4.0f64 / 3.0f64 - masspole * (costheta * costheta) / total_mass));
        let xacc = temp - polemass_length * thetaacc * costheta / total_mass;

        out_x[idx] = x + tau * x_dot;
        out_x_dot[idx] = x_dot + tau * xacc;
        out_theta[idx] = theta + tau * theta_dot;
        out_theta_dot[idx] = theta_dot + tau * thetaacc;
    }
}

/// f32 mirror of `cartpole_step_kernel` for the wgpu runtime (WGSL has no f64). Same
/// arithmetic + association; only the element type (and hence precision) differs, so
/// parity vs the scalar env is within f32 tolerance, per the tiered-per-backend
/// determinism contract (GPU is seed-stable + within-tolerance, not bit-exact).
#[cfg(feature = "cubecl-wgpu")]
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn cartpole_step_kernel_f32(
    in_x: &Array<f32>,
    in_x_dot: &Array<f32>,
    in_theta: &Array<f32>,
    in_theta_dot: &Array<f32>,
    in_action: &Array<u32>,
    out_x: &mut Array<f32>,
    out_x_dot: &mut Array<f32>,
    out_theta: &mut Array<f32>,
    out_theta_dot: &mut Array<f32>,
) {
    if ABSOLUTE_POS < in_x.len() {
        let idx = ABSOLUTE_POS;
        let total_mass = 1.1f32;
        let length = 0.5f32;
        let polemass_length = 0.05f32;
        let tau = 0.02f32;
        let x = in_x[idx];
        let x_dot = in_x_dot[idx];
        let theta = in_theta[idx];
        let theta_dot = in_theta_dot[idx];
        let force = select(in_action[idx] == 1u32, 10.0f32, -10.0f32);
        let costheta = theta.cos();
        let sintheta = theta.sin();
        let temp = (force + polemass_length * (theta_dot * theta_dot) * sintheta) / total_mass;
        let thetaacc = (9.8f32 * sintheta - costheta * temp)
            / (length * (4.0f32 / 3.0f32 - 0.1f32 * (costheta * costheta) / total_mass));
        let xacc = temp - polemass_length * thetaacc * costheta / total_mass;
        out_x[idx] = x + tau * x_dot;
        out_x_dot[idx] = x_dot + tau * xacc;
        out_theta[idx] = theta + tau * theta_dot;
        out_theta_dot[idx] = theta_dot + tau * thetaacc;
    }
}

/// One uniform reset draw in [-0.05, 0.05) from a hashed counter — the in-kernel murmur3
/// PRNG (u32-only; cubecl 0.10 has no in-kernel RNG and WGSL has no u64). Used by the
/// autoreset kernel to draw a fresh CartPole init state entirely on-device.
#[cfg(feature = "cubecl-wgpu")]
#[cube]
fn reset_draw(counter: u32) -> f32 {
    let mut h = counter;
    h ^= h >> 16u32;
    h *= 0x85ebca6bu32;
    h ^= h >> 13u32;
    h *= 0xc2b2ae35u32;
    h ^= h >> 16u32;
    let masked = h & 0x00FFFFFFu32;
    -0.05f32 + (f32::cast_from(masked) / 16777216.0f32) * 0.1f32
}

/// Fully on-device CartPole step WITH NextStep autoreset (the resident collector's core).
/// Live lanes step physics + termination + reward; a lane whose `in_done` is set (it
/// terminated last step) is RESET instead — fresh init drawn on-device via [`reset_draw`]
/// keyed on `(seed, lane, episode)`, `reward = 0`, `first = 1`, per-lane `episode` counter
/// advanced. `in_done` is the prior step's `out_terminated` device handle, so a K-step
/// rollout resets terminated lanes with ZERO host sync. See [`WgpuResidentCartPole`].
#[cfg(feature = "cubecl-wgpu")]
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn cartpole_autoreset_step(
    in_x: &Array<f32>,
    in_x_dot: &Array<f32>,
    in_theta: &Array<f32>,
    in_theta_dot: &Array<f32>,
    in_action: &Array<u32>,
    in_done: &Array<u32>,
    seed: &Array<u32>,
    episode: &mut Array<u32>,
    out_x: &mut Array<f32>,
    out_x_dot: &mut Array<f32>,
    out_theta: &mut Array<f32>,
    out_theta_dot: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
    out_first: &mut Array<u32>,
) {
    if ABSOLUTE_POS < in_x.len() {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        if in_done[idx] == 1u32 {
            let ep = episode[idx];
            let base = seed[0] ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            out_x[idx] = reset_draw(base ^ 1u32);
            out_x_dot[idx] = reset_draw(base ^ 2u32);
            out_theta[idx] = reset_draw(base ^ 3u32);
            out_theta_dot[idx] = reset_draw(base ^ 4u32);
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            out_first[idx] = 1u32;
            episode[idx] = ep + 1u32;
        } else {
            let total_mass = 1.1f32;
            let length = 0.5f32;
            let polemass_length = 0.05f32;
            let tau = 0.02f32;
            let x = in_x[idx];
            let x_dot = in_x_dot[idx];
            let theta = in_theta[idx];
            let theta_dot = in_theta_dot[idx];
            let force = select(in_action[idx] == 1u32, 10.0f32, -10.0f32);
            let costheta = theta.cos();
            let sintheta = theta.sin();
            let temp = (force + polemass_length * (theta_dot * theta_dot) * sintheta) / total_mass;
            let thetaacc = (9.8f32 * sintheta - costheta * temp)
                / (length * (4.0f32 / 3.0f32 - 0.1f32 * (costheta * costheta) / total_mass));
            let xacc = temp - polemass_length * thetaacc * costheta / total_mass;
            let nx = x + tau * x_dot;
            let nth = theta + tau * theta_dot;
            out_x[idx] = nx;
            out_x_dot[idx] = x_dot + tau * xacc;
            out_theta[idx] = nth;
            out_theta_dot[idx] = theta_dot + tau * thetaacc;
            let x_thresh = 2.4f32;
            let theta_thresh = 0.2094395f32;
            let flags = select(nx < -x_thresh, 1u32, 0u32)
                + select(nx > x_thresh, 1u32, 0u32)
                + select(nth < -theta_thresh, 1u32, 0u32)
                + select(nth > theta_thresh, 1u32, 0u32);
            out_terminated[idx] = select(flags > 0u32, 1u32, 0u32);
            out_reward[idx] = 1.0f32;
            out_first[idx] = 0u32;
        }
    }
}

/// Pack the four per-dim resident state arrays into one row-major `[N, OBS_DIM]` obs buffer
/// (lane `i` → `out[i*OBS_DIM + d]`), entirely on-device. Lets the resident env hand a single
/// packed obs `Handle` to a consumer (e.g. a Burn policy net via the cubecl↔Burn bridge)
/// with no host round-trip — the shape a `[N, obs_dim]` tensor wants.
#[cfg(feature = "cubecl-wgpu")]
#[cube(launch)]
fn pack_obs(
    x: &Array<f32>,
    x_dot: &Array<f32>,
    theta: &Array<f32>,
    theta_dot: &Array<f32>,
    out: &mut Array<f32>,
) {
    if ABSOLUTE_POS < x.len() {
        let i = ABSOLUTE_POS;
        let base = i * 4; // OBS_DIM = 4 (CartPole)
        out[base] = x[i];
        out[base + 1] = x_dot[i];
        out[base + 2] = theta[i];
        out[base + 3] = theta_dot[i];
    }
}

/// Render each lane's CartPole state to a `[C, H, W]` grayscale image on-device, packed into
/// one `[N, C, H, W]` row-major buffer. Channel 0 = the current state; channel 1 = a short step
/// ahead (`x + x_dot·dt`, `θ + θ_dot·dt`) — the two frames let a conv net read velocity. The
/// cart is a bright bar whose column tracks `x`; the pole is a bright line above the pivot whose
/// slant tracks `θ`. Baked 16×16×2 (must match `WgpuResidentCartPole::RENDER_{H,W,C}`). Lets the
/// resident env hand a PIXEL obs `Handle` to a Burn conv policy — the wedge for the pixel
/// regime, with no host render.
#[cfg(feature = "cubecl-wgpu")]
#[cube(launch)]
fn render_pixels(
    x: &Array<f32>,
    x_dot: &Array<f32>,
    theta: &Array<f32>,
    theta_dot: &Array<f32>,
    out: &mut Array<f32>,
) {
    if ABSOLUTE_POS < out.len() {
        let idx = ABSOLUTE_POS;
        let w = 16usize;
        let h = 16usize;
        let hw = h * w; // 256 per channel
        let chw = 2usize * hw; // C = 2
        let i = idx / chw; // lane
        let rem = idx - i * chw;
        let ch = rem / hw; // channel (0 = now, 1 = ahead)
        let pix = rem - ch * hw;
        let r = pix / w; // row
        let col = pix - r * w; // col

        // Channel 1 renders a short step ahead, so the two frames encode velocity.
        let ahead = ch == 1usize;
        let dt = 0.15f32;
        let xv = select(ahead, x[i] + x_dot[i] * dt, x[i]);
        let thv = select(ahead, theta[i] + theta_dot[i] * dt, theta[i]);

        let wf = 16.0f32;
        let hf = 16.0f32;
        let rf = f32::cast_from(u32::cast_from(r));
        let cf = f32::cast_from(u32::cast_from(col));
        let cart_col = (xv / 4.8f32 + 0.5f32) * wf; // x in [-2.4, 2.4] -> [0, W)
        let pivot_row = hf - 3.0f32;

        // Cart: a bar in the bottom rows near `cart_col`.
        let dc = cf - cart_col;
        let adc = select(dc < 0.0f32, 0.0f32 - dc, dc);
        let is_cart = select(
            rf >= hf - 3.0f32,
            select(adc < 2.0f32, 1.0f32, 0.0f32),
            0.0f32,
        );

        // Pole: a line above the pivot whose column follows the angle.
        let pole_col = cart_col + (pivot_row - rf) * thv * 4.0f32;
        let dp = cf - pole_col;
        let adp = select(dp < 0.0f32, 0.0f32 - dp, dp);
        let is_pole = select(
            rf <= pivot_row,
            select(adp < 1.3f32, 1.0f32, 0.0f32),
            0.0f32,
        );

        out[idx] = select(is_cart > is_pole, is_cart, is_pole);
    }
}

/// A physics backend for [`CartPoleCubeVectorEnv`]: advances `n` lanes of f64 host state
/// one Euler step on a CubeCL runtime. The env's host-side orchestration (termination,
/// reward, autoreset, spaces) is runtime-agnostic; only this step differs.
///
/// - [`CpuPhysics`] (feature `cubecl-cpu`): the f64 kernel on the cubecl-cpu MLIR runtime.
/// - [`WgpuPhysics`] (feature `cubecl-wgpu`): the f32 kernel on the wgpu GPU runtime
///   (host f64 <-> device f32 at the boundary); GPU-resident, within-tolerance parity.
pub trait CartPolePhysics {
    fn new() -> Self;
    fn step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
}

/// f64 CartPole physics on the cubecl-cpu (MLIR) runtime.
#[cfg(feature = "cubecl-cpu")]
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuPhysics;

#[cfg(feature = "cubecl-cpu")]
impl CartPolePhysics for CpuPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = in_x.len();
        let client = CpuRuntime::client(&Default::default());

        let h_x = client.create_from_slice(f64::as_bytes(in_x));
        let h_x_dot = client.create_from_slice(f64::as_bytes(in_x_dot));
        let h_theta = client.create_from_slice(f64::as_bytes(in_theta));
        let h_theta_dot = client.create_from_slice(f64::as_bytes(in_theta_dot));
        let h_action = client.create_from_slice(u32::as_bytes(in_action));

        let bytes = n * core::mem::size_of::<f64>();
        let o_x = client.empty(bytes);
        let o_x_dot = client.empty(bytes);
        let o_theta = client.empty(bytes);
        let o_theta_dot = client.empty(bytes);

        let block = (n as u32).clamp(1, CARTPOLE_CUBE_BLOCK);
        let num_cubes = (n as u32).div_ceil(block);
        unsafe {
            cartpole_step_kernel::launch::<CpuRuntime>(
                &client,
                cube_grid(num_cubes),
                CubeDim::new_1d(block),
                ArrayArg::from_raw_parts(h_x, n),
                ArrayArg::from_raw_parts(h_x_dot, n),
                ArrayArg::from_raw_parts(h_theta, n),
                ArrayArg::from_raw_parts(h_theta_dot, n),
                ArrayArg::from_raw_parts(h_action, n),
                ArrayArg::from_raw_parts(o_x.clone(), n),
                ArrayArg::from_raw_parts(o_x_dot.clone(), n),
                ArrayArg::from_raw_parts(o_theta.clone(), n),
                ArrayArg::from_raw_parts(o_theta_dot.clone(), n),
            );
        }

        (
            f64::from_bytes(&client.read_one_unchecked(o_x)).to_vec(),
            f64::from_bytes(&client.read_one_unchecked(o_x_dot)).to_vec(),
            f64::from_bytes(&client.read_one_unchecked(o_theta)).to_vec(),
            f64::from_bytes(&client.read_one_unchecked(o_theta_dot)).to_vec(),
        )
    }
}

/// f32 CartPole physics on the wgpu GPU runtime. Host f64 state is narrowed to f32 for
/// the kernel and widened back on read (WGSL has no f64); parity is within f32 tolerance.
#[cfg(feature = "cubecl-wgpu")]
#[derive(Debug, Default, Clone, Copy)]
pub struct WgpuPhysics;

#[cfg(feature = "cubecl-wgpu")]
impl CartPolePhysics for WgpuPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = in_x.len();
        let client = WgpuRuntime::client(&Default::default());

        let narrow = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
        let fx = narrow(in_x);
        let fx_dot = narrow(in_x_dot);
        let ftheta = narrow(in_theta);
        let ftheta_dot = narrow(in_theta_dot);

        let h_x = client.create_from_slice(f32::as_bytes(&fx));
        let h_x_dot = client.create_from_slice(f32::as_bytes(&fx_dot));
        let h_theta = client.create_from_slice(f32::as_bytes(&ftheta));
        let h_theta_dot = client.create_from_slice(f32::as_bytes(&ftheta_dot));
        let h_action = client.create_from_slice(u32::as_bytes(in_action));

        let bytes = n * core::mem::size_of::<f32>();
        let o_x = client.empty(bytes);
        let o_x_dot = client.empty(bytes);
        let o_theta = client.empty(bytes);
        let o_theta_dot = client.empty(bytes);

        let block = (n as u32).clamp(1, CARTPOLE_CUBE_BLOCK);
        let num_cubes = (n as u32).div_ceil(block);
        unsafe {
            cartpole_step_kernel_f32::launch::<WgpuRuntime>(
                &client,
                cube_grid(num_cubes),
                CubeDim::new_1d(block),
                ArrayArg::from_raw_parts(h_x, n),
                ArrayArg::from_raw_parts(h_x_dot, n),
                ArrayArg::from_raw_parts(h_theta, n),
                ArrayArg::from_raw_parts(h_theta_dot, n),
                ArrayArg::from_raw_parts(h_action, n),
                ArrayArg::from_raw_parts(o_x.clone(), n),
                ArrayArg::from_raw_parts(o_x_dot.clone(), n),
                ArrayArg::from_raw_parts(o_theta.clone(), n),
                ArrayArg::from_raw_parts(o_theta_dot.clone(), n),
            );
        }

        let widen = |h| -> Vec<f64> {
            f32::from_bytes(&client.read_one_unchecked(h))
                .iter()
                .map(|&x| x as f64)
                .collect()
        };
        (
            widen(o_x),
            widen(o_x_dot),
            widen(o_theta),
            widen(o_theta_dot),
        )
    }
}

/// Batched CartPole whose per-step physics runs as a `cubecl-cpu` MLIR kernel.
///
/// State is held host-side (one `CartPoleState` per worker); each `step` packs
/// the live workers into device arrays, launches one kernel over all lanes, and
/// reads the next f64 state back. Single-cube launch: `num_envs` must fit one
/// `CubeDim` (fine for the parity suite; large N would tile via `CubeCount`).
pub struct CartPoleCubeVectorEnv<P: CartPolePhysics> {
    physics: P,
    cfg: CartPoleConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    batched_action_space: BatchSpace<DiscreteSpace>,
    batched_observation_space: BatchSpace<BoxSpace<f32>>,
    auto_reset_mode: VectorAutoResetMode,
    rng: SmallRng,
    states: Vec<Option<CartPoleState>>,
    done: Vec<bool>,
    steps_beyond_terminated: Vec<Option<u64>>,
    closed: bool,
}

/// f64 physics on the cubecl-cpu MLIR runtime — the original single-source env.
#[cfg(feature = "cubecl-cpu")]
pub type CubeCartPoleVectorEnv = CartPoleCubeVectorEnv<CpuPhysics>;

/// f32 physics on the wgpu GPU runtime — the GPU-resident on-device env (the "wedge").
#[cfg(feature = "cubecl-wgpu")]
pub type WgpuCartPoleVectorEnv = CartPoleCubeVectorEnv<WgpuPhysics>;

impl<P: CartPolePhysics> CartPoleCubeVectorEnv<P> {
    pub fn new(
        cfg: CartPoleConfig,
        num_envs: usize,
        auto_reset_mode: VectorAutoResetMode,
    ) -> GymnasiumResult<Self> {
        if num_envs == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "CubeCartPoleVectorEnv requires num_envs >= 1".to_string(),
            ));
        }
        if cfg.reset_low >= cfg.reset_high {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "CartPole reset_low must be smaller than reset_high ({} >= {})",
                cfg.reset_low, cfg.reset_high,
            )));
        }

        let high = [
            X_THRESHOLD * 2.0,
            f64::INFINITY,
            THETA_THRESHOLD_RADIANS * 2.0,
            f64::INFINITY,
        ];
        let observation_space = BoxSpace::new_independent_bounds(
            vec![4],
            high.into_iter()
                .map(|value| (-(value as f32), value as f32))
                .collect(),
        )?;
        let action_space = DiscreteSpace::new(2)?;

        Ok(Self {
            physics: P::new(),
            rng: seeded_rng(cfg.seed),
            batched_action_space: BatchSpace::new::<usize, DiscreteAction>(
                action_space.clone(),
                num_envs,
            )?,
            batched_observation_space: BatchSpace::new::<f32, Observation>(
                observation_space.clone(),
                num_envs,
            )?,
            action_space,
            observation_space,
            auto_reset_mode,
            states: vec![None; num_envs],
            done: vec![false; num_envs],
            steps_beyond_terminated: vec![None; num_envs],
            cfg,
            closed: false,
        })
    }

    fn ensure_open(&self, operation: &str) -> GymnasiumResult<()> {
        if self.closed {
            Err(GymnasiumError::EnvLifecycleError(format!(
                "{operation} called after close"
            )))
        } else {
            Ok(())
        }
    }

    fn reset_mask(&self, options: &VectorResetOptions) -> GymnasiumResult<Vec<bool>> {
        match options.reset_mask() {
            Some(mask) => {
                if mask.len() != self.num_envs() {
                    return Err(GymnasiumError::ValueError(format!(
                        "Reset mask must have length {}, got {}",
                        self.num_envs(),
                        mask.len()
                    )));
                }
                if !mask.iter().any(|&should_reset| should_reset) {
                    return Err(GymnasiumError::ValueError(
                        "Reset mask must reset at least one worker".to_string(),
                    ));
                }
                Ok(mask.to_vec())
            }
            None => Ok(vec![true; self.num_envs()]),
        }
    }

    fn sample_initial_state(&mut self) -> CartPoleState {
        let low = self.cfg.reset_low;
        let high = self.cfg.reset_high;
        CartPoleState::new(
            self.rng.random_range(low..high),
            self.rng.random_range(low..high),
            self.rng.random_range(low..high),
            self.rng.random_range(low..high),
        )
    }

    fn reset_state(&mut self) -> CartPoleState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| self.sample_initial_state())
    }

    fn terminated(state: CartPoleState) -> bool {
        state.x < -X_THRESHOLD
            || state.x > X_THRESHOLD
            || state.theta < -THETA_THRESHOLD_RADIANS
            || state.theta > THETA_THRESHOLD_RADIANS
    }

    fn obs_of(state: CartPoleState) -> GymnasiumResult<Observation> {
        observation([state.x, state.x_dot, state.theta, state.theta_dot])
    }

    fn reward_for(&mut self, worker: usize, terminated: bool) -> f32 {
        let sutton_barto = self.cfg.sutton_barto_reward;
        if terminated {
            // The `Some` arm mirrors the scalar env's "reward 0 after the terminal
            // step" rule. Under the vector autoreset contract it is never taken (a
            // done worker is reset or errored before being re-stepped), so a
            // terminating step always sees `None`; kept for scalar fidelity.
            if let Some(steps) = &mut self.steps_beyond_terminated[worker] {
                *steps += 1;
                if sutton_barto {
                    -1.0
                } else {
                    0.0
                }
            } else {
                self.steps_beyond_terminated[worker] = Some(0);
                if sutton_barto {
                    -1.0
                } else {
                    1.0
                }
            }
        } else if sutton_barto {
            0.0
        } else {
            1.0
        }
    }
}

impl<P: CartPolePhysics> VectorEnv for CartPoleCubeVectorEnv<P> {
    type DType = f32;
    type TensorLike = Observation;
    type BatchedTensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type BatchedActionTensorLike = DiscreteAction;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type BatchedActionSpace = BatchSpace<DiscreteSpace>;
    type BatchedObservationSpace = BatchSpace<BoxSpace<f32>>;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        self.states.len()
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        &self.batched_action_space
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        &self.batched_observation_space
    }

    fn reset(&mut self, options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_open("reset")?;
        let reset_mask = self.reset_mask(&options)?;
        let mut infos = Vec::with_capacity(self.num_envs());
        let mut observations = Vec::with_capacity(self.num_envs());

        for (worker_index, should_reset) in reset_mask.iter().copied().enumerate() {
            if should_reset {
                let state = self.reset_state();
                self.states[worker_index] = Some(state);
                self.done[worker_index] = false;
                self.steps_beyond_terminated[worker_index] = None;
                infos.push(Some(Info::new()));
                observations.push(Self::obs_of(state)?);
            } else {
                let state = self.states[worker_index].ok_or_else(|| {
                    GymnasiumError::EnvLifecycleError(format!(
                        "worker {worker_index} has no cached observation"
                    ))
                })?;
                infos.push(None);
                observations.push(Self::obs_of(state)?);
            }
        }

        Ok(VectorResetReturn {
            observations: batch_tensors::<f32, Observation>(observations.iter())?,
            infos: VectorInfo::from_optional_infos(self.num_envs(), infos)?,
            reset_mask,
        })
    }

    fn step(
        &mut self,
        actions: Self::BatchedActionTensorLike,
    ) -> GymnasiumResult<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_open("step")?;
        let num_envs = self.num_envs();
        let actions = split_batched_tensor::<usize, DiscreteAction>(
            &actions,
            num_envs,
            self.action_space.shape(),
        )?;

        // Pack live state + action for every lane (done lanes carry their terminal
        // state; their physics output is ignored in favour of a reset).
        let mut in_x = vec![0.0f64; num_envs];
        let mut in_x_dot = vec![0.0f64; num_envs];
        let mut in_theta = vec![0.0f64; num_envs];
        let mut in_theta_dot = vec![0.0f64; num_envs];
        let mut in_action = vec![0u32; num_envs];
        for (worker_index, action) in actions.iter().enumerate() {
            if let Some(issue) = self.action_space.check(action).issue() {
                return Err(GymnasiumError::SpaceError(issue.to_string()));
            }
            let value = action.as_slice_memory_order().ok_or_else(|| {
                GymnasiumError::ValueError("CartPole action must be contiguous".to_string())
            })?[0];
            in_action[worker_index] = value as u32;

            // Pre-pass validation (atomicity): reject misuse BEFORE the kernel
            // launch or any state mutation, mirroring SyncVectorEnv's pre-pass so
            // a mid-batch error never leaves the env half-stepped.
            if self.done[worker_index] {
                if matches!(self.auto_reset_mode, VectorAutoResetMode::Disabled) {
                    return Err(GymnasiumError::EnvLifecycleError(format!(
                        "worker {worker_index} needs reset"
                    )));
                }
            } else if self.states[worker_index].is_none() {
                return Err(GymnasiumError::EnvLifecycleError(format!(
                    "worker {worker_index} needs reset"
                )));
            }

            if let Some(state) = self.states[worker_index] {
                in_x[worker_index] = state.x;
                in_x_dot[worker_index] = state.x_dot;
                in_theta[worker_index] = state.theta;
                in_theta_dot[worker_index] = state.theta_dot;
            }
        }

        let (next_x, next_x_dot, next_theta, next_theta_dot) =
            self.physics
                .step(&in_x, &in_x_dot, &in_theta, &in_theta_dot, &in_action);

        let mut observations = Vec::with_capacity(num_envs);
        let mut infos = Vec::with_capacity(num_envs);
        let mut final_infos = Vec::with_capacity(num_envs);
        let mut rewards = Vec::with_capacity(num_envs);
        let mut terminations = Vec::with_capacity(num_envs);
        let mut truncations = Vec::with_capacity(num_envs);
        let mut auto_reset_mask = vec![false; num_envs];
        let mut final_observation_mask = vec![false; num_envs];
        let mut final_observations = Vec::with_capacity(num_envs);

        for worker_index in 0..num_envs {
            if self.done[worker_index] {
                match self.auto_reset_mode {
                    VectorAutoResetMode::NextStep => {
                        let state = self.reset_state();
                        self.states[worker_index] = Some(state);
                        self.done[worker_index] = false;
                        self.steps_beyond_terminated[worker_index] = None;
                        let obs = Self::obs_of(state)?;
                        observations.push(obs.clone());
                        final_observations.push(obs);
                        infos.push(Some(Info::new()));
                        final_infos.push(None);
                        rewards.push(0.0);
                        terminations.push(false);
                        truncations.push(false);
                        auto_reset_mask[worker_index] = true;
                        continue;
                    }
                    // Disabled-done is rejected in the pre-pass; SameStep never
                    // parks a worker as `done` (it resets inline at termination).
                    VectorAutoResetMode::SameStep | VectorAutoResetMode::Disabled => {
                        unreachable!("done worker under non-NextStep mode is pre-validated")
                    }
                }
            }

            // `states[worker_index]` is guaranteed `Some` by the pre-pass.
            let next = CartPoleState::new(
                next_x[worker_index],
                next_x_dot[worker_index],
                next_theta[worker_index],
                next_theta_dot[worker_index],
            );
            let terminated = Self::terminated(next);
            let reward = self.reward_for(worker_index, terminated);
            let next_obs = Self::obs_of(next)?;
            self.states[worker_index] = Some(next);

            rewards.push(reward);
            terminations.push(terminated);
            truncations.push(false);

            if terminated {
                final_observation_mask[worker_index] = true;
                final_observations.push(next_obs.clone());
                final_infos.push(Some(Info::new()));
                match self.auto_reset_mode {
                    VectorAutoResetMode::NextStep | VectorAutoResetMode::Disabled => {
                        observations.push(next_obs);
                        infos.push(Some(Info::new()));
                        self.done[worker_index] = true;
                    }
                    VectorAutoResetMode::SameStep => {
                        let state = self.reset_state();
                        self.states[worker_index] = Some(state);
                        self.done[worker_index] = false;
                        self.steps_beyond_terminated[worker_index] = None;
                        observations.push(Self::obs_of(state)?);
                        infos.push(Some(Info::new()));
                        auto_reset_mask[worker_index] = true;
                    }
                }
            } else {
                observations.push(next_obs.clone());
                final_observations.push(next_obs);
                infos.push(Some(Info::new()));
                final_infos.push(None);
            }
        }

        Ok(VectorStepReturn {
            observations: batch_tensors::<f32, Observation>(observations.iter())?,
            rewards,
            terminations,
            truncations,
            infos: VectorInfo::from_optional_infos(num_envs, infos)?,
            auto_reset_mask,
            final_observation_mask: final_observation_mask.clone(),
            final_observations: final_observation_mask
                .iter()
                .any(|value| *value)
                .then(|| batch_tensors::<f32, Observation>(final_observations.iter()))
                .transpose()?,
            final_infos: VectorInfo::from_optional_infos(num_envs, final_infos)?,
        })
    }

    fn render(&mut self) -> GymnasiumResult<Vec<Box<dyn RenderOutput>>> {
        self.ensure_open("render")?;
        Ok(Vec::new())
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.closed = true;
        Ok(())
    }
}

/// A fully GPU-RESIDENT batched CartPole on the wgpu runtime — the multi-step wedge API.
/// State (`x, x_dot, theta, theta_dot`) lives as device tensors held across steps;
/// [`Self::step_k`] runs K steps via [`cartpole_autoreset_step`] with NO host read between
/// them (physics + termination + reward + on-device NextStep autoreset via an in-kernel
/// murmur3 PRNG), reading the whole K-step sequence in ONE batch at the end. This is the
/// shape oniro's driver calls for GPU-resident collection.
///
/// f32/wgpu → seed-stable + within-tolerance, not bit-exact (WGSL has no f64). CartPole
/// constants and the `[-0.05, 0.05]` reset range are baked into the kernel.
///
/// SCALE NOTE: [`Self::step_k`] tiles its kernels across a `CubeCount` grid (block =
/// `CARTPOLE_CUBE_BLOCK`), so `num_envs` is unbounded — the kernels length-guard every lane
/// (`ABSOLUTE_POS < len`), like [`CartPolePhysics::step`]. Large N is exactly where a
/// GPU-resident collector can beat CPU collection (which steps N envs serially). `step_k`
/// keeps 7·K output buffers device-resident until the single end-of-rollout read, so device
/// memory scales with K (fine for bounded rollouts; chunk very long ones).
#[cfg(feature = "cubecl-wgpu")]
pub struct WgpuResidentCartPole {
    num_envs: usize,
    state_x: Handle,
    state_x_dot: Handle,
    state_theta: Handle,
    state_theta_dot: Handle,
    done: Handle,
    episode: Handle,
    seed_handle: Handle,
}

/// One K-step GPU-resident rollout from [`WgpuResidentCartPole::step_k`]: per-step,
/// per-lane sequences, all read in a single batch at the end.
#[cfg(feature = "cubecl-wgpu")]
#[derive(Debug, Clone)]
pub struct ResidentRollout {
    /// `[K][N]` observations, each `[x, x_dot, theta, theta_dot]`.
    pub observations: Vec<Vec<[f32; 4]>>,
    /// `[K][N]` reward (1.0 on a live step, 0.0 on a reset step).
    pub rewards: Vec<Vec<f32>>,
    /// `[K][N]` termination flags.
    pub terminated: Vec<Vec<bool>>,
    /// `[K][N]` episode-start flags (lanes reset this step).
    pub first: Vec<Vec<bool>>,
}

/// The per-transition device signals from [`WgpuResidentCartPole::step_device`] — moved to
/// [`super::resident`] as the env-agnostic transition type; re-exported here so the
/// `cart_pole_cubecl::DeviceStep` path (and its `lib.rs` re-export) keep resolving.
#[cfg(feature = "cubecl-wgpu")]
pub use super::resident::DeviceStep;

#[cfg(feature = "cubecl-wgpu")]
struct StepHandles {
    ox: Handle,
    oxd: Handle,
    oth: Handle,
    othd: Handle,
    oterm: Handle,
    orew: Handle,
    ofirst: Handle,
}

#[cfg(feature = "cubecl-wgpu")]
impl WgpuResidentCartPole {
    /// CartPole observation dimensionality.
    pub const OBS_DIM: usize = 4;
    /// CartPole discrete action count.
    pub const N_ACTIONS: usize = 2;
    /// Rendered pixel-obs channels (frame now + a short step ahead → encodes velocity).
    pub const RENDER_C: usize = 2;
    /// Rendered pixel-obs height. Must match the `render_pixels` kernel's baked size.
    pub const RENDER_H: usize = 16;
    /// Rendered pixel-obs width. Must match the `render_pixels` kernel's baked size.
    pub const RENDER_W: usize = 16;

    /// Build a resident CartPole for `num_envs` lanes with RNG `seed`. All lanes start
    /// "done", so the first [`Self::reset`] draws a fresh on-device init state per lane.
    pub fn new(num_envs: usize, seed: u64) -> Self {
        assert!(num_envs >= 1, "num_envs must be >= 1");
        let client = WgpuRuntime::client(&Default::default());
        let zeros_f = vec![0u8; num_envs * core::mem::size_of::<f32>()];
        let ones_u: Vec<u32> = vec![1; num_envs];
        let zeros_u: Vec<u32> = vec![0; num_envs];
        Self {
            num_envs,
            state_x: client.create_from_slice(&zeros_f),
            state_x_dot: client.create_from_slice(&zeros_f),
            state_theta: client.create_from_slice(&zeros_f),
            state_theta_dot: client.create_from_slice(&zeros_f),
            done: client.create_from_slice(u32::as_bytes(&ones_u)),
            episode: client.create_from_slice(u32::as_bytes(&zeros_u)),
            seed_handle: client.create_from_slice(u32::as_bytes(&[seed as u32])),
        }
    }

    /// Number of parallel lanes.
    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// The CURRENT resident observation as ONE row-major `[N, OBS_DIM]` device buffer (lane
    /// `i` at `out[i*OBS_DIM ..][..OBS_DIM]`), packed on-device from the four per-dim state
    /// handles via [`pack_obs`] — no host read. This is the obs `Handle` a policy net wraps
    /// (bridge it to a Burn `Tensor<Wgpu>`); it is a fresh buffer independent of the resident
    /// state, so holding/reading it never blocks a later step.
    pub fn obs_packed_handle(&self) -> Handle {
        let client = WgpuRuntime::client(&Default::default());
        let n = self.num_envs;
        let out = client.empty(n * Self::OBS_DIM * core::mem::size_of::<f32>());
        // Tiled across a CubeCount grid (block = CARTPOLE_CUBE_BLOCK) so N is unbounded — the
        // kernel guards `ABSOLUTE_POS < x.len()`. Mirrors `CartPolePhysics::step`.
        let block = (n as u32).clamp(1, CARTPOLE_CUBE_BLOCK);
        let num_cubes = (n as u32).div_ceil(block);
        unsafe {
            pack_obs::launch::<WgpuRuntime>(
                &client,
                cube_grid(num_cubes),
                CubeDim::new_1d(block),
                ArrayArg::from_raw_parts(self.state_x.clone(), n),
                ArrayArg::from_raw_parts(self.state_x_dot.clone(), n),
                ArrayArg::from_raw_parts(self.state_theta.clone(), n),
                ArrayArg::from_raw_parts(self.state_theta_dot.clone(), n),
                ArrayArg::from_raw_parts(out.clone(), n * Self::OBS_DIM),
            );
        }
        out
    }

    /// The CURRENT resident state RENDERED as pixels — one `[N, C, H, W]` (C·H·W = 2·16·16)
    /// row-major device buffer, drawn on-device by [`render_pixels`] (no host render). This is
    /// the PIXEL obs `Handle` a conv policy wraps (bridge to a Burn `Tensor<Wgpu, 4>`); the
    /// pixel regime where the wedge compounds — GPU-parallel rendering AND a GPU-favorable
    /// Conv2d update. Independent fresh buffer, so reading it never blocks a later step.
    pub fn render_packed_handle(&self) -> Handle {
        let client = WgpuRuntime::client(&Default::default());
        let n = self.num_envs;
        let elems = n * Self::RENDER_C * Self::RENDER_H * Self::RENDER_W;
        let out = client.empty(elems * core::mem::size_of::<f32>());
        let block = (elems as u32).clamp(1, CARTPOLE_CUBE_BLOCK);
        let num_cubes = (elems as u32).div_ceil(block);
        unsafe {
            render_pixels::launch::<WgpuRuntime>(
                &client,
                cube_grid(num_cubes),
                CubeDim::new_1d(block),
                ArrayArg::from_raw_parts(self.state_x.clone(), n),
                ArrayArg::from_raw_parts(self.state_x_dot.clone(), n),
                ArrayArg::from_raw_parts(self.state_theta.clone(), n),
                ArrayArg::from_raw_parts(self.state_theta_dot.clone(), n),
                ArrayArg::from_raw_parts(out.clone(), elems),
            );
        }
        out
    }

    /// Launch one on-device step (physics + termination + reward + autoreset), advance the
    /// resident state + `done` in place, and return this step's output handles for reading.
    fn launch_step(&mut self, actions: &[u32]) -> StepHandles {
        assert_eq!(
            actions.len(),
            self.num_envs,
            "actions len must equal num_envs"
        );
        let client = WgpuRuntime::client(&Default::default());
        let action_h = client.create_from_slice(u32::as_bytes(actions));
        self.launch_step_handle(action_h)
    }

    /// [`Self::launch_step`] driven by an already-on-device action handle (`[N]` u32 bytes;
    /// the caller guarantees length N). The seam the fully-on-device wedge uses — the action
    /// handle comes straight from an on-device policy, never via the host.
    fn launch_step_handle(&mut self, action_h: Handle) -> StepHandles {
        let client = WgpuRuntime::client(&Default::default());
        let n = self.num_envs;
        let bf = n * core::mem::size_of::<f32>();
        let bu = n * core::mem::size_of::<u32>();
        let ox = client.empty(bf);
        let oxd = client.empty(bf);
        let oth = client.empty(bf);
        let othd = client.empty(bf);
        let oterm = client.empty(bu);
        let orew = client.empty(bf);
        let ofirst = client.empty(bu);
        // Tiled across a CubeCount grid (block = CARTPOLE_CUBE_BLOCK) so N is unbounded — the
        // kernel guards `ABSOLUTE_POS < in_x.len()`. Mirrors `CartPolePhysics::step`.
        let block = (n as u32).clamp(1, CARTPOLE_CUBE_BLOCK);
        let num_cubes = (n as u32).div_ceil(block);
        unsafe {
            cartpole_autoreset_step::launch::<WgpuRuntime>(
                &client,
                cube_grid(num_cubes),
                CubeDim::new_1d(block),
                ArrayArg::from_raw_parts(self.state_x.clone(), n),
                ArrayArg::from_raw_parts(self.state_x_dot.clone(), n),
                ArrayArg::from_raw_parts(self.state_theta.clone(), n),
                ArrayArg::from_raw_parts(self.state_theta_dot.clone(), n),
                ArrayArg::from_raw_parts(action_h, n),
                ArrayArg::from_raw_parts(self.done.clone(), n),
                ArrayArg::from_raw_parts(self.seed_handle.clone(), 1),
                ArrayArg::from_raw_parts(self.episode.clone(), n),
                ArrayArg::from_raw_parts(ox.clone(), n),
                ArrayArg::from_raw_parts(oxd.clone(), n),
                ArrayArg::from_raw_parts(oth.clone(), n),
                ArrayArg::from_raw_parts(othd.clone(), n),
                ArrayArg::from_raw_parts(oterm.clone(), n),
                ArrayArg::from_raw_parts(orew.clone(), n),
                ArrayArg::from_raw_parts(ofirst.clone(), n),
            );
        }
        // Resident: outputs become the next step's state; `done` = this step's terminated.
        self.state_x = ox.clone();
        self.state_x_dot = oxd.clone();
        self.state_theta = oth.clone();
        self.state_theta_dot = othd.clone();
        self.done = oterm.clone();
        StepHandles {
            ox,
            oxd,
            oth,
            othd,
            oterm,
            orew,
            ofirst,
        }
    }

    /// Reset all lanes to fresh on-device init states; return the initial `[N]`
    /// observations. Runs one autoreset step with every lane `done`.
    pub fn reset(&mut self) -> Vec<[f32; 4]> {
        let client = WgpuRuntime::client(&Default::default());
        let ones_u: Vec<u32> = vec![1; self.num_envs];
        let zeros_u: Vec<u32> = vec![0; self.num_envs];
        self.done = client.create_from_slice(u32::as_bytes(&ones_u));
        self.episode = client.create_from_slice(u32::as_bytes(&zeros_u));
        let h = self.launch_step(&vec![0u32; self.num_envs]);
        let client = WgpuRuntime::client(&Default::default());
        let xs = f32::from_bytes(&client.read_one_unchecked(h.ox)).to_vec();
        let xds = f32::from_bytes(&client.read_one_unchecked(h.oxd)).to_vec();
        let ths = f32::from_bytes(&client.read_one_unchecked(h.oth)).to_vec();
        let thds = f32::from_bytes(&client.read_one_unchecked(h.othd)).to_vec();
        (0..self.num_envs)
            .map(|i| [xs[i], xds[i], ths[i], thds[i]])
            .collect()
    }

    /// One resident step driven by a DEVICE action handle (`[N]` u32 bytes), for the fully
    /// on-device wedge: the action comes straight from an on-device policy (e.g. a Burn net
    /// via the cubecl↔Burn bridge) and never touches the host. Advances the resident state +
    /// `done` in place; returns this transition's reward / terminated / first handles (device
    /// — batch-read at the end). Pair with [`Self::obs_packed_handle`] for the next obs.
    pub fn step_device(&mut self, action: Handle) -> DeviceStep {
        let h = self.launch_step_handle(action);
        DeviceStep {
            reward: h.orew,
            terminated: h.oterm,
            first: h.ofirst,
        }
    }

    /// Run `actions.len()` GPU-resident steps (one `[N]` action row each), collecting the
    /// whole sequence with a SINGLE host sync at the end. Terminations reset on-device
    /// mid-rollout (NextStep) with no host involvement between steps.
    pub fn step_k(&mut self, actions: &[Vec<u32>]) -> ResidentRollout {
        let k = actions.len();
        // Each launch keeps 7 output buffers device-resident (state + reward + term + first);
        // they stay alive until the single batch read below, so device memory scales with K.
        let mut handles = Vec::with_capacity(k);
        for row in actions {
            handles.push(self.launch_step(row));
        }
        let client = WgpuRuntime::client(&Default::default());
        let n = self.num_envs;
        let mut observations = Vec::with_capacity(k);
        let mut rewards = Vec::with_capacity(k);
        let mut terminated = Vec::with_capacity(k);
        let mut first = Vec::with_capacity(k);
        for h in handles {
            let xs = f32::from_bytes(&client.read_one_unchecked(h.ox)).to_vec();
            let xds = f32::from_bytes(&client.read_one_unchecked(h.oxd)).to_vec();
            let ths = f32::from_bytes(&client.read_one_unchecked(h.oth)).to_vec();
            let thds = f32::from_bytes(&client.read_one_unchecked(h.othd)).to_vec();
            let term = u32::from_bytes(&client.read_one_unchecked(h.oterm)).to_vec();
            let rew = f32::from_bytes(&client.read_one_unchecked(h.orew)).to_vec();
            let fst = u32::from_bytes(&client.read_one_unchecked(h.ofirst)).to_vec();
            observations.push((0..n).map(|i| [xs[i], xds[i], ths[i], thds[i]]).collect());
            rewards.push(rew);
            terminated.push(term.iter().map(|&t| t == 1).collect());
            first.push(fst.iter().map(|&f| f == 1).collect());
        }
        ResidentRollout {
            observations,
            rewards,
            terminated,
            first,
        }
    }
}

/// The resident CartPole as a generic [`ResidentPixelEnv`] (its pixel render bakes a lookahead
/// frame; contrast the honest single-frame [`super::flappy_cubecl::WgpuResidentFlappy`]). Lets
/// oniro's generic conv-DQN collector drive CartPole and Flappy through one code path. Methods
/// forward to the inherent impls (fully-qualified to disambiguate from these same-named trait
/// methods).
#[cfg(feature = "cubecl-wgpu")]
impl super::resident::ResidentPixelEnv for WgpuResidentCartPole {
    const N_ACTIONS: usize = 2;
    const RENDER_C: usize = 2;
    const RENDER_H: usize = 16;
    const RENDER_W: usize = 16;

    fn new(num_envs: usize, seed: u64) -> Self {
        WgpuResidentCartPole::new(num_envs, seed)
    }

    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn reset_env(&mut self) {
        let _ = WgpuResidentCartPole::reset(self);
    }

    fn render_packed_handle(&self) -> Handle {
        WgpuResidentCartPole::render_packed_handle(self)
    }

    fn step_device(&mut self, action: Handle) -> DeviceStep {
        WgpuResidentCartPole::step_device(self, action)
    }
}
