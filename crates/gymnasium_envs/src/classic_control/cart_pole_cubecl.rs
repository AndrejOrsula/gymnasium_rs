//! CubeCL-backed batched CartPole — the opt-in perf-tier mirror of the scalar
//! [`super::cart_pole::CartPoleEnv`].
//!
//! The `#[cube]` kernel performs ONLY the f64 physics step; termination, reward,
//! observation narrowing (f64->f32) and NextStep autoreset are orchestrated
//! host-side using the SAME constants as the scalar env, so those parts are
//! bit-identical. Reset states are drawn host-side with the same `StdRng` as
//! the scalar env, so seeded runs reproduce exactly (run-to-run determinism is
//! bit-exact) and portable across native and wasm32 targets.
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
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
#[cfg(feature = "cubecl-wgpu")]
use gymnasium_core::CubeClWgpuBuffer;
use gymnasium_core::{
    BatchSpace, EnvParams, EnvironmentOperation, GymnasiumError, GymnasiumResult, Info,
    MutationDisposition, RenderOutput, VectorAutoResetMode, VectorEnv, VectorInfo, VectorOperation,
    VectorResetOptions, VectorResetReturn, VectorStepReturn, batch_tensors,
    space::{BoxSpace, DiscreteSpace, Space},
    split_batched_tensor,
};
use rand::{RngExt, rngs::StdRng};

use super::cart_pole::{CartPoleConfig, CartPoleState, validate_cart_pole_config};
use super::cart_pole_params as param_layout;
use super::cart_pole_params::{CART_POLE_PARAM_COUNT, CartPoleParams};
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
use super::resident::catch_provider_panic;
/// Resident CartPole's per-lane scene, drawn from the packed state lease.
///
/// The lane's own parameters set the drawing ranges, so a lane retargeted to a longer pole or a
/// wider track is drawn with one, exactly as the host environment's `render()` is.
#[cfg(feature = "cubecl-wgpu")]
impl super::resident::ResidentSceneEnv for WgpuResidentCartPole {
    fn lane_scenes(&self) -> GymnasiumResult<Vec<gymnasium_core::Scene>> {
        self.core.ensure_ready(EnvironmentOperation::Render)?;
        let num_envs = self.core.num_envs;
        let values = read_device_values::<f32>(
            &self.core.client(),
            self.core.state.clone(),
            num_envs * Self::OBS_DIM,
            "CartPole scene state",
        )?;
        values
            .chunks_exact(Self::OBS_DIM)
            .enumerate()
            .map(|(lane, obs)| {
                let params = CartPoleParams::from_values(&self.core.lane_params_f64(lane)?)?;
                let state = CartPoleState::new(
                    f64::from(obs[0]),
                    f64::from(obs[1]),
                    f64::from(obs[2]),
                    f64::from(obs[3]),
                );
                Ok(super::visual::cart_pole_scene(state, &params))
            })
            .collect()
    }
}

#[cfg(all(test, feature = "cubecl-wgpu"))]
use super::resident::ResidentFailureStage;
#[cfg(feature = "cubecl-wgpu")]
use super::resident::{
    ActionValidationSpec, DeviceRead, ResidentCore, check_resident_params, hash_draw,
    read_device_bytes_batch, read_device_values, resident_lease, runtime_client,
    validate_buffer_bytes, validate_device_discrete_action_buffer,
    validate_device_discrete_action_buffer_async, validate_host_discrete_action_row,
    validate_host_discrete_action_rows,
};
use super::resident::{launch_dims, validate_launch_elements};
use super::{DiscreteAction, Observation, observation, seeded_rng};

/// Units per cube. cubecl-cpu maps one OS thread per unit, so a fixed block
/// bounds the thread count regardless of `num_envs`; <=1024 keeps it valid on
/// capped-block GPU backends. Lanes are tiled across a `CubeCount` grid.
const CARTPOLE_CUBE_BLOCK: u32 = 64;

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
    params: &Array<f64>,
    out_x: &mut Array<f64>,
    out_x_dot: &mut Array<f64>,
    out_theta: &mut Array<f64>,
    out_theta_dot: &mut Array<f64>,
) {
    // Tiled launch: ABSOLUTE_POS is the global lane index across the CubeCount
    // grid; lanes past num_envs (the block remainder) are guarded out.
    if ABSOLUTE_POS < in_x.len() {
        let idx = ABSOLUTE_POS;

        // Per-lane parameters, one flat row of CART_POLE_PARAM_COUNT slots per lane. The indices
        // are the ones `cart_pole_params` publishes; the host test pins them against the schema.
        let p = idx * CART_POLE_PARAM_COUNT;
        let gravity = params[p + param_layout::IDX_GRAVITY];
        let masspole = params[p + param_layout::IDX_MASS_POLE];
        let total_mass = params[p + param_layout::IDX_MASS_CART] + masspole;
        let length = params[p + param_layout::IDX_LENGTH];
        let polemass_length = masspole * length;
        let force_mag = params[p + param_layout::IDX_FORCE_MAG];
        let tau = params[p + param_layout::IDX_TAU];

        let x = in_x[idx];
        let x_dot = in_x_dot[idx];
        let theta = in_theta[idx];
        let theta_dot = in_theta_dot[idx];
        let force = select(in_action[idx] == 1u32, force_mag, 0.0f64 - force_mag);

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
    params: &Array<f32>,
    out_x: &mut Array<f32>,
    out_x_dot: &mut Array<f32>,
    out_theta: &mut Array<f32>,
    out_theta_dot: &mut Array<f32>,
) {
    if ABSOLUTE_POS < in_x.len() {
        let idx = ABSOLUTE_POS;
        // Same index table as the f64 kernel above, in the precision WGSL supports.
        let p = idx * CART_POLE_PARAM_COUNT;
        let gravity = params[p + param_layout::IDX_GRAVITY];
        let masspole = params[p + param_layout::IDX_MASS_POLE];
        let total_mass = params[p + param_layout::IDX_MASS_CART] + masspole;
        let length = params[p + param_layout::IDX_LENGTH];
        let polemass_length = masspole * length;
        let force_mag = params[p + param_layout::IDX_FORCE_MAG];
        let tau = params[p + param_layout::IDX_TAU];
        let x = in_x[idx];
        let x_dot = in_x_dot[idx];
        let theta = in_theta[idx];
        let theta_dot = in_theta_dot[idx];
        let force = select(in_action[idx] == 1u32, force_mag, 0.0f32 - force_mag);
        let costheta = theta.cos();
        let sintheta = theta.sin();
        let temp = (force + polemass_length * (theta_dot * theta_dot) * sintheta) / total_mass;
        let thetaacc = (gravity * sintheta - costheta * temp)
            / (length * (4.0f32 / 3.0f32 - masspole * (costheta * costheta) / total_mass));
        let xacc = temp - polemass_length * thetaacc * costheta / total_mass;
        out_x[idx] = x + tau * x_dot;
        out_x_dot[idx] = x_dot + tau * xacc;
        out_theta[idx] = theta + tau * theta_dot;
        out_theta_dot[idx] = theta_dot + tau * thetaacc;
    }
}

/// Fully on-device CartPole step WITH NextStep autoreset (the resident collector's core).
/// Live lanes step physics + termination + reward; a lane whose `in_done` is set (it
/// terminated last step) is RESET instead — fresh init drawn on-device via the shared
/// `super::resident::hash_draw` keyed on `(seed, lane, episode)`, `reward = 0`, `first = 1`,
/// per-lane `episode` counter (the single counter slot this kernel declares) advanced. `in_done` is the prior step's `out_terminated` device
/// handle, so a K-step rollout resets terminated lanes with ZERO host sync. See
/// [`WgpuResidentCartPole`].
#[cfg(feature = "cubecl-wgpu")]
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn cartpole_autoreset_step(
    in_state: &Array<f32>,
    in_action: &Array<u32>,
    in_done: &Array<u32>,
    seed: &Array<u32>,
    counters: &mut Array<u32>,
    params: &Array<f32>,
    out_state: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
    out_first: &mut Array<u32>,
) {
    // `in_state`/`out_state` are packed `[N, 4]` lane-major (lane `i`'s dims at
    // `state[i*4 + d]`, d = 0:x, 1:x_dot, 2:theta, 3:theta_dot). `in_action` is `[N]`,
    // so its len is N — the correct loop bound now that state is 4·N long.
    if ABSOLUTE_POS < in_action.len() {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        // Per-lane parameters, one flat row of CART_POLE_PARAM_COUNT slots per lane. The indices
        // are the ones `cart_pole_params` publishes; the host test pins them against the schema.
        let p = idx * CART_POLE_PARAM_COUNT;
        if in_done[idx] == 1u32 {
            let ep = counters[idx];
            let base = seed[0] ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            let reset_low = params[p + param_layout::IDX_RESET_LOW];
            let reset_span = params[p + param_layout::IDX_RESET_HIGH] - reset_low;
            out_state[idx * 4] = hash_draw(base ^ 1u32, reset_low, reset_span);
            out_state[idx * 4 + 1] = hash_draw(base ^ 2u32, reset_low, reset_span);
            out_state[idx * 4 + 2] = hash_draw(base ^ 3u32, reset_low, reset_span);
            out_state[idx * 4 + 3] = hash_draw(base ^ 4u32, reset_low, reset_span);
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            out_first[idx] = 1u32;
            counters[idx] = ep + 1u32;
        } else {
            let gravity = params[p + param_layout::IDX_GRAVITY];
            let masspole = params[p + param_layout::IDX_MASS_POLE];
            let total_mass = params[p + param_layout::IDX_MASS_CART] + masspole;
            let length = params[p + param_layout::IDX_LENGTH];
            let polemass_length = masspole * length;
            let tau = params[p + param_layout::IDX_TAU];
            let force_mag = params[p + param_layout::IDX_FORCE_MAG];
            let x = in_state[idx * 4];
            let x_dot = in_state[idx * 4 + 1];
            let theta = in_state[idx * 4 + 2];
            let theta_dot = in_state[idx * 4 + 3];
            let force = select(in_action[idx] == 1u32, force_mag, 0.0f32 - force_mag);
            let costheta = theta.cos();
            let sintheta = theta.sin();
            let temp = (force + polemass_length * (theta_dot * theta_dot) * sintheta) / total_mass;
            let thetaacc = (gravity * sintheta - costheta * temp)
                / (length * (4.0f32 / 3.0f32 - masspole * (costheta * costheta) / total_mass));
            let xacc = temp - polemass_length * thetaacc * costheta / total_mass;
            let nx = x + tau * x_dot;
            let nth = theta + tau * theta_dot;
            out_state[idx * 4] = nx;
            out_state[idx * 4 + 1] = x_dot + tau * xacc;
            out_state[idx * 4 + 2] = nth;
            out_state[idx * 4 + 3] = theta_dot + tau * thetaacc;
            let x_thresh = params[p + param_layout::IDX_X_THRESHOLD];
            let theta_thresh = params[p + param_layout::IDX_THETA_THRESHOLD_RADIANS];
            let flags = select(nx < 0.0f32 - x_thresh, 1u32, 0u32)
                + select(nx > x_thresh, 1u32, 0u32)
                + select(nth < 0.0f32 - theta_thresh, 1u32, 0u32)
                + select(nth > theta_thresh, 1u32, 0u32);
            let terminated = select(flags > 0u32, 1u32, 0u32);
            out_terminated[idx] = terminated;
            // The Sutton and Barto variant pays 0 while balancing and -1 on the terminating step.
            // Autoreset means a terminated lane resets next step, so the scalar env's
            // `steps_beyond_terminated` case (stepping past a terminal state) is unreachable here.
            let sutton_barto_reward = select(
                params[p + param_layout::IDX_SUTTON_BARTO_REWARD] > 0.5f32,
                1u32,
                0u32,
            );
            let terminal_reward = select(terminated == 1u32, 0.0f32 - 1.0f32, 0.0f32);
            out_reward[idx] = select(sutton_barto_reward == 1u32, terminal_reward, 1.0f32);
            out_first[idx] = 0u32;
        }
    }
}

/// Copy the packed `[N, OBS_DIM]` lane-major resident state into a FRESH `[N, OBS_DIM]` obs
/// buffer, entirely on-device. The resident state is ALREADY the row-major `[N, OBS_DIM]`
/// layout (lane `i` → `state[i*OBS_DIM + d]`), so this is a straight element copy — it exists
/// only to hand the consumer (e.g. a Burn policy net via the cubecl↔Burn bridge) an INDEPENDENT
/// obs `Handle` with no host round-trip. `in_state`/`out` are both length `N·OBS_DIM`; the
/// launch grids over those elements, so the guard is on `in_state.len()`.
#[cfg(feature = "cubecl-wgpu")]
#[cube(launch)]
fn pack_obs(in_state: &Array<f32>, out: &mut Array<f32>) {
    if ABSOLUTE_POS < in_state.len() {
        let i = ABSOLUTE_POS;
        out[i] = in_state[i];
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
fn render_pixels(in_state: &Array<f32>, params: &Array<f32>, out: &mut Array<f32>) {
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

        // `in_state` is packed `[N, 4]` lane-major: lane `i`'s dims at `in_state[i*4 + d]`.
        let sx = in_state[i * 4];
        let sx_dot = in_state[i * 4 + 1];
        let stheta = in_state[i * 4 + 2];
        let stheta_dot = in_state[i * 4 + 3];
        let half_length = params[i * CART_POLE_PARAM_COUNT + param_layout::IDX_LENGTH];

        // The legacy camera fits a half-length of .5. Shorter poles end inside that frame;
        // longer poles pull the camera back about the pivot, scaling the cart and stroke too.
        // Scaling the whole drawing preserves angle rather than inventing a length-dependent
        // slant. At the default, every factor below is exactly one and the raster is unchanged.
        let zoom = select(half_length > 0.5f32, 0.5f32 / half_length, 1.0f32);
        let pole_height = select(half_length > 0.5f32, 13.0f32, 26.0f32 * half_length);

        // Channel 1 renders a short step ahead, so the two frames encode velocity.
        let ahead = ch == 1usize;
        let dt = 0.15f32;
        let xv = select(ahead, sx + sx_dot * dt, sx);
        let thv = select(ahead, stheta + stheta_dot * dt, stheta);

        let wf = 16.0f32;
        let hf = 16.0f32;
        let rf = f32::cast_from(u32::cast_from(r));
        let cf = f32::cast_from(u32::cast_from(col));
        let cart_col = (xv * zoom / 4.8f32 + 0.5f32) * wf;
        let pivot_row = hf - 3.0f32;

        // Cart: a bar in the bottom rows near `cart_col`.
        let dc = cf - cart_col;
        let adc = select(dc < 0.0f32, 0.0f32 - dc, dc);
        let is_cart = select(
            rf >= hf - 3.0f32,
            select(
                rf <= pivot_row + 3.0f32 * zoom,
                select(adc < 2.0f32 * zoom, 1.0f32, 0.0f32),
                0.0f32,
            ),
            0.0f32,
        );

        // Pole: a line above the pivot whose column follows the angle.
        let pole_col = cart_col + (pivot_row - rf) * thv * 4.0f32;
        let dp = cf - pole_col;
        let adp = select(dp < 0.0f32, 0.0f32 - dp, dp);
        let is_pole = select(
            rf <= pivot_row,
            select(
                rf >= pivot_row - pole_height,
                select(adp < 1.3f32 * zoom, 1.0f32, 0.0f32),
                0.0f32,
            ),
            0.0f32,
        );

        out[idx] = select(is_cart > is_pole, is_cart, is_pole);
    }
}

/// Four host-state columns returned by one [`CartPolePhysics`] step.
pub type CartPolePhysicsOutput = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// A physics backend for [`CartPoleCubeVectorEnv`]: advances `n` lanes of f64 host state
/// one Euler step on a CubeCL runtime. The env's host-side orchestration (termination,
/// reward, autoreset, spaces) is runtime-agnostic; only this step differs.
///
/// - `CpuPhysics` (feature `cubecl-cpu`): the f64 kernel on the cubecl-cpu MLIR runtime.
/// - `WgpuPhysics` (feature `cubecl-wgpu`): the f32 kernel on the wgpu GPU runtime
///   (host f64 <-> device f32 at the boundary); WGPU-accelerated host-state, within-tolerance
///   parity.
pub trait CartPolePhysics {
    fn new() -> Self;
    /// Advance every lane one Euler step.
    ///
    /// This is the legacy infallible door. The built-in CubeCL backends preflight all five inputs
    /// before provider acquisition and panic on malformed direct calls; environment orchestration
    /// uses [`Self::try_step`] so those checks become typed errors.
    ///
    /// # Panics
    ///
    /// The built-in CubeCL implementations panic when a direct call has mismatched input lengths
    /// or exceeds the `u32` kernel-index limit. Use [`Self::try_step`] for typed preflight errors.
    fn step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> CartPolePhysicsOutput;

    /// Fallible physics door used by [`CartPoleCubeVectorEnv`]. Existing downstream physics
    /// implementations remain source-compatible because this method has a default implementation
    /// that preflights the inputs and delegates to the legacy [`Self::step`] method. Recoverable
    /// Rust panics from that legacy provider call are converted to a typed dependency error;
    /// native aborts/SIGSEGV, foreign faults, or asynchronous provider failures remain
    /// uncontainable. The owning vector environment validates returned column lengths and values
    /// before indexing or committing host state.
    fn try_step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> GymnasiumResult<CartPolePhysicsOutput> {
        validate_physics_inputs(in_x, in_x_dot, in_theta, in_theta_dot, in_action)?;
        catch_provider_panic("CartPole physics step", || {
            Ok(self.step(in_x, in_x_dot, in_theta, in_theta_dot, in_action))
        })
    }

    /// Advance every lane one Euler step under an explicit parameter set.
    ///
    /// This is the door [`CartPoleCubeVectorEnv`] uses, because its configuration now carries a
    /// full [`CartPoleParams`] rather than the compile-time constants the kernels used to bake.
    /// Both built-in backends override it and upload the parameters alongside the state.
    ///
    /// The default implementation is for a provider that predates parameters. It delegates to
    /// [`Self::try_step`] at the schema defaults, where delegating is exactly right, and returns
    /// an error for any other parameter set rather than silently simulating the wrong world.
    fn try_step_with_params(
        &self,
        params: &CartPoleParams,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> GymnasiumResult<CartPolePhysicsOutput> {
        if !params.is_default() {
            return Err(GymnasiumError::ValueError(
                "this CartPole physics provider does not implement try_step_with_params, so it \
                 can only simulate the default parameters; implement that method to support a \
                 parameterized world"
                    .to_string(),
            ));
        }
        self.try_step(in_x, in_x_dot, in_theta, in_theta_dot, in_action)
    }
}

/// Validate the complete safe-to-unsafe physics boundary before either backend
/// acquires a runtime or creates a raw CubeCL argument.
fn validate_physics_inputs(
    in_x: &[f64],
    in_x_dot: &[f64],
    in_theta: &[f64],
    in_theta_dot: &[f64],
    in_action: &[u32],
) -> GymnasiumResult<(usize, u32)> {
    let n = in_x.len();
    if [
        in_x_dot.len(),
        in_theta.len(),
        in_theta_dot.len(),
        in_action.len(),
    ]
    .iter()
    .any(|length| *length != n)
    {
        return Err(GymnasiumError::ValueError(format!(
            "CartPole physics input lengths must match (x={}, x_dot={}, theta={}, \
             theta_dot={}, action={})",
            n,
            in_x_dot.len(),
            in_theta.len(),
            in_theta_dot.len(),
            in_action.len(),
        )));
    }
    validate_launch_elements(n, 1, "CartPole physics lanes")?;
    let launch_lanes = u32::try_from(n).map_err(|_| {
        GymnasiumError::ValueError(format!(
            "CartPole physics lane count {n} exceeds the u32 kernel-index limit"
        ))
    })?;
    Ok((n, launch_lanes))
}

/// Validate the provider postcondition before host orchestration indexes any output column.
fn validate_physics_output(
    output: CartPolePhysicsOutput,
    expected_len: usize,
) -> GymnasiumResult<CartPolePhysicsOutput> {
    let (x, x_dot, theta, theta_dot) = output;
    if [x.len(), x_dot.len(), theta.len(), theta_dot.len()]
        .iter()
        .any(|length| *length != expected_len)
    {
        return Err(GymnasiumError::DependencyError(format!(
            "CartPole physics provider returned output lengths (x={}, x_dot={}, theta={}, \
             theta_dot={}), expected {expected_len}",
            x.len(),
            x_dot.len(),
            theta.len(),
            theta_dot.len(),
        )));
    }
    for (column, values) in [
        ("x", &x),
        ("x_dot", &x_dot),
        ("theta", &theta),
        ("theta_dot", &theta_dot),
    ] {
        if let Some(index) = values.iter().position(|value| !value.is_finite()) {
            return Err(GymnasiumError::DependencyError(format!(
                "CartPole physics provider returned a non-finite {column}[{index}] value"
            )));
        }
        // The observation is published as f32, as the scalar env checks: a finite f64 beyond
        // the f32 range would otherwise reach the caller as an infinity.
        if let Some(index) = values.iter().position(|value| !(*value as f32).is_finite()) {
            return Err(GymnasiumError::DependencyError(format!(
                "CartPole physics provider returned {column}[{index}] outside the f32 \
                 observation range"
            )));
        }
    }
    Ok((x, x_dot, theta, theta_dot))
}

fn host_step_error(source: GymnasiumError) -> GymnasiumError {
    GymnasiumError::EnvironmentOperationError {
        operation: EnvironmentOperation::Step,
        // The provider may have launched, mutated its own state, or queued device work
        // before returning an error/panic. This opaque legacy physics door provides no
        // rollback proof, so only the host env's own state is known to be unchanged.
        disposition: MutationDisposition::ProviderUnknown,
        source: Box::new(source),
    }
}

fn host_step_postcondition_error(source: GymnasiumError) -> GymnasiumError {
    // A successful return does not prove that an opaque custom provider is pure. It may have
    // advanced interior/device state before returning malformed output, so the host owner must
    // conservatively classify this postcondition failure as ProviderUnknown and gate retries.
    GymnasiumError::DependencyError(format!(
        "CartPole physics provider output postcondition failed: {source}"
    ))
}

/// f64 CartPole physics on the experimental cubecl-cpu (MLIR) runtime.
///
/// This provider is not release-supported. It requires an explicitly equipped
/// CubeCL/MLIR runner; ordinary or skipped tests are not parity evidence.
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
    ) -> CartPolePhysicsOutput {
        Self::step_with_params(
            &CartPoleParams::defaults(),
            in_x,
            in_x_dot,
            in_theta,
            in_theta_dot,
            in_action,
        )
    }

    fn try_step_with_params(
        &self,
        params: &CartPoleParams,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> GymnasiumResult<CartPolePhysicsOutput> {
        validate_physics_inputs(in_x, in_x_dot, in_theta, in_theta_dot, in_action)?;
        catch_provider_panic("CartPole physics step", || {
            Ok(Self::step_with_params(
                params,
                in_x,
                in_x_dot,
                in_theta,
                in_theta_dot,
                in_action,
            ))
        })
    }
}

#[cfg(feature = "cubecl-cpu")]
impl CpuPhysics {
    /// The parameter-aware body both trait doors share.
    ///
    /// # Panics
    ///
    /// Panics on malformed direct input, matching the legacy infallible door.
    fn step_with_params(
        params: &CartPoleParams,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        let (n, launch_lanes) =
            validate_physics_inputs(in_x, in_x_dot, in_theta, in_theta_dot, in_action)
                .unwrap_or_else(|error| panic!("invalid CartPole physics input: {error}"));
        if n == 0 {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        // Every lane of this environment shares one level, so the row is tiled n times; the
        // kernel indexes it per lane so a future per-lane write needs no layout change.
        let lane_params = params.to_values();
        let mut tiled_params = Vec::with_capacity(n * CART_POLE_PARAM_COUNT);
        for _ in 0..n {
            tiled_params.extend_from_slice(&lane_params);
        }
        // The cubecl-cpu MLIR backend's single runtime-acquisition point (the WGPU paths route
        // through the resident area's private `runtime_client`; this is its cpu counterpart).
        let client = CpuRuntime::client(&Default::default());
        let h_params = client.create_from_slice(f64::as_bytes(&tiled_params));

        let h_x = client.create_from_slice(f64::as_bytes(in_x));
        let h_x_dot = client.create_from_slice(f64::as_bytes(in_x_dot));
        let h_theta = client.create_from_slice(f64::as_bytes(in_theta));
        let h_theta_dot = client.create_from_slice(f64::as_bytes(in_theta_dot));
        let h_action = client.create_from_slice(u32::as_bytes(in_action));

        let bytes = core::mem::size_of_val(in_x);
        let o_x = client.empty(bytes);
        let o_x_dot = client.empty(bytes);
        let o_theta = client.empty(bytes);
        let o_theta_dot = client.empty(bytes);

        let (cubes, dim) = launch_dims(launch_lanes, CARTPOLE_CUBE_BLOCK);
        unsafe {
            cartpole_step_kernel::launch::<CpuRuntime>(
                &client,
                cubes,
                dim,
                ArrayArg::from_raw_parts(h_x, n),
                ArrayArg::from_raw_parts(h_x_dot, n),
                ArrayArg::from_raw_parts(h_theta, n),
                ArrayArg::from_raw_parts(h_theta_dot, n),
                ArrayArg::from_raw_parts(h_action, n),
                ArrayArg::from_raw_parts(h_params, n * CART_POLE_PARAM_COUNT),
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
    ) -> CartPolePhysicsOutput {
        Self::step_with_params(
            &CartPoleParams::defaults(),
            in_x,
            in_x_dot,
            in_theta,
            in_theta_dot,
            in_action,
        )
    }

    fn try_step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> GymnasiumResult<CartPolePhysicsOutput> {
        self.try_step_with_params(
            &CartPoleParams::defaults(),
            in_x,
            in_x_dot,
            in_theta,
            in_theta_dot,
            in_action,
        )
    }

    fn try_step_with_params(
        &self,
        params: &CartPoleParams,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> GymnasiumResult<CartPolePhysicsOutput> {
        validate_physics_inputs(in_x, in_x_dot, in_theta, in_theta_dot, in_action)?;
        catch_provider_panic("CartPole host WGPU physics step", || {
            Ok(Self::step_with_params(
                params,
                in_x,
                in_x_dot,
                in_theta,
                in_theta_dot,
                in_action,
            ))
        })
    }
}

#[cfg(feature = "cubecl-wgpu")]
impl WgpuPhysics {
    /// The parameter-aware body both trait doors share.
    ///
    /// # Panics
    ///
    /// Panics on malformed direct input, matching the legacy infallible door.
    fn step_with_params(
        params: &CartPoleParams,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        let (n, launch_lanes) =
            validate_physics_inputs(in_x, in_x_dot, in_theta, in_theta_dot, in_action)
                .unwrap_or_else(|error| panic!("invalid CartPole physics input: {error}"));
        if n == 0 {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        // Every lane of this environment shares one level, so the row is tiled n times; the
        // kernel indexes it per lane so a future per-lane write needs no layout change.
        let lane_params = params.to_f32_values();
        let mut tiled_params = Vec::with_capacity(n * CART_POLE_PARAM_COUNT);
        for _ in 0..n {
            tiled_params.extend_from_slice(&lane_params);
        }
        // Acquired through the resident area's one private WGPU acquisition point.
        let client = runtime_client(&Default::default());
        let h_params = client.create_from_slice(f32::as_bytes(&tiled_params));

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

        let bytes = core::mem::size_of_val(fx.as_slice());
        let o_x = client.empty(bytes);
        let o_x_dot = client.empty(bytes);
        let o_theta = client.empty(bytes);
        let o_theta_dot = client.empty(bytes);

        let (cubes, dim) = launch_dims(launch_lanes, CARTPOLE_CUBE_BLOCK);
        unsafe {
            cartpole_step_kernel_f32::launch::<WgpuRuntime>(
                &client,
                cubes,
                dim,
                ArrayArg::from_raw_parts(h_x, n),
                ArrayArg::from_raw_parts(h_x_dot, n),
                ArrayArg::from_raw_parts(h_theta, n),
                ArrayArg::from_raw_parts(h_theta_dot, n),
                ArrayArg::from_raw_parts(h_action, n),
                ArrayArg::from_raw_parts(h_params, n * CART_POLE_PARAM_COUNT),
                ArrayArg::from_raw_parts(o_x.clone(), n),
                ArrayArg::from_raw_parts(o_x_dot.clone(), n),
                ArrayArg::from_raw_parts(o_theta.clone(), n),
                ArrayArg::from_raw_parts(o_theta_dot.clone(), n),
            );
        }

        let widen = |bytes: &[u8]| -> Vec<f64> {
            f32::from_bytes(bytes).iter().map(|&x| x as f64).collect()
        };
        // One provider read stages all four columns behind a single host wait. Like the
        // per-column `read_one_unchecked` it replaces, it panics on a provider failure.
        let columns = client.read(vec![o_x, o_x_dot, o_theta, o_theta_dot]);
        let [x, x_dot, theta, theta_dot] = columns.as_slice() else {
            panic!(
                "CubeCL returned {} CartPole physics columns, expected 4",
                columns.len()
            );
        };
        (widen(x), widen(x_dot), widen(theta), widen(theta_dot))
    }
}

/// Batched CartPole whose per-step physics runs as a `cubecl-cpu` MLIR kernel.
///
/// State is held host-side (one `CartPoleState` per worker); each `step` packs
/// the live workers into device arrays, launches one kernel over all lanes, and
/// reads the next f64 state back. The launch tiles the lanes across a `CubeCount` grid within
/// the constructor's checked extent and index limits. A physics provider
/// error, panic, or malformed output is returned as `ProviderUnknown`; a recoverable failure or
/// panic while assembling results after a successful provider call is returned as `Poisoned`.
/// Both dispositions gate later `step`/`reset` calls; reconstruct the env after either outcome.
pub struct CartPoleCubeVectorEnv<P: CartPolePhysics> {
    physics: P,
    cfg: CartPoleConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    batched_action_space: BatchSpace<DiscreteSpace>,
    batched_observation_space: BatchSpace<BoxSpace<f32>>,
    auto_reset_mode: VectorAutoResetMode,
    rng: StdRng,
    states: Vec<Option<CartPoleState>>,
    done: Vec<bool>,
    steps_beyond_terminated: Vec<Option<u64>>,
    /// Reusable host-side input columns for the CubeCL physics call. Every lane is overwritten
    /// before each provider invocation, so an invalid preflight can leave only scratch contents
    /// changed while the environment state remains untouched.
    in_x: Vec<f64>,
    in_x_dot: Vec<f64>,
    in_theta: Vec<f64>,
    in_theta_dot: Vec<f64>,
    in_action: Vec<u32>,
    /// Health of the opaque host physics provider. A provider error or panic makes the provider
    /// state unknowable, so later stateful operations stay gated until this env is reconstructed.
    disposition: MutationDisposition,
    #[cfg(test)]
    fail_post_commit_after_worker: Option<usize>,
    #[cfg(test)]
    panic_post_commit_after_worker: Option<usize>,
    closed: bool,
}

/// Experimental f64 physics on the cubecl-cpu MLIR runtime.
///
/// This alias is not release-supported. Use it only on an explicitly equipped
/// CubeCL/MLIR runner whose strict parity tests pass.
#[cfg(feature = "cubecl-cpu")]
pub type CubeCartPoleVectorEnv = CartPoleCubeVectorEnv<CpuPhysics>;

/// Host-state CartPole vector env whose per-step physics runs on the WGPU runtime.
///
/// State remains in Rust-owned host vectors; each step packs/uploads the live lanes, launches the
/// f32 kernel, reads the resulting columns back, and rebuilds host observations. Use
/// [`WgpuResidentCartPole`] for the separate device-state API.
#[cfg(feature = "cubecl-wgpu")]
pub type WgpuHostCartPoleVectorEnv = CartPoleCubeVectorEnv<WgpuPhysics>;

/// Deprecated compatibility alias for [`WgpuHostCartPoleVectorEnv`]. This alias is host-state,
/// not a device-resident environment.
#[cfg(feature = "cubecl-wgpu")]
#[deprecated(note = "use WgpuHostCartPoleVectorEnv; this alias is host-state, not device-resident")]
pub type WgpuCartPoleVectorEnv = WgpuHostCartPoleVectorEnv;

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
        // The one launch-size-narrowing owner: rejecting oversized lane counts here, before any
        // state exists, keeps every later `CartPolePhysics::step` u32 narrowing an invariant
        // instead of an inline unchecked conversion.
        validate_launch_elements(num_envs, 1, "CartPole cube physics lanes")?;
        validate_cart_pole_config(&cfg)?;

        let high = [
            cfg.params.x_threshold * 2.0,
            f64::INFINITY,
            cfg.params.theta_threshold_radians * 2.0,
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
            in_x: vec![0.0; num_envs],
            in_x_dot: vec![0.0; num_envs],
            in_theta: vec![0.0; num_envs],
            in_theta_dot: vec![0.0; num_envs],
            in_action: vec![0; num_envs],
            disposition: MutationDisposition::Unchanged,
            #[cfg(test)]
            fail_post_commit_after_worker: None,
            #[cfg(test)]
            panic_post_commit_after_worker: None,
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

    fn ensure_healthy(&self, operation: EnvironmentOperation) -> GymnasiumResult<()> {
        if matches!(self.disposition, MutationDisposition::Unchanged) {
            Ok(())
        } else {
            Err(GymnasiumError::EnvironmentOperationError {
                operation,
                disposition: self.disposition,
                source: Box::new(GymnasiumError::EnvLifecycleError(format!(
                    "CartPole host physics is unavailable after {}; reconstruct the environment",
                    self.disposition
                ))),
            })
        }
    }

    fn host_provider_failure(&mut self, source: GymnasiumError) -> GymnasiumError {
        self.disposition = MutationDisposition::ProviderUnknown;
        host_step_error(source)
    }

    fn host_post_commit_failure(&mut self, source: GymnasiumError) -> GymnasiumError {
        self.disposition = MutationDisposition::Poisoned;
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::Poisoned,
            source: Box::new(source),
        }
    }

    /// Last known mutation disposition for this host-state vector environment.
    ///
    /// Successful validation leaves this `Unchanged`. A provider error, panic, or malformed
    /// output returns `ProviderUnknown`; post-provider assembly failure returns `Poisoned`. Both
    /// gate later `step`/`reset` calls; call [`Self::close`] for cleanup (which publishes `Closed`),
    /// then reconstruct the environment.
    #[must_use]
    pub const fn disposition(&self) -> MutationDisposition {
        self.disposition
    }

    fn sample_initial_state(&mut self) -> CartPoleState {
        let low = self.cfg.params.reset_low;
        let high = self.cfg.params.reset_high;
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

    /// The termination predicate reads this environment's parameters, not the schema defaults:
    /// a caller that narrows the pole angle must get an environment that terminates there.
    fn terminated(&self, state: CartPoleState) -> bool {
        let params = &self.cfg.params;
        state.x < -params.x_threshold
            || state.x > params.x_threshold
            || state.theta < -params.theta_threshold_radians
            || state.theta > params.theta_threshold_radians
    }

    fn obs_of(state: CartPoleState) -> GymnasiumResult<Observation> {
        observation([state.x, state.x_dot, state.theta, state.theta_dot])
    }

    fn reward_for(&mut self, worker: usize, terminated: bool) -> f32 {
        let sutton_barto = self.cfg.params.sutton_barto_reward;
        if terminated {
            // The `Some` arm mirrors the scalar env's "reward 0 after the terminal
            // step" rule. Under the vector autoreset contract it is never taken (a
            // done worker is reset or errored before being re-stepped), so a
            // terminating step always sees `None`; kept for scalar fidelity.
            if let Some(steps) = &mut self.steps_beyond_terminated[worker] {
                *steps += 1;
                if sutton_barto { -1.0 } else { 0.0 }
            } else {
                self.steps_beyond_terminated[worker] = Some(0);
                if sutton_barto { -1.0 } else { 1.0 }
            }
        } else if sutton_barto {
            0.0
        } else {
            1.0
        }
    }

    #[cfg(test)]
    fn post_commit_test_hook(&self, worker_index: usize) -> GymnasiumResult<()> {
        if self.panic_post_commit_after_worker == Some(worker_index) {
            panic!("injected CartPole host post-commit panic after worker {worker_index}");
        }
        if self.fail_post_commit_after_worker == Some(worker_index) {
            return Err(GymnasiumError::DependencyError(format!(
                "injected CartPole host post-commit failure after worker {worker_index}"
            )));
        }
        Ok(())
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
        self.ensure_healthy(EnvironmentOperation::Reset)?;
        let reset_plan = options.resolve(self.num_envs())?;
        reset_plan.require_empty_worker_options()?;
        let (reset_mask, _) = reset_plan.into_parts();
        // Check every kept lane before drawing any reset, so a refused mask leaves the lanes and
        // the random stream untouched, as `SyncVectorEnv` does.
        if let Some(worker_index) = reset_mask
            .iter()
            .zip(&self.states)
            .position(|(&should_reset, state)| !should_reset && state.is_none())
        {
            return Err(GymnasiumError::VectorOperationError {
                operation: VectorOperation::Reset,
                failed_worker: Some(worker_index),
                committed_workers: Vec::new(),
                disposition: MutationDisposition::Unchanged,
                source: Box::new(GymnasiumError::EnvLifecycleError(format!(
                    "worker {worker_index} has no cached observation; reset it first"
                ))),
            });
        }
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
        self.ensure_healthy(EnvironmentOperation::Step)?;
        let num_envs = self.num_envs();
        let actions = split_batched_tensor::<usize, DiscreteAction>(
            &actions,
            num_envs,
            self.action_space.shape(),
        )?;

        // Pack live state + action for every lane (done lanes carry their terminal
        // state; their physics output is ignored in favour of a reset).
        for (worker_index, action) in actions.iter().enumerate() {
            if let Some(issue) = self.action_space.check(action).issue() {
                return Err(GymnasiumError::SpaceError(issue.to_string()));
            }
            let value = action.as_slice_memory_order().ok_or_else(|| {
                GymnasiumError::ValueError("CartPole action must be contiguous".to_string())
            })?[0];
            self.in_action[worker_index] = value as u32;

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

            self.in_x[worker_index] = 0.0;
            self.in_x_dot[worker_index] = 0.0;
            self.in_theta[worker_index] = 0.0;
            self.in_theta_dot[worker_index] = 0.0;
            if let Some(state) = self.states[worker_index] {
                self.in_x[worker_index] = state.x;
                self.in_x_dot[worker_index] = state.x_dot;
                self.in_theta[worker_index] = state.theta;
                self.in_theta_dot[worker_index] = state.theta_dot;
            }
        }

        let output = catch_provider_panic("CartPole host physics step", || {
            self.physics.try_step_with_params(
                &self.cfg.params,
                &self.in_x,
                &self.in_x_dot,
                &self.in_theta,
                &self.in_theta_dot,
                &self.in_action,
            )
        });
        let output = match output {
            Ok(output) => output,
            Err(source) => return Err(self.host_provider_failure(source)),
        };
        let (next_x, next_x_dot, next_theta, next_theta_dot) =
            match validate_physics_output(output, num_envs) {
                Ok(output) => output,
                Err(source) => {
                    return Err(self.host_provider_failure(host_step_postcondition_error(source)));
                }
            };

        let post_provider_result = catch_provider_panic(
            "CartPole host post-provider orchestration",
            || {
                let mut observations = Vec::with_capacity(num_envs);
                let mut infos = Vec::with_capacity(num_envs);
                let mut final_infos = Vec::with_capacity(num_envs);
                let mut rewards = Vec::with_capacity(num_envs);
                let mut terminations = Vec::with_capacity(num_envs);
                let mut truncations = Vec::with_capacity(num_envs);
                let mut auto_reset_mask = vec![false; num_envs];
                let mut final_observation_mask = vec![false; num_envs];
                // A final-observation staging row is needed only when SameStep replaces the primary
                // observation with a reset row. NextStep and Disabled already publish the terminal row
                // as `observations`, so their final batch can borrow that row directly.
                let mut final_observation_values = None;

                for worker_index in 0..num_envs {
                    if self.done[worker_index] {
                        match self.auto_reset_mode {
                            VectorAutoResetMode::NextStep => {
                                let state = self.reset_state();
                                self.states[worker_index] = Some(state);
                                self.done[worker_index] = false;
                                self.steps_beyond_terminated[worker_index] = None;
                                let obs = Self::obs_of(state)?;
                                observations.push(obs);
                                infos.push(Some(Info::new()));
                                final_infos.push(None);
                                rewards.push(0.0);
                                terminations.push(false);
                                truncations.push(false);
                                auto_reset_mask[worker_index] = true;
                                #[cfg(test)]
                                self.post_commit_test_hook(worker_index)?;
                                continue;
                            }
                            // Disabled-done is rejected in the pre-pass; SameStep never
                            // parks a worker as `done` (it resets inline at termination).
                            VectorAutoResetMode::SameStep | VectorAutoResetMode::Disabled => {
                                return Err(GymnasiumError::EnvLifecycleError(
                            "done worker reached an impossible post-provider state; reconstruct the environment"
                                .to_string(),
                        ));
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
                    let terminated = self.terminated(next);
                    let reward = self.reward_for(worker_index, terminated);
                    let next_obs = Self::obs_of(next)?;
                    self.states[worker_index] = Some(next);

                    rewards.push(reward);
                    terminations.push(terminated);
                    truncations.push(false);

                    if terminated {
                        final_observation_mask[worker_index] = true;
                        final_infos.push(Some(Info::new()));
                        match self.auto_reset_mode {
                            VectorAutoResetMode::NextStep | VectorAutoResetMode::Disabled => {
                                observations.push(next_obs);
                                infos.push(Some(Info::new()));
                                self.done[worker_index] = true;
                            }
                            VectorAutoResetMode::SameStep => {
                                let final_observations = final_observation_values
                                    .get_or_insert_with(|| {
                                        (0..num_envs).map(|_| None).collect::<Vec<_>>()
                                    });
                                final_observations[worker_index] = Some(next_obs);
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
                        observations.push(next_obs);
                        infos.push(Some(Info::new()));
                        final_infos.push(None);
                    }
                    #[cfg(test)]
                    self.post_commit_test_hook(worker_index)?;
                }

                let has_final = final_observation_mask.iter().any(|value| *value);
                let final_observations = if has_final {
                    let final_observation_values = final_observation_values.as_ref();
                    Some(batch_tensors::<f32, Observation>((0..num_envs).map(
                        |worker_index| {
                            final_observation_values
                                .and_then(|values| values[worker_index].as_ref())
                                .unwrap_or(&observations[worker_index])
                        },
                    ))?)
                } else {
                    None
                };

                Ok(VectorStepReturn {
                    observations: batch_tensors::<f32, Observation>(observations.iter())?,
                    rewards,
                    terminations,
                    truncations,
                    infos: VectorInfo::from_optional_infos(num_envs, infos)?,
                    auto_reset_mask,
                    final_observation_mask,
                    final_observations,
                    final_infos: VectorInfo::from_optional_infos(num_envs, final_infos)?,
                })
            },
        );
        match post_provider_result {
            Ok(step) => Ok(step),
            Err(source) => Err(self.host_post_commit_failure(source)),
        }
    }

    /// One [`RenderOutput`] per lane, in lane order, as the `VectorEnv` render contract asks.
    ///
    /// Every lane is dispatched through the same private `render_frame` owner the scalar
    /// environments use, so the requested render mode means the same thing here: `None` renders
    /// nothing, `Text`/`ansi` renders the glyph strip, `Scene` renders the vector scene, and
    /// `Image` is refused. The text and scene both come from the shared visual owner and are
    /// drawn with THIS environment's parameters, so a retargeted environment is drawn as the
    /// world it simulates.
    ///
    /// A lane that has not been reset yet has no state to draw, so it yields
    /// [`RenderOutput::None`] whatever the mode: an empty tile is honest, an upright pole at the
    /// origin is not.
    fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        self.ensure_open("render")?;
        self.ensure_healthy(EnvironmentOperation::Render)?;
        self.states
            .iter()
            .map(|state| match state {
                Some(state) => super::render_frame(
                    &self.cfg.render_mode,
                    "CartPole",
                    || super::visual::cart_pole_strip(*state, &self.cfg.params),
                    || Ok(super::visual::cart_pole_scene(*state, &self.cfg.params)),
                ),
                None => Ok(RenderOutput::None),
            })
            .collect()
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.closed = true;
        self.disposition = MutationDisposition::Closed;
        Ok(())
    }
}

/// A fully GPU-RESIDENT batched CartPole on the wgpu runtime — the multi-step wedge API.
/// State (`x, x_dot, theta, theta_dot`) lives as device tensors held across steps;
/// [`Self::step_k`] runs K steps via `cartpole_autoreset_step` with no host read between
/// launches (physics + termination + reward + on-device NextStep autoreset via an in-kernel
/// murmur3 PRNG). Host action rows are uploaded one at a time; retained output buffers are read
/// after the launches complete. This is the shape oniro's driver calls for GPU-resident
/// collection.
///
/// f32/wgpu → seed-stable + within-tolerance, not bit-exact (WGSL has no f64). Dynamic physics
/// and reset parameters come from each lane's parameter buffer.
///
/// SCALE NOTE: [`Self::step_k`] tiles its kernels across a `CubeCount` grid (block =
/// `CARTPOLE_CUBE_BLOCK`). Constructors check element/byte extents and the u32 index limit;
/// provider memory limits still apply. Kernels length-guard every lane, like
/// [`CartPolePhysics::step`]. Large N is exactly where a
/// GPU-resident collector can beat CPU collection (which steps N envs serially). `step_k`
/// retains each step's state and transition buffers until the end-of-rollout readback, so device
/// memory scales with K (fine for bounded rollouts; chunk very long ones). Each retained buffer is
/// read separately during that phase; this is not one packed provider synchronization.
#[cfg(feature = "cubecl-wgpu")]
pub struct WgpuResidentCartPole {
    /// Shared resident plumbing: the packed `[N, OBS_DIM]` lane-major state (lane `i`'s dims at
    /// `state[i*OBS_DIM + d]`, d = 0:x, 1:x_dot, 2:theta, 3:theta_dot), the `done`/`episode`
    /// autoreset flags and the RNG seed. Packing the four per-dim arrays into one buffer halves the
    /// autoreset kernel's storage-buffer count toward the adapter's per-stage limit (see
    /// `ResidentCore::counters`; native Vulkan allowed the 16-buffer per-dim form).
    core: ResidentCore,
}

/// One K-step GPU-resident rollout from [`WgpuResidentCartPole::step_k`]: per-step,
/// per-lane sequences, read during the end-of-rollout phase.
#[cfg(feature = "cubecl-wgpu")]
#[derive(Debug, Clone)]
pub struct ResidentRollout {
    /// `[K][N]` observations, each `[x, x_dot, theta, theta_dot]`.
    pub observations: Vec<Vec<[f32; 4]>>,
    /// `[K][N]` reward: 1.0 on a live step (under `sutton_barto_reward`, 0.0 while balancing and
    /// -1.0 on the terminating step), 0.0 on a reset step.
    pub rewards: Vec<Vec<f32>>,
    /// `[K][N]` termination flags.
    pub terminated: Vec<Vec<bool>>,
    /// `[K][N]` time-limit truncation flags (always false for bare CartPole).
    pub truncated: Vec<Vec<bool>>,
    /// `[K][N]` episode-start flags (lanes reset this step).
    pub first: Vec<Vec<bool>>,
}

/// The per-transition device signals from the resident CartPole's
/// [`ResidentPixelEnv::step_device`](super::resident::ResidentPixelEnv::step_device) — moved to
/// [`super::resident`] as the env-agnostic transition type; re-exported here so the
/// `cart_pole_cubecl::DeviceStep` path (and its `lib.rs` re-export) keep resolving.
#[cfg(feature = "cubecl-wgpu")]
pub use super::resident::DeviceStep;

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
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    pub fn new(num_envs: usize, seed: u64) -> Self {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident CartPole configuration: {error}"))
    }

    /// Fallible constructor using the default WGPU device selector.
    pub fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self> {
        Self::try_new_on(num_envs, seed, WgpuDevice::default())
    }

    /// Fallible constructor with an explicit WGPU device selector.
    pub fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> GymnasiumResult<Self> {
        Self::try_new_with_params_on(num_envs, seed, CartPoleParams::defaults(), device)
    }

    /// Fallible constructor that gives every lane an explicit parameter set.
    ///
    /// The parameters are the same [`CartPoleParams`] the host environment takes, cast once to
    /// `f32` for the device, and every lane starts at the same level.
    pub fn try_new_with_params_on(
        num_envs: usize,
        seed: u64,
        params: CartPoleParams,
        device: WgpuDevice,
    ) -> GymnasiumResult<Self> {
        check_resident_params(&params)?;
        let render_elements = validate_launch_elements(
            num_envs,
            Self::RENDER_C * Self::RENDER_H * Self::RENDER_W,
            "CartPole render",
        )?;
        validate_buffer_bytes(
            render_elements,
            core::mem::size_of::<f32>(),
            "CartPole render",
        )?;
        Ok(Self {
            // Packed `[N, OBS_DIM]` lane-major state buffer (4·N f32), plus the shared
            // done/counters/params/seed. This kernel takes nine arrays and needs only the episode
            // counter, so it declares one counter slot and spends its free storage-buffer slot on
            // the per-lane parameter buffer instead of a counter merge.
            core: ResidentCore::try_new_on(
                num_envs,
                Self::OBS_DIM,
                1,
                &params.to_f32_values(),
                seed,
                device,
                ActionValidationSpec::Discrete {
                    n_actions: Self::N_ACTIONS,
                },
            )?,
        })
    }

    /// WGPU device selector used by this environment.
    pub const fn device(&self) -> &WgpuDevice {
        self.core.device()
    }

    /// Give every lane the same parameters, taking effect on the next launch.
    ///
    /// A lane that autoresets on that launch draws its fresh state from the new bounds in the
    /// kernel, with no host synchronisation: the parameters never leave the device between the
    /// write and the draw.
    pub fn set_params(&mut self, params: CartPoleParams) -> GymnasiumResult<()> {
        {
            check_resident_params(&params)?;
            self.core.set_all_params(&params.to_f32_values())
        }
    }

    /// Give one lane its own level, leaving every other lane untouched.
    ///
    /// CubeCL 0.10 exposes no sub-range device write through `ComputeClient`, so this uploads the
    /// whole `[N, P]` buffer from the host mirror. That is one allocation and no readback, which
    /// is why the mirror exists.
    pub fn set_lane_params(&mut self, lane: usize, params: CartPoleParams) -> GymnasiumResult<()> {
        {
            check_resident_params(&params)?;
            self.core.set_lane_params(lane, &params.to_f32_values())
        }
    }

    /// Change selected lanes with one replacement parameter upload.
    ///
    /// All candidates and lane indices are validated before installation. Duplicate indices
    /// are rejected; an empty batch performs no upload. Previously retained leases remain valid.
    pub fn set_lanes_params(&mut self, updates: &[(usize, CartPoleParams)]) -> GymnasiumResult<()> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::SetParams)?;
        let rows = updates
            .iter()
            .map(|(lane, params)| {
                check_resident_params(params)?;
                Ok((*lane, params.to_f32_values()))
            })
            .collect::<GymnasiumResult<Vec<_>>>()?;
        self.core.set_lanes_params(&rows)
    }

    /// Number of parallel lanes.
    pub fn num_envs(&self) -> usize {
        self.core.num_envs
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

    /// The CURRENT resident observation as ONE row-major `[N, OBS_DIM]` device buffer (lane
    /// `i` at `out[i*OBS_DIM ..][..OBS_DIM]`), packed on-device from the four per-dim state
    /// handles via `pack_obs` — no host read. This is the obs `Handle` a policy net wraps
    /// (bridge it to a Burn `Tensor<Wgpu>`); it is a fresh buffer independent of the resident
    /// state, so holding/reading it never blocks a later step.
    ///
    /// Private producer detail: consumers take the typed [`Self::obs_packed_buffer`] lease, which
    /// attaches the shape/dtype/device this bare handle cannot carry.
    fn obs_packed_handle(&self) -> GymnasiumResult<Handle> {
        catch_provider_panic("CartPole observation allocation and pack", || {
            let client = self.core.client();
            let n = self.core.num_envs;
            let elems = n * Self::OBS_DIM;
            let out = client.empty(elems * core::mem::size_of::<f32>());
            // `self.core.state` is ALREADY the packed `[N, OBS_DIM]` lane-major layout, so this is a
            // straight element copy into a FRESH buffer. A fresh, independent handle is the safe
            // choice: it can never alias the resident state a later step reuses (and `pack_obs`
            // costs one trivial copy launch). Grid over the N·OBS_DIM elements; the kernel guards
            // `ABSOLUTE_POS < in_state.len()`.
            let (cubes, dim) = launch_dims(elems as u32, CARTPOLE_CUBE_BLOCK);
            unsafe {
                pack_obs::launch::<WgpuRuntime>(
                    &client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(self.core.state.clone(), elems),
                    ArrayArg::from_raw_parts(out.clone(), elems),
                );
            }
            Ok(out)
        })
    }

    /// Typed lease over the CURRENT resident STATE observation: `[N, OBS_DIM]` row-major `f32`,
    /// on-device.
    ///
    /// The state-vector counterpart of the pixel
    /// [`ResidentPixelEnv::render_packed_buffer`](super::resident::ResidentPixelEnv::render_packed_buffer)
    /// lease — resident CartPole is the one env that offers both, because a state-space policy and
    /// a conv policy train on the same environment. Continuous resident envs expose the same
    /// channel through
    /// [`ResidentContinuousEnv::obs_packed_buffer`](super::resident::ResidentContinuousEnv::obs_packed_buffer).
    pub fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::Render)?;
        let handle = self.obs_packed_handle().map_err(|source| {
            ResidentCore::unchanged_failure(gymnasium_core::EnvironmentOperation::Render, source)
        })?;
        // SAFETY (`resident_lease`): `obs_packed_handle` allocates its output from THIS env's own
        // `self.core.client()`, whose selector is `self.device()` — the device passed here.
        unsafe {
            resident_lease(
                handle,
                vec![self.core.num_envs, Self::OBS_DIM],
                gymnasium_core::DeviceDType::F32,
                self.device(),
            )
        }
    }

    /// The CURRENT resident state RENDERED as pixels — one `[N, C, H, W]` (C·H·W = 2·16·16)
    /// row-major device buffer, drawn on-device by `render_pixels` (no host render). This is
    /// the PIXEL obs `Handle` a conv policy wraps (bridge to a Burn `Tensor<Wgpu, 4>`); the
    /// pixel regime where the wedge compounds — GPU-parallel rendering AND a GPU-favorable
    /// Conv2d update. Independent fresh buffer, so reading it never blocks a later step.
    ///
    /// Private producer detail: consumers take the typed
    /// [`ResidentPixelEnv::render_packed_buffer`](super::resident::ResidentPixelEnv::render_packed_buffer)
    /// lease, which attaches the shape/dtype/device this bare handle cannot carry.
    fn render_packed_handle(&self) -> GymnasiumResult<Handle> {
        catch_provider_panic("CartPole render allocation and launch", || {
            let client = self.core.client();
            let n = self.core.num_envs;
            let elems = n * Self::RENDER_C * Self::RENDER_H * Self::RENDER_W;
            let out = client.empty(elems * core::mem::size_of::<f32>());
            let (cubes, dim) = launch_dims(elems as u32, CARTPOLE_CUBE_BLOCK);
            unsafe {
                render_pixels::launch::<WgpuRuntime>(
                    &client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(self.core.state.clone(), n * Self::OBS_DIM),
                    ArrayArg::from_raw_parts(self.core.params.clone(), n * CART_POLE_PARAM_COUNT),
                    ArrayArg::from_raw_parts(out.clone(), elems),
                );
            }
            Ok(out)
        })
    }

    /// Launch one on-device step (physics + termination + reward + autoreset), advance the
    /// resident state + `done` in place, and return this step's transition signals. The fresh
    /// packed `[N, OBS_DIM]` state is committed into `self.core.state` (read it back there when the
    /// host needs the observation, e.g. [`Self::reset`] / [`Self::step_k`]).
    fn launch_step(&mut self, actions: &[u32]) -> GymnasiumResult<DeviceStep> {
        validate_host_discrete_action_row(
            actions,
            self.core.num_envs,
            Self::N_ACTIONS,
            "CartPole",
        )?;
        let result = catch_provider_panic("CartPole host action upload and step launch", || {
            let client = self.core.client();
            let action_h = client.create_from_slice(u32::as_bytes(actions));
            self.launch_step_handle(action_h)
        });
        self.core
            .provider_result(EnvironmentOperation::Step, result)
    }

    /// [`Self::launch_step`] driven by an already-on-device action handle (`[N]` u32 bytes;
    /// the caller guarantees length N). The seam the fully-on-device wedge uses — the action
    /// handle comes straight from an on-device policy, never via the host. The shared plumbing
    /// (output-buffer alloc, grid dimensioning, state+done commit, `DeviceStep` assembly) lives in
    /// [`ResidentCore::step`]; only this kernel call stays here. The ONE packed `[N, OBS_DIM]`
    /// lane-major output buffer keeps the kernel at 10 arrays (11 storage bindings with CubeCL's
    /// metadata buffer; see `ResidentCore::counters`),
    /// and it is tiled across a `CubeCount` grid within the constructor's checked extent/index
    /// limits. The kernel guards `ABSOLUTE_POS < in_action.len()`.
    fn launch_step_handle(&mut self, action_h: Handle) -> GymnasiumResult<DeviceStep> {
        let n = self.core.num_envs;
        let step = self
            .core
            .step(CARTPOLE_CUBE_BLOCK, move |client, cubes, dim, b| unsafe {
                cartpole_autoreset_step::launch::<WgpuRuntime>(
                    client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(b.in_state.clone(), n * Self::OBS_DIM),
                    ArrayArg::from_raw_parts(action_h, n),
                    ArrayArg::from_raw_parts(b.in_done.clone(), n),
                    ArrayArg::from_raw_parts(b.seed.clone(), 1),
                    ArrayArg::from_raw_parts(b.counters.clone(), n),
                    ArrayArg::from_raw_parts(b.params.clone(), n * CART_POLE_PARAM_COUNT),
                    ArrayArg::from_raw_parts(b.out_state.clone(), n * Self::OBS_DIM),
                    ArrayArg::from_raw_parts(b.out_terminated.clone(), n),
                    ArrayArg::from_raw_parts(b.out_reward.clone(), n),
                    ArrayArg::from_raw_parts(b.out_first.clone(), n),
                );
            })?;
        #[cfg(test)]
        let step = self
            .core
            .finish_family_step(step, "CartPole post-commit output boundary")?;
        Ok(step)
    }

    /// Reset all lanes without a host observation read. Provider failures are returned with the
    /// resident reset disposition; after an unknown provider failure reset is terminally gated.
    pub fn try_reset_device(&mut self) -> GymnasiumResult<()> {
        self.core.reset_flags()?;
        let result = catch_provider_panic("CartPole reset action upload and launch", || {
            let client = self.core.client();
            let reset_actions = vec![0u32; self.core.num_envs];
            self.launch_step_handle(client.create_from_slice(u32::as_bytes(&reset_actions)))
        });
        match result {
            Ok(_) => Ok(()),
            Err(source) => Err(self.core.reset_failure(source)),
        }
    }

    /// Reset all lanes and return the initial `[N]` observations through a checked readback.
    pub fn try_reset(&mut self) -> GymnasiumResult<Vec<[f32; 4]>> {
        self.try_reset_device()?;
        let s = catch_provider_panic("CartPole reset observation readback", || {
            let client = self.core.client();
            read_device_values::<f32>(
                &client,
                self.core.state.clone(),
                self.core.num_envs * Self::OBS_DIM,
                "CartPole reset observation",
            )
        })
        .map_err(|source| {
            self.core
                .poisoned_failure(gymnasium_core::EnvironmentOperation::Reset, source)
        })?;
        let d = Self::OBS_DIM;
        Ok((0..self.core.num_envs)
            .map(|i| [s[i * d], s[i * d + 1], s[i * d + 2], s[i * d + 3]])
            .collect())
    }

    /// Compatibility reset convenience. Use [`Self::try_reset`] for a typed provider error; an
    /// empty vector means reset or its observation readback failed.
    pub fn reset(&mut self) -> Vec<[f32; 4]> {
        self.try_reset().unwrap_or_default()
    }

    /// Reset all lanes to fresh on-device init states WITHOUT reading the initial obs back to the
    /// host — the browser-safe counterpart of [`Self::reset`]. `reset`'s observation readback is a
    /// SYNCHRONOUS GPU→host read that PANICS on wasm ("blocking futures unsupported"); this variant
    /// advances the resident state on-device and returns nothing, so a wasm caller reads the state
    /// later via [`Self::obs_packed_buffer`] (a device lease, no blocking read).
    pub fn reset_device(&mut self) {
        let _ = self.try_reset_device();
    }

    /// Run `actions.len()` GPU-resident steps (one `[N]` action row each). Every row's shape and
    /// action domain is checked before the first launch, so an invalid rollout leaves resident
    /// state unchanged. Terminations reset on-device mid-rollout (NextStep) with no host read
    /// between launches; summary buffers remain device-resident until the final readback phase.
    pub fn step_k(&mut self, actions: &[Vec<u32>]) -> GymnasiumResult<ResidentRollout> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::Step)?;
        validate_host_discrete_action_rows(
            actions,
            self.core.num_envs,
            Self::N_ACTIONS,
            "CartPole",
        )?;
        let k = actions.len();
        // Each launch keeps its packed-state + reward + term + first buffers device-resident; they
        // stay alive (the state via the retained clone, the rest via the `DeviceStep`) until the
        // readback phase below, so device memory scales with K. The phase reads every retained
        // observation/signal buffer in ONE checked provider read (one host synchronization per
        // rollout), which stages all 4·K buffers at once.
        let mut handles: Vec<(Handle, DeviceStep)> = Vec::with_capacity(k);
        for row in actions {
            let step = self.launch_step(row)?;
            // The launch committed this step's fresh packed state into `self.core.state`; retain a
            // clone so it survives (each launch allocates a NEW output, never mutating this one).
            handles.push((self.core.state.clone(), step));
        }
        let result = catch_provider_panic("CartPole rollout readback", || {
            let client = self.core.client();
            let n = self.core.num_envs;
            let d = Self::OBS_DIM;
            let observation_len = n.checked_mul(d).ok_or_else(|| {
                GymnasiumError::ValueError(
                    "resident CartPole observation length overflows".to_string(),
                )
            })?;
            // Per step, in this order: packed state, termination, reward, first.
            const READS_PER_STEP: usize = 4;
            let mut reads = Vec::with_capacity(k * READS_PER_STEP);
            for (out_state, step) in handles {
                reads.push(DeviceRead::new::<f32>(
                    out_state,
                    observation_len,
                    "CartPole rollout observation",
                )?);
                reads.push(DeviceRead::new::<u32>(
                    step.terminated,
                    n,
                    "CartPole rollout termination",
                )?);
                reads.push(DeviceRead::new::<f32>(
                    step.reward,
                    n,
                    "CartPole rollout reward",
                )?);
                reads.push(DeviceRead::new::<u32>(
                    step.first,
                    n,
                    "CartPole rollout first",
                )?);
            }
            let bytes = read_device_bytes_batch(&client, reads, "CartPole rollout")?;
            let mut observations = Vec::with_capacity(k);
            let mut rewards = Vec::with_capacity(k);
            let mut terminated = Vec::with_capacity(k);
            let mut truncated = Vec::with_capacity(k);
            let mut first = Vec::with_capacity(k);
            for step_bytes in bytes.chunks_exact(READS_PER_STEP) {
                let [s, term, rew, fst] = step_bytes else {
                    unreachable!("chunks_exact yields {READS_PER_STEP} buffers per step");
                };
                // `s` is packed `[N, OBS_DIM]` lane-major: lane `i`'s dims at `[i*OBS_DIM + d]`.
                let s = f32::from_bytes(s);
                observations.push(
                    (0..n)
                        .map(|i| [s[i * d], s[i * d + 1], s[i * d + 2], s[i * d + 3]])
                        .collect(),
                );
                rewards.push(f32::from_bytes(rew).to_vec());
                terminated.push(u32::from_bytes(term).iter().map(|&t| t == 1).collect());
                // Bare CartPole has no time-limit signal. Synthesize its contractually false
                // truncation row instead of reading the immutable zero device buffer back.
                truncated.push(vec![false; n]);
                first.push(u32::from_bytes(fst).iter().map(|&f| f == 1).collect());
            }
            Ok(ResidentRollout {
                observations,
                rewards,
                terminated,
                truncated,
                first,
            })
        });
        match result {
            Ok(rollout) => Ok(rollout),
            Err(source) => Err(self
                .core
                .poisoned_failure(gymnasium_core::EnvironmentOperation::Step, source)),
        }
    }
}

/// The resident CartPole as a generic [`super::resident::ResidentPixelEnv`] (its pixel render bakes a lookahead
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

    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> GymnasiumResult<Self> {
        WgpuResidentCartPole::try_new_on(num_envs, seed, device)
    }

    fn num_envs(&self) -> usize {
        self.core.num_envs
    }

    fn device(&self) -> &WgpuDevice {
        self.core.device()
    }

    fn reset_env(&mut self) {
        WgpuResidentCartPole::reset_device(self);
    }

    fn render_packed_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::Render)?;
        let handle = self.render_packed_handle().map_err(|source| {
            ResidentCore::unchanged_failure(gymnasium_core::EnvironmentOperation::Render, source)
        })?;
        // SAFETY (`resident_lease`): `render_packed_handle` allocates its output from THIS env's
        // own `self.core.client()`, whose selector is `self.device()` — the device passed here.
        unsafe {
            resident_lease(
                handle,
                vec![
                    self.core.num_envs,
                    <Self as super::resident::ResidentPixelEnv>::RENDER_C,
                    <Self as super::resident::ResidentPixelEnv>::RENDER_H,
                    <Self as super::resident::ResidentPixelEnv>::RENDER_W,
                ],
                gymnasium_core::DeviceDType::F32,
                self.device(),
            )
        }
    }

    /// One checked resident step driven by a DEVICE action lease (`[N]` `u32`). The action payload
    /// stays on-device, but validation is synchronous: a provider kernel overwrites reusable
    /// validity flags and those flags cross to the host before physics launches. Thus an invalid
    /// action returns `Err` without mutating resident state, while a valid call incurs that
    /// validation readback. The transition carries the pixel render as its observation, and
    /// [`WgpuResidentCartPole::obs_packed_buffer`] gives the state-vector view of the same step.
    fn step_device(&mut self, action: CubeClWgpuBuffer) -> GymnasiumResult<DeviceStep> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::Step)?;
        let validated = validate_device_discrete_action_buffer(
            &action,
            &[self.core.num_envs],
            self.device(),
            self.core.action_validation(),
        )
        .map_err(|source| self.core.validation_failure(source))?;
        // SAFETY: the checked validator established all action metadata and values, and returned
        // a fresh copy of them, so a later write to the caller's buffer cannot reach the step.
        unsafe { self.step_device_unchecked(validated) }
    }

    async fn step_device_async(&mut self, action: CubeClWgpuBuffer) -> GymnasiumResult<DeviceStep> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::Step)?;
        let validated = validate_device_discrete_action_buffer_async(
            &action,
            &[self.core.num_envs],
            self.device(),
            self.core.action_validation(),
        )
        .await
        .map_err(|source| self.core.validation_failure(source))?;
        // SAFETY: the checked validator established all action metadata and values, and returned
        // a fresh copy of them, so a later write to the caller's buffer cannot reach the step.
        unsafe { self.step_device_unchecked(validated) }
    }
}

#[cfg(feature = "cubecl-wgpu")]
impl WgpuResidentCartPole {
    /// Run one resident step without validation or flag readback.
    ///
    /// This is the genuinely resident/deferred-validation door. The action payload, physics,
    /// termination, reward, and pixel observation remain on the selected WGPU device; this method
    /// performs no host validation or device-to-host readback. Provider output buffers are still
    /// allocated as fresh transition-owned handles so outstanding [`DeviceStep`] leases remain
    /// valid after the next step.
    ///
    /// # Safety
    ///
    /// The caller must prove all of the following for `action` at the launch boundary:
    ///
    /// - its raw handle was allocated by the same `WgpuRuntime::client(self.device())`; CubeCL
    ///   does not expose raw-handle origin or device identity for this method to verify;
    /// - its metadata and contiguous byte extent are exactly shape `[self.num_envs()]` in `u32`
    ///   elements (the public typed lease may be forged through its unsafe constructor, so this
    ///   includes the raw handle's actual extent and dtype);
    /// - every element lies in the discrete domain `[0, Self::N_ACTIONS)`;
    /// - the allocation does not alias resident state, validation scratch, or any other
    ///   environment-owned buffer, and remains alive and unmodified for the provider launch.
    ///
    /// Violating these preconditions can bind foreign memory or make the kernel read out of
    /// bounds. The method intentionally keeps this contract unsafe because CubeCL cannot prove raw
    /// handle provenance.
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
        action: CubeClWgpuBuffer,
    ) -> GymnasiumResult<DeviceStep> {
        let result = catch_provider_panic("CartPole unchecked resident step launch", || {
            let step = self.launch_step_handle(action.into_handle())?;
            let observation = self.render_packed_handle().map_err(|source| {
                self.core
                    .poisoned_failure(gymnasium_core::EnvironmentOperation::Step, source)
            })?;
            Ok(step.with_observation(
                observation,
                vec![
                    self.core.num_envs,
                    <Self as super::resident::ResidentPixelEnv>::RENDER_C,
                    <Self as super::resident::ResidentPixelEnv>::RENDER_H,
                    <Self as super::resident::ResidentPixelEnv>::RENDER_W,
                ],
                gymnasium_core::DeviceDType::F32,
            ))
        });
        match result {
            Ok(step) => Ok(step),
            Err(source) => Err(self
                .core
                .poisoned_failure(EnvironmentOperation::Step, source)),
        }
    }
}

#[cfg(test)]
mod physics_output_tests {
    use super::{
        CartPoleConfig, CartPoleCubeVectorEnv, CartPoleParams, CartPolePhysics,
        CartPolePhysicsOutput, Observation,
    };
    use crate::classic_control::cart_pole::CartPoleState;
    use gymnasium_core::{
        EnvironmentOperation, GymnasiumError, MutationDisposition, VectorAutoResetMode, VectorEnv,
        VectorResetOptions,
        space::{BoxBounds, Space},
        split_batched_tensor,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct ShortPhysics;

    impl CartPolePhysics for ShortPhysics {
        fn new() -> Self {
            Self
        }

        fn step(
            &self,
            _in_x: &[f64],
            _in_x_dot: &[f64],
            _in_theta: &[f64],
            _in_theta_dot: &[f64],
            _in_action: &[u32],
        ) -> CartPolePhysicsOutput {
            (vec![0.0], vec![0.0, 0.0], vec![0.0, 0.0], vec![0.0, 0.0])
        }
    }

    struct LongPhysics;

    impl CartPolePhysics for LongPhysics {
        fn new() -> Self {
            Self
        }

        fn step(
            &self,
            _in_x: &[f64],
            _in_x_dot: &[f64],
            _in_theta: &[f64],
            _in_theta_dot: &[f64],
            _in_action: &[u32],
        ) -> CartPolePhysicsOutput {
            (
                vec![0.0, 0.0, 0.0],
                vec![0.0, 0.0],
                vec![0.0, 0.0],
                vec![0.0, 0.0],
            )
        }
    }

    struct EchoPhysics;

    impl CartPolePhysics for EchoPhysics {
        fn new() -> Self {
            Self
        }

        fn step(
            &self,
            in_x: &[f64],
            in_x_dot: &[f64],
            in_theta: &[f64],
            in_theta_dot: &[f64],
            _in_action: &[u32],
        ) -> CartPolePhysicsOutput {
            (
                in_x.to_vec(),
                in_x_dot.to_vec(),
                in_theta.to_vec(),
                in_theta_dot.to_vec(),
            )
        }
    }

    struct TerminatingPhysics;

    impl CartPolePhysics for TerminatingPhysics {
        fn new() -> Self {
            Self
        }

        fn step(
            &self,
            in_x: &[f64],
            _in_x_dot: &[f64],
            _in_theta: &[f64],
            _in_theta_dot: &[f64],
            _in_action: &[u32],
        ) -> CartPolePhysicsOutput {
            (
                in_x.iter()
                    .enumerate()
                    .map(|(lane, _)| if lane == 0 { 3.0 } else { 0.25 })
                    .collect(),
                vec![0.0; in_x.len()],
                vec![0.0; in_x.len()],
                vec![0.0; in_x.len()],
            )
        }
    }

    static PANIC_PROVIDER_CALLS: AtomicUsize = AtomicUsize::new(0);
    static ERROR_PROVIDER_CALLS: AtomicUsize = AtomicUsize::new(0);

    struct PanickingPhysics;

    impl CartPolePhysics for PanickingPhysics {
        fn new() -> Self {
            Self
        }

        fn step(
            &self,
            _in_x: &[f64],
            _in_x_dot: &[f64],
            _in_theta: &[f64],
            _in_theta_dot: &[f64],
            _in_action: &[u32],
        ) -> CartPolePhysicsOutput {
            PANIC_PROVIDER_CALLS.fetch_add(1, Ordering::SeqCst);
            panic!("custom CartPole physics provider panic")
        }
    }

    struct DirectPanickingPhysics;

    impl CartPolePhysics for DirectPanickingPhysics {
        fn new() -> Self {
            Self
        }

        fn step(
            &self,
            _in_x: &[f64],
            _in_x_dot: &[f64],
            _in_theta: &[f64],
            _in_theta_dot: &[f64],
            _in_action: &[u32],
        ) -> CartPolePhysicsOutput {
            panic!("direct custom CartPole physics provider panic")
        }
    }

    struct ErrorPhysics;

    impl CartPolePhysics for ErrorPhysics {
        fn new() -> Self {
            Self
        }

        fn step(
            &self,
            in_x: &[f64],
            _in_x_dot: &[f64],
            _in_theta: &[f64],
            _in_theta_dot: &[f64],
            _in_action: &[u32],
        ) -> CartPolePhysicsOutput {
            (
                in_x.to_vec(),
                vec![0.0; in_x.len()],
                vec![0.0; in_x.len()],
                vec![0.0; in_x.len()],
            )
        }

        fn try_step(
            &self,
            _in_x: &[f64],
            _in_x_dot: &[f64],
            _in_theta: &[f64],
            _in_theta_dot: &[f64],
            _in_action: &[u32],
        ) -> gymnasium_core::GymnasiumResult<CartPolePhysicsOutput> {
            ERROR_PROVIDER_CALLS.fetch_add(1, Ordering::SeqCst);
            Err(GymnasiumError::DependencyError(
                "custom CartPole physics provider error".to_string(),
            ))
        }
    }

    struct NonFinitePhysics;

    impl CartPolePhysics for NonFinitePhysics {
        fn new() -> Self {
            Self
        }

        fn step(
            &self,
            in_x: &[f64],
            _in_x_dot: &[f64],
            _in_theta: &[f64],
            _in_theta_dot: &[f64],
            _in_action: &[u32],
        ) -> CartPolePhysicsOutput {
            let mut x = in_x.to_vec();
            x[0] = f64::NAN;
            (
                x,
                vec![0.0; in_x.len()],
                vec![0.0; in_x.len()],
                vec![0.0; in_x.len()],
            )
        }
    }

    struct OverflowingPhysics;

    impl CartPolePhysics for OverflowingPhysics {
        fn new() -> Self {
            Self
        }

        fn step(
            &self,
            in_x: &[f64],
            _in_x_dot: &[f64],
            _in_theta: &[f64],
            _in_theta_dot: &[f64],
            _in_action: &[u32],
        ) -> CartPolePhysicsOutput {
            let mut x_dot = vec![0.0; in_x.len()];
            x_dot[1] = 1e39;
            (
                in_x.to_vec(),
                x_dot,
                vec![0.0; in_x.len()],
                vec![0.0; in_x.len()],
            )
        }
    }

    fn action() -> crate::classic_control::DiscreteAction {
        action_for(2)
    }

    fn action_for(num_envs: usize) -> crate::classic_control::DiscreteAction {
        ndarray::Array::from_shape_vec(ndarray::IxDyn(&[num_envs, 1]), vec![0usize; num_envs])
            .expect("valid test action")
    }

    fn expected_observation_bounds(params: &CartPoleParams) -> BoxBounds<f32> {
        BoxBounds::Independent(vec![
            (
                -(params.x_threshold * 2.0) as f32,
                (params.x_threshold * 2.0) as f32,
            ),
            (f32::NEG_INFINITY, f32::INFINITY),
            (
                -(params.theta_threshold_radians * 2.0) as f32,
                (params.theta_threshold_radians * 2.0) as f32,
            ),
            (f32::NEG_INFINITY, f32::INFINITY),
        ])
    }

    #[test]
    fn host_cartpole_observation_spaces_follow_construction_thresholds() {
        let default_cfg = CartPoleConfig::default();
        let default_expected = expected_observation_bounds(&default_cfg.params);
        let default_env = CartPoleCubeVectorEnv::<EchoPhysics>::new(
            default_cfg,
            2,
            VectorAutoResetMode::Disabled,
        )
        .expect("valid default host CartPole environment");
        assert_eq!(
            default_env.observation_space().bounds(),
            &default_expected,
            "default worker bounds must retain scalar CartPole parity"
        );
        assert_eq!(
            default_env
                .batched_observation_space()
                .single_space()
                .bounds(),
            &default_expected,
            "default batched space must reuse worker bounds"
        );

        let params = CartPoleParams {
            x_threshold: 3.0,
            theta_threshold_radians: 0.5,
            ..CartPoleParams::default()
        };
        let cfg = CartPoleConfig {
            initial_state: Some(CartPoleState::new(5.0, 0.0, 0.8, 0.0)),
            params,
            ..CartPoleConfig::default()
        };
        let expected = expected_observation_bounds(&cfg.params);
        let mut env =
            CartPoleCubeVectorEnv::<EchoPhysics>::new(cfg, 2, VectorAutoResetMode::Disabled)
                .expect("valid custom-threshold host CartPole environment");
        assert_eq!(env.observation_space().bounds(), &expected);
        assert_eq!(
            env.batched_observation_space().single_space().bounds(),
            &expected,
            "custom batched space must reuse custom worker bounds"
        );

        let reset = env
            .reset(VectorResetOptions::default())
            .expect("custom initial state must reset");
        let worker_observations =
            split_batched_tensor::<f32, Observation>(&reset.observations, 2, &[4])
                .expect("custom reset must produce worker observations");
        assert!(
            env.observation_space().contains(&worker_observations[0]),
            "custom reset worker observation must fit worker bounds"
        );
        assert!(
            env.batched_observation_space()
                .contains(&reset.observations),
            "custom reset observation must fit both worker and batched bounds"
        );
    }

    fn assert_malformed_output_is_provider_unknown<P: CartPolePhysics>() {
        let mut env = CartPoleCubeVectorEnv::<P>::new(
            super::CartPoleConfig::default(),
            2,
            VectorAutoResetMode::Disabled,
        )
        .expect("valid malformed-output test environment");
        env.reset(VectorResetOptions::default())
            .expect("valid malformed-output test reset");
        let before = env.states.clone();

        let error = match env.step(action()) {
            Ok(_) => panic!("malformed provider output unexpectedly returned a step"),
            Err(error) => error,
        };
        match error {
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::ProviderUnknown,
                source,
            } => assert!(
                source
                    .to_string()
                    .contains("CartPole physics provider returned output lengths"),
                "unexpected error: {source}"
            ),
            other => panic!("malformed output must be typed as provider-unknown: {other:?}"),
        }
        assert_eq!(
            env.states, before,
            "malformed output must not commit host state"
        );
        assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);

        let retry = match env.step(action()) {
            Ok(_) => panic!("provider-unknown host env unexpectedly retried"),
            Err(error) => error,
        };
        assert!(matches!(
            retry,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            }
        ));
        env.close().expect("close remains available for cleanup");
    }

    #[test]
    fn malformed_short_and_long_provider_outputs_are_typed_before_indexing() {
        assert_malformed_output_is_provider_unknown::<ShortPhysics>();
        assert_malformed_output_is_provider_unknown::<LongPhysics>();
    }

    #[test]
    fn non_finite_provider_output_is_typed_before_state_commit() {
        let mut env = CartPoleCubeVectorEnv::<NonFinitePhysics>::new(
            super::CartPoleConfig::default(),
            2,
            VectorAutoResetMode::Disabled,
        )
        .expect("valid non-finite-output test environment");
        env.reset(VectorResetOptions::default())
            .expect("valid non-finite-output test reset");
        let before = env.states.clone();

        let error = match env.step(action()) {
            Ok(_) => panic!("non-finite provider output unexpectedly returned a step"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            }
        ));
        assert!(error.to_string().contains("non-finite x[0]"));
        assert_eq!(env.states, before);
        assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
    }

    /// A finite f64 output beyond the f32 range is refused before commit rather than published
    /// as an infinite observation, as the scalar env refuses it.
    #[test]
    fn provider_output_beyond_the_f32_range_is_typed_before_state_commit() {
        let mut env = CartPoleCubeVectorEnv::<OverflowingPhysics>::new(
            super::CartPoleConfig::default(),
            2,
            VectorAutoResetMode::Disabled,
        )
        .expect("valid overflow-output test environment");
        env.reset(VectorResetOptions::default())
            .expect("valid overflow-output test reset");
        let before = env.states.clone();

        let error = match env.step(action()) {
            Ok(_) => panic!("an infinite observation was published"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("x_dot[1] outside the f32"),
            "{error}"
        );
        assert_eq!(env.states, before);
        assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
    }

    #[test]
    fn default_try_step_contains_legacy_provider_panic_without_cpu_jit() {
        let result = std::panic::catch_unwind(|| {
            DirectPanickingPhysics.try_step(&[0.0], &[0.0], &[0.0], &[0.0], &[0])
        })
        .expect("default try_step must contain a recoverable provider panic");
        let error = result.expect_err("panicking provider must return a typed error");
        assert!(
            error.to_string().contains("CartPole physics step panicked"),
            "unexpected direct provider panic error: {error}"
        );
    }

    #[test]
    fn host_cartpole_step_reuses_all_input_scratch_vectors() {
        let mut env = CartPoleCubeVectorEnv::<EchoPhysics>::new(
            super::CartPoleConfig::default(),
            2,
            VectorAutoResetMode::Disabled,
        )
        .expect("valid test environment");
        env.reset(VectorResetOptions::default())
            .expect("valid test reset");
        let before = [
            env.in_x.as_ptr() as usize,
            env.in_x_dot.as_ptr() as usize,
            env.in_theta.as_ptr() as usize,
            env.in_theta_dot.as_ptr() as usize,
            env.in_action.as_ptr() as usize,
        ];
        env.step(action()).expect("valid test step");
        let after_first = [
            env.in_x.as_ptr() as usize,
            env.in_x_dot.as_ptr() as usize,
            env.in_theta.as_ptr() as usize,
            env.in_theta_dot.as_ptr() as usize,
            env.in_action.as_ptr() as usize,
        ];
        env.step(action()).expect("valid second test step");
        let after_second = [
            env.in_x.as_ptr() as usize,
            env.in_x_dot.as_ptr() as usize,
            env.in_theta.as_ptr() as usize,
            env.in_theta_dot.as_ptr() as usize,
            env.in_action.as_ptr() as usize,
        ];
        assert_eq!(before, after_first);
        assert_eq!(after_first, after_second);
    }

    #[test]
    fn same_step_final_observation_keeps_terminal_row_without_nonterminal_clones() {
        let cfg = CartPoleConfig {
            initial_state: Some(CartPoleState::new(0.0, 0.0, 0.0, 0.0)),
            ..CartPoleConfig::default()
        };
        let mut env =
            CartPoleCubeVectorEnv::<TerminatingPhysics>::new(cfg, 2, VectorAutoResetMode::SameStep)
                .expect("valid same-step test environment");
        env.reset(VectorResetOptions::default())
            .expect("valid same-step test reset");
        let actions = ndarray::Array::from_shape_vec(ndarray::IxDyn(&[2, 1]), vec![0usize, 0])
            .expect("valid same-step test action");

        let step = env.step(actions).expect("terminating test step");
        assert_eq!(step.auto_reset_mask, vec![true, false]);
        assert_eq!(step.final_observation_mask, vec![true, false]);
        assert_eq!(
            step.observations
                .as_slice()
                .expect("batched observation must be contiguous"),
            &[0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            step.final_observations
                .as_ref()
                .expect("terminal row must be retained")
                .as_slice()
                .expect("batched final observation must be contiguous"),
            &[3.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn host_cartpole_contains_custom_physics_panic_before_state_commit() {
        PANIC_PROVIDER_CALLS.store(0, Ordering::SeqCst);
        let mut env = CartPoleCubeVectorEnv::<PanickingPhysics>::new(
            CartPoleConfig::default(),
            2,
            VectorAutoResetMode::Disabled,
        )
        .expect("valid panic-provider test environment");
        env.reset(VectorResetOptions::default())
            .expect("valid panic-provider test reset");
        let before = env.states.clone();

        let error = match env.step(action()) {
            Ok(_) => panic!("provider panic unexpectedly returned a step"),
            Err(error) => error,
        };
        match error {
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            } => {}
            other => panic!("unexpected panic-provider disposition: {other:?}"),
        }
        assert_eq!(
            env.states, before,
            "provider panic must not commit host state"
        );
        assert_eq!(
            env.disposition(),
            MutationDisposition::ProviderUnknown,
            "provider panic must stick to the host health owner"
        );

        let second_step = match env.step(action()) {
            Ok(_) => panic!("provider-unknown host env unexpectedly stepped"),
            Err(error) => error,
        };
        assert!(matches!(
            second_step,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            }
        ));
        let reset = match env.reset(VectorResetOptions::default()) {
            Ok(_) => panic!("provider-unknown host env unexpectedly reset"),
            Err(error) => error,
        };
        assert!(matches!(
            reset,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Reset,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            }
        ));
        assert_eq!(
            PANIC_PROVIDER_CALLS.load(Ordering::SeqCst),
            1,
            "sticky gating must avoid retrying an opaque provider"
        );
        env.close().expect("close remains available for cleanup");
        assert_eq!(env.disposition(), MutationDisposition::Closed);
    }

    #[test]
    fn host_cartpole_classifies_custom_physics_error_as_provider_unknown() {
        ERROR_PROVIDER_CALLS.store(0, Ordering::SeqCst);
        let mut env = CartPoleCubeVectorEnv::<ErrorPhysics>::new(
            CartPoleConfig::default(),
            2,
            VectorAutoResetMode::Disabled,
        )
        .expect("valid error-provider test environment");
        env.reset(VectorResetOptions::default())
            .expect("valid error-provider test reset");
        let before = env.states.clone();

        let error = match env.step(action()) {
            Ok(_) => panic!("provider error unexpectedly returned a step"),
            Err(error) => error,
        };
        match error {
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            } => {}
            other => panic!("unexpected provider-error disposition: {other:?}"),
        }
        assert_eq!(
            env.states, before,
            "provider error must not commit host state"
        );
        assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
        let second_step = match env.step(action()) {
            Ok(_) => panic!("provider-unknown host env unexpectedly stepped"),
            Err(error) => error,
        };
        assert!(matches!(
            second_step,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            }
        ));
        let reset = match env.reset(VectorResetOptions::default()) {
            Ok(_) => panic!("provider-unknown host env unexpectedly reset"),
            Err(error) => error,
        };
        assert!(matches!(
            reset,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Reset,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            }
        ));
        assert_eq!(
            ERROR_PROVIDER_CALLS.load(Ordering::SeqCst),
            1,
            "sticky gating must avoid retrying an erroring opaque provider"
        );
        env.close()
            .expect("close remains available after provider error");
        assert_eq!(env.disposition(), MutationDisposition::Closed);
    }

    #[test]
    fn host_cartpole_post_commit_failure_is_poisoned_and_terminally_gated() {
        let cfg = CartPoleConfig {
            initial_state: Some(CartPoleState::new(0.0, 0.0, 0.0, 0.0)),
            ..CartPoleConfig::default()
        };
        let mut env =
            CartPoleCubeVectorEnv::<TerminatingPhysics>::new(cfg, 2, VectorAutoResetMode::SameStep)
                .expect("valid post-commit failure test environment");
        env.reset(VectorResetOptions::default())
            .expect("valid post-commit failure test reset");
        env.fail_post_commit_after_worker = Some(0);

        let error = match env.step(action()) {
            Ok(_) => panic!("injected post-commit failure unexpectedly returned a step"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::Poisoned,
                ..
            }
        ));
        assert_eq!(env.disposition(), MutationDisposition::Poisoned);

        env.fail_post_commit_after_worker = None;
        let retry = match env.step(action()) {
            Ok(_) => panic!("a poisoned host env unexpectedly retried the provider"),
            Err(error) => error,
        };
        assert!(matches!(
            retry,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::Poisoned,
                ..
            }
        ));
        let reset = match env.reset(VectorResetOptions::default()) {
            Ok(_) => panic!("a poisoned host env unexpectedly reset"),
            Err(error) => error,
        };
        assert!(matches!(
            reset,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Reset,
                disposition: MutationDisposition::Poisoned,
                ..
            }
        ));
        env.close().expect("close remains available for cleanup");
        assert_eq!(env.disposition(), MutationDisposition::Closed);
    }

    #[test]
    fn host_cartpole_post_commit_panics_are_poisoned_at_every_batch_position() {
        for worker_index in 0..3 {
            let cfg = CartPoleConfig {
                initial_state: Some(CartPoleState::new(0.0, 0.0, 0.0, 0.0)),
                ..CartPoleConfig::default()
            };
            let mut env = CartPoleCubeVectorEnv::<TerminatingPhysics>::new(
                cfg,
                3,
                VectorAutoResetMode::Disabled,
            )
            .expect("valid post-commit panic test environment");
            env.reset(VectorResetOptions::default())
                .expect("valid post-commit panic test reset");
            env.panic_post_commit_after_worker = Some(worker_index);

            let error = match env.step(action_for(3)) {
                Ok(_) => panic!("injected post-commit panic unexpectedly returned a step"),
                Err(error) => error,
            };
            assert!(matches!(
                error,
                GymnasiumError::EnvironmentOperationError {
                    operation: EnvironmentOperation::Step,
                    disposition: MutationDisposition::Poisoned,
                    ..
                }
            ));
            assert_eq!(env.disposition(), MutationDisposition::Poisoned);
            env.close().expect("close remains available for cleanup");
        }
    }
}
