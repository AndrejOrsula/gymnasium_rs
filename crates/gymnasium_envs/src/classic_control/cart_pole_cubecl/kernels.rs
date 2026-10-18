//! The CartPole `#[cube]` kernels: the host-state physics step in both precisions and the
//! resident collector's autoreset step, observation pack and pixel render.

use cubecl::prelude::*;

use super::super::cart_pole_params as param_layout;
use super::super::cart_pole_params::CART_POLE_PARAM_COUNT;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
use super::super::resident::{autoreset_flag_index, hash_draw};

/// Units per cube on a GPU; <=1024 keeps it valid on capped-block backends. Lanes are tiled
/// across a `CubeCount` grid. CubeCL CPU replaces the block with one unit per core (see
/// `resident::launch_dims`).
pub(super) const CARTPOLE_CUBE_BLOCK: u32 = 64;

/// Pure f64 CartPole physics step, one unit per environment.
///
/// Arithmetic + association mirror `CartPoleEnv::step` (explicit Euler: position
/// uses the OLD velocity). Constants are f64 literals equal to the scalar env's
/// compile-time-derived constants (`1.0+0.1==1.1`, `0.1*0.5==0.05` in f64).
#[cfg(feature = "cubecl-cpu")]
#[cube(launch)]
#[expect(
    clippy::too_many_arguments,
    reason = "a CubeCL kernel binds each buffer as its own argument"
)]
pub(super) fn cartpole_step_kernel(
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
#[expect(
    clippy::too_many_arguments,
    reason = "a CubeCL kernel binds each buffer as its own argument"
)]
pub(super) fn cartpole_step_kernel_f32(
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
/// Live lanes step physics + termination + reward; a lane whose autoreset flag is set (it
/// terminated last step) is RESET instead — fresh init drawn on-device via the shared
/// `resident::hash_draw` keyed on `(seed, lane, episode)`, `reward = 0`, per-lane `episode`
/// counter (the single counter slot this kernel declares) advanced. The flags follow the
/// counters in `counters` (see `resident::autoreset_flag_index`) and each step stores the value
/// it writes to `out_terminated`, so a K-step rollout resets terminated lanes with ZERO host sync.
/// The step's `first` signal is the flag buffer it consumed (see `resident::StepBuffers`). See
/// [`super::ResidentCartPole`].
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
#[cube(launch)]
#[expect(
    clippy::too_many_arguments,
    reason = "a CubeCL kernel binds each buffer as its own argument"
)]
pub(super) fn cartpole_autoreset_step(
    in_state: &Array<f32>,
    in_action: &Array<u32>,
    seed: u32,
    counters: &mut Array<u32>,
    params: &Array<f32>,
    out_state: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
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
        let flag = autoreset_flag_index(idx, out_reward.len(), 1);
        if counters[flag] == 1u32 {
            let ep = counters[idx];
            let base = seed ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            let reset_low = params[p + param_layout::IDX_RESET_LOW];
            let reset_span = params[p + param_layout::IDX_RESET_HIGH] - reset_low;
            out_state[idx * 4] = hash_draw(base ^ 1u32, reset_low, reset_span);
            out_state[idx * 4 + 1] = hash_draw(base ^ 2u32, reset_low, reset_span);
            out_state[idx * 4 + 2] = hash_draw(base ^ 3u32, reset_low, reset_span);
            out_state[idx * 4 + 3] = hash_draw(base ^ 4u32, reset_low, reset_span);
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            counters[flag] = 0u32;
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
            counters[flag] = terminated;
        }
    }
}

/// Copy the packed `[N, OBS_DIM]` lane-major resident state into a FRESH `[N, OBS_DIM]` obs
/// buffer, entirely on-device. The resident state is ALREADY the row-major `[N, OBS_DIM]`
/// layout (lane `i` → `state[i*OBS_DIM + d]`), so this is a straight element copy — it exists
/// only to hand the consumer (e.g. a Burn policy net via the cubecl↔Burn bridge) an INDEPENDENT
/// obs `Handle` with no host round-trip. `in_state`/`out` are both length `N·OBS_DIM`; the
/// launch grids over those elements, so the guard is on `in_state.len()`.
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
#[cube(launch)]
pub(super) fn pack_obs(in_state: &Array<f32>, out: &mut Array<f32>) {
    if ABSOLUTE_POS < in_state.len() {
        let i = ABSOLUTE_POS;
        out[i] = in_state[i];
    }
}

/// Render each lane's CartPole state to a `[C, H, W]` grayscale image on-device, packed into
/// one `[N, C, H, W]` row-major buffer. Channel 0 = the current state; channel 1 = a short step
/// ahead (`x + x_dot·dt`, `θ + θ_dot·dt`) — the two frames let a conv net read velocity. The
/// cart is a bright bar whose column tracks `x`; the pole is a bright line above the pivot whose
/// slant tracks `θ`. Baked 16×16×2 (must match `ResidentCartPole::RENDER_{H,W,C}`). Lets the
/// resident env hand a PIXEL obs `Handle` to a Burn conv policy — the wedge for the pixel
/// regime, with no host render.
///
/// `row_per_unit` picks the unit shape. With it, one unit draws one 16-pixel image row: launch
/// `N·C·H` units (`out.len() / W`). The lane's state and length load, the index split, the zoom,
/// the channel's look-ahead and the row's band tests and pole column are then paid once per row
/// instead of once per pixel, which is what CubeCL CPU's per-unit cost needs. Without it, one
/// unit draws one pixel over `N·C·H·W` units, so neighbouring GPU threads store neighbouring
/// pixels; on WGPU the row shape's strided stores cost more than the arithmetic it saves. Either
/// way every pixel evaluates the same f32 operations on the same inputs, in the same order, as
/// the original one-unit-per-pixel kernel (`render_pixels_reference`, which the tests compare
/// byte for byte for both shapes on every enabled runtime).
///
/// The column loop is a runtime loop on purpose, not `#[unroll]`. Unrolling emits identical WGSL
/// arithmetic but turns each column into a shader constant, which leaves the Vulkan driver free
/// to fold it into the surrounding float math (shader arithmetic without `NoContraction` may be
/// reassociated); unrolled, boundary pixels flipped against the reference on an RTX 4090. Loops
/// over rows are unsafe for the same reason: the pole column is affine in the row, and a driver
/// that strength-reduces it changes its rounding (that also failed on the RTX 4090).
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
#[cube(launch)]
pub(super) fn render_pixels(
    in_state: &Array<f32>,
    params: &Array<f32>,
    out: &mut Array<f32>,
    #[comptime] row_per_unit: bool,
) {
    let span = comptime![if row_per_unit { 16usize } else { 1usize }];
    if ABSOLUTE_POS < out.len() / span {
        let first = ABSOLUTE_POS * span; // this unit's first pixel
        let w = 16usize;
        let h = 16usize;
        let hw = h * w; // 256 per channel
        let chw = 2usize * hw; // C = 2
        let i = first / chw; // lane
        let rem = first - i * chw;
        let ch = rem / hw; // channel (0 = now, 1 = ahead)
        let pix = rem - ch * hw;
        let r = pix / w; // row
        let first_col = pix - r * w; // 0 for a whole row; the pixel's column otherwise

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
        let cart_col = (xv * zoom / 4.8f32 + 0.5f32) * wf;
        let pivot_row = hf - 3.0f32;

        // Row-invariant halves of the cart and pole tests: whether this row lies in the cart's
        // bottom band or the pole's vertical span, the half-widths, and the pole's column here.
        let cart_row = rf >= hf - 3.0f32 && rf <= pivot_row + 3.0f32 * zoom;
        let cart_half_width = 2.0f32 * zoom;
        let pole_col = cart_col + (pivot_row - rf) * thv * 4.0f32;
        let pole_row = rf <= pivot_row && rf >= pivot_row - pole_height;
        let pole_half_width = 1.3f32 * zoom;

        // Runtime loop on purpose: see the doc comment before adding `#[unroll]`.
        for col in first_col..first_col + span {
            let cf = f32::cast_from(u32::cast_from(col));

            // Cart: a bar in the bottom rows near `cart_col`.
            let dc = cf - cart_col;
            let adc = select(dc < 0.0f32, 0.0f32 - dc, dc);
            let is_cart = select(
                cart_row,
                select(adc < cart_half_width, 1.0f32, 0.0f32),
                0.0f32,
            );

            // Pole: a line above the pivot whose column follows the angle.
            let dp = cf - pole_col;
            let adp = select(dp < 0.0f32, 0.0f32 - dp, dp);
            let is_pole = select(
                pole_row,
                select(adp < pole_half_width, 1.0f32, 0.0f32),
                0.0f32,
            );

            out[first - first_col + col] = select(is_cart > is_pole, is_cart, is_pole);
        }
    }
}

/// The original one-unit-per-pixel CartPole render, kept as the bit-identity oracle for
/// [`render_pixels`]: every output pixel runs the full per-lane state/parameter load and index
/// split. Launch it over `N·C·H·W` units. Test-only; production launches `render_pixels`.
#[cfg(all(test, any(feature = "cubecl-cpu", feature = "cubecl-wgpu")))]
#[cube(launch)]
pub(super) fn render_pixels_reference(
    in_state: &Array<f32>,
    params: &Array<f32>,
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
