//! Herd a cloud of tracer particles through a 2D incompressible fluid into a target zone with a
//! movable jet.
//!
//! The fluid is a 32 × 32 grid with solid walls, stepped once per decision by a stable-fluids
//! scheme: semi-Lagrangian advection of the velocity (bilinear back-traces) with the jet's force
//! added, then a warm-started Gauss-Seidel pressure projection that removes the divergence. 32
//! tracer particles ride the projected velocity (bilinear samples, one explicit step), so the
//! cloud deforms with the flow without the numerical diffusion a dye field would add. The
//! action is
//! `Box([4], -1, 1)`: the jet's motion (`move_x`, `move_y`) and the force it blows
//! (`push_x`, `push_y`), applied over a Gaussian footprint around the jet.
//!
//! The reward is the change in the fraction of the tracers inside the target disc; reaching
//! `success_fraction` pays `+1` more and terminates. The observation is a `[3, 32, 32]` image:
//! cells holding tracers in red, the target disc in green, the jet in blue.

use std::f32::consts::TAU;

use gymnasium_core::{Info, InfoValue, Scene};

use super::{DeviceTask, HEADER, STEP, TERMINAL, device_row};
use crate::device_tasks;
use crate::task_env::ContinuousActions;
use crate::task_params::task_params;

/// Registration ID of the fluid-herding row.
pub const FLUID_HERDING_ID: &str = "rs/fields/fluid_herding";

/// Grid cells per side.
pub const N: usize = 32;
/// Cells in the grid.
pub const CELLS: usize = N * N;
/// Radius of the target disc, in cells.
pub const TARGET_RADIUS: f32 = 5.0;
/// Standard deviation of the jet's footprint, in cells.
pub const JET_SIGMA: f32 = 1.5;

/// State slots after the header.
pub const JET_X: usize = HEADER;
/// State slot for the jet's vertical position in cells.
pub const JET_Y: usize = HEADER + 1;
/// State slot for the target's horizontal position in cells.
pub const TARGET_X: usize = HEADER + 2;
/// State slot for the target's vertical position in cells.
pub const TARGET_Y: usize = HEADER + 3;
/// The tracer fraction inside the target after the previous step.
pub const FRACTION: usize = HEADER + 4;
/// Tracer particles in the cloud.
pub const TRACERS: usize = 32;
/// Field offsets: x velocity, y velocity, divergence scratch and pressure, `CELLS` values each.
pub const U: usize = 12;
/// Offset of the vertical velocity field.
pub const V: usize = U + CELLS;
/// Offset of the divergence scratch field.
pub const DIVERGENCE: usize = V + CELLS;
/// Offset of the pressure field.
pub const PRESSURE: usize = DIVERGENCE + CELLS;
/// The tracers' positions, `(x, y)` per tracer, in cell units.
pub const CLOUD: usize = PRESSURE + CELLS;
/// Width of a fluid-herding state row.
pub const STATE_DIM: usize = CLOUD + 2 * TRACERS;

pub(crate) const P_JET_SPEED: usize = 0;
pub(crate) const P_PUSH: usize = 1;
pub(crate) const P_DAMPING: usize = 2;
pub(crate) const P_ITERATIONS: usize = 3;
pub(crate) const P_SUCCESS: usize = 4;

pub(crate) const SALT_SPAWN: u32 = 0x666c_7569;

/// The grid index of cell `(i, j)` (`j` up).
pub(crate) const fn at(i: usize, j: usize) -> usize {
    j * N + i
}

/// Whether `(i, j)` is a wall cell (the grid's outer ring).
pub(crate) const fn boundary(i: usize, j: usize) -> bool {
    i == 0 || j == 0 || i == N - 1 || j == N - 1
}

/// Bilinear sample of `field` at `(x, y)`, clamped to the interior cell centres.
fn sample(field: &[f32], x: f32, y: f32) -> f32 {
    let x = device_tasks::clamp(x, 0.5, N as f32 - 1.5);
    let y = device_tasks::clamp(y, 0.5, N as f32 - 1.5);
    let (i0, j0) = (x.floor() as usize, y.floor() as usize);
    let (fx, fy) = (x - i0 as f32, y - j0 as f32);
    let a = field[at(i0, j0)] + (field[at(i0 + 1, j0)] - field[at(i0, j0)]) * fx;
    let b = field[at(i0, j0 + 1)] + (field[at(i0 + 1, j0 + 1)] - field[at(i0, j0 + 1)]) * fx;
    a + (b - a) * fy
}

/// The jet's footprint weight at cell `(i, j)`.
fn footprint(jet_x: f32, jet_y: f32, i: usize, j: usize) -> f32 {
    let dx = i as f32 - jet_x;
    let dy = j as f32 - jet_y;
    (-(dx * dx + dy * dy) / (2.0 * JET_SIGMA * JET_SIGMA)).exp()
}

/// Whether cell `(i, j)` lies in the target disc.
fn in_target(state: &[f32], i: usize, j: usize) -> bool {
    let dx = i as f32 - state[TARGET_X];
    let dy = j as f32 - state[TARGET_Y];
    dx * dx + dy * dy <= TARGET_RADIUS * TARGET_RADIUS
}

/// Whether the point `(x, y)` lies in the target disc.
fn point_in_target(state: &[f32], x: f32, y: f32) -> bool {
    let dx = x - state[TARGET_X];
    let dy = y - state[TARGET_Y];
    dx * dx + dy * dy <= TARGET_RADIUS * TARGET_RADIUS
}

/// The fraction of the tracers inside the target disc.
#[must_use]
pub fn target_fraction(state: &[f32]) -> f32 {
    let mut inside = 0.0_f32;
    for t in 0..TRACERS {
        if point_in_target(state, state[CLOUD + 2 * t], state[CLOUD + 2 * t + 1]) {
            inside += 1.0;
        }
    }
    inside / TRACERS as f32
}

fn spawn(key: u32, state: &mut [f32]) {
    device_tasks::start_row(key, state);
    let blob_x = 8.0 + 16.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 0));
    let blob_y = 8.0 + 16.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 1));
    // The target sits in the quadrant opposite the blob, jittered by up to 3 cells.
    let away = |blob: f32, draw: u32| {
        let base = if blob < 16.0 { 23.0 } else { 8.0 };
        base + 6.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, draw)) - 3.0
    };
    state[TARGET_X] = away(blob_x, 2);
    state[TARGET_Y] = away(blob_y, 3);
    state[JET_X] = 4.0 + 24.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 4));
    state[JET_Y] = 4.0 + 24.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 5));
    for t in 0..TRACERS {
        let angle =
            device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 6 + 2 * t as u32)) * TAU;
        let radius =
            2.5 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 7 + 2 * t as u32)).sqrt();
        state[CLOUD + 2 * t] = blob_x + radius * angle.cos();
        state[CLOUD + 2 * t + 1] = blob_y + radius * angle.sin();
    }
    state[FRACTION] = target_fraction(state);
}

fn advance(params: &[f32], state: &[f32], action: &[f32], next: &mut [f32]) -> f32 {
    let jet_speed = params[P_JET_SPEED];
    let push = params[P_PUSH];
    let keep = 1.0 - params[P_DAMPING];
    let iterations = device_tasks::row_count(params[P_ITERATIONS]);
    let edge = N as f32 - 2.5;
    let jet_x = device_tasks::clamp(
        state[JET_X] + device_tasks::clamp(action[0], -1.0, 1.0) * jet_speed,
        1.5,
        edge,
    );
    let jet_y = device_tasks::clamp(
        state[JET_Y] + device_tasks::clamp(action[1], -1.0, 1.0) * jet_speed,
        1.5,
        edge,
    );
    let force_x = device_tasks::clamp(action[2], -1.0, 1.0) * push;
    let force_y = device_tasks::clamp(action[3], -1.0, 1.0) * push;
    next[JET_X] = jet_x;
    next[JET_Y] = jet_y;
    // Advect the velocity along itself (reading the previous row) and add the jet's force.
    for j in 0..N {
        for i in 0..N {
            let c = at(i, j);
            if boundary(i, j) {
                next[U + c] = 0.0;
                next[V + c] = 0.0;
            } else {
                let x = i as f32 - state[U + c];
                let y = j as f32 - state[V + c];
                let weight = footprint(jet_x, jet_y, i, j);
                next[U + c] = (sample(&state[U..U + CELLS], x, y) + force_x * weight) * keep;
                next[V + c] = (sample(&state[V..V + CELLS], x, y) + force_y * weight) * keep;
            }
        }
    }
    for j in 1..N - 1 {
        for i in 1..N - 1 {
            next[DIVERGENCE + at(i, j)] = 0.5
                * (next[U + at(i + 1, j)] - next[U + at(i - 1, j)] + next[V + at(i, j + 1)]
                    - next[V + at(i, j - 1)]);
        }
    }
    // Gauss-Seidel on the pressure Poisson equation, warm-started from the previous pressure,
    // with zero-gradient walls (a wall neighbour takes the centre's value).
    let neighbour = |next: &[f32], i: usize, j: usize, centre: f32| {
        if boundary(i, j) {
            centre
        } else {
            next[PRESSURE + at(i, j)]
        }
    };
    for _ in 0..iterations {
        for j in 1..N - 1 {
            for i in 1..N - 1 {
                let centre = next[PRESSURE + at(i, j)];
                let sum = neighbour(next, i - 1, j, centre)
                    + neighbour(next, i + 1, j, centre)
                    + neighbour(next, i, j - 1, centre)
                    + neighbour(next, i, j + 1, centre);
                next[PRESSURE + at(i, j)] = (sum - next[DIVERGENCE + at(i, j)]) * 0.25;
            }
        }
    }
    // Walls on every side fix the pressure only up to a constant, and the discrete divergence
    // need not sum to zero, so the warm start would drift; keep the interior mean at zero.
    let interior = ((N - 2) * (N - 2)) as f32;
    let mut mean = 0.0_f32;
    for j in 1..N - 1 {
        for i in 1..N - 1 {
            mean += next[PRESSURE + at(i, j)];
        }
    }
    mean /= interior;
    for j in 1..N - 1 {
        for i in 1..N - 1 {
            next[PRESSURE + at(i, j)] -= mean;
        }
    }
    for j in 1..N - 1 {
        for i in 1..N - 1 {
            let centre = next[PRESSURE + at(i, j)];
            let px = neighbour(next, i + 1, j, centre) - neighbour(next, i - 1, j, centre);
            let py = neighbour(next, i, j + 1, centre) - neighbour(next, i, j - 1, centre);
            next[U + at(i, j)] -= 0.5 * px;
            next[V + at(i, j)] -= 0.5 * py;
        }
    }
    // Move the tracers along the projected velocity, kept off the walls.
    let edge = N as f32 - 1.5;
    for t in 0..TRACERS {
        let (x, y) = (state[CLOUD + 2 * t], state[CLOUD + 2 * t + 1]);
        let u = sample(&next[U..U + CELLS], x, y);
        let v = sample(&next[V..V + CELLS], x, y);
        next[CLOUD + 2 * t] = device_tasks::clamp(x + u, 1.0, edge);
        next[CLOUD + 2 * t + 1] = device_tasks::clamp(y + v, 1.0, edge);
    }
    next[STEP] = state[STEP] + 1.0;
    let fraction = target_fraction(next);
    next[FRACTION] = fraction;
    let mut reward = fraction - state[FRACTION];
    if fraction >= params[P_SUCCESS] {
        next[TERMINAL] = 1.0;
        reward += 1.0;
    }
    reward
}

fn observe(state: &[f32], out: &mut [f32]) {
    out[..CELLS].fill(0.0);
    for t in 0..TRACERS {
        // Cell `i` is centred on `x = i`, so a tracer shows in the nearest cell.
        let i = (state[CLOUD + 2 * t] + 0.5).floor() as usize;
        let j = (state[CLOUD + 2 * t + 1] + 0.5).floor() as usize;
        out[(N - 1 - j) * N + i] = 1.0;
    }
    for row in 0..N {
        let j = N - 1 - row;
        for i in 0..N {
            let pixel = row * N + i;
            out[CELLS + pixel] = if in_target(state, i, j) { 0.5 } else { 0.0 };
            out[2 * CELLS + pixel] =
                device_tasks::clamp(footprint(state[JET_X], state[JET_Y], i, j), 0.0, 1.0);
        }
    }
}

task_params! {
    /// Fluid-herding jet, fluid and goal parameters.
    FluidHerdingParams {
        /// Cells the jet moves per unit of motion command.
        jet_speed: f64 = (F64, 0.8, (0.1, 2.0), (0.6, 1.0), Dynamic, "cells the jet moves per decision at full command"),
        /// Peak velocity the jet adds per decision at full command.
        push: f64 = (F64, 0.5, (0.0, 2.0), (0.4, 0.6), Dynamic, "peak velocity the jet adds per decision at full command"),
        /// Fraction of the velocity lost per decision.
        damping: f64 = (F64, 0.02, (0.0, 0.5), (0.01, 0.05), Dynamic, "fraction of the velocity lost per decision"),
        /// Gauss-Seidel sweeps of the pressure solve per decision.
        pressure_iterations: u32 = (I64, 20, (1.0, 80.0), (15.0, 25.0), Dynamic, "Gauss-Seidel sweeps of the pressure solve per decision"),
        /// Tracer fraction inside the target that ends the episode.
        success_fraction: f64 = (F64, 0.5, (0.1, 1.0), (0.4, 0.6), Dynamic, "tracer fraction inside the target that ends the episode"),
    }
}

/// Marker type of the fluid-herding row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidHerding;

device_row!(
    FluidHerding,
    FluidHerdingEnv,
    FluidHerdingConfig,
    FluidHerdingState
);

impl DeviceTask for FluidHerding {
    type Params = FluidHerdingParams;
    type Actions = ContinuousActions<4>;
    const STATE_DIM: usize = STATE_DIM;
    const ID: &'static str = FLUID_HERDING_ID;
    const NAME: &'static str = "FluidHerding";
    const OBSERVATION_SHAPE: &'static [usize] = &[3, N, N];
    const OBSERVATION_LEN: usize = 3 * CELLS;
    const OBSERVATION_BOUNDS: (f32, f32) = (0.0, 1.0);
    const MAX_EPISODE_STEPS: u64 = 300;
    // Release-build cloud-host scalar timing (one environment, random actions, best of 3 × 2000
    // steps), 2026-11-04; not a reference-host record. Sizes splits only.
    const LANE_STEP_NS: u64 = 94_000;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-1.0), Some(2.0));
    const FRAME_RATE: u32 = 15;
    const RENDER_SIZE: (usize, usize) = (512, 512);

    fn spawn(key: u32, state: &mut [f32]) {
        spawn(key, state);
    }

    fn advance(params: &[f32], state: &[f32], action: &[f32], next: &mut [f32]) -> f32 {
        advance(params, state, action, next)
    }

    fn observe(state: &[f32], out: &mut [f32]) {
        observe(state, out);
    }

    fn info(state: &[f32], info: &mut Info) {
        info.insert(
            "target_fraction",
            InfoValue::F64(f64::from(state[FRACTION])),
        );
    }

    fn text(state: &[f32]) -> String {
        format!(
            "FluidHerding  step {}  jet ({:.1}, {:.1})  {:.0}% of the tracers in the target  (key {})",
            state[STEP],
            state[JET_X],
            state[JET_Y],
            100.0 * state[FRACTION],
            device_tasks::key_of(state)
        )
    }

    fn scene_from_observation(_params: &FluidHerdingParams, observation: &[f32]) -> Option<Scene> {
        device_tasks::rgb_scene(observation, N, N)
    }

    fn invalid(state: &[f32]) -> Option<&'static str> {
        let range = 1.0..=N as f32 - 1.5;
        (!state[CLOUD..CLOUD + 2 * TRACERS]
            .iter()
            .all(|value| range.contains(value)))
        .then_some("tracers must lie in [1, N - 1.5]")
    }
}

/// Draw the scene of a FluidHerding observation, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    FluidHerdingEnv::scene_from_observation(observation, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defaults() -> Vec<f32> {
        use gymnasium_core::EnvParams;
        FluidHerdingParams::default().to_f32_values()
    }

    /// The projection leaves a nearly divergence-free velocity after a strong push.
    #[test]
    fn the_projection_removes_most_of_the_divergence() {
        let params = defaults();
        let mut state = vec![0.0; STATE_DIM];
        spawn(5, &mut state);
        let divergence = |row: &[f32]| {
            let mut total = 0.0_f32;
            for j in 2..N - 2 {
                for i in 2..N - 2 {
                    total += (0.5
                        * (row[U + at(i + 1, j)] - row[U + at(i - 1, j)] + row[V + at(i, j + 1)]
                            - row[V + at(i, j - 1)]))
                    .abs();
                }
            }
            total
        };
        let mut unprojected = state.clone();
        let mut no_solve = params.clone();
        no_solve[P_ITERATIONS] = 0.0;
        let mut next = state.clone();
        advance(&no_solve, &state, &[0.0, 0.0, 1.0, 0.5], &mut next);
        unprojected.copy_from_slice(&next);
        let mut projected = state.clone();
        advance(&params, &state, &[0.0, 0.0, 1.0, 0.5], &mut projected);
        assert!(
            divergence(&projected) < 0.35 * divergence(&unprojected),
            "{} vs {}",
            divergence(&projected),
            divergence(&unprojected)
        );
    }

    #[test]
    fn still_fluid_leaves_the_tracers_in_place() {
        let params = defaults();
        let mut state = vec![0.0; STATE_DIM];
        spawn(11, &mut state);
        let mut next = state.clone();
        let reward = advance(&params, &state, &[0.0, 0.0, 0.0, 0.0], &mut next);
        assert_eq!(&next[CLOUD..], &state[CLOUD..]);
        assert_eq!(reward, 0.0);
        assert_eq!(next[STEP], 1.0);
    }
}
