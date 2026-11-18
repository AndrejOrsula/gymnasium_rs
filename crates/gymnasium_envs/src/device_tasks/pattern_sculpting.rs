//! Grow a target shape in a Gray-Scott reaction-diffusion medium by brushing reagent into it.
//!
//! A 32 × 32 periodic grid holds two concentrations, `u` (substrate) and `v` (activator),
//! advanced four explicit Euler substeps per decision:
//! `u' = u + D_u ∇²u - u v² + F (1 - u)`, `v' = v + D_v ∇²v + u v² - (F + k) v` with the
//! 5-point Laplacian, `D_u = 0.16` and `D_v = 0.08`; `F` (`feed`) and `k` (`kill`) are
//! parameters. The state keeps two copies of the fields and the substeps alternate between them,
//! so each substep reads one copy and writes the other.
//!
//! The action is `Box([3], -1, 1)`: the brush's motion and a deposit `a` that, within 2.5 cells
//! of the brush, adds `a · deposit` to `v` (and removes it from `u`) when positive and removes
//! activator when negative. The brush stays on the grid (`[0, 31]²`) and its footprint does not
//! wrap, so a brush at an edge covers fewer cells. The episode's key picks the target: a ring, a cross, two bars or a
//! disc. The score is the mean activator level `min(4 v, 1)` inside the target minus the mean
//! outside it; the reward is the score's change. The observation is a `[3, 32, 32]` image:
//! activator red, target green, brush blue.

use gymnasium_core::{Info, InfoValue, Scene};

use super::{DeviceTask, HEADER, STEP, device_row};
use crate::device_tasks;
use crate::task_env::ContinuousActions;
use crate::task_params::task_params;

/// Registration ID of the pattern-sculpting row.
pub const PATTERN_SCULPTING_ID: &str = "rs/fields/pattern_sculpting";

/// Grid cells per side.
pub const N: usize = 32;
/// Cells in the grid.
pub const CELLS: usize = N * N;
/// Euler substeps per decision.
pub const SUBSTEPS: usize = 4;
/// Diffusion rates of `u` and `v`.
pub const DIFFUSE_U: f32 = 0.16;
/// Diffusion rate of activator concentration `v`.
pub const DIFFUSE_V: f32 = 0.08;
/// Radius of the brush, in cells.
pub const BRUSH_RADIUS: f32 = 2.5;

/// State slots after the header.
pub const BRUSH_X: usize = HEADER;
/// State slot for the brush's vertical grid coordinate.
pub const BRUSH_Y: usize = HEADER + 1;
/// The target shape: 0 ring, 1 cross, 2 bars, 3 disc.
pub const SHAPE: usize = HEADER + 2;
/// The score after the previous step.
pub const SCORE: usize = HEADER + 3;
/// Field offsets: the `u` and `v` copies the substeps alternate between.
pub const U_A: usize = 12;
/// Offset of the first activator concentration field.
pub const V_A: usize = U_A + CELLS;
/// Offset of the second substrate concentration field.
pub const U_B: usize = V_A + CELLS;
/// Offset of the second activator concentration field.
pub const V_B: usize = U_B + CELLS;
/// Width of a pattern-sculpting state row.
pub const STATE_DIM: usize = V_B + CELLS;

pub(crate) const P_FEED: usize = 0;
pub(crate) const P_KILL: usize = 1;
pub(crate) const P_BRUSH_SPEED: usize = 2;
pub(crate) const P_DEPOSIT: usize = 3;

pub(crate) const SALT_SPAWN: u32 = 0x7061_7474;

pub(crate) const fn at(i: usize, j: usize) -> usize {
    j * N + i
}

/// Whether cell `(i, j)` belongs to target `shape`.
#[must_use]
pub fn in_target(shape: u32, i: usize, j: usize) -> bool {
    let x = i as f32 - 15.5;
    let y = j as f32 - 15.5;
    let r2 = x * x + y * y;
    match shape {
        0 => (36.0..=100.0).contains(&r2),
        1 => r2 <= 144.0 && (x.abs() < 3.0 || y.abs() < 3.0),
        2 => x.abs() <= 12.0 && ((y + 6.0).abs() < 3.0 || (y - 6.0).abs() < 3.0),
        _ => r2 <= 81.0,
    }
}

/// The score of the `v` field at `offset`.
fn score(state: &[f32], offset: usize) -> f32 {
    let shape = state[SHAPE] as u32;
    let (mut inside, mut inside_n, mut outside, mut outside_n) =
        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for j in 0..N {
        for i in 0..N {
            let level = device_tasks::clamp(4.0 * state[offset + at(i, j)], 0.0, 1.0);
            if in_target(shape, i, j) {
                inside += level;
                inside_n += 1.0;
            } else {
                outside += level;
                outside_n += 1.0;
            }
        }
    }
    inside / inside_n - outside / outside_n
}

fn spawn(key: u32, state: &mut [f32]) {
    device_tasks::start_row(key, state);
    let h = device_tasks::hash3(key, SALT_SPAWN, 0);
    state[SHAPE] = (h & 3) as f32;
    state[BRUSH_X] = 4.0 + ((h >> 2) & 15) as f32;
    state[BRUSH_Y] = 4.0 + ((h >> 6) & 15) as f32;
    state[U_A..V_A].fill(1.0);
    state[U_B..V_B].fill(1.0);
    state[SCORE] = score(state, V_A);
}

/// One Gray-Scott substep from the fields at `(su, sv)` to those at `(du, dv)`.
fn react(
    row: &mut [f32],
    (su, sv): (usize, usize),
    (du, dv): (usize, usize),
    feed: f32,
    kill: f32,
) {
    for j in 0..N {
        let (down, up) = ((j + N - 1) % N, (j + 1) % N);
        for i in 0..N {
            let (left, right) = ((i + N - 1) % N, (i + 1) % N);
            let c = at(i, j);
            let u = row[su + c];
            let v = row[sv + c];
            let lap_u = row[su + at(left, j)]
                + row[su + at(right, j)]
                + row[su + at(i, down)]
                + row[su + at(i, up)]
                - 4.0 * u;
            let lap_v = row[sv + at(left, j)]
                + row[sv + at(right, j)]
                + row[sv + at(i, down)]
                + row[sv + at(i, up)]
                - 4.0 * v;
            let uvv = u * v * v;
            row[du + c] =
                device_tasks::clamp(u + DIFFUSE_U * lap_u - uvv + feed * (1.0 - u), 0.0, 1.0);
            row[dv + c] =
                device_tasks::clamp(v + DIFFUSE_V * lap_v + uvv - (feed + kill) * v, 0.0, 1.0);
        }
    }
}

fn advance(params: &[f32], state: &[f32], action: &[f32], next: &mut [f32]) -> f32 {
    let speed = params[P_BRUSH_SPEED];
    let brush_x = device_tasks::clamp(
        state[BRUSH_X] + device_tasks::clamp(action[0], -1.0, 1.0) * speed,
        0.0,
        N as f32 - 1.0,
    );
    let brush_y = device_tasks::clamp(
        state[BRUSH_Y] + device_tasks::clamp(action[1], -1.0, 1.0) * speed,
        0.0,
        N as f32 - 1.0,
    );
    let amount = device_tasks::clamp(action[2], -1.0, 1.0) * params[P_DEPOSIT];
    next[BRUSH_X] = brush_x;
    next[BRUSH_Y] = brush_y;
    // `next` holds a copy of `state`, so the deposit edits the A copy in place.
    for j in 0..N {
        for i in 0..N {
            let dx = i as f32 - brush_x;
            let dy = j as f32 - brush_y;
            if dx * dx + dy * dy <= BRUSH_RADIUS * BRUSH_RADIUS {
                let c = at(i, j);
                let v = device_tasks::clamp(next[V_A + c] + amount, 0.0, 1.0);
                let added = v - next[V_A + c];
                next[V_A + c] = v;
                if added > 0.0 {
                    next[U_A + c] = device_tasks::clamp(next[U_A + c] - added, 0.0, 1.0);
                }
            }
        }
    }
    let (feed, kill) = (params[P_FEED], params[P_KILL]);
    for substep in 0..SUBSTEPS {
        if substep % 2 == 0 {
            react(next, (U_A, V_A), (U_B, V_B), feed, kill);
        } else {
            react(next, (U_B, V_B), (U_A, V_A), feed, kill);
        }
    }
    next[STEP] = state[STEP] + 1.0;
    let now = score(next, V_A);
    next[SCORE] = now;
    now - state[SCORE]
}

fn observe(state: &[f32], out: &mut [f32]) {
    let shape = state[SHAPE] as u32;
    for row in 0..N {
        let j = N - 1 - row;
        for i in 0..N {
            let p = row * N + i;
            let dx = i as f32 - state[BRUSH_X];
            let dy = j as f32 - state[BRUSH_Y];
            out[p] = device_tasks::clamp(4.0 * state[V_A + at(i, j)], 0.0, 1.0);
            out[CELLS + p] = if in_target(shape, i, j) { 0.4 } else { 0.0 };
            out[2 * CELLS + p] = if dx * dx + dy * dy <= BRUSH_RADIUS * BRUSH_RADIUS {
                0.8
            } else {
                0.0
            };
        }
    }
}

task_params! {
    /// Pattern-sculpting reaction and brush parameters.
    PatternSculptingParams {
        /// Gray-Scott feed rate `F`.
        feed: f64 = (F64, 0.035, (0.01, 0.08), (0.03, 0.04), Dynamic, "Gray-Scott feed rate F"),
        /// Gray-Scott kill rate `k`.
        kill: f64 = (F64, 0.065, (0.04, 0.075), (0.06, 0.068), Dynamic, "Gray-Scott kill rate k"),
        /// Cells the brush moves per decision at full command.
        brush_speed: f64 = (F64, 1.5, (0.2, 4.0), (1.0, 2.0), Dynamic, "cells the brush moves per decision at full command"),
        /// Activator a full deposit adds per decision.
        deposit: f64 = (F64, 0.25, (0.0, 1.0), (0.2, 0.3), Dynamic, "activator a full deposit adds per decision"),
    }
}

/// Marker type of the pattern-sculpting row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatternSculpting;

device_row!(
    PatternSculpting,
    PatternSculptingEnv,
    PatternSculptingConfig,
    PatternSculptingState
);

impl DeviceTask for PatternSculpting {
    type Params = PatternSculptingParams;
    type Actions = ContinuousActions<3>;
    const STATE_DIM: usize = STATE_DIM;
    const ID: &'static str = PATTERN_SCULPTING_ID;
    const NAME: &'static str = "PatternSculpting";
    const OBSERVATION_SHAPE: &'static [usize] = &[3, N, N];
    const OBSERVATION_LEN: usize = 3 * CELLS;
    const OBSERVATION_BOUNDS: (f32, f32) = (0.0, 1.0);
    const MAX_EPISODE_STEPS: u64 = 400;
    // Release-build cloud-host scalar timing (one environment, random actions, best of 3 × 2000
    // steps), 2026-11-04; not a reference-host record. Sizes splits only.
    const LANE_STEP_NS: u64 = 21_000;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-2.0), Some(2.0));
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
        info.insert("shape", InfoValue::I64(state[SHAPE] as i64));
        info.insert("score", InfoValue::F64(f64::from(state[SCORE])));
    }

    fn text(state: &[f32]) -> String {
        let shape = ["ring", "cross", "bars", "disc"][(state[SHAPE] as usize).min(3)];
        format!(
            "PatternSculpting  step {}  target {shape}  score {:.3}  brush ({:.1}, {:.1})  (key {})",
            state[STEP],
            state[SCORE],
            state[BRUSH_X],
            state[BRUSH_Y],
            device_tasks::key_of(state)
        )
    }

    fn scene_from_observation(
        _params: &PatternSculptingParams,
        observation: &[f32],
    ) -> Option<Scene> {
        device_tasks::rgb_scene(observation, N, N)
    }
}

/// Draw the scene of a PatternSculpting observation, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    PatternSculptingEnv::scene_from_observation(observation, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_uniform_substrate_stays_uniform_and_unscored() {
        use gymnasium_core::EnvParams;
        let params = PatternSculptingParams::default().to_f32_values();
        let mut state = vec![0.0; STATE_DIM];
        spawn(2, &mut state);
        let mut next = state.clone();
        let reward = advance(&params, &state, &[0.0, 0.0, 0.0], &mut next);
        assert!(next[U_A..V_A].iter().all(|u| *u == 1.0));
        assert!(next[V_A..U_B].iter().all(|v| *v == 0.0));
        assert_eq!(reward, 0.0);
    }

    #[test]
    fn a_deposit_seeds_activator_that_the_reaction_sustains() {
        use gymnasium_core::EnvParams;
        let params = PatternSculptingParams::default().to_f32_values();
        let mut state = vec![0.0; STATE_DIM];
        spawn(2, &mut state);
        for _ in 0..4 {
            let mut next = state.clone();
            advance(&params, &state, &[0.0, 0.0, 1.0], &mut next);
            state = next;
        }
        for _ in 0..60 {
            let mut next = state.clone();
            advance(&params, &state, &[0.0, 0.0, 0.0], &mut next);
            state = next;
        }
        let total: f32 = state[V_A..U_B].iter().sum();
        assert!(total > 1.0, "the seeded activator died out: {total}");
    }
}
