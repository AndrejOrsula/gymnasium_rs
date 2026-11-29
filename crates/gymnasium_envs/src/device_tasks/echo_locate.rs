//! Find a hidden reflector by echolocation: emit pings into a 2D wave field and listen with four
//! microphones.
//!
//! A 32 × 32 grid carries a scalar pressure wave, advanced four leapfrog substeps per decision:
//! `p⁺ = (2 p - p⁻ + c² ∇²p) · s`, with the 5-point Laplacian, `c² = wave_speed²` and a sponge
//! factor `s` that absorbs waves within four cells of the border. The reflector is a hidden
//! disc of radius 2.5 cells that pins the pressure to zero (a sound-soft obstacle), so pings
//! scatter off it. Leapfrog needs two time levels; the new level overwrites the older one in
//! place, and a phase slot records which copy is current.
//!
//! The action is `Box([3], -1, 1)`: the probe's motion and a ping trigger (`> 0` emits a
//! Gaussian pulse when the cooldown allows). The probe cannot enter the reflector. Reaching
//! within `find_radius` cells of the reflector's centre pays `+1` and terminates; every step
//! costs `step_cost`. The observation (35 values in `[-1, 1]`) is the probe's position, whether
//! a ping is ready, and the last eight readings of each microphone (1.5 cells east, north, west
//! and south of the probe), newest first.

use std::f32::consts::TAU;

use gymnasium_core::{Info, InfoValue, Primitive, Scene};

use super::{DeviceTask, HEADER, STEP, TERMINAL, device_row};
use crate::device_tasks;
use crate::task_env::ContinuousActions;
use crate::task_params::task_params;

/// Registration ID of the echo-location row.
pub const ECHO_LOCATE_ID: &str = "rs/fields/echo_locate";

/// Grid cells per side.
pub const N: usize = 32;
/// Cells in the grid.
pub const CELLS: usize = N * N;
/// Leapfrog substeps per decision.
pub const SUBSTEPS: usize = 4;
/// Radius of the reflector, in cells.
pub const REFLECTOR_RADIUS: f32 = 2.5;
/// Microphone offset from the probe, in cells.
pub const MIC_OFFSET: f32 = 1.5;
/// Readings each microphone keeps.
pub const HISTORY: usize = 8;
/// The probe's start distance from the reflector's centre: more than the largest `find_radius`
/// (10) plus the longest move (`probe_speed` 2 on both axes), so no episode starts found.
pub const START_DISTANCE: f32 = 13.0;
/// Width of the absorbing sponge, in cells.
pub const SPONGE: f32 = 4.0;

/// State slots after the header.
pub const PROBE_X: usize = HEADER;
/// State slot for the probe's vertical grid coordinate.
pub const PROBE_Y: usize = HEADER + 1;
/// State slot for the reflector's horizontal grid coordinate.
pub const REFLECTOR_X: usize = HEADER + 2;
/// State slot for the reflector's vertical grid coordinate.
pub const REFLECTOR_Y: usize = HEADER + 3;
/// Decisions until the next ping is allowed.
pub const COOLDOWN: usize = HEADER + 4;
/// 0 when `P_A` holds the current pressure, 1 when `P_B` does.
pub const PHASE: usize = HEADER + 5;
/// Microphone readings, `HISTORY` per microphone, newest first.
pub const READINGS: usize = 12;
/// The two pressure time levels.
pub const P_A: usize = READINGS + 4 * HISTORY;
/// Offset of the second pressure time level.
pub const P_B: usize = P_A + CELLS;
/// Width of an echo-location state row.
pub const STATE_DIM: usize = P_B + CELLS;

pub(crate) const P_WAVE_SPEED: usize = 0;
pub(crate) const P_ABSORB: usize = 1;
pub(crate) const P_PROBE_SPEED: usize = 2;
pub(crate) const P_PING: usize = 3;
pub(crate) const P_COOLDOWN: usize = 4;
pub(crate) const P_FIND_RADIUS: usize = 5;
pub(crate) const P_STEP_COST: usize = 6;

pub(crate) const SALT_SPAWN: u32 = 0x6563_686f;
/// Microphone offsets: east, north, west, south.
pub(crate) const MICS: [(f32, f32); 4] = [
    (MIC_OFFSET, 0.0),
    (0.0, MIC_OFFSET),
    (-MIC_OFFSET, 0.0),
    (0.0, -MIC_OFFSET),
];

pub(crate) const fn at(i: usize, j: usize) -> usize {
    j * N + i
}

/// Whether the point `(x, y)` lies in the reflector.
fn in_reflector(state: &[f32], x: f32, y: f32) -> bool {
    let dx = x - state[REFLECTOR_X];
    let dy = y - state[REFLECTOR_Y];
    dx * dx + dy * dy <= REFLECTOR_RADIUS * REFLECTOR_RADIUS
}

/// Bilinear sample of the pressure copy at `offset`, clamped to the grid.
fn sample(row: &[f32], offset: usize, x: f32, y: f32) -> f32 {
    let x = device_tasks::clamp(x, 0.0, N as f32 - 1.001);
    let y = device_tasks::clamp(y, 0.0, N as f32 - 1.001);
    let (i0, j0) = (x.floor() as usize, y.floor() as usize);
    let (fx, fy) = (x - i0 as f32, y - j0 as f32);
    let p = |i: usize, j: usize| row[offset + at(i, j)];
    let a = p(i0, j0) + (p(i0 + 1, j0) - p(i0, j0)) * fx;
    let b = p(i0, j0 + 1) + (p(i0 + 1, j0 + 1) - p(i0, j0 + 1)) * fx;
    a + (b - a) * fy
}

fn spawn(key: u32, state: &mut [f32]) {
    device_tasks::start_row(key, state);
    // The reflector stays clear of the sponge; the probe starts exactly `START_DISTANCE` cells
    // from it, inside the probe's range `[2, N - 3]`.
    let rx = 7.0 + 18.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 0));
    let ry = 7.0 + 18.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 1));
    state[REFLECTOR_X] = rx;
    state[REFLECTOR_Y] = ry;
    let angle = device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 2)) * TAU;
    state[PROBE_X] = start_offset(rx, angle.cos());
    state[PROBE_Y] = start_offset(ry, angle.sin());
}

/// The probe's start coordinate `centre ± START_DISTANCE · along`, flipped to the side that
/// stays in `[2, N - 3]`. A reflector coordinate in `[7, 25]` always leaves one side in range:
/// overshooting `N - 3 = 29` needs `centre > 16`, and then `centre - 13 · along > 2`.
pub(crate) fn start_offset(centre: f32, along: f32) -> f32 {
    let ahead = centre + START_DISTANCE * along;
    if (2.0..=N as f32 - 3.0).contains(&ahead) {
        ahead
    } else {
        centre - START_DISTANCE * along
    }
}

fn advance(params: &[f32], state: &[f32], action: &[f32], next: &mut [f32]) -> f32 {
    let speed = params[P_PROBE_SPEED];
    let edge = N as f32 - 3.0;
    let x = device_tasks::clamp(
        state[PROBE_X] + device_tasks::clamp(action[0], -1.0, 1.0) * speed,
        2.0,
        edge,
    );
    let y = device_tasks::clamp(
        state[PROBE_Y] + device_tasks::clamp(action[1], -1.0, 1.0) * speed,
        2.0,
        edge,
    );
    let (x, y) = if in_reflector(state, x, y) {
        (state[PROBE_X], state[PROBE_Y])
    } else {
        (x, y)
    };
    next[PROBE_X] = x;
    next[PROBE_Y] = y;
    // `next` holds a copy of `state`, so both time levels evolve in place.
    let mut phase = state[PHASE];
    let mut cooldown = device_tasks::clamp(state[COOLDOWN] - 1.0, 0.0, 1.0e6);
    if action[2] > 0.0 && state[COOLDOWN] <= 0.0 {
        let current = if phase < 0.5 { P_A } else { P_B };
        let amplitude = params[P_PING];
        for j in 0..N {
            for i in 0..N {
                // The sound-soft reflector holds zero pressure, pings included.
                if in_reflector(next, i as f32, j as f32) {
                    continue;
                }
                let dx = i as f32 - x;
                let dy = j as f32 - y;
                next[current + at(i, j)] += amplitude * (-(dx * dx + dy * dy) * 0.5).exp();
            }
        }
        cooldown = device_tasks::row_count(params[P_COOLDOWN]) as f32;
    }
    next[COOLDOWN] = cooldown;
    let c2 = params[P_WAVE_SPEED] * params[P_WAVE_SPEED];
    let absorb = params[P_ABSORB];
    for _ in 0..SUBSTEPS {
        let (current, older) = if phase < 0.5 { (P_A, P_B) } else { (P_B, P_A) };
        for j in 0..N {
            for i in 0..N {
                let c = at(i, j);
                let target = older + c;
                if in_reflector(next, i as f32, j as f32) {
                    next[target] = 0.0;
                    continue;
                }
                let p = |ii: usize, jj: usize| next[current + at(ii, jj)];
                let centre = p(i, j);
                let left = if i > 0 { p(i - 1, j) } else { 0.0 };
                let right = if i + 1 < N { p(i + 1, j) } else { 0.0 };
                let down = if j > 0 { p(i, j - 1) } else { 0.0 };
                let up = if j + 1 < N { p(i, j + 1) } else { 0.0 };
                let edge_distance = (i.min(j).min(N - 1 - i).min(N - 1 - j)) as f32;
                let sponge =
                    1.0 - absorb * device_tasks::clamp((SPONGE - edge_distance) / SPONGE, 0.0, 1.0);
                let lap = left + right + down + up - 4.0 * centre;
                next[target] = (2.0 * centre - next[target] + c2 * lap) * sponge;
            }
        }
        phase = 1.0 - phase;
    }
    next[PHASE] = phase;
    let current = if phase < 0.5 { P_A } else { P_B };
    for (m, (ox, oy)) in MICS.iter().enumerate() {
        let base = READINGS + m * HISTORY;
        for k in (1..HISTORY).rev() {
            next[base + k] = state[base + k - 1];
        }
        next[base] = sample(next, current, x + ox, y + oy);
    }
    next[STEP] = state[STEP] + 1.0;
    let dx = x - state[REFLECTOR_X];
    let dy = y - state[REFLECTOR_Y];
    let radius = params[P_FIND_RADIUS];
    let mut reward = -params[P_STEP_COST];
    if dx * dx + dy * dy <= radius * radius {
        next[TERMINAL] = 1.0;
        reward += 1.0;
    }
    reward
}

fn observe(state: &[f32], out: &mut [f32]) {
    out[0] = state[PROBE_X] / (N as f32 - 1.0) * 2.0 - 1.0;
    out[1] = state[PROBE_Y] / (N as f32 - 1.0) * 2.0 - 1.0;
    out[2] = if state[COOLDOWN] <= 0.0 { 1.0 } else { 0.0 };
    for k in 0..4 * HISTORY {
        out[3 + k] = device_tasks::clamp(4.0 * state[READINGS + k], -1.0, 1.0);
    }
}

task_params! {
    /// Echo-location wave, probe and reward parameters.
    EchoLocateParams {
        /// Wave speed in cells per substep (stable up to `1/√2`).
        wave_speed: f64 = (F64, 0.5, (0.1, 0.7), (0.45, 0.55), Dynamic, "wave speed in cells per substep, stable up to 0.707"),
        /// Strength of the border sponge.
        absorb: f64 = (F64, 0.15, (0.0, 0.5), (0.1, 0.2), Dynamic, "fraction of the wave the outermost sponge cell absorbs per substep"),
        /// Cells the probe moves per decision at full command.
        probe_speed: f64 = (F64, 0.6, (0.1, 2.0), (0.5, 0.8), Dynamic, "cells the probe moves per decision at full command"),
        /// Peak pressure of a ping.
        ping_amplitude: f64 = (F64, 1.0, (0.1, 5.0), (0.8, 1.2), Dynamic, "peak pressure of a ping"),
        /// Decisions between pings.
        ping_cooldown: u32 = (I64, 10, (1.0, 50.0), (8.0, 12.0), Dynamic, "decisions between pings"),
        /// Distance to the reflector's centre that counts as found, in cells.
        find_radius: f64 = (F64, 4.0, (2.6, 10.0), (3.5, 4.5), Dynamic, "distance to the reflector's centre that counts as found, in cells"),
        /// Cost of every step.
        step_cost: f64 = (F64, 0.005, (0.0, 0.1), (0.002, 0.01), Dynamic, "cost of every step"),
    }
}

/// Marker type of the echo-location row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EchoLocate;

device_row!(EchoLocate, EchoLocateEnv, EchoLocateConfig, EchoLocateState);

impl DeviceTask for EchoLocate {
    type Params = EchoLocateParams;
    type Actions = ContinuousActions<3>;
    const STATE_DIM: usize = STATE_DIM;
    const ID: &'static str = ECHO_LOCATE_ID;
    const NAME: &'static str = "EchoLocate";
    const OBSERVATION_SHAPE: &'static [usize] = &[3 + 4 * HISTORY];
    const OBSERVATION_LEN: usize = 3 + 4 * HISTORY;
    const OBSERVATION_BOUNDS: (f32, f32) = (-1.0, 1.0);
    const MAX_EPISODE_STEPS: u64 = 400;
    // Release-build cloud-host scalar timing (one environment, random actions, best of 3 × 2000
    // steps), 2026-11-04; not a reference-host record. Sizes splits only.
    const LANE_STEP_NS: u64 = 17_500;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-0.1), Some(1.0));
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
        let dx = state[PROBE_X] - state[REFLECTOR_X];
        let dy = state[PROBE_Y] - state[REFLECTOR_Y];
        info.insert(
            "reflector_distance",
            InfoValue::F64(f64::from((dx * dx + dy * dy).sqrt())),
        );
    }

    fn text(state: &[f32]) -> String {
        format!(
            "EchoLocate  step {}  probe ({:.1}, {:.1})  ping {}  (key {})",
            state[STEP],
            state[PROBE_X],
            state[PROBE_Y],
            if state[COOLDOWN] <= 0.0 {
                "ready".to_owned()
            } else {
                format!("in {}", state[COOLDOWN])
            },
            device_tasks::key_of(state)
        )
    }

    fn scene_from_observation(_params: &EchoLocateParams, observation: &[f32]) -> Option<Scene> {
        let mut primitives = vec![Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 2.0,
            height: 2.0,
            color: [12, 16, 28, 255],
        }];
        // The probe on the field (left square) and its microphones' traces (right).
        let (px, py) = (observation[0] * 0.45 - 0.5, observation[1] * 0.9);
        primitives.push(Primitive::Rect {
            x: -0.5,
            y: 0.0,
            width: 0.95,
            height: 1.9,
            color: [24, 32, 52, 255],
        });
        primitives.push(Primitive::Circle {
            x: px,
            y: py,
            radius: 0.03,
            color: if observation[2] > 0.5 {
                [120, 220, 255, 255]
            } else {
                [70, 120, 160, 255]
            },
        });
        let colours = [
            [240, 120, 90, 255],
            [120, 220, 120, 255],
            [240, 210, 90, 255],
            [150, 150, 250, 255],
        ];
        for (m, colour) in colours.iter().enumerate() {
            let lane = 0.75 - 0.5 * m as f32;
            for k in 0..HISTORY {
                let value = observation[3 + m * HISTORY + k];
                primitives.push(Primitive::Rect {
                    x: 0.92 - 0.11 * k as f32,
                    y: lane + 0.1 * value,
                    width: 0.08,
                    height: 0.2 * value.abs() + 0.01,
                    color: *colour,
                });
            }
        }
        Some(Scene {
            primitives,
            aspect_ratio: 1.0,
        })
    }
}

/// Draw the scene of an EchoLocate observation, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    EchoLocateEnv::scene_from_observation(observation, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every probe starts `START_DISTANCE` from the reflector, inside its movement range, so no
    /// episode can be won by its first move.
    #[test]
    fn the_probe_starts_far_from_the_reflector_and_in_range() {
        for key in (0_u32..20_000).map(|k| k.wrapping_mul(2_654_435_761)) {
            let mut state = vec![0.0; STATE_DIM];
            spawn(key, &mut state);
            let (dx, dy) = (
                state[PROBE_X] - state[REFLECTOR_X],
                state[PROBE_Y] - state[REFLECTOR_Y],
            );
            assert!(
                ((dx * dx + dy * dy).sqrt() - START_DISTANCE).abs() < 1e-3,
                "key {key}"
            );
            for coordinate in [state[PROBE_X], state[PROBE_Y]] {
                assert!((2.0..=N as f32 - 3.0).contains(&coordinate), "key {key}");
            }
        }
    }

    /// Without a ping a quiet field stays quiet; a ping reaches the microphones.
    #[test]
    fn a_ping_is_heard_and_silence_is_silent() {
        use gymnasium_core::EnvParams;
        let params = EchoLocateParams::default().to_f32_values();
        let mut state = vec![0.0; STATE_DIM];
        spawn(9, &mut state);
        let mut quiet = state.clone();
        advance(&params, &state, &[0.0, 0.0, -1.0], &mut quiet);
        assert!(quiet[READINGS..P_A].iter().all(|r| *r == 0.0));
        let mut loud = state.clone();
        advance(&params, &state, &[0.0, 0.0, 1.0], &mut loud);
        assert!(
            loud[READINGS..P_A]
                .iter()
                .step_by(HISTORY)
                .all(|r| r.abs() > 1.0e-3)
        );
        assert_eq!(loud[COOLDOWN], 10.0);
    }

    /// The sponge drains a ping's energy: the field is far quieter long after a ping.
    #[test]
    fn the_sponge_absorbs_the_waves() {
        use gymnasium_core::EnvParams;
        let params = EchoLocateParams::default().to_f32_values();
        let mut state = vec![0.0; STATE_DIM];
        spawn(4, &mut state);
        let energy = |row: &[f32]| row[P_A..].iter().map(|p| p * p).sum::<f32>();
        let mut next = state.clone();
        advance(&params, &state, &[0.0, 0.0, 1.0], &mut next);
        let early = energy(&next);
        state = next;
        for _ in 0..300 {
            let mut next = state.clone();
            advance(&params, &state, &[0.0, 0.0, -1.0], &mut next);
            state = next;
        }
        assert!(
            energy(&state) < 0.05 * early,
            "{} vs {early}",
            energy(&state)
        );
    }
}
