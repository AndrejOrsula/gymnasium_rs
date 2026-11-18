//! Contain a wind-driven wildfire by clearing firebreaks with a ground crew.
//!
//! A 32 × 32 grid holds each cell's fuel (`0` rock or burnt, up to `1` dense brush) and its
//! remaining burn time. Every decision each unburnt fuelled cell catches fire with probability
//! `1 - Π (1 - p_n)` over its eight burning neighbours, `p_n = spread_rate · fuel ·
//! (1 + wind_strength · cos θ_n)` (diagonals × 0.7), where `θ_n` is the angle between the
//! neighbour-to-cell direction and the episode's wind. The draw is one counter hash per cell and
//! step, so the spread is a pure function of the key. A cell burns for `burn_time` decisions and
//! is then spent.
//!
//! The crew moves one cell per decision (`Discrete(5)`: stay, north, east, south, west) and
//! clears the fuel of every cell it stands on. Each newly ignited cell costs `burn_cost`; the
//! episode terminates when the fire is out, or when the crew stands in a burning cell: that
//! costs `crew_penalty` plus `burn_cost` for every fuelled cell not yet burning, the most the
//! fire could still have taken, so walking into the fire never beats letting it burn out. The observation is a `[3, 32, 32]` image: fire orange, fuel green by
//! density, spent ground dark, the crew blue.

use std::f32::consts::TAU;

use gymnasium_core::{Info, InfoValue, Scene};

use super::{DeviceTask, HEADER, STEP, TERMINAL, device_row};
use crate::device_tasks;
use crate::task_env::DiscreteActions;
use crate::task_params::task_params;

/// Registration ID of the wildfire row.
pub const WILDFIRE_ID: &str = "rs/fields/wildfire";

/// Grid cells per side.
pub const N: usize = 32;
/// The last grid coordinate, signed.
const LAST: i32 = 31;
const _: () = assert!(
    LAST as usize + 1 == N,
    "LAST must identify the final coordinate in the N-cell grid"
);
/// Cells in the grid.
pub const CELLS: usize = N * N;

/// State slots after the header.
pub const CREW_X: usize = HEADER;
/// State slot for the crew's vertical grid coordinate.
pub const CREW_Y: usize = HEADER + 1;
/// The wind's unit direction.
pub const WIND_X: usize = HEADER + 2;
/// State slot for the wind's vertical direction component.
pub const WIND_Y: usize = HEADER + 3;
/// Cells burning after the previous step.
pub const BURNING: usize = HEADER + 4;
/// Cells ignited so far, the starting fires included.
pub const IGNITED: usize = HEADER + 5;
/// Field offsets: fuel, then remaining burn time.
pub const FUEL: usize = 12;
/// Offset of the remaining burn-time field.
pub const FIRE: usize = FUEL + CELLS;
/// Width of a wildfire state row.
pub const STATE_DIM: usize = FIRE + CELLS;

pub(crate) const P_SPREAD: usize = 0;
pub(crate) const P_WIND: usize = 1;
pub(crate) const P_BURN_TIME: usize = 2;
pub(crate) const P_BURN_COST: usize = 3;
pub(crate) const P_CREW_PENALTY: usize = 4;

pub(crate) const SALT_SPAWN: u32 = 0x6669_7265;
pub(crate) const SALT_SPREAD: u32 = 0x7370_7264;
/// Burn time of the starting fires.
pub(crate) const START_BURN: f32 = 4.0;

pub(crate) const fn at(i: usize, j: usize) -> usize {
    j * N + i
}

fn spawn(key: u32, state: &mut [f32]) {
    device_tasks::start_row(key, state);
    for c in 0..CELLS {
        let draw = device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, c as u32));
        state[FUEL + c] = if draw < 0.08 { 0.0 } else { 0.4 + 0.6 * draw };
    }
    // The crew starts in the lower-left quadrant and the fire in the upper-right one.
    let h = device_tasks::hash3(key, SALT_SPAWN, CELLS as u32);
    let crew_i = 4 + (h & 7) as usize;
    let crew_j = 4 + ((h >> 3) & 7) as usize;
    state[CREW_X] = crew_i as f32;
    state[CREW_Y] = crew_j as f32;
    state[FUEL + at(crew_i, crew_j)] = 0.0;
    for index in 0..2_u32 {
        let h = device_tasks::hash3(key, SALT_SPAWN, CELLS as u32 + 1 + index);
        let c = at(20 + (h & 7) as usize, 20 + ((h >> 3) & 7) as usize);
        state[FUEL + c] = 1.0;
        state[FIRE + c] = START_BURN;
    }
    let angle = device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, CELLS as u32 + 3)) * TAU;
    state[WIND_X] = angle.cos();
    state[WIND_Y] = angle.sin();
    let mut burning = 0.0;
    for c in 0..CELLS {
        if state[FIRE + c] > 0.0 {
            burning += 1.0;
        }
    }
    state[BURNING] = burning;
    state[IGNITED] = burning;
}

/// The eight neighbour offsets with their spread weights (diagonals × 0.7) and unit directions
/// from the neighbour to the cell.
pub(crate) const NEIGHBOURS: [(i32, i32, f32); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, 0.7),
    (1, -1, 0.7),
    (-1, 1, 0.7),
    (1, 1, 0.7),
];

/// Fuelled cells that are not burning: the most the fire could still take.
#[must_use]
pub fn unburnt(state: &[f32]) -> f32 {
    (0..CELLS)
        .filter(|c| state[FUEL + c] > 0.0 && state[FIRE + c] <= 0.0)
        .count() as f32
}

fn advance(params: &[f32], state: &[f32], action: &[f32], next: &mut [f32]) -> f32 {
    let key = device_tasks::key_of(state);
    let step = state[STEP] as u32;
    let spread = params[P_SPREAD];
    let wind = params[P_WIND];
    let burn_time = device_tasks::row_count(params[P_BURN_TIME]) as f32;
    let (mut crew_i, mut crew_j) = (state[CREW_X] as i32, state[CREW_Y] as i32);
    match action[0] as u32 {
        1 => crew_j += 1,
        2 => crew_i += 1,
        3 => crew_j -= 1,
        4 => crew_i -= 1,
        _ => {}
    }
    let crew_i = crew_i.clamp(0, LAST) as usize;
    let crew_j = crew_j.clamp(0, LAST) as usize;
    next[CREW_X] = crew_i as f32;
    next[CREW_Y] = crew_j as f32;
    let (wind_x, wind_y) = (state[WIND_X], state[WIND_Y]);
    let mut ignitions = 0.0_f32;
    let mut burning = 0.0_f32;
    for j in 0..N {
        for i in 0..N {
            let c = at(i, j);
            let fire = state[FIRE + c];
            let fuel = state[FUEL + c];
            if fire > 0.0 {
                let left = fire - 1.0;
                next[FIRE + c] = left;
                if left > 0.0 {
                    burning += 1.0;
                } else {
                    next[FUEL + c] = 0.0;
                }
            } else if fuel > 0.0 {
                let mut spared = 1.0_f32;
                for (di, dj, weight) in NEIGHBOURS {
                    let (Some(ni), Some(nj)) = (
                        i.checked_add_signed(di as isize),
                        j.checked_add_signed(dj as isize),
                    ) else {
                        continue;
                    };
                    if ni < N && nj < N && state[FIRE + at(ni, nj)] > 0.0 {
                        // Direction from the neighbour to this cell is (-di, -dj).
                        let norm = if weight < 1.0 { 0.707_106_77 } else { 1.0 };
                        let along = (-(di as f32) * wind_x - (dj as f32) * wind_y) * norm;
                        let chance = device_tasks::clamp(
                            spread * fuel * weight * (1.0 + wind * along),
                            0.0,
                            1.0,
                        );
                        spared *= 1.0 - chance;
                    }
                }
                if device_tasks::unit(device_tasks::hash3(key ^ SALT_SPREAD, step, c as u32))
                    < 1.0 - spared
                {
                    next[FIRE + c] = burn_time;
                    ignitions += 1.0;
                    burning += 1.0;
                }
            }
        }
    }
    let crew = at(crew_i, crew_j);
    let mut reward = -params[P_BURN_COST] * ignitions;
    if next[FIRE + crew] > 0.0 {
        next[TERMINAL] = 1.0;
        reward -= params[P_CREW_PENALTY] + params[P_BURN_COST] * unburnt(next);
    } else {
        next[FUEL + crew] = 0.0;
    }
    if burning == 0.0 {
        next[TERMINAL] = 1.0;
    }
    next[BURNING] = burning;
    next[IGNITED] = state[IGNITED] + ignitions;
    next[STEP] = state[STEP] + 1.0;
    reward
}

fn observe(state: &[f32], out: &mut [f32]) {
    let crew = at(state[CREW_X] as usize, state[CREW_Y] as usize);
    for row in 0..N {
        let j = N - 1 - row;
        for i in 0..N {
            let c = at(i, j);
            let fuel = state[FUEL + c];
            let pixel = if c == crew {
                [0.2, 0.6, 1.0]
            } else if state[FIRE + c] > 0.0 {
                [1.0, 0.45, 0.05]
            } else if fuel > 0.0 {
                [0.1, 0.25 + 0.6 * fuel, 0.1]
            } else {
                [0.12, 0.1, 0.1]
            };
            let p = row * N + i;
            out[p] = pixel[0];
            out[CELLS + p] = pixel[1];
            out[2 * CELLS + p] = pixel[2];
        }
    }
}

task_params! {
    /// Wildfire spread, wind and reward parameters.
    WildfireParams {
        /// Ignition probability from one burning neighbour at full fuel and no wind.
        spread_rate: f64 = (F64, 0.25, (0.0, 1.0), (0.2, 0.3), Dynamic, "ignition probability from one burning neighbour at full fuel, without wind"),
        /// Relative increase of the ignition probability straight downwind.
        wind_strength: f64 = (F64, 0.6, (0.0, 1.0), (0.4, 0.8), Dynamic, "relative increase of the ignition probability straight downwind"),
        /// Decisions an ignited cell burns for.
        burn_time: u32 = (I64, 4, (1.0, 20.0), (3.0, 5.0), Dynamic, "decisions an ignited cell burns for"),
        /// Cost of each newly ignited cell.
        burn_cost: f64 = (F64, 0.01, (0.0, 0.1), (0.005, 0.02), Dynamic, "cost of each newly ignited cell"),
        /// Penalty for the crew standing in a burning cell.
        crew_penalty: f64 = (F64, 1.0, (0.0, 10.0), (0.5, 2.0), Dynamic, "penalty for the crew standing in a burning cell"),
    }
}

/// Marker type of the wildfire row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wildfire;

device_row!(Wildfire, WildfireEnv, WildfireConfig, WildfireState);

impl DeviceTask for Wildfire {
    type Params = WildfireParams;
    type Actions = DiscreteActions<5>;
    const STATE_DIM: usize = STATE_DIM;
    const ID: &'static str = WILDFIRE_ID;
    const NAME: &'static str = "Wildfire";
    const OBSERVATION_SHAPE: &'static [usize] = &[3, N, N];
    const OBSERVATION_LEN: usize = 3 * CELLS;
    const OBSERVATION_BOUNDS: (f32, f32) = (0.0, 1.0);
    const MAX_EPISODE_STEPS: u64 = 400;
    // Release-build cloud-host scalar timing (one environment, random actions, best of 3 × 2000
    // steps), 2026-11-04; not a reference-host record. Sizes splits only.
    const LANE_STEP_NS: u64 = 9_700;
    // Each of the 1,024 cells is charged `burn_cost` (0.01) at most once per step, as a new
    // ignition or as unburnt fuel on the crew's loss, plus `crew_penalty` (1): -11.24, rounded
    // outward for `f32` sums.
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-11.25), Some(0.0));
    const FRAME_RATE: u32 = 10;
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
        info.insert("burning", InfoValue::I64(state[BURNING] as i64));
        info.insert("ignited", InfoValue::I64(state[IGNITED] as i64));
    }

    fn text(state: &[f32]) -> String {
        format!(
            "Wildfire  step {}  crew ({}, {})  burning {}  ignited {}  wind ({:.2}, {:.2})",
            state[STEP],
            state[CREW_X],
            state[CREW_Y],
            state[BURNING],
            state[IGNITED],
            state[WIND_X],
            state[WIND_Y]
        )
    }

    fn scene_from_observation(_params: &WildfireParams, observation: &[f32]) -> Option<Scene> {
        device_tasks::rgb_scene(observation, N, N)
    }

    fn invalid(state: &[f32]) -> Option<&'static str> {
        if !device_tasks::whole_in(state, CREW_X, N - 1)
            || !device_tasks::whole_in(state, CREW_Y, N - 1)
        {
            return Some("the crew must stand on a grid cell");
        }
        state[FUEL..FUEL + CELLS]
            .iter()
            .any(|fuel| !(0.0..=1.0).contains(fuel))
            .then_some("every cell's fuel must lie in [0, 1]")
    }
}

/// Draw the scene of a Wildfire observation, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    WildfireEnv::scene_from_observation(observation, params)
}
