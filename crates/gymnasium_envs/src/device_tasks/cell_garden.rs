//! Tend a garden of Life-like cells: plant and clear cells with a cursor so that the garden
//! region stays alive while weeds seed themselves around it.
//!
//! A 32 × 32 bounded grid follows the B3/S23 rule (birth on three live neighbours, survival on
//! two or three) once every `tick_every` decisions. On each tick, every dead cell outside the
//! central 12 × 12 garden also comes alive with probability `weed_rate` (one counter hash per
//! cell and tick). The cursor moves one cell per decision or toggles the cell under it
//! (`Discrete(6)`: stay, north, east, south, west, toggle); between ticks the grid holds still.
//!
//! Each tick pays the garden's live fraction minus `weed_penalty` times the live fraction of the
//! two-cell ring around it. The observation is a `[3, 32, 32]` image: live garden cells green,
//! live cells elsewhere orange, the garden's ground dark green, the cursor blue (brighter as the
//! next tick nears).

use gymnasium_core::{Info, InfoValue, Scene};

use super::{DeviceTask, HEADER, STEP, device_row};
use crate::device_tasks;
use crate::task_env::DiscreteActions;
use crate::task_params::task_params;

/// Registration ID of the cell-garden row.
pub const CELL_GARDEN_ID: &str = "rs/fields/cell_garden";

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
/// The garden's corners: cells `[GARDEN_LOW, GARDEN_HIGH)` on both axes.
pub const GARDEN_LOW: usize = 10;
/// Exclusive upper coordinate of the garden on both axes.
pub const GARDEN_HIGH: usize = 22;
/// The ring around the garden whose weeds cost reward: two cells wide.
pub const RING: usize = 2;

/// State slots after the header.
pub const CURSOR_X: usize = HEADER;
/// State slot for the cursor's vertical grid coordinate.
pub const CURSOR_Y: usize = HEADER + 1;
/// Decisions until the next tick (1 means the next decision ticks).
pub const COUNTDOWN: usize = HEADER + 2;
/// Ticks so far.
pub const TICKS: usize = HEADER + 3;
/// The cell grid: 1 alive, 0 dead.
pub const GRID: usize = 8;
/// Width of a cell-garden state row.
pub const STATE_DIM: usize = GRID + CELLS;

pub(crate) const P_TICK_EVERY: usize = 0;
pub(crate) const P_WEED_RATE: usize = 1;
pub(crate) const P_WEED_PENALTY: usize = 2;

pub(crate) const SALT_SPAWN: u32 = 0x6761_7264;
pub(crate) const SALT_WEED: u32 = 0x7765_6564;
/// Live density of the starting soup inside the garden.
pub(crate) const SOUP: f32 = 0.35;
/// Decisions until the first tick.
pub(crate) const FIRST_TICK: f32 = 3.0;

pub(crate) const fn at(i: usize, j: usize) -> usize {
    j * N + i
}

/// Whether `(i, j)` is a garden cell.
#[must_use]
pub const fn in_garden(i: usize, j: usize) -> bool {
    i >= GARDEN_LOW && i < GARDEN_HIGH && j >= GARDEN_LOW && j < GARDEN_HIGH
}

/// Whether `(i, j)` lies in the ring around the garden.
#[must_use]
pub const fn in_ring(i: usize, j: usize) -> bool {
    !in_garden(i, j)
        && i + RING >= GARDEN_LOW
        && i < GARDEN_HIGH + RING
        && j + RING >= GARDEN_LOW
        && j < GARDEN_HIGH + RING
}

fn spawn(key: u32, state: &mut [f32]) {
    device_tasks::start_row(key, state);
    for j in GARDEN_LOW..GARDEN_HIGH {
        for i in GARDEN_LOW..GARDEN_HIGH {
            let c = at(i, j);
            if device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, c as u32)) < SOUP {
                state[GRID + c] = 1.0;
            }
        }
    }
    state[CURSOR_X] = 16.0;
    state[CURSOR_Y] = 16.0;
    state[COUNTDOWN] = FIRST_TICK;
}

/// Live garden cells and live ring cells of the grid at `GRID` in `row`.
fn census(row: &[f32]) -> (f32, f32) {
    let (mut garden, mut ring) = (0.0_f32, 0.0_f32);
    for j in 0..N {
        for i in 0..N {
            if row[GRID + at(i, j)] > 0.5 {
                if in_garden(i, j) {
                    garden += 1.0;
                } else if in_ring(i, j) {
                    ring += 1.0;
                }
            }
        }
    }
    (garden, ring)
}

/// Cells in the ring.
pub(crate) const RING_CELLS: f32 =
    ((GARDEN_HIGH - GARDEN_LOW + 2 * RING) * (GARDEN_HIGH - GARDEN_LOW + 2 * RING)
        - (GARDEN_HIGH - GARDEN_LOW) * (GARDEN_HIGH - GARDEN_LOW)) as f32;
/// Cells in the garden.
pub(crate) const GARDEN_CELLS: f32 =
    ((GARDEN_HIGH - GARDEN_LOW) * (GARDEN_HIGH - GARDEN_LOW)) as f32;

fn advance(params: &[f32], state: &[f32], action: &[f32], next: &mut [f32]) -> f32 {
    let key = device_tasks::key_of(state);
    let mut reward = 0.0;
    let ticking = state[COUNTDOWN] <= 1.0;
    if ticking {
        let tick = state[TICKS] as u32;
        let weed_rate = params[P_WEED_RATE];
        for j in 0..N {
            for i in 0..N {
                let mut live = 0.0_f32;
                for dj in 0..3_usize {
                    for di in 0..3_usize {
                        if di == 1 && dj == 1 {
                            continue;
                        }
                        let (ni, nj) = (i + di, j + dj);
                        if ni >= 1 && nj >= 1 && ni <= N && nj <= N {
                            live += state[GRID + at(ni - 1, nj - 1)];
                        }
                    }
                }
                let c = at(i, j);
                let alive = state[GRID + c] > 0.5;
                let born = live == 3.0 || (alive && live == 2.0);
                // Weeds sprout on cells that were dead; they never rescue a dying cell.
                let weed = !alive
                    && !in_garden(i, j)
                    && device_tasks::unit(device_tasks::hash3(key ^ SALT_WEED, tick, c as u32))
                        < weed_rate;
                next[GRID + c] = if born || weed { 1.0 } else { 0.0 };
            }
        }
        let (garden, ring) = census(next);
        reward = garden / GARDEN_CELLS - params[P_WEED_PENALTY] * ring / RING_CELLS;
        next[TICKS] = state[TICKS] + 1.0;
        next[COUNTDOWN] = device_tasks::row_count(params[P_TICK_EVERY]).max(1) as f32;
    } else {
        next[COUNTDOWN] = state[COUNTDOWN] - 1.0;
    }
    // The action applies after the tick, to the grid the next tick will read.
    let (mut x, mut y) = (state[CURSOR_X] as i32, state[CURSOR_Y] as i32);
    match action[0] as u32 {
        1 => y += 1,
        2 => x += 1,
        3 => y -= 1,
        4 => x -= 1,
        5 => {
            let c = GRID + at(x as usize, y as usize);
            next[c] = 1.0 - next[c];
        }
        _ => {}
    }
    next[CURSOR_X] = x.clamp(0, LAST) as f32;
    next[CURSOR_Y] = y.clamp(0, LAST) as f32;
    next[STEP] = state[STEP] + 1.0;
    reward
}

fn observe(state: &[f32], out: &mut [f32]) {
    let cursor = at(state[CURSOR_X] as usize, state[CURSOR_Y] as usize);
    let glow = 1.0 / state[COUNTDOWN].max(1.0);
    for row in 0..N {
        let j = N - 1 - row;
        for i in 0..N {
            let c = at(i, j);
            let alive = state[GRID + c] > 0.5;
            let mut pixel = match (alive, in_garden(i, j)) {
                (true, true) => [0.3, 1.0, 0.3],
                (true, false) => [0.9, 0.6, 0.2],
                (false, true) => [0.08, 0.18, 0.08],
                (false, false) => [0.05, 0.05, 0.05],
            };
            if c == cursor {
                pixel[2] = 0.4 + 0.6 * glow;
            }
            let p = row * N + i;
            out[p] = pixel[0];
            out[CELLS + p] = pixel[1];
            out[2 * CELLS + p] = pixel[2];
        }
    }
}

task_params! {
    /// Cell-garden rule timing, weed and reward parameters.
    CellGardenParams {
        /// Decisions between automaton ticks.
        tick_every: u32 = (I64, 3, (1.0, 10.0), (2.0, 4.0), Dynamic, "decisions between automaton ticks"),
        /// Probability a dead cell outside the garden sprouts a weed on a tick.
        weed_rate: f64 = (F64, 0.004, (0.0, 0.05), (0.002, 0.008), Dynamic, "probability a dead cell outside the garden sprouts a weed on a tick"),
        /// Weight of the ring's live fraction against the garden's.
        weed_penalty: f64 = (F64, 0.5, (0.0, 2.0), (0.25, 1.0), Dynamic, "weight of the live fraction of the ring around the garden"),
    }
}

/// Marker type of the cell-garden row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellGarden;

device_row!(CellGarden, CellGardenEnv, CellGardenConfig, CellGardenState);

impl DeviceTask for CellGarden {
    type Params = CellGardenParams;
    type Actions = DiscreteActions<6>;
    const STATE_DIM: usize = STATE_DIM;
    const ID: &'static str = CELL_GARDEN_ID;
    const NAME: &'static str = "CellGarden";
    const OBSERVATION_SHAPE: &'static [usize] = &[3, N, N];
    const OBSERVATION_LEN: usize = 3 * CELLS;
    const OBSERVATION_BOUNDS: (f32, f32) = (0.0, 1.0);
    const MAX_EPISODE_STEPS: u64 = 600;
    // Release-build cloud-host scalar timing (one environment, random actions, best of 3 × 2000
    // steps), 2026-11-04; not a reference-host record. Sizes splits only.
    const LANE_STEP_NS: u64 = 4_600;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-2.0), Some(1.0));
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
        let (garden, ring) = census(state);
        info.insert("garden_alive", InfoValue::I64(garden as i64));
        info.insert("ring_alive", InfoValue::I64(ring as i64));
        info.insert("ticks", InfoValue::I64(state[TICKS] as i64));
    }

    fn text(state: &[f32]) -> String {
        let (garden, ring) = census(state);
        format!(
            "CellGarden  step {}  tick {} (next in {})  garden {garden}/144  ring {ring}  cursor ({}, {})",
            state[STEP], state[TICKS], state[COUNTDOWN], state[CURSOR_X], state[CURSOR_Y]
        )
    }

    fn scene_from_observation(_params: &CellGardenParams, observation: &[f32]) -> Option<Scene> {
        device_tasks::rgb_scene(observation, N, N)
    }

    fn invalid(state: &[f32]) -> Option<&'static str> {
        (!device_tasks::whole_in(state, CURSOR_X, N - 1)
            || !device_tasks::whole_in(state, CURSOR_Y, N - 1))
        .then_some("the cursor must be on a grid cell")
    }
}

/// Draw the scene of a CellGarden observation, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    CellGardenEnv::scene_from_observation(observation, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A blinker oscillates with period two and a block is still, under B3/S23.
    #[test]
    fn ticks_follow_the_life_rule() {
        use gymnasium_core::EnvParams;
        let params = CellGardenParams {
            tick_every: 1,
            weed_rate: 0.0,
            ..CellGardenParams::default()
        }
        .to_f32_values();
        let mut state = vec![0.0; STATE_DIM];
        device_tasks::start_row(1, &mut state);
        state[COUNTDOWN] = 1.0;
        state[CURSOR_X] = 0.0;
        state[CURSOR_Y] = 0.0;
        for i in 14..17 {
            state[GRID + at(i, 15)] = 1.0;
        }
        for (i, j) in [(4, 4), (5, 4), (4, 5), (5, 5)] {
            state[GRID + at(i, j)] = 1.0;
        }
        let mut next = state.clone();
        advance(&params, &state, &[0.0], &mut next);
        let live: Vec<(usize, usize)> = (0..N)
            .flat_map(|j| (0..N).map(move |i| (i, j)))
            .filter(|&(i, j)| next[GRID + at(i, j)] > 0.5)
            .collect();
        assert_eq!(
            live,
            vec![(4, 4), (5, 4), (4, 5), (5, 5), (15, 14), (15, 15), (15, 16)]
        );
        let mut again = next.clone();
        advance(&params, &next, &[0.0], &mut again);
        assert_eq!(&again[GRID..], &state[GRID..]);
        // Three of the blinker's cells are in the garden; the block is outside the ring.
        assert_eq!(census(&next), (3.0, 0.0));
    }
}
