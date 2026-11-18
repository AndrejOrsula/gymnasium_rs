//! The resident cell-garden row: the kernel transcription of
//! [`crate::device_tasks::cell_garden`]. One thread ticks one lane's automaton.

use cubecl::prelude::*;

use crate::device_tasks::cell_garden::{
    CELLS, COUNTDOWN, CURSOR_X, CURSOR_Y, FIRST_TICK, GARDEN_CELLS, GARDEN_HIGH, GARDEN_LOW, GRID,
    N, P_TICK_EVERY, P_WEED_PENALTY, P_WEED_RATE, RING, RING_CELLS, SALT_SPAWN, SALT_WEED, SOUP,
    STATE_DIM, TICKS,
};
use crate::device_tasks::{CellGarden, DeviceTask, resident};

const WIDTH: usize = STATE_DIM;
const OBS: usize = <CellGarden as DeviceTask>::OBSERVATION_LEN;
const CAP: u32 = <CellGarden as DeviceTask>::MAX_EPISODE_STEPS as u32;

#[allow(
    clippy::manual_range_contains,
    reason = "a CubeCL kernel cannot build a range"
)]
#[cube]
fn in_garden(i: usize, j: usize) -> bool {
    let mut inside = false;
    if i >= GARDEN_LOW && i < GARDEN_HIGH && j >= GARDEN_LOW && j < GARDEN_HIGH {
        inside = true;
    }
    inside
}

#[cube]
fn in_ring(i: usize, j: usize) -> bool {
    let mut inside = false;
    if !in_garden(i, j)
        && i + RING >= GARDEN_LOW
        && i < GARDEN_HIGH + RING
        && j + RING >= GARDEN_LOW
        && j < GARDEN_HIGH + RING
    {
        inside = true;
    }
    inside
}

#[cube]
fn spawn(key: u32, state: &mut [f32], base: usize) {
    resident::start_row(key, state, base, WIDTH);
    for j in GARDEN_LOW..GARDEN_HIGH {
        for i in GARDEN_LOW..GARDEN_HIGH {
            let c = j * N + i;
            if resident::unit(resident::hash3(key, SALT_SPAWN, u32::cast_from(c))) < SOUP {
                state[base + GRID + c] = 1.0f32;
            }
        }
    }
    state[base + CURSOR_X] = 16.0f32;
    state[base + CURSOR_Y] = 16.0f32;
    state[base + COUNTDOWN] = FIRST_TICK;
}

#[cube]
fn advance(
    params: &[f32],
    p: usize,
    state: &[f32],
    choice: u32,
    next: &mut [f32],
    base: usize,
) -> f32 {
    let key = resident::key_at(state, base);
    let mut reward = 0.0f32;
    if state[base + COUNTDOWN] <= 1.0f32 {
        let tick = u32::cast_from(state[base + TICKS]);
        let weed_rate = params[p + P_WEED_RATE];
        let mut garden = 0.0f32;
        let mut ring = 0.0f32;
        for j in 0..N {
            for i in 0..N {
                let mut live = 0.0f32;
                for dj in 0..3usize {
                    for di in 0..3usize {
                        let centre = di == 1 && dj == 1;
                        if !centre {
                            let ni = i + di;
                            let nj = j + dj;
                            if ni >= 1 && nj >= 1 && ni <= N && nj <= N {
                                live += state[base + GRID + (nj - 1) * N + ni - 1];
                            }
                        }
                    }
                }
                let c = j * N + i;
                let alive = state[base + GRID + c] > 0.5f32;
                let born = live == 3.0f32 || (alive && live == 2.0f32);
                let mut weed = false;
                if !alive && !in_garden(i, j) {
                    weed =
                        resident::unit(resident::hash3(key ^ SALT_WEED, tick, u32::cast_from(c)))
                            < weed_rate;
                }
                let now = select(born || weed, 1.0f32, 0.0f32);
                next[base + GRID + c] = now;
                if now > 0.5f32 {
                    if in_garden(i, j) {
                        garden += 1.0f32;
                    } else if in_ring(i, j) {
                        ring += 1.0f32;
                    }
                }
            }
        }
        reward = garden / GARDEN_CELLS - params[p + P_WEED_PENALTY] * ring / RING_CELLS;
        next[base + TICKS] = state[base + TICKS] + 1.0f32;
        let every = u32::cast_from(params[p + P_TICK_EVERY]);
        next[base + COUNTDOWN] = f32::cast_from(select(every < 1u32, 1u32, every));
    } else {
        next[base + COUNTDOWN] = state[base + COUNTDOWN] - 1.0f32;
    }
    let mut x = i32::cast_from(state[base + CURSOR_X]);
    let mut y = i32::cast_from(state[base + CURSOR_Y]);
    if choice == 1u32 {
        y += 1;
    } else if choice == 2u32 {
        x += 1;
    } else if choice == 3u32 {
        y -= 1;
    } else if choice == 4u32 {
        x -= 1;
    } else if choice == 5u32 {
        let c = base + GRID + usize::cast_from(y) * N + usize::cast_from(x);
        next[c] = 1.0f32 - next[c];
    }
    let top = i32::cast_from(N) - 1;
    next[base + CURSOR_X] = f32::cast_from(select(x < 0, 0i32, select(x > top, top, x)));
    next[base + CURSOR_Y] = f32::cast_from(select(y < 0, 0i32, select(y > top, top, y)));
    next[base + 3] = state[base + 3] + 1.0f32;
    reward
}

#[cube]
fn observe(state: &[f32], base: usize, out: &mut [f32], o: usize) {
    let cursor = usize::cast_from(u32::cast_from(state[base + CURSOR_Y])) * N
        + usize::cast_from(u32::cast_from(state[base + CURSOR_X]));
    let countdown = state[base + COUNTDOWN];
    let glow = 1.0f32 / select(countdown > 1.0f32, countdown, 1.0f32);
    for row in 0..N {
        let j = N - 1 - row;
        for i in 0..N {
            let c = j * N + i;
            let alive = state[base + GRID + c] > 0.5f32;
            let garden = in_garden(i, j);
            let mut r = 0.05f32;
            let mut g = 0.05f32;
            let mut b = 0.05f32;
            if alive {
                if garden {
                    r = 0.3f32;
                    g = 1.0f32;
                    b = 0.3f32;
                } else {
                    r = 0.9f32;
                    g = 0.6f32;
                    b = 0.2f32;
                }
            } else if garden {
                r = 0.08f32;
                g = 0.18f32;
                b = 0.08f32;
            }
            if c == cursor {
                b = 0.4f32 + 0.6f32 * glow;
            }
            let pixel = o + row * N + i;
            out[pixel] = r;
            out[pixel + CELLS] = g;
            out[pixel + 2 * CELLS] = b;
        }
    }
}

super::resident_task!(
    /// The cell-garden row, resident on a CubeCL device (see the [module documentation](super)).
    ResidentCellGarden,
    WgpuResidentCellGarden,
    CpuResidentCellGarden,
    CellGarden,
    "CellGarden",
    kernels(cell_garden_step, cell_garden_classify, cell_garden_pack),
    cube(spawn, advance, observe),
    discrete(3, N, N, 6)
);
