//! The resident wildfire row: the kernel transcription of [`crate::device_tasks::wildfire`].
//! One thread spreads one lane's fire over its whole grid, with one hashed draw per cell.

use core::f32::consts::TAU;

use cubecl::prelude::*;

use crate::device_tasks::wildfire::{
    BURNING, CELLS, CREW_X, CREW_Y, FIRE, FUEL, IGNITED, N, P_BURN_COST, P_BURN_TIME,
    P_CREW_PENALTY, P_SPREAD, P_WIND, SALT_SPAWN, SALT_SPREAD, START_BURN, STATE_DIM, WIND_X,
    WIND_Y,
};
use crate::device_tasks::{DeviceTask, Wildfire, resident};

const WIDTH: usize = STATE_DIM;
const OBS: usize = <Wildfire as DeviceTask>::OBSERVATION_LEN;
const CAP: u32 = <Wildfire as DeviceTask>::MAX_EPISODE_STEPS as u32;

#[cube]
fn spawn(key: u32, state: &mut [f32], base: usize) {
    resident::start_row(key, state, base, WIDTH);
    for c in 0..CELLS {
        let draw = resident::unit(resident::hash3(key, SALT_SPAWN, u32::cast_from(c)));
        state[base + FUEL + c] = select(draw < 0.08f32, 0.0f32, 0.4f32 + 0.6f32 * draw);
    }
    let cells = u32::cast_from(CELLS);
    let h = resident::hash3(key, SALT_SPAWN, cells);
    let crew_i = 4u32 + (h & 7u32);
    let crew_j = 4u32 + ((h >> 3u32) & 7u32);
    state[base + CREW_X] = f32::cast_from(crew_i);
    state[base + CREW_Y] = f32::cast_from(crew_j);
    state[base + FUEL + usize::cast_from(crew_j) * N + usize::cast_from(crew_i)] = 0.0f32;
    for index in 0..2u32 {
        let g = resident::hash3(key, SALT_SPAWN, cells + 1u32 + index);
        let c = usize::cast_from(20u32 + ((g >> 3u32) & 7u32)) * N
            + usize::cast_from(20u32 + (g & 7u32));
        state[base + FUEL + c] = 1.0f32;
        state[base + FIRE + c] = START_BURN;
    }
    let angle = resident::unit(resident::hash3(key, SALT_SPAWN, cells + 3u32)) * TAU;
    state[base + WIND_X] = angle.cos();
    state[base + WIND_Y] = angle.sin();
    let mut burning = 0.0f32;
    for c in 0..CELLS {
        if state[base + FIRE + c] > 0.0f32 {
            burning += 1.0f32;
        }
    }
    state[base + BURNING] = burning;
    state[base + IGNITED] = burning;
}

/// The factor `1 - p_n` the burning neighbour at `(i + di, j + dj)` leaves, or 1 when it is off
/// the grid or not burning.
#[cube]
fn spared_by(
    state: &[f32],
    base: usize,
    i: usize,
    j: usize,
    di: i32,
    dj: i32,
    weight: f32,
    chance_scale: f32,
    wind: f32,
) -> f32 {
    let ni = i32::cast_from(i) + di;
    let nj = i32::cast_from(j) + dj;
    let mut factor = 1.0f32;
    if ni >= 0 && nj >= 0 && ni < i32::cast_from(N) && nj < i32::cast_from(N) {
        let n = usize::cast_from(nj) * N + usize::cast_from(ni);
        if state[base + FIRE + n] > 0.0f32 {
            let norm = select(weight < 1.0f32, 0.707_106_77f32, 1.0f32);
            let along = ((0.0f32 - f32::cast_from(di)) * state[base + WIND_X]
                - f32::cast_from(dj) * state[base + WIND_Y])
                * norm;
            let chance = resident::clampf(
                chance_scale * weight * (1.0f32 + wind * along),
                0.0f32,
                1.0f32,
            );
            factor = 1.0f32 - chance;
        }
    }
    factor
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
    let step = u32::cast_from(state[base + 3]);
    let spread = params[p + P_SPREAD];
    let wind = params[p + P_WIND];
    let burn_time = f32::cast_from(u32::cast_from(resident::clampf(
        params[p + P_BURN_TIME],
        0.0f32,
        1.0e6f32,
    )));
    let mut crew_i = i32::cast_from(state[base + CREW_X]);
    let mut crew_j = i32::cast_from(state[base + CREW_Y]);
    if choice == 1u32 {
        crew_j += 1;
    } else if choice == 2u32 {
        crew_i += 1;
    } else if choice == 3u32 {
        crew_j -= 1;
    } else if choice == 4u32 {
        crew_i -= 1;
    }
    let top = i32::cast_from(N) - 1;
    crew_i = select(crew_i < 0, 0i32, select(crew_i > top, top, crew_i));
    crew_j = select(crew_j < 0, 0i32, select(crew_j > top, top, crew_j));
    next[base + CREW_X] = f32::cast_from(crew_i);
    next[base + CREW_Y] = f32::cast_from(crew_j);
    let mut ignitions = 0.0f32;
    let mut burning = 0.0f32;
    for j in 0..N {
        for i in 0..N {
            let c = j * N + i;
            let fire = state[base + FIRE + c];
            let fuel = state[base + FUEL + c];
            if fire > 0.0f32 {
                let left = fire - 1.0f32;
                next[base + FIRE + c] = left;
                if left > 0.0f32 {
                    burning += 1.0f32;
                } else {
                    next[base + FUEL + c] = 0.0f32;
                }
            } else if fuel > 0.0f32 {
                let scale = spread * fuel;
                let mut spared = 1.0f32;
                spared *= spared_by(state, base, i, j, -1i32, 0i32, 1.0f32, scale, wind);
                spared *= spared_by(state, base, i, j, 1i32, 0i32, 1.0f32, scale, wind);
                spared *= spared_by(state, base, i, j, 0i32, -1i32, 1.0f32, scale, wind);
                spared *= spared_by(state, base, i, j, 0i32, 1i32, 1.0f32, scale, wind);
                spared *= spared_by(state, base, i, j, -1i32, -1i32, 0.7f32, scale, wind);
                spared *= spared_by(state, base, i, j, 1i32, -1i32, 0.7f32, scale, wind);
                spared *= spared_by(state, base, i, j, -1i32, 1i32, 0.7f32, scale, wind);
                spared *= spared_by(state, base, i, j, 1i32, 1i32, 0.7f32, scale, wind);
                if resident::unit(resident::hash3(key ^ SALT_SPREAD, step, u32::cast_from(c)))
                    < 1.0f32 - spared
                {
                    next[base + FIRE + c] = burn_time;
                    ignitions += 1.0f32;
                    burning += 1.0f32;
                }
            }
        }
    }
    let crew = usize::cast_from(crew_j) * N + usize::cast_from(crew_i);
    let mut reward = 0.0f32 - params[p + P_BURN_COST] * ignitions;
    if next[base + FIRE + crew] > 0.0f32 {
        next[base] = 1.0f32;
        let mut unburnt = 0.0f32;
        for c in 0..CELLS {
            if next[base + FUEL + c] > 0.0f32 && next[base + FIRE + c] <= 0.0f32 {
                unburnt += 1.0f32;
            }
        }
        reward -= params[p + P_CREW_PENALTY] + params[p + P_BURN_COST] * unburnt;
    } else {
        next[base + FUEL + crew] = 0.0f32;
    }
    if burning == 0.0f32 {
        next[base] = 1.0f32;
    }
    next[base + BURNING] = burning;
    next[base + IGNITED] = state[base + IGNITED] + ignitions;
    next[base + 3] = state[base + 3] + 1.0f32;
    reward
}

#[cube]
fn observe(state: &[f32], base: usize, out: &mut [f32], o: usize) {
    let crew = usize::cast_from(u32::cast_from(state[base + CREW_Y])) * N
        + usize::cast_from(u32::cast_from(state[base + CREW_X]));
    for row in 0..N {
        let j = N - 1 - row;
        for i in 0..N {
            let c = j * N + i;
            let fuel = state[base + FUEL + c];
            let mut r = 0.12f32;
            let mut g = 0.1f32;
            let mut b = 0.1f32;
            if c == crew {
                r = 0.2f32;
                g = 0.6f32;
                b = 1.0f32;
            } else if state[base + FIRE + c] > 0.0f32 {
                r = 1.0f32;
                g = 0.45f32;
                b = 0.05f32;
            } else if fuel > 0.0f32 {
                r = 0.1f32;
                g = 0.25f32 + 0.6f32 * fuel;
                b = 0.1f32;
            }
            let pixel = o + row * N + i;
            out[pixel] = r;
            out[pixel + CELLS] = g;
            out[pixel + 2 * CELLS] = b;
        }
    }
}

super::resident_task!(
    /// The wildfire row, resident on a CubeCL device (see the [module documentation](super)).
    ResidentWildfire,
    WgpuResidentWildfire,
    CpuResidentWildfire,
    Wildfire,
    "Wildfire",
    kernels(wildfire_step, wildfire_classify, wildfire_pack),
    cube(spawn, advance, observe),
    discrete(3, N, N, 5)
);
