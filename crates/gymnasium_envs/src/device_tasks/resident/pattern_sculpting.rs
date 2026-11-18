//! The resident pattern-sculpting row: the kernel transcription of
//! [`crate::device_tasks::pattern_sculpting`]. One thread runs one lane's four Gray-Scott
//! substeps, alternating between the state's two field copies.

use cubecl::prelude::*;

use crate::device_tasks::pattern_sculpting::{
    BRUSH_RADIUS, BRUSH_X, BRUSH_Y, CELLS, DIFFUSE_U, DIFFUSE_V, N, P_BRUSH_SPEED, P_DEPOSIT,
    P_FEED, P_KILL, SALT_SPAWN, SCORE, SHAPE, STATE_DIM, SUBSTEPS, U_A, U_B, V_A, V_B,
};
use crate::device_tasks::{DeviceTask, PatternSculpting, resident};

const WIDTH: usize = STATE_DIM;
const OBS: usize = <PatternSculpting as DeviceTask>::OBSERVATION_LEN;
const CAP: u32 = <PatternSculpting as DeviceTask>::MAX_EPISODE_STEPS as u32;

/// The host [`crate::device_tasks::pattern_sculpting::in_target`], as 1 inside.
#[allow(
    clippy::manual_range_contains,
    reason = "a CubeCL kernel cannot build a range"
)]
#[cube]
fn in_target(shape: u32, i: usize, j: usize) -> u32 {
    let x = f32::cast_from(i) - 15.5f32;
    let y = f32::cast_from(j) - 15.5f32;
    let r2 = x * x + y * y;
    let mut inside = 0u32;
    if shape == 0u32 {
        if r2 >= 36.0f32 && r2 <= 100.0f32 {
            inside = 1u32;
        }
    } else if shape == 1u32 {
        if r2 <= 144.0f32 && (x.abs() < 3.0f32 || y.abs() < 3.0f32) {
            inside = 1u32;
        }
    } else if shape == 2u32 {
        if x.abs() <= 12.0f32 && ((y + 6.0f32).abs() < 3.0f32 || (y - 6.0f32).abs() < 3.0f32) {
            inside = 1u32;
        }
    } else if r2 <= 81.0f32 {
        inside = 1u32;
    }
    inside
}

#[cube]
fn score(row: &mut [f32], base: usize) -> f32 {
    let shape = u32::cast_from(row[base + SHAPE]);
    let mut inside = 0.0f32;
    let mut inside_n = 0.0f32;
    let mut outside = 0.0f32;
    let mut outside_n = 0.0f32;
    for j in 0..N {
        for i in 0..N {
            let level = resident::clampf(4.0f32 * row[base + V_A + j * N + i], 0.0f32, 1.0f32);
            if in_target(shape, i, j) == 1u32 {
                inside += level;
                inside_n += 1.0f32;
            } else {
                outside += level;
                outside_n += 1.0f32;
            }
        }
    }
    inside / inside_n - outside / outside_n
}

#[cube]
fn spawn(key: u32, state: &mut [f32], base: usize) {
    resident::start_row(key, state, base, WIDTH);
    let h = resident::hash3(key, SALT_SPAWN, 0u32);
    state[base + SHAPE] = f32::cast_from(h & 3u32);
    state[base + BRUSH_X] = 4.0f32 + f32::cast_from((h >> 2u32) & 15u32);
    state[base + BRUSH_Y] = 4.0f32 + f32::cast_from((h >> 6u32) & 15u32);
    for c in 0..CELLS {
        state[base + U_A + c] = 1.0f32;
        state[base + U_B + c] = 1.0f32;
    }
    state[base + SCORE] = score(state, base);
}

/// One Gray-Scott substep from the fields at `(su, sv)` to those at `(du, dv)` of the row.
#[cube]
fn react(
    row: &mut [f32],
    base: usize,
    su: usize,
    sv: usize,
    du: usize,
    dv: usize,
    feed: f32,
    kill: f32,
) {
    for j in 0..N {
        let down = (j + N - 1) % N;
        let up = (j + 1) % N;
        for i in 0..N {
            let left = (i + N - 1) % N;
            let right = (i + 1) % N;
            let c = j * N + i;
            let u = row[base + su + c];
            let v = row[base + sv + c];
            let lap_u = row[base + su + j * N + left]
                + row[base + su + j * N + right]
                + row[base + su + down * N + i]
                + row[base + su + up * N + i]
                - 4.0f32 * u;
            let lap_v = row[base + sv + j * N + left]
                + row[base + sv + j * N + right]
                + row[base + sv + down * N + i]
                + row[base + sv + up * N + i]
                - 4.0f32 * v;
            let uvv = u * v * v;
            row[base + du + c] = resident::clampf(
                u + DIFFUSE_U * lap_u - uvv + feed * (1.0f32 - u),
                0.0f32,
                1.0f32,
            );
            row[base + dv + c] = resident::clampf(
                v + DIFFUSE_V * lap_v + uvv - (feed + kill) * v,
                0.0f32,
                1.0f32,
            );
        }
    }
}

#[cube]
fn advance(
    params: &[f32],
    p: usize,
    state: &[f32],
    action: &[f32],
    a: usize,
    next: &mut [f32],
    base: usize,
) -> f32 {
    let speed = params[p + P_BRUSH_SPEED];
    let far = f32::cast_from(N) - 1.0f32;
    let brush_x = resident::clampf(
        state[base + BRUSH_X] + resident::clampf(action[a], -1.0f32, 1.0f32) * speed,
        0.0f32,
        far,
    );
    let brush_y = resident::clampf(
        state[base + BRUSH_Y] + resident::clampf(action[a + 1], -1.0f32, 1.0f32) * speed,
        0.0f32,
        far,
    );
    let amount = resident::clampf(action[a + 2], -1.0f32, 1.0f32) * params[p + P_DEPOSIT];
    next[base + BRUSH_X] = brush_x;
    next[base + BRUSH_Y] = brush_y;
    for j in 0..N {
        for i in 0..N {
            let dx = f32::cast_from(i) - brush_x;
            let dy = f32::cast_from(j) - brush_y;
            if dx * dx + dy * dy <= BRUSH_RADIUS * BRUSH_RADIUS {
                let c = j * N + i;
                let old = next[base + V_A + c];
                let v = resident::clampf(old + amount, 0.0f32, 1.0f32);
                let added = v - old;
                next[base + V_A + c] = v;
                if added > 0.0f32 {
                    next[base + U_A + c] =
                        resident::clampf(next[base + U_A + c] - added, 0.0f32, 1.0f32);
                }
            }
        }
    }
    let feed = params[p + P_FEED];
    let kill = params[p + P_KILL];
    for substep in 0..SUBSTEPS {
        if substep % 2 == 0 {
            react(next, base, U_A, V_A, U_B, V_B, feed, kill);
        } else {
            react(next, base, U_B, V_B, U_A, V_A, feed, kill);
        }
    }
    next[base + 3] = state[base + 3] + 1.0f32;
    let now = score(next, base);
    next[base + SCORE] = now;
    now - state[base + SCORE]
}

#[cube]
fn observe(state: &[f32], base: usize, out: &mut [f32], o: usize) {
    let shape = u32::cast_from(state[base + SHAPE]);
    for row in 0..N {
        let j = N - 1 - row;
        for i in 0..N {
            let pixel = o + row * N + i;
            let dx = f32::cast_from(i) - state[base + BRUSH_X];
            let dy = f32::cast_from(j) - state[base + BRUSH_Y];
            out[pixel] = resident::clampf(4.0f32 * state[base + V_A + j * N + i], 0.0f32, 1.0f32);
            out[pixel + CELLS] = select(in_target(shape, i, j) == 1u32, 0.4f32, 0.0f32);
            out[pixel + 2 * CELLS] = select(
                dx * dx + dy * dy <= BRUSH_RADIUS * BRUSH_RADIUS,
                0.8f32,
                0.0f32,
            );
        }
    }
}

super::resident_task!(
    /// The pattern-sculpting row, resident on a CubeCL device (see the
    /// [module documentation](super)).
    ResidentPatternSculpting,
    WgpuResidentPatternSculpting,
    CpuResidentPatternSculpting,
    PatternSculpting,
    "PatternSculpting",
    kernels(
        pattern_sculpting_step,
        pattern_sculpting_classify,
        pattern_sculpting_pack
    ),
    cube(spawn, advance, observe),
    continuous(3, [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
);
