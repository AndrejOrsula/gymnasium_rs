//! The resident fluid-herding row: the kernel transcription of
//! [`crate::device_tasks::fluid_herding`]. One thread steps one lane's whole grid: advection,
//! the Gauss-Seidel projection and the tracers.

use core::f32::consts::TAU;

use cubecl::prelude::*;

use crate::device_tasks::fluid_herding::{
    CELLS, CLOUD, DIVERGENCE, FRACTION, JET_SIGMA, JET_X, JET_Y, N, P_DAMPING, P_ITERATIONS,
    P_JET_SPEED, P_PUSH, P_SUCCESS, PRESSURE, SALT_SPAWN, STATE_DIM, TARGET_RADIUS, TARGET_X,
    TARGET_Y, TRACERS, U, V,
};
use crate::device_tasks::{DeviceTask, FluidHerding, resident};

const WIDTH: usize = STATE_DIM;
const OBS: usize = <FluidHerding as DeviceTask>::OBSERVATION_LEN;
const CAP: u32 = <FluidHerding as DeviceTask>::MAX_EPISODE_STEPS as u32;

/// The host `sample`: bilinear, clamped to the interior cell centres, of the field at `off`.
#[cube]
fn sample(row: &[f32], off: usize, x: f32, y: f32) -> f32 {
    let cx = resident::clampf(x, 0.5f32, f32::cast_from(N) - 1.5f32);
    let cy = resident::clampf(y, 0.5f32, f32::cast_from(N) - 1.5f32);
    let i0 = u32::cast_from(cx.floor());
    let j0 = u32::cast_from(cy.floor());
    let i = usize::cast_from(i0);
    let j = usize::cast_from(j0);
    let fx = cx - f32::cast_from(i0);
    let fy = cy - f32::cast_from(j0);
    let c00 = row[off + j * N + i];
    let c10 = row[off + j * N + i + 1];
    let c01 = row[off + (j + 1) * N + i];
    let c11 = row[off + (j + 1) * N + i + 1];
    let a = c00 + (c10 - c00) * fx;
    let b = c01 + (c11 - c01) * fx;
    a + (b - a) * fy
}

/// `sample` of the row being written (CubeCL does not reborrow `&mut` as `&`).
#[cube]
fn sample_next(row: &mut [f32], off: usize, x: f32, y: f32) -> f32 {
    let cx = resident::clampf(x, 0.5f32, f32::cast_from(N) - 1.5f32);
    let cy = resident::clampf(y, 0.5f32, f32::cast_from(N) - 1.5f32);
    let i0 = u32::cast_from(cx.floor());
    let j0 = u32::cast_from(cy.floor());
    let i = usize::cast_from(i0);
    let j = usize::cast_from(j0);
    let fx = cx - f32::cast_from(i0);
    let fy = cy - f32::cast_from(j0);
    let c00 = row[off + j * N + i];
    let c10 = row[off + j * N + i + 1];
    let c01 = row[off + (j + 1) * N + i];
    let c11 = row[off + (j + 1) * N + i + 1];
    let a = c00 + (c10 - c00) * fx;
    let b = c01 + (c11 - c01) * fx;
    a + (b - a) * fy
}

#[cube]
fn footprint(jet_x: f32, jet_y: f32, i: usize, j: usize) -> f32 {
    let dx = f32::cast_from(i) - jet_x;
    let dy = f32::cast_from(j) - jet_y;
    (0.0f32 - (dx * dx + dy * dy) / (2.0f32 * JET_SIGMA * JET_SIGMA)).exp()
}

/// The pressure at `(i, j)`, or `centre` for a wall cell (zero-gradient walls).
#[cube]
fn pressure(row: &mut [f32], base: usize, i: usize, j: usize, centre: f32) -> f32 {
    let mut value = centre;
    if i > 0 && j > 0 && i < N - 1 && j < N - 1 {
        value = row[base + PRESSURE + j * N + i];
    }
    value
}

#[cube]
fn target_fraction(row: &mut [f32], base: usize) -> f32 {
    let mut inside = 0.0f32;
    for t in 0..TRACERS {
        let dx = row[base + CLOUD + 2 * t] - row[base + TARGET_X];
        let dy = row[base + CLOUD + 2 * t + 1] - row[base + TARGET_Y];
        if dx * dx + dy * dy <= TARGET_RADIUS * TARGET_RADIUS {
            inside += 1.0f32;
        }
    }
    inside / f32::cast_from(TRACERS)
}

#[cube]
fn spawn(key: u32, state: &mut [f32], base: usize) {
    resident::start_row(key, state, base, WIDTH);
    let blob_x = 8.0f32 + 16.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 0u32));
    let blob_y = 8.0f32 + 16.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 1u32));
    let far_x = select(blob_x < 16.0f32, 23.0f32, 8.0f32);
    let far_y = select(blob_y < 16.0f32, 23.0f32, 8.0f32);
    state[base + TARGET_X] =
        far_x + 6.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 2u32)) - 3.0f32;
    state[base + TARGET_Y] =
        far_y + 6.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 3u32)) - 3.0f32;
    state[base + JET_X] = 4.0f32 + 24.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 4u32));
    state[base + JET_Y] = 4.0f32 + 24.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 5u32));
    for t in 0..TRACERS {
        let draw = u32::cast_from(t);
        let angle = resident::unit(resident::hash3(key, SALT_SPAWN, 6u32 + 2u32 * draw)) * TAU;
        let radius =
            2.5f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 7u32 + 2u32 * draw)).sqrt();
        state[base + CLOUD + 2 * t] = blob_x + radius * angle.cos();
        state[base + CLOUD + 2 * t + 1] = blob_y + radius * angle.sin();
    }
    state[base + FRACTION] = target_fraction(state, base);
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
    let jet_speed = params[p + P_JET_SPEED];
    let push = params[p + P_PUSH];
    let keep = 1.0f32 - params[p + P_DAMPING];
    let iterations = u32::cast_from(resident::clampf(params[p + P_ITERATIONS], 0.0f32, 1.0e6f32));
    let edge = f32::cast_from(N) - 2.5f32;
    let jet_x = resident::clampf(
        state[base + JET_X] + resident::clampf(action[a], -1.0f32, 1.0f32) * jet_speed,
        1.5f32,
        edge,
    );
    let jet_y = resident::clampf(
        state[base + JET_Y] + resident::clampf(action[a + 1], -1.0f32, 1.0f32) * jet_speed,
        1.5f32,
        edge,
    );
    let force_x = resident::clampf(action[a + 2], -1.0f32, 1.0f32) * push;
    let force_y = resident::clampf(action[a + 3], -1.0f32, 1.0f32) * push;
    next[base + JET_X] = jet_x;
    next[base + JET_Y] = jet_y;
    for j in 0..N {
        for i in 0..N {
            let c = j * N + i;
            let mut wall = false;
            if i == 0 || j == 0 {
                wall = true;
            }
            if i == N - 1 || j == N - 1 {
                wall = true;
            }
            if wall {
                next[base + U + c] = 0.0f32;
                next[base + V + c] = 0.0f32;
            } else {
                let x = f32::cast_from(i) - state[base + U + c];
                let y = f32::cast_from(j) - state[base + V + c];
                let weight = footprint(jet_x, jet_y, i, j);
                next[base + U + c] = (sample(state, base + U, x, y) + force_x * weight) * keep;
                next[base + V + c] = (sample(state, base + V, x, y) + force_y * weight) * keep;
            }
        }
    }
    for j in 1..N - 1 {
        for i in 1..N - 1 {
            next[base + DIVERGENCE + j * N + i] = 0.5f32
                * (next[base + U + j * N + i + 1] - next[base + U + j * N + i - 1]
                    + next[base + V + (j + 1) * N + i]
                    - next[base + V + (j - 1) * N + i]);
        }
    }
    for _ in 0..iterations {
        for j in 1..N - 1 {
            for i in 1..N - 1 {
                let centre = next[base + PRESSURE + j * N + i];
                let sum = pressure(next, base, i - 1, j, centre)
                    + pressure(next, base, i + 1, j, centre)
                    + pressure(next, base, i, j - 1, centre)
                    + pressure(next, base, i, j + 1, centre);
                next[base + PRESSURE + j * N + i] =
                    (sum - next[base + DIVERGENCE + j * N + i]) * 0.25f32;
            }
        }
    }
    let mut mean = 0.0f32;
    for j in 1..N - 1 {
        for i in 1..N - 1 {
            mean += next[base + PRESSURE + j * N + i];
        }
    }
    mean /= f32::cast_from((N - 2) * (N - 2));
    for j in 1..N - 1 {
        for i in 1..N - 1 {
            next[base + PRESSURE + j * N + i] -= mean;
        }
    }
    for j in 1..N - 1 {
        for i in 1..N - 1 {
            let centre = next[base + PRESSURE + j * N + i];
            let px =
                pressure(next, base, i + 1, j, centre) - pressure(next, base, i - 1, j, centre);
            let py =
                pressure(next, base, i, j + 1, centre) - pressure(next, base, i, j - 1, centre);
            next[base + U + j * N + i] -= 0.5f32 * px;
            next[base + V + j * N + i] -= 0.5f32 * py;
        }
    }
    let far = f32::cast_from(N) - 1.5f32;
    for t in 0..TRACERS {
        let x = state[base + CLOUD + 2 * t];
        let y = state[base + CLOUD + 2 * t + 1];
        let u = sample_next(next, base + U, x, y);
        let v = sample_next(next, base + V, x, y);
        next[base + CLOUD + 2 * t] = resident::clampf(x + u, 1.0f32, far);
        next[base + CLOUD + 2 * t + 1] = resident::clampf(y + v, 1.0f32, far);
    }
    next[base + 3] = state[base + 3] + 1.0f32;
    let fraction = target_fraction(next, base);
    next[base + FRACTION] = fraction;
    let mut reward = fraction - state[base + FRACTION];
    if fraction >= params[p + P_SUCCESS] {
        next[base] = 1.0f32;
        reward += 1.0f32;
    }
    reward
}

#[cube]
fn observe(state: &[f32], base: usize, out: &mut [f32], o: usize) {
    for row in 0..N {
        let j = N - 1 - row;
        for i in 0..N {
            let pixel = row * N + i;
            out[o + pixel] = 0.0f32;
            let dx = f32::cast_from(i) - state[base + TARGET_X];
            let dy = f32::cast_from(j) - state[base + TARGET_Y];
            out[o + CELLS + pixel] = select(
                dx * dx + dy * dy <= TARGET_RADIUS * TARGET_RADIUS,
                0.5f32,
                0.0f32,
            );
            out[o + 2 * CELLS + pixel] = resident::clampf(
                footprint(state[base + JET_X], state[base + JET_Y], i, j),
                0.0f32,
                1.0f32,
            );
        }
    }
    for t in 0..TRACERS {
        let i = usize::cast_from(u32::cast_from(
            (state[base + CLOUD + 2 * t] + 0.5f32).floor(),
        ));
        let j = usize::cast_from(u32::cast_from(
            (state[base + CLOUD + 2 * t + 1] + 0.5f32).floor(),
        ));
        out[o + (N - 1 - j) * N + i] = 1.0f32;
    }
}

super::resident_task!(
    /// The fluid-herding row, resident on a CubeCL device (see the
    /// [module documentation](super)).
    ResidentFluidHerding,
    WgpuResidentFluidHerding,
    CpuResidentFluidHerding,
    FluidHerding,
    "FluidHerding",
    kernels(
        fluid_herding_step,
        fluid_herding_classify,
        fluid_herding_pack
    ),
    cube(spawn, advance, observe),
    continuous(4, [-1.0, -1.0, -1.0, -1.0], [1.0, 1.0, 1.0, 1.0])
);
