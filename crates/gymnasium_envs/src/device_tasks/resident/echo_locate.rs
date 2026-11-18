//! The resident echo-location row: the kernel transcription of
//! [`crate::device_tasks::echo_locate`]. One thread runs one lane's four leapfrog substeps.

use core::f32::consts::TAU;

use cubecl::prelude::*;

use crate::device_tasks::echo_locate::{
    COOLDOWN, HISTORY, MIC_OFFSET, N, P_A, P_ABSORB, P_B, P_COOLDOWN, P_FIND_RADIUS, P_PING,
    P_PROBE_SPEED, P_STEP_COST, P_WAVE_SPEED, PHASE, PROBE_X, PROBE_Y, READINGS, REFLECTOR_RADIUS,
    REFLECTOR_X, REFLECTOR_Y, SALT_SPAWN, SPONGE, START_DISTANCE, STATE_DIM, SUBSTEPS,
};
use crate::device_tasks::{DeviceTask, EchoLocate, resident};

const WIDTH: usize = STATE_DIM;
const OBS: usize = <EchoLocate as DeviceTask>::OBSERVATION_LEN;
const CAP: u32 = <EchoLocate as DeviceTask>::MAX_EPISODE_STEPS as u32;

#[cube]
fn inside(x: f32, y: f32, rx: f32, ry: f32) -> bool {
    let dx = x - rx;
    let dy = y - ry;
    dx * dx + dy * dy <= REFLECTOR_RADIUS * REFLECTOR_RADIUS
}

/// The host `sample`: bilinear, clamped to the grid, of the pressure copy at `off`.
#[cube]
fn sample(row: &mut [f32], off: usize, x: f32, y: f32) -> f32 {
    let cx = resident::clampf(x, 0.0f32, f32::cast_from(N) - 1.001f32);
    let cy = resident::clampf(y, 0.0f32, f32::cast_from(N) - 1.001f32);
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
fn spawn(key: u32, state: &mut [f32], base: usize) {
    resident::start_row(key, state, base, WIDTH);
    let rx = 7.0f32 + 18.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 0u32));
    let ry = 7.0f32 + 18.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 1u32));
    state[base + REFLECTOR_X] = rx;
    state[base + REFLECTOR_Y] = ry;
    let angle = resident::unit(resident::hash3(key, SALT_SPAWN, 2u32)) * TAU;
    state[base + PROBE_X] = start_offset(rx, angle.cos());
    state[base + PROBE_Y] = start_offset(ry, angle.sin());
}

/// The host `start_offset`.
#[cube]
fn start_offset(centre: f32, along: f32) -> f32 {
    let far = f32::cast_from(N) - 3.0f32;
    let ahead = centre + START_DISTANCE * along;
    select(
        ahead >= 2.0f32 && ahead <= far,
        ahead,
        centre - START_DISTANCE * along,
    )
}

#[cube]
#[allow(
    clippy::manual_midpoint,
    reason = "a Gaussian exponent, not a midpoint; it mirrors the host arithmetic"
)]
fn advance(
    params: &[f32],
    p: usize,
    state: &[f32],
    action: &[f32],
    a: usize,
    next: &mut [f32],
    base: usize,
) -> f32 {
    let speed = params[p + P_PROBE_SPEED];
    let edge = f32::cast_from(N) - 3.0f32;
    let rx = state[base + REFLECTOR_X];
    let ry = state[base + REFLECTOR_Y];
    let mut x = resident::clampf(
        state[base + PROBE_X] + resident::clampf(action[a], -1.0f32, 1.0f32) * speed,
        2.0f32,
        edge,
    );
    let mut y = resident::clampf(
        state[base + PROBE_Y] + resident::clampf(action[a + 1], -1.0f32, 1.0f32) * speed,
        2.0f32,
        edge,
    );
    if inside(x, y, rx, ry) {
        x = state[base + PROBE_X];
        y = state[base + PROBE_Y];
    }
    next[base + PROBE_X] = x;
    next[base + PROBE_Y] = y;
    let mut phase = state[base + PHASE];
    let mut cooldown = resident::clampf(state[base + COOLDOWN] - 1.0f32, 0.0f32, 1.0e6f32);
    if action[a + 2] > 0.0f32 && state[base + COOLDOWN] <= 0.0f32 {
        let current = select(phase < 0.5f32, P_A, P_B);
        let amplitude = params[p + P_PING];
        for j in 0..N {
            for i in 0..N {
                if !inside(f32::cast_from(i), f32::cast_from(j), rx, ry) {
                    let dx = f32::cast_from(i) - x;
                    let dy = f32::cast_from(j) - y;
                    next[base + current + j * N + i] +=
                        amplitude * (0.0f32 - (dx * dx + dy * dy) * 0.5f32).exp();
                }
            }
        }
        cooldown = f32::cast_from(u32::cast_from(resident::clampf(
            params[p + P_COOLDOWN],
            0.0f32,
            1.0e6f32,
        )));
    }
    next[base + COOLDOWN] = cooldown;
    let c2 = params[p + P_WAVE_SPEED] * params[p + P_WAVE_SPEED];
    let absorb = params[p + P_ABSORB];
    for _ in 0..SUBSTEPS {
        let current = select(phase < 0.5f32, P_A, P_B);
        let older = select(phase < 0.5f32, P_B, P_A);
        for j in 0..N {
            for i in 0..N {
                let c = j * N + i;
                let target = base + older + c;
                if inside(f32::cast_from(i), f32::cast_from(j), rx, ry) {
                    next[target] = 0.0f32;
                } else {
                    let row = base + current;
                    let centre = next[row + c];
                    let mut left = 0.0f32;
                    let mut right = 0.0f32;
                    let mut down = 0.0f32;
                    let mut up = 0.0f32;
                    if i > 0 {
                        left = next[row + c - 1];
                    }
                    if i + 1 < N {
                        right = next[row + c + 1];
                    }
                    if j > 0 {
                        down = next[row + c - N];
                    }
                    if j + 1 < N {
                        up = next[row + c + N];
                    }
                    let mut edge_distance = i;
                    if j < edge_distance {
                        edge_distance = j;
                    }
                    if N - 1 - i < edge_distance {
                        edge_distance = N - 1 - i;
                    }
                    if N - 1 - j < edge_distance {
                        edge_distance = N - 1 - j;
                    }
                    let depth = resident::clampf(
                        (SPONGE - f32::cast_from(edge_distance)) / SPONGE,
                        0.0f32,
                        1.0f32,
                    );
                    let sponge = 1.0f32 - absorb * depth;
                    let lap = left + right + down + up - 4.0f32 * centre;
                    next[target] = (2.0f32 * centre - next[target] + c2 * lap) * sponge;
                }
            }
        }
        phase = 1.0f32 - phase;
    }
    next[base + PHASE] = phase;
    let current = select(phase < 0.5f32, P_A, P_B);
    for m in 0..4usize {
        let mic = base + READINGS + m * HISTORY;
        for back in 0..HISTORY - 1 {
            let k = HISTORY - 1 - back;
            next[mic + k] = state[mic + k - 1];
        }
        // East, north, west, south of the probe.
        let ox = select(
            m == 0,
            MIC_OFFSET,
            select(m == 2, 0.0f32 - MIC_OFFSET, 0.0f32),
        );
        let oy = select(
            m == 1,
            MIC_OFFSET,
            select(m == 3, 0.0f32 - MIC_OFFSET, 0.0f32),
        );
        next[mic] = sample(next, base + current, x + ox, y + oy);
    }
    next[base + 3] = state[base + 3] + 1.0f32;
    let dx = x - rx;
    let dy = y - ry;
    let radius = params[p + P_FIND_RADIUS];
    let mut reward = 0.0f32 - params[p + P_STEP_COST];
    if dx * dx + dy * dy <= radius * radius {
        next[base] = 1.0f32;
        reward += 1.0f32;
    }
    reward
}

#[cube]
fn observe(state: &[f32], base: usize, out: &mut [f32], o: usize) {
    let span = f32::cast_from(N) - 1.0f32;
    out[o] = state[base + PROBE_X] / span * 2.0f32 - 1.0f32;
    out[o + 1] = state[base + PROBE_Y] / span * 2.0f32 - 1.0f32;
    out[o + 2] = select(state[base + COOLDOWN] <= 0.0f32, 1.0f32, 0.0f32);
    for k in 0..4 * HISTORY {
        out[o + 3 + k] = resident::clampf(4.0f32 * state[base + READINGS + k], -1.0f32, 1.0f32);
    }
}

super::resident_task!(
    /// The echo-location row, resident on a CubeCL device (see the
    /// [module documentation](super)).
    ResidentEchoLocate,
    WgpuResidentEchoLocate,
    CpuResidentEchoLocate,
    EchoLocate,
    "EchoLocate",
    kernels(echo_locate_step, echo_locate_classify, echo_locate_pack),
    cube(spawn, advance, observe),
    continuous(3, [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
);
