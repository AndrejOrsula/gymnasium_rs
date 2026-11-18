//! The resident shepherd row: the kernel transcription of [`crate::device_tasks::shepherd`].
//! One thread moves one lane's flock: an all-pairs sum per sheep.

use core::f32::consts::TAU;

use cubecl::prelude::*;

use crate::device_tasks::shepherd::{
    DAMPING, DOG_VX, DOG_VY, DOG_X, DOG_Y, FIELD, FLOCK, NEIGHBOUR, P_COHESION, P_DOG_SPEED,
    P_FLEE, P_FLEE_RADIUS, P_JITTER, P_MAX_SPEED, P_PEN_TARGET, P_SEPARATION, PEN_RADIUS, PEN_X,
    PEN_Y, PENNED, PERSONAL, SALT_JITTER, SALT_SPAWN, SHEEP, SHEEP_WIDTH, STATE_DIM, WALL,
};
use crate::device_tasks::{DeviceTask, Shepherd, resident};

const WIDTH: usize = STATE_DIM;
const OBS: usize = <Shepherd as DeviceTask>::OBSERVATION_LEN;
const CAP: u32 = <Shepherd as DeviceTask>::MAX_EPISODE_STEPS as u32;

#[cube]
fn spawn(key: u32, state: &mut [f32], base: usize) {
    resident::start_row(key, state, base, WIDTH);
    let corner = resident::hash3(key, SALT_SPAWN, 0u32) & 3u32;
    state[base + PEN_X] = select((corner & 1u32) == 0u32, 3.0f32, FIELD - 3.0f32);
    state[base + PEN_Y] = select((corner & 2u32) == 0u32, 3.0f32, FIELD - 3.0f32);
    let cx = 7.0f32 + 6.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 1u32));
    let cy = 7.0f32 + 6.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 2u32));
    for s in 0..SHEEP {
        let draw = u32::cast_from(s);
        let angle = resident::unit(resident::hash3(key, SALT_SPAWN, 3u32 + 2u32 * draw)) * TAU;
        let radius =
            3.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 4u32 + 2u32 * draw)).sqrt();
        let at = base + FLOCK + s * SHEEP_WIDTH;
        state[at] = cx + radius * angle.cos();
        state[at + 1] = cy + radius * angle.sin();
    }
    state[base + DOG_X] = FIELD - state[base + PEN_X];
    state[base + DOG_Y] = FIELD - state[base + PEN_Y];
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
    let key = resident::key_at(state, base);
    let step = u32::cast_from(state[base + 3]);
    let dog_speed = params[p + P_DOG_SPEED];
    let dvx = resident::clampf(action[a], -1.0f32, 1.0f32) * dog_speed;
    let dvy = resident::clampf(action[a + 1], -1.0f32, 1.0f32) * dog_speed;
    next[base + DOG_X] = resident::clampf(state[base + DOG_X] + dvx, 0.0f32, FIELD);
    next[base + DOG_Y] = resident::clampf(state[base + DOG_Y] + dvy, 0.0f32, FIELD);
    next[base + DOG_VX] = dvx;
    next[base + DOG_VY] = dvy;
    let flee_radius = params[p + P_FLEE_RADIUS];
    let max_speed = params[p + P_MAX_SPEED];
    let mut newly = 0.0f32;
    for s in 0..SHEEP {
        let at = base + FLOCK + s * SHEEP_WIDTH;
        if state[at + 4] <= 0.5f32 {
            let x = state[at];
            let y = state[at + 1];
            let mut fx = 0.0f32;
            let mut fy = 0.0f32;
            let ax = x - state[base + DOG_X];
            let ay = y - state[base + DOG_Y];
            let dog_distance = (ax * ax + ay * ay).sqrt();
            if dog_distance < flee_radius && dog_distance > 1.0e-4f32 {
                let push =
                    params[p + P_FLEE] * (1.0f32 - dog_distance / flee_radius) / dog_distance;
                fx += ax * push;
                fy += ay * push;
            }
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut count = 0.0f32;
            for o in 0..SHEEP {
                if o != s {
                    let other = base + FLOCK + o * SHEEP_WIDTH;
                    let bx = x - state[other];
                    let by = y - state[other + 1];
                    let d2 = bx * bx + by * by;
                    if d2 < NEIGHBOUR * NEIGHBOUR {
                        sum_x += state[other];
                        sum_y += state[other + 1];
                        count += 1.0f32;
                        if d2 < PERSONAL * PERSONAL && d2 > 1.0e-8f32 {
                            let d = d2.sqrt();
                            let push = params[p + P_SEPARATION] * (PERSONAL - d) / d;
                            fx += bx * push;
                            fy += by * push;
                        }
                    }
                }
            }
            if count > 0.0f32 {
                fx += (sum_x / count - x) * params[p + P_COHESION];
                fy += (sum_y / count - y) * params[p + P_COHESION];
            }
            let jitter = params[p + P_JITTER];
            let draw = 2u32 * u32::cast_from(s);
            fx += (resident::unit(resident::hash3(key ^ SALT_JITTER, step, draw)) * 2.0f32
                - 1.0f32)
                * jitter;
            fy += (resident::unit(resident::hash3(key ^ SALT_JITTER, step, draw + 1u32)) * 2.0f32
                - 1.0f32)
                * jitter;
            let mut vx = state[at + 2] * DAMPING + fx;
            let mut vy = state[at + 3] * DAMPING + fy;
            let speed = (vx * vx + vy * vy).sqrt();
            if speed > max_speed {
                vx *= max_speed / speed;
                vy *= max_speed / speed;
            }
            let mut nx = x + vx;
            let mut ny = y + vy;
            if resident::clampf(nx, WALL, FIELD - WALL) != nx {
                nx = resident::clampf(nx, WALL, FIELD - WALL);
                vx = 0.0f32;
            }
            if resident::clampf(ny, WALL, FIELD - WALL) != ny {
                ny = resident::clampf(ny, WALL, FIELD - WALL);
                vy = 0.0f32;
            }
            let px = nx - state[base + PEN_X];
            let py = ny - state[base + PEN_Y];
            if px * px + py * py <= PEN_RADIUS * PEN_RADIUS {
                next[at + 4] = 1.0f32;
                vx = 0.0f32;
                vy = 0.0f32;
                newly += 1.0f32;
            }
            next[at] = nx;
            next[at + 1] = ny;
            next[at + 2] = vx;
            next[at + 3] = vy;
        }
    }
    let penned = state[base + PENNED] + newly;
    next[base + PENNED] = penned;
    next[base + 3] = state[base + 3] + 1.0f32;
    if penned >= (params[p + P_PEN_TARGET] * f32::cast_from(SHEEP)).ceil() {
        next[base] = 1.0f32;
    }
    newly / f32::cast_from(SHEEP)
}

#[cube]
fn scaled(value: f32) -> f32 {
    resident::clampf(value / FIELD * 2.0f32 - 1.0f32, -1.0f32, 1.0f32)
}

#[cube]
fn observe(state: &[f32], base: usize, out: &mut [f32], o: usize) {
    out[o] = scaled(state[base + DOG_X]);
    out[o + 1] = scaled(state[base + DOG_Y]);
    out[o + 2] = resident::clampf(state[base + DOG_VX], -1.0f32, 1.0f32);
    out[o + 3] = resident::clampf(state[base + DOG_VY], -1.0f32, 1.0f32);
    out[o + 4] = scaled(state[base + PEN_X]);
    out[o + 5] = scaled(state[base + PEN_Y]);
    for s in 0..SHEEP {
        let at = base + FLOCK + s * SHEEP_WIDTH;
        out[o + 6 + 2 * s] = scaled(state[at]);
        out[o + 7 + 2 * s] = scaled(state[at + 1]);
    }
    out[o + 6 + 2 * SHEEP] = state[base + PENNED] / f32::cast_from(SHEEP);
}

super::resident_task!(
    /// The shepherd row, resident on a CubeCL device (see the [module documentation](super)).
    ResidentShepherd,
    WgpuResidentShepherd,
    CpuResidentShepherd,
    Shepherd,
    "Shepherd",
    kernels(shepherd_step, shepherd_classify, shepherd_pack),
    cube(spawn, advance, observe),
    continuous(2, [-1.0, -1.0], [1.0, 1.0])
);
