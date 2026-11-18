//! The resident hidden-physics lander: the kernel transcription of
//! [`crate::device_tasks::hidden_lander`].

use core::f32::consts::{PI, TAU};

use cubecl::prelude::*;

use crate::device_tasks::hidden_lander::{
    ANGLE, BOX_HALF_WIDTH, CEILING, DT, OUTCOME, P_EFFICIENCY_HIGH, P_EFFICIENCY_LOW, P_FUEL_COST,
    P_GRAVITY_HIGH, P_GRAVITY_LOW, P_MAX_WIND, PAD, PAD_HALF_WIDTH, SALT_HIDDEN, SALT_SPAWN, SPIN,
    STATE_DIM, THRUST, TORQUE, VX, VY, X, Y,
};
use crate::device_tasks::{DeviceTask, HiddenLander, resident};

const WIDTH: usize = STATE_DIM;
const OBS: usize = <HiddenLander as DeviceTask>::OBSERVATION_LEN;
const CAP: u32 = <HiddenLander as DeviceTask>::MAX_EPISODE_STEPS as u32;

#[cube]
fn spawn(key: u32, state: &mut [f32], base: usize) {
    resident::start_row(key, state, base, WIDTH);
    state[base + X] = 16.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 0u32)) - 8.0f32;
    state[base + Y] = 12.0f32;
    state[base + VX] = 2.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 1u32)) - 1.0f32;
    state[base + ANGLE] = 0.4f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 2u32)) - 0.2f32;
    state[base + PAD] = 12.0f32 * resident::unit(resident::hash3(key, SALT_SPAWN, 3u32)) - 6.0f32;
}

#[cube]
#[allow(
    clippy::manual_midpoint,
    reason = "`f32::midpoint` may round through `f64`; host and kernel must share f32 arithmetic"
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
    let key = resident::key_at(state, base);
    let gravity_low = params[p + P_GRAVITY_LOW];
    let gravity = gravity_low
        + (params[p + P_GRAVITY_HIGH] - gravity_low)
            * resident::unit(resident::hash3(key, SALT_HIDDEN, 0u32));
    let max_wind = params[p + P_MAX_WIND];
    let wind = (0.0f32 - max_wind)
        + (max_wind - (0.0f32 - max_wind))
            * resident::unit(resident::hash3(key, SALT_HIDDEN, 1u32));
    let efficiency_low = params[p + P_EFFICIENCY_LOW];
    let efficiency = efficiency_low
        + (params[p + P_EFFICIENCY_HIGH] - efficiency_low)
            * resident::unit(resident::hash3(key, SALT_HIDDEN, 2u32));
    let throttle = (resident::clampf(action[a], -1.0f32, 1.0f32) + 1.0f32) * 0.5f32;
    let torque = resident::clampf(action[a + 1], -1.0f32, 1.0f32);
    let spin = state[base + SPIN] + torque * TORQUE * DT;
    let mut angle = state[base + ANGLE] + spin * DT;
    if angle > PI {
        angle -= TAU;
    } else if angle < -PI {
        angle += TAU;
    }
    let thrust = throttle * THRUST * efficiency;
    let vx = state[base + VX] + ((0.0f32 - angle.sin()) * thrust + wind) * DT;
    let vy = state[base + VY] + (angle.cos() * thrust - gravity) * DT;
    let x = state[base + X] + vx * DT;
    let y = state[base + Y] + vy * DT;
    next[base + X] = x;
    next[base + Y] = y;
    next[base + VX] = vx;
    next[base + VY] = vy;
    next[base + ANGLE] = angle;
    next[base + SPIN] = spin;
    next[base + 3] = state[base + 3] + 1.0f32;
    let mut reward = 0.0f32 - params[p + P_FUEL_COST] * throttle;
    if y <= 0.0f32 {
        let mut soft = 1.0f32;
        if vy.abs() > 1.5f32 {
            soft = 0.0f32;
        }
        if vx.abs() > 0.8f32 {
            soft = 0.0f32;
        }
        if angle.abs() > 0.3f32 {
            soft = 0.0f32;
        }
        if (x - state[base + PAD]).abs() > PAD_HALF_WIDTH {
            soft = 0.0f32;
        }
        let outcome = select(soft > 0.5f32, 1.0f32, -1.0f32);
        next[base + Y] = 0.0f32;
        next[base] = 1.0f32;
        next[base + OUTCOME] = outcome;
        reward += outcome;
    } else {
        let mut out = 0.0f32;
        if x.abs() > BOX_HALF_WIDTH {
            out = 1.0f32;
        }
        if y > CEILING {
            out = 1.0f32;
        }
        if out > 0.5f32 {
            next[base] = 1.0f32;
            next[base + OUTCOME] = -1.0f32;
            reward -= 1.0f32;
        }
    }
    reward
}

#[cube]
fn observe(state: &[f32], base: usize, out: &mut [f32], o: usize) {
    out[o] = resident::clampf(
        (state[base + X] - state[base + PAD]) / BOX_HALF_WIDTH,
        -1.0f32,
        1.0f32,
    );
    out[o + 1] = resident::clampf(state[base + Y] / CEILING * 2.0f32 - 1.0f32, -1.0f32, 1.0f32);
    out[o + 2] = resident::clampf(state[base + VX] / 5.0f32, -1.0f32, 1.0f32);
    out[o + 3] = resident::clampf(state[base + VY] / 5.0f32, -1.0f32, 1.0f32);
    out[o + 4] = state[base + ANGLE].sin();
    out[o + 5] = state[base + ANGLE].cos();
    out[o + 6] = resident::clampf(state[base + SPIN] / 5.0f32, -1.0f32, 1.0f32);
}

super::resident_task!(
    /// The hidden-physics lander, resident on a CubeCL device (see the
    /// [module documentation](super)).
    ResidentHiddenLander,
    WgpuResidentHiddenLander,
    CpuResidentHiddenLander,
    HiddenLander,
    "HiddenLander",
    kernels(
        hidden_lander_step,
        hidden_lander_classify,
        hidden_lander_pack
    ),
    cube(spawn, advance, observe),
    continuous(2, [-1.0, -1.0], [1.0, 1.0])
);
