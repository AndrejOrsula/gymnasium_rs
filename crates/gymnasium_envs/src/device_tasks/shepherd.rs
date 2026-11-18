//! Drive a flock of 48 sheep into a pen with one dog.
//!
//! The field is a 20 × 20 square with a pen (a disc of radius 2.5) in one corner. Each sheep
//! flees the dog within `flee_radius` (strength falling linearly with distance), keeps a little
//! apart from sheep within 0.8, drifts towards the centroid of the sheep within 4, wanders by a
//! hashed jitter, and is damped and speed-limited; walls stop it. All sheep read the previous
//! positions (a Jacobi update), so the step is an all-pairs sum per sheep. A sheep that enters
//! the pen stays there.
//!
//! The action is `Box([2], -1, 1)`, the dog's velocity as a fraction of `dog_speed`. Each newly
//! penned sheep pays `1/48`; penning `pen_target` of the flock terminates. The observation (103
//! values in `[-1, 1]`) is the dog's position and velocity, the pen's centre, every sheep's
//! position and the penned fraction.

use std::f32::consts::TAU;

use gymnasium_core::{Info, InfoValue, Primitive, Scene};

use super::{DeviceTask, HEADER, STEP, TERMINAL, device_row};
use crate::device_tasks;
use crate::task_env::ContinuousActions;
use crate::task_params::task_params;

/// Registration ID of the shepherd row.
pub const SHEPHERD_ID: &str = "rs/swarm/shepherd";

/// Sheep in the flock.
pub const SHEEP: usize = 48;
/// Side of the square field.
pub const FIELD: f32 = 20.0;
/// Radius of the pen.
pub const PEN_RADIUS: f32 = 2.5;
/// Values per sheep: position, velocity and the penned flag.
pub const SHEEP_WIDTH: usize = 5;

/// State slots after the header.
pub const DOG_X: usize = HEADER;
/// State slot for the dog's vertical position.
pub const DOG_Y: usize = HEADER + 1;
/// State slot for the dog's horizontal velocity.
pub const DOG_VX: usize = HEADER + 2;
/// State slot for the dog's vertical velocity.
pub const DOG_VY: usize = HEADER + 3;
/// State slot for the pen's horizontal coordinate.
pub const PEN_X: usize = HEADER + 4;
/// State slot for the pen's vertical coordinate.
pub const PEN_Y: usize = HEADER + 5;
/// Penned sheep.
pub const PENNED: usize = HEADER + 6;
/// The flock: `SHEEP_WIDTH` values per sheep.
pub const FLOCK: usize = 12;
/// Width of a shepherd state row.
pub const STATE_DIM: usize = FLOCK + SHEEP * SHEEP_WIDTH;

pub(crate) const P_DOG_SPEED: usize = 0;
pub(crate) const P_FLEE_RADIUS: usize = 1;
pub(crate) const P_FLEE: usize = 2;
pub(crate) const P_COHESION: usize = 3;
pub(crate) const P_SEPARATION: usize = 4;
pub(crate) const P_JITTER: usize = 5;
pub(crate) const P_MAX_SPEED: usize = 6;
pub(crate) const P_PEN_TARGET: usize = 7;

pub(crate) const SALT_SPAWN: u32 = 0x7368_6570;
pub(crate) const SALT_JITTER: u32 = 0x6a69_7474;
pub(crate) const DAMPING: f32 = 0.8;
pub(crate) const NEIGHBOUR: f32 = 4.0;
pub(crate) const PERSONAL: f32 = 0.8;
pub(crate) const WALL: f32 = 0.2;

fn spawn(key: u32, state: &mut [f32]) {
    device_tasks::start_row(key, state);
    let corner = device_tasks::hash3(key, SALT_SPAWN, 0) & 3;
    let near = |bit: u32| if corner & bit == 0 { 3.0 } else { FIELD - 3.0 };
    state[PEN_X] = near(1);
    state[PEN_Y] = near(2);
    // The flock gathers mid-field; the dog starts in the corner diagonally opposite the pen.
    let cx = 7.0 + 6.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 1));
    let cy = 7.0 + 6.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 2));
    for s in 0..SHEEP {
        let angle =
            device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 3 + 2 * s as u32)) * TAU;
        let radius =
            3.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 4 + 2 * s as u32)).sqrt();
        let base = FLOCK + s * SHEEP_WIDTH;
        state[base] = cx + radius * angle.cos();
        state[base + 1] = cy + radius * angle.sin();
    }
    state[DOG_X] = FIELD - state[PEN_X];
    state[DOG_Y] = FIELD - state[PEN_Y];
}

fn advance(params: &[f32], state: &[f32], action: &[f32], next: &mut [f32]) -> f32 {
    let key = device_tasks::key_of(state);
    let step = state[STEP] as u32;
    let dog_speed = params[P_DOG_SPEED];
    let dvx = device_tasks::clamp(action[0], -1.0, 1.0) * dog_speed;
    let dvy = device_tasks::clamp(action[1], -1.0, 1.0) * dog_speed;
    let dog_x = device_tasks::clamp(state[DOG_X] + dvx, 0.0, FIELD);
    let dog_y = device_tasks::clamp(state[DOG_Y] + dvy, 0.0, FIELD);
    next[DOG_X] = dog_x;
    next[DOG_Y] = dog_y;
    next[DOG_VX] = dvx;
    next[DOG_VY] = dvy;
    let flee_radius = params[P_FLEE_RADIUS];
    let max_speed = params[P_MAX_SPEED];
    let mut newly = 0.0_f32;
    for s in 0..SHEEP {
        let base = FLOCK + s * SHEEP_WIDTH;
        if state[base + 4] > 0.5 {
            continue;
        }
        let (x, y) = (state[base], state[base + 1]);
        let (mut fx, mut fy) = (0.0_f32, 0.0_f32);
        // Flee the dog (from where it was when the step began).
        let ax = x - state[DOG_X];
        let ay = y - state[DOG_Y];
        let dog_distance = (ax * ax + ay * ay).sqrt();
        if dog_distance < flee_radius && dog_distance > 1.0e-4 {
            let push = params[P_FLEE] * (1.0 - dog_distance / flee_radius) / dog_distance;
            fx += ax * push;
            fy += ay * push;
        }
        let (mut sum_x, mut sum_y, mut count) = (0.0_f32, 0.0_f32, 0.0_f32);
        for o in 0..SHEEP {
            if o == s {
                continue;
            }
            let other = FLOCK + o * SHEEP_WIDTH;
            let bx = x - state[other];
            let by = y - state[other + 1];
            let d2 = bx * bx + by * by;
            if d2 < NEIGHBOUR * NEIGHBOUR {
                sum_x += state[other];
                sum_y += state[other + 1];
                count += 1.0;
                if d2 < PERSONAL * PERSONAL && d2 > 1.0e-8 {
                    let d = d2.sqrt();
                    let push = params[P_SEPARATION] * (PERSONAL - d) / d;
                    fx += bx * push;
                    fy += by * push;
                }
            }
        }
        if count > 0.0 {
            fx += (sum_x / count - x) * params[P_COHESION];
            fy += (sum_y / count - y) * params[P_COHESION];
        }
        let jitter = params[P_JITTER];
        fx += (device_tasks::unit(device_tasks::hash3(key ^ SALT_JITTER, step, 2 * s as u32))
            * 2.0
            - 1.0)
            * jitter;
        fy += (device_tasks::unit(device_tasks::hash3(
            key ^ SALT_JITTER,
            step,
            2 * s as u32 + 1,
        )) * 2.0
            - 1.0)
            * jitter;
        let mut vx = state[base + 2] * DAMPING + fx;
        let mut vy = state[base + 3] * DAMPING + fy;
        let speed = (vx * vx + vy * vy).sqrt();
        if speed > max_speed {
            vx *= max_speed / speed;
            vy *= max_speed / speed;
        }
        let mut nx = x + vx;
        let mut ny = y + vy;
        if !(WALL..=FIELD - WALL).contains(&nx) {
            nx = device_tasks::clamp(nx, WALL, FIELD - WALL);
            vx = 0.0;
        }
        if !(WALL..=FIELD - WALL).contains(&ny) {
            ny = device_tasks::clamp(ny, WALL, FIELD - WALL);
            vy = 0.0;
        }
        let px = nx - state[PEN_X];
        let py = ny - state[PEN_Y];
        if px * px + py * py <= PEN_RADIUS * PEN_RADIUS {
            next[base + 4] = 1.0;
            vx = 0.0;
            vy = 0.0;
            newly += 1.0;
        }
        next[base] = nx;
        next[base + 1] = ny;
        next[base + 2] = vx;
        next[base + 3] = vy;
    }
    let penned = state[PENNED] + newly;
    next[PENNED] = penned;
    next[STEP] = state[STEP] + 1.0;
    if penned >= (params[P_PEN_TARGET] * SHEEP as f32).ceil() {
        next[TERMINAL] = 1.0;
    }
    newly / SHEEP as f32
}

/// A field coordinate in `[-1, 1]`.
fn scaled(value: f32) -> f32 {
    device_tasks::clamp(value / FIELD * 2.0 - 1.0, -1.0, 1.0)
}

fn observe(state: &[f32], out: &mut [f32]) {
    out[0] = scaled(state[DOG_X]);
    out[1] = scaled(state[DOG_Y]);
    out[2] = device_tasks::clamp(state[DOG_VX], -1.0, 1.0);
    out[3] = device_tasks::clamp(state[DOG_VY], -1.0, 1.0);
    out[4] = scaled(state[PEN_X]);
    out[5] = scaled(state[PEN_Y]);
    for s in 0..SHEEP {
        let base = FLOCK + s * SHEEP_WIDTH;
        out[6 + 2 * s] = scaled(state[base]);
        out[7 + 2 * s] = scaled(state[base + 1]);
    }
    out[6 + 2 * SHEEP] = state[PENNED] / SHEEP as f32;
}

task_params! {
    /// Shepherd dog, flock and goal parameters.
    ShepherdParams {
        /// Distance the dog covers per decision at full command.
        dog_speed: f64 = (F64, 0.5, (0.1, 1.5), (0.4, 0.6), Dynamic, "distance the dog covers per decision at full command"),
        /// Distance within which sheep flee the dog.
        flee_radius: f64 = (F64, 5.0, (1.0, 10.0), (4.0, 6.0), Dynamic, "distance within which sheep flee the dog"),
        /// Peak acceleration of a fleeing sheep.
        flee_strength: f64 = (F64, 0.12, (0.0, 0.5), (0.1, 0.15), Dynamic, "peak acceleration of a fleeing sheep, per decision"),
        /// Pull towards the local centroid.
        cohesion: f64 = (F64, 0.01, (0.0, 0.1), (0.005, 0.02), Dynamic, "pull towards the centroid of the sheep within 4"),
        /// Push away from sheep that are too close.
        separation: f64 = (F64, 0.05, (0.0, 0.3), (0.03, 0.08), Dynamic, "push away from sheep closer than 0.8"),
        /// Peak random acceleration per axis.
        jitter: f64 = (F64, 0.02, (0.0, 0.2), (0.01, 0.03), Dynamic, "peak random acceleration per axis, per decision"),
        /// Largest sheep speed per decision.
        max_speed: f64 = (F64, 0.4, (0.05, 1.0), (0.3, 0.5), Dynamic, "largest sheep speed per decision"),
        /// Fraction of the flock whose penning ends the episode.
        pen_target: f64 = (F64, 0.9, (0.1, 1.0), (0.8, 0.95), Dynamic, "fraction of the flock whose penning ends the episode"),
    }
}

/// Marker type of the shepherd row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shepherd;

device_row!(Shepherd, ShepherdEnv, ShepherdConfig, ShepherdState);

impl DeviceTask for Shepherd {
    type Params = ShepherdParams;
    type Actions = ContinuousActions<2>;
    const STATE_DIM: usize = STATE_DIM;
    const ID: &'static str = SHEPHERD_ID;
    const NAME: &'static str = "Shepherd";
    const OBSERVATION_SHAPE: &'static [usize] = &[7 + 2 * SHEEP];
    const OBSERVATION_LEN: usize = 7 + 2 * SHEEP;
    const OBSERVATION_BOUNDS: (f32, f32) = (-1.0, 1.0);
    const MAX_EPISODE_STEPS: u64 = 600;
    // Release-build cloud-host scalar timing (one environment, random actions, best of 3 × 2000
    // steps), 2026-11-04; not a reference-host record. Sizes splits only.
    const LANE_STEP_NS: u64 = 6_200;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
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
        info.insert("penned", InfoValue::I64(state[PENNED] as i64));
    }

    fn text(state: &[f32]) -> String {
        format!(
            "Shepherd  step {}  dog ({:.1}, {:.1})  penned {}/{SHEEP}  pen ({}, {})",
            state[STEP], state[DOG_X], state[DOG_Y], state[PENNED], state[PEN_X], state[PEN_Y]
        )
    }

    fn scene_from_observation(_params: &ShepherdParams, observation: &[f32]) -> Option<Scene> {
        let mut primitives = vec![Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 2.0,
            height: 2.0,
            color: [70, 120, 60, 255],
        }];
        primitives.push(Primitive::Circle {
            x: observation[4],
            y: observation[5],
            radius: PEN_RADIUS / FIELD * 2.0,
            color: [150, 110, 70, 255],
        });
        for s in 0..SHEEP {
            primitives.push(Primitive::Circle {
                x: observation[6 + 2 * s],
                y: observation[7 + 2 * s],
                radius: 0.025,
                color: [240, 240, 230, 255],
            });
        }
        primitives.push(Primitive::Circle {
            x: observation[0],
            y: observation[1],
            radius: 0.035,
            color: [40, 30, 30, 255],
        });
        Some(Scene {
            primitives,
            aspect_ratio: 1.0,
        })
    }
}

/// Draw the scene of a Shepherd observation, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    ShepherdEnv::scene_from_observation(observation, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sheep near the dog move away from it; a distant idle dog leaves the flock calm.
    #[test]
    fn sheep_flee_a_close_dog() {
        use gymnasium_core::EnvParams;
        let params = ShepherdParams {
            jitter: 0.0,
            cohesion: 0.0,
            separation: 0.0,
            ..ShepherdParams::default()
        }
        .to_f32_values();
        let mut state = vec![0.0; STATE_DIM];
        device_tasks::start_row(1, &mut state);
        state[PEN_X] = 3.0;
        state[PEN_Y] = 3.0;
        state[DOG_X] = 10.0;
        state[DOG_Y] = 10.0;
        state[FLOCK] = 12.0;
        state[FLOCK + 1] = 10.0;
        for s in 1..SHEEP {
            state[FLOCK + s * SHEEP_WIDTH] = 18.0;
            state[FLOCK + s * SHEEP_WIDTH + 1] = 18.0 - 0.01 * s as f32;
        }
        let mut next = state.clone();
        advance(&params, &state, &[0.0, 0.0], &mut next);
        let expected = 0.12 * (1.0 - 2.0 / 5.0);
        assert!(
            (next[FLOCK] - (12.0 + expected)).abs() < 1e-6,
            "{}",
            next[FLOCK]
        );
        assert_eq!(next[FLOCK + 1], 10.0);
        assert_eq!(next[FLOCK + SHEEP_WIDTH], 18.0);
    }
}
