//! Land a craft whose gravity, wind and engine efficiency are redrawn, unobserved, every episode:
//! a meta-learning task that rewards identifying the dynamics from the craft's response.
//!
//! The craft is a planar rigid body (`x`, `y`, `vx`, `vy`, tilt `θ`, spin `ω`) stepped by
//! semi-implicit Euler at `dt = 0.05`. The action is `Box([2], -1, 1)`: the main engine's
//! throttle (`(a₀ + 1) / 2` of full thrust) and a torque command. Per episode, three hidden
//! factors are drawn from the key: gravity in `[gravity_low, gravity_high]`, a steady horizontal
//! wind acceleration in `[-max_wind, max_wind]` and an engine efficiency in
//! `[efficiency_low, efficiency_high]`; they are derived from the key at every step rather than
//! stored, so the state carries no trace of them. The landing pad's centre is drawn too and is
//! observed.
//!
//! Touching the ground (`y ≤ 0`) within the pad's half-width at under 1.5 vertical and 0.8
//! horizontal speed and under 0.3 rad tilt pays `+1`; any other touchdown, or leaving the
//! `|x| ≤ 15`, `y ≤ 20` box, pays `-1`. Both terminate. Throttle costs `fuel_cost` per step.
//! The observation (7 values in `[-1, 1]`) is the offset from the pad, the height, the velocity,
//! `sin θ`, `cos θ` and the spin, each scaled.

use std::f32::consts::{PI, TAU};

use gymnasium_core::{Info, InfoValue, Primitive, Scene};

use super::{DeviceTask, HEADER, STEP, TERMINAL, device_row};
use crate::device_tasks;
use crate::task_env::ContinuousActions;
use crate::task_params::task_params;

/// Registration ID of the hidden-physics lander.
pub const HIDDEN_LANDER_ID: &str = "rs/physics/lander";

/// Integration step, in seconds.
pub const DT: f32 = 0.05;
/// Half-width of the landing pad.
pub const PAD_HALF_WIDTH: f32 = 1.5;
/// Thrust acceleration of the main engine at full throttle and unit efficiency.
pub const THRUST: f32 = 6.0;
/// Angular acceleration at full torque command.
pub const TORQUE: f32 = 3.0;
/// Horizontal extent and ceiling of the flight box.
pub const BOX_HALF_WIDTH: f32 = 15.0;
/// Maximum height of the flight box, in meters.
pub const CEILING: f32 = 20.0;

/// State slots after the header.
pub const X: usize = HEADER;
/// State slot for the craft's height.
pub const Y: usize = HEADER + 1;
/// State slot for the craft's horizontal velocity.
pub const VX: usize = HEADER + 2;
/// State slot for the craft's vertical velocity.
pub const VY: usize = HEADER + 3;
/// State slot for the craft's tilt angle in radians.
pub const ANGLE: usize = HEADER + 4;
/// State slot for the craft's angular velocity.
pub const SPIN: usize = HEADER + 5;
/// State slot for the landing pad's horizontal coordinate.
pub const PAD: usize = HEADER + 6;
/// 1 after a soft landing, -1 after a crash, else 0.
pub const OUTCOME: usize = HEADER + 7;
/// Width of a lander state row.
pub const STATE_DIM: usize = HEADER + 8;

pub(crate) const P_GRAVITY_LOW: usize = 0;
pub(crate) const P_GRAVITY_HIGH: usize = 1;
pub(crate) const P_MAX_WIND: usize = 2;
pub(crate) const P_EFFICIENCY_LOW: usize = 3;
pub(crate) const P_EFFICIENCY_HIGH: usize = 4;
pub(crate) const P_FUEL_COST: usize = 5;

pub(crate) const SALT_SPAWN: u32 = 0x6c61_6e64;
pub(crate) const SALT_HIDDEN: u32 = 0x6869_6464;

/// The unobserved physical factors drawn once per lander episode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HiddenFactors {
    /// Downward gravitational acceleration.
    pub gravity: f32,
    /// Horizontal wind acceleration.
    pub wind: f32,
    /// Multiplier applied to commanded thrust.
    pub efficiency: f32,
}

/// The episode's hidden gravity, wind and efficiency under the parameter row `params`.
#[must_use]
pub fn hidden(key: u32, params: &[f32]) -> HiddenFactors {
    let between = |draw: u32, low: f32, high: f32| {
        low + (high - low) * device_tasks::unit(device_tasks::hash3(key, SALT_HIDDEN, draw))
    };
    let gravity = between(0, params[P_GRAVITY_LOW], params[P_GRAVITY_HIGH]);
    let wind = between(1, -params[P_MAX_WIND], params[P_MAX_WIND]);
    let efficiency = between(2, params[P_EFFICIENCY_LOW], params[P_EFFICIENCY_HIGH]);
    HiddenFactors {
        gravity,
        wind,
        efficiency,
    }
}

fn spawn(key: u32, state: &mut [f32]) {
    device_tasks::start_row(key, state);
    state[X] = 16.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 0)) - 8.0;
    state[Y] = 12.0;
    state[VX] = 2.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 1)) - 1.0;
    state[ANGLE] = 0.4 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 2)) - 0.2;
    state[PAD] = 12.0 * device_tasks::unit(device_tasks::hash3(key, SALT_SPAWN, 3)) - 6.0;
}

#[allow(
    clippy::manual_midpoint,
    reason = "`f32::midpoint` may round through `f64`; host and kernel must share f32 arithmetic"
)]
fn advance(params: &[f32], state: &[f32], action: &[f32], next: &mut [f32]) -> f32 {
    let HiddenFactors {
        gravity,
        wind,
        efficiency,
    } = hidden(device_tasks::key_of(state), params);
    let throttle = (device_tasks::clamp(action[0], -1.0, 1.0) + 1.0) * 0.5;
    let torque = device_tasks::clamp(action[1], -1.0, 1.0);
    let spin = state[SPIN] + torque * TORQUE * DT;
    // Wrapped to `(-π, π]`, so a craft that spun a full turn and lands upright is upright.
    let mut angle = state[ANGLE] + spin * DT;
    if angle > PI {
        angle -= TAU;
    } else if angle < -PI {
        angle += TAU;
    }
    let thrust = throttle * THRUST * efficiency;
    let vx = state[VX] + (-angle.sin() * thrust + wind) * DT;
    let vy = state[VY] + (angle.cos() * thrust - gravity) * DT;
    let x = state[X] + vx * DT;
    let y = state[Y] + vy * DT;
    next[X] = x;
    next[Y] = y;
    next[VX] = vx;
    next[VY] = vy;
    next[ANGLE] = angle;
    next[SPIN] = spin;
    next[STEP] = state[STEP] + 1.0;
    let mut reward = -params[P_FUEL_COST] * throttle;
    if y <= 0.0 {
        let soft = vy.abs() <= 1.5
            && vx.abs() <= 0.8
            && angle.abs() <= 0.3
            && (x - state[PAD]).abs() <= PAD_HALF_WIDTH;
        next[Y] = 0.0;
        next[TERMINAL] = 1.0;
        next[OUTCOME] = if soft { 1.0 } else { -1.0 };
        reward += next[OUTCOME];
    } else if x.abs() > BOX_HALF_WIDTH || y > CEILING {
        next[TERMINAL] = 1.0;
        next[OUTCOME] = -1.0;
        reward -= 1.0;
    }
    reward
}

fn observe(state: &[f32], out: &mut [f32]) {
    out[0] = device_tasks::clamp((state[X] - state[PAD]) / BOX_HALF_WIDTH, -1.0, 1.0);
    out[1] = device_tasks::clamp(state[Y] / CEILING * 2.0 - 1.0, -1.0, 1.0);
    out[2] = device_tasks::clamp(state[VX] / 5.0, -1.0, 1.0);
    out[3] = device_tasks::clamp(state[VY] / 5.0, -1.0, 1.0);
    out[4] = state[ANGLE].sin();
    out[5] = state[ANGLE].cos();
    out[6] = device_tasks::clamp(state[SPIN] / 5.0, -1.0, 1.0);
}

task_params! {
    /// Hidden-lander hidden-factor ranges and fuel cost.
    HiddenLanderParams {
        /// Lowest gravity an episode draws.
        gravity_low: f64 = (F64, 1.0, (0.2, 10.0), (0.8, 1.2), Dynamic, "lowest gravity an episode draws"),
        /// Highest gravity an episode draws.
        gravity_high: f64 = (F64, 3.0, (0.2, 10.0), (2.5, 3.5), Dynamic, "highest gravity an episode draws"),
        /// Largest steady wind acceleration an episode draws.
        max_wind: f64 = (F64, 0.5, (0.0, 3.0), (0.3, 0.7), Dynamic, "largest steady horizontal wind acceleration an episode draws"),
        /// Lowest engine efficiency an episode draws.
        efficiency_low: f64 = (F64, 0.6, (0.1, 2.0), (0.5, 0.7), Dynamic, "lowest engine efficiency an episode draws"),
        /// Highest engine efficiency an episode draws.
        efficiency_high: f64 = (F64, 1.2, (0.1, 2.0), (1.1, 1.3), Dynamic, "highest engine efficiency an episode draws"),
        /// Cost per step of full throttle.
        fuel_cost: f64 = (F64, 0.003, (0.0, 0.05), (0.001, 0.005), Dynamic, "cost per step of full throttle"),
    }
}

/// Marker type of the hidden-physics lander.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HiddenLander;

device_row!(
    HiddenLander,
    HiddenLanderEnv,
    HiddenLanderConfig,
    HiddenLanderState
);

impl DeviceTask for HiddenLander {
    type Params = HiddenLanderParams;
    type Actions = ContinuousActions<2>;
    const STATE_DIM: usize = STATE_DIM;
    const ID: &'static str = HIDDEN_LANDER_ID;
    const NAME: &'static str = "HiddenLander";
    const OBSERVATION_SHAPE: &'static [usize] = &[7];
    const OBSERVATION_LEN: usize = 7;
    const OBSERVATION_BOUNDS: (f32, f32) = (-1.0, 1.0);
    const MAX_EPISODE_STEPS: u64 = 500;
    // Release-build cloud-host scalar timing (one environment, random actions, best of 3 × 2000
    // steps), 2026-11-04; not a reference-host record. Sizes splits only.
    const LANE_STEP_NS: u64 = 300;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-1.1), Some(1.0));
    const FRAME_RATE: u32 = 20;
    const RENDER_SIZE: (usize, usize) = (600, 400);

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
        info.insert("outcome", InfoValue::I64(state[OUTCOME] as i64));
    }

    fn invalid(state: &[f32]) -> Option<&'static str> {
        // The step wraps the tilt by one turn, on the host and in the kernel alike.
        (state[ANGLE].abs() + state[SPIN].abs() * DT > PI + TAU)
            .then_some("one step must be able to wrap the tilt into (-pi, pi]")
    }

    fn text(state: &[f32]) -> String {
        format!(
            "HiddenLander  step {}  at ({:.2}, {:.2}) moving ({:.2}, {:.2})  tilt {:.2}  pad {:.2}  (key {})",
            state[STEP],
            state[X],
            state[Y],
            state[VX],
            state[VY],
            state[ANGLE],
            state[PAD],
            device_tasks::key_of(state)
        )
    }

    fn scene_from_observation(_params: &HiddenLanderParams, observation: &[f32]) -> Option<Scene> {
        // The pad sits at the centre; the frame spans the box's width either side of it.
        let aspect = 1.5;
        let x = observation[0];
        let y = observation[1] * 0.9 - 0.05;
        let ground = -0.95;
        let (s, c) = (observation[4], observation[5]);
        let corner = |dx: f32, dy: f32| (x + (dx * c - dy * s) / aspect, y + dx * s + dy * c);
        let body = vec![
            corner(-0.05, -0.04),
            corner(0.05, -0.04),
            corner(0.03, 0.05),
            corner(-0.03, 0.05),
        ];
        Some(Scene {
            primitives: vec![
                Primitive::Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 2.0,
                    height: 2.0,
                    color: [10, 12, 30, 255],
                },
                Primitive::Rect {
                    x: 0.0,
                    y: (ground - 1.0) / 2.0,
                    width: 2.0,
                    height: 1.0 + ground,
                    color: [90, 80, 70, 255],
                },
                Primitive::Rect {
                    x: 0.0,
                    y: ground,
                    width: PAD_HALF_WIDTH / BOX_HALF_WIDTH * 2.0,
                    height: 0.02,
                    color: [240, 200, 60, 255],
                },
                Primitive::Polygon {
                    points: body,
                    color: [220, 225, 235, 255],
                },
            ],
            aspect_ratio: aspect,
        })
    }
}

/// Draw the scene of a HiddenLander observation, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    HiddenLanderEnv::scene_from_observation(observation, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_factors_stay_in_their_ranges_and_vary_by_key() {
        use gymnasium_core::EnvParams;
        let params = HiddenLanderParams::default().to_f32_values();
        let draws: Vec<_> = (0..200).map(|key| hidden(key, &params)).collect();
        for HiddenFactors {
            gravity,
            wind,
            efficiency,
        } in &draws
        {
            assert!((1.0..=3.0).contains(gravity));
            assert!((-0.5..=0.5).contains(wind));
            assert!((0.6..=1.2).contains(efficiency));
        }
        let lightest = draws.iter().map(|d| d.gravity).fold(f32::MAX, f32::min);
        let heaviest = draws.iter().map(|d| d.gravity).fold(f32::MIN, f32::max);
        assert!(lightest < 1.2 && heaviest > 2.8);
    }

    /// With the engine off, the craft falls by the episode's hidden gravity.
    #[test]
    fn free_fall_follows_the_hidden_gravity() {
        use gymnasium_core::EnvParams;
        let params = HiddenLanderParams::default().to_f32_values();
        let mut state = vec![0.0; STATE_DIM];
        spawn(77, &mut state);
        let HiddenFactors { gravity, wind, .. } = hidden(77, &params);
        let mut next = state.clone();
        advance(&params, &state, &[-1.0, 0.0], &mut next);
        assert!((next[VY] + gravity * DT).abs() < 1e-6);
        assert!((next[VX] - (state[VX] + wind * DT)).abs() < 1e-6);
    }

    /// A craft that spun a full turn and touches down upright lands: the tilt wraps.
    #[test]
    fn an_upright_touchdown_after_a_full_turn_is_soft() {
        use gymnasium_core::EnvParams;
        let params = HiddenLanderParams::default().to_f32_values();
        let mut state = vec![0.0; STATE_DIM];
        spawn(5, &mut state);
        state[X] = state[PAD];
        state[Y] = 0.01;
        state[VX] = 0.0;
        state[VY] = -0.5;
        state[ANGLE] = 6.25;
        state[SPIN] = 0.0;
        let mut next = state.clone();
        let reward = advance(&params, &state, &[-1.0, 0.0], &mut next);
        assert!(next[ANGLE].abs() < 0.1, "{}", next[ANGLE]);
        assert_eq!(next[OUTCOME], 1.0);
        assert!(reward > 0.9);
    }
}
