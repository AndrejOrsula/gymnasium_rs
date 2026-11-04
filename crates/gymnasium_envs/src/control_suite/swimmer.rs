//! DeepMind Control Suite `swimmer-swimmer6` and `swimmer-swimmer15` on the analytic planar
//! solver.
//!
//! A chain of 6 or 15 links swims in a dense, inviscid fluid (see
//! `crate::physics::chain_models::dmc_swimmer`) toward a target whose position is part of the
//! state (two frozen coordinates). Reset follows the suite's: the heading uniform in `[-pi, pi)`,
//! every joint uniform within its range, the root at the origin at rest, and the target uniform in
//! a square of half-width 0.3 m with probability `close_target_probability` (0.2), else 2 m. The
//! observation is the suite's `joints` (`bodies - 1`), `to_target` (target minus nose in the
//! head's frame, 2) and `body_velocities` (each body's forward and lateral velocity in its own
//! frame and its turning rate, `3 * bodies`). The reward is `tolerance(|to_target|, (0,
//! target_size), margin_radii * target_size, "long_tail")` (the suite's `margin_radii` is 5).
//! Neither task terminates; 1,000 steps of 0.03 s, each six fourth-order Runge-Kutta substeps of
//! 0.005 s (MuJoCo's file takes fifteen Euler steps of 0.002 s; the longer substeps keep the
//! root's path within millimeters of 0.002 s ones).
//!
//! Drawing shows the head-centred frame the observation carries: the head points up and the target
//! sits where `to_target` puts it (clamped to the frame's edge when it is farther).

use gymnasium_core::{GymnasiumError, GymnasiumResult};
use rand::RngExt;
use rand::rngs::StdRng;

use super::rewards::{LibmMath, Sigmoid, tolerance};
use crate::physics::chain::{Chain, ChainSim};
use crate::physics::chain_models::{self, SWIMMER_BODY_CENTER, SWIMMER_NOSE};
use crate::physics::gym_chain::frozen_rates_are_zero;
use crate::physics::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, TaskState, Transition, task_params,
    task_state,
};

/// Registration ID of the suite's 6-link swimmer.
pub const SWIMMER6_ID: &str = "rs/control_suite/swimmer_swimmer6";
/// Registration ID of the suite's 15-link swimmer.
pub const SWIMMER15_ID: &str = "rs/control_suite/swimmer_swimmer15";

/// The suite's target radius.
const TARGET_SIZE: f64 = 0.1;
/// Half-width of the square the far targets are drawn from, and the bound a pinned target obeys.
const FAR_TARGET_BOX: f64 = 2.0;
/// Half-width of the square the close targets are drawn from.
const CLOSE_TARGET_BOX: f64 = 0.3;

macro_rules! swimmer_params {
    ($name:ident, $doc:literal) => {
        task_params! {
            #[doc = $doc]
            $name {
                /// Target radius.
                target_size: f64 = (F64, TARGET_SIZE, (0.02, 0.5), (0.05, 0.15), Static, "target radius"),
                /// Distance beyond the target, in target radii, at which the reward's long tail
                /// falls to 0.1 (the suite's 5).
                margin_radii: f64 = (F64, 5.0, (0.5, 20.0), (3.0, 8.0), Dynamic, "distance beyond the target, in target radii, at which the reward falls to 0.1"),
                /// Probability that a reset draws the target within 0.3 m of the origin.
                close_target_probability: f64 = (F64, 0.2, (0.0, 1.0), (0.1, 0.5), Dynamic, "probability that a reset draws the target within 0.3 m of the origin"),
            }
        }
    };
}

swimmer_params!(Swimmer6Params, "Swimmer6 target parameters.");
swimmer_params!(Swimmer15Params, "Swimmer15 target parameters.");

task_state! {
    /// Swimmer6 generalized coordinates: the root slides and heading, five joints, then the
    /// target's frozen position.
    Swimmer6State, 10,
    [
        "rootx", "rooty", "rootz", "joint_0", "joint_1", "joint_2", "joint_3", "joint_4",
        "target_x", "target_y",
    ]
}

task_state! {
    /// Swimmer15 generalized coordinates: the root slides and heading, fourteen joints, then the
    /// target's frozen position.
    Swimmer15State, 19,
    [
        "rootx", "rooty", "rootz", "joint_0", "joint_1", "joint_2", "joint_3", "joint_4",
        "joint_5", "joint_6", "joint_7", "joint_8", "joint_9", "joint_10", "joint_11",
        "joint_12", "joint_13", "target_x", "target_y",
    ]
}

/// The 6-link swimmer task marker; see [`Swimmer6Env`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Swimmer6;
/// The 15-link swimmer task marker; see [`Swimmer15Env`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Swimmer15;

/// DeepMind Control swimmer-swimmer6: five joint torques in `[-1, 1]`, 25-value observation,
/// reward in `[0, 1]`.
pub type Swimmer6Env = LocomotionEnv<Swimmer6>;
/// Construction options for [`Swimmer6Env`].
pub type Swimmer6Config = LocomotionConfig<Swimmer6>;
/// DeepMind Control swimmer-swimmer15: fourteen joint torques in `[-1, 1]`, 61-value
/// observation, reward in `[0, 1]`.
pub type Swimmer15Env = LocomotionEnv<Swimmer15>;
/// Construction options for [`Swimmer15Env`].
pub type Swimmer15Config = LocomotionConfig<Swimmer15>;

/// The number of articulated bodies (head and segments) of a model.
fn bodies(model: &Chain) -> usize {
    // The last body is the target.
    model.bodies.len() - 1
}

fn sample(model: &Chain, close_probability: f64, rng: &mut StdRng) -> Vec<f64> {
    use std::f64::consts::PI;

    let mut qpos = vec![0.0; model.nq()];
    for (value, joint) in qpos.iter_mut().zip(model.joints()) {
        if joint.frozen {
            continue;
        }
        *value = match (joint.kind, joint.range) {
            (_, Some((low, high))) => rng.random_range(low..high),
            (crate::physics::chain::JointKind::Hinge, None) => rng.random_range(-PI..PI),
            // The suite leaves a free root's slides at the origin.
            (crate::physics::chain::JointKind::Slide(_), None) => 0.0,
        };
    }
    let close = rng.random::<f64>() < close_probability;
    let half = if close {
        CLOSE_TARGET_BOX
    } else {
        FAR_TARGET_BOX
    };
    let n = qpos.len();
    qpos[n - 2] = rng.random_range(-half..half);
    qpos[n - 1] = rng.random_range(-half..half);
    qpos
}

/// Target minus nose in the head's frame.
fn nose_to_target(model: &Chain, qpos: &[f64]) -> [f64; 2] {
    let frames = model.frames(qpos);
    let head = &frames[0];
    let nose = head.apply(SWIMMER_NOSE);
    let n = qpos.len();
    head.to_local([qpos[n - 2] - nose[0], qpos[n - 1] - nose[1]])
}

fn observation(model: &Chain, sim: &ChainSim) -> Vec<f64> {
    let count = bodies(model);
    let n = sim.qpos.len();
    let mut obs = Vec::with_capacity(4 * count + 1);
    obs.extend(&sim.qpos[3..n - 2]);
    obs.extend(nose_to_target(model, &sim.qpos));
    let frames = model.kinematics(&sim.qpos, &sim.qvel);
    for frame in &frames[..count] {
        let velocity = frame.to_local(frame.velocity_at(SWIMMER_BODY_CENTER));
        obs.extend([velocity[0], velocity[1], frame.omega()]);
    }
    obs
}

fn transition(model: &Chain, sim: &ChainSim, target_size: f64, margin_radii: f64) -> Transition {
    let [dx, dy] = nose_to_target(model, &sim.qpos);
    let distance = libm::hypot(dx, dy);
    let mut info = gymnasium_core::Info::new();
    info.insert("nose_to_target_dist", distance);
    Transition {
        reward: tolerance::<LibmMath>(
            distance,
            (0.0, target_size),
            margin_radii * target_size,
            Sigmoid::LongTail,
            0.1,
        ),
        terminated: false,
        info,
    }
}

/// The head-centred pose an observation encodes: the root at the origin heading up (the nose at
/// `+y`), the joints as observed and the target at `nose + to_target` in that frame.
fn qpos_from_observation(model: &Chain, obs: &[f32]) -> Option<Vec<f64>> {
    let count = bodies(model);
    if obs.len() != 4 * count + 1 {
        return None;
    }
    let joints = count - 1;
    let mut qpos = vec![0.0, 0.0, std::f64::consts::PI];
    qpos.extend(obs[..joints].iter().map(|value| f64::from(*value)));
    qpos.extend([0.0, 0.0]);
    let head = model.frames(&qpos)[0].clone();
    let target = head.apply([
        SWIMMER_NOSE[0] + f64::from(obs[joints]),
        SWIMMER_NOSE[1] + f64::from(obs[joints + 1]),
    ]);
    let n = qpos.len();
    qpos[n - 2] = target[0];
    qpos[n - 1] = target[1];
    Some(qpos)
}

fn validate(name: &str, model: &Chain, qpos: &[f64], qvel: &[f64]) -> GymnasiumResult<()> {
    frozen_rates_are_zero(name, model, qvel)?;
    let n = qpos.len();
    for (axis, value) in ["target_x", "target_y"].iter().zip(&qpos[n - 2..]) {
        if value.abs() > FAR_TARGET_BOX {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "{name} initial_state {axis} must lie within [-{FAR_TARGET_BOX}, \
                 {FAR_TARGET_BOX}], got {value}"
            )));
        }
    }
    Ok(())
}

macro_rules! swimmer_task {
    (
        $task:ty, $params:ty, $state:ident, $id:expr, $name:literal, $bodies:literal,
        $lane_ns:literal, $view:expr
    ) => {
        impl LocomotionTask for $task {
            type Params = $params;
            type State = $state;
            type Mechanism = Chain;

            const ID: &'static str = $id;
            const NAME: &'static str = $name;
            const MAX_EPISODE_STEPS: u64 = 1000;
            const FRAME_SKIP: usize = 6;
            const SUBSTEP_DT: f64 = 0.005;
            // Release-build cloud-host timing, 2026-11-04; not a reference-host record.
            const LANE_STEP_NS: u64 = $lane_ns;
            const RENDER_SIZE: (usize, usize) = (240, 240);
            const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
            const VIEW: (f64, f64) = $view;

            fn model(params: &Self::Params) -> Chain {
                chain_models::dmc_swimmer($bodies, params.target_size)
            }

            fn sample(params: &Self::Params, model: &Chain, rng: &mut StdRng) -> Self::State {
                let qpos = sample(model, params.close_target_probability, rng);
                <$state as TaskState>::from_slices(&qpos, &vec![0.0; qpos.len()])
                    .expect("one rate per coordinate")
            }

            fn validate_state(params: &Self::Params, state: &Self::State) -> GymnasiumResult<()> {
                validate($name, &Self::model(params), &state.qpos, &state.qvel)
            }

            fn observation(_params: &Self::Params, model: &Chain, sim: &ChainSim) -> Vec<f64> {
                observation(model, sim)
            }

            fn observation_bounds(_params: &Self::Params, model: &Chain) -> Vec<(f32, f32)> {
                vec![(f32::NEG_INFINITY, f32::INFINITY); 4 * bodies(model) + 1]
            }

            fn transition(
                params: &Self::Params,
                model: &Chain,
                _before: &Before,
                sim: &ChainSim,
                _ctrl: &[f64],
            ) -> Transition {
                transition(model, sim, params.target_size, params.margin_radii)
            }

            fn qpos_from_observation(
                _params: &Self::Params,
                model: &Chain,
                obs: &[f32],
            ) -> Option<Vec<f64>> {
                qpos_from_observation(model, obs)
            }
        }
    };
}

swimmer_task!(
    Swimmer6,
    Swimmer6Params,
    Swimmer6State,
    SWIMMER6_ID,
    "Swimmer6",
    6,
    90_000,
    (-1.2, 0.8)
);
swimmer_task!(
    Swimmer15,
    Swimmer15Params,
    Swimmer15State,
    SWIMMER15_ID,
    "Swimmer15",
    15,
    380_000,
    (-2.0, 0.6)
);
