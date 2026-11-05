//! DeepMind Control Suite `walker-stand`, `walker-walk` and `walker-run` on a planar Rapier biped.
//!
//! The biped is the suite's `walker.xml` (see `crate::physics::models::dmc_walker`). Reset
//! randomizes every limited hinge within its range and the root pitch in `[-pi, pi)`, as the
//! suite does, then lifts the body clear of the ground where it would start inside it (MuJoCo's
//! soft contacts push such a pose apart; Rapier's would launch it). The observation is the
//! suite's: `orientations` (the `xx` and `xz` entries of each of the seven bodies' rotation, 14),
//! `height` (torso height, 1) and `velocity` (`qvel` in `walker.xml` order: `rootz`, `rootx`,
//! `rooty`, then the six leg hinges, 9). The reward is the suite's `stand * (5 * move + 1) / 6`, where `stand =
//! (3 * standing + upright) / 4`, `standing = tolerance(height, (stand_height, inf),
//! stand_height / 2)`, `upright = (1 + cos pitch) / 2` and `move = tolerance(v, (move_speed, inf),
//! move_speed / 2, "linear", 0.5)` of the center-of-mass forward velocity; walker-stand, whose
//! move speed is zero, is rewarded `stand` alone. No task terminates; 1,000 steps of 0.025 s.

use rand::rngs::StdRng;

use super::rewards::{LibmMath, Sigmoid, tolerance};
use crate::physics::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Transition, randomized_joints,
    task_params, task_state,
};
use crate::physics::models;
use crate::physics::planar::{Model, PlanarSim};

/// Registration ID of the suite's walker standing task.
pub const WALKER_STAND_ID: &str = "rs/control_suite/walker_stand";
/// Registration ID of the suite's walker walking task.
pub const WALKER_WALK_ID: &str = "rs/control_suite/walker_walk";
/// Registration ID of the suite's walker running task.
pub const WALKER_RUN_ID: &str = "rs/control_suite/walker_run";

task_params! {
    /// Walker-stand reward parameters.
    WalkerStandParams {
        /// Torso height at which the standing term saturates.
        stand_height: f64 = (F64, 1.2, (0.5, 1.4), (1.0, 1.3), Dynamic, "torso height at which the standing term saturates"),
    }
}

task_params! {
    /// Walker-walk reward parameters.
    WalkerWalkParams {
        /// Center-of-mass speed at which the move term saturates.
        move_speed: f64 = (F64, 1.0, (0.1, 20.0), (0.5, 2.0), Dynamic, "forward speed at which the move term saturates"),
        /// Torso height at which the standing term saturates.
        stand_height: f64 = (F64, 1.2, (0.5, 1.4), (1.0, 1.3), Dynamic, "torso height at which the standing term saturates"),
    }
}

task_params! {
    /// Walker-run reward parameters.
    WalkerRunParams {
        /// Center-of-mass speed at which the move term saturates.
        move_speed: f64 = (F64, 8.0, (0.1, 20.0), (5.0, 10.0), Dynamic, "forward speed at which the move term saturates"),
        /// Torso height at which the standing term saturates.
        stand_height: f64 = (F64, 1.2, (0.5, 1.4), (1.0, 1.3), Dynamic, "torso height at which the standing term saturates"),
    }
}

task_state! {
    /// Walker generalized coordinates: root slides (the torso's offset from its reference pose)
    /// and pitch, then the right and left leg hinges. `walker.xml` declares `rootz` before
    /// `rootx`; this state lists `rootx` first, as every planar state does.
    WalkerState, 9,
    [
        "rootx", "rootz", "rooty", "right_hip", "right_knee", "right_ankle",
        "left_hip", "left_knee", "left_ankle",
    ]
}

/// The walker-stand task marker; see [`WalkerStandEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WalkerStand;
/// The walker-walk task marker; see [`WalkerWalkEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WalkerWalk;
/// The walker-run task marker; see [`WalkerRunEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WalkerRun;

/// DeepMind Control walker-stand: the walker rewarded for standing upright alone (the suite's
/// zero move speed), reward in `[0, 1]`.
pub type WalkerStandEnv = LocomotionEnv<WalkerStand>;
/// Construction options for [`WalkerStandEnv`].
pub type WalkerStandConfig = LocomotionConfig<WalkerStand>;
/// DeepMind Control walker-walk: six hinges in `[-1, 1]`, 24-value observation, reward in
/// `[0, 1]`.
pub type WalkerWalkEnv = LocomotionEnv<WalkerWalk>;
/// Construction options for [`WalkerWalkEnv`].
pub type WalkerWalkConfig = LocomotionConfig<WalkerWalk>;
/// DeepMind Control walker-run: walker-walk with an 8 m/s move speed.
pub type WalkerRunEnv = LocomotionEnv<WalkerRun>;
/// Construction options for [`WalkerRunEnv`].
pub type WalkerRunConfig = LocomotionConfig<WalkerRun>;

/// The suite's walker observation.
fn walker_observation(model: &Model, sim: &PlanarSim) -> Vec<f64> {
    let mut obs = Vec::with_capacity(24);
    for index in 0..model.links.len() {
        // MuJoCo pitch about +y is the negated Rapier angle; xx = cos, xz = sin of that pitch.
        let pitch = -sim.pose(index).angle;
        obs.extend([libm::cos(pitch), libm::sin(pitch)]);
    }
    obs.push(torso_height(model, sim));
    let qvel = sim.qvel(model);
    // `walker.xml` order: `rootz`, `rootx`, then the rest.
    obs.extend([qvel[1], qvel[0]]);
    obs.extend(&qvel[2..]);
    obs
}

fn torso_height(model: &Model, sim: &PlanarSim) -> f64 {
    sim.pose(0).apply(model.links[0].hinge)[1]
}

fn walker_bounds(model: &Model) -> Vec<(f32, f32)> {
    let mut bounds = vec![(-1.0, 1.0); 2 * model.links.len()];
    bounds.extend(vec![(f32::NEG_INFINITY, f32::INFINITY); 1 + model.nq()]);
    bounds
}

fn walker_transition(
    model: &Model,
    sim: &PlanarSim,
    move_speed: Option<f64>,
    stand_height: f64,
) -> Transition {
    let height = torso_height(model, sim);
    let standing = tolerance::<LibmMath>(
        height,
        (stand_height, f64::INFINITY),
        stand_height / 2.0,
        Sigmoid::Gaussian,
        0.1,
    );
    let upright = f64::midpoint(1.0, libm::cos(sim.pose(0).angle));
    let stand = (3.0 * standing + upright) / 4.0;
    let (_, velocity) = sim.center_of_mass(model);
    // The suite rewards standing alone when the move speed is zero.
    let reward = match move_speed {
        Some(move_speed) => {
            let moving = tolerance::<LibmMath>(
                velocity[0],
                (move_speed, f64::INFINITY),
                move_speed / 2.0,
                Sigmoid::Linear,
                0.5,
            );
            stand * (5.0 * moving + 1.0) / 6.0
        }
        None => stand,
    };
    let mut info = gymnasium_core::Info::new();
    info.insert("height", height);
    info.insert("speed", velocity[0]);
    Transition {
        reward,
        terminated: false,
        info,
    }
}

/// The `qpos` a walker observation encodes: pitches from the orientations, joint angles as pitch
/// differences, `rootz` from the torso height (`rootx` is the camera's).
fn walker_qpos(model: &Model, obs: &[f32]) -> Option<Vec<f64>> {
    let links = model.links.len();
    if obs.len() != 2 * links + 1 + model.nq() {
        return None;
    }
    let angle = |index: usize| -> Option<f64> {
        let (xx, xz) = (f64::from(obs[2 * index]), f64::from(obs[2 * index + 1]));
        ((xx.hypot(xz) - 1.0).abs() <= 1.0e-5).then(|| -libm::atan2(xz, xx))
    };
    let root = &model.links[0];
    let root_angle = angle(0)?;
    let mut qpos = vec![
        0.0,
        f64::from(obs[2 * links]) - root.hinge[1] + model.root_reference[1],
        -root.axis * root_angle,
    ];
    for (index, link) in model.links.iter().enumerate().skip(1) {
        let parent = link.parent?;
        let relative = crate::physics::planar::wrap(angle(index)? - angle(parent)?);
        qpos.push(-link.axis * relative);
    }
    Some(qpos)
}

macro_rules! walker_task {
    ($task:ty, $params:ty, $id:expr, $name:literal, |$p:ident| $move:expr) => {
        impl LocomotionTask for $task {
            type Params = $params;
            type State = WalkerState;
            type Mechanism = Model;

            const ID: &'static str = $id;
            const NAME: &'static str = $name;
            const MAX_EPISODE_STEPS: u64 = 1000;
            const FRAME_SKIP: usize = 10;
            const SUBSTEP_DT: f64 = 0.0025;
            // Release-build cloud-host timing, 2026-11-04; not a reference-host record.
            const LANE_STEP_NS: u64 = 160_000;
            const RENDER_SIZE: (usize, usize) = (320, 240);
            const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
            const VIEW: (f64, f64) = (-0.25, 1.75);

            fn model(_params: &Self::Params) -> Model {
                models::dmc_walker()
            }

            fn sample(_params: &Self::Params, model: &Model, rng: &mut StdRng) -> Self::State {
                let qpos = randomized_joints(model, rng);
                WalkerState::new(qpos.try_into().expect("nine coordinates"), [0.0; 9])
            }

            fn observation(_params: &Self::Params, model: &Model, sim: &PlanarSim) -> Vec<f64> {
                walker_observation(model, sim)
            }

            fn observation_bounds(_params: &Self::Params, model: &Model) -> Vec<(f32, f32)> {
                walker_bounds(model)
            }

            fn transition(
                $p: &Self::Params,
                model: &Model,
                _before: &Before,
                sim: &PlanarSim,
                _ctrl: &[f64],
            ) -> Transition {
                walker_transition(model, sim, $move, $p.stand_height)
            }

            fn qpos_from_observation(
                _params: &Self::Params,
                model: &Model,
                obs: &[f32],
            ) -> Option<Vec<f64>> {
                walker_qpos(model, obs)
            }
        }
    };
}

walker_task!(
    WalkerStand,
    WalkerStandParams,
    WALKER_STAND_ID,
    "WalkerStand",
    |params| None
);
walker_task!(
    WalkerWalk,
    WalkerWalkParams,
    WALKER_WALK_ID,
    "WalkerWalk",
    |params| Some(params.move_speed)
);
walker_task!(
    WalkerRun,
    WalkerRunParams,
    WALKER_RUN_ID,
    "WalkerRun",
    |params| Some(params.move_speed)
);
