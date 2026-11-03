//! DeepMind Control Suite `reacher-easy` and `reacher-hard` on the analytic planar solver.
//!
//! A two-link arm in the horizontal plane must hold its fingertip on a target (see
//! `crate::physics::chain_models::dmc_reacher`). Reset draws the shoulder uniformly in `[-pi, pi)`
//! and the wrist within its range, then the target at a uniform angle and a radius uniform in
//! `[0.05, 0.2]`, as the suite does; the target's position is part of the state (two frozen
//! coordinates). The observation is the suite's `position` (both arm angles, 2), `to_target`
//! (target minus fingertip, 2) and `velocity` (2). The reward is `1` while the fingertip touches
//! the target (their distance at most the sum of their radii), else `0` (a nonzero
//! `reward_margin` adds the suite's Gaussian fall-off beyond touching). The tasks differ only
//! in the target radius (0.05 and 0.015). Neither terminates; 1,000 steps of 0.02 s.

use gymnasium_core::GymnasiumResult;
use rand::RngExt;
use rand::rngs::StdRng;

use super::rewards::{LibmMath, Sigmoid, tolerance};
use crate::physics::chain::{Chain, ChainSim};
use crate::physics::chain_models::{self, REACHER_FINGER, REACHER_FINGER_SIZE};
use crate::physics::gym_chain::frozen_rates_are_zero;
use crate::physics::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Transition, task_params, task_state,
};

/// Registration ID of the suite's large-target reaching task.
pub const REACHER_EASY_ID: &str = "rs/control_suite/reacher_easy";
/// Registration ID of the suite's small-target reaching task.
pub const REACHER_HARD_ID: &str = "rs/control_suite/reacher_hard";

/// Largest target radius from the shoulder a reset state may place.
const TARGET_REACH: f64 = 0.25;

task_params! {
    /// Reacher-easy target parameters.
    ReacherEasyParams {
        /// Target radius.
        target_size: f64 = (F64, 0.05, (0.005, 0.1), (0.03, 0.07), Static, "target radius"),
        /// Distance beyond touching over which the reward falls to 0.1 (zero: the suite's step).
        reward_margin: f64 = (F64, 0.0, (0.0, 0.5), (0.0, 0.1), Dynamic, "distance beyond touching over which the reward falls to 0.1; zero is the suite's step"),
    }
}

task_params! {
    /// Reacher-hard target parameters.
    ReacherHardParams {
        /// Target radius.
        target_size: f64 = (F64, 0.015, (0.005, 0.1), (0.01, 0.02), Static, "target radius"),
        /// Distance beyond touching over which the reward falls to 0.1 (zero: the suite's step).
        reward_margin: f64 = (F64, 0.0, (0.0, 0.5), (0.0, 0.1), Dynamic, "distance beyond touching over which the reward falls to 0.1; zero is the suite's step"),
    }
}

task_state! {
    /// Reacher generalized coordinates: shoulder and wrist, then the target's frozen position.
    ReacherSuiteState, 4,
    ["shoulder", "wrist", "target_x", "target_y"]
}

/// The reacher-easy task marker; see [`ReacherEasyEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ReacherEasy;
/// The reacher-hard task marker; see [`ReacherHardEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ReacherHard;

/// DeepMind Control reacher-easy: two hinges in `[-1, 1]`, 6-value observation, reward in
/// `{0, 1}`, a 0.05 m target.
pub type ReacherEasyEnv = LocomotionEnv<ReacherEasy>;
/// Construction options for [`ReacherEasyEnv`].
pub type ReacherEasyConfig = LocomotionConfig<ReacherEasy>;
/// DeepMind Control reacher-hard: reacher-easy with a 0.015 m target.
pub type ReacherHardEnv = LocomotionEnv<ReacherHard>;
/// Construction options for [`ReacherHardEnv`].
pub type ReacherHardConfig = LocomotionConfig<ReacherHard>;

fn sample(model: &Chain, rng: &mut StdRng) -> ReacherSuiteState {
    use std::f64::consts::PI;

    let shoulder = rng.random_range(-PI..PI);
    let (low, high) = model
        .joints()
        .nth(1)
        .and_then(|j| j.range)
        .expect("wrist range");
    let wrist = rng.random_range(low..high);
    let angle = rng.random_range(0.0..2.0 * PI);
    let radius = rng.random_range(0.05..0.2);
    ReacherSuiteState::new(
        [
            shoulder,
            wrist,
            radius * libm::sin(angle),
            radius * libm::cos(angle),
        ],
        [0.0; 4],
    )
}

fn finger(model: &Chain, qpos: &[f64]) -> [f64; 2] {
    model.point(qpos, REACHER_FINGER, [0.0, 0.0])
}

fn observation(model: &Chain, sim: &ChainSim) -> Vec<f64> {
    let q = &sim.qpos;
    let tip = finger(model, q);
    vec![
        q[0],
        q[1],
        q[2] - tip[0],
        q[3] - tip[1],
        sim.qvel[0],
        sim.qvel[1],
    ]
}

fn transition(model: &Chain, sim: &ChainSim, target_size: f64, margin: f64) -> Transition {
    let q = &sim.qpos;
    let tip = finger(model, q);
    let distance = libm::hypot(q[2] - tip[0], q[3] - tip[1]);
    let radii = target_size + REACHER_FINGER_SIZE;
    let mut info = gymnasium_core::Info::new();
    info.insert("finger_to_target_dist", distance);
    Transition {
        reward: tolerance::<LibmMath>(distance, (0.0, radii), margin, Sigmoid::Gaussian, 0.1),
        terminated: false,
        info,
    }
}

fn qpos_from_observation(model: &Chain, obs: &[f32]) -> Option<Vec<f64>> {
    let [shoulder, wrist, dx, dy, _, _] = <[f32; 6]>::try_from(obs).ok()?;
    let mut qpos = vec![f64::from(shoulder), f64::from(wrist), 0.0, 0.0];
    let tip = finger(model, &qpos);
    qpos[2] = tip[0] + f64::from(dx);
    qpos[3] = tip[1] + f64::from(dy);
    Some(qpos)
}

fn validate(name: &str, model: &Chain, state: &ReacherSuiteState) -> GymnasiumResult<()> {
    frozen_rates_are_zero(name, model, &state.qvel)?;
    let reach = libm::hypot(state.qpos[2], state.qpos[3]);
    if reach > TARGET_REACH {
        return Err(gymnasium_core::GymnasiumError::InvalidConfigError(format!(
            "{name} initial_state target must lie within {TARGET_REACH} m of the shoulder, got \
             {reach}"
        )));
    }
    Ok(())
}

macro_rules! reacher_task {
    ($task:ty, $params:ty, $id:expr, $name:literal) => {
        impl LocomotionTask for $task {
            type Params = $params;
            type State = ReacherSuiteState;
            type Mechanism = Chain;

            const ID: &'static str = $id;
            const NAME: &'static str = $name;
            const MAX_EPISODE_STEPS: u64 = 1000;
            const FRAME_SKIP: usize = 2;
            const SUBSTEP_DT: f64 = 0.01;
            // Release-build cloud-host timing, 2026-11-03; not a reference-host record.
            const LANE_STEP_NS: u64 = 13_000;
            const RENDER_SIZE: (usize, usize) = (240, 240);
            const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
            const VIEW: (f64, f64) = (-0.32, 0.32);

            fn model(params: &Self::Params) -> Chain {
                chain_models::dmc_reacher(params.target_size)
            }

            fn sample(_params: &Self::Params, model: &Chain, rng: &mut StdRng) -> Self::State {
                sample(model, rng)
            }

            fn validate_state(params: &Self::Params, state: &Self::State) -> GymnasiumResult<()> {
                validate($name, &Self::model(params), state)
            }

            fn observation(_params: &Self::Params, model: &Chain, sim: &ChainSim) -> Vec<f64> {
                observation(model, sim)
            }

            fn observation_bounds(_params: &Self::Params, _model: &Chain) -> Vec<(f32, f32)> {
                vec![(f32::NEG_INFINITY, f32::INFINITY); 6]
            }

            fn transition(
                params: &Self::Params,
                model: &Chain,
                _before: &Before,
                sim: &ChainSim,
                _ctrl: &[f64],
            ) -> Transition {
                transition(model, sim, params.target_size, params.reward_margin)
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

reacher_task!(
    ReacherEasy,
    ReacherEasyParams,
    REACHER_EASY_ID,
    "ReacherEasy"
);
reacher_task!(
    ReacherHard,
    ReacherHardParams,
    REACHER_HARD_ID,
    "ReacherHard"
);
