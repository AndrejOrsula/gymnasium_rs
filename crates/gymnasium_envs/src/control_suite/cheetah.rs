//! DeepMind Control Suite `cheetah-run` on the planar Rapier cheetah.
//!
//! The model is the suite's `cheetah.xml` (see `crate::physics::models::dmc_cheetah`). Reset
//! randomizes every limited hinge within its range (the root stays level, as the suite leaves its
//! unlimited root joints alone), lifts the body clear of the ground where a leg would start
//! inside it, and lets it settle for 2 s under zero control, as the suite does. The observation is the suite's `position` (`qpos[1:]`, 8) then
//! `velocity` (`qvel`, 9). The reward is `tolerance(v, bounds=(run_speed, inf), margin=run_speed,
//! sigmoid="linear", value_at_margin=0)` of the whole body's center-of-mass forward velocity: `v /
//! run_speed` clipped to `[0, 1]`. The task never terminates; 1,000 steps of 0.01 s.

use rand::rngs::StdRng;

use super::rewards::{LibmMath, Sigmoid, tolerance};
use crate::physics::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Transition, randomized_limited_joints,
    task_params, task_state,
};
use crate::physics::models;
use crate::physics::planar::{Model, PlanarSim};

/// Registration ID of the suite's cheetah running task.
pub const CHEETAH_RUN_ID: &str = "rs/control_suite/cheetah_run";

task_params! {
    /// Cheetah-run reward parameters.
    CheetahRunParams {
        /// Center-of-mass speed at which the reward saturates at 1.
        run_speed: f64 = (F64, 10.0, (0.1, 30.0), (5.0, 15.0), Dynamic, "forward speed at which the reward saturates"),
    }
}

task_state! {
    /// Cheetah generalized coordinates: root slides and pitch, then the six leg hinges.
    CheetahRunState, 9,
    ["rootx", "rootz", "rooty", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"]
}

/// The cheetah-run task marker; see [`CheetahRunEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CheetahRun;

/// DeepMind Control cheetah-run: six hinges in `[-1, 1]`, 17-value observation, reward in
/// `[0, 1]`.
pub type CheetahRunEnv = LocomotionEnv<CheetahRun>;
/// Construction options for [`CheetahRunEnv`].
pub type CheetahRunConfig = LocomotionConfig<CheetahRun>;

impl LocomotionTask for CheetahRun {
    type Params = CheetahRunParams;
    type State = CheetahRunState;
    type Mechanism = Model;

    const ID: &'static str = CHEETAH_RUN_ID;
    const NAME: &'static str = "CheetahRun";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 2;
    const SUBSTEP_DT: f64 = 0.005;
    // Release-build cloud-host timing, 2026-11-04; not a reference-host record.
    const LANE_STEP_NS: u64 = 33_000;
    const RENDER_SIZE: (usize, usize) = (320, 240);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
    const VIEW: (f64, f64) = (-0.5, 1.5);

    fn model(_params: &Self::Params) -> Model {
        models::dmc_cheetah()
    }

    fn sample(_params: &Self::Params, model: &Model, rng: &mut StdRng) -> Self::State {
        let qpos = randomized_limited_joints(model, rng);
        CheetahRunState::new(qpos.try_into().expect("nine coordinates"), [0.0; 9])
    }

    fn settle_substeps() -> usize {
        400
    }

    fn observation(_params: &Self::Params, model: &Model, sim: &PlanarSim) -> Vec<f64> {
        let mut obs = sim.qpos(model)[1..].to_vec();
        obs.extend(sim.qvel(model));
        obs
    }

    fn observation_bounds(_params: &Self::Params, model: &Model) -> Vec<(f32, f32)> {
        vec![(f32::NEG_INFINITY, f32::INFINITY); 2 * model.nq() - 1]
    }

    fn transition(
        params: &Self::Params,
        model: &Model,
        _before: &Before,
        sim: &PlanarSim,
        _ctrl: &[f64],
    ) -> Transition {
        let (_, velocity) = sim.center_of_mass(model);
        let speed = velocity[0];
        let reward = tolerance::<LibmMath>(
            speed,
            (params.run_speed, f64::INFINITY),
            params.run_speed,
            Sigmoid::Linear,
            0.0,
        );
        let mut info = gymnasium_core::Info::new();
        info.insert("speed", speed);
        Transition {
            reward,
            terminated: false,
            info,
        }
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        model: &Model,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        if obs.len() != 2 * model.nq() - 1 {
            return None;
        }
        let mut qpos = vec![0.0];
        qpos.extend(obs[..model.nq() - 1].iter().map(|v| f64::from(*v)));
        Some(qpos)
    }
}
