//! DeepMind Control Suite `point_mass-easy` on the analytic planar solver.
//!
//! A 0.3 kg point mass on two damped, limited slides must reach and hold the target at the origin
//! (see `crate::physics::chain_models::dmc_point_mass`). Reset draws both coordinates uniformly
//! within their range at rest. The observation is the suite's `position` (2) then `velocity`
//! (2). The reward is `near_target * (4 + small_control) / 5`, where `near_target =
//! tolerance(|p|, (0, 0.015), margin=0.015)` with the Gaussian fall-off and `small_control` is the
//! mean over both controls of `tolerance(u, (0, 0), margin=1, "quadratic", 0)`. The task never
//! terminates; 1,000 steps of 0.02 s.

use rand::RngExt;
use rand::rngs::StdRng;

use super::rewards::{LibmMath, Sigmoid, tolerance};
use crate::physics::chain::{Chain, ChainSim};
use crate::physics::chain_models::{self, POINT_MASS_TARGET_SIZE};
use crate::physics::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Mechanism, Transition, task_params,
    task_state,
};

/// Registration ID of the suite's point-mass reaching task.
pub const POINT_MASS_EASY_ID: &str = "rs/control_suite/point_mass_easy";

task_params! {
    /// Point-mass reward parameters.
    PointMassEasyParams {
        /// Radius of the target region and of its Gaussian margin.
        target_size: f64 = (F64, POINT_MASS_TARGET_SIZE, (0.001, 0.1), (0.01, 0.02), Dynamic, "radius of the target region and of its reward margin"),
    }
}

task_state! {
    /// Point-mass generalized coordinates: the two slides.
    PointMassEasyState, 2,
    ["root_x", "root_y"]
}

/// The point-mass task marker; see [`PointMassEasyEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PointMassEasy;

/// DeepMind Control point_mass-easy: two forces in `[-1, 1]`, 4-value observation, reward in
/// `[0, 1]`.
pub type PointMassEasyEnv = LocomotionEnv<PointMassEasy>;
/// Construction options for [`PointMassEasyEnv`].
pub type PointMassEasyConfig = LocomotionConfig<PointMassEasy>;

impl LocomotionTask for PointMassEasy {
    type Params = PointMassEasyParams;
    type State = PointMassEasyState;
    type Mechanism = Chain;

    const ID: &'static str = POINT_MASS_EASY_ID;
    const NAME: &'static str = "PointMassEasy";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 2;
    const SUBSTEP_DT: f64 = 0.01;
    // Release-build cloud-host timing, 2026-11-03; not a reference-host record.
    const LANE_STEP_NS: u64 = 8_000;
    const RENDER_SIZE: (usize, usize) = (240, 240);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
    const VIEW: (f64, f64) = (-0.32, 0.32);

    fn model(_params: &Self::Params) -> Chain {
        chain_models::dmc_point_mass()
    }

    fn sample(_params: &Self::Params, model: &Chain, rng: &mut StdRng) -> Self::State {
        let mut qpos = [0.0; 2];
        for (value, (_, (low, high))) in qpos.iter_mut().zip(model.ranges()) {
            *value = rng.random_range(low..high);
        }
        PointMassEasyState::new(qpos, [0.0; 2])
    }

    fn observation(_params: &Self::Params, _model: &Chain, sim: &ChainSim) -> Vec<f64> {
        let mut obs = sim.qpos.clone();
        obs.extend(&sim.qvel);
        obs
    }

    fn observation_bounds(_params: &Self::Params, _model: &Chain) -> Vec<(f32, f32)> {
        vec![(f32::NEG_INFINITY, f32::INFINITY); 4]
    }

    fn transition(
        params: &Self::Params,
        _model: &Chain,
        _before: &Before,
        sim: &ChainSim,
        ctrl: &[f64],
    ) -> Transition {
        let distance = libm::hypot(sim.qpos[0], sim.qpos[1]);
        let size = params.target_size;
        let near_target =
            tolerance::<LibmMath>(distance, (0.0, size), size, Sigmoid::Gaussian, 0.1);
        let control = ctrl
            .iter()
            .map(|u| tolerance::<LibmMath>(*u, (0.0, 0.0), 1.0, Sigmoid::Quadratic, 0.0))
            .sum::<f64>()
            / ctrl.len() as f64;
        let mut info = gymnasium_core::Info::new();
        info.insert("distance", distance);
        Transition {
            reward: near_target * (4.0 + control) / 5.0,
            terminated: false,
            info,
        }
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        _model: &Chain,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        (obs.len() == 4).then(|| obs[..2].iter().map(|v| f64::from(*v)).collect())
    }
}
