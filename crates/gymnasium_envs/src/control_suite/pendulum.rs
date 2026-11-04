//! DeepMind Control Suite `pendulum-swingup` on the analytic planar solver.
//!
//! A 1 kg bob on a 0.5 m pole must swing up against a torque limit well below its weight's
//! moment (see `crate::physics::chain_models::dmc_pendulum`). Reset draws the hinge uniformly in
//! `[-pi, pi)` at rest. The observation is the suite's `orientation` (the pole's `zz` and `xz`
//! rotation entries: `cos` and `sin` of the hinge, 2) then `velocity` (1). The reward is `1`
//! while the pole is within 8 degrees of upright (the suite's `_ANGLE_BOUND`), else `0`; the task never terminates and runs
//! 1,000 steps of 0.02 s.

use rand::RngExt;
use rand::rngs::StdRng;

use super::rewards::{LibmMath, Sigmoid, tolerance};
use crate::physics::chain::{Chain, ChainSim};
use crate::physics::chain_models;
use crate::physics::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Transition, task_params, task_state,
};

/// Registration ID of the suite's pendulum swing-up task.
pub const PENDULUM_SWINGUP_ID: &str = "rs/control_suite/pendulum_swingup";

task_params! {
    /// Pendulum swing-up reward parameters.
    PendulumSwingupParams {
        /// Largest angle from upright, in degrees, that is rewarded.
        upright_angle_deg: f64 = (F64, 8.0, (1.0, 90.0), (5.0, 15.0), Dynamic, "largest rewarded angle from upright, in degrees"),
    }
}

task_state! {
    /// Pendulum generalized coordinate: the hinge, zero upright.
    PendulumSwingupState, 1,
    ["hinge"]
}

/// The pendulum swing-up task marker; see [`PendulumSwingupEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PendulumSwingup;

/// DeepMind Control pendulum-swingup: one torque in `[-1, 1]`, 3-value observation, reward in
/// `{0, 1}`.
pub type PendulumSwingupEnv = LocomotionEnv<PendulumSwingup>;
/// Construction options for [`PendulumSwingupEnv`].
pub type PendulumSwingupConfig = LocomotionConfig<PendulumSwingup>;

impl LocomotionTask for PendulumSwingup {
    type Params = PendulumSwingupParams;
    type State = PendulumSwingupState;
    type Mechanism = Chain;

    const ID: &'static str = PENDULUM_SWINGUP_ID;
    const NAME: &'static str = "PendulumSwingup";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 2;
    const SUBSTEP_DT: f64 = 0.01;
    // Release-build cloud-host timing, 2026-11-03; not a reference-host record.
    const LANE_STEP_NS: u64 = 6_000;
    const RENDER_SIZE: (usize, usize) = (320, 240);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
    const VIEW: (f64, f64) = (-0.05, 1.25);

    fn model(_params: &Self::Params) -> Chain {
        chain_models::dmc_pendulum()
    }

    fn sample(_params: &Self::Params, _model: &Chain, rng: &mut StdRng) -> Self::State {
        let hinge = rng.random_range(-std::f64::consts::PI..std::f64::consts::PI);
        PendulumSwingupState::new([hinge], [0.0])
    }

    fn observation(_params: &Self::Params, _model: &Chain, sim: &ChainSim) -> Vec<f64> {
        let q = sim.qpos[0];
        vec![libm::cos(q), libm::sin(q), sim.qvel[0]]
    }

    fn observation_bounds(_params: &Self::Params, _model: &Chain) -> Vec<(f32, f32)> {
        vec![(-1.0, 1.0), (-1.0, 1.0), (f32::NEG_INFINITY, f32::INFINITY)]
    }

    fn transition(
        params: &Self::Params,
        _model: &Chain,
        _before: &Before,
        sim: &ChainSim,
        _ctrl: &[f64],
    ) -> Transition {
        let vertical = libm::cos(sim.qpos[0]);
        let bound = libm::cos(params.upright_angle_deg.to_radians());
        let mut info = gymnasium_core::Info::new();
        info.insert("pole_vertical", vertical);
        Transition {
            reward: tolerance::<LibmMath>(vertical, (bound, 1.0), 0.0, Sigmoid::Gaussian, 0.1),
            terminated: false,
            info,
        }
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        _model: &Chain,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        let [cos, sin, _] = <[f32; 3]>::try_from(obs).ok()?;
        let (cos, sin) = (f64::from(cos), f64::from(sin));
        ((libm::hypot(cos, sin) - 1.0).abs() <= 1.0e-5).then(|| vec![libm::atan2(sin, cos)])
    }
}
