//! DeepMind Control Suite `acrobot-swingup` and `acrobot-swingup_sparse` on the analytic planar
//! solver.
//!
//! Two 1 m links hang from a shoulder 2 m up and only the elbow is actuated (see
//! `crate::physics::chain_models::dmc_acrobot`). Reset draws both hinges uniformly in `[-pi, pi)`
//! at rest. The observation is the suite's `orientations` (the `xz` then `zz` rotation entries of
//! both links: the sines, then the cosines, of their absolute angles, 4) then `velocity` (2). The
//! reward is `tolerance(|tip - target|, (0, 0.2), margin)` with the Gaussian fall-off: `margin =
//! 1` for the smooth task, `0` (a step) for the sparse one. Neither task terminates; 1,000 steps
//! of 0.01 s.

use rand::RngExt;
use rand::rngs::StdRng;

use super::rewards::{LibmMath, Sigmoid, tolerance};
use crate::physics::chain::{Chain, ChainSim};
use crate::physics::chain_models::{self, ACROBOT_TARGET, ACROBOT_TARGET_RADIUS, ACROBOT_TIP};
use crate::physics::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Transition, task_params, task_state,
};

/// Registration ID of the suite's smooth acrobot swing-up task.
pub const ACROBOT_SWINGUP_ID: &str = "rs/control_suite/acrobot_swingup";
/// Registration ID of the suite's sparse acrobot swing-up task.
pub const ACROBOT_SWINGUP_SPARSE_ID: &str = "rs/control_suite/acrobot_swingup_sparse";

task_params! {
    /// Acrobot swing-up reward parameters.
    AcrobotSwingupParams {
        /// Tip-to-target distance beyond the target radius at which the reward falls to 0.1.
        reward_margin: f64 = (F64, 1.0, (0.01, 5.0), (0.5, 2.0), Dynamic, "distance beyond the target at which the reward falls to 0.1"),
    }
}

task_params! {
    /// Acrobot sparse swing-up reward parameters.
    AcrobotSwingupSparseParams {
        /// Radius of the rewarded region around the target.
        target_radius: f64 = (F64, ACROBOT_TARGET_RADIUS, (0.05, 1.0), (0.1, 0.3), Dynamic, "radius of the rewarded region around the target"),
    }
}

task_state! {
    /// Acrobot generalized coordinates: shoulder then elbow, both zero upright.
    AcrobotSwingupState, 2,
    ["shoulder", "elbow"]
}

/// The smooth acrobot swing-up task marker; see [`AcrobotSwingupEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AcrobotSwingup;
/// The sparse acrobot swing-up task marker; see [`AcrobotSwingupSparseEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct AcrobotSwingupSparse;

/// DeepMind Control acrobot-swingup: one elbow torque in `[-1, 1]`, 6-value observation, reward
/// in `[0, 1]`.
pub type AcrobotSwingupEnv = LocomotionEnv<AcrobotSwingup>;
/// Construction options for [`AcrobotSwingupEnv`].
pub type AcrobotSwingupConfig = LocomotionConfig<AcrobotSwingup>;
/// DeepMind Control acrobot-swingup_sparse: the swing-up with a `{0, 1}` reward.
pub type AcrobotSwingupSparseEnv = LocomotionEnv<AcrobotSwingupSparse>;
/// Construction options for [`AcrobotSwingupSparseEnv`].
pub type AcrobotSwingupSparseConfig = LocomotionConfig<AcrobotSwingupSparse>;

fn acrobot_observation(sim: &ChainSim) -> Vec<f64> {
    let (upper, lower) = (sim.qpos[0], sim.qpos[0] + sim.qpos[1]);
    vec![
        libm::sin(upper),
        libm::sin(lower),
        libm::cos(upper),
        libm::cos(lower),
        sim.qvel[0],
        sim.qvel[1],
    ]
}

fn acrobot_bounds() -> Vec<(f32, f32)> {
    let mut bounds = vec![(-1.0, 1.0); 4];
    bounds.extend([(f32::NEG_INFINITY, f32::INFINITY); 2]);
    bounds
}

fn acrobot_transition(model: &Chain, sim: &ChainSim, radius: f64, margin: f64) -> Transition {
    let tip = model.point(&sim.qpos, 1, ACROBOT_TIP);
    let distance = libm::hypot(tip[0] - ACROBOT_TARGET[0], tip[1] - ACROBOT_TARGET[1]);
    let mut info = gymnasium_core::Info::new();
    info.insert("to_target", distance);
    Transition {
        reward: tolerance::<LibmMath>(distance, (0.0, radius), margin, Sigmoid::Gaussian, 0.1),
        terminated: false,
        info,
    }
}

fn acrobot_qpos(obs: &[f32]) -> Option<Vec<f64>> {
    let [s1, s2, c1, c2, _, _] = <[f32; 6]>::try_from(obs).ok()?;
    let angle = |sin: f32, cos: f32| {
        let (sin, cos) = (f64::from(sin), f64::from(cos));
        ((libm::hypot(sin, cos) - 1.0).abs() <= 1.0e-5).then(|| libm::atan2(sin, cos))
    };
    let (upper, lower) = (angle(s1, c1)?, angle(s2, c2)?);
    Some(vec![upper, crate::physics::planar::wrap(lower - upper)])
}

macro_rules! acrobot_task {
    ($task:ty, $params:ty, $id:expr, $name:literal, |$p:ident| ($radius:expr, $margin:expr)) => {
        impl LocomotionTask for $task {
            type Params = $params;
            type State = AcrobotSwingupState;
            type Mechanism = Chain;

            const ID: &'static str = $id;
            const NAME: &'static str = $name;
            const MAX_EPISODE_STEPS: u64 = 1000;
            const FRAME_SKIP: usize = 1;
            const SUBSTEP_DT: f64 = 0.01;
            // Release-build cloud-host timing, 2026-11-03; not a reference-host record.
            const LANE_STEP_NS: u64 = 4_000;
            const RENDER_SIZE: (usize, usize) = (320, 240);
            const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
            const VIEW: (f64, f64) = (-0.3, 4.4);

            fn model(_params: &Self::Params) -> Chain {
                chain_models::dmc_acrobot()
            }

            fn sample(
                _params: &Self::Params,
                _model: &Chain,
                rng: &mut StdRng,
            ) -> AcrobotSwingupState {
                use std::f64::consts::PI;
                let shoulder = rng.random_range(-PI..PI);
                let elbow = rng.random_range(-PI..PI);
                AcrobotSwingupState::new([shoulder, elbow], [0.0, 0.0])
            }

            fn observation(_params: &Self::Params, _model: &Chain, sim: &ChainSim) -> Vec<f64> {
                acrobot_observation(sim)
            }

            fn observation_bounds(_params: &Self::Params, _model: &Chain) -> Vec<(f32, f32)> {
                acrobot_bounds()
            }

            fn transition(
                $p: &Self::Params,
                model: &Chain,
                _before: &Before,
                sim: &ChainSim,
                _ctrl: &[f64],
            ) -> Transition {
                acrobot_transition(model, sim, $radius, $margin)
            }

            fn qpos_from_observation(
                _params: &Self::Params,
                _model: &Chain,
                obs: &[f32],
            ) -> Option<Vec<f64>> {
                acrobot_qpos(obs)
            }
        }
    };
}

acrobot_task!(
    AcrobotSwingup,
    AcrobotSwingupParams,
    ACROBOT_SWINGUP_ID,
    "AcrobotSwingup",
    |params| (ACROBOT_TARGET_RADIUS, params.reward_margin)
);
acrobot_task!(
    AcrobotSwingupSparse,
    AcrobotSwingupSparseParams,
    ACROBOT_SWINGUP_SPARSE_ID,
    "AcrobotSwingupSparse",
    |params| (params.target_radius, 0.0)
);
