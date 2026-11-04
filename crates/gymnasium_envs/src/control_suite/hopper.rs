//! DeepMind Control Suite `hopper-stand` and `hopper-hop` on a planar Rapier one-legged hopper.
//!
//! The model is the suite's `hopper.xml` (see `crate::physics::models::dmc_hopper`). Reset
//! randomizes every limited hinge within its range and the root pitch in `[-pi, pi)`, as the suite
//! does, then lifts the body clear of the ground where it would start inside it. The observation
//! is the suite's `position` (`qpos[1:]`: torso height offset, pitch and the four hinges, 6),
//! `velocity` (`qvel`, 7) and `touch` (`log1p` of the normal ground force inside the toe and heel
//! sites, 2). Both tasks gate on `standing = 1` while the torso's center of mass is at least
//! `stand_height` (0.6 m) and at most 2 m above the foot's, else `0`. Hopper-stand pays
//! `standing * (4 + small_control) / 5` with `small_control` the mean of `tolerance(u,
//! margin=1, "quadratic", 0)`; hopper-hop pays `standing * tolerance(v, (hop_speed, inf),
//! hop_speed / 2, "linear", 0.5)` of the whole body's forward center-of-mass velocity
//! (`hop_speed` 2 m/s).
//! Neither task terminates; 1,000 steps of 0.02 s. Touch counts ground contacts only (the suite's
//! sensor would also count a foot-on-body contact inside a site).

use rand::rngs::StdRng;

use super::rewards::{LibmMath, Sigmoid, tolerance};
use crate::physics::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Transition, randomized_joints,
    task_params, task_state,
};
use crate::physics::models::{self, DMC_HOPPER_HEEL, DMC_HOPPER_TOE, DMC_HOPPER_TOUCH_RADIUS};
use crate::physics::planar::{Model, PlanarSim};

/// Registration ID of the suite's hopper standing task.
pub const HOPPER_STAND_ID: &str = "rs/control_suite/hopper_stand";
/// Registration ID of the suite's hopper hopping task.
pub const HOPPER_HOP_ID: &str = "rs/control_suite/hopper_hop";

/// Highest rewarded torso-over-foot height.
const STAND_CEILING: f64 = 2.0;
const TORSO: usize = 0;
const FOOT: usize = 4;

task_params! {
    /// Hopper-stand reward parameters.
    HopperStandParams {
        /// Least torso-over-foot height that counts as standing.
        stand_height: f64 = (F64, 0.6, (0.2, 1.0), (0.5, 0.7), Dynamic, "least torso-over-foot height that counts as standing"),
    }
}

task_params! {
    /// Hopper-hop reward parameters.
    HopperHopParams {
        /// Forward speed at which the hopping term saturates.
        hop_speed: f64 = (F64, 2.0, (0.1, 10.0), (1.0, 3.0), Dynamic, "forward speed at which the hopping term saturates"),
        /// Least torso-over-foot height that counts as standing.
        stand_height: f64 = (F64, 0.6, (0.2, 1.0), (0.5, 0.7), Dynamic, "least torso-over-foot height that counts as standing"),
    }
}

task_state! {
    /// Hopper generalized coordinates: root slides (the torso's offset from its reference pose)
    /// and pitch, then the waist, hip, knee and ankle hinges.
    HopperSuiteState, 7,
    ["rootx", "rootz", "rooty", "waist", "hip", "knee", "ankle"]
}

/// The hopper-stand task marker; see [`HopperStandEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HopperStand;
/// The hopper-hop task marker; see [`HopperHopEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HopperHop;

/// DeepMind Control hopper-stand: four hinges in `[-1, 1]`, 15-value observation, reward in
/// `[0, 1]`.
pub type HopperStandEnv = LocomotionEnv<HopperStand>;
/// Construction options for [`HopperStandEnv`].
pub type HopperStandConfig = LocomotionConfig<HopperStand>;
/// DeepMind Control hopper-hop: hopper-stand rewarded for hopping forward instead.
pub type HopperHopEnv = LocomotionEnv<HopperHop>;
/// Construction options for [`HopperHopEnv`].
pub type HopperHopConfig = LocomotionConfig<HopperHop>;

/// Torso center of mass height above the foot's.
fn height(sim: &PlanarSim) -> f64 {
    sim.link_motion(TORSO).0[1] - sim.link_motion(FOOT).0[1]
}

/// `log1p` of the normal ground force inside the toe and heel sites (`[toe, heel]`).
fn touch(model: &Model, sim: &PlanarSim) -> [f64; 2] {
    let pose = sim.pose(FOOT);
    let sites = [pose.apply(DMC_HOPPER_TOE), pose.apply(DMC_HOPPER_HEEL)];
    let mut forces = [0.0, 0.0];
    debug_assert_eq!(model.links[FOOT].name, "foot");
    for (point, force) in sim.ground_contacts(FOOT) {
        for (site, total) in sites.iter().zip(&mut forces) {
            if libm::hypot(point[0] - site[0], point[1] - site[1]) <= DMC_HOPPER_TOUCH_RADIUS {
                *total += force;
            }
        }
    }
    [libm::log1p(forces[0]), libm::log1p(forces[1])]
}

fn observation(model: &Model, sim: &PlanarSim) -> Vec<f64> {
    let mut obs = sim.qpos(model)[1..].to_vec();
    obs.extend(sim.qvel(model));
    obs.extend(touch(model, sim));
    obs
}

fn bounds(model: &Model) -> Vec<(f32, f32)> {
    let mut bounds = vec![(f32::NEG_INFINITY, f32::INFINITY); 2 * model.nq() - 1];
    bounds.extend([(0.0, f32::INFINITY); 2]);
    bounds
}

fn standing(sim: &PlanarSim, stand_height: f64) -> (f64, f64) {
    let height = height(sim);
    let standing = tolerance::<LibmMath>(
        height,
        (stand_height, STAND_CEILING),
        0.0,
        Sigmoid::Gaussian,
        0.1,
    );
    (height, standing)
}

fn qpos_from_observation(model: &Model, obs: &[f32]) -> Option<Vec<f64>> {
    if obs.len() != 2 * model.nq() + 1 {
        return None;
    }
    let mut qpos = vec![0.0];
    qpos.extend(obs[..model.nq() - 1].iter().map(|v| f64::from(*v)));
    Some(qpos)
}

macro_rules! hopper_task {
    ($task:ty, $params:ty, $id:expr, $name:literal, |$p:ident, $sim:ident, $model:ident, $ctrl:ident, $standing:ident| $reward:expr) => {
        impl LocomotionTask for $task {
            type Params = $params;
            type State = HopperSuiteState;
            type Mechanism = Model;

            const ID: &'static str = $id;
            const NAME: &'static str = $name;
            const MAX_EPISODE_STEPS: u64 = 1000;
            const FRAME_SKIP: usize = 8;
            const SUBSTEP_DT: f64 = 0.0025;
            // Release-build cloud-host timing, 2026-11-04; not a reference-host record.
            const LANE_STEP_NS: u64 = 100_000;
            const RENDER_SIZE: (usize, usize) = (320, 240);
            const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
            const VIEW: (f64, f64) = (-0.25, 1.75);

            fn model(_params: &Self::Params) -> Model {
                models::dmc_hopper()
            }

            fn sample(_params: &Self::Params, model: &Model, rng: &mut StdRng) -> Self::State {
                let qpos = randomized_joints(model, rng);
                HopperSuiteState::new(qpos.try_into().expect("seven coordinates"), [0.0; 7])
            }

            fn observation(_params: &Self::Params, model: &Model, sim: &PlanarSim) -> Vec<f64> {
                observation(model, sim)
            }

            fn observation_bounds(_params: &Self::Params, model: &Model) -> Vec<(f32, f32)> {
                bounds(model)
            }

            fn transition(
                $p: &Self::Params,
                $model: &Model,
                _before: &Before,
                $sim: &PlanarSim,
                $ctrl: &[f64],
            ) -> Transition {
                // Not every task reads every input.
                let _ = (&$ctrl, &$model);
                let (height, $standing) = standing($sim, $p.stand_height);
                let (_, velocity) = $sim.center_of_mass($model);
                let mut info = gymnasium_core::Info::new();
                info.insert("height", height);
                info.insert("speed", velocity[0]);
                Transition {
                    reward: $reward,
                    terminated: false,
                    info,
                }
            }

            fn qpos_from_observation(
                _params: &Self::Params,
                model: &Model,
                obs: &[f32],
            ) -> Option<Vec<f64>> {
                qpos_from_observation(model, obs)
            }
        }
    };
}

hopper_task!(
    HopperStand,
    HopperStandParams,
    HOPPER_STAND_ID,
    "HopperStand",
    |params, sim, model, ctrl, standing| {
        let small_control = ctrl
            .iter()
            .map(|u| tolerance::<LibmMath>(*u, (0.0, 0.0), 1.0, Sigmoid::Quadratic, 0.0))
            .sum::<f64>()
            / ctrl.len() as f64;
        standing * (small_control + 4.0) / 5.0
    }
);
hopper_task!(
    HopperHop,
    HopperHopParams,
    HOPPER_HOP_ID,
    "HopperHop",
    |params, sim, model, ctrl, standing| {
        let (_, velocity) = sim.center_of_mass(model);
        let hopping = tolerance::<LibmMath>(
            velocity[0],
            (params.hop_speed, f64::INFINITY),
            params.hop_speed / 2.0,
            Sigmoid::Linear,
            0.5,
        );
        standing * hopping
    }
);
