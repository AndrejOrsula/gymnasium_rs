//! DeepMind Control Suite `cartpole-two_poles` and `cartpole-three_poles` on the analytic planar
//! solver.
//!
//! The suite's cart-pole with two or three 1 m poles chained tip to hinge (see
//! `crate::physics::chain_models::dmc_cartpole`); both are swing-up tasks with the smooth reward.
//! Reset follows the suite: the cart at `0.01 * N(0, 1)`, the first hinge at `pi + 0.01 * N(0,
//! 1)` (hanging), every further hinge at `0.1 * N(0, 1)`, and every rate at `0.01 * N(0, 1)`.
//! The observation is the suite's `position` (the cart, then each pole's `zz` and `xz` rotation
//! entries: the cosine and sine of its absolute angle from upright) then `velocity` (every rate).
//! The reward is `mean(upright) * small_control * small_velocity * centered`, where `upright =
//! (1 + cos) / 2` per pole, `centered = (1 + tolerance(x, margin=centered_margin)) / 2`,
//! `small_control = (4 + tolerance(u, margin=1, "quadratic", 0)) / 5` and `small_velocity = (1 +
//! min tolerance(hinge rates, margin=velocity_margin)) / 2`. Neither task terminates; 1,000 steps
//! of 0.01 s, one fourth-order Runge-Kutta step each, as `cartpole.xml` integrates.

use rand::rngs::StdRng;

use super::rewards::{LibmMath, Sigmoid, tolerance};
use crate::physics::chain::{Chain, ChainSim};
use crate::physics::chain_models::{self, CARTPOLE_RAIL_HEIGHT};
use crate::physics::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, TaskState, Transition,
    standard_normal, task_params, task_state,
};

/// Registration ID of the suite's two-pole cart-pole swing-up.
pub const CARTPOLE_TWO_POLES_ID: &str = "rs/control_suite/cartpole_two_poles";
/// Registration ID of the suite's three-pole cart-pole swing-up.
pub const CARTPOLE_THREE_POLES_ID: &str = "rs/control_suite/cartpole_three_poles";

macro_rules! poles_params {
    ($name:ident, $doc:literal) => {
        task_params! {
            #[doc = $doc]
            $name {
                /// Cart offset at which the centering term falls to 0.1 (before its averaging).
                centered_margin: f64 = (F64, 2.0, (0.1, 10.0), (1.0, 3.0), Dynamic, "cart offset at which the centering term falls to 0.1"),
                /// Hinge rate at which the small-velocity term falls to 0.1 (before its averaging).
                velocity_margin: f64 = (F64, 5.0, (0.1, 50.0), (3.0, 8.0), Dynamic, "hinge rate at which the small-velocity term falls to 0.1"),
            }
        }
    };
}

poles_params!(
    CartpoleTwoPolesParams,
    "Two-pole cart-pole reward parameters."
);
poles_params!(
    CartpoleThreePolesParams,
    "Three-pole cart-pole reward parameters."
);

task_state! {
    /// Two-pole cart-pole generalized coordinates: the slider then both hinges (zero upright,
    /// each relative to its parent).
    CartpoleTwoPolesState, 3,
    ["slider", "hinge_1", "hinge_2"]
}

task_state! {
    /// Three-pole cart-pole generalized coordinates: the slider then the three hinges (zero
    /// upright, each relative to its parent).
    CartpoleThreePolesState, 4,
    ["slider", "hinge_1", "hinge_2", "hinge_3"]
}

/// The two-pole task marker; see [`CartpoleTwoPolesEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CartpoleTwoPoles;
/// The three-pole task marker; see [`CartpoleThreePolesEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CartpoleThreePoles;

/// DeepMind Control cartpole-two_poles: one cart force in `[-1, 1]`, 8-value observation, reward
/// in `[0, 1]`.
pub type CartpoleTwoPolesEnv = LocomotionEnv<CartpoleTwoPoles>;
/// Construction options for [`CartpoleTwoPolesEnv`].
pub type CartpoleTwoPolesConfig = LocomotionConfig<CartpoleTwoPoles>;
/// DeepMind Control cartpole-three_poles: one cart force in `[-1, 1]`, 11-value observation,
/// reward in `[0, 1]`.
pub type CartpoleThreePolesEnv = LocomotionEnv<CartpoleThreePoles>;
/// Construction options for [`CartpoleThreePolesEnv`].
pub type CartpoleThreePolesConfig = LocomotionConfig<CartpoleThreePoles>;

fn sample(poles: usize, rng: &mut StdRng) -> (Vec<f64>, Vec<f64>) {
    let mut qpos = vec![0.01 * standard_normal(rng)];
    qpos.push(std::f64::consts::PI + 0.01 * standard_normal(rng));
    for _ in 1..poles {
        qpos.push(0.1 * standard_normal(rng));
    }
    let qvel = (0..=poles).map(|_| 0.01 * standard_normal(rng)).collect();
    (qpos, qvel)
}

/// Each pole's absolute angle from upright (MuJoCo's pitch about `+y`).
fn absolute_angles(qpos: &[f64]) -> Vec<f64> {
    qpos[1..]
        .iter()
        .scan(0.0, |sum, hinge| {
            *sum += hinge;
            Some(*sum)
        })
        .collect()
}

fn observation(sim: &ChainSim) -> Vec<f64> {
    let mut obs = vec![sim.qpos[0]];
    for angle in absolute_angles(&sim.qpos) {
        // `zz = cos` and `xz = sin` of a turn about `+y`.
        obs.extend([libm::cos(angle), libm::sin(angle)]);
    }
    obs.extend(&sim.qvel);
    obs
}

fn bounds(poles: usize) -> Vec<(f32, f32)> {
    let mut bounds = vec![(f32::NEG_INFINITY, f32::INFINITY)];
    bounds.extend(vec![(-1.0, 1.0); 2 * poles]);
    bounds.extend(vec![(f32::NEG_INFINITY, f32::INFINITY); poles + 1]);
    bounds
}

fn transition(
    sim: &ChainSim,
    ctrl: &[f64],
    centered_margin: f64,
    velocity_margin: f64,
) -> Transition {
    let cosines: Vec<f64> = absolute_angles(&sim.qpos)
        .into_iter()
        .map(libm::cos)
        .collect();
    let upright = cosines.iter().map(|c| (c + 1.0) / 2.0).sum::<f64>() / cosines.len() as f64;
    let centered = f64::midpoint(
        1.0,
        tolerance::<LibmMath>(
            sim.qpos[0],
            (0.0, 0.0),
            centered_margin,
            Sigmoid::Gaussian,
            0.1,
        ),
    );
    let small_control =
        (4.0 + tolerance::<LibmMath>(ctrl[0], (0.0, 0.0), 1.0, Sigmoid::Quadratic, 0.0)) / 5.0;
    let slowest = sim.qvel[1..]
        .iter()
        .map(|rate| {
            tolerance::<LibmMath>(*rate, (0.0, 0.0), velocity_margin, Sigmoid::Gaussian, 0.1)
        })
        .fold(f64::INFINITY, f64::min);
    let small_velocity = f64::midpoint(1.0, slowest);
    let mut info = gymnasium_core::Info::new();
    info.insert("upright", upright);
    info.insert("cart_position", sim.qpos[0]);
    Transition {
        reward: upright * small_control * small_velocity * centered,
        terminated: false,
        info,
    }
}

/// The pose an observation encodes: the cart, then each hinge as the difference of its pole's
/// absolute angle and its parent's.
fn qpos_from_observation(poles: usize, obs: &[f32]) -> Option<Vec<f64>> {
    if obs.len() != 3 * poles + 2 {
        return None;
    }
    let mut qpos = vec![f64::from(obs[0])];
    let mut previous = 0.0;
    for pole in 0..poles {
        let (cos, sin) = (f64::from(obs[1 + 2 * pole]), f64::from(obs[2 + 2 * pole]));
        if (libm::hypot(cos, sin) - 1.0).abs() > 1.0e-5 {
            return None;
        }
        let angle = libm::atan2(sin, cos);
        qpos.push(crate::physics::planar::wrap(angle - previous));
        previous = angle;
    }
    Some(qpos)
}

macro_rules! poles_task {
    ($task:ty, $params:ty, $state:ident, $id:expr, $name:literal, $poles:literal, $lane_ns:literal, $view:expr) => {
        impl LocomotionTask for $task {
            type Params = $params;
            type State = $state;
            type Mechanism = Chain;

            const ID: &'static str = $id;
            const NAME: &'static str = $name;
            const MAX_EPISODE_STEPS: u64 = 1000;
            const FRAME_SKIP: usize = 1;
            const SUBSTEP_DT: f64 = 0.01;
            // Release-build cloud-host timing, 2026-11-04; not a reference-host record.
            const LANE_STEP_NS: u64 = $lane_ns;
            const RENDER_SIZE: (usize, usize) = (320, 240);
            const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
            const VIEW: (f64, f64) = $view;

            fn model(_params: &Self::Params) -> Chain {
                chain_models::dmc_cartpole($poles)
            }

            fn sample(_params: &Self::Params, _model: &Chain, rng: &mut StdRng) -> Self::State {
                let (qpos, qvel) = sample($poles, rng);
                <$state as TaskState>::from_slices(&qpos, &qvel).expect("one rate per coordinate")
            }

            fn observation(_params: &Self::Params, _model: &Chain, sim: &ChainSim) -> Vec<f64> {
                observation(sim)
            }

            fn observation_bounds(_params: &Self::Params, _model: &Chain) -> Vec<(f32, f32)> {
                bounds($poles)
            }

            fn transition(
                params: &Self::Params,
                _model: &Chain,
                _before: &Before,
                sim: &ChainSim,
                ctrl: &[f64],
            ) -> Transition {
                transition(sim, ctrl, params.centered_margin, params.velocity_margin)
            }

            fn qpos_from_observation(
                _params: &Self::Params,
                _model: &Chain,
                obs: &[f32],
            ) -> Option<Vec<f64>> {
                qpos_from_observation($poles, obs)
            }
        }
    };
}

poles_task!(
    CartpoleTwoPoles,
    CartpoleTwoPolesParams,
    CartpoleTwoPolesState,
    CARTPOLE_TWO_POLES_ID,
    "CartpoleTwoPoles",
    2,
    4_600,
    (CARTPOLE_RAIL_HEIGHT - 2.2, CARTPOLE_RAIL_HEIGHT + 2.2)
);
poles_task!(
    CartpoleThreePoles,
    CartpoleThreePolesParams,
    CartpoleThreePolesState,
    CARTPOLE_THREE_POLES_ID,
    "CartpoleThreePoles",
    3,
    5_800,
    (CARTPOLE_RAIL_HEIGHT - 3.2, CARTPOLE_RAIL_HEIGHT + 3.2)
);
