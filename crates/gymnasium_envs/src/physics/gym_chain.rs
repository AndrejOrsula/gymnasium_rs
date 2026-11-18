//! The contact-free Gymnasium MuJoCo task Swimmer on this crate's analytic planar multibody
//! solver (`super::chain`).
//!
//! It follows the Gymnasium task of the same name (the `v4` definitions) for its model, action
//! and observation layout, reward, termination, reset noise and decision interval. The dynamics
//! are reduced-coordinate rigid-body equations with MuJoCo's RK4 integrator at each file's own
//! timestep, damping, armature and inertia-box fluid model; joint limits are soft springs rather than MuJoCo's constraint
//! solver, so there is no trajectory-parity claim. The ID carries no version suffix.

use gymnasium_core::Info;
use rand::rngs::StdRng;

use super::chain::{Chain, ChainSim};
use super::chain_models;
use super::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Transition, task_params, task_state,
};

/// Registration ID of the three-segment viscous swimmer.
pub const SWIMMER_ID: &str = "rs/physics/swimmer";

const INFINITE: (f32, f32) = (f32::NEG_INFINITY, f32::INFINITY);

task_params! {
    /// Swimmer reward and reset parameters (Gymnasium's `v4` keyword arguments).
    SwimmerParams {
        /// Weight of the forward-velocity reward.
        forward_reward_weight: f64 = (F64, 1.0, (0.0, 10.0), (0.5, 2.0), Dynamic, "weight of the forward-velocity reward"),
        /// Weight of the squared-action cost.
        ctrl_cost_weight: f64 = (F64, 1.0e-4, (0.0, 1.0), (0.0, 0.001), Dynamic, "weight of the squared-action cost"),
        /// Half-width of the uniform reset noise on coordinates and rates.
        reset_noise_scale: f64 = (F64, 0.1, (0.0, 0.5), (0.0, 0.2), Dynamic, "half-width of the uniform reset noise"),
    }
}

task_state! {
    /// Swimmer generalized coordinates: root slides and rotation, then both segment hinges.
    SwimmerState, 5,
    ["slider1", "slider2", "free_body_rot", "motor1_rot", "motor2_rot"]
}

/// The Swimmer task marker; see [`SwimmerEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Swimmer;

/// Three-segment swimmer in a viscous fluid: two hinges in `[-1, 1]` (gear 150); observation
/// `qpos[2:]` (3) then `qvel` (5); reward `forward_reward_weight * x_velocity - ctrl_cost_weight
/// * |a|^2`; never terminates; 1000-step limit at 0.04 s per step.
pub type SwimmerEnv = LocomotionEnv<Swimmer>;
/// Construction options for [`SwimmerEnv`].
pub type SwimmerConfig = LocomotionConfig<Swimmer>;

/// Gymnasium's uniform reset: each coordinate, then each rate, plus `U(-scale, scale)`.
fn uniform_reset(nq: usize, scale: f64, rng: &mut StdRng) -> (Vec<f64>, Vec<f64>) {
    let qpos = (0..nq)
        .map(|_| super::locomotion::uniform_noise(rng, scale))
        .collect();
    let qvel = (0..nq)
        .map(|_| super::locomotion::uniform_noise(rng, scale))
        .collect();
    (qpos, qvel)
}

impl LocomotionTask for Swimmer {
    type Params = SwimmerParams;
    type State = SwimmerState;
    type Mechanism = Chain;

    const ID: &'static str = SWIMMER_ID;
    const NAME: &'static str = "Swimmer";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 4;
    const SUBSTEP_DT: f64 = 0.01;
    // Release-build cloud-host timing, 2026-11-03; not a reference-host record.
    const LANE_STEP_NS: u64 = 27_000;
    const RENDER_SIZE: (usize, usize) = (480, 480);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (None, None);
    const VIEW: (f64, f64) = (-2.0, 2.0);

    fn model(_params: &Self::Params) -> Chain {
        chain_models::swimmer()
    }

    fn sample(params: &Self::Params, model: &Chain, rng: &mut StdRng) -> Self::State {
        let (qpos, qvel) = uniform_reset(model.nq(), params.reset_noise_scale, rng);
        SwimmerState::new(
            qpos.try_into().expect("five coordinates"),
            qvel.try_into().expect("five rates"),
        )
    }

    fn observation(_params: &Self::Params, _model: &Chain, sim: &ChainSim) -> Vec<f64> {
        let mut obs = sim.qpos[2..].to_vec();
        obs.extend(&sim.qvel);
        obs
    }

    fn observation_bounds(_params: &Self::Params, _model: &Chain) -> Vec<(f32, f32)> {
        vec![INFINITE; 8]
    }

    fn transition(
        params: &Self::Params,
        _model: &Chain,
        before: &Before,
        sim: &ChainSim,
        ctrl: &[f64],
    ) -> Transition {
        let dt = SwimmerEnv::dt();
        let (x, y) = (sim.qpos[0], sim.qpos[1]);
        let x_velocity = (x - before.qpos[0]) / dt;
        let y_velocity = (y - before.qpos[1]) / dt;
        let forward = params.forward_reward_weight * x_velocity;
        let control = params.ctrl_cost_weight * ctrl.iter().map(|u| u * u).sum::<f64>();
        let mut info = Info::new();
        info.insert("x_position", x);
        info.insert("y_position", y);
        info.insert("distance_from_origin", libm::hypot(x, y));
        info.insert("x_velocity", x_velocity);
        info.insert("y_velocity", y_velocity);
        info.insert("reward_fwd", forward);
        info.insert("reward_ctrl", -control);
        info.insert("forward_reward", forward);
        Transition {
            reward: forward - control,
            terminated: false,
            info,
        }
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        _model: &Chain,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        if obs.len() != 8 {
            return None;
        }
        let mut qpos = vec![0.0, 0.0];
        qpos.extend(obs[..3].iter().map(|v| f64::from(*v)));
        Some(qpos)
    }
}
