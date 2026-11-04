//! The contact-free Gymnasium MuJoCo tasks, InvertedPendulum, InvertedDoublePendulum and
//! Swimmer, on this crate's analytic planar multibody solver (`super::chain`).
//!
//! Each follows the Gymnasium task of the same name (the `v4` definitions) for its model, action
//! and observation layout, reward, termination, reset noise and decision interval. The dynamics
//! are reduced-coordinate rigid-body equations with MuJoCo's RK4 integrator at each file's own
//! timestep, damping, armature and inertia-box fluid model; joint limits are soft springs rather than MuJoCo's constraint
//! solver, so there is no trajectory-parity claim. The IDs carry no version suffix.

use gymnasium_core::{GymnasiumError, GymnasiumResult, Info};
use rand::rngs::StdRng;

use super::chain::{Chain, ChainSim};
use super::chain_models::{self, IDP_TIP};
use super::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Transition, standard_normal,
    task_params, task_state, uniform_noise,
};

/// Registration ID of the cart-pole balancing task with a continuous force.
pub const INVERTED_PENDULUM_ID: &str = "rs/physics/inverted_pendulum";
/// Registration ID of the cart and two-pole balancing task.
pub const INVERTED_DOUBLE_PENDULUM_ID: &str = "rs/physics/inverted_double_pendulum";
/// Registration ID of the three-segment viscous swimmer.
pub const SWIMMER_ID: &str = "rs/physics/swimmer";

const INFINITE: (f32, f32) = (f32::NEG_INFINITY, f32::INFINITY);
/// Gymnasium's clip on InvertedDoublePendulum's rates and constraint forces.
const IDP_CLIP: f64 = 10.0;

task_params! {
    /// InvertedPendulum reset parameters.
    InvertedPendulumParams {
        /// Half-width of the uniform reset noise on coordinates and rates.
        reset_noise_scale: f64 = (F64, 0.01, (0.0, 0.1), (0.0, 0.02), Dynamic, "half-width of the uniform reset noise"),
        /// Largest healthy absolute pole angle.
        healthy_angle_bound: f64 = (F64, 0.2, (0.01, 1.5), (0.1, 0.3), Dynamic, "largest healthy absolute pole angle"),
    }
}

task_state! {
    /// InvertedPendulum generalized coordinates: cart slider, then pole hinge.
    InvertedPendulumState, 2,
    ["slider", "hinge"]
}

task_params! {
    /// InvertedDoublePendulum reward and reset parameters.
    InvertedDoublePendulumParams {
        /// Reward for each step (Gymnasium's `alive_bonus`).
        healthy_reward: f64 = (F64, 10.0, (0.0, 100.0), (5.0, 15.0), Dynamic, "reward for each step before the distance and velocity penalties"),
        /// Scale of the uniform position and Gaussian velocity reset noise.
        reset_noise_scale: f64 = (F64, 0.1, (0.0, 0.5), (0.0, 0.2), Dynamic, "scale of the reset noise"),
    }
}

task_state! {
    /// InvertedDoublePendulum generalized coordinates: cart slider, then both pole hinges.
    InvertedDoublePendulumState, 3,
    ["slider", "hinge", "hinge2"]
}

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

/// The InvertedPendulum task marker; see [`InvertedPendulumEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct InvertedPendulum;
/// The InvertedDoublePendulum task marker; see [`InvertedDoublePendulumEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct InvertedDoublePendulum;
/// The Swimmer task marker; see [`SwimmerEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Swimmer;

/// Cart-pole with a continuous force: one action in `[-3, 3]` (gear 100); observation `qpos`
/// then `qvel` (4); reward 1 per step; terminates once the pole leaves `healthy_angle_bound`;
/// 1000-step limit at 0.04 s per step.
pub type InvertedPendulumEnv = LocomotionEnv<InvertedPendulum>;
/// Construction options for [`InvertedPendulumEnv`].
pub type InvertedPendulumConfig = LocomotionConfig<InvertedPendulum>;
/// Cart and two poles: one action in `[-1, 1]` (gear 500); observation `[x, sin q1, sin q2,
/// cos q1, cos q2]`, rates and slider/hinge constraint forces both clipped to `[-10, 10]` (11);
/// reward `healthy_reward - 0.01 x_tip^2 - (z_tip - 2)^2 - 1e-3 w1^2 - 5e-3 w2^2`; terminates
/// once the tip drops to 1 m; 1000-step limit at 0.05 s per step.
pub type InvertedDoublePendulumEnv = LocomotionEnv<InvertedDoublePendulum>;
/// Construction options for [`InvertedDoublePendulumEnv`].
pub type InvertedDoublePendulumConfig = LocomotionConfig<InvertedDoublePendulum>;
/// Three-segment swimmer in a viscous fluid: two hinges in `[-1, 1]` (gear 150); observation
/// `qpos[2:]` (3) then `qvel` (5); reward `forward_reward_weight * x_velocity - ctrl_cost_weight
/// * |a|^2`; never terminates; 1000-step limit at 0.04 s per step.
pub type SwimmerEnv = LocomotionEnv<Swimmer>;
/// Construction options for [`SwimmerEnv`].
pub type SwimmerConfig = LocomotionConfig<Swimmer>;

/// Gymnasium's uniform reset: each coordinate, then each rate, plus `U(-scale, scale)`.
fn uniform_reset(nq: usize, scale: f64, rng: &mut StdRng) -> (Vec<f64>, Vec<f64>) {
    let qpos = (0..nq).map(|_| uniform_noise(rng, scale)).collect();
    let qvel = (0..nq).map(|_| uniform_noise(rng, scale)).collect();
    (qpos, qvel)
}

/// Exact (unit-norm) sine and cosine read back from an observation, as an angle.
fn angle_from(sin: f32, cos: f32) -> Option<f64> {
    let (sin, cos) = (f64::from(sin), f64::from(cos));
    ((libm::hypot(sin, cos) - 1.0).abs() <= 1.0e-5).then(|| libm::atan2(sin, cos))
}

impl LocomotionTask for InvertedPendulum {
    type Params = InvertedPendulumParams;
    type State = InvertedPendulumState;
    type Mechanism = Chain;

    const ID: &'static str = INVERTED_PENDULUM_ID;
    const NAME: &'static str = "InvertedPendulum";
    const MAX_EPISODE_STEPS: u64 = 1000;
    // `inverted_pendulum.xml`'s 0.02 s timestep, two per decision.
    const FRAME_SKIP: usize = 2;
    const SUBSTEP_DT: f64 = 0.02;
    // Release-build cloud-host timing, 2026-11-04; not a reference-host record.
    const LANE_STEP_NS: u64 = 6_000;
    const RENDER_SIZE: (usize, usize) = (480, 480);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(0.0), Some(1.0));
    const VIEW: (f64, f64) = (-1.0, 1.2);
    const ACTION_BOUND: f32 = 3.0;

    fn model(_params: &Self::Params) -> Chain {
        chain_models::inverted_pendulum()
    }

    fn sample(params: &Self::Params, model: &Chain, rng: &mut StdRng) -> Self::State {
        let (qpos, qvel) = uniform_reset(model.nq(), params.reset_noise_scale, rng);
        InvertedPendulumState::new(
            qpos.try_into().expect("two coordinates"),
            qvel.try_into().expect("two rates"),
        )
    }

    fn observation(_params: &Self::Params, _model: &Chain, sim: &ChainSim) -> Vec<f64> {
        let mut obs = sim.qpos.clone();
        obs.extend(&sim.qvel);
        obs
    }

    fn observation_bounds(_params: &Self::Params, _model: &Chain) -> Vec<(f32, f32)> {
        vec![INFINITE; 4]
    }

    fn transition(
        params: &Self::Params,
        _model: &Chain,
        _before: &Before,
        sim: &ChainSim,
        _ctrl: &[f64],
    ) -> Transition {
        Transition {
            reward: 1.0,
            terminated: sim.qpos[1].abs() > params.healthy_angle_bound,
            info: Info::new(),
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

impl LocomotionTask for InvertedDoublePendulum {
    type Params = InvertedDoublePendulumParams;
    type State = InvertedDoublePendulumState;
    type Mechanism = Chain;

    const ID: &'static str = INVERTED_DOUBLE_PENDULUM_ID;
    const NAME: &'static str = "InvertedDoublePendulum";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 5;
    const SUBSTEP_DT: f64 = 0.01;
    // Release-build cloud-host timing, 2026-11-03; not a reference-host record.
    const LANE_STEP_NS: u64 = 20_000;
    const RENDER_SIZE: (usize, usize) = (480, 480);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (None, None);
    const VIEW: (f64, f64) = (-0.9, 1.5);

    fn model(_params: &Self::Params) -> Chain {
        chain_models::inverted_double_pendulum()
    }

    fn sample(params: &Self::Params, model: &Chain, rng: &mut StdRng) -> Self::State {
        let scale = params.reset_noise_scale;
        let qpos: Vec<f64> = (0..model.nq()).map(|_| uniform_noise(rng, scale)).collect();
        let qvel: Vec<f64> = (0..model.nq())
            .map(|_| scale * standard_normal(rng))
            .collect();
        InvertedDoublePendulumState::new(
            qpos.try_into().expect("three coordinates"),
            qvel.try_into().expect("three rates"),
        )
    }

    fn observation(_params: &Self::Params, model: &Chain, sim: &ChainSim) -> Vec<f64> {
        let q = &sim.qpos;
        let mut obs = vec![
            q[0],
            libm::sin(q[1]),
            libm::sin(q[2]),
            libm::cos(q[1]),
            libm::cos(q[2]),
        ];
        obs.extend(sim.qvel.iter().map(|v| v.clamp(-IDP_CLIP, IDP_CLIP)));
        obs.extend(
            sim.constraint_forces(model)
                .into_iter()
                .map(|f| f.clamp(-IDP_CLIP, IDP_CLIP)),
        );
        obs
    }

    fn observation_bounds(_params: &Self::Params, _model: &Chain) -> Vec<(f32, f32)> {
        let clip = (-IDP_CLIP as f32, IDP_CLIP as f32);
        let mut bounds = vec![INFINITE, (-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)];
        bounds.extend([clip; 6]);
        bounds
    }

    fn transition(
        params: &Self::Params,
        model: &Chain,
        _before: &Before,
        sim: &ChainSim,
        _ctrl: &[f64],
    ) -> Transition {
        let [x, z] = model.point(&sim.qpos, 2, IDP_TIP);
        let distance_penalty = 0.01 * x * x + (z - 2.0) * (z - 2.0);
        let (v1, v2) = (sim.qvel[1], sim.qvel[2]);
        let velocity_penalty = 1.0e-3 * v1 * v1 + 5.0e-3 * v2 * v2;
        let mut info = Info::new();
        info.insert("tip_height", z);
        info.insert("distance_penalty", distance_penalty);
        info.insert("velocity_penalty", velocity_penalty);
        Transition {
            reward: params.healthy_reward - distance_penalty - velocity_penalty,
            terminated: z <= 1.0,
            info,
        }
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        _model: &Chain,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        if obs.len() != 11 {
            return None;
        }
        Some(vec![
            f64::from(obs[0]),
            angle_from(obs[1], obs[3])?,
            angle_from(obs[2], obs[4])?,
        ])
    }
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

/// Refuse a state whose frozen coordinates move (shared by the tasks with targets).
pub(crate) fn frozen_rates_are_zero(
    name: &str,
    model: &Chain,
    qvel: &[f64],
) -> GymnasiumResult<()> {
    for (joint, rate) in model.joints().zip(qvel) {
        if joint.frozen && *rate != 0.0 {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "{name} initial_state {}_vel must be 0 (the target does not move), got {rate}",
                joint.name
            )));
        }
    }
    Ok(())
}
