//! The planar Gymnasium locomotion tasks, HalfCheetah, Hopper and Walker2d, on the Rapier 2D
//! solver.
//!
//! Each follows the Gymnasium MuJoCo task of the same name (the `v4` definitions) for its model,
//! action and observation layout, reward terms, health and termination rules, reset noise and
//! decision interval. The dynamics are this crate's Rapier impulse-joint simulation of the same
//! morphology (see `super::planar`), so returns are comparable in kind but not in value: there
//! is no MuJoCo trajectory-parity claim. Observations exclude `rootx`, as in Gymnasium. Step info
//! carries `v4`'s keys (HalfCheetah's include `reward_run` and `reward_ctrl`) and, for Hopper and
//! Walker2d, `v5`'s reward terms (`reward_forward`, `reward_ctrl`, `reward_survive`) as well. The
//! control cost prices the action as given, as Gymnasium prices `data.ctrl`, while the actuators
//! see it clipped. The IDs carry no version suffix.

use gymnasium_core::Info;
use rand::rngs::StdRng;
use std::f64::consts as f64_consts;

use super::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Transition, task_params, task_state,
};
use super::models;
use super::planar::{Model, PlanarSim};

/// Registration ID of the planar cheetah running task.
pub const HALF_CHEETAH_ID: &str = "rs/physics/half_cheetah";
/// Registration ID of the one-legged hopping task.
pub const HOPPER_ID: &str = "rs/physics/hopper";
/// Registration ID of the planar biped walking task.
pub const WALKER2D_ID: &str = "rs/physics/walker2d";

/// Gymnasium's velocity clip for Hopper and Walker2d observations.
const VELOCITY_CLIP: f64 = 10.0;
const INFINITE_BOUNDS: (f32, f32) = (f32::NEG_INFINITY, f32::INFINITY);

task_params! {
    /// HalfCheetah reward and reset parameters (Gymnasium's `v4` keyword arguments).
    HalfCheetahParams {
        /// Weight of the forward-velocity reward.
        forward_reward_weight: f64 = (F64, 1.0, (0.0, 10.0), (0.5, 2.0), Dynamic, "weight of the forward-velocity reward"),
        /// Weight of the squared-action cost.
        ctrl_cost_weight: f64 = (F64, 0.1, (0.0, 10.0), (0.0, 0.5), Dynamic, "weight of the squared-action cost"),
        /// Scale of the uniform position and Gaussian velocity reset noise.
        reset_noise_scale: f64 = (F64, 0.1, (0.0, 1.0), (0.0, 0.2), Dynamic, "scale of the reset noise"),
    }
}

task_state! {
    /// HalfCheetah generalized coordinates: root slides and pitch, then the six leg hinges.
    HalfCheetahState, 9,
    ["rootx", "rootz", "rooty", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"]
}

task_params! {
    /// Hopper reward, health and reset parameters (Gymnasium's `v4` keyword arguments).
    HopperParams {
        /// Weight of the forward-velocity reward.
        forward_reward_weight: f64 = (F64, 1.0, (0.0, 10.0), (0.5, 2.0), Dynamic, "weight of the forward-velocity reward"),
        /// Weight of the squared-action cost.
        ctrl_cost_weight: f64 = (F64, 1.0e-3, (0.0, 1.0), (0.0, 0.01), Dynamic, "weight of the squared-action cost"),
        /// Reward for each healthy step.
        healthy_reward: f64 = (F64, 1.0, (0.0, 10.0), (0.5, 2.0), Dynamic, "reward for each healthy step"),
        /// Whether an unhealthy state terminates the episode.
        terminate_when_unhealthy: bool = (Bool, true, (0.0, 1.0), (0.0, 1.0), Dynamic, "whether an unhealthy state terminates the episode"),
        /// Bound on every coordinate but the root slides, and every rate.
        healthy_state_bound: f64 = (F64, 100.0, (1.0, 1000.0), (50.0, 200.0), Dynamic, "bound on qpos[2:] and qvel for a healthy state"),
        /// Least healthy torso height.
        healthy_z_min: f64 = (F64, 0.7, (0.0, 2.0), (0.6, 0.8), Dynamic, "least healthy torso height"),
        /// Largest healthy absolute torso pitch.
        healthy_angle_bound: f64 = (F64, 0.2, (0.01, f64_consts::PI), (0.1, 0.4), Dynamic, "largest healthy absolute torso pitch"),
        /// Half-width of the uniform reset noise on coordinates and rates.
        reset_noise_scale: f64 = (F64, 5.0e-3, (0.0, 0.5), (0.0, 0.01), Dynamic, "half-width of the uniform reset noise"),
    }
}

task_state! {
    /// Hopper generalized coordinates: root slides and pitch, then thigh, leg and foot hinges.
    HopperState, 6,
    ["rootx", "rootz", "rooty", "thigh_joint", "leg_joint", "foot_joint"]
}

task_params! {
    /// Walker2d reward, health and reset parameters (Gymnasium's `v4` keyword arguments).
    Walker2dParams {
        /// Weight of the forward-velocity reward.
        forward_reward_weight: f64 = (F64, 1.0, (0.0, 10.0), (0.5, 2.0), Dynamic, "weight of the forward-velocity reward"),
        /// Weight of the squared-action cost.
        ctrl_cost_weight: f64 = (F64, 1.0e-3, (0.0, 1.0), (0.0, 0.01), Dynamic, "weight of the squared-action cost"),
        /// Reward for each healthy step.
        healthy_reward: f64 = (F64, 1.0, (0.0, 10.0), (0.5, 2.0), Dynamic, "reward for each healthy step"),
        /// Whether an unhealthy state terminates the episode.
        terminate_when_unhealthy: bool = (Bool, true, (0.0, 1.0), (0.0, 1.0), Dynamic, "whether an unhealthy state terminates the episode"),
        /// Least healthy torso height.
        healthy_z_min: f64 = (F64, 0.8, (0.0, 0.99), (0.7, 0.9), Dynamic, "least healthy torso height; its domain lies below healthy_z_max's"),
        /// Greatest healthy torso height.
        healthy_z_max: f64 = (F64, 2.0, (1.0, 5.0), (1.8, 2.2), Dynamic, "greatest healthy torso height"),
        /// Largest healthy absolute torso pitch.
        healthy_angle_bound: f64 = (F64, 1.0, (0.01, f64_consts::PI), (0.5, 1.5), Dynamic, "largest healthy absolute torso pitch"),
        /// Half-width of the uniform reset noise on coordinates and rates.
        reset_noise_scale: f64 = (F64, 5.0e-3, (0.0, 0.5), (0.0, 0.01), Dynamic, "half-width of the uniform reset noise"),
    }
}

task_state! {
    /// Walker2d generalized coordinates: root slides and pitch, then the right and left leg
    /// hinges.
    Walker2dState, 9,
    [
        "rootx", "rootz", "rooty", "thigh_joint", "leg_joint", "foot_joint",
        "thigh_left_joint", "leg_left_joint", "foot_left_joint",
    ]
}

/// The HalfCheetah task marker; see [`HalfCheetahEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HalfCheetah;
/// The Hopper task marker; see [`HopperEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Hopper;
/// The Walker2d task marker; see [`Walker2dEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Walker2d;

/// Planar cheetah: six torque-controlled hinges in `[-1, 1]` (gears 120, 90, 60, 120, 60, 30);
/// observation `qpos[1:]` (8) then `qvel` (9); reward `forward_reward_weight * x_velocity -
/// ctrl_cost_weight * |a|^2`; never terminates; 1000-step limit at 0.05 s per step.
pub type HalfCheetahEnv = LocomotionEnv<HalfCheetah>;
/// Construction options for [`HalfCheetahEnv`].
pub type HalfCheetahConfig = LocomotionConfig<HalfCheetah>;
/// One-legged hopper: three hinges (gear 200); observation `qpos[1:]` (5) then `qvel` clipped to
/// `[-10, 10]` (6); reward `healthy_reward + forward_reward_weight * x_velocity -
/// ctrl_cost_weight * |a|^2`; terminates when unhealthy; 1000-step limit at 0.008 s per step.
pub type HopperEnv = LocomotionEnv<Hopper>;
/// Construction options for [`HopperEnv`].
pub type HopperConfig = LocomotionConfig<Hopper>;
/// Planar biped: six hinges (gear 100); observation `qpos[1:]` (8) then clipped `qvel` (9); the
/// Hopper reward with a torso-height band; 1000-step limit at 0.008 s per step.
pub type Walker2dEnv = LocomotionEnv<Walker2d>;
/// Construction options for [`Walker2dEnv`].
pub type Walker2dConfig = LocomotionConfig<Walker2d>;

fn ctrl_cost(weight: f64, ctrl: &[f64]) -> f64 {
    weight * ctrl.iter().map(|u| u * u).sum::<f64>()
}

fn uniform_state(model: &Model, scale: f64, rng: &mut StdRng) -> (Vec<f64>, Vec<f64>) {
    let mut qpos = vec![0.0; model.nq()];
    qpos[0] = model.root_reference[0];
    qpos[1] = model.root_reference[1];
    for value in &mut qpos {
        *value += super::locomotion::uniform_noise(rng, scale);
    }
    let qvel = (0..model.nq())
        .map(|_| super::locomotion::uniform_noise(rng, scale))
        .collect();
    (qpos, qvel)
}

/// `qpos[1:]` then `qvel`, with the velocities optionally clipped.
fn position_velocity(sim: &PlanarSim, model: &Model, clip: Option<f64>) -> Vec<f64> {
    let mut obs = sim.qpos(model)[1..].to_vec();
    obs.extend(sim.qvel(model).into_iter().map(|v| match clip {
        Some(bound) => v.clamp(-bound, bound),
        None => v,
    }));
    obs
}

fn info(x_position: f64, x_velocity: f64, terms: &[(&str, f64)]) -> Info {
    let mut info = Info::new();
    info.insert("x_position", x_position);
    info.insert("x_velocity", x_velocity);
    for (key, value) in terms {
        info.insert(*key, *value);
    }
    info
}

fn infinite_bounds(n: usize) -> Vec<(f32, f32)> {
    vec![INFINITE_BOUNDS; n]
}

fn clipped_bounds(model: &Model) -> Vec<(f32, f32)> {
    let mut bounds = infinite_bounds(model.nq() - 1);
    bounds.extend(vec![
        (-VELOCITY_CLIP as f32, VELOCITY_CLIP as f32);
        model.nq()
    ]);
    bounds
}

fn qpos_from_position_prefix(model: &Model, obs: &[f32]) -> Option<Vec<f64>> {
    if obs.len() != 2 * model.nq() - 1 {
        return None;
    }
    let mut qpos = vec![0.0];
    qpos.extend(obs[..model.nq() - 1].iter().map(|v| f64::from(*v)));
    Some(qpos)
}

impl LocomotionTask for HalfCheetah {
    type Params = HalfCheetahParams;
    type State = HalfCheetahState;
    type Mechanism = Model;

    const ID: &'static str = HALF_CHEETAH_ID;
    const NAME: &'static str = "HalfCheetah";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 10;
    const SUBSTEP_DT: f64 = 0.005;
    // Scaled estimate against Reacher (31,500 on the reference host) on a cloud host, 2026-11-03.
    const LANE_STEP_NS: u64 = 82_000;
    const RENDER_SIZE: (usize, usize) = (480, 480);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (None, None);
    const VIEW: (f64, f64) = (-0.5, 1.5);

    fn model(_params: &Self::Params) -> Model {
        models::cheetah()
    }

    fn sample(params: &Self::Params, model: &Model, rng: &mut StdRng) -> Self::State {
        let scale = params.reset_noise_scale;
        let qpos: Vec<f64> = (0..model.nq())
            .map(|_| super::locomotion::uniform_noise(rng, scale))
            .collect();
        let qvel: Vec<f64> = (0..model.nq())
            .map(|_| scale * super::locomotion::standard_normal(rng))
            .collect();
        HalfCheetahState::new(
            qpos.try_into().expect("nine coordinates"),
            qvel.try_into().expect("nine rates"),
        )
    }

    fn observation(_params: &Self::Params, model: &Model, sim: &PlanarSim) -> Vec<f64> {
        position_velocity(sim, model, None)
    }

    fn observation_bounds(_params: &Self::Params, model: &Model) -> Vec<(f32, f32)> {
        infinite_bounds(2 * model.nq() - 1)
    }

    fn transition(
        params: &Self::Params,
        model: &Model,
        before: &Before,
        sim: &PlanarSim,
        ctrl: &[f64],
    ) -> Transition {
        let x = sim.qpos(model)[0];
        let x_velocity = (x - before.qpos[0]) / HalfCheetahEnv::dt();
        let forward = params.forward_reward_weight * x_velocity;
        let control = ctrl_cost(params.ctrl_cost_weight, ctrl);
        Transition {
            reward: forward - control,
            terminated: false,
            info: info(
                x,
                x_velocity,
                &[("reward_run", forward), ("reward_ctrl", -control)],
            ),
        }
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        model: &Model,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        qpos_from_position_prefix(model, obs)
    }
}

/// The Hopper/Walker2d health rule on a live simulation.
fn healthy(
    model: &Model,
    sim: &PlanarSim,
    state_bound: Option<f64>,
    z_range: (f64, f64),
    angle_bound: f64,
) -> bool {
    let qpos = sim.qpos(model);
    let qvel = sim.qvel(model);
    let (z, angle) = (qpos[1], qpos[2]);
    let state_ok = state_bound.is_none_or(|bound| {
        qpos[2..]
            .iter()
            .chain(&qvel)
            .all(|value| value.abs() < bound)
    });
    state_ok && z > z_range.0 && z < z_range.1 && angle.abs() < angle_bound
}

#[expect(
    clippy::too_many_arguments,
    reason = "the shared Hopper/Walker2d reward takes each Gymnasium weight separately"
)]
fn healthy_transition(
    model: &Model,
    before: &Before,
    sim: &PlanarSim,
    ctrl: &[f64],
    dt: f64,
    (forward_weight, ctrl_weight, healthy_reward): (f64, f64, f64),
    terminate_when_unhealthy: bool,
    is_healthy: bool,
) -> Transition {
    let x = sim.qpos(model)[0];
    let x_velocity = (x - before.qpos[0]) / dt;
    let forward = forward_weight * x_velocity;
    let control = ctrl_cost(ctrl_weight, ctrl);
    let survive = if is_healthy || terminate_when_unhealthy {
        healthy_reward
    } else {
        0.0
    };
    Transition {
        reward: forward + survive - control,
        terminated: terminate_when_unhealthy && !is_healthy,
        info: info(
            x,
            x_velocity,
            &[
                ("reward_forward", forward),
                ("reward_ctrl", -control),
                ("reward_survive", survive),
            ],
        ),
    }
}

impl LocomotionTask for Hopper {
    type Params = HopperParams;
    type State = HopperState;
    type Mechanism = Model;

    const ID: &'static str = HOPPER_ID;
    const NAME: &'static str = "Hopper";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 4;
    const SUBSTEP_DT: f64 = 0.002;
    // Scaled estimate against Reacher (31,500 on the reference host) on a cloud host, 2026-11-03.
    const LANE_STEP_NS: u64 = 23_000;
    const RENDER_SIZE: (usize, usize) = (480, 480);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (None, None);
    const VIEW: (f64, f64) = (-0.25, 1.75);

    fn model(_params: &Self::Params) -> Model {
        models::hopper()
    }

    fn sample(params: &Self::Params, model: &Model, rng: &mut StdRng) -> Self::State {
        let (qpos, qvel) = uniform_state(model, params.reset_noise_scale, rng);
        HopperState::new(
            qpos.try_into().expect("six coordinates"),
            qvel.try_into().expect("six rates"),
        )
    }

    fn observation(_params: &Self::Params, model: &Model, sim: &PlanarSim) -> Vec<f64> {
        position_velocity(sim, model, Some(VELOCITY_CLIP))
    }

    fn observation_bounds(_params: &Self::Params, model: &Model) -> Vec<(f32, f32)> {
        clipped_bounds(model)
    }

    fn transition(
        params: &Self::Params,
        model: &Model,
        before: &Before,
        sim: &PlanarSim,
        ctrl: &[f64],
    ) -> Transition {
        let is_healthy = healthy(
            model,
            sim,
            Some(params.healthy_state_bound),
            (params.healthy_z_min, f64::INFINITY),
            params.healthy_angle_bound,
        );
        healthy_transition(
            model,
            before,
            sim,
            ctrl,
            HopperEnv::dt(),
            (
                params.forward_reward_weight,
                params.ctrl_cost_weight,
                params.healthy_reward,
            ),
            params.terminate_when_unhealthy,
            is_healthy,
        )
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        model: &Model,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        qpos_from_position_prefix(model, obs)
    }
}

impl LocomotionTask for Walker2d {
    type Params = Walker2dParams;
    type State = Walker2dState;
    type Mechanism = Model;

    const ID: &'static str = WALKER2D_ID;
    const NAME: &'static str = "Walker2d";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 4;
    const SUBSTEP_DT: f64 = 0.002;
    // Scaled estimate against Reacher (31,500 on the reference host) on a cloud host, 2026-11-03.
    const LANE_STEP_NS: u64 = 37_000;
    const RENDER_SIZE: (usize, usize) = (480, 480);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (None, None);
    const VIEW: (f64, f64) = (-0.25, 1.75);

    fn model(_params: &Self::Params) -> Model {
        models::walker()
    }

    fn sample(params: &Self::Params, model: &Model, rng: &mut StdRng) -> Self::State {
        let (qpos, qvel) = uniform_state(model, params.reset_noise_scale, rng);
        Walker2dState::new(
            qpos.try_into().expect("nine coordinates"),
            qvel.try_into().expect("nine rates"),
        )
    }

    fn observation(_params: &Self::Params, model: &Model, sim: &PlanarSim) -> Vec<f64> {
        position_velocity(sim, model, Some(VELOCITY_CLIP))
    }

    fn observation_bounds(_params: &Self::Params, model: &Model) -> Vec<(f32, f32)> {
        clipped_bounds(model)
    }

    fn transition(
        params: &Self::Params,
        model: &Model,
        before: &Before,
        sim: &PlanarSim,
        ctrl: &[f64],
    ) -> Transition {
        let is_healthy = healthy(
            model,
            sim,
            None,
            (params.healthy_z_min, params.healthy_z_max),
            params.healthy_angle_bound,
        );
        healthy_transition(
            model,
            before,
            sim,
            ctrl,
            Walker2dEnv::dt(),
            (
                params.forward_reward_weight,
                params.ctrl_cost_weight,
                params.healthy_reward,
            ),
            params.terminate_when_unhealthy,
            is_healthy,
        )
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        model: &Model,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        qpos_from_position_prefix(model, obs)
    }
}
