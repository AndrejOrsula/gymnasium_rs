//! The spatial Gymnasium locomotion tasks, Ant, Humanoid and HumanoidStandup, on the Rapier 3D
//! solver.
//!
//! Each follows the Gymnasium MuJoCo task of the same name (the `v4` definitions) for its model,
//! action layout, reward terms, health and termination rules, reset noise and decision interval;
//! see `super::spatial` for the simulation and its MuJoCo differences. Ant's observation is
//! Gymnasium's default (`qpos[2:]` then `qvel`, 27 values, contact forces excluded). Humanoid's
//! observation is `qpos[2:]` then `qvel` (45 values): Gymnasium's MuJoCo-internal `cinert`,
//! `cvel`, `qfrc_actuator` and `cfrc_ext` terms, and the reward's contact cost, have no Rapier
//! counterpart and are omitted. HumanoidStandup is `humanoidstandup.xml`'s humanoid, lying on its
//! back, rewarded for torso height; it omits Gymnasium's impact cost for the same reason. Step
//! info carries the `v4` keys of each task (HumanoidStandup's are `v5`'s, a superset of `v4`'s,
//! less `reward_impact`). There is no
//! MuJoCo trajectory-parity claim, and the IDs carry no version suffix.

use gymnasium_core::{GymnasiumError, GymnasiumResult, Info};
use rand::rngs::StdRng;

use super::locomotion::{
    Before, LocomotionConfig, LocomotionEnv, LocomotionTask, Transition, standard_normal,
    task_params, task_state, uniform_noise,
};
use super::spatial::{self, SpatialModel, SpatialSim};

/// Registration ID of the quadruped locomotion task.
pub const ANT_ID: &str = "rs/physics/ant";
/// Registration ID of the humanoid locomotion task.
pub const HUMANOID_ID: &str = "rs/physics/humanoid";
/// Registration ID of the humanoid stand-up task.
pub const HUMANOID_STANDUP_ID: &str = "rs/physics/humanoid_standup";

/// HumanoidStandup's lying start, `humanoidstandup.xml`'s root: the torso 0.105 m up, unrotated
/// (the file lays the body out on its back with the head toward `-x`).
const STANDUP_ROOT: [f64; 7] = [0.0, 0.0, 0.105, 1.0, 0.0, 0.0, 0.0];

const UNIT_QUATERNION_TOLERANCE: f64 = 1.0e-6;

task_params! {
    /// Ant reward, health and reset parameters (Gymnasium's `v4` keyword arguments, plus `v5`'s
    /// `forward_reward_weight`, whose default of 1 is `v4`'s fixed weight).
    AntParams {
        /// Weight of the forward-velocity reward.
        forward_reward_weight: f64 = (F64, 1.0, (0.0, 10.0), (0.5, 2.0), Dynamic, "weight of the forward-velocity reward"),
        /// Weight of the squared-action cost.
        ctrl_cost_weight: f64 = (F64, 0.5, (0.0, 10.0), (0.1, 1.0), Dynamic, "weight of the squared-action cost"),
        /// Reward for each healthy step.
        healthy_reward: f64 = (F64, 1.0, (0.0, 10.0), (0.5, 2.0), Dynamic, "reward for each healthy step"),
        /// Whether an unhealthy state terminates the episode.
        terminate_when_unhealthy: bool = (Bool, true, (0.0, 1.0), (0.0, 1.0), Dynamic, "whether an unhealthy state terminates the episode"),
        /// Least healthy torso height.
        healthy_z_min: f64 = (F64, 0.2, (0.0, 0.49), (0.1, 0.3), Dynamic, "least healthy torso height; its domain lies below healthy_z_max's"),
        /// Greatest healthy torso height.
        healthy_z_max: f64 = (F64, 1.0, (0.5, 5.0), (0.8, 1.2), Dynamic, "greatest healthy torso height"),
        /// Scale of the uniform position and Gaussian velocity reset noise.
        reset_noise_scale: f64 = (F64, 0.1, (0.0, 0.5), (0.0, 0.2), Dynamic, "scale of the reset noise"),
    }
}

task_state! {
    /// Ant generalized coordinates (root position and `wxyz` quaternion, then eight leg hinges)
    /// and rates (root linear velocity in the world frame, angular velocity in the torso frame,
    /// then the hinge rates).
    AntState,
    15, [
        "x", "y", "z", "qw", "qx", "qy", "qz", "hip_1", "ankle_1", "hip_2", "ankle_2", "hip_3",
        "ankle_3", "hip_4", "ankle_4",
    ],
    14, [
        "vx", "vy", "vz", "wx", "wy", "wz", "hip_1_vel", "ankle_1_vel", "hip_2_vel",
        "ankle_2_vel", "hip_3_vel", "ankle_3_vel", "hip_4_vel", "ankle_4_vel",
    ]
}

task_params! {
    /// Humanoid reward, health and reset parameters (Gymnasium's `v4` keyword arguments).
    HumanoidParams {
        /// Weight of the center-of-mass forward-velocity reward.
        forward_reward_weight: f64 = (F64, 1.25, (0.0, 10.0), (0.5, 2.0), Dynamic, "weight of the center-of-mass forward-velocity reward"),
        /// Weight of the squared-action cost.
        ctrl_cost_weight: f64 = (F64, 0.1, (0.0, 10.0), (0.0, 0.5), Dynamic, "weight of the squared-action cost"),
        /// Reward for each healthy step.
        healthy_reward: f64 = (F64, 5.0, (0.0, 20.0), (2.0, 8.0), Dynamic, "reward for each healthy step"),
        /// Whether an unhealthy state terminates the episode.
        terminate_when_unhealthy: bool = (Bool, true, (0.0, 1.0), (0.0, 1.0), Dynamic, "whether an unhealthy state terminates the episode"),
        /// Least healthy torso height.
        healthy_z_min: f64 = (F64, 1.0, (0.0, 1.39), (0.8, 1.2), Dynamic, "least healthy torso height; its domain lies below healthy_z_max's"),
        /// Greatest healthy torso height.
        healthy_z_max: f64 = (F64, 2.0, (1.4, 5.0), (1.8, 2.2), Dynamic, "greatest healthy torso height"),
        /// Half-width of the uniform reset noise on coordinates and rates.
        reset_noise_scale: f64 = (F64, 0.01, (0.0, 0.2), (0.0, 0.02), Dynamic, "half-width of the uniform reset noise"),
    }
}

task_state! {
    /// Humanoid generalized coordinates (root position and `wxyz` quaternion, then seventeen
    /// hinges in MuJoCo's tree order) and rates.
    HumanoidState,
    24, [
        "x", "y", "z", "qw", "qx", "qy", "qz", "abdomen_z", "abdomen_y", "abdomen_x",
        "right_hip_x", "right_hip_z", "right_hip_y", "right_knee", "left_hip_x", "left_hip_z",
        "left_hip_y", "left_knee", "right_shoulder1", "right_shoulder2", "right_elbow",
        "left_shoulder1", "left_shoulder2", "left_elbow",
    ],
    23, [
        "vx", "vy", "vz", "wx", "wy", "wz", "abdomen_z_vel", "abdomen_y_vel", "abdomen_x_vel",
        "right_hip_x_vel", "right_hip_z_vel", "right_hip_y_vel", "right_knee_vel",
        "left_hip_x_vel", "left_hip_z_vel", "left_hip_y_vel", "left_knee_vel",
        "right_shoulder1_vel", "right_shoulder2_vel", "right_elbow_vel", "left_shoulder1_vel",
        "left_shoulder2_vel", "left_elbow_vel",
    ]
}

task_params! {
    /// HumanoidStandup reward and reset parameters: Gymnasium's `v5` keyword arguments (less the
    /// impact cost) at their defaults, which are `v4`'s fixed values.
    HumanoidStandupParams {
        /// Weight of the torso-height reward (`qpos[2]` over the physics timestep).
        uph_cost_weight: f64 = (F64, 1.0, (0.0, 10.0), (0.5, 2.0), Dynamic, "weight of the torso-height reward"),
        /// Weight of the squared-action cost.
        ctrl_cost_weight: f64 = (F64, 0.1, (0.0, 10.0), (0.0, 0.5), Dynamic, "weight of the squared-action cost"),
        /// Half-width of the uniform reset noise on coordinates and rates.
        reset_noise_scale: f64 = (F64, 0.01, (0.0, 0.05), (0.0, 0.02), Dynamic, "half-width of the uniform reset noise"),
    }
}

/// The Ant task marker; see [`AntEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Ant;
/// The Humanoid task marker; see [`HumanoidEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Humanoid;
/// The HumanoidStandup task marker; see [`HumanoidStandupEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HumanoidStandup;

/// Quadruped: eight hinges in `[-1, 1]` (gear 150); observation `qpos[2:]` (13) then `qvel`
/// (14); reward `healthy_reward + forward_reward_weight * x_velocity - ctrl_cost_weight *
/// |a|^2`; terminates when unhealthy; 1000-step limit at 0.05 s per step.
pub type AntEnv = LocomotionEnv<Ant>;
/// Construction options for [`AntEnv`].
pub type AntConfig = LocomotionConfig<Ant>;
/// Humanoid: seventeen hinges in `[-0.4, 0.4]`; observation `qpos[2:]` (22) then `qvel` (23);
/// reward `healthy_reward + forward_reward_weight * center_of_mass_x_velocity - ctrl_cost_weight
/// * |a|^2`; terminates when unhealthy; 1000-step limit at 0.015 s per step.
pub type HumanoidEnv = LocomotionEnv<Humanoid>;
/// Construction options for [`HumanoidEnv`].
pub type HumanoidConfig = LocomotionConfig<Humanoid>;
/// Humanoid stand-up: `humanoidstandup.xml`'s humanoid lying on its back; seventeen hinges in
/// `[-0.4, 0.4]`;
/// observation as Humanoid's (45); reward `uph_cost_weight * z_torso / 0.003 -
/// ctrl_cost_weight * |a|^2 + 1`; never terminates; 1000-step limit at 0.015 s per step.
pub type HumanoidStandupEnv = LocomotionEnv<HumanoidStandup>;
/// Construction options for [`HumanoidStandupEnv`].
pub type HumanoidStandupConfig = LocomotionConfig<HumanoidStandup>;

/// Gymnasium's reset: `init + noise` on every coordinate (the quaternion then renormalized, as
/// MuJoCo normalizes it) and `init + noise` (or `noise * N(0, 1)`) on every rate.
fn noisy_state(
    model: &SpatialModel,
    scale: f64,
    gaussian_rates: bool,
    rng: &mut StdRng,
) -> (Vec<f64>, Vec<f64>) {
    use super::locomotion::Mechanism;

    let mut qpos = vec![0.0; model.nq()];
    qpos[..3].copy_from_slice(&model.root_origin);
    qpos[3] = 1.0;
    for value in &mut qpos {
        *value += uniform_noise(rng, scale);
    }
    let norm = libm::sqrt(qpos[3..7].iter().map(|v| v * v).sum());
    for value in &mut qpos[3..7] {
        *value /= norm;
    }
    let qvel = (0..model.nv())
        .map(|_| {
            if gaussian_rates {
                scale * standard_normal(rng)
            } else {
                uniform_noise(rng, scale)
            }
        })
        .collect();
    (qpos, qvel)
}

fn validate_quaternion(name: &str, qpos: &[f64]) -> GymnasiumResult<()> {
    let norm = libm::sqrt(qpos[3..7].iter().map(|v| v * v).sum());
    if (norm - 1.0).abs() > UNIT_QUATERNION_TOLERANCE {
        return Err(GymnasiumError::InvalidConfigError(format!(
            "{name} initial_state root quaternion must be unit length, got norm {norm}"
        )));
    }
    Ok(())
}

fn position_velocity(model: &SpatialModel, sim: &SpatialSim) -> Vec<f64> {
    let mut obs = sim.qpos(model)[2..].to_vec();
    obs.extend(sim.qvel(model));
    obs
}

fn qpos_from_observation(model: &SpatialModel, obs: &[f32]) -> Option<Vec<f64>> {
    use super::locomotion::Mechanism;

    let nq = model.nq();
    if obs.len() != nq - 2 + model.nv() {
        return None;
    }
    let mut qpos = vec![0.0, 0.0];
    qpos.extend(obs[..nq - 2].iter().map(|v| f64::from(*v)));
    let norm = libm::sqrt(qpos[3..7].iter().map(|v| v * v).sum());
    ((norm - 1.0).abs() <= 1.0e-5).then_some(qpos)
}

fn unbounded(model: &SpatialModel) -> Vec<(f32, f32)> {
    use super::locomotion::Mechanism;

    vec![(f32::NEG_INFINITY, f32::INFINITY); model.nq() - 2 + model.nv()]
}

struct Terms {
    forward_weight: f64,
    ctrl_weight: f64,
    healthy_reward: f64,
    terminate: bool,
    z_range: (f64, f64),
    /// Whether the healthy height range excludes its ends (Humanoid's `min_z < z < max_z`) or
    /// includes them (Ant's `min_z <= z <= max_z`).
    strict: bool,
    /// The `v4` info keys of the forward, control and survival terms.
    keys: [&'static str; 3],
}

fn healthy_transition(
    terms: &Terms,
    (before, after): ([f64; 2], [f64; 2]),
    qpos: &[f64],
    qvel: &[f64],
    ctrl: &[f64],
    dt: f64,
) -> Transition {
    let z = qpos[2];
    let (low, high) = terms.z_range;
    let in_range = if terms.strict {
        z > low && z < high
    } else {
        z >= low && z <= high
    };
    let healthy = qpos.iter().chain(qvel).all(|v| v.is_finite()) && in_range;
    let x_velocity = (after[0] - before[0]) / dt;
    let y_velocity = (after[1] - before[1]) / dt;
    let forward = terms.forward_weight * x_velocity;
    let control = terms.ctrl_weight * ctrl.iter().map(|u| u * u).sum::<f64>();
    let survive = if healthy || terms.terminate {
        terms.healthy_reward
    } else {
        0.0
    };
    let [forward_key, ctrl_key, survive_key] = terms.keys;
    let mut info = Info::new();
    info.insert(forward_key, forward);
    info.insert(ctrl_key, -control);
    info.insert(survive_key, survive);
    info.insert("x_position", after[0]);
    info.insert("y_position", after[1]);
    info.insert("distance_from_origin", libm::hypot(after[0], after[1]));
    info.insert("x_velocity", x_velocity);
    info.insert("y_velocity", y_velocity);
    info.insert("forward_reward", forward);
    Transition {
        reward: forward + survive - control,
        terminated: terms.terminate && !healthy,
        info,
    }
}

impl LocomotionTask for Ant {
    type Params = AntParams;
    type State = AntState;
    type Mechanism = SpatialModel;

    const ID: &'static str = ANT_ID;
    const NAME: &'static str = "Ant";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 10;
    const SUBSTEP_DT: f64 = 0.005;
    // Scaled estimate against Reacher (31,500 on the reference host) on a cloud host, 2026-11-03.
    const LANE_STEP_NS: u64 = 460_000;
    const RENDER_SIZE: (usize, usize) = (480, 480);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (None, None);
    const VIEW: (f64, f64) = (-0.5, 1.5);

    fn model(_params: &Self::Params) -> SpatialModel {
        spatial::ant()
    }

    fn sample(params: &Self::Params, model: &SpatialModel, rng: &mut StdRng) -> Self::State {
        let (qpos, qvel) = noisy_state(model, params.reset_noise_scale, true, rng);
        AntState::new(
            qpos.try_into().expect("fifteen coordinates"),
            qvel.try_into().expect("fourteen rates"),
        )
    }

    fn validate_state(_params: &Self::Params, state: &Self::State) -> GymnasiumResult<()> {
        validate_quaternion("Ant", &state.qpos)
    }

    fn observation(_params: &Self::Params, model: &SpatialModel, sim: &SpatialSim) -> Vec<f64> {
        position_velocity(model, sim)
    }

    fn observation_bounds(_params: &Self::Params, model: &SpatialModel) -> Vec<(f32, f32)> {
        unbounded(model)
    }

    /// Gymnasium measures Ant's progress at the torso body's center of mass, which is the root
    /// frame origin (`qpos[0]`) here.
    fn transition(
        params: &Self::Params,
        model: &SpatialModel,
        before: &Before,
        sim: &SpatialSim,
        ctrl: &[f64],
    ) -> Transition {
        let qpos = sim.qpos(model);
        let qvel = sim.qvel(model);
        healthy_transition(
            &Terms {
                forward_weight: params.forward_reward_weight,
                ctrl_weight: params.ctrl_cost_weight,
                healthy_reward: params.healthy_reward,
                terminate: params.terminate_when_unhealthy,
                z_range: (params.healthy_z_min, params.healthy_z_max),
                strict: false,
                keys: ["reward_forward", "reward_ctrl", "reward_survive"],
            },
            ([before.qpos[0], before.qpos[1]], [qpos[0], qpos[1]]),
            &qpos,
            &qvel,
            ctrl,
            AntEnv::dt(),
        )
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        model: &SpatialModel,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        qpos_from_observation(model, obs)
    }
}

impl LocomotionTask for Humanoid {
    type Params = HumanoidParams;
    type State = HumanoidState;
    type Mechanism = SpatialModel;

    const ID: &'static str = HUMANOID_ID;
    const NAME: &'static str = "Humanoid";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 5;
    const SUBSTEP_DT: f64 = 0.003;
    // Scaled estimate against Reacher (31,500 on the reference host) on a cloud host, 2026-11-03.
    const LANE_STEP_NS: u64 = 240_000;
    const RENDER_SIZE: (usize, usize) = (480, 480);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (None, None);
    const VIEW: (f64, f64) = (-0.25, 2.0);
    const ACTION_BOUND: f32 = 0.4;

    fn model(_params: &Self::Params) -> SpatialModel {
        spatial::humanoid()
    }

    fn sample(params: &Self::Params, model: &SpatialModel, rng: &mut StdRng) -> Self::State {
        let (qpos, qvel) = noisy_state(model, params.reset_noise_scale, false, rng);
        HumanoidState::new(
            qpos.try_into().expect("twenty-four coordinates"),
            qvel.try_into().expect("twenty-three rates"),
        )
    }

    fn validate_state(_params: &Self::Params, state: &Self::State) -> GymnasiumResult<()> {
        validate_quaternion("Humanoid", &state.qpos)
    }

    fn observation(_params: &Self::Params, model: &SpatialModel, sim: &SpatialSim) -> Vec<f64> {
        position_velocity(model, sim)
    }

    fn observation_bounds(_params: &Self::Params, model: &SpatialModel) -> Vec<(f32, f32)> {
        unbounded(model)
    }

    /// Gymnasium measures Humanoid's progress at the whole body's center of mass.
    fn transition(
        params: &Self::Params,
        model: &SpatialModel,
        before: &Before,
        sim: &SpatialSim,
        ctrl: &[f64],
    ) -> Transition {
        let qpos = sim.qpos(model);
        let qvel = sim.qvel(model);
        let after = sim.center_of_mass().0;
        healthy_transition(
            &Terms {
                forward_weight: params.forward_reward_weight,
                ctrl_weight: params.ctrl_cost_weight,
                healthy_reward: params.healthy_reward,
                terminate: params.terminate_when_unhealthy,
                z_range: (params.healthy_z_min, params.healthy_z_max),
                strict: true,
                keys: ["reward_linvel", "reward_quadctrl", "reward_alive"],
            },
            (
                [before.center_of_mass[0], before.center_of_mass[1]],
                [after[0], after[1]],
            ),
            &qpos,
            &qvel,
            ctrl,
            HumanoidEnv::dt(),
        )
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        model: &SpatialModel,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        qpos_from_observation(model, obs)
    }
}

impl LocomotionTask for HumanoidStandup {
    type Params = HumanoidStandupParams;
    type State = HumanoidState;
    type Mechanism = SpatialModel;

    const ID: &'static str = HUMANOID_STANDUP_ID;
    const NAME: &'static str = "HumanoidStandup";
    const MAX_EPISODE_STEPS: u64 = 1000;
    const FRAME_SKIP: usize = 5;
    const SUBSTEP_DT: f64 = 0.003;
    // Scaled estimate against Reacher (31,500 on the reference host) on a cloud host, 2026-11-03.
    const LANE_STEP_NS: u64 = 240_000;
    const RENDER_SIZE: (usize, usize) = (480, 480);
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (None, None);
    const VIEW: (f64, f64) = (-0.25, 2.0);
    const ACTION_BOUND: f32 = 0.4;

    fn model(_params: &Self::Params) -> SpatialModel {
        spatial::humanoid_standup()
    }

    /// Gymnasium's reset about the lying pose: `init + U(-scale, scale)` on every coordinate
    /// (the quaternion renormalized) and every rate.
    fn sample(params: &Self::Params, model: &SpatialModel, rng: &mut StdRng) -> Self::State {
        use super::locomotion::Mechanism;

        let scale = params.reset_noise_scale;
        let mut qpos = vec![0.0; model.nq()];
        qpos[..7].copy_from_slice(&STANDUP_ROOT);
        for value in &mut qpos {
            *value += uniform_noise(rng, scale);
        }
        let norm = libm::sqrt(qpos[3..7].iter().map(|v| v * v).sum());
        for value in &mut qpos[3..7] {
            *value /= norm;
        }
        let qvel: Vec<f64> = (0..model.nv()).map(|_| uniform_noise(rng, scale)).collect();
        HumanoidState::new(
            qpos.try_into().expect("twenty-four coordinates"),
            qvel.try_into().expect("twenty-three rates"),
        )
    }

    fn validate_state(_params: &Self::Params, state: &Self::State) -> GymnasiumResult<()> {
        validate_quaternion("HumanoidStandup", &state.qpos)
    }

    fn observation(_params: &Self::Params, model: &SpatialModel, sim: &SpatialSim) -> Vec<f64> {
        position_velocity(model, sim)
    }

    fn observation_bounds(_params: &Self::Params, model: &SpatialModel) -> Vec<(f32, f32)> {
        unbounded(model)
    }

    fn transition(
        params: &Self::Params,
        model: &SpatialModel,
        _before: &Before,
        sim: &SpatialSim,
        ctrl: &[f64],
    ) -> Transition {
        let qpos = sim.qpos(model);
        let uph = params.uph_cost_weight * qpos[2] / Self::SUBSTEP_DT;
        let control = params.ctrl_cost_weight * ctrl.iter().map(|u| u * u).sum::<f64>();
        let mut info = Info::new();
        info.insert("x_position", qpos[0]);
        info.insert("y_position", qpos[1]);
        info.insert("z_distance_from_origin", qpos[2] - STANDUP_ROOT[2]);
        info.insert("reward_linup", uph);
        info.insert("reward_quadctrl", -control);
        Transition {
            reward: uph - control + 1.0,
            terminated: false,
            info,
        }
    }

    fn qpos_from_observation(
        _params: &Self::Params,
        model: &SpatialModel,
        obs: &[f32],
    ) -> Option<Vec<f64>> {
        qpos_from_observation(model, obs)
    }
}
