//! A two-link, jointed Reacher simulated by the f64 Rapier 2D solver.
//!
//! The action is `[shoulder, elbow]` in `[-1, 1]`. Actions scale to torques in
//! N·m, applied directly to the two revolute joints. Observations are f32 and
//! contain the complete rigid-body state so the solver's constraint residuals
//! are visible: `[link1 x, y, angle, vx, vy, omega, link2 x, y, angle, vx, vy,
//! omega, target x, target y]`. Angles are in radians; link angles use Rapier's
//! `[-π, π]` representation. Reward is negative post-step fingertip-to-target
//! distance minus a small squared normalized-action cost. The task never
//! terminates; the catalog applies a 200-step time limit. This is a native
//! Rapier task and makes no MuJoCo trajectory-parity claim.

use std::any;
use std::f32::consts as f32_consts;
use std::f64::consts as f64_consts;
use std::time::Duration;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParamField, ParamKind,
    ParamMutability, ParamSchema, ParameterizedEnv, Primitive, Registry, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;
use rapier2d_f64::math::Vector;
use rapier2d_f64::prelude::{
    ColliderBuilder, RevoluteJointBuilder, RigidBodyBuilder, RigidBodyHandle,
};

use crate::classic_control;
use crate::classic_control::contract::{self, ClassicState};
use crate::classic_control::{ContinuousAction, Observation, RenderSize, impl_classic_config};

use super::world::PhysicsWorld;

/// Registration ID for the native Rapier Reacher environment.
pub const REACHER_ID: &str = "rs/physics/reacher";
/// Catalog episode limit, in environment steps.
pub const REACHER_MAX_EPISODE_STEPS: u64 = 200;

const DT: f64 = 1.0 / 60.0;
const SUBSTEPS: usize = 16;
const SUBSTEP_DT: f64 = DT / SUBSTEPS as f64;
const LINK_LENGTH: f64 = 0.5;
const LINK_WIDTH: f64 = 0.06;
const LINK_DENSITY: f64 = 1.0;
const MAX_GOAL_RADIUS: f64 = 0.75;
const RESET_SPEED_BOUND: f64 = 10.0;
const MAX_OBSERVATION_SPEED: f32 = 1.0e6;
const EFFORT_WEIGHT: f64 = 0.01;

/// Task-specific goal, torque and damping controls. Timestep and link geometry
/// are static because changing them would require rebuilding the solver world.
/// Schema defaults are 0.25 m for `goal_radius`, 2 N·m for `max_torque`, and
/// 0.08 for `joint_damping`. Accepted ranges are `[0.05, 0.75]` m,
/// `[0.1, 10]` N·m, and `[0, 10]`, respectively. All three parameters are
/// dynamically mutable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReacherParams {
    /// Radius of the uniform-area reset target disk in meters; default 0.25, range `[0.05, 0.75]`.
    pub goal_radius: f64,
    /// Maximum absolute torque applied by either joint, in N·m; default 2, range `[0.1, 10]`.
    pub max_torque: f64,
    /// Rapier angular damping applied to both links; default 0.08, range `[0, 10]`.
    pub joint_damping: f64,
}

impl Default for ReacherParams {
    fn default() -> Self {
        Self {
            goal_radius: 0.25,
            max_torque: 2.0,
            joint_damping: 0.08,
        }
    }
}

const PARAM_FIELDS: &[ParamField] = &[
    ParamField::new("goal_radius", ParamKind::F64, 0.25, (0.05, MAX_GOAL_RADIUS))
        .with_mutability(ParamMutability::Dynamic)
        .with_default_range(0.05, 0.5)
        .with_doc("radius of the uniform-area target reset disk"),
    ParamField::new("max_torque", ParamKind::F64, 2.0, (0.1, 10.0))
        .with_mutability(ParamMutability::Dynamic)
        .with_default_range(0.5, 5.0)
        .with_doc("maximum torque applied by either revolute joint"),
    ParamField::new("joint_damping", ParamKind::F64, 0.08, (0.0, 10.0))
        .with_mutability(ParamMutability::Dynamic)
        .with_default_range(0.0, 1.0)
        .with_doc("angular damping applied to both links"),
];

impl EnvParams for ReacherParams {
    fn schema() -> ParamSchema {
        ParamSchema::new(PARAM_FIELDS)
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![self.goal_radius, self.max_torque, self.joint_damping]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        let [goal_radius, max_torque, joint_damping] = values else {
            return Err(GymnasiumError::ValueError(format!(
                "Reacher parameters need exactly 3 values [goal_radius, max_torque, joint_damping], got {}",
                values.len()
            )));
        };
        Ok(Self {
            goal_radius: *goal_radius,
            max_torque: *max_torque,
            joint_damping: *joint_damping,
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        for (field, value, bounds) in [
            ("goal_radius", self.goal_radius, (0.05, MAX_GOAL_RADIUS)),
            ("max_torque", self.max_torque, (0.1, 10.0)),
            ("joint_damping", self.joint_damping, (0.0, 10.0)),
        ] {
            if !value.is_finite() || !(bounds.0..=bounds.1).contains(&value) {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Reacher {field} must be finite and within [{}, {}], got {value}",
                    bounds.0, bounds.1
                )));
            }
        }
        Ok(())
    }
}

/// Reset state: joint angles/rates and target position. The solver's full body state is reported
/// separately in the observation. Angles must be finite and in `[-π, π]`; initial angular
/// velocities must be finite and in `[-10, 10]` rad/s. Target coordinates are meters and must
/// lie within the configured `goal_radius` disk. These bounds are checked during construction
/// and reset preflight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReacherState {
    /// Shoulder angle, radians in `[-π, π]`.
    pub shoulder_angle: f64,
    /// Elbow angle relative to link 1, radians in `[-π, π]`.
    pub elbow_angle: f64,
    /// Shoulder angular velocity in radians/second; reset values are in `[-10, 10]`.
    pub shoulder_velocity: f64,
    /// Elbow angular velocity relative to link 1, in radians/second; reset values are in `[-10, 10]`.
    pub elbow_velocity: f64,
    /// Target x coordinate in meters; the target must lie within `goal_radius` of the origin.
    pub target_x: f64,
    /// Target y coordinate in meters; the target must lie within `goal_radius` of the origin.
    pub target_y: f64,
}

impl ReacherState {
    /// Creates a state for pinning the two links, their rates, and the target on reset.
    #[must_use]
    pub const fn new(
        shoulder_angle: f64,
        elbow_angle: f64,
        shoulder_velocity: f64,
        elbow_velocity: f64,
        target_x: f64,
        target_y: f64,
    ) -> Self {
        Self {
            shoulder_angle,
            elbow_angle,
            shoulder_velocity,
            elbow_velocity,
            target_x,
            target_y,
        }
    }
}

impl ClassicState for ReacherState {
    type Params = ReacherParams;
    const ENV_NAME: &'static str = "Reacher";
    const FIELD_NAMES: &'static [&'static str] = STATE_FIELDS;

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [
            shoulder_angle,
            elbow_angle,
            shoulder_velocity,
            elbow_velocity,
            target_x,
            target_y,
        ] = values
        else {
            return None;
        };
        Some(Self::new(
            *shoulder_angle,
            *elbow_angle,
            *shoulder_velocity,
            *elbow_velocity,
            *target_x,
            *target_y,
        ))
    }

    fn validate(&self, params: &ReacherParams) -> GymnasiumResult<()> {
        self.validate_reset(params)
    }
}

const STATE_FIELDS: &[&str] = &[
    "shoulder_angle",
    "elbow_angle",
    "shoulder_velocity",
    "elbow_velocity",
    "target_x",
    "target_y",
];

impl ReacherState {
    fn validate_reset(self, params: &ReacherParams) -> GymnasiumResult<()> {
        self.validate_with_reset_speed_bound(params, true)
    }

    fn validate_live(self, params: &ReacherParams) -> GymnasiumResult<()> {
        self.validate_with_reset_speed_bound(params, false)
    }

    fn validate_with_reset_speed_bound(
        self,
        params: &ReacherParams,
        enforce_reset_speed_bound: bool,
    ) -> GymnasiumResult<()> {
        for (field, value) in [
            ("shoulder_angle", self.shoulder_angle),
            ("elbow_angle", self.elbow_angle),
            ("shoulder_velocity", self.shoulder_velocity),
            ("elbow_velocity", self.elbow_velocity),
            ("target_x", self.target_x),
            ("target_y", self.target_y),
        ] {
            if !value.is_finite() {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Reacher initial_state {field} must be finite, got {value}"
                )));
            }
        }
        for (field, angle) in [
            ("shoulder_angle", self.shoulder_angle),
            ("elbow_angle", self.elbow_angle),
        ] {
            if !(-f64_consts::PI..=f64_consts::PI).contains(&angle) {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Reacher initial_state {field} must be in [-pi, pi], got {angle}"
                )));
            }
        }
        for (field, velocity) in [
            ("shoulder_velocity", self.shoulder_velocity),
            ("elbow_velocity", self.elbow_velocity),
        ] {
            if enforce_reset_speed_bound
                && !(-RESET_SPEED_BOUND..=RESET_SPEED_BOUND).contains(&velocity)
            {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Reacher initial_state {field} must be in [-{RESET_SPEED_BOUND}, {RESET_SPEED_BOUND}], got {velocity}"
                )));
            }
        }
        let radius_sq = self.target_x * self.target_x + self.target_y * self.target_y;
        if radius_sq > params.goal_radius * params.goal_radius {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "Reacher target must lie within goal_radius {}, got ({}, {})",
                params.goal_radius, self.target_x, self.target_y
            )));
        }
        Ok(())
    }
}

/// Construction options for Reacher. `new` validates `params` and any `initial_state`; reset
/// preflight checks option overrides without changing the environment. A reset option seed
/// overrides this construction seed for that reset.
#[derive(Clone, Debug, Default)]
pub struct ReacherConfig {
    /// Optional seed for the environment's reset generator; a seed supplied to `reset_with`
    /// takes precedence for that reset.
    pub seed: Option<u64>,
    /// Requested render output.
    pub render_mode: RenderMode,
    /// Optional pinned reset state; `new` validates it against `params`.
    pub initial_state: Option<ReacherState>,
    /// Reacher parameters; validated during construction and reset preflight.
    pub params: ReacherParams,
}

impl ReacherConfig {
    /// Replaces the parameters used to construct and reset this environment.
    #[must_use]
    pub fn with_params(mut self, params: ReacherParams) -> Self {
        self.params = params;
        self
    }
}
impl_classic_config!(ReacherConfig, ReacherState, ReacherParams);

#[derive(Debug)]
struct ReacherBodies {
    world: PhysicsWorld,
    link1: RigidBodyHandle,
    link2: RigidBodyHandle,
}

#[derive(Debug)]
struct ReacherEpisode {
    state: ReacherState,
    bodies: ReacherBodies,
}

/// Controls a two-link arm to bring its fingertip to a target.
///
/// Reward is the negative fingertip-to-target distance with a small penalty for
/// applied action effort.
#[derive(Debug)]
pub struct ReacherEnv {
    cfg: ReacherConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    episode: Option<ReacherEpisode>,
}

impl ReacherEnv {
    /// Nominal serial cost of one world-step in nanoseconds, which sizes the catalog vector's
    /// threaded step (`crate::threading`) and nothing else: the reference host's release build on
    /// one P-core, stepping 1,024 random-action worlds.
    pub(crate) const LANE_STEP_NS: u64 = 31_500;

    /// Returns the current episode state, or `None` before reset.
    #[must_use]
    pub const fn state(&self) -> Option<ReacherState> {
        match &self.episode {
            Some(episode) => Some(episode.state),
            None => None,
        }
    }

    /// Build a two-element normalized torque action.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] only if `ndarray` rejects the
    /// two-element shape, which cannot happen for two values. Values are not
    /// checked here; [`Env::step`] rejects non-finite components and clips finite
    /// ones to the action bounds.
    pub fn action(shoulder: f32, elbow: f32) -> GymnasiumResult<ContinuousAction> {
        TensorLike::from_shape_vec(&[2], vec![shoulder, elbow])
    }

    /// Builds the registration [`EnvSpec`] for this environment.
    ///
    /// # Errors
    ///
    /// Propagates the [`GymnasiumError::ValueError`] that the [`EnvSpec`] builders
    /// return for invalid metadata. The constant metadata used here passes that
    /// validation, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(REACHER_ID, any::type_name::<Self>())?
            .with_max_episode_steps(REACHER_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_secs_f64(DT))?
            .with_reward_range(Some(-2.0), Some(0.0))
            .map(classic_control::finish_spec)
    }

    /// Build a scene from the documented 14-value observation. `params`, when
    /// provided, must be the parameter vector in schema order.
    #[must_use]
    pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
        if observation.len() != 14 || observation.iter().any(|value| !value.is_finite()) {
            return None;
        }
        if observation.as_chunks::<6>().0.iter().take(2).any(|body| {
            body[0].abs() > 2.0
                || body[1].abs() > 2.0
                || body[2].abs() > f32_consts::PI
                || body[3..5]
                    .iter()
                    .any(|value| value.abs() > MAX_OBSERVATION_SPEED)
                || body[5].abs() > MAX_OBSERVATION_SPEED
        }) || observation[12..14]
            .iter()
            .any(|value| value.abs() > MAX_GOAL_RADIUS as f32)
        {
            return None;
        }
        let params = match params {
            Some(values) => ReacherParams::from_values_checked(values).ok()?,
            None => ReacherParams::default(),
        };
        let values: [f32; 14] = observation.try_into().ok()?;
        Some(draw_scene(&values, &params))
    }

    fn sample_state(params: &ReacherParams, rng: &mut StdRng) -> ReacherState {
        use rand::RngExt;

        let angle1 = rng.random_range(-f64_consts::PI..f64_consts::PI);
        let angle2 = rng.random_range(-f64_consts::PI..f64_consts::PI);
        let radial = params.goal_radius * rng.random::<f64>().sqrt();
        let target_angle = rng.random_range(-f64_consts::PI..f64_consts::PI);
        ReacherState::new(
            angle1,
            angle2,
            0.0,
            0.0,
            radial * libm::cos(target_angle),
            radial * libm::sin(target_angle),
        )
    }

    fn build_bodies(state: ReacherState, params: &ReacherParams) -> ReacherBodies {
        let mut world = PhysicsWorld::new(Vector::new(0.0, 0.0), SUBSTEP_DT);
        let anchor = world.bodies.insert(RigidBodyBuilder::fixed());
        let angle1 = state.shoulder_angle;
        let angle2 = angle1 + state.elbow_angle;
        let first_center = Vector::new(
            0.5 * LINK_LENGTH * libm::cos(angle1),
            0.5 * LINK_LENGTH * libm::sin(angle1),
        );
        let elbow = Vector::new(
            LINK_LENGTH * libm::cos(angle1),
            LINK_LENGTH * libm::sin(angle1),
        );
        let second_center = elbow
            + Vector::new(
                0.5 * LINK_LENGTH * libm::cos(angle2),
                0.5 * LINK_LENGTH * libm::sin(angle2),
            );
        let elbow_velocity = state.shoulder_velocity + state.elbow_velocity;
        let first_velocity = Vector::new(
            -0.5 * LINK_LENGTH * state.shoulder_velocity * libm::sin(angle1),
            0.5 * LINK_LENGTH * state.shoulder_velocity * libm::cos(angle1),
        );
        let second_velocity = Vector::new(
            -LINK_LENGTH * state.shoulder_velocity * libm::sin(angle1)
                - 0.5 * LINK_LENGTH * elbow_velocity * libm::sin(angle2),
            LINK_LENGTH * state.shoulder_velocity * libm::cos(angle1)
                + 0.5 * LINK_LENGTH * elbow_velocity * libm::cos(angle2),
        );
        let link1 = world.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(first_center)
                .linvel(first_velocity)
                .rotation(angle1)
                .angvel(state.shoulder_velocity)
                .angular_damping(params.joint_damping),
        );
        let link2 = world.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(second_center)
                .linvel(second_velocity)
                .rotation(angle2)
                .angvel(state.shoulder_velocity + state.elbow_velocity)
                .angular_damping(params.joint_damping),
        );
        let collider = ColliderBuilder::cuboid(LINK_LENGTH * 0.5, LINK_WIDTH * 0.5)
            .density(LINK_DENSITY)
            .build();
        world
            .colliders
            .insert_with_parent(collider, link1, &mut world.bodies);
        let collider = ColliderBuilder::cuboid(LINK_LENGTH * 0.5, LINK_WIDTH * 0.5)
            .density(LINK_DENSITY)
            .build();
        world
            .colliders
            .insert_with_parent(collider, link2, &mut world.bodies);

        world.impulse_joints.insert(
            anchor,
            link1,
            RevoluteJointBuilder::new()
                .contacts_enabled(false)
                .local_anchor1(Vector::new(0.0, 0.0))
                .local_anchor2(Vector::new(-LINK_LENGTH * 0.5, 0.0)),
            true,
        );
        world.impulse_joints.insert(
            link1,
            link2,
            RevoluteJointBuilder::new()
                .contacts_enabled(false)
                .local_anchor1(Vector::new(LINK_LENGTH * 0.5, 0.0))
                .local_anchor2(Vector::new(-LINK_LENGTH * 0.5, 0.0)),
            true,
        );
        ReacherBodies {
            world,
            link1,
            link2,
        }
    }

    fn make_observation(&self) -> GymnasiumResult<Observation> {
        let episode = self.episode.as_ref().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("Reacher observation requested before reset".into())
        })?;
        Self::bodies_observation(&episode.bodies, episode.state)
    }

    /// The documented 14-value observation: both links' full rigid-body state, then the target
    /// carried by `state`.
    fn bodies_observation(
        bodies: &ReacherBodies,
        state: ReacherState,
    ) -> GymnasiumResult<Observation> {
        let body1 = &bodies.world.bodies[bodies.link1];
        let body2 = &bodies.world.bodies[bodies.link2];
        classic_control::observation([
            body1.translation().x,
            body1.translation().y,
            body1.rotation().angle(),
            body1.linvel().x,
            body1.linvel().y,
            body1.angvel(),
            body2.translation().x,
            body2.translation().y,
            body2.rotation().angle(),
            body2.linvel().x,
            body2.linvel().y,
            body2.angvel(),
            state.target_x,
            state.target_y,
        ])
    }

    fn state_from_world(target_x: f64, target_y: f64, bodies: &ReacherBodies) -> ReacherState {
        let body1 = &bodies.world.bodies[bodies.link1];
        let body2 = &bodies.world.bodies[bodies.link2];
        ReacherState::new(
            wrap_angle(body1.rotation().angle()),
            wrap_angle(body2.rotation().angle() - body1.rotation().angle()),
            body1.angvel(),
            body2.angvel() - body1.angvel(),
            target_x,
            target_y,
        )
    }

    fn reset_candidate(
        &mut self,
        requested: Option<ReacherState>,
        params: ReacherParams,
        seed: Option<u64>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let mut seeded_candidate = seed.map(|seed| classic_control::seeded_rng(Some(seed)));
        let state = requested.unwrap_or_else(|| match seeded_candidate.as_mut() {
            Some(rng) => Self::sample_state(&params, rng),
            None => Self::sample_state(&params, &mut self.rng),
        });
        state.validate(&params)?;
        let bodies = Self::build_bodies(state, &params);
        let observation = Self::bodies_observation(&bodies, state)?;
        if let Some(candidate_rng) = seeded_candidate {
            self.rng = candidate_rng;
        }
        self.cfg.params = params;
        self.episode = Some(ReacherEpisode { state, bodies });
        let info = contract::reset_info(&params, tag);
        Ok(ResetReturn { observation, info })
    }

    fn render_text(&self) -> String {
        match self.state() {
            Some(state) => format!(
                "Reacher shoulder={:.3} elbow={:.3} target=({:.3}, {:.3})\n{}",
                state.shoulder_angle,
                state.elbow_angle,
                state.target_x,
                state.target_y,
                text_strip(state.target_x, state.target_y)
            ),
            None => "Reacher <needs reset>".to_owned(),
        }
    }
}

impl Env for ReacherEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = ReacherConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }
    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self> {
        cfg.params.validate()?;
        if let Some(state) = cfg.initial_state {
            state.validate(&cfg.params)?;
        }
        let mut bounds = Vec::with_capacity(14);
        for _ in 0..2 {
            bounds.extend([
                (-2.0_f32, 2.0_f32),
                (-2.0, 2.0),
                (-f64_consts::PI as f32, f64_consts::PI as f32),
                (-MAX_OBSERVATION_SPEED, MAX_OBSERVATION_SPEED),
                (-MAX_OBSERVATION_SPEED, MAX_OBSERVATION_SPEED),
                (-MAX_OBSERVATION_SPEED, MAX_OBSERVATION_SPEED),
            ]);
        }
        bounds.extend([
            (-MAX_GOAL_RADIUS as f32, MAX_GOAL_RADIUS as f32),
            (-MAX_GOAL_RADIUS as f32, MAX_GOAL_RADIUS as f32),
        ]);
        Ok(Self {
            rng: classic_control::seeded_rng(cfg.seed),
            cfg,
            action_space: BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0)?,
            observation_space: BoxSpace::new_independent_bounds(vec![14], bounds)?,
            episode: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        if action.shape() != [2] {
            return Err(GymnasiumError::ValueError(format!(
                "Reacher action must have shape [2], got {:?}",
                action.shape()
            )));
        }
        if action.as_slice_memory_order().is_none() {
            return Err(GymnasiumError::ValueError(
                "Reacher action must be contiguous".into(),
            ));
        }
        // A reversed view is contiguous, but memory order is [elbow, shoulder].
        // Index the shape in logical order so the documented action axes stay stable.
        let values = [action[[0]], action[[1]]];
        if values.iter().any(|value| !value.is_finite()) {
            return Err(GymnasiumError::ValueError(
                "Reacher action must contain only finite values".into(),
            ));
        }
        let Some(episode) = self.episode.as_mut() else {
            return Err(GymnasiumError::EnvLifecycleError(
                "Reacher step called before reset".into(),
            ));
        };
        let state = episode.state;
        let applied = [values[0].clamp(-1.0, 1.0), values[1].clamp(-1.0, 1.0)];
        let bodies = &mut episode.bodies;
        let torque1 = f64::from(applied[0]) * self.cfg.params.max_torque;
        let torque2 = f64::from(applied[1]) * self.cfg.params.max_torque;
        bodies.world.bodies[bodies.link1].set_angular_damping(self.cfg.params.joint_damping);
        bodies.world.bodies[bodies.link2].set_angular_damping(self.cfg.params.joint_damping);
        for _ in 0..SUBSTEPS {
            bodies.world.bodies[bodies.link1].reset_torques(true);
            bodies.world.bodies[bodies.link2].reset_torques(true);
            bodies.world.bodies[bodies.link1].add_torque(torque1 - torque2, true);
            bodies.world.bodies[bodies.link2].add_torque(torque2, true);
            bodies.world.step();
            bodies.world.bodies[bodies.link1].reset_torques(true);
            bodies.world.bodies[bodies.link2].reset_torques(true);
        }
        let next_state = Self::state_from_world(state.target_x, state.target_y, bodies);
        let observation = Self::bodies_observation(bodies, next_state)?;
        let tip_x = bodies.world.bodies[bodies.link2].translation().x
            + 0.5 * LINK_LENGTH * libm::cos(bodies.world.bodies[bodies.link2].rotation().angle());
        let tip_y = bodies.world.bodies[bodies.link2].translation().y
            + 0.5 * LINK_LENGTH * libm::sin(bodies.world.bodies[bodies.link2].rotation().angle());
        let distance = libm::hypot(tip_x - state.target_x, tip_y - state.target_y);
        let effort = f64::from(applied[0] * applied[0] + applied[1] * applied[1]);
        episode.state = next_state;
        Ok(StepReturn {
            observation,
            reward: (-(distance + EFFORT_WEIGHT * effort)) as f32,
            terminated: false,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        let state = self.cfg.initial_state;
        self.reset_candidate(state, self.cfg.params, None, None)
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        reacher_reset_candidate(options, self.cfg.params, self.cfg.initial_state).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let candidate = reacher_reset_candidate(&options, self.cfg.params, self.cfg.initial_state)?;
        self.reset_candidate(
            candidate.state,
            candidate.params,
            candidate.seed,
            candidate.tag.as_deref(),
        )
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        classic_control::render_frame(
            &self.cfg.render_mode,
            "Reacher",
            RenderSize::Fixed {
                width: 500,
                height: 500,
            },
            || self.render_text(),
            || {
                let observation = self.make_observation()?;
                let values = observation.as_slice().ok_or_else(|| {
                    GymnasiumError::ValueError("Reacher observation must be contiguous".into())
                })?;
                Ok(draw_scene(values, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some((1.0 / DT).round() as u32)
    }
}

impl ParameterizedEnv for ReacherEnv {
    type Params = ReacherParams;

    fn params(&self) -> &Self::Params {
        &self.cfg.params
    }

    fn validate_params(&self, params: &Self::Params) -> GymnasiumResult<()> {
        contract::validate_write(self.params(), params)?;
        if let Some(state) = self.cfg.initial_state {
            state.validate(params)?;
        }
        if let Some(state) = self.state() {
            // A live target is part of the state, so a goal-radius reduction cannot silently
            // leave that state outside the newly accepted parameter domain. Live solver rates
            // can exceed the reset-only velocity bound after valid actions.
            state.validate_live(params)?;
        }
        Ok(())
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        params.validate()?;
        if let Some(values) = initial_state {
            ReacherState::from_values(values)?.validate(params)?;
        }
        Ok(())
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.cfg.params = params;
        Ok(())
    }
}

fn wrap_angle(value: f64) -> f64 {
    (value + f64_consts::PI).rem_euclid(2.0 * f64_consts::PI) - f64_consts::PI
}

struct ReacherResetCandidate {
    params: ReacherParams,
    state: Option<ReacherState>,
    seed: Option<u64>,
    tag: Option<String>,
}

fn reacher_reset_candidate(
    options: &ResetOptions,
    current_params: ReacherParams,
    configured_state: Option<ReacherState>,
) -> GymnasiumResult<ReacherResetCandidate> {
    use gymnasium_core::ParamWritePolicy;

    let request = options.native_scalar_reset()?;
    let mut params = current_params;
    if let Some(map) = request.params {
        params.apply_map(map, ParamWritePolicy::DynamicOnly)?;
    }
    params.validate()?;
    let requested = request
        .initial_state
        .as_deref()
        .map(ReacherState::from_values)
        .transpose()?;
    let state = requested.or(configured_state);
    if let Some(state) = state {
        state.validate(&params)?;
    }
    Ok(ReacherResetCandidate {
        params,
        state,
        seed: request.seed,
        tag: request.tag.map(str::to_owned),
    })
}

fn draw_scene(values: &[f32], _params: &ReacherParams) -> Scene {
    if values.len() != 14 {
        return Scene {
            primitives: Vec::new(),
            aspect_ratio: 1.0,
        };
    }
    // Leave room for the full one-meter reach and marker radius on the normalized [-1, 1]
    // canvas. Keep all geometry on one world-to-scene scale; clipping individual points changes
    // link lengths at full extension.
    let scale = 0.9 / (LINK_LENGTH * 2.0) as f32;
    let point = |x: f32, y: f32| (x * scale, y * scale);
    let half_width = 0.5 * LINK_WIDTH as f32 * scale;
    let mut primitives = Vec::with_capacity(7);
    primitives.push(Primitive::Circle {
        x: 0.0,
        y: 0.0,
        radius: half_width,
        color: [50, 50, 50, 255],
    });
    for (offset, color) in [(0, [230, 140, 40, 255]), (6, [70, 130, 220, 255])] {
        let (x, y) = point(values[offset], values[offset + 1]);
        let angle = values[offset + 2];
        let half = 0.5 * LINK_LENGTH as f32;
        let (x1, y1) = point(
            values[offset] - half * angle.cos(),
            values[offset + 1] - half * angle.sin(),
        );
        let (x2, y2) = point(
            values[offset] + half * angle.cos(),
            values[offset + 1] + half * angle.sin(),
        );
        primitives.push(Primitive::Line {
            x1,
            y1,
            x2,
            y2,
            width: LINK_WIDTH as f32 * scale,
            color,
        });
        primitives.push(Primitive::Circle {
            x,
            y,
            radius: half_width,
            color,
        });
    }
    let (tx, ty) = point(values[12], values[13]);
    let tip_x = values[6] + 0.5 * LINK_LENGTH as f32 * values[8].cos();
    let tip_y = values[7] + 0.5 * LINK_LENGTH as f32 * values[8].sin();
    let (tip_x, tip_y) = point(tip_x, tip_y);
    primitives.push(Primitive::Circle {
        x: tx,
        y: ty,
        radius: 0.06 * scale,
        color: [60, 190, 80, 255],
    });
    primitives.push(Primitive::Circle {
        x: tip_x,
        y: tip_y,
        radius: half_width,
        color: [230, 140, 40, 255],
    });
    Scene {
        primitives,
        aspect_ratio: 1.0,
    }
}

fn text_strip(x: f64, y: f64) -> String {
    let mut cells = ['.'; 21];
    cells[10] = '+';
    let index = (((x + MAX_GOAL_RADIUS) / (2.0 * MAX_GOAL_RADIUS) * 20.0).round() as usize).min(20);
    cells[index] = 'G';
    let rows = (y >= 0.0) as usize;
    format!(
        "{}\n{}",
        if rows == 1 {
            "      target y >= 0"
        } else {
            "      target y < 0"
        },
        cells.iter().collect::<String>()
    )
}

/// Stateless scene entry point for the documented observation vector.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    ReacherEnv::scene_from_observation(observation, params)
}

/// Registers [`ReacherEnv`] under [`REACHER_ID`] in `registry`.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if `registry` already holds that
/// ID (see [`Registry::register`]), and propagates [`ReacherEnv::spec`] errors.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<ReacherEnv>(ReacherEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(seed: u64) -> ReacherEnv {
        ReacherEnv::new(ReacherConfig::default().with_seed(seed)).unwrap()
    }

    #[test]
    fn forward_kinematics_and_observation_expose_both_links() {
        for (shoulder, elbow) in [
            (0.0, 0.0),
            (f64_consts::FRAC_PI_2, 0.0),
            (0.0, f64_consts::FRAC_PI_2),
            (-0.4, 0.9),
        ] {
            let state = ReacherState::new(shoulder, elbow, 0.0, 0.0, 0.1, 0.0);
            let mut env =
                ReacherEnv::new(ReacherConfig::default().with_initial_state(state)).unwrap();
            let observation = env.reset().unwrap().observation;
            let values = observation.as_slice().unwrap();
            let elbow_x = LINK_LENGTH * shoulder.cos();
            let elbow_y = LINK_LENGTH * shoulder.sin();
            let end_x = elbow_x + LINK_LENGTH * (shoulder + elbow).cos();
            let end_y = elbow_y + LINK_LENGTH * (shoulder + elbow).sin();
            assert_eq!(values.len(), 14);
            assert!((f64::from(values[0]) - f64::midpoint(0.0, elbow_x)).abs() < 1.0e-6);
            assert!((f64::from(values[1]) - f64::midpoint(0.0, elbow_y)).abs() < 1.0e-6);
            assert!((f64::from(values[6]) - f64::midpoint(elbow_x, end_x)).abs() < 1.0e-6);
            assert!((f64::from(values[7]) - f64::midpoint(elbow_y, end_y)).abs() < 1.0e-6);
            assert_eq!(&values[12..], &[0.1, 0.0]);
        }
    }

    #[test]
    fn zero_action_stays_stationary_without_gravity() {
        let state = ReacherState::new(0.2, -0.4, 0.0, 0.0, 0.1, 0.0);
        let mut env = ReacherEnv::new(ReacherConfig::default().with_initial_state(state)).unwrap();
        let initial = env.reset().unwrap().observation;
        let next = env.step(ReacherEnv::action(0.0, 0.0).unwrap()).unwrap();
        for (before, after) in initial
            .as_slice()
            .unwrap()
            .iter()
            .zip(next.observation.as_slice().unwrap())
        {
            assert!((before - after).abs() < 1.0e-7);
        }
        let tip_x = f64::midpoint(0.2_f64.cos(), (-0.2_f64).cos());
        let tip_y = f64::midpoint(0.2_f64.sin(), (-0.2_f64).sin());
        let expected_reward = -(tip_x - 0.1).hypot(tip_y) as f32;
        assert!((next.reward - expected_reward).abs() < 1.0e-6);
        assert!(!next.terminated && !next.truncated);
    }

    #[test]
    fn positive_joint_torque_changes_joint_velocity_in_positive_direction() {
        let state = ReacherState::new(0.0, 0.0, 0.0, 0.0, 0.1, 0.0);
        let mut shoulder =
            ReacherEnv::new(ReacherConfig::default().with_initial_state(state)).unwrap();
        let mut elbow =
            ReacherEnv::new(ReacherConfig::default().with_initial_state(state)).unwrap();
        shoulder.reset().unwrap();
        elbow.reset().unwrap();
        shoulder
            .step(ReacherEnv::action(0.5, 0.0).unwrap())
            .unwrap();
        elbow.step(ReacherEnv::action(0.0, 0.5).unwrap()).unwrap();
        assert!(
            shoulder
                .state()
                .expect("Reacher state should be available after reset and step")
                .shoulder_velocity
                > 0.0
        );
        assert!(
            elbow
                .state()
                .expect("Reacher state should be available after reset and step")
                .elbow_velocity
                > 0.0
        );
    }

    #[test]
    fn seeded_reset_replays_and_bad_actions_are_atomic() {
        let mut a = env(42);
        let mut b = env(42);
        let first_a = a.reset().unwrap().observation;
        let first_b = b.reset().unwrap().observation;
        assert_eq!(first_a, first_b);
        let observation = first_a.as_slice().unwrap();
        assert!(f64::from(observation[12]).hypot(f64::from(observation[13])) <= 0.25);
        let prior = a.state();
        let prior_observation = a.make_observation().unwrap();
        let bad = ReacherEnv::action(f32::NAN, 0.0).unwrap();
        assert!(a.step(bad).is_err());
        assert_eq!(a.state(), prior);
        assert_eq!(a.make_observation().unwrap(), prior_observation);
        let next_a = a
            .reset_with(ResetOptions::new().with_seed(99))
            .unwrap()
            .observation;
        let next_b = b
            .reset_with(ResetOptions::new().with_seed(99))
            .unwrap()
            .observation;
        assert_eq!(next_a, next_b);
    }

    #[test]
    fn invalid_reset_and_parameter_updates_preserve_the_live_world() {
        let mut reacher = env(11);
        let mut control = env(11);
        let first_reacher = reacher.reset().unwrap().observation;
        let first_control = control.reset().unwrap().observation;
        assert_eq!(first_reacher, first_control);
        let before = reacher.make_observation().unwrap();
        assert!(
            reacher
                .reset_with(
                    ResetOptions::new()
                        .with_seed(999)
                        .with_initial_state(vec![0.0; 5])
                )
                .is_err()
        );
        assert_eq!(reacher.make_observation().unwrap(), before);
        let next_reacher = reacher.reset().unwrap().observation;
        let next_control = control.reset().unwrap().observation;
        assert_eq!(next_reacher, next_control);
        let old_state = reacher.state();
        let params = ReacherParams {
            max_torque: 3.0,
            ..*reacher.params()
        };
        reacher.set_params(params).unwrap();
        assert_eq!(reacher.state(), old_state);
        assert_eq!(reacher.make_observation().unwrap(), next_reacher);
    }

    /// Seed 2's reset geometry, pinned as `libm` computes it. x86_64 glibc puts both links' `y`
    /// one or two ulps away, which `tests/physics_trace_digests.rs` sees in the published trace
    /// from step 110; `libm` gives every architecture these bits.
    #[test]
    fn seeded_reset_geometry_matches_portable_libm_bits() {
        let params = ReacherParams::default();
        let state = ReacherEnv::sample_state(&params, &mut classic_control::seeded_rng(Some(2)));
        let bodies = ReacherEnv::build_bodies(state, &params);
        let link1 = &bodies.world.bodies[bodies.link1];
        let link2 = &bodies.world.bodies[bodies.link2];
        let bits = [
            link1.translation().x,
            link1.translation().y,
            link1.linvel().x,
            link1.linvel().y,
            link2.translation().x,
            link2.translation().y,
            link2.linvel().x,
            link2.linvel().y,
            state.target_x,
            state.target_y,
        ]
        .map(f64::to_bits);
        assert_eq!(
            bits,
            [
                0x3fb2_c06a_b5a0_b23c,
                0xbfce_987c_d9d7_a5fc,
                0,
                0,
                0x3fa8_43d7_3ca3_4cc2,
                0xbfcf_d025_20f7_16d1,
                0,
                0,
                0x3fc5_b5f2_cba9_9d87,
                0xbf72_6eeb_3fce_32c6,
            ],
            "{bits:#018x?}"
        );
    }

    #[test]
    fn scene_decoder_rejects_malformed_observations() {
        let mut env = env(2);
        let observation = env.reset().unwrap().observation;
        assert!(scene_from_observation(observation.as_slice().unwrap(), None).is_some());
        assert!(scene_from_observation(&[0.0; 13], None).is_none());
    }
}
