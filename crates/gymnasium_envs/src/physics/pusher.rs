//! Rapier-backed Pusher: move a puck to the goal by pushing it with a separately controlled body.
//!
//! The state is fully observed as `[pusher_x, pusher_y, pusher_vx, pusher_vy, puck_x,
//! puck_y, puck_vx, puck_vy, target_x, target_y]`. Dynamics use Rapier's f64 solver; observations
//! are f32. The action is normalized planar force on the pusher. The puck receives no direct
//! force, so it can move only by contact. Both circular bodies have rotation locked. This is a
//! new Rapier task, with no MuJoCo or Gymnasium trajectory-parity claim. Each 20 ms decision
//! advances through sixteen 1.25 ms Rapier steps to keep accepted mass and thrust corners within
//! the 4.55 m body-center wall bound. Scalar and vector execution are supported; lane-batch and
//! resident execution are unavailable because each env owns a non-copyable Rapier world. Pinned
//! reset positions stay within the wall faces at ±4.53; the position observation bounds use the
//! full ±5.0 arena extent so Rapier's finite contact solver tolerance remains observable instead
//! of being hidden by a state clamp.

use std::any;
use std::time::Duration;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, InfoValue, ParamField,
    ParamKind, ParamMutability, ParamSchema, ParameterizedEnv, Primitive, Registry, RenderMode,
    RenderOutput, ResetOptions, ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;
use rapier2d_f64::math::Vector;
use rapier2d_f64::prelude::{
    ColliderBuilder, IntegrationParameters, RigidBodyBuilder, RigidBodyHandle, SpringCoefficients,
};

use crate::classic_control;
use crate::classic_control::contract::{self, ClassicState};
use crate::classic_control::{ContinuousAction, Observation, RenderSize, impl_classic_config};

use super::world::PhysicsWorld;

/// Catalog ID for the planar Pusher task.
pub const PUSHER_ID: &str = "rs/physics/pusher";
/// Maximum decisions in one Pusher episode.
pub const PUSHER_MAX_EPISODE_STEPS: u64 = 300;

const ARENA_HALF: f64 = 5.0;
const WALL_HALF_THICKNESS: f64 = 0.12;
const BODY_RADIUS: f64 = 0.35;
const RESET_POSITION_BOUND: f64 = ARENA_HALF - BODY_RADIUS - 0.12;
const OBSERVATION_POSITION_BOUND: f64 = ARENA_HALF;
const DT: f64 = 0.02;
const SUBSTEPS: usize = 16;
const SUBSTEP_DT: f64 = DT / SUBSTEPS as f64;
const MAX_START_SPEED: f64 = 2.0;

const FIELDS: &[ParamField] = &[
    ParamField::new("pusher_mass", ParamKind::F64, 1.0, (0.1, 20.0))
        .with_default_range(0.5, 2.0)
        .with_mutability(ParamMutability::Dynamic)
        .with_doc("pusher body mass"),
    ParamField::new("puck_mass", ParamKind::F64, 1.0, (0.1, 20.0))
        .with_default_range(0.5, 2.0)
        .with_mutability(ParamMutability::Dynamic)
        .with_doc("puck body mass"),
    ParamField::new("thrust", ParamKind::F64, 12.0, (0.1, 100.0))
        .with_default_range(6.0, 24.0)
        .with_mutability(ParamMutability::Dynamic)
        .with_doc("maximum force applied to the pusher by a unit action"),
    ParamField::new("damping", ParamKind::F64, 0.8, (0.0, 20.0))
        .with_default_range(0.2, 1.6)
        .with_mutability(ParamMutability::Dynamic)
        .with_doc("linear velocity damping for both bodies"),
    ParamField::new("success_radius", ParamKind::F64, 0.45, (0.1, 1.5))
        .with_default_range(0.25, 0.8)
        .with_mutability(ParamMutability::Dynamic)
        .with_doc("puck-to-target distance at which the episode succeeds"),
];

/// Tunable Pusher physics and success threshold. Defaults are 1 kg for each mass, 12 N thrust,
/// 0.8 linear damping, and a 0.45 m success radius. Accepted ranges are `[0.1, 20]` kg for each
/// mass, `[0.1, 100]` N for thrust, `[0, 20]` for damping, and `[0.1, 1.5]` m for the success
/// radius. All parameters are dynamically mutable. The solver step and arena are fixed so the
/// registered decision interval and observation space do not change with parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PusherParams {
    /// Pusher mass in kilograms; default 1, range `[0.1, 20]`.
    pub pusher_mass: f64,
    /// Puck mass in kilograms; default 1, range `[0.1, 20]`.
    pub puck_mass: f64,
    /// Maximum force applied to the pusher by a unit action, in newtons; default 12, range `[0.1, 100]`.
    pub thrust: f64,
    /// Linear velocity damping for both bodies; default 0.8, range `[0, 20]`.
    pub damping: f64,
    /// Puck-to-target distance for success, in meters; default 0.45, range `[0.1, 1.5]`.
    pub success_radius: f64,
}

impl Default for PusherParams {
    fn default() -> Self {
        Self::defaults()
    }
}

impl EnvParams for PusherParams {
    fn schema() -> ParamSchema {
        ParamSchema::new(FIELDS)
    }

    fn defaults() -> Self {
        Self {
            pusher_mass: 1.0,
            puck_mass: 1.0,
            thrust: 12.0,
            damping: 0.8,
            success_radius: 0.45,
        }
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.pusher_mass,
            self.puck_mass,
            self.thrust,
            self.damping,
            self.success_radius,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        let [pusher_mass, puck_mass, thrust, damping, success_radius] = values else {
            return Err(GymnasiumError::ValueError(format!(
                "Pusher parameter vector needs exactly 5 values, got {}",
                values.len()
            )));
        };
        Ok(Self {
            pusher_mass: *pusher_mass,
            puck_mass: *puck_mass,
            thrust: *thrust,
            damping: *damping,
            success_radius: *success_radius,
        })
    }
}

/// Complete observable state in meters and meters per second. Field order matches the
/// observation. Reset positions must be finite and in `[-4.53, 4.53]` m; velocities must be
/// finite and in `[-2, 2]` m/s. Pusher and puck centers must be at least 0.72 m apart, and the
/// puck must start farther from the target than `success_radius`. Construction and reset
/// preflight validate these constraints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PusherState {
    /// Pusher horizontal position in meters; reset range `[-4.53, 4.53]`.
    pub pusher_x: f64,
    /// Pusher vertical position in meters; reset range `[-4.53, 4.53]`.
    pub pusher_y: f64,
    /// Pusher horizontal velocity in meters per second; reset range `[-2, 2]`.
    pub pusher_vx: f64,
    /// Pusher vertical velocity in meters per second; reset range `[-2, 2]`.
    pub pusher_vy: f64,
    /// Puck horizontal position in meters; reset range `[-4.53, 4.53]`.
    pub puck_x: f64,
    /// Puck vertical position in meters; reset range `[-4.53, 4.53]`.
    pub puck_y: f64,
    /// Puck horizontal velocity in meters per second; reset range `[-2, 2]`.
    pub puck_vx: f64,
    /// Puck vertical velocity in meters per second; reset range `[-2, 2]`.
    pub puck_vy: f64,
    /// Target horizontal position in meters; reset range `[-4.53, 4.53]`.
    pub target_x: f64,
    /// Target vertical position in meters; reset range `[-4.53, 4.53]`.
    pub target_y: f64,
}

impl PusherState {
    /// Creates a state in observation order: pusher position and velocity, puck position and
    /// velocity, then target position. The values are checked when used as a reset state.
    #[must_use]
    pub const fn new(values: [f64; 10]) -> Self {
        Self {
            pusher_x: values[0],
            pusher_y: values[1],
            pusher_vx: values[2],
            pusher_vy: values[3],
            puck_x: values[4],
            puck_y: values[5],
            puck_vx: values[6],
            puck_vy: values[7],
            target_x: values[8],
            target_y: values[9],
        }
    }

    fn values(self) -> [f64; 10] {
        [
            self.pusher_x,
            self.pusher_y,
            self.pusher_vx,
            self.pusher_vy,
            self.puck_x,
            self.puck_y,
            self.puck_vx,
            self.puck_vy,
            self.target_x,
            self.target_y,
        ]
    }

    fn observation(self) -> GymnasiumResult<Observation> {
        TensorLike::from_shape_vec(
            &[10],
            self.values()
                .into_iter()
                .map(|value| value as f32)
                .collect(),
        )
    }

    fn validate_fields(self) -> GymnasiumResult<()> {
        let values = self.values();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(GymnasiumError::InvalidConfigError(
                "Pusher initial_state fields must all be finite".to_string(),
            ));
        }
        for (name, position) in [
            ("pusher_x", self.pusher_x),
            ("pusher_y", self.pusher_y),
            ("puck_x", self.puck_x),
            ("puck_y", self.puck_y),
            ("target_x", self.target_x),
            ("target_y", self.target_y),
        ] {
            if position.abs() > RESET_POSITION_BOUND {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Pusher initial_state {name} must be within [{}, {}], got {position}",
                    -RESET_POSITION_BOUND, RESET_POSITION_BOUND,
                )));
            }
        }
        for (name, velocity) in [
            ("pusher_vx", self.pusher_vx),
            ("pusher_vy", self.pusher_vy),
            ("puck_vx", self.puck_vx),
            ("puck_vy", self.puck_vy),
        ] {
            if velocity.abs() > MAX_START_SPEED {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Pusher initial_state {name} must be within [{}, {}], got {velocity}",
                    -MAX_START_SPEED, MAX_START_SPEED,
                )));
            }
        }
        let separation = libm::hypot(self.pusher_x - self.puck_x, self.pusher_y - self.puck_y);
        if separation < 2.0 * BODY_RADIUS + 0.02 {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "Pusher and puck initial positions must be separated by at least {}, got {separation}",
                2.0 * BODY_RADIUS + 0.02,
            )));
        }
        Ok(())
    }
}

impl ClassicState for PusherState {
    type Params = PusherParams;
    const ENV_NAME: &'static str = "Pusher";
    const FIELD_NAMES: &'static [&'static str] = &[
        "pusher_x",
        "pusher_y",
        "pusher_vx",
        "pusher_vy",
        "puck_x",
        "puck_y",
        "puck_vx",
        "puck_vy",
        "target_x",
        "target_y",
    ];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let values: [f64; 10] = values.try_into().ok()?;
        Some(Self::new(values))
    }

    fn validate(&self, params: &PusherParams) -> GymnasiumResult<()> {
        self.validate_fields()?;
        validate_state_goal(*self, params)
    }
}

/// Construction options for Pusher. `new` validates `params` and any `initial_state`; reset
/// preflight checks option overrides without changing the environment. A reset option seed
/// overrides this construction seed for that reset.
#[derive(Clone, Debug, Default)]
pub struct PusherConfig {
    /// Optional seed for the environment's reset generator; a seed supplied to `reset_with`
    /// takes precedence for that reset.
    pub seed: Option<u64>,
    /// Requested render output.
    pub render_mode: RenderMode,
    /// Optional pinned reset state; `new` validates it against `params`.
    pub initial_state: Option<PusherState>,
    /// Pusher parameters; validated during construction and reset preflight.
    pub params: PusherParams,
}

impl_classic_config!(PusherConfig, PusherState, PusherParams);

#[derive(Debug)]
struct PusherBodies {
    world: PhysicsWorld,
    pusher: RigidBodyHandle,
    puck: RigidBodyHandle,
}

#[derive(Debug)]
struct PusherEpisode {
    state: PusherState,
    bodies: PusherBodies,
}

/// Controls a circular pusher that moves a puck toward a target through contact.
///
/// The reward favors bringing the puck to the target, and the episode succeeds
/// when the puck enters the configured success radius.
#[derive(Debug)]
pub struct PusherEnv {
    cfg: PusherConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    episode: Option<PusherEpisode>,
}

impl PusherEnv {
    /// Nominal serial cost of one world-step in nanoseconds, which sizes the catalog vector's
    /// threaded step (`crate::threading`) and nothing else: the reference host's release build on
    /// one P-core, stepping 1,024 random-action worlds.
    pub(crate) const LANE_STEP_NS: u64 = 17_400;

    /// Returns the current episode state, or `None` before reset.
    #[must_use]
    pub const fn state(&self) -> Option<PusherState> {
        match &self.episode {
            Some(episode) => Some(episode.state),
            None => None,
        }
    }

    /// Builds an `[x, y]` continuous action tensor.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] only if `ndarray` rejects the
    /// two-element shape, which cannot happen for two values. Values are not
    /// checked here; [`Env::step`] rejects non-finite components and clips finite
    /// ones to the action bounds.
    pub fn action(x: f32, y: f32) -> GymnasiumResult<ContinuousAction> {
        TensorLike::from_shape_vec(&[2], vec![x, y])
    }

    /// Builds the registration [`EnvSpec`] for this environment.
    ///
    /// # Errors
    ///
    /// Propagates the [`GymnasiumError::ValueError`] that the [`EnvSpec`] builders
    /// return for invalid metadata. The constant metadata used here passes that
    /// validation, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(PUSHER_ID, any::type_name::<Self>())?
            .with_max_episode_steps(PUSHER_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_secs_f64(DT))?
            .with_reward_range(Some(-15.0), Some(5.0))
            .map(classic_control::finish_spec)
    }

    fn sample_state(rng: &mut StdRng) -> PusherState {
        use rand::RngExt;

        // The pusher starts behind the puck and the goal lies beyond it. Small independent
        // vertical offsets keep the arrangement solvable without making every reset identical.
        let base_y = rng.random_range(-1.0..1.0);
        let pusher_y = base_y + rng.random_range(-0.18..0.18);
        let puck_y = base_y + rng.random_range(-0.12..0.12);
        let target_y = base_y + rng.random_range(-0.2..0.2);
        let puck_x = rng.random_range(-0.2..0.2);
        PusherState::new([
            rng.random_range(-2.0..-1.5),
            pusher_y,
            0.0,
            0.0,
            puck_x,
            puck_y,
            0.0,
            0.0,
            rng.random_range(2.0..3.0),
            target_y,
        ])
    }

    fn make_world(state: PusherState, params: &PusherParams) -> PusherBodies {
        let mut integration_parameters = IntegrationParameters {
            dt: SUBSTEP_DT,
            ..IntegrationParameters::default()
        };
        // The accepted mass range and maximum thrust can load a fixed wall through a heavy
        // pusher and light puck. Stiffen fixed-body contacts at this 1.25 ms physics step so the
        // solver keeps those impacts within the existing 2 cm wall-face allowance.
        integration_parameters.static_contact_softness = SpringCoefficients::new(640.0, 10.0);
        let mut world = PhysicsWorld::with_integration_parameters(
            Vector::new(0.0, 0.0),
            integration_parameters,
        );
        let wall = world.bodies.insert(RigidBodyBuilder::fixed().build());
        for (x, y, hx, hy) in [
            (0.0, -ARENA_HALF, ARENA_HALF, WALL_HALF_THICKNESS),
            (0.0, ARENA_HALF, ARENA_HALF, WALL_HALF_THICKNESS),
            (-ARENA_HALF, 0.0, WALL_HALF_THICKNESS, ARENA_HALF),
            (ARENA_HALF, 0.0, WALL_HALF_THICKNESS, ARENA_HALF),
        ] {
            let collider = ColliderBuilder::cuboid(hx, hy)
                .translation(Vector::new(x, y))
                .friction(0.8)
                .restitution(0.0)
                .build();
            world
                .colliders
                .insert_with_parent(collider, wall, &mut world.bodies);
        }
        let pusher = world.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(state.pusher_x, state.pusher_y))
                .linvel(Vector::new(state.pusher_vx, state.pusher_vy))
                .additional_mass(params.pusher_mass)
                .linear_damping(params.damping)
                .lock_rotations()
                .build(),
        );
        let puck = world.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(state.puck_x, state.puck_y))
                .linvel(Vector::new(state.puck_vx, state.puck_vy))
                .additional_mass(params.puck_mass)
                .linear_damping(params.damping)
                .lock_rotations()
                .build(),
        );
        for body in [pusher, puck] {
            world.colliders.insert_with_parent(
                ColliderBuilder::ball(BODY_RADIUS)
                    .density(0.0)
                    .friction(0.9)
                    .restitution(0.0)
                    .build(),
                body,
                &mut world.bodies,
            );
        }
        PusherBodies {
            world,
            pusher,
            puck,
        }
    }

    fn reset_state(
        &mut self,
        pinned: Option<PusherState>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = pinned.unwrap_or_else(|| Self::sample_state(&mut self.rng));
        state.validate(&self.cfg.params)?;
        let bodies = Self::make_world(state, &self.cfg.params);
        let observation = state.observation()?;
        let info = contract::reset_info(&self.cfg.params, tag);
        self.episode = Some(PusherEpisode { state, bodies });
        Ok(ResetReturn { observation, info })
    }

    fn current_render_scene(&self) -> GymnasiumResult<Scene> {
        let episode = self.episode.as_ref().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("Pusher render requires reset before render".into())
        })?;
        Ok(scene_for_state(episode.state, &self.cfg.params))
    }
}

impl Env for PusherEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = PusherConfig;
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
        validate_params(&cfg.params)?;
        if let Some(state) = cfg.initial_state {
            state.validate(&cfg.params)?;
        }
        Ok(Self {
            rng: classic_control::seeded_rng(cfg.seed),
            cfg,
            action_space: BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![10],
                vec![
                    (
                        -(OBSERVATION_POSITION_BOUND as f32),
                        OBSERVATION_POSITION_BOUND as f32,
                    ),
                    (
                        -(OBSERVATION_POSITION_BOUND as f32),
                        OBSERVATION_POSITION_BOUND as f32,
                    ),
                    (f32::NEG_INFINITY, f32::INFINITY),
                    (f32::NEG_INFINITY, f32::INFINITY),
                    (
                        -(OBSERVATION_POSITION_BOUND as f32),
                        OBSERVATION_POSITION_BOUND as f32,
                    ),
                    (
                        -(OBSERVATION_POSITION_BOUND as f32),
                        OBSERVATION_POSITION_BOUND as f32,
                    ),
                    (f32::NEG_INFINITY, f32::INFINITY),
                    (f32::NEG_INFINITY, f32::INFINITY),
                    (
                        -(OBSERVATION_POSITION_BOUND as f32),
                        OBSERVATION_POSITION_BOUND as f32,
                    ),
                    (
                        -(OBSERVATION_POSITION_BOUND as f32),
                        OBSERVATION_POSITION_BOUND as f32,
                    ),
                ],
            )?,
            episode: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        if action.shape() != [2] {
            return Err(GymnasiumError::ValueError(
                "Pusher action must contain two finite values with shape [2]".into(),
            ));
        }
        if action.as_slice_memory_order().is_none() {
            return Err(GymnasiumError::ValueError(
                "Pusher action must be contiguous with shape [2]".into(),
            ));
        }
        // Read shape axes in logical order; a reversed contiguous view has reversed memory order.
        let values = [action[[0]], action[[1]]];
        if values.iter().any(|value| !value.is_finite()) {
            return Err(GymnasiumError::ValueError(
                "Pusher action must contain two finite values with shape [2]".into(),
            ));
        }
        let episode = self.episode.as_mut().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("Pusher step called before reset".into())
        })?;
        let current = episode.state;
        let [ax, ay] = [values[0].clamp(-1.0, 1.0), values[1].clamp(-1.0, 1.0)];
        let bodies = &mut episode.bodies;
        for _ in 0..SUBSTEPS {
            bodies
                .world
                .bodies
                .get_mut(bodies.pusher)
                .expect("pusher handle is live")
                .add_force(
                    Vector::new(
                        f64::from(ax) * self.cfg.params.thrust,
                        f64::from(ay) * self.cfg.params.thrust,
                    ),
                    true,
                );
            bodies.world.step();
            bodies
                .world
                .bodies
                .get_mut(bodies.pusher)
                .expect("pusher handle is live")
                .reset_forces(false);
        }
        let pusher_body = bodies
            .world
            .bodies
            .get(bodies.pusher)
            .expect("pusher handle is live");
        let puck_body = bodies
            .world
            .bodies
            .get(bodies.puck)
            .expect("puck handle is live");
        let pusher_pos = pusher_body.translation();
        let pusher_vel = pusher_body.linvel();
        let puck_pos = puck_body.translation();
        let puck_vel = puck_body.linvel();
        let state = PusherState::new([
            pusher_pos.x,
            pusher_pos.y,
            pusher_vel.x,
            pusher_vel.y,
            puck_pos.x,
            puck_pos.y,
            puck_vel.x,
            puck_vel.y,
            current.target_x,
            current.target_y,
        ]);
        let target_distance =
            libm::hypot(state.puck_x - state.target_x, state.puck_y - state.target_y);
        let approach_distance =
            libm::hypot(state.pusher_x - state.puck_x, state.pusher_y - state.puck_y);
        let success = target_distance <= self.cfg.params.success_radius;
        let reward =
            (-target_distance - 0.08 * approach_distance - 0.02 * f64::from(ax * ax + ay * ay)
                + if success { 5.0 } else { 0.0 }) as f32;
        let observation = state.observation()?;
        episode.state = state;
        let mut info = Info::new();
        info.insert(gymnasium_core::IS_SUCCESS_KEY, InfoValue::Bool(success));
        Ok(StepReturn {
            observation,
            reward,
            terminated: success,
            truncated: false,
            info,
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_state(self.cfg.initial_state, None)
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        contract::decode_configured_reset(options, self.cfg.params, self.cfg.initial_state)
            .map(drop)
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let candidate =
            contract::decode_configured_reset(&options, self.cfg.params, self.cfg.initial_state)?;
        if let Some(seed) = candidate.seed {
            self.rng = classic_control::seeded_rng(Some(seed));
        }
        if candidate.params_supplied {
            self.cfg.params = candidate.params;
        }
        self.reset_state(candidate.state, candidate.tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        classic_control::render_frame(
            &self.cfg.render_mode,
            "Pusher",
            RenderSize::Fixed {
                width: 500,
                height: 500,
            },
            || self.render_text(),
            || self.current_render_scene(),
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some((1.0 / DT).round() as u32)
    }
}

impl PusherEnv {
    fn render_text(&self) -> String {
        match self.episode.as_ref() {
            Some(episode) => format!(
                "Pusher pusher=({:.2},{:.2}) puck=({:.2},{:.2}) target=({:.2},{:.2})",
                episode.state.pusher_x,
                episode.state.pusher_y,
                episode.state.puck_x,
                episode.state.puck_y,
                episode.state.target_x,
                episode.state.target_y,
            ),
            None => "Pusher <needs reset>".to_string(),
        }
    }
}

impl ParameterizedEnv for PusherEnv {
    type Params = PusherParams;

    fn params(&self) -> &Self::Params {
        &self.cfg.params
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        self.validate_params(params)?;
        if let Some(values) = initial_state {
            let state = PusherState::from_values(values)?;
            state.validate(params)?;
        }
        Ok(())
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        if params == self.cfg.params {
            return Ok(());
        }
        // The pinned reset state must stay admissible, or the next plain reset would fail.
        if let Some(state) = self.cfg.initial_state {
            state.validate(&params)?;
        }

        if let Some(episode) = self.episode.as_mut() {
            let bodies = &mut episode.bodies;
            if params.pusher_mass != self.cfg.params.pusher_mass {
                bodies
                    .world
                    .bodies
                    .get_mut(bodies.pusher)
                    .expect("live Pusher body handle must exist")
                    .set_additional_mass(params.pusher_mass, false);
            }
            if params.puck_mass != self.cfg.params.puck_mass {
                bodies
                    .world
                    .bodies
                    .get_mut(bodies.puck)
                    .expect("live Puck body handle must exist")
                    .set_additional_mass(params.puck_mass, false);
            }
            if params.damping != self.cfg.params.damping {
                for handle in [bodies.pusher, bodies.puck] {
                    bodies
                        .world
                        .bodies
                        .get_mut(handle)
                        .expect("live Pusher and Puck body handles must exist")
                        .set_linear_damping(params.damping);
                }
            }
        }
        self.cfg.params = params;
        Ok(())
    }
}

fn validate_params(params: &PusherParams) -> GymnasiumResult<()> {
    PusherParams::schema().check_values(&params.to_values())?;
    params.validate()
}

fn validate_state_goal(state: PusherState, params: &PusherParams) -> GymnasiumResult<()> {
    let distance = libm::hypot(state.puck_x - state.target_x, state.puck_y - state.target_y);
    if distance <= params.success_radius {
        return Err(GymnasiumError::InvalidConfigError(format!(
            "Pusher initial puck position must be outside success_radius {}, got distance {distance}",
            params.success_radius,
        )));
    }
    Ok(())
}

fn scene_for_state(state: PusherState, params: &PusherParams) -> Scene {
    let norm = |value: f64| (value / ARENA_HALF) as f32;
    let circle = |x, y, radius, color| Primitive::Circle {
        x: norm(x),
        y: norm(y),
        radius: (radius / ARENA_HALF) as f32,
        color,
    };
    Scene {
        primitives: vec![
            Primitive::Rect {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: 2.0,
                color: [24, 30, 42, 255],
            },
            Primitive::Rect {
                x: 0.0,
                y: norm(-ARENA_HALF),
                width: 2.0 * norm(ARENA_HALF),
                height: 2.0 * norm(WALL_HALF_THICKNESS),
                color: [112, 124, 144, 255],
            },
            Primitive::Rect {
                x: 0.0,
                y: norm(ARENA_HALF),
                width: 2.0 * norm(ARENA_HALF),
                height: 2.0 * norm(WALL_HALF_THICKNESS),
                color: [112, 124, 144, 255],
            },
            Primitive::Rect {
                x: norm(-ARENA_HALF),
                y: 0.0,
                width: 2.0 * norm(WALL_HALF_THICKNESS),
                height: 2.0 * norm(ARENA_HALF),
                color: [112, 124, 144, 255],
            },
            Primitive::Rect {
                x: norm(ARENA_HALF),
                y: 0.0,
                width: 2.0 * norm(WALL_HALF_THICKNESS),
                height: 2.0 * norm(ARENA_HALF),
                color: [112, 124, 144, 255],
            },
            circle(
                state.target_x,
                state.target_y,
                params.success_radius,
                [65, 190, 110, 120],
            ),
            circle(state.target_x, state.target_y, 0.1, [65, 190, 110, 255]),
            circle(state.puck_x, state.puck_y, BODY_RADIUS, [238, 180, 65, 255]),
            circle(
                state.pusher_x,
                state.pusher_y,
                BODY_RADIUS,
                [70, 145, 230, 255],
            ),
        ],
        aspect_ratio: 1.0,
    }
}

/// Stateless renderer for observation rows, using default Pusher geometry and parameters.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    let params = match params {
        Some(values) => PusherParams::from_values_checked(values).ok()?,
        None => PusherParams::default(),
    };
    let values: [f32; 10] = observation.try_into().ok()?;
    if values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    Some(scene_for_state(
        PusherState::new(values.map(f64::from)),
        &params,
    ))
}

/// Registers [`PusherEnv`] under [`PUSHER_ID`] in `registry`.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if `registry` already holds that
/// ID (see [`Registry::register`]), and propagates [`PusherEnv::spec`] errors.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<PusherEnv>(PusherEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gymnasium_core::RenderFrame;

    fn make_env(state: PusherState) -> PusherEnv {
        PusherEnv::new(PusherConfig::default().with_initial_state(state)).unwrap()
    }

    fn action(x: f32, y: f32) -> ContinuousAction {
        PusherEnv::action(x, y).unwrap()
    }

    #[test]
    fn contact_transfers_pusher_motion_but_separation_does_not_move_puck() {
        let touching = PusherState::new([-0.36, 0.0, 0.0, 0.0, 0.36, 0.0, 0.0, 0.0, 3.0, 1.0]);
        let mut env = make_env(touching);
        env.reset().unwrap();
        let mut step = env.step(action(1.0, 0.0)).unwrap();
        for _ in 0..11 {
            step = env.step(action(1.0, 0.0)).unwrap();
        }
        assert!(
            env.state()
                .expect("Pusher state should be available after reset and steps")
                .puck_vx
                > 0.02,
            "state={:?}",
            env.state()
        );
        assert_eq!(step.observation.shape(), [10]);

        let separated = PusherState::new([-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0, 1.0]);
        let mut env = make_env(separated);
        env.reset().unwrap();
        env.step(action(1.0, 0.0)).unwrap();
        assert!(
            env.state()
                .expect("Pusher state should be available after reset and step")
                .puck_vx
                .abs()
                < 1.0e-10
        );
    }

    #[test]
    fn reward_tracks_goal_and_approach_distance_and_success_terminates() {
        let state = PusherState::new([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0, 0.0]);
        let mut env = make_env(state);
        env.reset().unwrap();
        let out = env.step(action(0.0, 0.0)).unwrap();
        assert!((out.reward + 2.08).abs() < 1.0e-6, "reward={}", out.reward);
        assert!(!out.terminated);

        let mut env = PusherEnv::new(PusherConfig::default()).unwrap();
        let near_goal = PusherState::new([2.0, 0.0, 0.0, 0.0, 0.46, 0.0, -1.0, 0.0, 0.0, 0.0]);
        env.reset_with(ResetOptions::new().with_initial_state(near_goal.values().to_vec()))
            .unwrap();
        let out = env.step(action(0.0, 0.0)).unwrap();
        assert!(out.terminated);
        assert_eq!(
            out.info.get(gymnasium_core::IS_SUCCESS_KEY),
            Some(&InfoValue::Bool(true))
        );
    }

    #[test]
    fn seeded_resets_replay_and_invalid_inputs_are_atomic() {
        let mut left = PusherEnv::new(PusherConfig::default().with_seed(17)).unwrap();
        let mut right = PusherEnv::new(PusherConfig::default().with_seed(17)).unwrap();
        assert_eq!(
            left.reset().unwrap().observation,
            right.reset().unwrap().observation
        );
        let before = left.state();
        assert!(left.step(action(f32::NAN, 0.0)).is_err());
        assert_eq!(left.state(), before);
        let before_params = *left.params();
        assert!(
            left.set_params(PusherParams {
                thrust: f64::NAN,
                ..before_params
            })
            .is_err()
        );
        assert_eq!(*left.params(), before_params);
        let bad = PusherState::new([0.0; 10]);
        assert!(
            left.reset_with(ResetOptions::new().with_initial_state(bad.values().to_vec()))
                .is_err()
        );
        assert_eq!(left.state(), before);
        assert_eq!(
            left.reset().unwrap().observation,
            right.reset().unwrap().observation,
            "a rejected reset must leave the random stream unchanged"
        );

        let live_state = left
            .state()
            .expect("Pusher live state should remain available during parameter update");
        left.set_params(PusherParams {
            pusher_mass: 2.0,
            puck_mass: 3.0,
            ..before_params
        })
        .unwrap();
        assert_eq!(
            left.state(),
            Some(live_state),
            "parameter writes preserve state"
        );
    }

    #[test]
    fn parameters_that_make_the_pinned_state_a_success_are_refused() {
        // The puck starts one unit from the target: outside the default radius, inside 1.1.
        let pinned = PusherState::new([-1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let mut env = make_env(pinned);
        let before = *env.params();

        let error = env
            .set_params(PusherParams {
                success_radius: 1.1,
                ..before
            })
            .expect_err("a radius that swallows the pinned puck must be refused");
        assert!(error.to_string().contains("success_radius"), "{error}");
        assert_eq!(*env.params(), before, "a refused write leaves parameters");
        env.reset()
            .expect("the pinned reset still works after the refused write");
    }

    #[test]
    fn observation_renderer_checks_shape_parameters_and_coordinates() {
        assert!(scene_from_observation(&[0.0; 10], None).is_some());
        assert!(scene_from_observation(&[0.0; 9], None).is_none());
        assert!(scene_from_observation(&[f32::INFINITY; 10], None).is_none());
        assert!(scene_from_observation(&[0.0; 10], Some(&[0.0])).is_none());
    }

    #[test]
    fn rasterized_walls_match_collider_inner_faces() {
        let state = PusherState::new([0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, -3.0, -3.0]);
        let frame = scene_for_state(state, &PusherParams::default())
            .rasterize(500, 500, [0, 0, 0])
            .unwrap();
        let RenderFrame::RgbArray { data, width, .. } = frame else {
            panic!("scene rasterizer must return RGB pixels");
        };
        let pixel = |x: usize, y: usize| {
            let start = (y * width + x) * 3;
            &data[start..start + 3]
        };
        // Pixel centers at x=4.95 and x=4.85 straddle the collider's x=4.88 inner face.
        assert_eq!(pixel(497, 250), &[112, 124, 144]);
        assert_eq!(pixel(492, 250), &[24, 30, 42]);
        // The lower wall likewise starts at its true inner face y=-4.88.
        assert_eq!(pixel(250, 497), &[112, 124, 144]);
        assert_eq!(pixel(250, 492), &[24, 30, 42]);
    }
}
