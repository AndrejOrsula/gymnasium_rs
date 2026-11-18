//! Rapier-backed planar lander tasks.
//!
//! The discrete and continuous tasks use the same rigid-body construction, reset stream,
//! sub-stepped physics, contact classification, reward, and renderer. They differ only in how
//! their action is decoded into main-engine throttle and signed side torque.
//! A new active ground contact for either foot is a hard impact when the lander's downward
//! center-of-mass speed sampled at that substep's start exceeds 2.0 m/s; exactly 2.0 m/s is
//! admitted. The impact remains latched through the full decision even if the solver resolves it.

use std::any;
use std::f32::consts as f32_consts;
use std::f64::consts;
use std::time::Duration;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::env::IS_SUCCESS_KEY;
use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParamField, ParamKind,
    ParamMutability, ParamSchema, ParameterizedEnv, Primitive, Registry, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn,
};
use ndarray::{Array, IxDyn};
use rand::rngs::StdRng;
use rapier2d_f64::math::{Pose, Vector};
use rapier2d_f64::prelude::{
    ColliderBuilder, ColliderHandle, ContactPair, RigidBodyBuilder, RigidBodyHandle,
};

use super::world::PhysicsWorld;
use crate::catalog::options;
use crate::classic_control::contract::{self, ClassicState};
use crate::classic_control::{self, RenderSize};

/// Public lander row ID; select the discrete task with `action=discrete`.
pub const LANDER_ID: &str = "rs/physics/lander";
/// Maximum decisions in one lander episode.
pub const LANDER_MAX_EPISODE_STEPS: u64 = 600;

const NAME: &str = "Lander";
const CONTINUOUS_NAME: &str = "LanderContinuous";
const DEFAULT_GRAVITY: f64 = 9.81;
const DEFAULT_MAIN_THRUST: f64 = 20.0;
const DEFAULT_SIDE_TORQUE: f64 = 0.4;
const DEFAULT_DT: f64 = 1.0 / 50.0;
const SUBSTEPS: usize = 4;
const FOOT_OFFSET_X: f64 = 0.28;
const FOOT_OFFSET_Y: f64 = -0.45;
const FOOT_RADIUS: f64 = 0.08;
const FOOT_BOTTOM: f64 = -FOOT_OFFSET_Y + FOOT_RADIUS;
const PAD_HALF_WIDTH: f64 = 1.2;
const CRASH_X: f64 = 5.0;
const CRASH_HEIGHT: f64 = 20.0;
const MAIN_COLLIDER_HALF: (f64, f64) = (0.25, 0.35);

/// Physical parameters shared by the discrete and continuous lander tasks.
///
/// Accepted ranges are 1–20 m/s² for gravity, 5–40 N for main thrust, and
/// 0.05–1 N·m for side torque. `dt` defaults to 0.02 seconds and accepts
/// values from 0.005 to 0.05 seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LanderParams {
    /// Downward gravitational acceleration in m/s², in `[1, 20]`.
    pub gravity: f64,
    /// Main-engine force in newtons, in `[5, 40]`; multiplied by throttle.
    pub main_thrust: f64,
    /// Maximum side-engine torque in newton-meters, in `[0.05, 1]`; multiplied by signed torque.
    pub side_torque: f64,
    /// Decision interval in seconds, from 0.005 to 0.05; defaults to 0.02.
    /// Static after construction because it configures the owned Rapier solver.
    pub dt: f64,
}

const PARAM_FIELDS: &[ParamField] = &[
    ParamField::new("gravity", ParamKind::F64, DEFAULT_GRAVITY, (1.0, 20.0))
        .with_default_range(7.0, 12.0)
        .with_doc("downward gravitational acceleration"),
    ParamField::new(
        "main_thrust",
        ParamKind::F64,
        DEFAULT_MAIN_THRUST,
        (5.0, 40.0),
    )
    .with_default_range(12.0, 28.0)
    .with_doc("maximum upward force from the main engine"),
    ParamField::new(
        "side_torque",
        ParamKind::F64,
        DEFAULT_SIDE_TORQUE,
        (0.05, 1.0),
    )
    .with_default_range(0.2, 0.7)
    .with_doc("maximum signed torque from the side engines"),
    ParamField::new("dt", ParamKind::F64, DEFAULT_DT, (0.005, 0.05))
        .with_mutability(ParamMutability::Static)
        .with_default_range(DEFAULT_DT, DEFAULT_DT)
        .with_doc("decision interval; the physics world uses four fixed substeps"),
];

const LEVEL_FIELDS: &[ParamField] = &[
    PARAM_FIELDS[0],
    PARAM_FIELDS[1],
    PARAM_FIELDS[2],
    ParamField::new("init_x", ParamKind::F64, 0.0, (-4.0, 4.0))
        .with_default_range(-2.0, 2.0)
        .with_doc("initial horizontal position"),
    ParamField::new("init_height", ParamKind::F64, 4.0, (0.0, 15.0))
        .with_default_range(3.0, 6.0)
        .with_doc("initial foot height above the pad"),
    ParamField::new("init_vx", ParamKind::F64, 0.0, (-10.0, 10.0))
        .with_default_range(-0.5, 0.5)
        .with_doc("initial horizontal velocity"),
    ParamField::new("init_vy", ParamKind::F64, 0.0, (-10.0, 10.0))
        .with_default_range(-0.25, 0.25)
        .with_doc("initial vertical velocity"),
    ParamField::new("init_angle", ParamKind::F64, 0.0, (-0.5, 0.5))
        .with_default_range(-0.1, 0.1)
        .with_doc("initial hull angle in radians"),
    ParamField::new("init_omega", ParamKind::F64, 0.0, (-2.0, 2.0))
        .with_default_range(-0.1, 0.1)
        .with_doc("initial angular velocity"),
];

/// Parameter schema for lander physics; `dt` is static.
pub const LANDER_PARAM_SCHEMA: ParamSchema = ParamSchema::new(PARAM_FIELDS);
/// Reset-level schema, including the initial state fields.
pub const LANDER_LEVEL_SCHEMA: ParamSchema = ParamSchema::new(LEVEL_FIELDS);

impl Default for LanderParams {
    fn default() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY,
            main_thrust: DEFAULT_MAIN_THRUST,
            side_torque: DEFAULT_SIDE_TORQUE,
            dt: DEFAULT_DT,
        }
    }
}

impl EnvParams for LanderParams {
    fn schema() -> ParamSchema {
        LANDER_PARAM_SCHEMA
    }

    fn level_schema() -> ParamSchema {
        LANDER_LEVEL_SCHEMA
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![self.gravity, self.main_thrust, self.side_torque, self.dt]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        if values.len() != 4 {
            return Err(GymnasiumError::ValueError(format!(
                "Lander parameters need 4 values, got {}",
                values.len()
            )));
        }
        Ok(Self {
            gravity: values[0],
            main_thrust: values[1],
            side_torque: values[2],
            dt: values[3],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        Ok(())
    }
}

/// Lander position and velocity in the planar physics world.
///
/// Initial states must be finite and within the environment bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LanderState {
    /// Horizontal position in meters; initial values are in `[-5, 5]`.
    pub x: f64,
    /// Foot height above the pad surface, in meters; initial values are in `[-0.5, 15]`.
    /// The hull center is offset by `FOOT_BOTTOM`.
    pub height: f64,
    /// Horizontal velocity in meters per second; initial values are in `[-10, 10]`.
    pub vx: f64,
    /// Vertical velocity in meters per second; initial values are in `[-10, 10]`.
    pub vy: f64,
    /// Hull angle in radians; initial values are in `[-π, π]`.
    pub angle: f64,
    /// Angular velocity in radians per second; initial values are in `[-2, 2]`.
    pub omega: f64,
}

impl LanderState {
    /// Creates a state that can pin the lander's reset position and velocity.
    #[must_use]
    pub const fn new(x: f64, height: f64, vx: f64, vy: f64, angle: f64, omega: f64) -> Self {
        Self {
            x,
            height,
            vx,
            vy,
            angle,
            omega,
        }
    }

    fn observation(self, left_contact: bool, right_contact: bool) -> GymnasiumResult<Observation> {
        observation([
            self.x,
            self.height,
            self.vx,
            self.vy,
            libm::sin(self.angle),
            libm::cos(self.angle),
            self.omega,
            if left_contact { 1.0 } else { 0.0 },
            if right_contact { 1.0 } else { 0.0 },
        ])
    }
}

impl ClassicState for LanderState {
    type Params = LanderParams;
    const ENV_NAME: &'static str = NAME;
    const FIELD_NAMES: &'static [&'static str] = &["x", "height", "vx", "vy", "angle", "omega"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [x, height, vx, vy, angle, omega] = values else {
            return None;
        };
        Some(Self::new(*x, *height, *vx, *vy, *angle, *omega))
    }

    fn validate(&self, _params: &LanderParams) -> GymnasiumResult<()> {
        for (field, value) in [
            ("x", self.x),
            ("height", self.height),
            ("vx", self.vx),
            ("vy", self.vy),
            ("angle", self.angle),
            ("omega", self.omega),
        ] {
            if !value.is_finite() {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Lander initial_state {field} must be finite, got {value}"
                )));
            }
        }
        if self.x.abs() > CRASH_X
            || !(-0.5..=15.0).contains(&self.height)
            || self.vx.abs() > 10.0
            || self.vy.abs() > 10.0
            || self.angle.abs() > consts::PI
            || self.omega.abs() > 2.0
        {
            return Err(GymnasiumError::InvalidConfigError(
                "Lander initial_state must be within the arena and bounded velocity domain".into(),
            ));
        }
        Ok(())
    }
}

/// Construction options for the discrete lander task.
#[derive(Clone, Debug, Default)]
pub struct LanderConfig {
    /// Optional reset seed.
    pub seed: Option<u64>,
    /// Requested render output.
    pub render_mode: RenderMode,
    /// Optional initial state, checked against the lander state bounds.
    pub initial_state: Option<LanderState>,
    /// Physics parameters.
    pub params: LanderParams,
}

crate::classic_control::impl_classic_config!(LanderConfig, LanderState, LanderParams);

/// Construction options for the continuous lander task.
#[derive(Clone, Debug, Default)]
pub struct LanderContinuousConfig {
    /// Optional reset seed.
    pub seed: Option<u64>,
    /// Requested render output.
    pub render_mode: RenderMode,
    /// Optional initial state, checked against the lander state bounds.
    pub initial_state: Option<LanderState>,
    /// Physics parameters.
    pub params: LanderParams,
}

crate::classic_control::impl_classic_config!(LanderContinuousConfig, LanderState, LanderParams);

type Observation = Array<f32, IxDyn>;
type DiscreteAction = Array<usize, IxDyn>;
type ContinuousAction = Array<f32, IxDyn>;

fn observation(values: [f64; 9]) -> GymnasiumResult<Observation> {
    TensorLike::from_shape_vec(&[9], values.into_iter().map(|v| v as f32).collect())
}

fn make_observation_space() -> GymnasiumResult<BoxSpace<f32>> {
    BoxSpace::new_independent_bounds(
        vec![9],
        vec![
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (f32::NEG_INFINITY, f32::INFINITY),
            (0.0, 1.0),
            (0.0, 1.0),
        ],
    )
}

#[derive(Debug)]
struct LanderCore {
    params: LanderParams,
    rng: StdRng,
    world: PhysicsWorld,
    body: RigidBodyHandle,
    hull: ColliderHandle,
    left_foot: ColliderHandle,
    right_foot: ColliderHandle,
    ground: ColliderHandle,
    state: Option<LanderState>,
    left_contact: bool,
    right_contact: bool,
    fuel_used: f64,
    steps: u64,
}

impl LanderCore {
    fn new(params: LanderParams, seed: Option<u64>) -> Self {
        let mut core = Self {
            params,
            rng: classic_control::seeded_rng(seed),
            world: PhysicsWorld::new(
                Vector::new(0.0, -params.gravity),
                params.dt / SUBSTEPS as f64,
            ),
            body: RigidBodyHandle::invalid(),
            hull: ColliderHandle::invalid(),
            left_foot: ColliderHandle::invalid(),
            right_foot: ColliderHandle::invalid(),
            ground: ColliderHandle::invalid(),
            state: None,
            left_contact: false,
            right_contact: false,
            fuel_used: 0.0,
            steps: 0,
        };
        core.build_scene_body(LanderState::new(0.0, 4.0, 0.0, 0.0, 0.0, 0.0));
        core
    }

    fn build_scene_body(&mut self, state: LanderState) {
        let body = self.world.bodies.insert(
            RigidBodyBuilder::dynamic()
                .translation(Vector::new(state.x, state.height + FOOT_BOTTOM))
                .rotation(state.angle)
                .linvel(Vector::new(state.vx, state.vy))
                .angvel(state.omega)
                .linear_damping(0.02)
                .angular_damping(0.04)
                .can_sleep(false),
        );
        let hull = self.world.colliders.insert_with_parent(
            ColliderBuilder::cuboid(MAIN_COLLIDER_HALF.0, MAIN_COLLIDER_HALF.1)
                .density(1.0)
                .friction(0.8),
            body,
            &mut self.world.bodies,
        );
        let left_foot = self.world.colliders.insert_with_parent(
            ColliderBuilder::ball(FOOT_RADIUS)
                .position(Pose::translation(-FOOT_OFFSET_X, FOOT_OFFSET_Y))
                .density(0.01)
                .friction(1.0),
            body,
            &mut self.world.bodies,
        );
        let right_foot = self.world.colliders.insert_with_parent(
            ColliderBuilder::ball(FOOT_RADIUS)
                .position(Pose::translation(FOOT_OFFSET_X, FOOT_OFFSET_Y))
                .density(0.01)
                .friction(1.0),
            body,
            &mut self.world.bodies,
        );
        let ground = self.world.colliders.insert(
            ColliderBuilder::cuboid(100.0, 0.05)
                .translation(Vector::new(0.0, -0.05))
                .friction(1.0),
        );
        self.body = body;
        self.hull = hull;
        self.left_foot = left_foot;
        self.right_foot = right_foot;
        self.ground = ground;
    }

    fn reset(&mut self, state: LanderState) {
        self.world = PhysicsWorld::new(
            Vector::new(0.0, -self.params.gravity),
            self.params.dt / SUBSTEPS as f64,
        );
        self.build_scene_body(state);
        self.state = Some(state);
        self.left_contact = false;
        self.right_contact = false;
        self.fuel_used = 0.0;
        self.steps = 0;
    }

    /// Rebuild the world at `state` and publish its reset observation and info.
    fn reset_return<E>(
        &mut self,
        state: LanderState,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<E>>
    where
        E: Env<TensorLike = Observation, InfoType = Info>,
    {
        self.reset(state);
        Ok(ResetReturn {
            observation: state.observation(false, false)?,
            info: contract::reset_info(&self.params, tag),
        })
    }

    /// The plain reset: the configured state, else one drawn from the episode generator.
    fn reset_configured<E>(
        &mut self,
        configured: Option<LanderState>,
    ) -> GymnasiumResult<ResetReturn<E>>
    where
        E: Env<TensorLike = Observation, InfoType = Info>,
    {
        let state = configured.unwrap_or_else(|| Self::sample_state(&mut self.rng));
        self.reset_return(state, None)
    }

    /// The optioned reset: decode and validate the whole request, then reseed, draw any state
    /// the request and configuration leave open, and install the candidate parameters.
    fn reset_with<E>(
        &mut self,
        options: &ResetOptions,
        configured: Option<LanderState>,
    ) -> GymnasiumResult<ResetReturn<E>>
    where
        E: Env<TensorLike = Observation, InfoType = Info>,
    {
        let candidate = contract::decode_configured_reset(options, self.params, configured)?;
        if let Some(seed) = candidate.seed {
            self.rng = classic_control::seeded_rng(Some(seed));
        }
        let state = candidate
            .state
            .unwrap_or_else(|| Self::sample_state(&mut self.rng));
        self.params = candidate.params;
        self.reset_return(state, candidate.tag)
    }

    fn sample_state(rng: &mut StdRng) -> LanderState {
        use rand::RngExt;

        LanderState::new(
            rng.random_range(-2.0..2.0),
            rng.random_range(3.0..6.0),
            rng.random_range(-0.5..0.5),
            rng.random_range(-0.25..0.25),
            rng.random_range(-0.1..0.1),
            rng.random_range(-0.1..0.1),
        )
    }

    fn read_state(&self) -> LanderState {
        let body = &self.world.bodies[self.body];
        LanderState::new(
            body.translation().x,
            body.translation().y - FOOT_BOTTOM,
            body.linvel().x,
            body.linvel().y,
            body.rotation().angle(),
            body.angvel(),
        )
    }

    fn contacts(&self, foot: ColliderHandle) -> bool {
        self.world
            .narrow_phase
            .contact_pair(self.ground, foot)
            .is_some_and(ContactPair::has_any_active_contact)
    }

    fn hull_contact(&self) -> bool {
        self.world
            .narrow_phase
            .contact_pairs_with(self.hull)
            .any(ContactPair::has_any_active_contact)
    }

    fn hull_over_floor(state: LanderState) -> bool {
        let vertical_extent = libm::sin(state.angle).abs() * MAIN_COLLIDER_HALF.0
            + libm::cos(state.angle).abs() * MAIN_COLLIDER_HALF.1;
        state.height + FOOT_BOTTOM - vertical_extent <= 0.0
    }

    /// A landing is on the pad only when both complete circular foot colliders fit within it.
    fn feet_fit_pad(state: LanderState) -> bool {
        let (sin, cos) = libm::sincos(state.angle);
        [-FOOT_OFFSET_X, FOOT_OFFSET_X].into_iter().all(|local_x| {
            let foot_x = state.x + cos * local_x - sin * FOOT_OFFSET_Y;
            foot_x - FOOT_RADIUS >= -PAD_HALF_WIDTH && foot_x + FOOT_RADIUS <= PAD_HALF_WIDTH
        })
    }

    fn potential(state: LanderState) -> f64 {
        state.x.abs() * 1.5
            + state.height.max(0.0)
            + state.angle.abs() * 1.5
            + (state.vx * state.vx + state.vy * state.vy).sqrt() * 0.25
            + state.omega.abs() * 0.1
    }

    fn step_controls(
        &mut self,
        before: LanderState,
        throttle: f64,
        torque: f64,
    ) -> (LanderState, f32, bool, Info) {
        let old_potential = Self::potential(before);
        let impulse = throttle * self.params.main_thrust * self.params.dt;
        let mut hull_collision = Self::hull_over_floor(before) || self.hull_contact();
        let mut hard_impact = false;
        for _ in 0..SUBSTEPS {
            let left_contact_before = self.contacts(self.left_foot);
            let right_contact_before = self.contacts(self.right_foot);
            let sampled_vy = self.world.bodies[self.body].linvel().y;
            let body = &mut self.world.bodies[self.body];
            body.reset_forces(true);
            body.reset_torques(true);
            let rotation = *self.world.bodies[self.body].rotation();
            let up = rotation * Vector::new(0.0, 1.0);
            self.world.bodies[self.body].add_force(up * (throttle * self.params.main_thrust), true);
            self.world.bodies[self.body].add_torque(torque * self.params.side_torque, true);
            self.world.step();
            let body = &mut self.world.bodies[self.body];
            body.reset_forces(true);
            body.reset_torques(true);
            hull_collision |= self.hull_contact() || Self::hull_over_floor(self.read_state());
            let left_contact_after = self.contacts(self.left_foot);
            let right_contact_after = self.contacts(self.right_foot);
            let new_foot_contact = (left_contact_after && !left_contact_before)
                || (right_contact_after && !right_contact_before);
            hard_impact |= new_foot_contact && sampled_vy < -2.0;
        }
        self.fuel_used += impulse.abs();
        self.steps += 1;
        self.left_contact = self.contacts(self.left_foot);
        self.right_contact = self.contacts(self.right_foot);
        let state = self.read_state();
        self.state = Some(state);
        let out_of_bounds =
            state.x.abs() > CRASH_X || state.height > CRASH_HEIGHT || state.height < -0.5;
        let settled = self.left_contact
            && self.right_contact
            && Self::feet_fit_pad(state)
            && state.angle.abs() <= 0.12
            && state.vx.abs() <= 0.5
            && state.vy.abs() <= 0.5
            && state.omega.abs() <= 0.5;
        let crashed = out_of_bounds
            || hull_collision
            || hard_impact
            || (self.left_contact != self.right_contact
                && (state.vy.abs() > 2.0 || state.angle.abs() > 0.35));
        let landed = settled && !crashed;
        let terminated = landed || crashed;
        let reward =
            old_potential - Self::potential(state) - 0.03 * throttle.abs() - 0.01 * torque.abs()
                + if landed {
                    100.0
                } else if crashed {
                    -100.0
                } else {
                    0.0
                };
        let mut info = Info::new();
        info.insert("left_contact", self.left_contact);
        info.insert("right_contact", self.right_contact);
        info.insert("fuel_used", self.fuel_used);
        info.insert("steps", self.steps);
        if landed {
            info.insert(IS_SUCCESS_KEY, true);
            info.insert("termination_reason", "landed");
        } else if crashed {
            info.insert(
                "termination_reason",
                if out_of_bounds {
                    "out_of_bounds"
                } else {
                    "impact"
                },
            );
        }
        (state, reward as f32, terminated, info)
    }
}

/// Discrete-action Rapier lander environment.
#[derive(Debug)]
pub struct LanderEnv {
    cfg: LanderConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    core: LanderCore,
}

/// Continuous-action Rapier lander environment.
#[derive(Debug)]
pub struct LanderContinuousEnv {
    cfg: LanderContinuousConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    core: LanderCore,
}

impl LanderEnv {
    /// Nominal serial cost of one world-step in nanoseconds, which sizes the catalog vector's
    /// threaded step (`crate::threading`) and nothing else: the reference host's release build on
    /// one P-core, stepping 1,024 random-action worlds.
    pub(crate) const LANE_STEP_NS: u64 = 6_400;

    /// Builds a one-element discrete action tensor.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] only if `ndarray` rejects the
    /// one-element shape, which cannot happen for a single value. The value is not
    /// range-checked here; [`Env::step`] rejects an out-of-range action.
    pub fn action(value: usize) -> GymnasiumResult<DiscreteAction> {
        TensorLike::from_shape_vec(&[1], vec![value])
    }

    /// Builds the registration [`EnvSpec`] for this environment.
    ///
    /// # Errors
    ///
    /// Propagates the [`GymnasiumError::ValueError`] that the [`EnvSpec`] builders
    /// return for invalid metadata. The constant metadata used here passes that
    /// validation, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        lander_spec(LANDER_ID, Self::type_name()).map(|spec| {
            spec.with_options(
                options::options_for::<Self>(),
                options::options_role_for::<Self>(),
            )
        })
    }
    fn type_name() -> &'static str {
        any::type_name::<Self>()
    }
    /// Applies this environment's parameters to its registration spec.
    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        instance_spec(spec, self.core.params)
    }
    /// Current lander state, or `None` before the first reset.
    #[must_use]
    pub fn state(&self) -> Option<LanderState> {
        self.core.state
    }
}

impl LanderContinuousEnv {
    /// Nominal serial cost of one world-step in nanoseconds, which sizes the catalog vector's
    /// threaded step (`crate::threading`) and nothing else: the reference host's release build on
    /// one P-core, stepping 1,024 random-action worlds.
    pub(crate) const LANE_STEP_NS: u64 = 6_800;

    /// Builds a `[throttle, torque]` continuous action tensor.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] only if `ndarray` rejects the
    /// two-element shape, which cannot happen for two values. Values are not
    /// checked here; [`Env::step`] rejects non-finite components and clips finite
    /// ones to the action bounds.
    pub fn action(throttle: f32, torque: f32) -> GymnasiumResult<ContinuousAction> {
        TensorLike::from_shape_vec(&[2], vec![throttle, torque])
    }

    /// Builds the registration [`EnvSpec`] for this environment.
    ///
    /// # Errors
    ///
    /// Propagates the [`GymnasiumError::ValueError`] that the [`EnvSpec`] builders
    /// return for invalid metadata. The constant metadata used here passes that
    /// validation, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        lander_spec(LANDER_ID, Self::type_name()).map(|spec| {
            spec.with_options(
                options::options_for::<Self>(),
                options::options_role_for::<Self>(),
            )
        })
    }
    fn type_name() -> &'static str {
        any::type_name::<Self>()
    }
    /// Applies this environment's parameters to its registration spec.
    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        instance_spec(spec, self.core.params)
    }
    /// Current lander state, or `None` before the first reset.
    #[must_use]
    pub fn state(&self) -> Option<LanderState> {
        self.core.state
    }
}

fn lander_spec(id: &str, name: &'static str) -> GymnasiumResult<EnvSpec> {
    EnvSpec::new_rs(id, name)?
        .with_max_episode_steps(LANDER_MAX_EPISODE_STEPS)?
        .with_decision_interval(Duration::from_secs_f64(DEFAULT_DT))
        .map(classic_control::finish_spec)
}

fn instance_spec(spec: EnvSpec, params: LanderParams) -> GymnasiumResult<EnvSpec> {
    spec.with_decision_interval(Duration::from_secs_f64(params.dt))
}

fn extract_discrete(action: &DiscreteAction) -> GymnasiumResult<usize> {
    if action.shape() != [1] || action.as_slice_memory_order().is_none() {
        return Err(GymnasiumError::ValueError(format!(
            "Lander action must have contiguous shape [1], got {:?}",
            action.shape()
        )));
    }
    let value = action[[0].as_slice()];
    if value >= 4 {
        return Err(GymnasiumError::ValueError(format!(
            "Lander action must be in 0..4, got {value}"
        )));
    }
    Ok(value)
}

fn extract_continuous(action: &ContinuousAction) -> GymnasiumResult<[f32; 2]> {
    if action.shape() != [2] || action.as_slice_memory_order().is_none() {
        return Err(GymnasiumError::ValueError(format!(
            "LanderContinuous action must have contiguous shape [2], got {:?}",
            action.shape()
        )));
    }
    let values = [action[[0].as_slice()], action[[1].as_slice()]];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(GymnasiumError::ValueError(
            "LanderContinuous action values must be finite".into(),
        ));
    }
    Ok(values)
}

impl Env for LanderEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = LanderConfig;
    type ActionSpace = DiscreteSpace;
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
        contract::validate_params_and_state(&cfg.params, cfg.initial_state)?;
        let core = LanderCore::new(cfg.params, cfg.seed);
        Ok(Self {
            cfg,
            action_space: DiscreteSpace::new(4)?,
            observation_space: make_observation_space()?,
            core,
        })
    }
    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let action = extract_discrete(&action)?;
        let Some(before) = self.core.state else {
            return Err(lifecycle_error(NAME));
        };
        let (throttle, torque) = match action {
            0 => (0.0, 0.0),
            1 => (0.0, -1.0),
            2 => (1.0, 0.0),
            _ => (0.0, 1.0),
        };
        let (state, reward, terminated, info) = self.core.step_controls(before, throttle, torque);
        Ok(StepReturn {
            observation: state.observation(self.core.left_contact, self.core.right_contact)?,
            reward,
            terminated,
            truncated: false,
            info,
        })
    }
    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.core.reset_configured(self.cfg.initial_state)
    }
    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        contract::decode_configured_reset(options, self.core.params, self.cfg.initial_state)
            .map(drop)
    }
    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        self.core.reset_with(&options, self.cfg.initial_state)
    }
    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render(
            &self.cfg.render_mode,
            NAME,
            self.core.state,
            self.core.left_contact,
            self.core.right_contact,
        )
    }
    fn render_fps(&self) -> Option<u32> {
        Some((1.0 / self.core.params.dt).round() as u32)
    }
}

impl Env for LanderContinuousEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = LanderContinuousConfig;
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
        contract::validate_params_and_state(&cfg.params, cfg.initial_state)?;
        let core = LanderCore::new(cfg.params, cfg.seed);
        Ok(Self {
            cfg,
            action_space: BoxSpace::new_independent_bounds(vec![2], vec![(0.0, 1.0), (-1.0, 1.0)])?,
            observation_space: make_observation_space()?,
            core,
        })
    }
    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let [throttle, torque] = extract_continuous(&action)?;
        let Some(before) = self.core.state else {
            return Err(lifecycle_error(CONTINUOUS_NAME));
        };
        let (state, reward, terminated, info) = self.core.step_controls(
            before,
            f64::from(throttle.clamp(0.0, 1.0)),
            f64::from(torque.clamp(-1.0, 1.0)),
        );
        Ok(StepReturn {
            observation: state.observation(self.core.left_contact, self.core.right_contact)?,
            reward,
            terminated,
            truncated: false,
            info,
        })
    }
    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.core.reset_configured(self.cfg.initial_state)
    }
    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        contract::decode_configured_reset(options, self.core.params, self.cfg.initial_state)
            .map(drop)
    }
    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        self.core.reset_with(&options, self.cfg.initial_state)
    }
    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render(
            &self.cfg.render_mode,
            CONTINUOUS_NAME,
            self.core.state,
            self.core.left_contact,
            self.core.right_contact,
        )
    }
    fn render_fps(&self) -> Option<u32> {
        Some((1.0 / self.core.params.dt).round() as u32)
    }
}

/// The parameter contract both Lander tasks share through their [`LanderCore`].
macro_rules! impl_lander_parameterized {
    ($env:ty) => {
        impl ParameterizedEnv for $env {
            type Params = LanderParams;
            fn params(&self) -> &Self::Params {
                &self.core.params
            }
            fn validate_reset_candidate(
                &self,
                params: &Self::Params,
                state: Option<&[f64]>,
            ) -> GymnasiumResult<()> {
                let state = state.map(LanderState::from_values).transpose()?;
                contract::validate_params_and_state(params, state)
            }
            fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
                self.validate_params(&params)?;
                self.core.params = params;
                self.core.world.gravity = Vector::new(0.0, -params.gravity);
                Ok(())
            }
        }
    };
}

impl_lander_parameterized!(LanderEnv);
impl_lander_parameterized!(LanderContinuousEnv);

fn lifecycle_error(name: &str) -> GymnasiumError {
    GymnasiumError::EnvLifecycleError(format!("{name} step called before reset"))
}

fn render(
    mode: &RenderMode,
    env_name: &str,
    state: Option<LanderState>,
    left: bool,
    right: bool,
) -> GymnasiumResult<RenderOutput> {
    classic_control::render_frame(
        mode,
        env_name,
        RenderSize::Fixed {
            width: 600,
            height: 400,
        },
        || match state {
            Some(state) => format!(
                "{env_name} x={:.2} height={:.2} vx={:.2} vy={:.2} angle={:.2} contacts=[{},{}]",
                state.x, state.height, state.vx, state.vy, state.angle, left, right
            ),
            None => format!("{env_name} <needs reset>"),
        },
        || {
            let state = state.ok_or_else(|| {
                GymnasiumError::EnvLifecycleError(format!(
                    "{env_name} scene render requires reset before render"
                ))
            })?;
            scene_for(state, left, right)
        },
    )
}

fn scene_for(state: LanderState, left: bool, right: bool) -> GymnasiumResult<Scene> {
    let observation = state.observation(left, right)?;
    let values: Vec<f32> = observation.iter().copied().collect();
    scene_from_observation(&values, None).ok_or_else(|| {
        GymnasiumError::ValueError("Lander state cannot be represented as a render scene".into())
    })
}

/// Build a normalized lander scene from the documented nine-value observation.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    const SCENE_TOLERANCE: f32 = 1e-4;

    if observation.len() != 9 || observation.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if let Some(values) = params {
        LanderParams::from_values_checked(values).ok()?;
    }
    let x = observation[0];
    let height = observation[1];
    let sin = observation[4];
    let cos = observation[5];
    let norm_squared = sin * sin + cos * cos;
    if (norm_squared - 1.0).abs() > SCENE_TOLERANCE {
        return None;
    }
    let contact = |value: f32| {
        if value.abs() <= SCENE_TOLERANCE {
            Some(false)
        } else if (value - 1.0).abs() <= SCENE_TOLERANCE {
            Some(true)
        } else {
            None
        }
    };
    let left = contact(observation[7])?;
    let right = contact(observation[8])?;
    let angle = sin.atan2(cos);
    let body_x = x;
    let body_y = height + FOOT_BOTTOM as f32;
    let rotate_to_world = |dx: f32, dy: f32| {
        (
            body_x + dx * angle.cos() - dy * angle.sin(),
            body_y + dx * angle.sin() + dy * angle.cos(),
        )
    };
    let half_width = MAIN_COLLIDER_HALF.0 as f32;
    let half_height = MAIN_COLLIDER_HALF.1 as f32;
    let hull_world: Vec<(f32, f32)> = [
        (-half_width, -half_height),
        (half_width, -half_height),
        (half_width, half_height),
        (-half_width, half_height),
    ]
    .into_iter()
    .map(|(x, y)| rotate_to_world(x, y))
    .collect();
    let foot_centers = [
        rotate_to_world(-FOOT_OFFSET_X as f32, FOOT_OFFSET_Y as f32),
        rotate_to_world(FOOT_OFFSET_X as f32, FOOT_OFFSET_Y as f32),
    ];

    // Keep the historical camera bounds when the craft fits. Once it
    // crosses an edge, grow from the union of that camera and the complete
    // rotated hull/foot bounds. A proportional margin avoids a jump at the
    // first overflow while leaving a little room around the craft.
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (-6.0_f32, 6.0_f32, -0.5_f32, 7.5_f32);
    let mut include = |point: (f32, f32)| {
        min_x = min_x.min(point.0);
        max_x = max_x.max(point.0);
        min_y = min_y.min(point.1);
        max_y = max_y.max(point.1);
    };
    for point in &hull_world {
        include(*point);
    }
    for (foot_x, foot_y) in foot_centers {
        let radius = FOOT_RADIUS as f32;
        include((foot_x - radius, foot_y - radius));
        include((foot_x + radius, foot_y + radius));
    }
    let overflow = (-6.0 - min_x)
        .max(max_x - 6.0)
        .max(-0.5 - min_y)
        .max(max_y - 7.5)
        .max(0.0);
    let margin = overflow * 0.05;
    min_x -= margin;
    max_x += margin;
    min_y -= margin;
    max_y += margin;
    let camera_center_x = min_x.midpoint(max_x);
    let camera_center_y = min_y.midpoint(max_y);
    let camera_half_height = ((max_y - min_y).max((max_x - min_x) / 1.5).max(8.0)) * 0.5;
    let camera_half_width = camera_half_height * 1.5;
    if !camera_center_x.is_finite()
        || !camera_center_y.is_finite()
        || !camera_half_width.is_finite()
        || !camera_half_height.is_finite()
        || camera_half_width <= 0.0
        || camera_half_height <= 0.0
    {
        return None;
    }
    let project = |x: f32, y: f32| {
        (
            (x - camera_center_x) / camera_half_width,
            (y - camera_center_y) / camera_half_height,
        )
    };
    let points = hull_world.into_iter().map(|(x, y)| project(x, y)).collect();
    let foot_points = |offset_x: f32| {
        const FOOT_SEGMENTS: usize = 24;
        (0..FOOT_SEGMENTS)
            .map(|index| {
                let angle = f32_consts::TAU * index as f32 / FOOT_SEGMENTS as f32;
                let point = rotate_to_world(
                    offset_x + FOOT_RADIUS as f32 * angle.cos(),
                    FOOT_OFFSET_Y as f32 + FOOT_RADIUS as f32 * angle.sin(),
                );
                project(point.0, point.1)
            })
            .collect::<Vec<_>>()
    };
    let ground_thickness = 0.1 / camera_half_height;
    Some(Scene {
        aspect_ratio: 1.5,
        primitives: vec![
            Primitive::Rect {
                x: 0.0,
                y: project(0.0, -0.05).1,
                width: 2.0,
                height: ground_thickness,
                color: [70, 75, 83, 255],
            },
            Primitive::Rect {
                x: project(0.0, -0.05).0,
                y: project(0.0, -0.05).1,
                width: (PAD_HALF_WIDTH as f32 * 2.0) / camera_half_width,
                height: ground_thickness,
                color: [58, 176, 112, 255],
            },
            Primitive::Polygon {
                points,
                color: [84, 123, 176, 255],
            },
            Primitive::Polygon {
                points: foot_points(-FOOT_OFFSET_X as f32),
                color: if left {
                    [55, 180, 100, 255]
                } else {
                    [40, 45, 53, 255]
                },
            },
            Primitive::Polygon {
                points: foot_points(FOOT_OFFSET_X as f32),
                color: if right {
                    [55, 180, 100, 255]
                } else {
                    [40, 45, 53, 255]
                },
            },
        ],
    })
}

/// Registers [`LanderEnv`] under [`LANDER_ID`] in `registry`.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if `registry` already holds that
/// ID (see [`Registry::register`]), and propagates [`LanderEnv::spec`] errors.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<LanderEnv>(LanderEnv::spec()?)
}
/// Registers [`LanderContinuousEnv`] under [`LANDER_ID`] in `registry`.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if `registry` already holds that
/// ID (see [`Registry::register`]), and propagates [`LanderContinuousEnv::spec`] errors.
pub fn register_continuous(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<LanderContinuousEnv>(LanderContinuousEnv::spec()?)
}
/// Alias of [`register`].
///
/// # Errors
///
/// Returns the same errors as [`register`].
pub fn register_lander(registry: &mut Registry) -> GymnasiumResult<()> {
    register(registry)
}
/// Alias of [`register_continuous`].
///
/// # Errors
///
/// Returns the same errors as [`register_continuous`].
pub fn register_lander_continuous(registry: &mut Registry) -> GymnasiumResult<()> {
    register_continuous(registry)
}

#[cfg(test)]
mod tests {
    use gymnasium_core::{InfoValue, Space};

    use super::*;

    #[test]
    fn discrete_and_continuous_action_families_share_state_transition() {
        let state = LanderState::new(0.0, 5.0, 0.0, 0.0, 0.0, 0.0);
        let mut discrete =
            LanderEnv::new(LanderConfig::default().with_initial_state(state)).unwrap();
        let mut continuous =
            LanderContinuousEnv::new(LanderContinuousConfig::default().with_initial_state(state))
                .unwrap();
        discrete.reset().unwrap();
        continuous.reset().unwrap();
        let a = discrete.step(LanderEnv::action(2).unwrap()).unwrap();
        let b = continuous
            .step(LanderContinuousEnv::action(1.0, 0.0).unwrap())
            .unwrap();
        assert_eq!(a.observation, b.observation);
    }

    #[test]
    fn gravity_and_thrust_move_hull_in_expected_directions() {
        let state = LanderState::new(0.0, 5.0, 0.0, 0.0, 0.0, 0.0);
        let mut coast = LanderEnv::new(LanderConfig::default().with_initial_state(state)).unwrap();
        let mut thrust = LanderEnv::new(LanderConfig::default().with_initial_state(state)).unwrap();
        coast.reset().unwrap();
        thrust.reset().unwrap();
        let down = coast.step(LanderEnv::action(0).unwrap()).unwrap();
        let up = thrust.step(LanderEnv::action(2).unwrap()).unwrap();
        assert!(down.observation[1] < 5.0);
        assert!(up.observation[1] > down.observation[1]);
    }

    #[test]
    fn invalid_action_is_rejected_before_state_changes() {
        let mut env = LanderEnv::new(LanderConfig::default()).unwrap();
        env.reset().unwrap();
        let before = env.state();
        assert!(env.step(LanderEnv::action(4).unwrap()).is_err());
        assert_eq!(env.state(), before);

        let mut continuous = LanderContinuousEnv::new(LanderContinuousConfig::default()).unwrap();
        continuous.reset().unwrap();
        let before = continuous.state();
        assert!(
            continuous
                .step(LanderContinuousEnv::action(f32::NAN, 0.0).unwrap())
                .is_err()
        );
        assert_eq!(continuous.state(), before);
    }

    #[test]
    fn seeded_resets_replay_and_observations_fit_declared_box() {
        let mut a =
            LanderContinuousEnv::new(LanderContinuousConfig::default().with_seed(42)).unwrap();
        let mut b =
            LanderContinuousEnv::new(LanderContinuousConfig::default().with_seed(42)).unwrap();
        let first = a.reset().unwrap();
        let second = b.reset().unwrap();
        assert_eq!(first.observation, second.observation);
        assert!(a.observation_space().contains(&first.observation));
        let options =
            ResetOptions::default().with_initial_state(vec![0.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
        a.reset_with(options).unwrap();
        let before = a.state();
        assert!(
            a.set_params(LanderParams {
                gravity: 1000.0,
                ..LanderParams::default()
            })
            .is_err()
        );
        assert_eq!(a.state(), before);
    }

    #[test]
    fn low_speed_centered_dual_foot_fixture_lands_successfully() {
        let state = LanderState::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut env = LanderEnv::new(LanderConfig::default().with_initial_state(state)).unwrap();
        env.reset().unwrap();
        let step = env.step(LanderEnv::action(0).unwrap()).unwrap();
        // A contact generated by the solver is observed on a later step after its collision pass.
        let landed = if step.terminated {
            step
        } else {
            env.step(LanderEnv::action(0).unwrap()).unwrap()
        };
        assert!(landed.terminated);
        assert_eq!(
            landed.info.get(IS_SUCCESS_KEY),
            Some(&InfoValue::Bool(true))
        );
    }

    #[test]
    fn touchdown_near_pad_edge_is_not_success_when_a_foot_overhangs() {
        let state = LanderState::new(1.1, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut env = LanderEnv::new(LanderConfig::default().with_initial_state(state)).unwrap();
        env.reset().unwrap();
        for _ in 0..4 {
            let step = env.step(LanderEnv::action(0).unwrap()).unwrap();
            assert!(step.info.get(IS_SUCCESS_KEY).is_none());
            assert!(!step.terminated);
        }
    }

    #[test]
    fn a_hull_past_the_arena_boundary_crashes_with_a_reason() {
        let state = LanderState::new(4.99, 5.0, 10.0, 0.0, 0.0, 0.0);
        let mut env = LanderEnv::new(LanderConfig::default().with_initial_state(state)).unwrap();
        env.reset().unwrap();
        let step = env.step(LanderEnv::action(0).unwrap()).unwrap();
        assert!(step.terminated);
        assert_eq!(
            step.info.get("termination_reason"),
            Some(&InfoValue::String("out_of_bounds".into()))
        );
        assert!(env.observation_space().contains(&step.observation));
    }

    #[test]
    fn rejected_reset_does_not_reseed_or_consume_the_random_stream() {
        let mut actual = LanderEnv::new(LanderConfig::default().with_seed(19)).unwrap();
        let mut expected = LanderEnv::new(LanderConfig::default().with_seed(19)).unwrap();
        actual.reset().unwrap();
        expected.reset().unwrap();
        let invalid = ResetOptions::default()
            .with_seed(900)
            .with_initial_state(vec![6.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(actual.reset_with(invalid).is_err());
        assert_eq!(
            actual.reset().unwrap().observation,
            expected.reset().unwrap().observation
        );
    }

    #[test]
    fn scene_decoder_rejects_bad_observations_and_parameter_vectors() {
        assert!(scene_from_observation(&[0.0; 8], None).is_none());
        assert!(scene_from_observation(&[f32::NAN; 9], None).is_none());
        let valid = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        assert!(scene_from_observation(&valid, Some(&[0.0])).is_none());
        assert!(
            scene_from_observation(&valid, Some(&LanderParams::default().to_values())).is_some()
        );
    }

    #[test]
    fn advertised_text_modes_produce_text_and_unknown_modes_fail() {
        for mode in [
            RenderMode::Human,
            RenderMode::Text,
            RenderMode::Other("ansi".into()),
        ] {
            let config = LanderConfig::default().with_render_mode(mode);
            let mut env = LanderEnv::new(config).unwrap();
            env.reset().unwrap();
            let rendered = env.render().unwrap();
            assert!(matches!(rendered, RenderOutput::Text(text) if text.contains("Lander")));
        }

        let config =
            LanderConfig::default().with_render_mode(RenderMode::Other("holographic".into()));
        let mut env = LanderEnv::new(config).unwrap();
        env.reset().unwrap();
        assert!(env.render().is_err());
    }

    #[test]
    fn scene_and_image_render_require_reset_but_none_and_text_do_not() {
        let mut no_render = LanderEnv::new(LanderConfig::default()).unwrap();
        assert!(matches!(no_render.render().unwrap(), RenderOutput::None));

        for mode in [RenderMode::Scene, RenderMode::Image] {
            let mut env = LanderEnv::new(LanderConfig::default().with_render_mode(mode)).unwrap();
            assert!(matches!(
                env.render(),
                Err(GymnasiumError::EnvLifecycleError(_))
            ));
        }

        for mode in [
            RenderMode::Human,
            RenderMode::Text,
            RenderMode::Other("ansi".into()),
        ] {
            let mut env = LanderEnv::new(LanderConfig::default().with_render_mode(mode)).unwrap();
            assert!(
                matches!(env.render().unwrap(), RenderOutput::Text(text) if text.contains("needs reset"))
            );
        }
    }
}
