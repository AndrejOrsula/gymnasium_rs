//! Continuous-action planar quadrotor: fly a two-rotor vehicle to a target and hover there.
//!
//! The vehicle moves in the vertical `x`-`z` plane and pitches by `phi` (counterclockwise
//! positive), the planar quadrotor (PVTOL) model. Each rotor's thrust acts along the body's up
//! axis `(-sin phi, cos phi)`; the right rotor sits at `+arm_length` along the body, so more
//! right-rotor thrust pitches the vehicle counterclockwise. Actions map each rotor from zero thrust
//! (`-1`) to `thrust_to_weight * m g / 2` (`+1`), so the zero action hovers when
//! `thrust_to_weight == 2`. Linear drag opposes the velocity. Leaving the arena (the ground, the
//! ceiling or either side wall) terminates the episode. A fourth-order Runge-Kutta step split into
//! fixed substeps integrates the motion (four per decision, or more for a parameter set whose
//! rotors could turn the body sharply within one); the fixed decision interval is part of the
//! spec.

use std::any;
use std::f64::consts::PI;
use std::time::Duration;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParamField, ParamKind,
    ParamMutability, ParamSchema, ParameterizedEnv, Primitive, Registry, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use super::contract::{self, ClassicState};
use super::lanes::{LaneDynamics, LaneStep};
use super::{
    ContinuousAction, Observation, RenderSize, impl_classic_config, integration, lifecycle,
    numeric, render, validation,
};

/// Canonical registry ID for the planar quadrotor environment.
pub const QUADROTOR_2D_ID: &str = "rs/classic_control/quadrotor_2d";
/// Episode limit applied by the registry wrapper; the bare environment does not truncate.
pub const QUADROTOR_2D_MAX_EPISODE_STEPS: u64 = 500;

const ENV_NAME: &str = "Quadrotor2D";
const DEFAULT_GRAVITY: f64 = 9.81;
const DEFAULT_MASS: f64 = 0.5;
const DEFAULT_INERTIA: f64 = 0.01;
const DEFAULT_ARM_LENGTH: f64 = 0.2;
const DEFAULT_THRUST_TO_WEIGHT: f64 = 2.0;
const DEFAULT_DRAG: f64 = 0.1;
const DEFAULT_SPAWN_MARGIN: f64 = 0.5;
const DEFAULT_RESET_TILT: f64 = 0.1;
const FIXED_DT: f64 = 0.02;
const DEFAULT_ARENA_HALF_WIDTH: f64 = 2.0;
const DEFAULT_ARENA_HEIGHT: f64 = 3.0;
const DEFAULT_MAX_SPEED: f64 = 10.0;
const DEFAULT_MAX_ANGULAR_SPEED: f64 = 20.0;
const INTEGRATION_SUBSTEPS: usize = 4;

const PARAM_FIELDS: &[ParamField] = &[
    ParamField::new("gravity", ParamKind::F64, DEFAULT_GRAVITY, (1.0, 20.0))
        .with_default_range(5.0, 15.0)
        .with_doc("gravitational acceleration"),
    ParamField::new("mass", ParamKind::F64, DEFAULT_MASS, (0.1, 5.0))
        .with_default_range(0.3, 1.0)
        .with_doc("vehicle mass"),
    ParamField::new("inertia", ParamKind::F64, DEFAULT_INERTIA, (0.001, 0.1))
        .with_default_range(0.005, 0.02)
        .with_doc("moment of inertia about the pitch axis"),
    ParamField::new(
        "arm_length",
        ParamKind::F64,
        DEFAULT_ARM_LENGTH,
        (0.05, 0.5),
    )
    .with_default_range(0.1, 0.3)
    .with_doc("distance from the center of mass to each rotor"),
    ParamField::new(
        "thrust_to_weight",
        ParamKind::F64,
        DEFAULT_THRUST_TO_WEIGHT,
        (1.1, 5.0),
    )
    .with_default_range(1.5, 3.0)
    .with_doc("combined full thrust of both rotors as a multiple of the vehicle weight"),
    ParamField::new("drag", ParamKind::F64, DEFAULT_DRAG, (0.0, 2.0))
        .with_default_range(0.0, 0.5)
        .with_doc("linear drag coefficient opposing the velocity"),
    ParamField::new(
        "spawn_margin",
        ParamKind::F64,
        DEFAULT_SPAWN_MARGIN,
        (0.1, 0.7),
    )
    .with_default_range(0.3, 0.7)
    .with_doc("clearance from the arena walls, floor and ceiling of reset and target positions"),
    ParamField::new("reset_tilt", ParamKind::F64, DEFAULT_RESET_TILT, (0.0, 0.5))
        .with_default_range(0.0, 0.3)
        .with_doc("half-width of the uniform initial pitch"),
    ParamField::new("dt", ParamKind::F64, FIXED_DT, (FIXED_DT, FIXED_DT))
        .with_mutability(ParamMutability::Static)
        .with_default_range(FIXED_DT, FIXED_DT)
        .with_doc("fixed integration and decision interval"),
    ParamField::new(
        "arena_half_width",
        ParamKind::F64,
        DEFAULT_ARENA_HALF_WIDTH,
        (1.0, 5.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(1.5, 3.0)
    .with_doc("half-width of the arena; crossing a side wall terminates the episode"),
    ParamField::new(
        "arena_height",
        ParamKind::F64,
        DEFAULT_ARENA_HEIGHT,
        (2.0, 10.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(2.5, 4.0)
    .with_doc("height of the arena; crossing the floor or ceiling terminates the episode"),
    ParamField::new("max_speed", ParamKind::F64, DEFAULT_MAX_SPEED, (2.0, 20.0))
        .with_mutability(ParamMutability::Static)
        .with_default_range(5.0, 15.0)
        .with_doc("per-axis velocity clamp and observation-space bound"),
    ParamField::new(
        "max_angular_speed",
        ParamKind::F64,
        DEFAULT_MAX_ANGULAR_SPEED,
        (5.0, 40.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(10.0, 30.0)
    .with_doc("pitch-rate clamp and observation-space bound"),
];

/// Physical parameters, reset distribution and arena limits for [`Quadrotor2DEnv`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quadrotor2DParams {
    /// Gravitational acceleration, in meters per second squared.
    pub gravity: f64,
    /// Vehicle mass, in kilograms.
    pub mass: f64,
    /// Moment of inertia about the pitch axis, in kilogram square meters.
    pub inertia: f64,
    /// Distance from the center of mass to each rotor, in meters.
    pub arm_length: f64,
    /// Combined full thrust of both rotors as a multiple of the vehicle weight.
    pub thrust_to_weight: f64,
    /// Linear drag coefficient, in newton seconds per meter.
    pub drag: f64,
    /// Clearance of reset and target positions from the arena boundary, in meters.
    pub spawn_margin: f64,
    /// Half-width of the uniform initial pitch, in radians.
    pub reset_tilt: f64,
    /// Fixed at 0.02 seconds because it determines the public decision interval and solver stability.
    pub dt: f64,
    /// Arena half-width, in meters; crossing a side wall terminates the episode.
    pub arena_half_width: f64,
    /// Arena height, in meters; crossing the floor or ceiling terminates the episode.
    pub arena_height: f64,
    /// Per-axis velocity clamp and observation bound, in meters per second.
    pub max_speed: f64,
    /// Pitch-rate clamp and observation bound, in radians per second.
    pub max_angular_speed: f64,
}

impl Quadrotor2DParams {
    /// Thrust of one rotor at action `+1`, in newtons.
    #[must_use]
    pub fn max_rotor_thrust(&self) -> f64 {
        0.5 * self.thrust_to_weight * self.mass * self.gravity
    }
}

impl Default for Quadrotor2DParams {
    fn default() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY,
            mass: DEFAULT_MASS,
            inertia: DEFAULT_INERTIA,
            arm_length: DEFAULT_ARM_LENGTH,
            thrust_to_weight: DEFAULT_THRUST_TO_WEIGHT,
            drag: DEFAULT_DRAG,
            spawn_margin: DEFAULT_SPAWN_MARGIN,
            reset_tilt: DEFAULT_RESET_TILT,
            dt: FIXED_DT,
            arena_half_width: DEFAULT_ARENA_HALF_WIDTH,
            arena_height: DEFAULT_ARENA_HEIGHT,
            max_speed: DEFAULT_MAX_SPEED,
            max_angular_speed: DEFAULT_MAX_ANGULAR_SPEED,
        }
    }
}

impl EnvParams for Quadrotor2DParams {
    fn schema() -> ParamSchema {
        ParamSchema::new(PARAM_FIELDS)
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.gravity,
            self.mass,
            self.inertia,
            self.arm_length,
            self.thrust_to_weight,
            self.drag,
            self.spawn_margin,
            self.reset_tilt,
            self.dt,
            self.arena_half_width,
            self.arena_height,
            self.max_speed,
            self.max_angular_speed,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            gravity: values[0],
            mass: values[1],
            inertia: values[2],
            arm_length: values[3],
            thrust_to_weight: values[4],
            drag: values[5],
            spawn_margin: values[6],
            reset_tilt: values[7],
            dt: values[8],
            arena_half_width: values[9],
            arena_height: values[10],
            max_speed: values[11],
            max_angular_speed: values[12],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        if self.dt != FIXED_DT {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "{ENV_NAME} dt is fixed at {FIXED_DT}, got {}",
                self.dt
            )));
        }
        Ok(())
    }
}

/// Vehicle and target state; positions in meters, `z` up from the floor, `x` from the center.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quadrotor2DState {
    /// Horizontal position, in meters.
    pub x: f64,
    /// Height above the floor, in meters.
    pub z: f64,
    /// Pitch, in radians, counterclockwise positive. Reset states accept the inclusive
    /// `[-pi, pi]` range; steps wrap to `[-pi, pi)`.
    pub phi: f64,
    /// Horizontal velocity, in meters per second.
    pub x_dot: f64,
    /// Vertical velocity, in meters per second.
    pub z_dot: f64,
    /// Pitch rate, in radians per second.
    pub phi_dot: f64,
    /// Target horizontal position, in meters; constant within an episode.
    pub target_x: f64,
    /// Target height, in meters; constant within an episode.
    pub target_z: f64,
}

impl Quadrotor2DState {
    /// Store a state without validating its values. The environment accepts vehicle and target
    /// positions inside the arena (`|x| <= arena_half_width`, `0 <= z <= arena_height`), pitches in
    /// `[-pi, pi]`, velocities in `[-max_speed, max_speed]` and pitch rates in
    /// `[-max_angular_speed, max_angular_speed]`; it validates a state when the environment admits
    /// it.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per published state field, in reset-option order"
    )]
    #[must_use]
    pub const fn new(
        x: f64,
        z: f64,
        phi: f64,
        x_dot: f64,
        z_dot: f64,
        phi_dot: f64,
        target_x: f64,
        target_z: f64,
    ) -> Self {
        Self {
            x,
            z,
            phi,
            x_dot,
            z_dot,
            phi_dot,
            target_x,
            target_z,
        }
    }

    fn observation_values(self) -> [f64; 9] {
        [
            self.x,
            self.z,
            self.x_dot,
            self.z_dot,
            self.phi.cos(),
            self.phi.sin(),
            self.phi_dot,
            self.target_x,
            self.target_z,
        ]
    }

    /// The observation tensor `[x, z, x_dot, z_dot, cos phi, sin phi, phi_dot, target_x,
    /// target_z]` of this state, narrowed to `f32`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`] errors;
    /// the shape is always the nine values passed, so this does not fail in practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        numeric::observation(self.observation_values())
    }

    /// Euclidean distance from the vehicle to the target, in meters.
    #[must_use]
    pub fn target_distance(&self) -> f64 {
        (self.x - self.target_x).hypot(self.z - self.target_z)
    }
}

impl ClassicState for Quadrotor2DState {
    type Params = Quadrotor2DParams;
    const ENV_NAME: &'static str = ENV_NAME;
    const FIELD_NAMES: &'static [&'static str] = &[
        "x", "z", "phi", "x_dot", "z_dot", "phi_dot", "target_x", "target_z",
    ];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [x, z, phi, x_dot, z_dot, phi_dot, target_x, target_z] = values else {
            return None;
        };
        Some(Self::new(
            *x, *z, *phi, *x_dot, *z_dot, *phi_dot, *target_x, *target_z,
        ))
    }

    fn validate(&self, params: &Quadrotor2DParams) -> GymnasiumResult<()> {
        let width = params.arena_half_width;
        let height = params.arena_height;
        let speed = params.max_speed;
        super::validate_state_field(ENV_NAME, "x", self.x, -width..=width)?;
        super::validate_state_field(ENV_NAME, "z", self.z, 0.0..=height)?;
        super::validate_state_field(ENV_NAME, "phi", self.phi, -PI..=PI)?;
        super::validate_state_field(ENV_NAME, "x_dot", self.x_dot, -speed..=speed)?;
        super::validate_state_field(ENV_NAME, "z_dot", self.z_dot, -speed..=speed)?;
        super::validate_state_field(
            ENV_NAME,
            "phi_dot",
            self.phi_dot,
            -params.max_angular_speed..=params.max_angular_speed,
        )?;
        super::validate_state_field(ENV_NAME, "target_x", self.target_x, -width..=width)?;
        super::validate_state_field(ENV_NAME, "target_z", self.target_z, 0.0..=height)
    }
}

/// Seed, rendering and initial-state choices for [`Quadrotor2DEnv`].
#[derive(Clone, Debug, Default)]
pub struct Quadrotor2DConfig {
    /// Seed for the environment's reproducible reset stream.
    pub seed: Option<u64>,
    /// Output mode used by [`Env::render`].
    pub render_mode: RenderMode,
    /// Optional state used on construction and ordinary reset.
    pub initial_state: Option<Quadrotor2DState>,
    /// Physical parameters and state domains for this environment.
    pub params: Quadrotor2DParams,
}

impl Quadrotor2DConfig {
    /// Replace the configured physical parameters.
    #[must_use]
    pub fn with_params(mut self, params: Quadrotor2DParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(Quadrotor2DConfig, Quadrotor2DState, Quadrotor2DParams);

/// Continuous-action planar quadrotor target-hover environment.
#[derive(Debug)]
pub struct Quadrotor2DEnv {
    cfg: Quadrotor2DConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<Quadrotor2DState>,
    /// Set by a terminating step and cleared by reset: the episode has ended and further steps
    /// absorb (reward 0, state held, `terminated` again).
    ended: bool,
}

impl Quadrotor2DEnv {
    /// Copy of the current state, or `None` before the first successful reset.
    #[must_use]
    pub const fn state(&self) -> Option<Quadrotor2DState> {
        self.state
    }

    /// Build the two-element continuous action tensor `[left, right]` of rotor commands.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`] errors;
    /// the shape is always `[2]`, so this does not fail in practice. The commands are not checked
    /// here; [`Env::step`] refuses a non-finite value and clips one outside the bounds.
    pub fn action(left: f32, right: f32) -> GymnasiumResult<ContinuousAction> {
        TensorLike::from_shape_vec(&[2], vec![left, right])
    }

    /// The registration spec: canonical ID, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvSpec::new_rs`], [`EnvSpec::with_max_episode_steps`],
    /// [`EnvSpec::with_decision_interval`] and [`EnvSpec::with_reward_range`]. The inputs are fixed
    /// values that satisfy them, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(QUADROTOR_2D_ID, any::type_name::<Self>())?
            .with_max_episode_steps(QUADROTOR_2D_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(20))?
            .with_reward_range(Some(-0.01), Some(1.0))
            .map(render::finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        spec.with_decision_interval(Duration::from_secs_f64(self.cfg.params.dt))
    }

    fn reset_state(&mut self) -> Quadrotor2DState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| Self::sample_state(&self.cfg.params, &mut self.rng))
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<Quadrotor2DState>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = match pinned {
            Some(state) => {
                state.validate(&self.cfg.params)?;
                state
            }
            None => self.reset_state(),
        };
        self.state = Some(state);
        self.ended = false;
        Ok(ResetReturn {
            observation: state.observation()?,
            info: contract::reset_info(&self.cfg.params, tag),
        })
    }

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => {
                let width = self.cfg.params.arena_half_width;
                format!(
                    "{ENV_NAME} x={:.6} z={:.6} phi={:.6} x_dot={:.6} z_dot={:.6} phi_dot={:.6} \
                     target=({:.6}, {:.6})\n{}",
                    state.x,
                    state.z,
                    state.phi,
                    state.x_dot,
                    state.z_dot,
                    state.phi_dot,
                    state.target_x,
                    state.target_z,
                    super::visual::target_strip(state.x, state.target_x, -width, width, 'Q'),
                )
            }
            None => lifecycle::needs_reset_text(ENV_NAME),
        }
    }
}

impl Env for Quadrotor2DEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = Quadrotor2DConfig;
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
        let params = cfg.params;
        let width = params.arena_half_width as f32;
        let height = params.arena_height as f32;
        let speed = params.max_speed as f32;
        let angular = params.max_angular_speed as f32;
        Ok(Self {
            rng: validation::seeded_rng(cfg.seed),
            cfg,
            action_space: BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![9],
                vec![
                    (-2.0 * width, 2.0 * width),
                    (-height, 2.0 * height),
                    (-speed, speed),
                    (-speed, speed),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-angular, angular),
                    (-width, width),
                    (0.0, height),
                ],
            )?,
            state: None,
            ended: false,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let action = integration::extract_vector_action::<2>(&action, ENV_NAME)?;
        let state = self
            .state
            .ok_or_else(|| lifecycle::step_before_reset(ENV_NAME))?;
        // A finished episode absorbs: the terminal state is held and pays nothing.
        if self.ended {
            return Ok(StepReturn {
                observation: state.observation()?,
                reward: 0.0,
                terminated: true,
                truncated: false,
                info: Info::new(),
            });
        }
        let step = Self::step_lane(&self.cfg.params, state, &mut (), &action, &mut self.rng)?;
        self.state = Some(step.state);
        self.ended = step.terminated;
        Ok(StepReturn {
            observation: step.state.observation()?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_core_with(None, None)
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        contract::decode_reset_request::<Self, Quadrotor2DState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (pinned, tag) =
            contract::decode_reset_request::<Self, Quadrotor2DState>(self, &options)?
                .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render::render_frame(
            &self.cfg.render_mode,
            ENV_NAME,
            RenderSize::AspectAtHeight { height: 450 },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| lifecycle::scene_before_reset(ENV_NAME))?;
                Ok(quadrotor_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

impl ParameterizedEnv for Quadrotor2DEnv {
    type Params = Quadrotor2DParams;

    fn params(&self) -> &Self::Params {
        &self.cfg.params
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        self.validate_params(params)?;
        match initial_state {
            Some(values) => Quadrotor2DState::validate_values(Some(values), params),
            None => self
                .cfg
                .initial_state
                .map_or(Ok(()), |state| state.validate(params)),
        }
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.cfg.params = params;
        Ok(())
    }
}

impl LaneDynamics for Quadrotor2DEnv {
    type Params = Quadrotor2DParams;
    type State = Quadrotor2DState;
    type Memory = ();
    type ActionElem = f32;

    const ENV_NAME: &'static str = ENV_NAME;
    const ACTION_DIM: usize = 2;
    const OBSERVATION_SHAPE: &'static [usize] = &[9];
    const OBSERVATION_LEN: usize = 9;
    // Scaled estimate, not a reference-host measurement: two-point fit against the classic
    // cart-pole swing-up row (380, since removed) and Pendulum (56) on a cloud host, 2026-11-03.
    const LANE_STEP_NS: u64 = 200;

    fn validate_construction(params: &Quadrotor2DParams) -> GymnasiumResult<()> {
        contract::validate_params_and_state::<Quadrotor2DState>(params, None)
    }

    fn admit_action(_params: &Quadrotor2DParams, action: &[f32]) -> GymnasiumResult<()> {
        super::lanes::admit_finite(ENV_NAME, 2, action)
    }

    fn sample_state(params: &Quadrotor2DParams, rng: &mut StdRng) -> Quadrotor2DState {
        let margin = params.spawn_margin;
        let width = params.arena_half_width - margin;
        let (floor, ceiling) = (margin, params.arena_height - margin);
        let x = integration::draw_between(rng, -width, width);
        let z = integration::draw_between(rng, floor, ceiling);
        let phi = integration::draw_symmetric(rng, params.reset_tilt);
        let target_x = integration::draw_between(rng, -width, width);
        let target_z = integration::draw_between(rng, floor, ceiling);
        Quadrotor2DState::new(x, z, phi, 0.0, 0.0, 0.0, target_x, target_z)
    }

    fn step_lane(
        params: &Quadrotor2DParams,
        state: Quadrotor2DState,
        _memory: &mut (),
        action: &[f32],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<Quadrotor2DState>> {
        let left = f64::from(action[0].clamp(-1.0, 1.0));
        let right = f64::from(action[1].clamp(-1.0, 1.0));
        let max_thrust = params.max_rotor_thrust();
        let thrusts = (
            f64::midpoint(1.0, left) * max_thrust,
            f64::midpoint(1.0, right) * max_thrust,
        );
        let substeps = substeps(params);
        let h = params.dt / substeps as f64;
        let mut values = [
            state.x,
            state.z,
            state.phi,
            state.x_dot,
            state.z_dot,
            state.phi_dot,
        ];
        for _ in 0..substeps {
            values = integration::rk4_step(values, h, |y| derivative(params, y, thrusts));
        }
        let [x, z, phi, x_dot, z_dot, phi_dot] = values;
        let (width, height) = (params.arena_half_width, params.arena_height);
        let speed = params.max_speed;
        let next = Quadrotor2DState::new(
            // Keep even the terminating observation inside the declared box.
            x.clamp(-2.0 * width, 2.0 * width),
            z.clamp(-height, 2.0 * height),
            integration::wrap_angle(phi),
            x_dot.clamp(-speed, speed),
            z_dot.clamp(-speed, speed),
            phi_dot.clamp(-params.max_angular_speed, params.max_angular_speed),
            state.target_x,
            state.target_z,
        );
        integration::ensure_observable_state(
            ENV_NAME,
            &[
                ("x", next.x),
                ("z", next.z),
                ("phi", next.phi),
                ("x_dot", next.x_dot),
                ("z_dot", next.z_dot),
                ("phi_dot", next.phi_dot),
            ],
        )?;
        let terminated = next.x.abs() > width || next.z < 0.0 || next.z > height;
        Ok(LaneStep {
            state: next,
            reward: hover_reward(state, left, right),
            terminated,
        })
    }

    fn write_observation(_params: &Quadrotor2DParams, state: &Quadrotor2DState, out: &mut [f32]) {
        numeric::write_f64_observation(out, state.observation_values());
    }

    fn frame_rate(_params: &Quadrotor2DParams) -> u32 {
        (1.0 / FIXED_DT) as u32
    }

    fn scene(params: &Quadrotor2DParams, state: &Quadrotor2DState) -> Scene {
        quadrotor_scene(*state, params)
    }
}

/// Time derivative of `[x, z, phi, x_dot, z_dot, phi_dot]` under the `(left, right)` rotor
/// thrusts, in newtons.
fn derivative(params: &Quadrotor2DParams, y: &[f64; 6], thrusts: (f64, f64)) -> [f64; 6] {
    let [_, _, phi, x_dot, z_dot, phi_dot] = *y;
    let (left, right) = thrusts;
    let total = left + right;
    let m = params.mass;
    let x_ddot = (-total * phi.sin() - params.drag * x_dot) / m;
    let z_ddot = (total * phi.cos() - params.drag * z_dot) / m - params.gravity;
    let phi_ddot = params.arm_length * (right - left) / params.inertia;
    [x_dot, z_dot, phi_dot, x_ddot, z_ddot, phi_ddot]
}

/// Fourth-order Runge-Kutta substeps per decision: [`INTEGRATION_SUBSTEPS`], or enough that one
/// rotor at full thrust turns the body at most [`MAX_SUBSTEP_TURN`] radians from rest within a
/// substep (a light, long-armed vehicle with strong rotors would otherwise alias its own pitch).
fn substeps(params: &Quadrotor2DParams) -> usize {
    let pitch_acceleration = params.arm_length * params.max_rotor_thrust() / params.inertia;
    let longest = (2.0 * MAX_SUBSTEP_TURN / pitch_acceleration).sqrt();
    INTEGRATION_SUBSTEPS.max((params.dt / longest).ceil() as usize)
}

/// Largest pitch change, in radians, one substep's full differential thrust may cause from rest.
const MAX_SUBSTEP_TURN: f64 = 0.05;

/// The reward of the pre-step state and effort: `exp(-distance)` to the target, less a small
/// effort cost `0.01 * (left^2 + right^2) / 2` on the actions (zero at the zero action, which
/// hovers only at `thrust_to_weight == 2`). It lies in `[-0.01, 1]`.
fn hover_reward(state: Quadrotor2DState, left: f64, right: f64) -> f32 {
    let effort = f64::midpoint(left * left, right * right);
    ((-state.target_distance()).exp() - 0.01 * effort) as f32
}

/// Draw the arena, the target, and the vehicle's body and rotors at its pitch. One isotropic
/// world-to-scene scale fits the arena height; the frame widens to the arena's aspect.
fn quadrotor_scene(state: Quadrotor2DState, params: &Quadrotor2DParams) -> Scene {
    quadrotor_scene_from_values(
        [state.x as f32, state.z as f32],
        [state.phi.cos() as f32, state.phi.sin() as f32],
        [state.target_x as f32, state.target_z as f32],
        params,
    )
}

fn quadrotor_scene_from_values(
    position: [f32; 2],
    trig: [f32; 2],
    target: [f32; 2],
    params: &Quadrotor2DParams,
) -> Scene {
    let width = params.arena_half_width as f32;
    let height = params.arena_height as f32;
    let scale = 1.9 / height;
    let aspect = width * scale / 0.95;
    let to_scene = |x: f32, z: f32| {
        (
            (x * scale / aspect).clamp(-0.98, 0.98),
            (-0.95 + z * scale).clamp(-0.98, 0.98),
        )
    };
    let [cos, sin] = trig;
    let arm = params.arm_length as f32;
    let rotor = 0.4 * arm;
    let [x, z] = position;
    let (right_x, right_z) = (x + arm * cos, z + arm * sin);
    let (left_x, left_z) = (x - arm * cos, z - arm * sin);
    let up = (-sin * rotor, cos * rotor);
    let (body_left, body_right) = (to_scene(left_x, left_z), to_scene(right_x, right_z));
    let left_top = to_scene(left_x + up.0, left_z + up.1);
    let right_top = to_scene(right_x + up.0, right_z + up.1);
    let center = to_scene(x, z);
    let goal = to_scene(target[0], target[1]);
    let (floor_left, floor_right) = (to_scene(-width, 0.0), to_scene(width, 0.0));
    let (ceiling_left, ceiling_right) = (to_scene(-width, height), to_scene(width, height));
    let wall = |a: (f32, f32), b: (f32, f32), color| Primitive::Line {
        x1: a.0,
        y1: a.1,
        x2: b.0,
        y2: b.1,
        width: 0.01,
        color,
    };
    Scene {
        primitives: vec![
            wall(floor_left, floor_right, super::visual::HILL_GREY),
            wall(ceiling_left, ceiling_right, super::visual::TRACK_GREY),
            wall(floor_left, ceiling_left, super::visual::TRACK_GREY),
            wall(floor_right, ceiling_right, super::visual::TRACK_GREY),
            Primitive::Circle {
                x: goal.0,
                y: goal.1,
                radius: 0.04,
                color: super::visual::GOAL_GREEN,
            },
            Primitive::Line {
                x1: body_left.0,
                y1: body_left.1,
                x2: body_right.0,
                y2: body_right.1,
                width: 0.025,
                color: super::visual::BODY_BLUE,
            },
            Primitive::Line {
                x1: body_left.0,
                y1: body_left.1,
                x2: left_top.0,
                y2: left_top.1,
                width: 0.015,
                color: super::visual::ACCENT_ORANGE,
            },
            Primitive::Line {
                x1: body_right.0,
                y1: body_right.1,
                x2: right_top.0,
                y2: right_top.1,
                width: 0.015,
                color: super::visual::ACCENT_ORANGE,
            },
            Primitive::Circle {
                x: center.0,
                y: center.1,
                radius: 0.02,
                color: super::visual::PIVOT_DARK,
            },
        ],
        aspect_ratio: aspect,
    }
}

/// Stateless scene adapter for consumers that hold only the quadrotor observation and parameters.
#[must_use]
pub fn scene_from_observation(obs: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    if obs.len() != 9 || obs.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let params = match params {
        Some(values) => Quadrotor2DParams::from_values_checked(values).ok()?,
        None => Quadrotor2DParams::default(),
    };
    let [x, z, x_dot, z_dot, cos, sin, phi_dot, target_x, target_z] =
        <[f32; 9]>::try_from(obs).ok()?;
    let width = params.arena_half_width as f32;
    let height = params.arena_height as f32;
    let speed = params.max_speed as f32;
    if x.abs() > 2.0 * width
        || !(-height..=2.0 * height).contains(&z)
        || x_dot.abs() > speed
        || z_dot.abs() > speed
        || (cos.hypot(sin) - 1.0).abs() > 2.0e-6
        || phi_dot.abs() > params.max_angular_speed as f32
        || target_x.abs() > width
        || !(0.0..=height).contains(&target_z)
    {
        return None;
    }
    Some(quadrotor_scene_from_values(
        [x, z],
        [cos, sin],
        [target_x, target_z],
        &params,
    ))
}

/// Register [`Quadrotor2DEnv`] in `registry` under [`Quadrotor2DEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the canonical ID is already registered in
/// `registry` as an ID or alias.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<Quadrotor2DEnv>(Quadrotor2DEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use gymnasium_core::Space;

    use super::*;

    fn hovering(x: f64, z: f64) -> Quadrotor2DState {
        Quadrotor2DState::new(x, z, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5)
    }

    fn env(state: Quadrotor2DState) -> Quadrotor2DEnv {
        let mut env = Quadrotor2DEnv::new(Quadrotor2DConfig::default().with_initial_state(state))
            .expect("valid Quadrotor2D test state");
        env.reset().expect("reset Quadrotor2D fixture");
        env
    }

    #[test]
    fn reset_draws_vehicle_and_target_inside_the_spawn_box_and_is_seeded() {
        let mut first =
            Quadrotor2DEnv::new(Quadrotor2DConfig::default().with_seed(21)).expect("first");
        let mut second =
            Quadrotor2DEnv::new(Quadrotor2DConfig::default().with_seed(21)).expect("second");
        assert_eq!(
            first.reset().expect("first reset").observation,
            second.reset().expect("second reset").observation
        );
        let state = first.state().expect("state");
        let width = DEFAULT_ARENA_HALF_WIDTH - DEFAULT_SPAWN_MARGIN;
        for x in [state.x, state.target_x] {
            assert!(
                x.abs() <= width,
                "x coordinate {x} exceeds spawn half-width {width}"
            );
        }
        for z in [state.z, state.target_z] {
            assert!(
                (DEFAULT_SPAWN_MARGIN..=DEFAULT_ARENA_HEIGHT - DEFAULT_SPAWN_MARGIN).contains(&z),
                "z coordinate {z} is outside the spawn height range"
            );
        }
        assert!(state.phi.abs() <= DEFAULT_RESET_TILT);
    }

    #[test]
    fn zero_action_hovers_exactly_at_unit_thrust_ratio_two() {
        let start = hovering(0.3, 1.2);
        let mut env = env(start);
        for _ in 0..10 {
            env.step(Quadrotor2DEnv::action(0.0, 0.0).expect("action"))
                .expect("step");
        }
        assert_eq!(env.state(), Some(start));
    }

    #[test]
    fn more_right_thrust_pitches_counterclockwise_and_drifts_left() {
        let mut env = env(hovering(0.0, 1.5));
        for _ in 0..10 {
            env.step(Quadrotor2DEnv::action(0.0, 0.2).expect("action"))
                .expect("step");
        }
        let state = env.state().expect("state");
        assert!(state.phi > 0.0);
        assert!(state.x < 0.0);
    }

    #[test]
    fn cutting_thrust_falls_to_the_floor_and_terminates() {
        let mut env = env(hovering(0.0, 0.1));
        let mut terminated = false;
        for _ in 0..20 {
            let result = env
                .step(Quadrotor2DEnv::action(-1.0, -1.0).expect("action"))
                .expect("step");
            assert!(env.observation_space().contains(&result.observation));
            if result.terminated {
                terminated = true;
                break;
            }
        }
        assert!(terminated);
        assert!(env.state().expect("state").z < 0.0);
    }

    #[test]
    fn reward_peaks_at_the_target_and_penalizes_off_hover_commands() {
        let at_target = Quadrotor2DState::new(0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5);
        let away = Quadrotor2DState::new(1.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5);
        assert_eq!(hover_reward(at_target, 0.0, 0.0), 1.0);
        assert!((hover_reward(away, 0.0, 0.0) - (-1.0_f64).exp() as f32).abs() < 1.0e-7);
        assert!(hover_reward(at_target, 1.0, -1.0) < 1.0);
    }

    #[test]
    fn invalid_actions_and_reset_leave_state_and_parameters_unchanged() {
        let mut env = env(hovering(0.0, 1.0));
        let before_state = env.state();
        let before_params = *env.params();
        assert!(
            env.step(Quadrotor2DEnv::action(0.0, f32::NAN).expect("action"))
                .is_err()
        );
        assert!(
            env.step(super::super::continuous_action(0.0).expect("action"))
                .is_err()
        );
        let reset = ResetOptions::default()
            .with_initial_state(vec![0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert!(env.reset_with(reset).is_err());
        assert_eq!(env.state(), before_state);
        assert_eq!(*env.params(), before_params);
    }

    #[test]
    fn stateless_scene_rejects_malformed_inputs_and_replays_the_render() {
        assert!(scene_from_observation(&[0.0; 8], None).is_none());
        let valid = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert!(scene_from_observation(&valid, None).is_some());
        assert!(scene_from_observation(&valid, Some(&[])).is_none());
        let mut bad_target = valid;
        bad_target[8] = -0.5;
        assert!(scene_from_observation(&bad_target, None).is_none());
        let mut env = Quadrotor2DEnv::new(
            Quadrotor2DConfig::default()
                .with_render_mode(RenderMode::Scene)
                .with_seed(8),
        )
        .expect("scene env");
        let reset = env.reset().expect("scene reset");
        let RenderOutput::Scene(scene) = env.render().expect("scene render") else {
            panic!("scene render returned another frame");
        };
        let obs = reset
            .observation
            .as_slice()
            .expect("contiguous observation");
        assert_eq!(scene_from_observation(obs, None), Some(scene));
    }
}
