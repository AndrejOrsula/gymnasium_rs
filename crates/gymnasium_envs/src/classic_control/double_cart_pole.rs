//! Continuous-action double inverted pendulum on a cart, balanced from near upright, with a
//! fixed-step, double-precision host solver.
//!
//! Two uniform rods hang in series from a pivot on the cart. Both angles are absolute and measured
//! from upright (`0` is up, positive tips toward `+x`). The equations of motion are the Lagrangian
//! mass-matrix form (Bogdanov 2004, "Optimal control of a double inverted pendulum on a cart"),
//! solved as a 3x3 linear system at every derivative evaluation and integrated by a fourth-order
//! Runge-Kutta step split into fixed substeps. The fixed integration interval is part of the spec;
//! no parameter update can silently change the published frame rate.

use std::f64::consts::PI;
use std::time::Duration;

use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParamField, ParamKind,
    ParamMutability, ParamSchema, ParameterizedEnv, Primitive, Registry, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use super::contract::{self, ClassicState};
use super::integration::{draw_symmetric, ensure_observable_state, rk4_step, wrap_angle};
use super::lanes::{LaneDynamics, LaneStep};
use super::{
    ContinuousAction, Observation, extract_continuous_action, finish_spec, impl_classic_config,
    needs_reset_text, observation, render_frame, scene_before_reset, seeded_rng, step_before_reset,
    write_f64_observation,
};

/// Canonical registry ID for the double cart-pole environment.
pub const DOUBLE_CART_POLE_ID: &str = "rs/classic_control/double_cart_pole";
/// Episode limit applied by the registry wrapper; the bare environment does not truncate.
pub const DOUBLE_CART_POLE_MAX_EPISODE_STEPS: u64 = 500;

const ENV_NAME: &str = "DoubleCartPole";
const DEFAULT_GRAVITY: f64 = 9.8;
const DEFAULT_MASS_CART: f64 = 1.0;
const DEFAULT_MASS_POLE: f64 = 0.1;
const DEFAULT_LENGTH: f64 = 0.5;
const DEFAULT_FORCE_MAG: f64 = 20.0;
const DEFAULT_ANGLE_THRESHOLD: f64 = 0.5;
const DEFAULT_RESET_PERTURBATION: f64 = 0.05;
const FIXED_DT: f64 = 0.02;
const DEFAULT_X_THRESHOLD: f64 = 2.4;
const DEFAULT_MAX_CART_SPEED: f64 = 10.0;
const DEFAULT_MAX_ANGULAR_SPEED: f64 = 20.0;
const INTEGRATION_SUBSTEPS: usize = 5;

const PARAM_FIELDS: &[ParamField] = &[
    ParamField::new("gravity", ParamKind::F64, DEFAULT_GRAVITY, (1.0, 20.0))
        .with_default_range(5.0, 15.0)
        .with_doc("gravitational acceleration"),
    ParamField::new("mass_cart", ParamKind::F64, DEFAULT_MASS_CART, (0.5, 5.0))
        .with_default_range(0.5, 2.0)
        .with_doc("cart mass"),
    ParamField::new(
        "mass_pole_1",
        ParamKind::F64,
        DEFAULT_MASS_POLE,
        (0.05, 1.0),
    )
    .with_default_range(0.05, 0.3)
    .with_doc("lower (cart-side) pole mass"),
    ParamField::new(
        "mass_pole_2",
        ParamKind::F64,
        DEFAULT_MASS_POLE,
        (0.05, 1.0),
    )
    .with_default_range(0.05, 0.3)
    .with_doc("upper pole mass"),
    ParamField::new("length_1", ParamKind::F64, DEFAULT_LENGTH, (0.2, 1.0))
        .with_default_range(0.3, 0.7)
        .with_doc("full length of the lower pole"),
    ParamField::new("length_2", ParamKind::F64, DEFAULT_LENGTH, (0.2, 1.0))
        .with_default_range(0.3, 0.7)
        .with_doc("full length of the upper pole"),
    ParamField::new("force_mag", ParamKind::F64, DEFAULT_FORCE_MAG, (1.0, 50.0))
        .with_default_range(15.0, 30.0)
        .with_doc("force magnitude applied by unit actions"),
    ParamField::new(
        "angle_threshold",
        ParamKind::F64,
        DEFAULT_ANGLE_THRESHOLD,
        (0.1, 1.5),
    )
    .with_default_range(0.3, 0.8)
    .with_doc("largest absolute pole angle from upright before the episode terminates"),
    ParamField::new(
        "reset_perturbation",
        ParamKind::F64,
        DEFAULT_RESET_PERTURBATION,
        (0.0, 0.1),
    )
    .with_default_range(0.01, 0.08)
    .with_doc("half-width of the small reset perturbations around upright rest"),
    ParamField::new("dt", ParamKind::F64, FIXED_DT, (FIXED_DT, FIXED_DT))
        .with_mutability(ParamMutability::Static)
        .with_default_range(FIXED_DT, FIXED_DT)
        .with_doc("fixed integration and decision interval"),
    ParamField::new(
        "x_threshold",
        ParamKind::F64,
        DEFAULT_X_THRESHOLD,
        (1.0, 5.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(1.0, 4.0)
    .with_doc("track half-width; leaving it terminates the episode"),
    ParamField::new(
        "max_cart_speed",
        ParamKind::F64,
        DEFAULT_MAX_CART_SPEED,
        (1.0, 15.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(5.0, 12.0)
    .with_doc("cart velocity clamp and observation-space bound"),
    ParamField::new(
        "max_angular_speed",
        ParamKind::F64,
        DEFAULT_MAX_ANGULAR_SPEED,
        (1.0, 40.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(10.0, 30.0)
    .with_doc("pole angular-velocity clamp and observation-space bound"),
];

/// Physical parameters and observation limits for [`DoubleCartPoleEnv`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoubleCartPoleParams {
    /// Gravitational acceleration, in meters per second squared.
    pub gravity: f64,
    /// Cart mass, in kilograms.
    pub mass_cart: f64,
    /// Lower (cart-side) pole mass, in kilograms.
    pub mass_pole_1: f64,
    /// Upper pole mass, in kilograms.
    pub mass_pole_2: f64,
    /// Full length of the lower pole, in meters; its center of mass is at its midpoint.
    pub length_1: f64,
    /// Full length of the upper pole, in meters; its center of mass is at its midpoint.
    pub length_2: f64,
    /// Force magnitude applied by unit-magnitude actions, in newtons.
    pub force_mag: f64,
    /// Largest absolute angle of either pole from upright before the episode terminates, in
    /// radians.
    pub angle_threshold: f64,
    /// Half-width of the position, velocity and angle perturbations around upright rest.
    pub reset_perturbation: f64,
    /// Fixed at 0.02 seconds because it determines the public decision interval and solver stability.
    pub dt: f64,
    /// Track half-width, in meters; crossing it terminates the episode.
    pub x_threshold: f64,
    /// Cart speed clamp and observation bound, in meters per second.
    pub max_cart_speed: f64,
    /// Pole angular-speed clamp and observation bound, in radians per second.
    pub max_angular_speed: f64,
}

impl Default for DoubleCartPoleParams {
    fn default() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY,
            mass_cart: DEFAULT_MASS_CART,
            mass_pole_1: DEFAULT_MASS_POLE,
            mass_pole_2: DEFAULT_MASS_POLE,
            length_1: DEFAULT_LENGTH,
            length_2: DEFAULT_LENGTH,
            force_mag: DEFAULT_FORCE_MAG,
            angle_threshold: DEFAULT_ANGLE_THRESHOLD,
            reset_perturbation: DEFAULT_RESET_PERTURBATION,
            dt: FIXED_DT,
            x_threshold: DEFAULT_X_THRESHOLD,
            max_cart_speed: DEFAULT_MAX_CART_SPEED,
            max_angular_speed: DEFAULT_MAX_ANGULAR_SPEED,
        }
    }
}

impl EnvParams for DoubleCartPoleParams {
    fn schema() -> ParamSchema {
        ParamSchema::new(PARAM_FIELDS)
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.gravity,
            self.mass_cart,
            self.mass_pole_1,
            self.mass_pole_2,
            self.length_1,
            self.length_2,
            self.force_mag,
            self.angle_threshold,
            self.reset_perturbation,
            self.dt,
            self.x_threshold,
            self.max_cart_speed,
            self.max_angular_speed,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            gravity: values[0],
            mass_cart: values[1],
            mass_pole_1: values[2],
            mass_pole_2: values[3],
            length_1: values[4],
            length_2: values[5],
            force_mag: values[6],
            angle_threshold: values[7],
            reset_perturbation: values[8],
            dt: values[9],
            x_threshold: values[10],
            max_cart_speed: values[11],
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

/// Physical cart and pole state; angles are absolute, in radians from upright.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoubleCartPoleState {
    /// Cart position along the track, in meters.
    pub x: f64,
    /// Cart velocity, in meters per second.
    pub x_dot: f64,
    /// Lower pole angle from upright. Reset states accept the inclusive `[-pi, pi]` range; steps
    /// wrap to `[-pi, pi)`.
    pub theta_1: f64,
    /// Upper pole angle from upright, absolute (not relative to the lower pole), with the same
    /// range rules as `theta_1`.
    pub theta_2: f64,
    /// Lower pole angular velocity, in radians per second.
    pub theta_1_dot: f64,
    /// Upper pole angular velocity, in radians per second.
    pub theta_2_dot: f64,
}

impl DoubleCartPoleState {
    /// Store a state without validating its values. The environment accepts cart positions in
    /// `[-x_threshold, x_threshold]`, cart velocities in `[-max_cart_speed, max_cart_speed]`,
    /// angles in `[-pi, pi]`, and angular velocities in
    /// `[-max_angular_speed, max_angular_speed]`; it validates a state when the environment
    /// admits it.
    #[must_use]
    pub const fn new(
        x: f64,
        x_dot: f64,
        theta_1: f64,
        theta_2: f64,
        theta_1_dot: f64,
        theta_2_dot: f64,
    ) -> Self {
        Self {
            x,
            x_dot,
            theta_1,
            theta_2,
            theta_1_dot,
            theta_2_dot,
        }
    }

    fn observation_values(self) -> [f64; 8] {
        [
            self.x,
            self.x_dot,
            self.theta_1.cos(),
            self.theta_1.sin(),
            self.theta_2.cos(),
            self.theta_2.sin(),
            self.theta_1_dot,
            self.theta_2_dot,
        ]
    }

    /// The observation tensor `[x, x_dot, cos theta_1, sin theta_1, cos theta_2, sin theta_2,
    /// theta_1_dot, theta_2_dot]` of this state, narrowed to `f32`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always the eight values passed, so this does not fail in practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        observation(self.observation_values())
    }

    fn as_array(self) -> [f64; 6] {
        [
            self.x,
            self.theta_1,
            self.theta_2,
            self.x_dot,
            self.theta_1_dot,
            self.theta_2_dot,
        ]
    }

    const fn from_array(values: [f64; 6]) -> Self {
        Self::new(
            values[0], values[3], values[1], values[2], values[4], values[5],
        )
    }
}

impl ClassicState for DoubleCartPoleState {
    type Params = DoubleCartPoleParams;
    const ENV_NAME: &'static str = ENV_NAME;
    const FIELD_NAMES: &'static [&'static str] = &[
        "x",
        "x_dot",
        "theta_1",
        "theta_2",
        "theta_1_dot",
        "theta_2_dot",
    ];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [x, x_dot, theta_1, theta_2, theta_1_dot, theta_2_dot] = values else {
            return None;
        };
        Some(Self::new(
            *x,
            *x_dot,
            *theta_1,
            *theta_2,
            *theta_1_dot,
            *theta_2_dot,
        ))
    }

    fn validate(&self, params: &DoubleCartPoleParams) -> GymnasiumResult<()> {
        super::validate_state_field(
            ENV_NAME,
            "x",
            self.x,
            -params.x_threshold..=params.x_threshold,
        )?;
        super::validate_state_field(
            ENV_NAME,
            "x_dot",
            self.x_dot,
            -params.max_cart_speed..=params.max_cart_speed,
        )?;
        super::validate_state_field(ENV_NAME, "theta_1", self.theta_1, -PI..=PI)?;
        super::validate_state_field(ENV_NAME, "theta_2", self.theta_2, -PI..=PI)?;
        super::validate_state_field(
            ENV_NAME,
            "theta_1_dot",
            self.theta_1_dot,
            -params.max_angular_speed..=params.max_angular_speed,
        )?;
        super::validate_state_field(
            ENV_NAME,
            "theta_2_dot",
            self.theta_2_dot,
            -params.max_angular_speed..=params.max_angular_speed,
        )
    }
}

/// Seed, rendering and initial-state choices for [`DoubleCartPoleEnv`].
#[derive(Clone, Debug, Default)]
pub struct DoubleCartPoleConfig {
    /// Seed for the environment's reproducible reset stream.
    pub seed: Option<u64>,
    /// Output mode used by [`Env::render`].
    pub render_mode: RenderMode,
    /// Optional state used on construction and ordinary reset.
    pub initial_state: Option<DoubleCartPoleState>,
    /// Physical parameters and state domains for this environment.
    pub params: DoubleCartPoleParams,
}

impl DoubleCartPoleConfig {
    /// Replace the configured physical parameters.
    #[must_use]
    pub fn with_params(mut self, params: DoubleCartPoleParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(
    DoubleCartPoleConfig,
    DoubleCartPoleState,
    DoubleCartPoleParams
);

/// Continuous-action double inverted pendulum on a cart.
#[derive(Debug)]
pub struct DoubleCartPoleEnv {
    cfg: DoubleCartPoleConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<DoubleCartPoleState>,
    /// Set by a terminating step and cleared by reset: the episode has ended and further steps
    /// absorb (reward 0, state held, `terminated` again).
    ended: bool,
}

impl DoubleCartPoleEnv {
    /// Copy of the current state, or `None` before the first successful reset.
    #[must_use]
    pub const fn state(&self) -> Option<DoubleCartPoleState> {
        self.state
    }

    /// Build the one-element continuous action tensor holding `force_fraction`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always `[1]`, so this does not fail in practice. `force_fraction` is not
    /// checked here; [`Env::step`] refuses a non-finite value and clips one outside the bounds.
    pub fn action(force_fraction: f32) -> GymnasiumResult<ContinuousAction> {
        super::continuous_action(force_fraction)
    }

    /// The registration spec: canonical ID, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvSpec::new_rs`], [`EnvSpec::with_max_episode_steps`],
    /// [`EnvSpec::with_decision_interval`] and [`EnvSpec::with_reward_range`]. The inputs are fixed
    /// values that satisfy them, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(DOUBLE_CART_POLE_ID, std::any::type_name::<Self>())?
            .with_max_episode_steps(DOUBLE_CART_POLE_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(20))?
            .with_reward_range(Some(-1.1), Some(1.0))
            .map(finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        spec.with_decision_interval(Duration::from_secs_f64(self.cfg.params.dt))
    }

    fn reset_state(&mut self) -> DoubleCartPoleState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| Self::sample_state(&self.cfg.params, &mut self.rng))
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<DoubleCartPoleState>,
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
            Some(state) => format!(
                "{ENV_NAME} x={:.6} x_dot={:.6} theta_1={:.6} theta_2={:.6} \
                 theta_1_dot={:.6} theta_2_dot={:.6}\n{}",
                state.x,
                state.x_dot,
                state.theta_1,
                state.theta_2,
                state.theta_1_dot,
                state.theta_2_dot,
                super::visual::position_strip(
                    state.x,
                    -self.cfg.params.x_threshold,
                    self.cfg.params.x_threshold,
                    'C',
                ),
            ),
            None => needs_reset_text(ENV_NAME),
        }
    }
}

impl Env for DoubleCartPoleEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = DoubleCartPoleConfig;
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
        let position = 2.0 * params.x_threshold as f32;
        let speed = params.max_cart_speed as f32;
        let angular = params.max_angular_speed as f32;
        Ok(Self {
            rng: seeded_rng(cfg.seed),
            cfg,
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![8],
                vec![
                    (-position, position),
                    (-speed, speed),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-angular, angular),
                    (-angular, angular),
                ],
            )?,
            state: None,
            ended: false,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let action = extract_continuous_action(&action, ENV_NAME)?;
        let state = self.state.ok_or_else(|| step_before_reset(ENV_NAME))?;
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
        let step = Self::step_lane(&self.cfg.params, state, &mut (), &[action], &mut self.rng)?;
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
        contract::decode_reset_request::<Self, DoubleCartPoleState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (pinned, tag) =
            contract::decode_reset_request::<Self, DoubleCartPoleState>(self, &options)?
                .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render_frame(
            &self.cfg.render_mode,
            ENV_NAME,
            super::RenderSize::AspectAtHeight { height: 400 },
            || self.render_text(),
            || {
                let state = self.state.ok_or_else(|| scene_before_reset(ENV_NAME))?;
                Ok(double_cart_pole_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

impl ParameterizedEnv for DoubleCartPoleEnv {
    type Params = DoubleCartPoleParams;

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
            Some(values) => DoubleCartPoleState::validate_values(Some(values), params),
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

impl LaneDynamics for DoubleCartPoleEnv {
    type Params = DoubleCartPoleParams;
    type State = DoubleCartPoleState;
    type Memory = ();
    type ActionElem = f32;

    const ENV_NAME: &'static str = ENV_NAME;
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[8];
    const OBSERVATION_LEN: usize = 8;
    // Scaled estimate, not a reference-host measurement: two-point fit against CartPoleSwingUp
    // (380) and Pendulum (56) on a cloud host, 2026-11-03.
    const LANE_STEP_NS: u64 = 580;

    fn validate_construction(params: &DoubleCartPoleParams) -> GymnasiumResult<()> {
        contract::validate_params_and_state::<DoubleCartPoleState>(params, None)
    }

    fn admit_action(_params: &DoubleCartPoleParams, action: &[f32]) -> GymnasiumResult<()> {
        super::lanes::admit_finite(ENV_NAME, 1, action)
    }

    fn sample_state(params: &DoubleCartPoleParams, rng: &mut StdRng) -> DoubleCartPoleState {
        let perturb = params.reset_perturbation;
        DoubleCartPoleState::new(
            draw_symmetric(rng, perturb),
            draw_symmetric(rng, perturb),
            draw_symmetric(rng, perturb),
            draw_symmetric(rng, perturb),
            draw_symmetric(rng, perturb),
            draw_symmetric(rng, perturb),
        )
    }

    fn step_lane(
        params: &DoubleCartPoleParams,
        state: DoubleCartPoleState,
        _memory: &mut (),
        action: &[f32],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<DoubleCartPoleState>> {
        let control = f64::from(action[0].clamp(-1.0, 1.0));
        let force = control * params.force_mag;
        let coefficients = Coefficients::new(params);
        let h = params.dt / INTEGRATION_SUBSTEPS as f64;
        let mut values = state.as_array();
        for _ in 0..INTEGRATION_SUBSTEPS {
            values = rk4_step(values, h, |y| coefficients.derivative(y, force));
        }
        let mut next = DoubleCartPoleState::from_array(values);
        next.theta_1 = wrap_angle(next.theta_1);
        next.theta_2 = wrap_angle(next.theta_2);
        next.x_dot = next
            .x_dot
            .clamp(-params.max_cart_speed, params.max_cart_speed);
        next.theta_1_dot = next
            .theta_1_dot
            .clamp(-params.max_angular_speed, params.max_angular_speed);
        next.theta_2_dot = next
            .theta_2_dot
            .clamp(-params.max_angular_speed, params.max_angular_speed);
        // Keep even the terminating observation inside the declared box.
        next.x = next
            .x
            .clamp(-2.0 * params.x_threshold, 2.0 * params.x_threshold);
        ensure_observable_state(
            ENV_NAME,
            &[
                ("x", next.x),
                ("x_dot", next.x_dot),
                ("theta_1", next.theta_1),
                ("theta_2", next.theta_2),
                ("theta_1_dot", next.theta_1_dot),
                ("theta_2_dot", next.theta_2_dot),
            ],
        )?;
        let terminated = next.x.abs() > params.x_threshold
            || next.theta_1.abs() > params.angle_threshold
            || next.theta_2.abs() > params.angle_threshold;
        Ok(LaneStep {
            state: next,
            reward: balance_reward(params, state, control),
            terminated,
        })
    }

    fn write_observation(
        _params: &DoubleCartPoleParams,
        state: &DoubleCartPoleState,
        out: &mut [f32],
    ) {
        write_f64_observation(out, state.observation_values());
    }

    fn frame_rate(_params: &DoubleCartPoleParams) -> u32 {
        (1.0 / FIXED_DT) as u32
    }

    fn scene(params: &DoubleCartPoleParams, state: &DoubleCartPoleState) -> Scene {
        double_cart_pole_scene(*state, params)
    }
}

/// The constant mass-matrix, Coriolis and gravity coefficients of one parameter set.
struct Coefficients {
    d1: f64,
    d2: f64,
    d3: f64,
    d4: f64,
    d5: f64,
    d6: f64,
    f1: f64,
    f2: f64,
}

impl Coefficients {
    fn new(params: &DoubleCartPoleParams) -> Self {
        let (m0, m1, m2) = (params.mass_cart, params.mass_pole_1, params.mass_pole_2);
        let (big_l1, big_l2) = (params.length_1, params.length_2);
        let (l1, l2) = (0.5 * big_l1, 0.5 * big_l2);
        // Uniform rods: inertia about each center of mass is m * L^2 / 12.
        let i1 = m1 * big_l1 * big_l1 / 12.0;
        let i2 = m2 * big_l2 * big_l2 / 12.0;
        Self {
            d1: m0 + m1 + m2,
            d2: m1 * l1 + m2 * big_l1,
            d3: m2 * l2,
            d4: m1 * l1 * l1 + m2 * big_l1 * big_l1 + i1,
            d5: m2 * big_l1 * l2,
            d6: m2 * l2 * l2 + i2,
            f1: (m1 * l1 + m2 * big_l1) * params.gravity,
            f2: m2 * l2 * params.gravity,
        }
    }

    /// Time derivative of `[x, theta_1, theta_2, x_dot, theta_1_dot, theta_2_dot]` under `force`.
    fn derivative(&self, y: &[f64; 6], force: f64) -> [f64; 6] {
        let [_, theta_1, theta_2, x_dot, theta_1_dot, theta_2_dot] = *y;
        let (sin_1, cos_1) = (theta_1.sin(), theta_1.cos());
        let (sin_2, cos_2) = (theta_2.sin(), theta_2.cos());
        let (sin_12, cos_12) = ((theta_1 - theta_2).sin(), (theta_1 - theta_2).cos());
        let mass = [
            [self.d1, self.d2 * cos_1, self.d3 * cos_2],
            [self.d2 * cos_1, self.d4, self.d5 * cos_12],
            [self.d3 * cos_2, self.d5 * cos_12, self.d6],
        ];
        let rhs = [
            force
                + self.d2 * sin_1 * theta_1_dot * theta_1_dot
                + self.d3 * sin_2 * theta_2_dot * theta_2_dot,
            self.f1 * sin_1 - self.d5 * sin_12 * theta_2_dot * theta_2_dot,
            self.f2 * sin_2 + self.d5 * sin_12 * theta_1_dot * theta_1_dot,
        ];
        let [x_ddot, theta_1_ddot, theta_2_ddot] = solve_3x3(mass, rhs);
        [
            x_dot,
            theta_1_dot,
            theta_2_dot,
            x_ddot,
            theta_1_ddot,
            theta_2_ddot,
        ]
    }
}

/// Solve `a * x = b` for a nonsingular 3x3 `a` by Cramer's rule. The double cart-pole mass matrix
/// is symmetric positive definite for every admitted parameter set, so the determinant is positive.
fn solve_3x3(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let det3 = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let determinant = det3(a);
    let mut solution = [0.0; 3];
    for (column, slot) in solution.iter_mut().enumerate() {
        let mut replaced = a;
        for row in 0..3 {
            replaced[row][column] = b[row];
        }
        *slot = det3(replaced) / determinant;
    }
    solution
}

/// The reward of the pre-step state and effort: mean pole uprightness, less a centering and an
/// effort cost. While both poles are within the default threshold it stays above 0.8.
fn balance_reward(params: &DoubleCartPoleParams, state: DoubleCartPoleState, control: f64) -> f32 {
    // Clamped so the reward stays in range from any state, even one past a threshold.
    let centered_x = (state.x / params.x_threshold).clamp(-1.0, 1.0);
    let reward = f64::midpoint(state.theta_1.cos(), state.theta_2.cos())
        - 0.05 * centered_x * centered_x
        - 0.001 * control * control;
    reward as f32
}

/// Draw the double cart-pole world with room for every accepted cart position and both poles at
/// full length in any direction.
fn double_cart_pole_scene(state: DoubleCartPoleState, params: &DoubleCartPoleParams) -> Scene {
    double_cart_pole_scene_from_trig(
        state.x,
        [state.theta_1.cos() as f32, state.theta_1.sin() as f32],
        [state.theta_2.cos() as f32, state.theta_2.sin() as f32],
        params,
    )
}

fn double_cart_pole_scene_from_trig(
    x: f64,
    trig_1: [f32; 2],
    trig_2: [f32; 2],
    params: &DoubleCartPoleParams,
) -> Scene {
    let reach = (params.length_1 + params.length_2) as f32;
    // World meters are scaled so both poles at full reach fit above or below the pivot, and the
    // frame is widened (in the same units) until every accepted cart position and its poles fit.
    // A terminating cart past the track edge is drawn at the frame edge.
    let scale = 0.85 / reach;
    let half_width = (params.x_threshold as f32 + reach) * scale / 0.98;
    let cart_half_width = 0.12 * scale;
    let cart_height = 0.12 * scale;
    let cart_x = (x as f32 * scale / half_width).clamp(-0.98, 0.98);
    let cart_y = -0.05_f32;
    let pivot_y = cart_y + cart_height / 2.0;
    let joint_x = cart_x + params.length_1 as f32 * scale * trig_1[1] / half_width;
    let joint_y = pivot_y + params.length_1 as f32 * scale * trig_1[0];
    let tip_x = joint_x + params.length_2 as f32 * scale * trig_2[1] / half_width;
    let tip_y = joint_y + params.length_2 as f32 * scale * trig_2[0];
    let track_edge = params.x_threshold as f32 * scale / half_width;
    let stroke = 0.03 / half_width;

    Scene {
        primitives: vec![
            Primitive::Line {
                x1: -track_edge,
                y1: cart_y,
                x2: track_edge,
                y2: cart_y,
                width: 0.01,
                color: super::visual::TRACK_GREY,
            },
            Primitive::Rect {
                x: cart_x,
                y: cart_y,
                width: 2.0 * cart_half_width / half_width,
                height: cart_height,
                color: super::visual::BODY_BLUE,
            },
            Primitive::Line {
                x1: cart_x,
                y1: pivot_y,
                x2: joint_x,
                y2: joint_y,
                width: stroke,
                color: super::visual::ACCENT_ORANGE,
            },
            Primitive::Line {
                x1: joint_x,
                y1: joint_y,
                x2: tip_x,
                y2: tip_y,
                width: stroke,
                color: super::visual::GOAL_GREEN,
            },
            Primitive::Circle {
                x: joint_x,
                y: joint_y,
                radius: 0.6 * stroke,
                color: super::visual::PIVOT_DARK,
            },
        ],
        aspect_ratio: half_width,
    }
}

/// Stateless scene adapter for consumers that hold only the double cart-pole observation and
/// parameters.
#[must_use]
pub fn scene_from_observation(obs: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    if obs.len() != 8 || obs.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let params = match params {
        Some(values) => DoubleCartPoleParams::from_values_checked(values).ok()?,
        None => DoubleCartPoleParams::default(),
    };
    let [x, x_dot, cos_1, sin_1, cos_2, sin_2, omega_1, omega_2] =
        <[f32; 8]>::try_from(obs).ok()?;
    let unit = |cos: f32, sin: f32| (cos.hypot(sin) - 1.0).abs() <= 2.0e-6;
    let angular = params.max_angular_speed as f32;
    if x.abs() > (2.0 * params.x_threshold) as f32
        || x_dot.abs() > params.max_cart_speed as f32
        || omega_1.abs() > angular
        || omega_2.abs() > angular
        || !unit(cos_1, sin_1)
        || !unit(cos_2, sin_2)
    {
        return None;
    }
    Some(double_cart_pole_scene_from_trig(
        f64::from(x),
        [cos_1, sin_1],
        [cos_2, sin_2],
        &params,
    ))
}

/// Register [`DoubleCartPoleEnv`] in `registry` under [`DoubleCartPoleEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the canonical ID is already registered in
/// `registry` as an ID or alias.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<DoubleCartPoleEnv>(DoubleCartPoleEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(state: DoubleCartPoleState) -> DoubleCartPoleEnv {
        let mut env =
            DoubleCartPoleEnv::new(DoubleCartPoleConfig::default().with_initial_state(state))
                .expect("valid DoubleCartPole test state");
        env.reset().expect("reset DoubleCartPole fixture");
        env
    }

    #[test]
    fn reset_starts_near_upright_rest_and_is_seeded() {
        let mut first = DoubleCartPoleEnv::new(DoubleCartPoleConfig::default().with_seed(81))
            .expect("first seeded DoubleCartPole environment");
        let mut second = DoubleCartPoleEnv::new(DoubleCartPoleConfig::default().with_seed(81))
            .expect("second seeded DoubleCartPole environment");
        let a = first.reset().expect("first seeded reset");
        let b = second.reset().expect("second seeded reset");
        assert_eq!(a.observation, b.observation);
        let state = first.state().expect("state after seeded reset");
        for value in state.as_array() {
            assert!(value.abs() <= DEFAULT_RESET_PERTURBATION);
        }
    }

    #[test]
    fn upright_rest_is_an_equilibrium_and_signed_force_pushes_the_cart() {
        let rest = DoubleCartPoleState::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut idle = env(rest);
        idle.step(DoubleCartPoleEnv::action(0.0).expect("zero action"))
            .expect("idle step");
        assert_eq!(idle.state(), Some(rest));

        let mut positive = env(rest);
        let mut negative = env(rest);
        positive
            .step(DoubleCartPoleEnv::action(1.0).expect("positive action"))
            .expect("positive step");
        negative
            .step(DoubleCartPoleEnv::action(-1.0).expect("negative action"))
            .expect("negative step");
        let pushed = positive.state().expect("positive state");
        assert!(pushed.x > 0.0);
        // Accelerating the cart right tips the poles left.
        assert!(pushed.theta_1 < 0.0);
        assert!(negative.state().expect("negative state").x < 0.0);
    }

    #[test]
    fn falling_pole_terminates_and_bounds_hold() {
        let params = DoubleCartPoleParams::default();
        let state = DoubleCartPoleState::new(0.0, 0.0, 0.49, 0.49, 20.0, 20.0);
        let step = <DoubleCartPoleEnv as LaneDynamics>::step_lane(
            &params,
            state,
            &mut (),
            &[0.0],
            &mut seeded_rng(Some(1)),
        )
        .expect("valid step");
        assert!(step.terminated);
        assert!(step.state.theta_1_dot.abs() <= params.max_angular_speed);
        assert!(step.state.theta_2_dot.abs() <= params.max_angular_speed);
    }

    #[test]
    fn upright_is_rewarded_more_than_leaning_and_effort_costs() {
        let params = DoubleCartPoleParams::default();
        let upright = DoubleCartPoleState::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let leaning = DoubleCartPoleState::new(0.0, 0.0, 0.3, -0.2, 0.0, 0.0);
        assert_eq!(balance_reward(&params, upright, 0.0), 1.0);
        assert!(balance_reward(&params, leaning, 0.0) < 1.0);
        assert!(balance_reward(&params, upright, 1.0) < 1.0);
    }

    #[test]
    fn invalid_action_and_reset_leave_state_and_parameters_unchanged() {
        let mut env = env(DoubleCartPoleState::new(0.0, 0.0, 0.1, 0.0, 0.0, 0.0));
        let before_state = env.state();
        let before_params = *env.params();
        let bad_action = super::super::actions::continuous_action(f32::NAN)
            .expect("construct the intentionally non-finite action fixture");
        assert!(matches!(
            env.step(bad_action),
            Err(GymnasiumError::ValueError(_))
        ));
        assert_eq!(env.state(), before_state);
        let reset = ResetOptions::default().with_initial_state(vec![0.0, 0.0, 9.0, 0.0, 0.0, 0.0]);
        assert!(env.reset_with(reset).is_err());
        assert_eq!(env.state(), before_state);
        assert_eq!(*env.params(), before_params);
    }

    #[test]
    fn solver_inverts_a_known_system() {
        let a = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 2.0]];
        let x = [1.0, -2.0, 0.5];
        let b = [
            a[0][0] * x[0] + a[0][1] * x[1] + a[0][2] * x[2],
            a[1][0] * x[0] + a[1][1] * x[1] + a[1][2] * x[2],
            a[2][0] * x[0] + a[2][1] * x[1] + a[2][2] * x[2],
        ];
        for (solved, expected) in solve_3x3(a, b).into_iter().zip(x) {
            assert!((solved - expected).abs() < 1.0e-12);
        }
    }

    #[test]
    fn stateless_scene_rejects_malformed_inputs_and_replays_the_render() {
        assert!(scene_from_observation(&[0.0; 7], None).is_none());
        assert!(scene_from_observation(&[0.0; 8], Some(&[])).is_none());
        let mut nonunit = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        assert!(scene_from_observation(&nonunit, None).is_some());
        nonunit[4] = 0.5;
        assert!(scene_from_observation(&nonunit, None).is_none());

        let mut env = DoubleCartPoleEnv::new(
            DoubleCartPoleConfig::default()
                .with_render_mode(RenderMode::Scene)
                .with_seed(4),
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
