//! Continuous-action cart-pole swing-up with a fixed-step, double-precision host solver.
//!
//! `theta == 0` is upright and `theta == pi` hangs down. A fourth-order Runge-Kutta step split
//! into four fixed substeps integrates the coupled cart and pole equations accurately against the
//! mass-matrix equations. The fixed integration interval is part of the spec; no parameter update
//! can silently change the published frame rate.

use std::f64::consts::PI;
use std::time::Duration;

use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParamField, ParamKind,
    ParamMutability, ParamSchema, ParameterizedEnv, Registry, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use super::contract::{self, ClassicState};
use super::lanes::{LaneDynamics, LaneStep};
use super::{
    ContinuousAction, Observation, extract_continuous_action, finish_spec, impl_classic_config,
    needs_reset_text, observation, render_frame, scene_before_reset, seeded_rng, step_before_reset,
    write_f64_observation,
};

/// Canonical registry ID for the cart-pole swing-up environment.
pub const CART_POLE_SWING_UP_ID: &str = "rs/classic_control/cart_pole_swing_up";
/// Episode limit applied by the registry wrapper; the bare environment does not truncate.
pub const CART_POLE_SWING_UP_MAX_EPISODE_STEPS: u64 = 500;

const DEFAULT_GRAVITY: f64 = 9.8;
const DEFAULT_MASS_CART: f64 = 1.0;
const DEFAULT_MASS_POLE: f64 = 0.1;
const DEFAULT_LENGTH: f64 = 0.5;
const DEFAULT_FORCE_MAG: f64 = 10.0;
const DEFAULT_RESET_PERTURBATION: f64 = 0.05;
const FIXED_DT: f64 = 0.02;
const DEFAULT_X_THRESHOLD: f64 = 2.4;
const DEFAULT_MAX_CART_SPEED: f64 = 10.0;
const DEFAULT_MAX_ANGULAR_SPEED: f64 = 15.0;
const INTEGRATION_SUBSTEPS: usize = 4;

const PARAM_FIELDS: &[ParamField] = &[
    ParamField::new("gravity", ParamKind::F64, DEFAULT_GRAVITY, (1.0, 20.0))
        .with_default_range(5.0, 15.0)
        .with_doc("gravitational acceleration"),
    ParamField::new("mass_cart", ParamKind::F64, DEFAULT_MASS_CART, (0.5, 5.0))
        .with_default_range(0.5, 2.0)
        .with_doc("cart mass"),
    ParamField::new("mass_pole", ParamKind::F64, DEFAULT_MASS_POLE, (0.05, 1.0))
        .with_default_range(0.05, 0.5)
        .with_doc("pole mass"),
    ParamField::new("length", ParamKind::F64, DEFAULT_LENGTH, (0.25, 1.0))
        .with_default_range(0.25, 0.75)
        .with_doc("distance from pivot to pole center of mass"),
    ParamField::new("force_mag", ParamKind::F64, DEFAULT_FORCE_MAG, (1.0, 30.0))
        .with_default_range(5.0, 20.0)
        .with_doc("force magnitude applied by unit actions"),
    ParamField::new(
        "reset_perturbation",
        ParamKind::F64,
        DEFAULT_RESET_PERTURBATION,
        (0.0, 0.1),
    )
    .with_default_range(0.01, 0.08)
    .with_doc("half-width of the small reset perturbations around hanging rest"),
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
        (1.0, 20.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(5.0, 18.0)
    .with_doc("pole angular-velocity clamp and observation-space bound"),
];

/// Physical parameters and observation limits for [`CartPoleSwingUpEnv`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartPoleSwingUpParams {
    /// Gravitational acceleration, in world units per second squared.
    pub gravity: f64,
    /// Cart mass, in kilograms.
    pub mass_cart: f64,
    /// Pole mass, in kilograms.
    pub mass_pole: f64,
    /// Distance from the pivot to the pole center of mass, in meters.
    pub length: f64,
    /// Force magnitude applied by unit-magnitude actions, in newtons.
    pub force_mag: f64,
    /// Half-width of the position and angle perturbations around hanging rest.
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

impl Default for CartPoleSwingUpParams {
    fn default() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY,
            mass_cart: DEFAULT_MASS_CART,
            mass_pole: DEFAULT_MASS_POLE,
            length: DEFAULT_LENGTH,
            force_mag: DEFAULT_FORCE_MAG,
            reset_perturbation: DEFAULT_RESET_PERTURBATION,
            dt: FIXED_DT,
            x_threshold: DEFAULT_X_THRESHOLD,
            max_cart_speed: DEFAULT_MAX_CART_SPEED,
            max_angular_speed: DEFAULT_MAX_ANGULAR_SPEED,
        }
    }
}

impl EnvParams for CartPoleSwingUpParams {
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
            self.mass_pole,
            self.length,
            self.force_mag,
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
            mass_pole: values[2],
            length: values[3],
            force_mag: values[4],
            reset_perturbation: values[5],
            dt: values[6],
            x_threshold: values[7],
            max_cart_speed: values[8],
            max_angular_speed: values[9],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        if self.dt != FIXED_DT {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "CartPoleSwingUp dt is fixed at {FIXED_DT}, got {}",
                self.dt
            )));
        }
        Ok(())
    }
}

/// Physical cart and pole state; angles are in radians and positions in meters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartPoleSwingUpState {
    /// Cart position along the track, in meters.
    pub x: f64,
    /// Cart velocity, in meters per second.
    pub x_dot: f64,
    /// Pole angle from upright. Reset states accept the inclusive `[-pi, pi]` range; steps wrap
    /// to `[-pi, pi)`.
    pub theta: f64,
    /// Pole angular velocity, in radians per second.
    pub theta_dot: f64,
}

impl CartPoleSwingUpState {
    /// Store a state without validating its values. The environment accepts cart positions in
    /// `[-x_threshold, x_threshold]`, cart velocities in `[-max_cart_speed, max_cart_speed]`,
    /// angles in `[-pi, pi]`, and angular velocities in
    /// `[-max_angular_speed, max_angular_speed]`; it validates a state when the environment
    /// admits it.
    #[must_use]
    pub const fn new(x: f64, x_dot: f64, theta: f64, theta_dot: f64) -> Self {
        Self {
            x,
            x_dot,
            theta,
            theta_dot,
        }
    }

    /// The observation tensor `[x, x_dot, cos theta, sin theta, theta_dot]` of this state, narrowed
    /// to `f32`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always the five values passed, so this does not fail in practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        observation([
            self.x,
            self.x_dot,
            self.theta.cos(),
            self.theta.sin(),
            self.theta_dot,
        ])
    }
}

impl ClassicState for CartPoleSwingUpState {
    type Params = CartPoleSwingUpParams;
    const ENV_NAME: &'static str = "CartPoleSwingUp";
    const FIELD_NAMES: &'static [&'static str] = &["x", "x_dot", "theta", "theta_dot"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [x, x_dot, theta, theta_dot] = values else {
            return None;
        };
        Some(Self::new(*x, *x_dot, *theta, *theta_dot))
    }

    fn validate(&self, params: &CartPoleSwingUpParams) -> GymnasiumResult<()> {
        super::validate_state_field(
            "CartPoleSwingUp",
            "x",
            self.x,
            -params.x_threshold..=params.x_threshold,
        )?;
        super::validate_state_field(
            "CartPoleSwingUp",
            "x_dot",
            self.x_dot,
            -params.max_cart_speed..=params.max_cart_speed,
        )?;
        super::validate_state_field("CartPoleSwingUp", "theta", self.theta, -PI..=PI)?;
        super::validate_state_field(
            "CartPoleSwingUp",
            "theta_dot",
            self.theta_dot,
            -params.max_angular_speed..=params.max_angular_speed,
        )
    }
}

/// Seed, rendering and initial-state choices for [`CartPoleSwingUpEnv`].
#[derive(Clone, Debug, Default)]
pub struct CartPoleSwingUpConfig {
    /// Seed for the environment's reproducible reset stream.
    pub seed: Option<u64>,
    /// Output mode used by [`Env::render`].
    pub render_mode: RenderMode,
    /// Optional state used on construction and ordinary reset.
    pub initial_state: Option<CartPoleSwingUpState>,
    /// Physical parameters and state domains for this environment.
    pub params: CartPoleSwingUpParams,
}

impl CartPoleSwingUpConfig {
    /// Replace the configured physical parameters.
    #[must_use]
    pub fn with_params(mut self, params: CartPoleSwingUpParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(
    CartPoleSwingUpConfig,
    CartPoleSwingUpState,
    CartPoleSwingUpParams
);

/// Continuous-action cart-pole swing-up environment.
#[derive(Debug)]
pub struct CartPoleSwingUpEnv {
    cfg: CartPoleSwingUpConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<CartPoleSwingUpState>,
    /// Set by a terminating step and cleared by reset: the episode has ended and further steps
    /// absorb (reward 0, state held, `terminated` again).
    ended: bool,
}

impl CartPoleSwingUpEnv {
    /// Copy of the current state, or `None` before the first successful reset.
    #[must_use]
    pub const fn state(&self) -> Option<CartPoleSwingUpState> {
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
        EnvSpec::new_rs(CART_POLE_SWING_UP_ID, std::any::type_name::<Self>())?
            .with_max_episode_steps(CART_POLE_SWING_UP_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(20))?
            .with_reward_range(Some(-20.0), Some(1.0))
            .map(finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        spec.with_decision_interval(Duration::from_secs_f64(self.cfg.params.dt))
    }

    fn reset_state(&mut self) -> CartPoleSwingUpState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| Self::sample_state(&self.cfg.params, &mut self.rng))
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<CartPoleSwingUpState>,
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
                "CartPoleSwingUp x={:.6} x_dot={:.6} theta={:.6} theta_dot={:.6}\n{}",
                state.x,
                state.x_dot,
                state.theta,
                state.theta_dot,
                super::visual::cart_pole_strip(
                    state.into_cart_pole(),
                    &cart_pole_visual_params(&self.cfg.params)
                ),
            ),
            None => needs_reset_text("CartPoleSwingUp"),
        }
    }
}

impl Env for CartPoleSwingUpEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = CartPoleSwingUpConfig;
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
        Ok(Self {
            rng: seeded_rng(cfg.seed),
            cfg,
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![5],
                vec![
                    (
                        -(2.0 * params.x_threshold as f32),
                        2.0 * params.x_threshold as f32,
                    ),
                    (
                        -(params.max_cart_speed as f32),
                        params.max_cart_speed as f32,
                    ),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (
                        -(params.max_angular_speed as f32),
                        params.max_angular_speed as f32,
                    ),
                ],
            )?,
            state: None,
            ended: false,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let action = extract_continuous_action(&action, "CartPoleSwingUp")?;
        let state = self
            .state
            .ok_or_else(|| step_before_reset("CartPoleSwingUp"))?;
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
        contract::decode_reset_request::<Self, CartPoleSwingUpState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (pinned, tag) =
            contract::decode_reset_request::<Self, CartPoleSwingUpState>(self, &options)?
                .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render_frame(
            &self.cfg.render_mode,
            "CartPoleSwingUp",
            super::RenderSize::Fixed {
                width: 600,
                height: 400,
            },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| scene_before_reset("CartPoleSwingUp"))?;
                Ok(cart_pole_swing_up_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

impl ParameterizedEnv for CartPoleSwingUpEnv {
    type Params = CartPoleSwingUpParams;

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
            Some(values) => CartPoleSwingUpState::validate_values(Some(values), params),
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

impl LaneDynamics for CartPoleSwingUpEnv {
    type Params = CartPoleSwingUpParams;
    type State = CartPoleSwingUpState;
    type Memory = ();
    type ActionElem = f32;

    const ENV_NAME: &'static str = "CartPoleSwingUp";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[5];
    const OBSERVATION_LEN: usize = 5;
    const LANE_STEP_NS: u64 = 380;

    fn validate_construction(params: &CartPoleSwingUpParams) -> GymnasiumResult<()> {
        contract::validate_params_and_state::<CartPoleSwingUpState>(params, None)
    }

    fn admit_action(_params: &CartPoleSwingUpParams, action: &[f32]) -> GymnasiumResult<()> {
        super::lanes::admit_finite("CartPoleSwingUp", 1, action)
    }

    fn sample_state(params: &CartPoleSwingUpParams, rng: &mut StdRng) -> CartPoleSwingUpState {
        let perturb = params.reset_perturbation;
        CartPoleSwingUpState::new(
            draw_symmetric(rng, perturb),
            draw_symmetric(rng, perturb),
            wrap_angle(PI + draw_symmetric(rng, perturb)),
            draw_symmetric(rng, perturb),
        )
    }

    fn step_lane(
        params: &CartPoleSwingUpParams,
        state: CartPoleSwingUpState,
        _memory: &mut (),
        action: &[f32],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<CartPoleSwingUpState>> {
        let control = f64::from(action[0].clamp(-1.0, 1.0));
        let force = control * params.force_mag;
        let mut next = state;
        let h = params.dt / INTEGRATION_SUBSTEPS as f64;
        for _ in 0..INTEGRATION_SUBSTEPS {
            next = rk4_step(params, next, force, h);
        }
        next.theta = wrap_angle(next.theta);
        next.x_dot = next
            .x_dot
            .clamp(-params.max_cart_speed, params.max_cart_speed);
        next.theta_dot = next
            .theta_dot
            .clamp(-params.max_angular_speed, params.max_angular_speed);
        // Keep even the terminating observation inside the declared box.
        next.x = next
            .x
            .clamp(-2.0 * params.x_threshold, 2.0 * params.x_threshold);
        for (field, value) in [
            ("x", next.x),
            ("x_dot", next.x_dot),
            ("theta", next.theta),
            ("theta_dot", next.theta_dot),
        ] {
            if !(value as f32).is_finite() {
                return Err(GymnasiumError::EnvLifecycleError(format!(
                    "CartPoleSwingUp step produced a non-finite {field} value"
                )));
            }
        }
        let terminated = next.x.abs() > params.x_threshold;
        let reward = swing_up_reward(params, state, control);
        Ok(LaneStep {
            state: next,
            reward,
            terminated,
        })
    }

    fn write_observation(
        _params: &CartPoleSwingUpParams,
        state: &CartPoleSwingUpState,
        out: &mut [f32],
    ) {
        write_f64_observation(
            out,
            [
                state.x,
                state.x_dot,
                state.theta.cos(),
                state.theta.sin(),
                state.theta_dot,
            ],
        );
    }

    fn frame_rate(_params: &CartPoleSwingUpParams) -> u32 {
        (1.0 / FIXED_DT) as u32
    }

    fn scene(params: &CartPoleSwingUpParams, state: &CartPoleSwingUpState) -> Scene {
        cart_pole_swing_up_scene(*state, params)
    }
}

impl CartPoleSwingUpState {
    fn into_cart_pole(self) -> super::cart_pole::CartPoleState {
        super::cart_pole::CartPoleState::new(self.x, self.x_dot, self.theta, self.theta_dot)
    }
}

fn draw_symmetric(rng: &mut StdRng, bound: f64) -> f64 {
    use rand::RngExt;

    if bound == 0.0 {
        0.0
    } else {
        rng.random_range(-bound..bound)
    }
}

fn wrap_angle(theta: f64) -> f64 {
    (theta + PI).rem_euclid(2.0 * PI) - PI
}

#[derive(Clone, Copy)]
struct Derivative {
    x_dot: f64,
    x_ddot: f64,
    theta_dot: f64,
    theta_ddot: f64,
}

fn derivative(
    params: &CartPoleSwingUpParams,
    state: CartPoleSwingUpState,
    force: f64,
) -> Derivative {
    let sin = state.theta.sin();
    let cos = state.theta.cos();
    let pole_mass_length = params.mass_pole * params.length;
    // A uniform rod of length 2*length has pivot inertia 4/3*m*length^2.
    let pivot_inertia = (4.0 / 3.0) * params.mass_pole * params.length * params.length;
    let denominator = params.mass_cart + params.mass_pole
        - pole_mass_length * pole_mass_length * cos * cos / pivot_inertia;
    // Eliminating angular acceleration from the 2x2 mass matrix contributes
    // `coupling * pole_rhs / inertia = 3/4 * m * g * sin(theta) * cos(theta)`.
    let x_ddot = (force + pole_mass_length * state.theta_dot * state.theta_dot * sin
        - 0.75 * params.mass_pole * params.gravity * sin * cos)
        / denominator;
    let theta_ddot = (params.mass_pole * params.gravity * params.length * sin
        - pole_mass_length * x_ddot * cos)
        / pivot_inertia;
    Derivative {
        x_dot: state.x_dot,
        x_ddot,
        theta_dot: state.theta_dot,
        theta_ddot,
    }
}

fn shifted(state: CartPoleSwingUpState, d: Derivative, scale: f64) -> CartPoleSwingUpState {
    CartPoleSwingUpState::new(
        state.x + scale * d.x_dot,
        state.x_dot + scale * d.x_ddot,
        state.theta + scale * d.theta_dot,
        state.theta_dot + scale * d.theta_ddot,
    )
}

fn rk4_step(
    params: &CartPoleSwingUpParams,
    state: CartPoleSwingUpState,
    force: f64,
    h: f64,
) -> CartPoleSwingUpState {
    let k1 = derivative(params, state, force);
    let k2 = derivative(params, shifted(state, k1, h * 0.5), force);
    let k3 = derivative(params, shifted(state, k2, h * 0.5), force);
    let k4 = derivative(params, shifted(state, k3, h), force);
    let sum = |a: f64, b: f64, c: f64, d: f64| h * (a + 2.0 * b + 2.0 * c + d) / 6.0;
    CartPoleSwingUpState::new(
        state.x + sum(k1.x_dot, k2.x_dot, k3.x_dot, k4.x_dot),
        state.x_dot + sum(k1.x_ddot, k2.x_ddot, k3.x_ddot, k4.x_ddot),
        state.theta + sum(k1.theta_dot, k2.theta_dot, k3.theta_dot, k4.theta_dot),
        state.theta_dot + sum(k1.theta_ddot, k2.theta_ddot, k3.theta_ddot, k4.theta_ddot),
    )
}

fn swing_up_reward(
    params: &CartPoleSwingUpParams,
    state: CartPoleSwingUpState,
    control: f64,
) -> f32 {
    let centered_x = state.x / params.x_threshold;
    let reward = state.theta.cos()
        - 0.1 * centered_x * centered_x
        - 0.01 * state.x_dot * state.x_dot
        - 0.001 * state.theta_dot * state.theta_dot
        - 0.001 * control * control;
    reward as f32
}

fn cart_pole_visual_params(
    params: &CartPoleSwingUpParams,
) -> super::cart_pole_params::CartPoleParams {
    super::cart_pole_params::CartPoleParams {
        gravity: params.gravity,
        mass_cart: params.mass_cart,
        mass_pole: params.mass_pole,
        length: params.length,
        force_mag: params.force_mag,
        x_threshold: params.x_threshold,
        ..super::cart_pole_params::CartPoleParams::default()
    }
}

/// Draw the swing-up world with room for every accepted cart position, the longest pole and its
/// stroke. The legacy CartPole scene intentionally keeps its original threshold-to-edge mapping;
/// SwingUp has terminating observations beyond that threshold and needs its own view.
fn cart_pole_swing_up_scene(state: CartPoleSwingUpState, params: &CartPoleSwingUpParams) -> Scene {
    cart_pole_swing_up_scene_from_trig(
        state.x,
        state.theta.cos() as f32,
        state.theta.sin() as f32,
        params,
    )
}

fn cart_pole_swing_up_scene_from_trig(
    x: f64,
    cos: f32,
    sin: f32,
    params: &CartPoleSwingUpParams,
) -> Scene {
    let cart_half_width = 0.12_f32;
    let pole_len = (params.length as f32).clamp(0.02, 0.9);
    let maximum_extent = 2.0 * params.x_threshold as f32 + pole_len;
    // Scene line widths are normalized units; reserve the pole's half-stroke and a small
    // pixel-edge margin at the most distant accepted position.
    let half_width = maximum_extent / (1.0 - 0.02);
    let cart_x = (x as f32 / half_width).clamp(-1.0, 1.0);
    let cart_y = -0.1_f32;
    let cart_height = 0.14_f32;
    let pivot_y = cart_y + cart_height / 2.0;
    let tip_x = cart_x + pole_len * sin / half_width;
    let tip_y = pivot_y + pole_len * cos;
    let track_edge = params.x_threshold as f32 / half_width;

    Scene {
        primitives: vec![
            gymnasium_core::Primitive::Line {
                x1: -track_edge,
                y1: cart_y,
                x2: track_edge,
                y2: cart_y,
                width: 0.01,
                color: super::visual::TRACK_GREY,
            },
            gymnasium_core::Primitive::Rect {
                x: cart_x,
                y: cart_y,
                width: 2.0 * cart_half_width / half_width,
                height: cart_height,
                color: super::visual::BODY_BLUE,
            },
            gymnasium_core::Primitive::Line {
                x1: cart_x,
                y1: pivot_y,
                x2: tip_x,
                y2: tip_y,
                width: 0.03 / half_width,
                color: super::visual::ACCENT_ORANGE,
            },
        ],
        aspect_ratio: half_width,
    }
}

/// Stateless scene adapter for consumers that hold only the swing-up observation and parameters.
#[must_use]
pub fn scene_from_observation(obs: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    if obs.len() != 5 || obs.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let params = match params {
        Some(values) => CartPoleSwingUpParams::from_values_checked(values).ok()?,
        None => CartPoleSwingUpParams::default(),
    };
    let [x, x_dot, cos, sin, theta_dot] = <[f32; 5]>::try_from(obs).ok()?;
    let trig_norm = cos.hypot(sin);
    let max_position = (2.0 * params.x_threshold) as f32;
    if x.abs() > max_position
        || x_dot.abs() > params.max_cart_speed as f32
        || theta_dot.abs() > params.max_angular_speed as f32
        || (trig_norm - 1.0).abs() > 2.0e-6
    {
        return None;
    }
    Some(cart_pole_swing_up_scene_from_trig(
        f64::from(x),
        cos,
        sin,
        &params,
    ))
}

/// Register [`CartPoleSwingUpEnv`] in `registry` under [`CartPoleSwingUpEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the canonical ID is already registered in
/// `registry` as an ID or alias.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<CartPoleSwingUpEnv>(CartPoleSwingUpEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(state: CartPoleSwingUpState) -> CartPoleSwingUpEnv {
        CartPoleSwingUpEnv::new(CartPoleSwingUpConfig::default().with_initial_state(state))
            .expect("valid CartPoleSwingUp test state")
    }

    #[test]
    fn reset_starts_near_downward_rest_and_is_seeded() {
        let first = CartPoleSwingUpEnv::new(CartPoleSwingUpConfig::default().with_seed(81))
            .expect("first seeded CartPoleSwingUp environment");
        let second = CartPoleSwingUpEnv::new(CartPoleSwingUpConfig::default().with_seed(81))
            .expect("second seeded CartPoleSwingUp environment");
        let mut first = first;
        let mut second = second;
        let a = first.reset().expect("first seeded CartPoleSwingUp reset");
        let b = second.reset().expect("second seeded CartPoleSwingUp reset");
        assert_eq!(a.observation, b.observation);
        let state = first.state().expect("state after seeded reset");
        assert!((state.theta.abs() - PI).abs() <= DEFAULT_RESET_PERTURBATION);
        assert!(state.x.abs() <= DEFAULT_RESET_PERTURBATION);
        assert!(state.x_dot.abs() <= DEFAULT_RESET_PERTURBATION);
        assert!(state.theta_dot.abs() <= DEFAULT_RESET_PERTURBATION);
    }

    #[test]
    fn reset_option_overrides_configured_initial_state_then_config_state_is_reused() {
        let configured = CartPoleSwingUpState::new(-0.1, 0.2, -0.3, 0.4);
        let requested = CartPoleSwingUpState::new(0.4, -0.2, 0.5, -0.1);
        let mut env = CartPoleSwingUpEnv::new(
            CartPoleSwingUpConfig::default()
                .with_seed(17)
                .with_initial_state(configured),
        )
        .expect("valid configured initial state");

        env.reset_with(ResetOptions::default().with_initial_state(vec![
            requested.x,
            requested.x_dot,
            requested.theta,
            requested.theta_dot,
        ]))
        .expect("valid requested initial state");
        assert_eq!(env.state(), Some(requested));

        env.reset().expect("reset to configured initial state");
        assert_eq!(env.state(), Some(configured));
    }

    #[test]
    fn signed_force_moves_the_cart_in_the_expected_direction() {
        let state = CartPoleSwingUpState::new(0.0, 0.0, PI, 0.0);
        let mut positive = env(state);
        let mut negative = env(state);
        positive.reset().expect("reset positive-force fixture");
        negative.reset().expect("reset negative-force fixture");
        positive
            .step(CartPoleSwingUpEnv::action(1.0).expect("valid positive-force action"))
            .expect("step positive-force fixture");
        negative
            .step(CartPoleSwingUpEnv::action(-1.0).expect("valid negative-force action"))
            .expect("step negative-force fixture");
        assert!(positive.state().expect("positive-force state").x > 0.0);
        assert!(negative.state().expect("negative-force state").x < 0.0);
    }

    #[test]
    fn speed_and_position_bounds_hold_and_track_exit_terminates() {
        use rand::SeedableRng;

        let params = CartPoleSwingUpParams::default();
        let mut lane_rng = StdRng::seed_from_u64(2);
        let mut state = CartPoleSwingUpState::new(2.39, 10.0, 0.0, 15.0);
        let result = <CartPoleSwingUpEnv as LaneDynamics>::step_lane(
            &params,
            state,
            &mut (),
            &[1.0],
            &mut lane_rng,
        )
        .expect("valid bounded dynamics step");
        state = result.state;
        assert!(result.terminated);
        assert!(state.x.abs() <= 2.0 * params.x_threshold);
        assert!(state.x_dot.abs() <= params.max_cart_speed);
        assert!(state.theta_dot.abs() <= params.max_angular_speed);
    }

    #[test]
    fn upright_is_rewarded_more_than_hanging_and_effort_cost_is_finite() {
        let params = CartPoleSwingUpParams::default();
        let upright = swing_up_reward(&params, CartPoleSwingUpState::new(0.0, 0.0, 0.0, 0.0), 0.0);
        let hanging = swing_up_reward(&params, CartPoleSwingUpState::new(0.0, 0.0, PI, 0.0), 0.0);
        let effort = swing_up_reward(&params, CartPoleSwingUpState::new(0.0, 0.0, 0.0, 0.0), 1.0);
        assert_eq!(upright, 1.0);
        assert!(upright > hanging);
        assert!(effort < upright);
        assert!(effort.is_finite());
    }

    #[test]
    fn invalid_action_and_reset_leave_state_and_parameters_unchanged() {
        let mut env = env(CartPoleSwingUpState::new(0.0, 0.0, PI, 0.0));
        env.reset().expect("reset invalid-action fixture");
        let before_state = env.state();
        let before_params = *env.params();
        let bad_action = super::super::actions::continuous_action(f32::NAN)
            .expect("construct the intentionally non-finite action fixture");
        assert!(matches!(
            env.step(bad_action),
            Err(GymnasiumError::ValueError(_))
        ));
        assert_eq!(env.state(), before_state);
        let reset = ResetOptions::default().with_initial_state(vec![0.0, 0.0, 9.0, 0.0]);
        assert!(env.reset_with(reset).is_err());
        assert_eq!(env.state(), before_state);
        assert_eq!(*env.params(), before_params);
    }

    #[test]
    fn stateless_scene_rejects_malformed_inputs() {
        assert!(scene_from_observation(&[0.0; 4], None).is_none());
        assert!(scene_from_observation(&[0.0; 5], Some(&[])).is_none());
        assert!(scene_from_observation(&[0.0, 0.0, f32::NAN, 0.0, 0.0], None).is_none());
    }
}
