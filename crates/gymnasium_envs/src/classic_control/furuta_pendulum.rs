//! Continuous-action Furuta (rotary inverted) pendulum swing-up, driven through a DC motor.
//!
//! A horizontal arm turns about a vertical motor axis by `theta`; a pendulum hinged at the arm's
//! tip swings by `alpha` in the plane perpendicular to the arm, with `alpha == 0` upright and
//! `alpha == pi` hanging. Both links are slender uniform rods (Cazzolato and Prime 2011, "On the
//! dynamics of the Furuta pendulum"). The action is the motor voltage as a fraction of
//! `max_voltage`; the motor produces `k (V - k theta_dot) / R` of torque, so back-EMF damps the
//! arm. The default masses, lengths, damping and motor constants are the Quanser QUBE-Servo 2's
//! published values; the arm is modeled as a rod turning about one end (Quanser's own model takes
//! the arm's inertia about its center, `m L^2 / 12`). Leaving `±arm_angle_limit` terminates the
//! episode. A fourth-order Runge-Kutta step split into fixed substeps integrates the coupled
//! equations: eight per decision, or more where a parameter set's back-EMF and damping would
//! make that step unstable (so every in-range set integrates); the fixed decision interval is
//! part of the spec. `theta` is not wrapped; `(cos theta, sin theta)` stays unambiguous because
//! `arm_angle_limit` (at most 3) is below `pi`.

use std::any;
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
use super::lanes::{LaneDynamics, LaneStep};
use super::{
    ContinuousAction, Observation, RenderSize, actions, impl_classic_config, integration,
    lifecycle, numeric, render, validation,
};

/// Canonical registry ID for the Furuta pendulum environment.
pub const FURUTA_PENDULUM_ID: &str = "rs/classic_control/furuta_pendulum";
/// Episode limit applied by the registry wrapper; the bare environment does not truncate.
pub const FURUTA_PENDULUM_MAX_EPISODE_STEPS: u64 = 500;

const ENV_NAME: &str = "FurutaPendulum";
const DEFAULT_GRAVITY: f64 = 9.81;
const DEFAULT_ARM_MASS: f64 = 0.095;
const DEFAULT_ARM_LENGTH: f64 = 0.085;
const DEFAULT_PENDULUM_MASS: f64 = 0.024;
const DEFAULT_PENDULUM_LENGTH: f64 = 0.129;
const DEFAULT_ARM_DAMPING: f64 = 5.0e-4;
const DEFAULT_PENDULUM_DAMPING: f64 = 5.0e-5;
const DEFAULT_MOTOR_RESISTANCE: f64 = 8.4;
const DEFAULT_MOTOR_CONSTANT: f64 = 0.042;
const DEFAULT_MAX_VOLTAGE: f64 = 6.0;
const DEFAULT_ARM_ANGLE_LIMIT: f64 = 2.0;
const DEFAULT_RESET_PERTURBATION: f64 = 0.05;
const FIXED_DT: f64 = 0.02;
const DEFAULT_MAX_ARM_SPEED: f64 = 30.0;
const DEFAULT_MAX_PENDULUM_SPEED: f64 = 40.0;
const INTEGRATION_SUBSTEPS: usize = 8;

const PARAM_FIELDS: &[ParamField] = &[
    ParamField::new("gravity", ParamKind::F64, DEFAULT_GRAVITY, (1.0, 20.0))
        .with_default_range(5.0, 15.0)
        .with_doc("gravitational acceleration"),
    ParamField::new("arm_mass", ParamKind::F64, DEFAULT_ARM_MASS, (0.02, 0.5))
        .with_default_range(0.05, 0.2)
        .with_doc("mass of the rotary arm, a uniform rod turning about one end"),
    ParamField::new(
        "arm_length",
        ParamKind::F64,
        DEFAULT_ARM_LENGTH,
        (0.03, 0.3),
    )
    .with_default_range(0.06, 0.12)
    .with_doc("distance from the motor axis to the pendulum hinge"),
    ParamField::new(
        "pendulum_mass",
        ParamKind::F64,
        DEFAULT_PENDULUM_MASS,
        (0.005, 0.2),
    )
    .with_default_range(0.015, 0.05)
    .with_doc("pendulum mass, a uniform rod hinged at one end"),
    ParamField::new(
        "pendulum_length",
        ParamKind::F64,
        DEFAULT_PENDULUM_LENGTH,
        (0.05, 0.5),
    )
    .with_default_range(0.09, 0.18)
    .with_doc("full pendulum length"),
    ParamField::new(
        "arm_damping",
        ParamKind::F64,
        DEFAULT_ARM_DAMPING,
        (0.0, 0.01),
    )
    .with_default_range(0.0, 0.001)
    .with_doc("viscous friction on the motor axis"),
    ParamField::new(
        "pendulum_damping",
        ParamKind::F64,
        DEFAULT_PENDULUM_DAMPING,
        (0.0, 0.001),
    )
    .with_default_range(0.0, 0.0001)
    .with_doc("viscous friction at the pendulum hinge"),
    ParamField::new(
        "motor_resistance",
        ParamKind::F64,
        DEFAULT_MOTOR_RESISTANCE,
        (1.0, 20.0),
    )
    .with_default_range(6.0, 11.0)
    .with_doc("motor terminal resistance"),
    ParamField::new(
        "motor_constant",
        ParamKind::F64,
        DEFAULT_MOTOR_CONSTANT,
        (0.001, 0.2),
    )
    .with_default_range(0.03, 0.06)
    .with_doc("motor torque and back-EMF constant"),
    ParamField::new(
        "max_voltage",
        ParamKind::F64,
        DEFAULT_MAX_VOLTAGE,
        (0.5, 15.0),
    )
    .with_default_range(4.0, 10.0)
    .with_doc("motor voltage applied by unit actions"),
    ParamField::new(
        "arm_angle_limit",
        ParamKind::F64,
        DEFAULT_ARM_ANGLE_LIMIT,
        (0.5, 3.0),
    )
    .with_default_range(1.5, 2.5)
    .with_doc("largest absolute arm angle before the episode terminates"),
    ParamField::new(
        "reset_perturbation",
        ParamKind::F64,
        DEFAULT_RESET_PERTURBATION,
        (0.0, 0.2),
    )
    .with_default_range(0.01, 0.1)
    .with_doc("half-width of the small reset perturbations around hanging rest"),
    ParamField::new("dt", ParamKind::F64, FIXED_DT, (FIXED_DT, FIXED_DT))
        .with_mutability(ParamMutability::Static)
        .with_default_range(FIXED_DT, FIXED_DT)
        .with_doc("fixed integration and decision interval"),
    ParamField::new(
        "max_arm_speed",
        ParamKind::F64,
        DEFAULT_MAX_ARM_SPEED,
        (5.0, 60.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(20.0, 40.0)
    .with_doc("arm angular-velocity clamp and observation-space bound"),
    ParamField::new(
        "max_pendulum_speed",
        ParamKind::F64,
        DEFAULT_MAX_PENDULUM_SPEED,
        (10.0, 80.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(30.0, 60.0)
    .with_doc("pendulum angular-velocity clamp and observation-space bound"),
];

/// Physical, motor and observation parameters for [`FurutaPendulumEnv`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FurutaPendulumParams {
    /// Gravitational acceleration, in meters per second squared.
    pub gravity: f64,
    /// Rotary arm mass, in kilograms; the arm is a uniform rod turning about one end.
    pub arm_mass: f64,
    /// Distance from the motor axis to the pendulum hinge, in meters.
    pub arm_length: f64,
    /// Pendulum mass, in kilograms; the pendulum is a uniform rod hinged at one end.
    pub pendulum_mass: f64,
    /// Full pendulum length, in meters.
    pub pendulum_length: f64,
    /// Viscous friction on the motor axis, in newton meter seconds per radian.
    pub arm_damping: f64,
    /// Viscous friction at the pendulum hinge, in newton meter seconds per radian.
    pub pendulum_damping: f64,
    /// Motor terminal resistance, in ohms.
    pub motor_resistance: f64,
    /// Motor torque and back-EMF constant, in newton meters per ampere (volt seconds per radian).
    pub motor_constant: f64,
    /// Motor voltage applied by unit-magnitude actions, in volts.
    pub max_voltage: f64,
    /// Largest absolute arm angle before the episode terminates, in radians.
    pub arm_angle_limit: f64,
    /// Half-width of the angle and velocity perturbations around hanging rest.
    pub reset_perturbation: f64,
    /// Fixed at 0.02 seconds because it determines the public decision interval and solver stability.
    pub dt: f64,
    /// Arm angular-speed clamp and observation bound, in radians per second.
    pub max_arm_speed: f64,
    /// Pendulum angular-speed clamp and observation bound, in radians per second.
    pub max_pendulum_speed: f64,
}

impl Default for FurutaPendulumParams {
    fn default() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY,
            arm_mass: DEFAULT_ARM_MASS,
            arm_length: DEFAULT_ARM_LENGTH,
            pendulum_mass: DEFAULT_PENDULUM_MASS,
            pendulum_length: DEFAULT_PENDULUM_LENGTH,
            arm_damping: DEFAULT_ARM_DAMPING,
            pendulum_damping: DEFAULT_PENDULUM_DAMPING,
            motor_resistance: DEFAULT_MOTOR_RESISTANCE,
            motor_constant: DEFAULT_MOTOR_CONSTANT,
            max_voltage: DEFAULT_MAX_VOLTAGE,
            arm_angle_limit: DEFAULT_ARM_ANGLE_LIMIT,
            reset_perturbation: DEFAULT_RESET_PERTURBATION,
            dt: FIXED_DT,
            max_arm_speed: DEFAULT_MAX_ARM_SPEED,
            max_pendulum_speed: DEFAULT_MAX_PENDULUM_SPEED,
        }
    }
}

impl EnvParams for FurutaPendulumParams {
    fn schema() -> ParamSchema {
        ParamSchema::new(PARAM_FIELDS)
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.gravity,
            self.arm_mass,
            self.arm_length,
            self.pendulum_mass,
            self.pendulum_length,
            self.arm_damping,
            self.pendulum_damping,
            self.motor_resistance,
            self.motor_constant,
            self.max_voltage,
            self.arm_angle_limit,
            self.reset_perturbation,
            self.dt,
            self.max_arm_speed,
            self.max_pendulum_speed,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            gravity: values[0],
            arm_mass: values[1],
            arm_length: values[2],
            pendulum_mass: values[3],
            pendulum_length: values[4],
            arm_damping: values[5],
            pendulum_damping: values[6],
            motor_resistance: values[7],
            motor_constant: values[8],
            max_voltage: values[9],
            arm_angle_limit: values[10],
            reset_perturbation: values[11],
            dt: values[12],
            max_arm_speed: values[13],
            max_pendulum_speed: values[14],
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

/// Arm and pendulum state, in radians and radians per second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FurutaPendulumState {
    /// Arm angle about the motor axis. Steps do not wrap it; leaving `±arm_angle_limit`
    /// terminates the episode.
    pub theta: f64,
    /// Pendulum angle from upright. Reset states accept the inclusive `[-pi, pi]` range; steps
    /// wrap to `[-pi, pi)`.
    pub alpha: f64,
    /// Arm angular velocity.
    pub theta_dot: f64,
    /// Pendulum angular velocity.
    pub alpha_dot: f64,
}

impl FurutaPendulumState {
    /// Store a state without validating its values. The environment accepts arm angles in
    /// `[-arm_angle_limit, arm_angle_limit]`, pendulum angles in `[-pi, pi]`, arm speeds in
    /// `[-max_arm_speed, max_arm_speed]` and pendulum speeds in
    /// `[-max_pendulum_speed, max_pendulum_speed]`; it validates a state when the environment
    /// admits it.
    #[must_use]
    pub const fn new(theta: f64, alpha: f64, theta_dot: f64, alpha_dot: f64) -> Self {
        Self {
            theta,
            alpha,
            theta_dot,
            alpha_dot,
        }
    }

    fn observation_values(self) -> [f64; 6] {
        [
            self.theta.cos(),
            self.theta.sin(),
            self.alpha.cos(),
            self.alpha.sin(),
            self.theta_dot,
            self.alpha_dot,
        ]
    }

    /// The observation tensor `[cos theta, sin theta, cos alpha, sin alpha, theta_dot,
    /// alpha_dot]` of this state, narrowed to `f32`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always the six values passed, so this does not fail in practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        numeric::observation(self.observation_values())
    }
}

impl ClassicState for FurutaPendulumState {
    type Params = FurutaPendulumParams;
    const ENV_NAME: &'static str = ENV_NAME;
    const FIELD_NAMES: &'static [&'static str] = &["theta", "alpha", "theta_dot", "alpha_dot"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [theta, alpha, theta_dot, alpha_dot] = values else {
            return None;
        };
        Some(Self::new(*theta, *alpha, *theta_dot, *alpha_dot))
    }

    fn validate(&self, params: &FurutaPendulumParams) -> GymnasiumResult<()> {
        super::validate_state_field(
            ENV_NAME,
            "theta",
            self.theta,
            -params.arm_angle_limit..=params.arm_angle_limit,
        )?;
        super::validate_state_field(ENV_NAME, "alpha", self.alpha, -PI..=PI)?;
        super::validate_state_field(
            ENV_NAME,
            "theta_dot",
            self.theta_dot,
            -params.max_arm_speed..=params.max_arm_speed,
        )?;
        super::validate_state_field(
            ENV_NAME,
            "alpha_dot",
            self.alpha_dot,
            -params.max_pendulum_speed..=params.max_pendulum_speed,
        )
    }
}

/// Seed, rendering and initial-state choices for [`FurutaPendulumEnv`].
#[derive(Clone, Debug, Default)]
pub struct FurutaPendulumConfig {
    /// Seed for the environment's reproducible reset stream.
    pub seed: Option<u64>,
    /// Output mode used by [`Env::render`].
    pub render_mode: RenderMode,
    /// Optional state used on construction and ordinary reset.
    pub initial_state: Option<FurutaPendulumState>,
    /// Physical parameters and state domains for this environment.
    pub params: FurutaPendulumParams,
}

impl FurutaPendulumConfig {
    /// Replace the configured physical parameters.
    #[must_use]
    pub fn with_params(mut self, params: FurutaPendulumParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(
    FurutaPendulumConfig,
    FurutaPendulumState,
    FurutaPendulumParams
);

/// Continuous-action Furuta pendulum swing-up environment.
#[derive(Debug)]
pub struct FurutaPendulumEnv {
    cfg: FurutaPendulumConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<FurutaPendulumState>,
    /// Set by a terminating step and cleared by reset: the episode has ended and further steps
    /// absorb (reward 0, state held, `terminated` again).
    ended: bool,
}

impl FurutaPendulumEnv {
    /// Copy of the current state, or `None` before the first successful reset.
    #[must_use]
    pub const fn state(&self) -> Option<FurutaPendulumState> {
        self.state
    }

    /// Build the one-element continuous action tensor holding `voltage_fraction`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always `[1]`, so this does not fail in practice. `voltage_fraction` is not
    /// checked here; [`Env::step`] refuses a non-finite value and clips one outside the bounds.
    pub fn action(voltage_fraction: f32) -> GymnasiumResult<ContinuousAction> {
        super::continuous_action(voltage_fraction)
    }

    /// The registration spec: canonical ID, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvSpec::new_rs`], [`EnvSpec::with_max_episode_steps`],
    /// [`EnvSpec::with_decision_interval`] and [`EnvSpec::with_reward_range`]. The inputs are fixed
    /// values that satisfy them, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(FURUTA_PENDULUM_ID, any::type_name::<Self>())?
            .with_max_episode_steps(FURUTA_PENDULUM_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(20))?
            .with_reward_range(Some(-0.06), Some(1.0))
            .map(render::finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        spec.with_decision_interval(Duration::from_secs_f64(self.cfg.params.dt))
    }

    fn reset_state(&mut self) -> FurutaPendulumState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| Self::sample_state(&self.cfg.params, &mut self.rng))
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<FurutaPendulumState>,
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
                let limit = self.cfg.params.arm_angle_limit;
                format!(
                    "{ENV_NAME} theta={:.6} alpha={:.6} theta_dot={:.6} alpha_dot={:.6}\n{}",
                    state.theta,
                    state.alpha,
                    state.theta_dot,
                    state.alpha_dot,
                    super::visual::position_strip(state.theta, -limit, limit, 'A'),
                )
            }
            None => lifecycle::needs_reset_text(ENV_NAME),
        }
    }
}

impl Env for FurutaPendulumEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = FurutaPendulumConfig;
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
        let arm = params.max_arm_speed as f32;
        let pendulum = params.max_pendulum_speed as f32;
        Ok(Self {
            rng: validation::seeded_rng(cfg.seed),
            cfg,
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![6],
                vec![
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-arm, arm),
                    (-pendulum, pendulum),
                ],
            )?,
            state: None,
            ended: false,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let action = actions::extract_continuous_action(&action, ENV_NAME)?;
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
        contract::decode_reset_request::<Self, FurutaPendulumState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (pinned, tag) =
            contract::decode_reset_request::<Self, FurutaPendulumState>(self, &options)?
                .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render::render_frame(
            &self.cfg.render_mode,
            ENV_NAME,
            RenderSize::Fixed {
                width: 500,
                height: 500,
            },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| lifecycle::scene_before_reset(ENV_NAME))?;
                Ok(furuta_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

impl ParameterizedEnv for FurutaPendulumEnv {
    type Params = FurutaPendulumParams;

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
            Some(values) => FurutaPendulumState::validate_values(Some(values), params),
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

impl LaneDynamics for FurutaPendulumEnv {
    type Params = FurutaPendulumParams;
    type State = FurutaPendulumState;
    type Memory = ();
    type ActionElem = f32;

    const ENV_NAME: &'static str = ENV_NAME;
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[6];
    const OBSERVATION_LEN: usize = 6;
    // Scaled estimate, not a reference-host measurement: two-point fit against the classic
    // cart-pole swing-up row (380, since removed) and Pendulum (56) on a cloud host, 2026-11-03.
    const LANE_STEP_NS: u64 = 580;

    fn validate_construction(params: &FurutaPendulumParams) -> GymnasiumResult<()> {
        contract::validate_params_and_state::<FurutaPendulumState>(params, None)
    }

    fn admit_action(_params: &FurutaPendulumParams, action: &[f32]) -> GymnasiumResult<()> {
        super::lanes::admit_finite(ENV_NAME, 1, action)
    }

    fn sample_state(params: &FurutaPendulumParams, rng: &mut StdRng) -> FurutaPendulumState {
        let perturb = params.reset_perturbation;
        FurutaPendulumState::new(
            integration::draw_symmetric(rng, perturb),
            integration::wrap_angle(PI + integration::draw_symmetric(rng, perturb)),
            integration::draw_symmetric(rng, perturb),
            integration::draw_symmetric(rng, perturb),
        )
    }

    fn step_lane(
        params: &FurutaPendulumParams,
        state: FurutaPendulumState,
        _memory: &mut (),
        action: &[f32],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<FurutaPendulumState>> {
        let control = f64::from(action[0].clamp(-1.0, 1.0));
        let voltage = control * params.max_voltage;
        let model = Model::new(params);
        let substeps = model.substeps(params.dt);
        let h = params.dt / substeps as f64;
        let mut values = [state.theta, state.alpha, state.theta_dot, state.alpha_dot];
        for _ in 0..substeps {
            values = integration::rk4_step(values, h, |y| model.derivative(y, voltage));
        }
        let [theta, alpha, theta_dot, alpha_dot] = values;
        let next = FurutaPendulumState::new(
            theta,
            integration::wrap_angle(alpha),
            theta_dot.clamp(-params.max_arm_speed, params.max_arm_speed),
            alpha_dot.clamp(-params.max_pendulum_speed, params.max_pendulum_speed),
        );
        integration::ensure_observable_state(
            ENV_NAME,
            &[
                ("theta", next.theta),
                ("alpha", next.alpha),
                ("theta_dot", next.theta_dot),
                ("alpha_dot", next.alpha_dot),
            ],
        )?;
        Ok(LaneStep {
            state: next,
            reward: swing_up_reward(params, state, control),
            terminated: next.theta.abs() > params.arm_angle_limit,
        })
    }

    fn write_observation(
        _params: &FurutaPendulumParams,
        state: &FurutaPendulumState,
        out: &mut [f32],
    ) {
        numeric::write_f64_observation(out, state.observation_values());
    }

    fn frame_rate(_params: &FurutaPendulumParams) -> u32 {
        (1.0 / FIXED_DT) as u32
    }

    fn scene(params: &FurutaPendulumParams, state: &FurutaPendulumState) -> Scene {
        furuta_scene(*state, params)
    }
}

/// The constant inertia, coupling and motor coefficients of one parameter set.
struct Model {
    /// Arm inertia about the motor axis plus the pendulum's mass carried at the hinge.
    arm_inertia: f64,
    /// Pendulum inertia about its hinge.
    pendulum_inertia: f64,
    /// `m_p r l`: the coupling between arm and pendulum accelerations.
    coupling: f64,
    /// `m_p g l`: the pendulum's peak gravity torque.
    gravity_torque: f64,
    arm_damping: f64,
    pendulum_damping: f64,
    /// Torque per volt, `k / R`.
    torque_per_volt: f64,
    /// Back-EMF damping, `k^2 / R`.
    back_emf: f64,
}

impl Model {
    fn new(params: &FurutaPendulumParams) -> Self {
        let r = params.arm_length;
        let m = params.pendulum_mass;
        let l = 0.5 * params.pendulum_length;
        let k = params.motor_constant;
        Self {
            arm_inertia: params.arm_mass * r * r / 3.0 + m * r * r,
            pendulum_inertia: m * params.pendulum_length * params.pendulum_length / 3.0,
            coupling: m * r * l,
            gravity_torque: m * params.gravity * l,
            arm_damping: params.arm_damping,
            pendulum_damping: params.pendulum_damping,
            torque_per_volt: k / params.motor_resistance,
            back_emf: k * k / params.motor_resistance,
        }
    }

    /// Fourth-order Runge-Kutta substeps for decision interval `dt`: [`INTEGRATION_SUBSTEPS`], or
    /// enough that the stiffest damping eigenvalue `lambda` keeps `|lambda| h <= 2` (RK4 is
    /// stable to about 2.79). The mass matrix's determinant is smallest at `alpha = 0`, where the
    /// arm's damping `k^2 / R + b_arm` and the pendulum's damping act through `M^-1`.
    fn substeps(&self, dt: f64) -> usize {
        let (m11, m12, m22) = (self.arm_inertia, self.coupling, self.pendulum_inertia);
        let determinant = m11 * m22 - m12 * m12;
        let stiffest =
            ((self.back_emf + self.arm_damping) * m22 + self.pendulum_damping * m11) / determinant;
        INTEGRATION_SUBSTEPS.max((dt * stiffest / 2.0).ceil() as usize)
    }

    /// Time derivative of `[theta, alpha, theta_dot, alpha_dot]` under the motor `voltage`.
    fn derivative(&self, y: &[f64; 4], voltage: f64) -> [f64; 4] {
        let [_, alpha, theta_dot, alpha_dot] = *y;
        let (sin, cos) = (alpha.sin(), alpha.cos());
        let jp = self.pendulum_inertia;
        let torque = self.torque_per_volt * voltage - self.back_emf * theta_dot;
        let m11 = self.arm_inertia + jp * sin * sin;
        let m12 = self.coupling * cos;
        let m22 = jp;
        let rhs_theta =
            torque - self.arm_damping * theta_dot - 2.0 * jp * sin * cos * alpha_dot * theta_dot
                + self.coupling * sin * alpha_dot * alpha_dot;
        let rhs_alpha = -self.pendulum_damping * alpha_dot
            + jp * sin * cos * theta_dot * theta_dot
            + self.gravity_torque * sin;
        let determinant = m11 * m22 - m12 * m12;
        let theta_ddot = (m22 * rhs_theta - m12 * rhs_alpha) / determinant;
        let alpha_ddot = (m11 * rhs_alpha - m12 * rhs_theta) / determinant;
        [theta_dot, alpha_dot, theta_ddot, alpha_ddot]
    }
}

/// The reward of the pre-step state and effort: pendulum uprightness in `[0, 1]`, less an arm
/// centering and an effort cost. It lies in `[-0.06, 1]`.
fn swing_up_reward(params: &FurutaPendulumParams, state: FurutaPendulumState, control: f64) -> f32 {
    // Clamped so the reward stays in range from any state, even one past the arm limit.
    let centered = (state.theta / params.arm_angle_limit).clamp(-1.0, 1.0);
    let reward = f64::midpoint(1.0, state.alpha.cos())
        - 0.05 * centered * centered
        - 0.01 * control * control;
    reward as f32
}

/// Draw the Furuta pendulum from the front, looking along the arm at `theta == 0`: the motor
/// base, the arm projected onto the screen, the pendulum hinged at its tip, and a top-view dial
/// of the arm angle in the corner.
fn furuta_scene(state: FurutaPendulumState, params: &FurutaPendulumParams) -> Scene {
    furuta_scene_from_trig(
        [state.theta.cos() as f32, state.theta.sin() as f32],
        [state.alpha.cos() as f32, state.alpha.sin() as f32],
        params,
    )
}

fn furuta_scene_from_trig(
    theta: [f32; 2],
    alpha: [f32; 2],
    params: &FurutaPendulumParams,
) -> Scene {
    let r = params.arm_length as f32;
    let length = params.pendulum_length as f32;
    let scale = 0.7 / (r + length);
    let [cos_theta, sin_theta] = theta;
    let [cos_alpha, sin_alpha] = alpha;
    let hinge_x = r * sin_theta * scale;
    let hinge_y = 0.0_f32;
    let tip_x = hinge_x + length * sin_alpha * cos_theta * scale;
    let tip_y = hinge_y + length * cos_alpha * scale;
    let dial = (0.75_f32, 0.75_f32, 0.18_f32);
    Scene {
        primitives: vec![
            Primitive::Rect {
                x: 0.0,
                y: -0.45,
                width: 0.3,
                height: 0.9,
                color: super::visual::TRACK_GREY,
            },
            Primitive::Line {
                x1: 0.0,
                y1: 0.0,
                x2: hinge_x,
                y2: hinge_y,
                width: 0.04,
                color: super::visual::BODY_BLUE,
            },
            Primitive::Line {
                x1: hinge_x,
                y1: hinge_y,
                x2: tip_x,
                y2: tip_y,
                width: 0.03,
                color: super::visual::ACCENT_ORANGE,
            },
            Primitive::Circle {
                x: hinge_x,
                y: hinge_y,
                radius: 0.025,
                color: super::visual::PIVOT_DARK,
            },
            Primitive::Circle {
                x: dial.0,
                y: dial.1,
                radius: dial.2,
                color: super::visual::PIVOT_DARK,
            },
            Primitive::Line {
                x1: dial.0,
                y1: dial.1,
                x2: dial.0 + dial.2 * sin_theta,
                y2: dial.1 - dial.2 * cos_theta,
                width: 0.02,
                color: super::visual::BODY_BLUE,
            },
        ],
        aspect_ratio: 1.0,
    }
}

/// Stateless scene adapter for consumers that hold only the Furuta observation and parameters.
#[must_use]
pub fn scene_from_observation(obs: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    if obs.len() != 6 || obs.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let params = match params {
        Some(values) => FurutaPendulumParams::from_values_checked(values).ok()?,
        None => FurutaPendulumParams::default(),
    };
    let [
        cos_theta,
        sin_theta,
        cos_alpha,
        sin_alpha,
        theta_dot,
        alpha_dot,
    ] = <[f32; 6]>::try_from(obs).ok()?;
    let unit = |cos: f32, sin: f32| (cos.hypot(sin) - 1.0).abs() <= 2.0e-6;
    if !unit(cos_theta, sin_theta)
        || !unit(cos_alpha, sin_alpha)
        || theta_dot.abs() > params.max_arm_speed as f32
        || alpha_dot.abs() > params.max_pendulum_speed as f32
    {
        return None;
    }
    Some(furuta_scene_from_trig(
        [cos_theta, sin_theta],
        [cos_alpha, sin_alpha],
        &params,
    ))
}

/// Register [`FurutaPendulumEnv`] in `registry` under [`FurutaPendulumEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the canonical ID is already registered in
/// `registry` as an ID or alias.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<FurutaPendulumEnv>(FurutaPendulumEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use gymnasium_core::Space;

    use super::*;

    fn env(state: FurutaPendulumState) -> FurutaPendulumEnv {
        let mut env =
            FurutaPendulumEnv::new(FurutaPendulumConfig::default().with_initial_state(state))
                .expect("valid FurutaPendulum test state");
        env.reset().expect("reset FurutaPendulum fixture");
        env
    }

    #[test]
    fn reset_starts_near_hanging_rest_and_is_seeded() {
        let mut first =
            FurutaPendulumEnv::new(FurutaPendulumConfig::default().with_seed(12)).expect("first");
        let mut second =
            FurutaPendulumEnv::new(FurutaPendulumConfig::default().with_seed(12)).expect("second");
        assert_eq!(
            first.reset().expect("first reset").observation,
            second.reset().expect("second reset").observation
        );
        let state = first.state().expect("state");
        assert!((state.alpha.abs() - PI).abs() <= DEFAULT_RESET_PERTURBATION);
        assert!(state.theta.abs() <= DEFAULT_RESET_PERTURBATION);
    }

    #[test]
    fn hanging_rest_is_stationary_and_positive_voltage_turns_the_arm_positive() {
        let rest = FurutaPendulumState::new(0.0, -PI, 0.0, 0.0);
        let mut idle = env(rest);
        idle.step(FurutaPendulumEnv::action(0.0).expect("action"))
            .expect("step");
        let after = idle.state().expect("state");
        // sin(-pi) is about -1.2e-16, not zero, so rest is stationary to rounding.
        for value in [after.theta, after.theta_dot, after.alpha_dot] {
            assert!(value.abs() < 1.0e-12, "{value}");
        }
        let mut driven = env(rest);
        driven
            .step(FurutaPendulumEnv::action(1.0).expect("action"))
            .expect("step");
        assert!(driven.state().expect("state").theta_dot > 0.0);
    }

    #[test]
    fn leaving_the_arm_limit_terminates() {
        let mut env = env(FurutaPendulumState::new(1.99, PI, 10.0, 0.0));
        let result = env
            .step(FurutaPendulumEnv::action(1.0).expect("action"))
            .expect("step");
        assert!(result.terminated);
        assert!(env.observation_space().contains(&result.observation));
    }

    #[test]
    fn upright_is_rewarded_more_than_hanging() {
        let params = FurutaPendulumParams::default();
        let upright = FurutaPendulumState::new(0.0, 0.0, 0.0, 0.0);
        let hanging = FurutaPendulumState::new(0.0, PI, 0.0, 0.0);
        assert_eq!(swing_up_reward(&params, upright, 0.0), 1.0);
        assert_eq!(swing_up_reward(&params, hanging, 0.0), 0.0);
        assert!(swing_up_reward(&params, upright, 1.0) < 1.0);
    }

    #[test]
    fn invalid_action_and_reset_leave_state_and_parameters_unchanged() {
        let mut env = env(FurutaPendulumState::new(0.0, PI, 0.0, 0.0));
        let before_state = env.state();
        let before_params = *env.params();
        let bad_action = actions::continuous_action(f32::NAN)
            .expect("construct the intentionally non-finite action fixture");
        assert!(env.step(bad_action).is_err());
        let reset = ResetOptions::default().with_initial_state(vec![2.5, 0.0, 0.0, 0.0]);
        assert!(env.reset_with(reset).is_err());
        assert_eq!(env.state(), before_state);
        assert_eq!(*env.params(), before_params);
    }

    #[test]
    fn stateless_scene_rejects_malformed_inputs_and_replays_the_render() {
        assert!(scene_from_observation(&[0.0; 5], None).is_none());
        assert!(scene_from_observation(&[1.0, 0.0, 1.0, 0.0, 0.0, 0.0], Some(&[])).is_none());
        assert!(scene_from_observation(&[1.0, 0.0, 0.5, 0.0, 0.0, 0.0], None).is_none());
        let mut env = FurutaPendulumEnv::new(
            FurutaPendulumConfig::default()
                .with_render_mode(RenderMode::Scene)
                .with_seed(6),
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
