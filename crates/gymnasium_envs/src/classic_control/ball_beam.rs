//! Continuous-action ball and beam: tilt a beam about its center so a rolling ball settles at a
//! target position.
//!
//! A solid ball rolls without slipping along a beam driven by a torque at its central pivot
//! (Hauser, Sastry and Kokotovic 1992, "Nonlinear control via approximate input-output
//! linearization: the ball and beam example"), in that model's small-ball form: the beam's
//! inertia is `beam_inertia + m r^2`, `beam_inertia` standing for the beam and the ball's own
//! spin inertia (Hauser's `J + J_b`). Positive beam angle raises the `+r` end, so gravity
//! then rolls the ball toward `-r`. The beam rotates between inelastic mechanical stops at
//! `±max_beam_angle`; the episode terminates when the ball rolls off either end. A fourth-order
//! Runge-Kutta step split into fixed substeps integrates the coupled equations; the fixed
//! integration interval is part of the spec.

use std::any;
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

/// Canonical registry ID for the ball-and-beam environment.
pub const BALL_BEAM_ID: &str = "rs/classic_control/ball_beam";
/// Episode limit applied by the registry wrapper; the bare environment does not truncate.
pub const BALL_BEAM_MAX_EPISODE_STEPS: u64 = 500;

const ENV_NAME: &str = "BallBeam";
const DEFAULT_GRAVITY: f64 = 9.8;
const DEFAULT_BALL_MASS: f64 = 0.1;
const DEFAULT_BEAM_INERTIA: f64 = 0.04;
const DEFAULT_MAX_TORQUE: f64 = 1.0;
const DEFAULT_BEAM_DAMPING: f64 = 0.02;
const DEFAULT_RESET_FRACTION: f64 = 0.6;
const DEFAULT_TARGET_FRACTION: f64 = 0.6;
const FIXED_DT: f64 = 0.02;
const DEFAULT_BEAM_LENGTH: f64 = 1.0;
const DEFAULT_MAX_BEAM_ANGLE: f64 = 0.3;
const DEFAULT_MAX_BALL_SPEED: f64 = 5.0;
const DEFAULT_MAX_BEAM_SPEED: f64 = 8.0;
const INTEGRATION_SUBSTEPS: usize = 4;
/// `1 + J_ball / (m R^2)` for a solid sphere (`J_ball = 2/5 m R^2`).
const ROLLING_FACTOR: f64 = 7.0 / 5.0;

const PARAM_FIELDS: &[ParamField] = &[
    ParamField::new("gravity", ParamKind::F64, DEFAULT_GRAVITY, (1.0, 20.0))
        .with_default_range(5.0, 15.0)
        .with_doc("gravitational acceleration"),
    ParamField::new("ball_mass", ParamKind::F64, DEFAULT_BALL_MASS, (0.01, 1.0))
        .with_default_range(0.05, 0.3)
        .with_doc("mass of the solid rolling ball"),
    ParamField::new(
        "beam_inertia",
        ParamKind::F64,
        DEFAULT_BEAM_INERTIA,
        (0.005, 0.5),
    )
    .with_default_range(0.02, 0.1)
    .with_doc("beam moment of inertia about its pivot"),
    ParamField::new(
        "max_torque",
        ParamKind::F64,
        DEFAULT_MAX_TORQUE,
        (0.1, 10.0),
    )
    .with_default_range(0.5, 2.0)
    .with_doc("pivot torque applied by unit actions"),
    ParamField::new(
        "beam_damping",
        ParamKind::F64,
        DEFAULT_BEAM_DAMPING,
        (0.0, 1.0),
    )
    .with_default_range(0.0, 0.1)
    .with_doc("viscous friction at the beam pivot"),
    ParamField::new(
        "reset_fraction",
        ParamKind::F64,
        DEFAULT_RESET_FRACTION,
        (0.0, 0.9),
    )
    .with_default_range(0.2, 0.8)
    .with_doc("half-width of the uniform initial ball position, as a fraction of the half beam"),
    ParamField::new(
        "target_fraction",
        ParamKind::F64,
        DEFAULT_TARGET_FRACTION,
        (0.0, 0.9),
    )
    .with_default_range(0.2, 0.8)
    .with_doc("half-width of the uniform target position, as a fraction of the half beam"),
    ParamField::new("dt", ParamKind::F64, FIXED_DT, (FIXED_DT, FIXED_DT))
        .with_mutability(ParamMutability::Static)
        .with_default_range(FIXED_DT, FIXED_DT)
        .with_doc("fixed integration and decision interval"),
    ParamField::new(
        "beam_length",
        ParamKind::F64,
        DEFAULT_BEAM_LENGTH,
        (0.5, 2.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(0.75, 1.5)
    .with_doc("full beam length; the ball leaving either end terminates the episode"),
    ParamField::new(
        "max_beam_angle",
        ParamKind::F64,
        DEFAULT_MAX_BEAM_ANGLE,
        (0.05, 0.8),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(0.2, 0.5)
    .with_doc("angle of the beam's inelastic mechanical stops and observation-space bound"),
    ParamField::new(
        "max_ball_speed",
        ParamKind::F64,
        DEFAULT_MAX_BALL_SPEED,
        (1.0, 10.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(3.0, 8.0)
    .with_doc("ball speed clamp and observation-space bound"),
    ParamField::new(
        "max_beam_speed",
        ParamKind::F64,
        DEFAULT_MAX_BEAM_SPEED,
        (1.0, 20.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(4.0, 12.0)
    .with_doc("beam angular-velocity clamp and observation-space bound"),
];

/// Physical parameters and observation limits for [`BallBeamEnv`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallBeamParams {
    /// Gravitational acceleration, in meters per second squared.
    pub gravity: f64,
    /// Mass of the solid rolling ball, in kilograms.
    pub ball_mass: f64,
    /// Beam moment of inertia about its pivot (including the ball's own spin inertia), in
    /// kilogram square meters.
    pub beam_inertia: f64,
    /// Pivot torque applied by unit-magnitude actions, in newton meters.
    pub max_torque: f64,
    /// Viscous friction at the pivot, in newton meter seconds per radian.
    pub beam_damping: f64,
    /// Half-width of the uniform initial ball position, as a fraction of `beam_length / 2`.
    pub reset_fraction: f64,
    /// Half-width of the uniform target position, as a fraction of `beam_length / 2`.
    pub target_fraction: f64,
    /// Fixed at 0.02 seconds because it determines the public decision interval and solver stability.
    pub dt: f64,
    /// Full beam length, in meters; the ball leaving either end terminates the episode.
    pub beam_length: f64,
    /// Angle of the beam's inelastic stops and observation bound, in radians.
    pub max_beam_angle: f64,
    /// Ball speed clamp and observation bound, in meters per second.
    pub max_ball_speed: f64,
    /// Beam angular-speed clamp and observation bound, in radians per second.
    pub max_beam_speed: f64,
}

impl BallBeamParams {
    /// Half the beam length: the largest ball distance from the pivot that stays on the beam.
    #[must_use]
    pub fn half_length(&self) -> f64 {
        0.5 * self.beam_length
    }
}

impl Default for BallBeamParams {
    fn default() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY,
            ball_mass: DEFAULT_BALL_MASS,
            beam_inertia: DEFAULT_BEAM_INERTIA,
            max_torque: DEFAULT_MAX_TORQUE,
            beam_damping: DEFAULT_BEAM_DAMPING,
            reset_fraction: DEFAULT_RESET_FRACTION,
            target_fraction: DEFAULT_TARGET_FRACTION,
            dt: FIXED_DT,
            beam_length: DEFAULT_BEAM_LENGTH,
            max_beam_angle: DEFAULT_MAX_BEAM_ANGLE,
            max_ball_speed: DEFAULT_MAX_BALL_SPEED,
            max_beam_speed: DEFAULT_MAX_BEAM_SPEED,
        }
    }
}

impl EnvParams for BallBeamParams {
    fn schema() -> ParamSchema {
        ParamSchema::new(PARAM_FIELDS)
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.gravity,
            self.ball_mass,
            self.beam_inertia,
            self.max_torque,
            self.beam_damping,
            self.reset_fraction,
            self.target_fraction,
            self.dt,
            self.beam_length,
            self.max_beam_angle,
            self.max_ball_speed,
            self.max_beam_speed,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            gravity: values[0],
            ball_mass: values[1],
            beam_inertia: values[2],
            max_torque: values[3],
            beam_damping: values[4],
            reset_fraction: values[5],
            target_fraction: values[6],
            dt: values[7],
            beam_length: values[8],
            max_beam_angle: values[9],
            max_ball_speed: values[10],
            max_beam_speed: values[11],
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

/// Ball, beam and target state; positions are along the beam from its pivot, in meters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallBeamState {
    /// Ball position along the beam, in meters (`0` is over the pivot).
    pub r: f64,
    /// Ball velocity along the beam, in meters per second.
    pub r_dot: f64,
    /// Beam angle, in radians; positive raises the `+r` end.
    pub alpha: f64,
    /// Beam angular velocity, in radians per second.
    pub alpha_dot: f64,
    /// Target ball position along the beam, in meters; constant within an episode.
    pub target: f64,
}

impl BallBeamState {
    /// Store a state without validating its values. The environment accepts ball and target
    /// positions in `[-beam_length / 2, beam_length / 2]`, ball speeds in
    /// `[-max_ball_speed, max_ball_speed]`, beam angles in `[-max_beam_angle, max_beam_angle]`
    /// and beam speeds in `[-max_beam_speed, max_beam_speed]`; it validates a state when the
    /// environment admits it.
    #[must_use]
    pub const fn new(r: f64, r_dot: f64, alpha: f64, alpha_dot: f64, target: f64) -> Self {
        Self {
            r,
            r_dot,
            alpha,
            alpha_dot,
            target,
        }
    }

    fn observation_values(self) -> [f64; 5] {
        [self.r, self.r_dot, self.alpha, self.alpha_dot, self.target]
    }

    /// The observation tensor `[r, r_dot, alpha, alpha_dot, target]` of this state, narrowed to
    /// `f32`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always the five values passed, so this does not fail in practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        numeric::observation(self.observation_values())
    }
}

impl ClassicState for BallBeamState {
    type Params = BallBeamParams;
    const ENV_NAME: &'static str = ENV_NAME;
    const FIELD_NAMES: &'static [&'static str] = &["r", "r_dot", "alpha", "alpha_dot", "target"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [r, r_dot, alpha, alpha_dot, target] = values else {
            return None;
        };
        Some(Self::new(*r, *r_dot, *alpha, *alpha_dot, *target))
    }

    fn validate(&self, params: &BallBeamParams) -> GymnasiumResult<()> {
        let half = params.half_length();
        super::validate_state_field(ENV_NAME, "r", self.r, -half..=half)?;
        super::validate_state_field(
            ENV_NAME,
            "r_dot",
            self.r_dot,
            -params.max_ball_speed..=params.max_ball_speed,
        )?;
        super::validate_state_field(
            ENV_NAME,
            "alpha",
            self.alpha,
            -params.max_beam_angle..=params.max_beam_angle,
        )?;
        super::validate_state_field(
            ENV_NAME,
            "alpha_dot",
            self.alpha_dot,
            -params.max_beam_speed..=params.max_beam_speed,
        )?;
        super::validate_state_field(ENV_NAME, "target", self.target, -half..=half)
    }
}

/// Seed, rendering and initial-state choices for [`BallBeamEnv`].
#[derive(Clone, Debug, Default)]
pub struct BallBeamConfig {
    /// Seed for the environment's reproducible reset stream.
    pub seed: Option<u64>,
    /// Output mode used by [`Env::render`].
    pub render_mode: RenderMode,
    /// Optional state used on construction and ordinary reset.
    pub initial_state: Option<BallBeamState>,
    /// Physical parameters and state domains for this environment.
    pub params: BallBeamParams,
}

impl BallBeamConfig {
    /// Replace the configured physical parameters.
    #[must_use]
    pub fn with_params(mut self, params: BallBeamParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(BallBeamConfig, BallBeamState, BallBeamParams);

/// Continuous-action ball-and-beam set-point environment.
#[derive(Debug)]
pub struct BallBeamEnv {
    cfg: BallBeamConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<BallBeamState>,
    /// Set by a terminating step and cleared by reset: the episode has ended and further steps
    /// absorb (reward 0, state held, `terminated` again).
    ended: bool,
}

impl BallBeamEnv {
    /// Copy of the current state, or `None` before the first successful reset.
    #[must_use]
    pub const fn state(&self) -> Option<BallBeamState> {
        self.state
    }

    /// Build the one-element continuous action tensor holding `torque_fraction`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always `[1]`, so this does not fail in practice. `torque_fraction` is not
    /// checked here; [`Env::step`] refuses a non-finite value and clips one outside the bounds.
    pub fn action(torque_fraction: f32) -> GymnasiumResult<ContinuousAction> {
        super::continuous_action(torque_fraction)
    }

    /// The registration spec: canonical ID, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvSpec::new_rs`], [`EnvSpec::with_max_episode_steps`],
    /// [`EnvSpec::with_decision_interval`] and [`EnvSpec::with_reward_range`]. The inputs are fixed
    /// values that satisfy them, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(BALL_BEAM_ID, any::type_name::<Self>())?
            .with_max_episode_steps(BALL_BEAM_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(20))?
            .with_reward_range(Some(-0.01), Some(1.0))
            .map(render::finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        spec.with_decision_interval(Duration::from_secs_f64(self.cfg.params.dt))
    }

    fn reset_state(&mut self) -> BallBeamState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| Self::sample_state(&self.cfg.params, &mut self.rng))
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<BallBeamState>,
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
                let half = self.cfg.params.half_length();
                format!(
                    "{ENV_NAME} r={:.6} r_dot={:.6} alpha={:.6} alpha_dot={:.6} target={:.6}\n{}",
                    state.r,
                    state.r_dot,
                    state.alpha,
                    state.alpha_dot,
                    state.target,
                    super::visual::target_strip(state.r, state.target, -half, half, 'o'),
                )
            }
            None => lifecycle::needs_reset_text(ENV_NAME),
        }
    }
}

impl Env for BallBeamEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = BallBeamConfig;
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
        let length = params.beam_length as f32;
        let half = params.half_length() as f32;
        let ball_speed = params.max_ball_speed as f32;
        let angle = params.max_beam_angle as f32;
        let beam_speed = params.max_beam_speed as f32;
        Ok(Self {
            rng: validation::seeded_rng(cfg.seed),
            cfg,
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![5],
                vec![
                    (-length, length),
                    (-ball_speed, ball_speed),
                    (-angle, angle),
                    (-beam_speed, beam_speed),
                    (-half, half),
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
        contract::decode_reset_request::<Self, BallBeamState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (pinned, tag) = contract::decode_reset_request::<Self, BallBeamState>(self, &options)?
            .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render::render_frame(
            &self.cfg.render_mode,
            ENV_NAME,
            RenderSize::Fixed {
                width: 600,
                height: 400,
            },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| lifecycle::scene_before_reset(ENV_NAME))?;
                Ok(ball_beam_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

impl ParameterizedEnv for BallBeamEnv {
    type Params = BallBeamParams;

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
            Some(values) => BallBeamState::validate_values(Some(values), params),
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

impl LaneDynamics for BallBeamEnv {
    type Params = BallBeamParams;
    type State = BallBeamState;
    type Memory = ();
    type ActionElem = f32;

    const ENV_NAME: &'static str = ENV_NAME;
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[5];
    const OBSERVATION_LEN: usize = 5;
    // Scaled estimate, not a reference-host measurement: two-point fit against the classic
    // cart-pole swing-up row (380, since removed) and Pendulum (56) on a cloud host, 2026-11-03.
    const LANE_STEP_NS: u64 = 290;

    fn validate_construction(params: &BallBeamParams) -> GymnasiumResult<()> {
        contract::validate_params_and_state::<BallBeamState>(params, None)
    }

    fn admit_action(_params: &BallBeamParams, action: &[f32]) -> GymnasiumResult<()> {
        super::lanes::admit_finite(ENV_NAME, 1, action)
    }

    fn sample_state(params: &BallBeamParams, rng: &mut StdRng) -> BallBeamState {
        let half = params.half_length();
        let r = integration::draw_symmetric(rng, params.reset_fraction * half);
        let target = integration::draw_symmetric(rng, params.target_fraction * half);
        BallBeamState::new(r, 0.0, 0.0, 0.0, target)
    }

    fn step_lane(
        params: &BallBeamParams,
        state: BallBeamState,
        _memory: &mut (),
        action: &[f32],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<BallBeamState>> {
        let control = f64::from(action[0].clamp(-1.0, 1.0));
        let torque = control * params.max_torque;
        let h = params.dt / INTEGRATION_SUBSTEPS as f64;
        let mut values = [state.r, state.alpha, state.r_dot, state.alpha_dot];
        for _ in 0..INTEGRATION_SUBSTEPS {
            values = integration::rk4_step(values, h, |y| derivative(params, y, torque));
            apply_beam_stops(params, &mut values);
        }
        let [r, alpha, r_dot, alpha_dot] = values;
        let length = params.beam_length;
        let next = BallBeamState::new(
            // Keep even the terminating observation inside the declared box.
            r.clamp(-length, length),
            r_dot.clamp(-params.max_ball_speed, params.max_ball_speed),
            alpha,
            alpha_dot.clamp(-params.max_beam_speed, params.max_beam_speed),
            state.target,
        );
        integration::ensure_observable_state(
            ENV_NAME,
            &[
                ("r", next.r),
                ("r_dot", next.r_dot),
                ("alpha", next.alpha),
                ("alpha_dot", next.alpha_dot),
            ],
        )?;
        Ok(LaneStep {
            state: next,
            reward: set_point_reward(params, state, control),
            terminated: next.r.abs() > params.half_length(),
        })
    }

    fn write_observation(_params: &BallBeamParams, state: &BallBeamState, out: &mut [f32]) {
        numeric::write_f64_observation(out, state.observation_values());
    }

    fn frame_rate(_params: &BallBeamParams) -> u32 {
        (1.0 / FIXED_DT) as u32
    }

    fn scene(params: &BallBeamParams, state: &BallBeamState) -> Scene {
        ball_beam_scene(*state, params)
    }
}

/// Time derivative of `[r, alpha, r_dot, alpha_dot]` under the pivot `torque`.
fn derivative(params: &BallBeamParams, y: &[f64; 4], torque: f64) -> [f64; 4] {
    let [r, alpha, r_dot, alpha_dot] = *y;
    let m = params.ball_mass;
    let g = params.gravity;
    let r_ddot = (r * alpha_dot * alpha_dot - g * alpha.sin()) / ROLLING_FACTOR;
    let alpha_ddot = (torque
        - params.beam_damping * alpha_dot
        - 2.0 * m * r * r_dot * alpha_dot
        - m * g * r * alpha.cos())
        / (params.beam_inertia + m * r * r);
    [r_dot, alpha_dot, r_ddot, alpha_ddot]
}

/// Hold the beam at an inelastic stop: past `±max_beam_angle` the angle is pinned to the stop and
/// any velocity driving it further out is removed.
fn apply_beam_stops(params: &BallBeamParams, values: &mut [f64; 4]) {
    let limit = params.max_beam_angle;
    if values[1] > limit {
        values[1] = limit;
        values[3] = values[3].min(0.0);
    } else if values[1] < -limit {
        values[1] = -limit;
        values[3] = values[3].max(0.0);
    }
}

/// The reward of the pre-step state and effort: one less the ball's distance from the target as a
/// fraction of the beam length, less a small effort cost. It lies in `[-0.01, 1]`.
fn set_point_reward(params: &BallBeamParams, state: BallBeamState, control: f64) -> f32 {
    // Clamped so the reward stays in range from any state, even one with the ball off the beam.
    let error = ((state.r - state.target).abs() / params.beam_length).min(1.0);
    (1.0 - error - 0.01 * control * control) as f32
}

/// Draw the beam tilted about its pivot, the ball resting on it, and the target as a marker on the
/// beam. One world-to-scene scale fits a ball at twice the half-length (the largest observation).
fn ball_beam_scene(state: BallBeamState, params: &BallBeamParams) -> Scene {
    ball_beam_scene_from_values(
        state.r as f32,
        state.alpha as f32,
        state.target as f32,
        params,
    )
}

fn ball_beam_scene_from_values(r: f32, alpha: f32, target: f32, params: &BallBeamParams) -> Scene {
    const ASPECT: f32 = 1.5;
    let half = params.half_length() as f32;
    // The beam spans two-thirds of the frame width.
    let scale = ASPECT * 2.0 / 3.0 / half;
    let (sin, cos) = (alpha.sin(), alpha.cos());
    let pivot_y = -0.3_f32;
    let along = |distance: f32, lift: f32| {
        let x = (distance * cos - lift * sin) * scale;
        let y = pivot_y + (distance * sin + lift * cos) * scale;
        ((x / ASPECT).clamp(-0.98, 0.98), y.clamp(-0.98, 0.98))
    };
    let (left_x, left_y) = along(-half, 0.0);
    let (right_x, right_y) = along(half, 0.0);
    let ball_radius = 0.06_f32;
    let (ball_x, ball_y) = along(r, ball_radius / scale);
    let (target_x, target_y) = along(target, 0.0);
    let (marker_x, marker_y) = along(target, 2.0 * ball_radius / scale);
    Scene {
        primitives: vec![
            Primitive::Polygon {
                points: vec![
                    (0.0, pivot_y),
                    (-0.05, pivot_y - 0.25),
                    (0.05, pivot_y - 0.25),
                ],
                color: super::visual::TRACK_GREY,
            },
            Primitive::Line {
                x1: left_x,
                y1: left_y,
                x2: right_x,
                y2: right_y,
                width: 0.02,
                color: super::visual::BODY_BLUE,
            },
            Primitive::Line {
                x1: target_x,
                y1: target_y,
                x2: marker_x,
                y2: marker_y,
                width: 0.01,
                color: super::visual::GOAL_GREEN,
            },
            Primitive::Circle {
                x: ball_x,
                y: ball_y,
                radius: ball_radius,
                color: super::visual::ACCENT_ORANGE,
            },
            Primitive::Circle {
                x: 0.0,
                y: pivot_y,
                radius: 0.02,
                color: super::visual::PIVOT_DARK,
            },
        ],
        aspect_ratio: ASPECT,
    }
}

/// Stateless scene adapter for consumers that hold only the ball-and-beam observation and
/// parameters.
#[must_use]
pub fn scene_from_observation(obs: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    if obs.len() != 5 || obs.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let params = match params {
        Some(values) => BallBeamParams::from_values_checked(values).ok()?,
        None => BallBeamParams::default(),
    };
    let [r, r_dot, alpha, alpha_dot, target] = <[f32; 5]>::try_from(obs).ok()?;
    if r.abs() > params.beam_length as f32
        || r_dot.abs() > params.max_ball_speed as f32
        || alpha.abs() > params.max_beam_angle as f32
        || alpha_dot.abs() > params.max_beam_speed as f32
        || target.abs() > params.half_length() as f32
    {
        return None;
    }
    Some(ball_beam_scene_from_values(r, alpha, target, &params))
}

/// Register [`BallBeamEnv`] in `registry` under [`BallBeamEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the canonical ID is already registered in
/// `registry` as an ID or alias.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<BallBeamEnv>(BallBeamEnv::spec()?)
}

#[cfg(test)]
mod tests {
    use gymnasium_core::Space;

    use super::*;

    fn env(state: BallBeamState) -> BallBeamEnv {
        let mut env = BallBeamEnv::new(BallBeamConfig::default().with_initial_state(state))
            .expect("valid BallBeam test state");
        env.reset().expect("reset BallBeam fixture");
        env
    }

    #[test]
    fn reset_draws_ball_and_target_inside_their_ranges_and_is_seeded() {
        let mut first = BallBeamEnv::new(BallBeamConfig::default().with_seed(9)).expect("first");
        let mut second = BallBeamEnv::new(BallBeamConfig::default().with_seed(9)).expect("second");
        assert_eq!(
            first.reset().expect("first reset").observation,
            second.reset().expect("second reset").observation
        );
        let state = first.state().expect("state");
        let bound = DEFAULT_RESET_FRACTION * 0.5 * DEFAULT_BEAM_LENGTH;
        assert!(state.r.abs() <= bound && state.target.abs() <= bound);
        assert_eq!((state.r_dot, state.alpha, state.alpha_dot), (0.0, 0.0, 0.0));
    }

    #[test]
    fn tilting_the_beam_rolls_the_ball_downhill() {
        let mut env = env(BallBeamState::new(0.0, 0.0, 0.2, 0.0, 0.0));
        for _ in 0..5 {
            env.step(BallBeamEnv::action(0.0).expect("action"))
                .expect("step");
        }
        assert!(env.state().expect("state").r < 0.0);
    }

    #[test]
    fn positive_torque_raises_the_positive_end_until_the_stop() {
        let mut env = env(BallBeamState::new(0.0, 0.0, 0.0, 0.0, 0.0));
        let mut previous = 0.0;
        for _ in 0..40 {
            env.step(BallBeamEnv::action(1.0).expect("action"))
                .expect("step");
            let alpha = env.state().expect("state").alpha;
            assert!(alpha >= previous && alpha <= DEFAULT_MAX_BEAM_ANGLE);
            previous = alpha;
        }
        let state = env.state().expect("state");
        assert_eq!(state.alpha, DEFAULT_MAX_BEAM_ANGLE);
        assert_eq!(state.alpha_dot, 0.0);
    }

    #[test]
    fn rolling_off_the_end_terminates_inside_the_declared_box() {
        let mut env = env(BallBeamState::new(0.49, 2.0, -0.3, 0.0, 0.0));
        let result = env
            .step(BallBeamEnv::action(-1.0).expect("action"))
            .expect("step");
        assert!(result.terminated);
        assert!(env.observation_space().contains(&result.observation));
    }

    #[test]
    fn reward_peaks_at_the_target_and_effort_costs() {
        let params = BallBeamParams::default();
        let on = BallBeamState::new(0.2, 0.0, 0.0, 0.0, 0.2);
        let off = BallBeamState::new(-0.2, 0.0, 0.0, 0.0, 0.2);
        assert_eq!(set_point_reward(&params, on, 0.0), 1.0);
        assert!((set_point_reward(&params, off, 0.0) - 0.6).abs() < 1.0e-6);
        assert!(set_point_reward(&params, on, 1.0) < 1.0);
    }

    #[test]
    fn invalid_action_and_reset_leave_state_and_parameters_unchanged() {
        let mut env = env(BallBeamState::new(0.1, 0.0, 0.0, 0.0, 0.0));
        let before_state = env.state();
        let before_params = *env.params();
        let bad_action = actions::continuous_action(f32::INFINITY)
            .expect("construct the intentionally non-finite action fixture");
        assert!(env.step(bad_action).is_err());
        let reset = ResetOptions::default().with_initial_state(vec![0.0, 0.0, 0.5, 0.0, 0.0]);
        assert!(env.reset_with(reset).is_err());
        assert_eq!(env.state(), before_state);
        assert_eq!(*env.params(), before_params);
    }

    #[test]
    fn stateless_scene_rejects_malformed_inputs_and_replays_the_render() {
        assert!(scene_from_observation(&[0.0; 4], None).is_none());
        assert!(scene_from_observation(&[0.0; 5], Some(&[])).is_none());
        assert!(scene_from_observation(&[0.0, 0.0, 0.9, 0.0, 0.0], None).is_none());
        let mut env = BallBeamEnv::new(
            BallBeamConfig::default()
                .with_render_mode(RenderMode::Scene)
                .with_seed(2),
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
