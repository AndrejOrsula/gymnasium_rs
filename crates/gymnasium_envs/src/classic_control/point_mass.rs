//! PointMass2D: a planar point-mass thruster — the classic-control roster's first environment
//! with a MULTI-DIMENSIONAL continuous action whose bounds DIFFER per dimension (`ax ∈ [-1, 1]`,
//! `ay ∈ [-2, 2]`). It exists to exercise the per-dimension action-bounds contract that a scalar
//! bound cannot express (every other continuous env here is 1-dim); it has no Python Gymnasium
//! counterpart, so its dynamics are pinned by in-repo golden traces instead of a parity harness.

use std::any;
use std::f64::consts;
use std::time::Duration;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    Env, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use super::contract::ClassicState;
use super::lanes::{LaneDynamics, LaneStep};
use super::point_mass_params::PointMassParams;
use super::{
    ContinuousAction, Observation, RenderSize, impl_classic_config, impl_classic_parameterized,
};

/// Canonical registry ID for the PointMass2D environment.
pub const POINT_MASS_ID: &str = "rs/classic_control/point_mass";
/// Registry time limit for PointMass2D, in environment steps.
pub const POINT_MASS_MAX_EPISODE_STEPS: u64 = 200;

/// Internal state: planar position and velocity. The observation IS the state
/// (4-dim `[x, y, vx, vy]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointMassState {
    /// Horizontal position in the arena.
    pub x: f64,
    /// Vertical position in the arena.
    pub y: f64,
    /// Horizontal velocity.
    pub vx: f64,
    /// Vertical velocity.
    pub vy: f64,
}

impl PointMassState {
    /// Construct a state from planar position and velocity components.
    #[must_use]
    pub const fn new(x: f64, y: f64, vx: f64, vy: f64) -> Self {
        Self { x, y, vx, vy }
    }

    /// The observation tensor `[x, y, vx, vy]` of this state, narrowed to `f32`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`] errors;
    /// the shape is always the four values passed, so this does not fail in practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        super::observation([self.x, self.y, self.vx, self.vy])
    }
}

impl ClassicState for PointMassState {
    type Params = PointMassParams;
    const ENV_NAME: &'static str = "PointMass";
    const FIELD_NAMES: &'static [&'static str] = &["x", "y", "vx", "vy"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [x, y, vx, vy] = values else {
            return None;
        };
        Some(Self::new(*x, *y, *vx, *vy))
    }

    fn validate(&self, params: &PointMassParams) -> GymnasiumResult<()> {
        let arena = params.arena_bound;
        let max_speed = params.max_speed;
        for (field, value) in [("x", self.x), ("y", self.y)] {
            super::validate_state_field("PointMass", field, value, -arena..=arena)?;
        }
        for (field, value) in [("vx", self.vx), ("vy", self.vy)] {
            super::validate_state_field("PointMass", field, value, -max_speed..=max_speed)?;
        }
        Ok(())
    }
}

/// Construction options for [`PointMassEnv`].
#[derive(Clone, Debug, Default)]
pub struct PointMassConfig {
    /// Optional random-generator seed used for reset sampling.
    pub seed: Option<u64>,
    /// Output requested from calls to `render`.
    pub render_mode: RenderMode,
    /// Optional state used by every reset instead of sampling a new state.
    pub initial_state: Option<PointMassState>,
    /// Reset draws the initial distance-from-origin uniformly from
    /// `[reset_radius_low, reset_radius_high)` (velocity starts at 0); defaults `1.5`/`2.5`.
    /// Physics, reset distribution, and declared bounds, owned by [`PointMassParams`].
    pub params: PointMassParams,
}

impl PointMassConfig {
    /// Set the `[low, high)` ring every reset draws the initial distance-from-origin from.
    ///
    /// Validated at construction ([`Env::new`]): the bounds must be finite, ordered
    /// (`0 <= low < high`), and stay within the arena (`high <= 3`) so every accepted
    /// configuration resets inside the declared observation space.
    #[must_use]
    pub fn with_reset_radius(mut self, low: f64, high: f64) -> Self {
        self.params.reset_radius_low = low;
        self.params.reset_radius_high = high;
        self
    }
}

impl_classic_config!(PointMassConfig, PointMassState, PointMassParams);

/// Continuous two-dimensional point-mass environment with independent thrust bounds.
#[derive(Debug)]
pub struct PointMassEnv {
    cfg: PointMassConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<PointMassState>,
}

impl PointMassEnv {
    /// Return the current state, or `None` before the first reset.
    #[must_use]
    pub const fn state(&self) -> Option<PointMassState> {
        self.state
    }

    /// Build the 2-dim `[ax, ay]` thrust action tensor.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`] errors;
    /// the shape is always `[2]`, so this does not fail in practice. The thrusts are not checked
    /// here; [`Env::step`] refuses non-finite values and clips ones outside the bounds.
    pub fn action(ax: f32, ay: f32) -> GymnasiumResult<ContinuousAction> {
        TensorLike::from_shape_vec(&[2], vec![ax, ay])
    }

    /// The registration spec: canonical ID, alias, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvSpec::new_rs`], [`EnvSpec::with_alias`],
    /// [`EnvSpec::with_max_episode_steps`], [`EnvSpec::with_decision_interval`] and
    /// [`EnvSpec::with_reward_range`]. The inputs are fixed values that satisfy them, so this does
    /// not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        // Over in-action-space thrusts the per-step reward is
        // `-(‖p‖ + 0.05·‖a‖²)`: `‖p‖ ≤ √(2·3²) = √18` and `‖a‖² ≤ 1² + 2² = 5`,
        // rounded to the emitted f32 reward. The env never terminates (the
        // registry's TimeLimit truncates at 200 steps — Pendulum's precedent).
        EnvSpec::new_rs(POINT_MASS_ID, any::type_name::<Self>())?
            .with_alias("rs/classic_control/pointmass")?
            .with_max_episode_steps(POINT_MASS_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(50))?
            .with_reward_range(
                Some(Self::reward_lower_bound(&PointMassParams::default())),
                Some(0.0),
            )
            .map(super::finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        let params = self.cfg.params;
        spec.with_decision_interval(Duration::from_secs_f64(params.dt))?
            .with_reward_range(Some(Self::reward_lower_bound(&params)), Some(0.0))
    }

    fn reward_lower_bound(params: &PointMassParams) -> f64 {
        // Bound each consumed f32 action component independently. Keep step's
        // f64 arithmetic grouping and final reward rounding, including the
        // position at the arena corner. The penalty prices the clipped action, so this bounds
        // every admitted action.
        let (low, high) = params.action_bounds_f32();
        let ax = f64::from(low[0].abs().max(high[0].abs()));
        let ay = f64::from(low[1].abs().max(high[1].abs()));
        let arena = params.arena_bound;
        let distance = (arena * arena + arena * arena).sqrt();
        let action_penalty = params.action_cost * (ax * ax + ay * ay);
        f64::from((-(distance + action_penalty)) as f32)
    }

    fn reset_state(&mut self) -> PointMassState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| sample_initial_state(&self.cfg.params, &mut self.rng))
    }

    /// One reset, optionally pinned to an exact state and tagged.
    ///
    /// A pinned state consumes no draw, so replaying a recorded level leaves the random stream
    /// where the caller's seeding put it.
    fn reset_core_with(
        &mut self,
        pinned: Option<PointMassState>,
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

        Ok(ResetReturn {
            observation: state.observation()?,
            info: super::contract::reset_info(&self.cfg.params, tag),
        })
    }

    fn reset_core(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_core_with(None, None)
    }

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "PointMass x={:.6} y={:.6} vx={:.6} vy={:.6}\n{}",
                state.x,
                state.y,
                state.vx,
                state.vy,
                super::visual::point_mass_strip(state, &self.cfg.params),
            ),
            None => super::needs_reset_text("PointMass"),
        }
    }
}

/// One axis of the point-mass integration: drag-damped velocity update, per-component
/// velocity clamp, position clamp to the arena with an inelastic wall stop (a position that
/// hits a wall zeroes THAT component's velocity if it still points into the wall).
fn integrate_axis(
    position: f64,
    velocity: f64,
    thrust: f64,
    params: &PointMassParams,
) -> (f64, f64) {
    let dt = params.dt;
    let arena = params.arena_bound;
    let mut velocity = velocity + thrust * dt - params.drag * velocity * dt;
    velocity = velocity.clamp(-params.max_speed, params.max_speed);
    let position_unclamped = position + velocity * dt;
    let position = position_unclamped.clamp(-arena, arena);
    if (position == -arena && velocity < 0.0) || (position == arena && velocity > 0.0) {
        velocity = 0.0;
    }
    (position, velocity)
}

impl Env for PointMassEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = PointMassConfig;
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

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        validate_point_mass_params(&cfg.params, cfg.initial_state)?;

        let params = cfg.params;
        Ok(Self {
            rng: super::seeded_rng(cfg.seed),
            cfg,
            // Per-dimension bounds are the point of this env: dim 0 (ax) in [-1, 1],
            // dim 1 (ay) in [-2, 2] — inexpressible via `new_identical_bounds`.
            action_space: {
                let (low, high) = params.action_bounds_f32();
                BoxSpace::new_independent_bounds(
                    vec![2],
                    vec![(low[0], high[0]), (low[1], high[1])],
                )?
            },
            observation_space: {
                let arena = params.arena_bound as f32;
                let max_speed = params.max_speed as f32;
                BoxSpace::new_independent_bounds(
                    vec![4],
                    vec![
                        (-arena, arena),
                        (-arena, arena),
                        (-max_speed, max_speed),
                        (-max_speed, max_speed),
                    ],
                )?
            },
            state: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let raw = extract_point_mass_action(&action)?;
        let state = self
            .state
            .ok_or_else(|| super::step_before_reset("PointMass"))?;

        let step = Self::step_lane(&self.cfg.params, state, &mut (), &raw, &mut self.rng)?;
        self.state = Some(step.state);

        Ok(StepReturn {
            observation: step.state.observation()?,
            reward: step.reward,
            terminated: false,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.reset_core()
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        super::contract::decode_reset_request::<Self, PointMassState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        // Decode and validate the whole candidate before reseeding or publishing parameters.
        let (pinned, tag) =
            super::contract::decode_reset_request::<Self, PointMassState>(self, &options)?
                .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        super::render_frame(
            &self.cfg.render_mode,
            "PointMass",
            RenderSize::AspectAtHeight { height: 400 },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| super::scene_before_reset("PointMass"))?;
                Ok(super::visual::point_mass_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

/// Extract the 2-dim `[ax, ay]` thrust from a continuous action. Validates shape, contiguity,
/// and finiteness — NOT bounds: like the other continuous envs, out-of-bounds thrusts are
/// clipped in `step`, mirroring Gymnasium's continuous-action convention.
fn extract_point_mass_action(action: &ContinuousAction) -> GymnasiumResult<[f32; 2]> {
    if action.shape() != [2] {
        return Err(GymnasiumError::ValueError(format!(
            "PointMass action must have shape [2], got {:?}",
            action.shape(),
        )));
    }
    if action.as_slice_memory_order().is_none() {
        return Err(GymnasiumError::ValueError(
            "PointMass action must be contiguous".to_string(),
        ));
    }
    // Read in logical order: a reversed view is contiguous, but its memory order is [ay, ax].
    let values = [action[[0].as_slice()], action[[1].as_slice()]];
    for (dimension, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(GymnasiumError::ValueError(format!(
                "PointMass action must be finite, got {value} at dimension {dimension}",
            )));
        }
    }
    Ok(values)
}

impl_classic_parameterized! {
    /// PointMass's parameters, through the shared contract.
    PointMassEnv, PointMassState, PointMassParams
}

/// Every check the constructor applies to the parameters, then to the pinned initial state.
fn validate_point_mass_params(
    params: &PointMassParams,
    initial_state: Option<PointMassState>,
) -> GymnasiumResult<()> {
    super::validate_finite_config("PointMass", "reset_radius_low", params.reset_radius_low)?;
    super::validate_finite_config("PointMass", "reset_radius_high", params.reset_radius_high)?;
    super::contract::validate_params_and_state(params, initial_state)
}

fn sample_initial_state(params: &PointMassParams, rng: &mut StdRng) -> PointMassState {
    use rand::RngExt;

    // Draw order is part of the seeded contract: radius first, then angle.
    let radius = rng.random_range(params.reset_radius_low..params.reset_radius_high);
    let angle = rng.random_range(0.0..(2.0 * consts::PI));
    PointMassState::new(radius * angle.cos(), radius * angle.sin(), 0.0, 0.0)
}

/// PointMass's per-lane dynamics, shared with [`super::batch::HostBatchEnv`].
impl LaneDynamics for PointMassEnv {
    type Params = PointMassParams;
    type State = PointMassState;
    type Memory = ();
    type ActionElem = f32;

    const ENV_NAME: &'static str = "PointMass";
    const ACTION_DIM: usize = 2;
    const OBSERVATION_SHAPE: &'static [usize] = &[4];
    const OBSERVATION_LEN: usize = 4;
    const LANE_STEP_NS: u64 = 9;

    fn validate_construction(params: &PointMassParams) -> GymnasiumResult<()> {
        validate_point_mass_params(params, None)
    }

    fn admit_action(_params: &PointMassParams, action: &[f32]) -> GymnasiumResult<()> {
        super::lanes::admit_finite("PointMass", 2, action)
    }

    fn sample_state(params: &PointMassParams, rng: &mut StdRng) -> PointMassState {
        sample_initial_state(params, rng)
    }

    fn step_lane(
        params: &PointMassParams,
        state: PointMassState,
        _memory: &mut (),
        raw: &[f32],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<PointMassState>> {
        // Like the other continuous envs this CLIPS (does not reject) out-of-bounds thrusts —
        // per dimension, into each dimension's OWN bounds, in f32 (the action dtype) before the
        // f64 dynamics. A native task has no reference to reproduce, so the whole step, the
        // penalty included, sees the clipped action: the row behaves exactly as if it had been
        // given the action clipped to its space.
        let (action_low, action_high) = params.action_bounds_f32();
        let ax = f64::from(raw[0].clamp(action_low[0], action_high[0]));
        let ay = f64::from(raw[1].clamp(action_low[1], action_high[1]));

        let (x, vx) = integrate_axis(state.x, state.vx, ax, params);
        let (y, vy) = integrate_axis(state.y, state.vy, ay, params);
        let next = PointMassState::new(x, y, vx, vy);

        // Dense, always <= 0: `-(‖p'‖ + 0.05·‖a‖²)` on the POST-step position (the reward scores
        // the state this step produced) and the clipped action, computed in f64 then narrowed to
        // the f32 reward dtype, so it stays inside the published reward range. The goal is the
        // origin; the env never terminates (the registry's TimeLimit truncates at 200 steps).
        let distance = (x * x + y * y).sqrt();
        let action_penalty = params.action_cost * (ax * ax + ay * ay);
        let reward = -(distance + action_penalty);

        Ok(LaneStep {
            state: next,
            reward: reward as f32,
            terminated: false,
        })
    }

    fn write_observation(_params: &PointMassParams, state: &PointMassState, out: &mut [f32]) {
        super::write_f64_observation(out, [state.x, state.y, state.vx, state.vy]);
    }

    fn frame_rate(params: &PointMassParams) -> u32 {
        (1.0 / params.dt).round() as u32
    }

    fn scene(params: &PointMassParams, state: &PointMassState) -> Scene {
        super::visual::point_mass_scene(*state, params)
    }
}

/// Register [`PointMassEnv`] in `registry` under [`PointMassEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the canonical ID or its alias
/// `rs/classic_control/pointmass` is already registered in `registry` as an ID or alias.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<PointMassEnv>(PointMassEnv::spec()?)
}
