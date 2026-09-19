//! PointMass2D: a planar point-mass thruster — the classic-control roster's first environment
//! with a MULTI-DIMENSIONAL continuous action whose bounds DIFFER per dimension (`ax ∈ [-1, 1]`,
//! `ay ∈ [-2, 2]`). It exists to exercise the per-dimension action-bounds contract that a scalar
//! bound cannot express (every other continuous env here is 1-dim); it has no Python Gymnasium
//! counterpart, so its dynamics are pinned by in-repo golden traces instead of a parity harness.

use std::time::Duration;

use gymnasium_core::{
    space::BoxSpace, Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info,
    ParameterizedEnv, Registry, RenderMode, RenderOutput, ResetOptions, ResetReturn, StepReturn,
};
use rand::{rngs::StdRng, RngExt};

use super::point_mass_params as params_owner;
use super::point_mass_params::{PointMassParams, POINT_MASS_PARAM_SCHEMA};
use super::{
    finish_spec, impl_classic_config, observation, render_frame, seeded_rng,
    validate_finite_config, validate_state_field, ContinuousAction, Observation,
};

pub const POINT_MASS_ID: &str = "rs/classic_control/point_mass";
pub const POINT_MASS_MAX_EPISODE_STEPS: u64 = 200;

// The env is original to this repository (no upstream reference); the documented contract is
// this file plus the golden traces in `dynamics_traces.rs`. Every physical constant is owned by
// `point_mass_params`; the three re-bound below are the schema defaults, which the descriptor
// and the scene renderer normalize against so their output stays byte-stable.
/// Default half-width of the square arena `[-ARENA_BOUND, ARENA_BOUND]^2`.
const ARENA_BOUND: f64 = params_owner::DEFAULT_ARENA_BOUND;
/// Default weight of the `‖a‖²` action penalty in the reward.
const ACTION_COST: f64 = params_owner::DEFAULT_ACTION_COST;
/// Default per-dimension action bounds, deliberately DIFFERENT per dimension (the whole point of
/// this env): thrust `ax ∈ [-1, 1]`, `ay ∈ [-2, 2]`.
const ACTION_HIGH: [f32; 2] = params_owner::DEFAULT_ACTION_HIGH;

/// Internal state: planar position and velocity. The observation IS the state
/// (4-dim `[x, y, vx, vy]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointMassState {
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
}

impl PointMassState {
    #[must_use]
    pub const fn new(x: f64, y: f64, vx: f64, vy: f64) -> Self {
        Self { x, y, vx, vy }
    }

    pub fn observation(self) -> GymnasiumResult<Observation> {
        observation([self.x, self.y, self.vx, self.vy])
    }
}

#[derive(Clone, Debug)]
pub struct PointMassConfig {
    pub seed: Option<u64>,
    pub render_mode: RenderMode,
    pub initial_state: Option<PointMassState>,
    /// Reset draws the initial distance-from-origin uniformly from
    /// `[reset_radius_low, reset_radius_high)` (velocity starts at 0); defaults `1.5`/`2.5`.
    /// Physics, reset distribution, and declared bounds, owned by [`PointMassParams`].
    pub params: PointMassParams,
}

impl Default for PointMassConfig {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
            params: PointMassParams::default(),
        }
    }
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

pub struct PointMassEnv {
    cfg: PointMassConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<PointMassState>,
}

impl PointMassEnv {
    #[must_use]
    pub const fn state(&self) -> Option<PointMassState> {
        self.state
    }

    /// Build the 2-dim `[ax, ay]` thrust action tensor.
    pub fn action(ax: f32, ay: f32) -> GymnasiumResult<ContinuousAction> {
        gymnasium_core::backend::TensorLike::from_shape_vec(&[2], vec![ax, ay])
    }

    pub fn spec() -> GymnasiumResult<EnvSpec> {
        // Over in-action-space thrusts the per-step reward is
        // `-(‖p‖ + 0.05·‖a‖²)`: `‖p‖ ≤ √(2·3²) = √18` and `‖a‖² ≤ 1² + 2² = 5`,
        // so the reward lies in `[-(√18 + 0.25), 0]` and the env never terminates
        // (the registry's TimeLimit truncates at 200 steps — Pendulum's precedent).
        let min_reward = -((2.0 * ARENA_BOUND * ARENA_BOUND).sqrt()
            + ACTION_COST
                * (f64::from(ACTION_HIGH[0]) * f64::from(ACTION_HIGH[0])
                    + f64::from(ACTION_HIGH[1]) * f64::from(ACTION_HIGH[1])));
        EnvSpec::new_rs(POINT_MASS_ID, std::any::type_name::<Self>())?
            .with_alias("rs/classic_control/pointmass")?
            .with_max_episode_steps(POINT_MASS_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(50))?
            .with_reward_range(Some(min_reward), Some(0.0))
            .map(finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        let params = self.cfg.params;
        let max_action_x = params.action_low_x.abs().max(params.action_high_x.abs());
        let max_action_y = params.action_low_y.abs().max(params.action_high_y.abs());
        let min_reward = -((2.0 * params.arena_bound * params.arena_bound).sqrt()
            + params.action_cost * (max_action_x * max_action_x + max_action_y * max_action_y));
        spec.with_decision_interval(Duration::from_secs_f64(params.dt))?
            .with_reward_range(Some(min_reward), Some(0.0))
    }

    fn sample_initial_state(&mut self) -> PointMassState {
        // Draw order is part of the seeded contract: radius first, then angle.
        let radius = self
            .rng
            .random_range(self.cfg.params.reset_radius_low..self.cfg.params.reset_radius_high);
        let angle = self.rng.random_range(0.0..(2.0 * std::f64::consts::PI));
        PointMassState::new(radius * angle.cos(), radius * angle.sin(), 0.0, 0.0)
    }

    fn reset_state(&mut self) -> PointMassState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| self.sample_initial_state())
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
                let arena = self.cfg.params.arena_bound;
                let max_speed = self.cfg.params.max_speed;
                for (field, value) in [("x", state.x), ("y", state.y)] {
                    validate_state_field("PointMass", field, value, -arena..=arena)?;
                }
                for (field, value) in [("vx", state.vx), ("vy", state.vy)] {
                    validate_state_field("PointMass", field, value, -max_speed..=max_speed)?;
                }
                state
            }
            None => self.reset_state(),
        };
        self.state = Some(state);

        let mut info = Info::new();
        let non_default = self.cfg.params.to_non_default_map();
        if !non_default.is_empty() {
            info.insert(
                gymnasium_core::PARAMS_KEY,
                gymnasium_core::InfoValue::Map(non_default),
            );
        }
        if let Some(tag) = tag {
            info.insert(
                gymnasium_core::TAG_KEY,
                gymnasium_core::InfoValue::String(tag.to_string()),
            );
        }

        Ok(ResetReturn {
            observation: state.observation()?,
            info,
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
            None => "PointMass <needs reset>".to_string(),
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
        validate_finite_config("PointMass", "reset_radius_low", cfg.params.reset_radius_low)?;
        validate_finite_config(
            "PointMass",
            "reset_radius_high",
            cfg.params.reset_radius_high,
        )?;
        POINT_MASS_PARAM_SCHEMA.check_values(&cfg.params.to_values())?;
        cfg.params.validate()?;
        if let Some(state) = cfg.initial_state {
            let arena = cfg.params.arena_bound;
            let max_speed = cfg.params.max_speed;
            for (field, value) in [("x", state.x), ("y", state.y)] {
                validate_state_field("PointMass", field, value, -arena..=arena)?;
            }
            for (field, value) in [("vx", state.vx), ("vy", state.vy)] {
                validate_state_field("PointMass", field, value, -max_speed..=max_speed)?;
            }
        }

        let params = cfg.params;
        Ok(Self {
            rng: seeded_rng(cfg.seed),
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
        let state = self.state.ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("PointMass step called before reset".to_string())
        })?;

        // Like the other continuous envs this CLIPS (does not reject) out-of-bounds thrusts —
        // per dimension, into each dimension's OWN bounds, in f32 (the action dtype) before the
        // f64 dynamics. The reward penalty below uses the RAW action (the MountainCarContinuous
        // convention), so the clip and the penalty deliberately see different values.
        let params = self.cfg.params;
        let (action_low, action_high) = params.action_bounds_f32();
        let ax = f64::from(raw[0].clamp(action_low[0], action_high[0]));
        let ay = f64::from(raw[1].clamp(action_low[1], action_high[1]));

        let (x, vx) = integrate_axis(state.x, state.vx, ax, &params);
        let (y, vy) = integrate_axis(state.y, state.vy, ay, &params);
        let next = PointMassState::new(x, y, vx, vy);
        self.state = Some(next);

        // Dense, always <= 0: `-(‖p'‖ + 0.05·‖a‖²)` on the POST-step position (the reward scores
        // the state this step produced) and the RAW action, computed in f64 then narrowed to the
        // f32 reward dtype. The goal is the origin; the env never terminates (the registry's
        // TimeLimit truncates at 200 steps).
        let distance = (x * x + y * y).sqrt();
        let action_penalty = params.action_cost
            * (f64::from(raw[0]) * f64::from(raw[0]) + f64::from(raw[1]) * f64::from(raw[1]));
        let reward = -(distance + action_penalty);

        Ok(StepReturn {
            observation: next.observation()?,
            reward: reward as f32,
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
        options.native_scalar_reset().map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        // Decode and validate the whole candidate before reseeding or publishing parameters.
        let request = options.native_scalar_reset()?;
        let mut params = self.cfg.params;
        if let Some(map) = request.params {
            params.apply_map(map, true)?;
        }

        let pinned = match &request.initial_state {
            Some(values) => {
                let [x, y, vx, vy] = values.as_slice() else {
                    return Err(GymnasiumError::ValueError(format!(
                        "PointMass initial_state needs exactly 4 values [x, y, vx, vy], got {}",
                        values.len()
                    )));
                };
                Some(PointMassState::new(*x, *y, *vx, *vy))
            }
            None => None,
        };
        self.validate_reset_candidate(&params, request.initial_state.as_deref())?;

        if let Some(seed) = request.seed {
            self.rng = seeded_rng(Some(seed));
        }
        if request.params.is_some() {
            self.set_params(params)?;
        }
        self.reset_core_with(pinned, request.tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render_frame(
            &self.cfg.render_mode,
            "PointMass",
            || self.render_text(),
            || {
                let state = self.state.ok_or_else(|| {
                    GymnasiumError::EnvLifecycleError(
                        "PointMass scene render requires reset before render".to_string(),
                    )
                })?;
                Ok(super::visual::point_mass_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some((1.0 / self.cfg.params.dt).round() as u32)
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
    let Some(values) = action.as_slice_memory_order() else {
        return Err(GymnasiumError::ValueError(
            "PointMass action must be contiguous".to_string(),
        ));
    };
    for (dimension, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(GymnasiumError::ValueError(format!(
                "PointMass action must be finite, got {value} at dimension {dimension}",
            )));
        }
    }
    Ok([values[0], values[1]])
}

/// PointMass's parameters, through the shared contract.
impl ParameterizedEnv for PointMassEnv {
    type Params = PointMassParams;

    fn params(&self) -> &Self::Params {
        &self.cfg.params
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        self.validate_params(params)?;
        let Some(values) = initial_state else {
            return Ok(());
        };
        let [x, y, vx, vy] = values else {
            return Err(GymnasiumError::ValueError(format!(
                "PointMass initial_state needs exactly 4 values [x, y, vx, vy], got {}",
                values.len()
            )));
        };
        for (field, value) in [("x", *x), ("y", *y)] {
            validate_state_field(
                "PointMass",
                field,
                value,
                -params.arena_bound..=params.arena_bound,
            )?;
        }
        for (field, value) in [("vx", *vx), ("vy", *vy)] {
            validate_state_field(
                "PointMass",
                field,
                value,
                -params.max_speed..=params.max_speed,
            )?;
        }
        Ok(())
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.cfg.params = params;
        Ok(())
    }
}

pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<PointMassEnv>(PointMassEnv::spec()?)
}
