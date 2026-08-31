//! PointMass2D: a planar point-mass thruster — the classic-control roster's first environment
//! with a MULTI-DIMENSIONAL continuous action whose bounds DIFFER per dimension (`ax ∈ [-1, 1]`,
//! `ay ∈ [-2, 2]`). It exists to exercise the per-dimension action-bounds contract that a scalar
//! bound cannot express (every other continuous env here is 1-dim); it has no Python Gymnasium
//! counterpart, so its dynamics are pinned by in-repo golden traces instead of a parity harness.

use std::time::Duration;

use gymnasium_core::{
    space::BoxSpace, Env, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderMode,
    RenderOutput, ResetOptions, ResetReturn, StepReturn,
};
use rand::{rngs::StdRng, RngExt};

use super::{
    finish_spec, impl_classic_config, observation, render_frame, seeded_rng,
    validate_finite_config, validate_state_field, ContinuousAction, Observation,
};

pub const POINT_MASS_ID: &str = "rs/classic_control/point_mass";
pub const POINT_MASS_MAX_EPISODE_STEPS: u64 = 200;

// Physics constants. The env is original to this repository (no upstream reference); the
// documented contract is this file plus the golden traces in `dynamics_traces.rs`.
/// Positions live in the square arena `[-ARENA_BOUND, ARENA_BOUND]^2`.
const ARENA_BOUND: f64 = 3.0;
/// Per-COMPONENT velocity clamp (a documented choice: each of `vx`/`vy` is clamped to
/// `[-MAX_SPEED, MAX_SPEED]` independently, not the speed norm, mirroring how every other
/// classic-control env clamps its scalar velocity).
const MAX_SPEED: f64 = 5.0;
/// Integration timestep (Pendulum's `DT` precedent).
const DT: f64 = 0.05;
/// Linear drag coefficient: `v' = v + a·dt - DRAG·v·dt`.
const DRAG: f64 = 0.1;
/// Weight of the `‖a‖²` action penalty in the reward.
const ACTION_COST: f64 = 0.05;
/// Per-dimension action bounds — deliberately DIFFERENT per dimension (the whole point of this
/// env): thrust `ax ∈ [-1, 1]`, `ay ∈ [-2, 2]`.
const ACTION_LOW: [f32; 2] = [-1.0, -2.0];
const ACTION_HIGH: [f32; 2] = [1.0, 2.0];
/// Reset draws `‖p‖` uniformly from the outer ring `[RESET_RADIUS_LOW, RESET_RADIUS_HIGH)`.
const RESET_RADIUS_LOW: f64 = 1.5;
const RESET_RADIUS_HIGH: f64 = 2.5;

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
    pub reset_radius_low: f64,
    pub reset_radius_high: f64,
}

impl Default for PointMassConfig {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
            reset_radius_low: RESET_RADIUS_LOW,
            reset_radius_high: RESET_RADIUS_HIGH,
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
        self.reset_radius_low = low;
        self.reset_radius_high = high;
        self
    }
}

impl_classic_config!(PointMassConfig, PointMassState);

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

    fn sample_initial_state(&mut self) -> PointMassState {
        // Draw order is part of the seeded contract: radius first, then angle.
        let radius = self
            .rng
            .random_range(self.cfg.reset_radius_low..self.cfg.reset_radius_high);
        let angle = self.rng.random_range(0.0..(2.0 * std::f64::consts::PI));
        PointMassState::new(radius * angle.cos(), radius * angle.sin(), 0.0, 0.0)
    }

    fn reset_state(&mut self) -> PointMassState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| self.sample_initial_state())
    }

    fn reset_core(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        let state = self.reset_state();
        self.state = Some(state);
        Ok(ResetReturn {
            observation: state.observation()?,
            info: Info::new(),
        })
    }

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "PointMass x={:.6} y={:.6} vx={:.6} vy={:.6}",
                state.x, state.y, state.vx, state.vy,
            ),
            None => "PointMass <needs reset>".to_string(),
        }
    }
}

/// One axis of the point-mass integration: drag-damped velocity update, per-component
/// velocity clamp, position clamp to the arena with an inelastic wall stop (a position that
/// hits a wall zeroes THAT component's velocity if it still points into the wall).
fn integrate_axis(position: f64, velocity: f64, thrust: f64) -> (f64, f64) {
    let mut velocity = velocity + thrust * DT - DRAG * velocity * DT;
    velocity = velocity.clamp(-MAX_SPEED, MAX_SPEED);
    let position_unclamped = position + velocity * DT;
    let position = position_unclamped.clamp(-ARENA_BOUND, ARENA_BOUND);
    if (position == -ARENA_BOUND && velocity < 0.0) || (position == ARENA_BOUND && velocity > 0.0) {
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
        validate_finite_config("PointMass", "reset_radius_low", cfg.reset_radius_low)?;
        validate_finite_config("PointMass", "reset_radius_high", cfg.reset_radius_high)?;
        if cfg.reset_radius_low < 0.0
            || cfg.reset_radius_low >= cfg.reset_radius_high
            || cfg.reset_radius_high > ARENA_BOUND
        {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "PointMass reset radius ring [{}, {}) must satisfy 0 <= low < high <= {ARENA_BOUND} \
                 so every reset lands inside the declared observation space",
                cfg.reset_radius_low, cfg.reset_radius_high,
            )));
        }
        if let Some(state) = cfg.initial_state {
            for (field, value) in [("x", state.x), ("y", state.y)] {
                validate_state_field("PointMass", field, value, -ARENA_BOUND..=ARENA_BOUND)?;
            }
            for (field, value) in [("vx", state.vx), ("vy", state.vy)] {
                validate_state_field("PointMass", field, value, -MAX_SPEED..=MAX_SPEED)?;
            }
        }

        Ok(Self {
            rng: seeded_rng(cfg.seed),
            cfg,
            // Per-dimension bounds are the point of this env: dim 0 (ax) in [-1, 1],
            // dim 1 (ay) in [-2, 2] — inexpressible via `new_identical_bounds`.
            action_space: BoxSpace::new_independent_bounds(
                vec![2],
                vec![
                    (ACTION_LOW[0], ACTION_HIGH[0]),
                    (ACTION_LOW[1], ACTION_HIGH[1]),
                ],
            )?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![4],
                vec![
                    (-(ARENA_BOUND as f32), ARENA_BOUND as f32),
                    (-(ARENA_BOUND as f32), ARENA_BOUND as f32),
                    (-(MAX_SPEED as f32), MAX_SPEED as f32),
                    (-(MAX_SPEED as f32), MAX_SPEED as f32),
                ],
            )?,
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
        let ax = f64::from(raw[0].clamp(ACTION_LOW[0], ACTION_HIGH[0]));
        let ay = f64::from(raw[1].clamp(ACTION_LOW[1], ACTION_HIGH[1]));

        let (x, vx) = integrate_axis(state.x, state.vx, ax);
        let (y, vy) = integrate_axis(state.y, state.vy, ay);
        let next = PointMassState::new(x, y, vx, vy);
        self.state = Some(next);

        // Dense, always <= 0: `-(‖p'‖ + 0.05·‖a‖²)` on the POST-step position (the reward scores
        // the state this step produced) and the RAW action, computed in f64 then narrowed to the
        // f32 reward dtype. The goal is the origin; the env never terminates (the registry's
        // TimeLimit truncates at 200 steps).
        let distance = (x * x + y * y).sqrt();
        let action_penalty = ACTION_COST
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

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        if let Some(seed) = options.native_scalar_seed()? {
            self.rng = seeded_rng(Some(seed));
        }
        self.reset_core()
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render_frame(
            &self.cfg.render_mode,
            "PointMass",
            || self.render_text(),
            || {
                self.state
                    .ok_or_else(|| {
                        GymnasiumError::EnvLifecycleError(
                            "PointMass scene render requires reset before render".to_string(),
                        )
                    })?
                    .observation()
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some((1.0 / DT).round() as u32)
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

pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<PointMassEnv>(PointMassEnv::spec()?)
}
