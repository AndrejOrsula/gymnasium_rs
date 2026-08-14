use gymnasium_core::{
    space::BoxSpace, Env, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderMode,
    RenderOutput, ResetOptions, ResetReturn, StepReturn,
};
use rand::{rngs::StdRng, RngExt};

use super::{
    continuous_action, extract_continuous_action, finish_spec, impl_classic_config, observation,
    render_frame, seeded_rng, validate_finite_config, validate_reset_range, validate_state_field,
    ContinuousAction, Observation,
};

pub const MOUNTAIN_CAR_CONTINUOUS_ID: &str = "rs/classic_control/mountain_car_continuous";
pub const MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS: u64 = 999;

// Physics constants, matching Gymnasium's `Continuous_MountainCarEnv`. Shared with
// the discrete `mountain_car` except the goal (0.45 here vs 0.5) and the continuous
// force/power.
const MIN_POSITION: f64 = -1.2;
const MAX_POSITION: f64 = 0.6;
const MAX_SPEED: f64 = 0.07;
const GOAL_POSITION: f64 = 0.45;
const POWER: f64 = 0.0015;
const GRAVITY: f64 = 0.0025;
const MIN_ACTION: f32 = -1.0;
const MAX_ACTION: f32 = 1.0;

/// Internal state: the car's position along the track and its velocity. The
/// observation IS the state (2-dim `[position, velocity]`), unlike Pendulum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MountainCarContinuousState {
    pub position: f64,
    pub velocity: f64,
}

impl MountainCarContinuousState {
    #[must_use]
    pub const fn new(position: f64, velocity: f64) -> Self {
        Self { position, velocity }
    }

    pub fn observation(self) -> GymnasiumResult<Observation> {
        observation([self.position, self.velocity])
    }
}

#[derive(Clone, Debug)]
pub struct MountainCarContinuousConfig {
    pub seed: Option<u64>,
    pub render_mode: RenderMode,
    pub initial_state: Option<MountainCarContinuousState>,
    /// Reset draws the initial position uniformly from `[reset_low, reset_high)`
    /// (velocity starts at 0); Gymnasium's defaults are `-0.6`/`-0.4`.
    pub reset_low: f64,
    pub reset_high: f64,
    /// Minimum velocity (alongside reaching `goal_position`) required to terminate;
    /// Gymnasium's `goal_velocity` make-argument (default 0.0).
    pub goal_velocity: f64,
}

impl Default for MountainCarContinuousConfig {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
            reset_low: -0.6,
            reset_high: -0.4,
            goal_velocity: 0.0,
        }
    }
}

impl MountainCarContinuousConfig {
    /// Set the `[low, high)` range every reset draws the initial position from.
    ///
    /// Validated at construction ([`Env::new`]): the bounds must be finite,
    /// ordered (`low < high`), and stay within the observation space's position
    /// domain `[MIN_POSITION, MAX_POSITION]`.
    #[must_use]
    pub fn with_reset_bounds(mut self, low: f64, high: f64) -> Self {
        self.reset_low = low;
        self.reset_high = high;
        self
    }

    /// Set the minimum velocity required (alongside the goal position) to
    /// terminate. Must be finite; validated at construction ([`Env::new`]).
    #[must_use]
    pub fn with_goal_velocity(mut self, goal_velocity: f64) -> Self {
        self.goal_velocity = goal_velocity;
        self
    }
}

impl_classic_config!(MountainCarContinuousConfig, MountainCarContinuousState);

pub struct MountainCarContinuousEnv {
    cfg: MountainCarContinuousConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<MountainCarContinuousState>,
}

impl MountainCarContinuousEnv {
    #[must_use]
    pub const fn state(&self) -> Option<MountainCarContinuousState> {
        self.state
    }

    pub fn action(force: f32) -> GymnasiumResult<ContinuousAction> {
        continuous_action(force)
    }

    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(MOUNTAIN_CAR_CONTINUOUS_ID, std::any::type_name::<Self>())?
            .with_alias("rs/classic_control/mountaincarcontinuous")?
            .with_max_episode_steps(MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS)?
            // Over in-action-space forces `[-1, 1]`: the per-step action penalty
            // `-0.1 * a^2` lies in `[-0.1, 0]`, plus the one-off `+100` at the goal.
            .with_reward_range(Some(-0.1), Some(100.0))
            .map(finish_spec)
    }

    fn sample_initial_state(&mut self) -> MountainCarContinuousState {
        MountainCarContinuousState::new(
            self.rng
                .random_range(self.cfg.reset_low..self.cfg.reset_high),
            0.0,
        )
    }

    fn reset_state(&mut self) -> MountainCarContinuousState {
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
                "MountainCarContinuous position={:.6} velocity={:.6}",
                state.position, state.velocity,
            ),
            None => "MountainCarContinuous <needs reset>".to_string(),
        }
    }
}

impl Env for MountainCarContinuousEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = MountainCarContinuousConfig;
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
        validate_reset_range(
            "MountainCarContinuous",
            cfg.reset_low,
            cfg.reset_high,
            MIN_POSITION..=MAX_POSITION,
        )?;
        validate_finite_config("MountainCarContinuous", "goal_velocity", cfg.goal_velocity)?;
        if let Some(state) = cfg.initial_state {
            validate_state_field(
                "MountainCarContinuous",
                "position",
                state.position,
                MIN_POSITION..=MAX_POSITION,
            )?;
            validate_state_field(
                "MountainCarContinuous",
                "velocity",
                state.velocity,
                -MAX_SPEED..=MAX_SPEED,
            )?;
        }

        Ok(Self {
            rng: seeded_rng(cfg.seed),
            cfg,
            action_space: BoxSpace::new_identical_bounds(vec![1], MIN_ACTION, MAX_ACTION)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![2],
                vec![
                    (MIN_POSITION as f32, MAX_POSITION as f32),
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
        let raw = extract_continuous_action(&action, "MountainCarContinuous")?;
        let state = self.state.ok_or_else(|| {
            GymnasiumError::EnvLifecycleError(
                "MountainCarContinuous step called before reset".to_string(),
            )
        })?;

        // Gymnasium clips (not rejects) the force into `[min_action, max_action]`
        // in f32 (the action dtype) before the f64 dynamics; the reward penalty
        // below uses the RAW action, so the clip and the penalty deliberately see
        // different values.
        let force = f64::from(raw.clamp(MIN_ACTION, MAX_ACTION));
        let mut velocity = state.velocity + force * POWER - GRAVITY * (3.0 * state.position).cos();
        velocity = velocity.clamp(-MAX_SPEED, MAX_SPEED);

        let mut position = state.position + velocity;
        position = position.clamp(MIN_POSITION, MAX_POSITION);
        // At the left wall a still-negative velocity is zeroed (an inelastic stop),
        // exactly as in the reference.
        if position == MIN_POSITION && velocity < 0.0 {
            velocity = 0.0;
        }

        let next = MountainCarContinuousState::new(position, velocity);
        let terminated = position >= GOAL_POSITION && velocity >= self.cfg.goal_velocity;
        self.state = Some(next);

        // Reward = 100 on the terminal step, minus `0.1 * a^2` on the RAW action,
        // computed in f64 (matching Gymnasium's `math.pow(a, 2) * 0.1` grouping)
        // then narrowed to the f32 reward dtype.
        let mut reward = if terminated { 100.0_f64 } else { 0.0 };
        reward -= f64::from(raw) * f64::from(raw) * 0.1;

        Ok(StepReturn {
            observation: next.observation()?,
            reward: reward as f32,
            terminated,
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
            "MountainCarContinuous",
            || self.render_text(),
            || {
                self.state
                    .ok_or_else(|| {
                        GymnasiumError::EnvLifecycleError(
                            "MountainCarContinuous scene render requires reset before render"
                                .to_string(),
                        )
                    })?
                    .observation()
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(30)
    }
}

pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<MountainCarContinuousEnv>(MountainCarContinuousEnv::spec()?)
}
