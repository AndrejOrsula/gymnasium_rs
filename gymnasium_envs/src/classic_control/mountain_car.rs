use gymnasium_core::{
    space::{BoxSpace, DiscreteSpace},
    Env, EnvConfig, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderFrame,
    RenderMode, RenderOutput, ResetReturn, StepReturn,
};
use rand::{rngs::SmallRng, Rng, SeedableRng};

use super::{discrete_action, extract_discrete_action, observation, DiscreteAction, Observation};

pub const MOUNTAIN_CAR_ID: &str = "rs/classic_control/mountain_car";
pub const MOUNTAIN_CAR_MAX_EPISODE_STEPS: u64 = 200;

const MIN_POSITION: f64 = -1.2;
const MAX_POSITION: f64 = 0.6;
const MAX_SPEED: f64 = 0.07;
const GOAL_POSITION: f64 = 0.5;
const FORCE: f64 = 0.001;
const GRAVITY: f64 = 0.0025;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MountainCarState {
    pub position: f64,
    pub velocity: f64,
}

impl MountainCarState {
    #[must_use]
    pub const fn new(position: f64, velocity: f64) -> Self {
        Self { position, velocity }
    }

    pub fn observation(self) -> GymnasiumResult<Observation> {
        observation([self.position, self.velocity])
    }
}

#[derive(Clone, Debug)]
pub struct MountainCarConfig {
    pub seed: Option<u64>,
    pub render_mode: RenderMode,
    pub initial_state: Option<MountainCarState>,
    pub reset_low: f64,
    pub reset_high: f64,
    pub goal_velocity: f64,
}

impl Default for MountainCarConfig {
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

impl MountainCarConfig {
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    #[must_use]
    pub fn with_initial_state(mut self, state: MountainCarState) -> Self {
        self.initial_state = Some(state);
        self
    }

    #[must_use]
    pub fn with_reset_bounds(mut self, low: f64, high: f64) -> Self {
        self.reset_low = low;
        self.reset_high = high;
        self
    }

    #[must_use]
    pub fn with_goal_velocity(mut self, goal_velocity: f64) -> Self {
        self.goal_velocity = goal_velocity;
        self
    }
}

impl EnvConfig for MountainCarConfig {
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}

pub struct MountainCarEnv {
    cfg: MountainCarConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: SmallRng,
    state: Option<MountainCarState>,
}

impl MountainCarEnv {
    #[must_use]
    pub const fn state(&self) -> Option<MountainCarState> {
        self.state
    }

    pub fn action(action: usize) -> GymnasiumResult<DiscreteAction> {
        discrete_action(action)
    }

    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(MOUNTAIN_CAR_ID, std::any::type_name::<Self>())?
            .with_alias("rs/classic_control/mountaincar")?
            .with_max_episode_steps(MOUNTAIN_CAR_MAX_EPISODE_STEPS)?
            .with_reward_range(Some(-1.0), Some(-1.0))
            .map(|spec| {
                spec.with_provider("gymnasium_rs").with_render_modes(vec![
                    RenderMode::None,
                    RenderMode::Text,
                    RenderMode::Human,
                ])
            })
    }

    fn sample_initial_state(&mut self) -> MountainCarState {
        MountainCarState::new(
            self.rng
                .random_range(self.cfg.reset_low..self.cfg.reset_high),
            0.0,
        )
    }

    fn reset_state(&mut self) -> MountainCarState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| self.sample_initial_state())
    }

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "MountainCar position={:.6} velocity={:.6}\n{}",
                state.position,
                state.velocity,
                mountain_track(state.position),
            ),
            None => "MountainCar <needs reset>".to_string(),
        }
    }
}

impl Env for MountainCarEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = MountainCarConfig;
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

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        if cfg.reset_low >= cfg.reset_high {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCar reset_low must be smaller than reset_high ({} >= {})",
                cfg.reset_low, cfg.reset_high,
            )));
        }

        Ok(Self {
            rng: cfg
                .seed
                .map_or_else(SmallRng::from_os_rng, SmallRng::seed_from_u64),
            cfg,
            action_space: DiscreteSpace::new(3)?,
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
        let action = extract_discrete_action(&self.action_space, &action, "MountainCar")?;
        let state = self.state.ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("MountainCar step called before reset".to_string())
        })?;

        let mut velocity =
            state.velocity + (action as f64 - 1.0) * FORCE - (3.0 * state.position).cos() * GRAVITY;
        velocity = velocity.clamp(-MAX_SPEED, MAX_SPEED);

        let mut position = state.position + velocity;
        position = position.clamp(MIN_POSITION, MAX_POSITION);
        if position == MIN_POSITION && velocity < 0.0 {
            velocity = 0.0;
        }

        let next = MountainCarState::new(position, velocity);
        let terminated = position >= GOAL_POSITION && velocity >= self.cfg.goal_velocity;
        self.state = Some(next);

        Ok(StepReturn {
            observation: next.observation()?,
            reward: -1.0,
            terminated,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        let state = self.reset_state();
        self.state = Some(state);
        Ok(ResetReturn {
            observation: state.observation()?,
            info: Info::new(),
        })
    }

    fn render(&mut self) -> GymnasiumResult<Box<dyn RenderOutput>> {
        match self.cfg.render_mode {
            RenderMode::None => Ok(Box::new(RenderFrame::None)),
            RenderMode::Human | RenderMode::Text => {
                Ok(Box::new(RenderFrame::text(self.render_text())))
            }
            RenderMode::Image => Err(GymnasiumError::DependencyError(
                "MountainCar RGB rendering is not implemented in the headless env crate"
                    .to_string(),
            )),
            RenderMode::Other(ref mode) if mode == "ansi" => {
                Ok(Box::new(RenderFrame::text(self.render_text())))
            }
            RenderMode::Other(ref mode) => Err(GymnasiumError::ValueError(format!(
                "MountainCar render mode '{mode}' is not supported",
            ))),
        }
    }
}

pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<MountainCarEnv>(MountainCarEnv::spec()?)
}

fn mountain_track(position: f64) -> String {
    const WIDTH: usize = 41;
    let normalized = ((position - MIN_POSITION) / (MAX_POSITION - MIN_POSITION)).clamp(0.0, 1.0);
    let car_index = (normalized * (WIDTH - 1) as f64).round() as usize;
    let goal_index = (((GOAL_POSITION - MIN_POSITION) / (MAX_POSITION - MIN_POSITION))
        * (WIDTH - 1) as f64)
        .round() as usize;
    let mut chars = vec!['-'; WIDTH];
    chars[goal_index] = 'G';
    chars[car_index] = 'C';
    chars.into_iter().collect()
}
