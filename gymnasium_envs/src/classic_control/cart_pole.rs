use gymnasium_core::{
    space::{BoxSpace, DiscreteSpace},
    Env, EnvConfig, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderFrame,
    RenderMode, RenderOutput, ResetReturn, StepReturn,
};
use rand::{rngs::SmallRng, Rng, SeedableRng};

use super::{discrete_action, extract_discrete_action, observation, DiscreteAction, Observation};

pub const CART_POLE_ID: &str = "rs/classic_control/cart_pole";
pub const CART_POLE_MAX_EPISODE_STEPS: u64 = 500;

const GRAVITY: f64 = 9.8;
const MASS_CART: f64 = 1.0;
const MASS_POLE: f64 = 0.1;
const TOTAL_MASS: f64 = MASS_CART + MASS_POLE;
const LENGTH: f64 = 0.5;
const POLE_MASS_LENGTH: f64 = MASS_POLE * LENGTH;
const FORCE_MAG: f64 = 10.0;
const TAU: f64 = 0.02;
const THETA_THRESHOLD_RADIANS: f64 = 12.0 * 2.0 * std::f64::consts::PI / 360.0;
const X_THRESHOLD: f64 = 2.4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartPoleState {
    pub x: f64,
    pub x_dot: f64,
    pub theta: f64,
    pub theta_dot: f64,
}

impl CartPoleState {
    #[must_use]
    pub const fn new(x: f64, x_dot: f64, theta: f64, theta_dot: f64) -> Self {
        Self {
            x,
            x_dot,
            theta,
            theta_dot,
        }
    }

    pub fn observation(self) -> GymnasiumResult<Observation> {
        observation([self.x, self.x_dot, self.theta, self.theta_dot])
    }
}

#[derive(Clone, Debug)]
pub struct CartPoleConfig {
    pub seed: Option<u64>,
    pub render_mode: RenderMode,
    pub initial_state: Option<CartPoleState>,
    pub reset_low: f64,
    pub reset_high: f64,
    pub sutton_barto_reward: bool,
}

impl Default for CartPoleConfig {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
            reset_low: -0.05,
            reset_high: 0.05,
            sutton_barto_reward: false,
        }
    }
}

impl CartPoleConfig {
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
    pub fn with_initial_state(mut self, state: CartPoleState) -> Self {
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
    pub fn with_sutton_barto_reward(mut self, enabled: bool) -> Self {
        self.sutton_barto_reward = enabled;
        self
    }
}

impl EnvConfig for CartPoleConfig {
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}

pub struct CartPoleEnv {
    cfg: CartPoleConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: SmallRng,
    state: Option<CartPoleState>,
    steps_beyond_terminated: Option<u64>,
}

impl CartPoleEnv {
    #[must_use]
    pub const fn state(&self) -> Option<CartPoleState> {
        self.state
    }

    pub fn action(action: usize) -> GymnasiumResult<DiscreteAction> {
        discrete_action(action)
    }

    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(CART_POLE_ID, std::any::type_name::<Self>())?
            .with_alias("rs/classic_control/cartpole")?
            .with_max_episode_steps(CART_POLE_MAX_EPISODE_STEPS)?
            .with_reward_range(Some(0.0), Some(1.0))
            .map(|spec| {
                spec.with_provider("gymnasium_rs").with_render_modes(vec![
                    RenderMode::None,
                    RenderMode::Text,
                    RenderMode::Human,
                ])
            })
    }

    fn sample_initial_state(&mut self) -> CartPoleState {
        let low = self.cfg.reset_low;
        let high = self.cfg.reset_high;
        CartPoleState::new(
            self.rng.random_range(low..high),
            self.rng.random_range(low..high),
            self.rng.random_range(low..high),
            self.rng.random_range(low..high),
        )
    }

    fn reset_state(&mut self) -> CartPoleState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| self.sample_initial_state())
    }

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "CartPole x={:.6} x_dot={:.6} theta={:.6} theta_dot={:.6}\n{}",
                state.x,
                state.x_dot,
                state.theta,
                state.theta_dot,
                cart_track(state.x),
            ),
            None => "CartPole <needs reset>".to_string(),
        }
    }
}

impl Env for CartPoleEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = CartPoleConfig;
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
                "CartPole reset_low must be smaller than reset_high ({} >= {})",
                cfg.reset_low, cfg.reset_high,
            )));
        }

        let high = [
            X_THRESHOLD * 2.0,
            f64::INFINITY,
            THETA_THRESHOLD_RADIANS * 2.0,
            f64::INFINITY,
        ];
        let observation_space = BoxSpace::new_independent_bounds(
            vec![4],
            high.into_iter()
                .map(|value| (-(value as f32), value as f32))
                .collect(),
        )?;

        Ok(Self {
            rng: cfg
                .seed
                .map_or_else(SmallRng::from_os_rng, SmallRng::seed_from_u64),
            cfg,
            action_space: DiscreteSpace::new(2)?,
            observation_space,
            state: None,
            steps_beyond_terminated: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let action = extract_discrete_action(&self.action_space, &action, "CartPole")?;
        let state = self.state.ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("CartPole step called before reset".to_string())
        })?;

        let force = if action == 1 { FORCE_MAG } else { -FORCE_MAG };
        let cos_theta = state.theta.cos();
        let sin_theta = state.theta.sin();

        let temp = (force + POLE_MASS_LENGTH * state.theta_dot.powi(2) * sin_theta) / TOTAL_MASS;
        let theta_acc = (GRAVITY * sin_theta - cos_theta * temp)
            / (LENGTH * (4.0 / 3.0 - MASS_POLE * cos_theta.powi(2) / TOTAL_MASS));
        let x_acc = temp - POLE_MASS_LENGTH * theta_acc * cos_theta / TOTAL_MASS;

        let next = CartPoleState::new(
            state.x + TAU * state.x_dot,
            state.x_dot + TAU * x_acc,
            state.theta + TAU * state.theta_dot,
            state.theta_dot + TAU * theta_acc,
        );

        let terminated = next.x < -X_THRESHOLD
            || next.x > X_THRESHOLD
            || next.theta < -THETA_THRESHOLD_RADIANS
            || next.theta > THETA_THRESHOLD_RADIANS;

        let reward = if terminated {
            if let Some(steps) = &mut self.steps_beyond_terminated {
                *steps += 1;
                if self.cfg.sutton_barto_reward {
                    -1.0
                } else {
                    0.0
                }
            } else {
                self.steps_beyond_terminated = Some(0);
                if self.cfg.sutton_barto_reward {
                    -1.0
                } else {
                    1.0
                }
            }
        } else if self.cfg.sutton_barto_reward {
            0.0
        } else {
            1.0
        };

        self.state = Some(next);
        Ok(StepReturn {
            observation: next.observation()?,
            reward,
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
        self.steps_beyond_terminated = None;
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
                "CartPole RGB rendering is not implemented in the headless env crate".to_string(),
            )),
            RenderMode::Other(ref mode) if mode == "ansi" => {
                Ok(Box::new(RenderFrame::text(self.render_text())))
            }
            RenderMode::Other(ref mode) => Err(GymnasiumError::ValueError(format!(
                "CartPole render mode '{mode}' is not supported",
            ))),
        }
    }
}

pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<CartPoleEnv>(CartPoleEnv::spec()?)
}

fn cart_track(x: f64) -> String {
    const WIDTH: usize = 33;
    let normalized = ((x + X_THRESHOLD) / (2.0 * X_THRESHOLD)).clamp(0.0, 1.0);
    let cart_index = (normalized * (WIDTH - 1) as f64).round() as usize;
    let mut chars = vec!['-'; WIDTH];
    chars[cart_index] = 'C';
    chars.into_iter().collect()
}
