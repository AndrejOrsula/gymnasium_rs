use std::f64::consts::PI;

use gymnasium_core::{
    space::BoxSpace, Env, EnvConfig, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry,
    RenderFrame, RenderMode, RenderOutput, ResetReturn, StepReturn,
};
use rand::{rngs::SmallRng, Rng, SeedableRng};

use super::{
    continuous_action, extract_continuous_action, observation, ContinuousAction, Observation,
};

pub const PENDULUM_ID: &str = "rs/classic_control/pendulum";
pub const PENDULUM_MAX_EPISODE_STEPS: u64 = 200;

// Physics constants, matching Gymnasium's `PendulumEnv`.
const DT: f64 = 0.05;
const MASS: f64 = 1.0;
const LENGTH: f64 = 1.0;
const DEFAULT_GRAVITY: f64 = 10.0;
const MAX_SPEED: f64 = 8.0;
const MAX_TORQUE: f32 = 2.0;
const RESET_THETA_BOUND: f64 = PI;
const RESET_THETADOT_BOUND: f64 = 1.0;

/// Internal Pendulum state: the joint angle and its angular velocity.
///
/// `theta` is NOT wrapped — it accumulates across steps exactly like the
/// Gymnasium reference (only the reward normalizes the angle into `[-pi, pi)`).
/// The observation trig-encodes the angle, so the state (2-dim) differs from
/// the observation (3-dim `[cos theta, sin theta, thetadot]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PendulumState {
    pub theta: f64,
    pub thetadot: f64,
}

impl PendulumState {
    #[must_use]
    pub const fn new(theta: f64, thetadot: f64) -> Self {
        Self { theta, thetadot }
    }

    pub fn observation(self) -> GymnasiumResult<Observation> {
        observation([self.theta.cos(), self.theta.sin(), self.thetadot])
    }
}

#[derive(Clone, Debug)]
pub struct PendulumConfig {
    pub seed: Option<u64>,
    pub render_mode: RenderMode,
    pub initial_state: Option<PendulumState>,
    /// Gravitational acceleration; Gymnasium's `g` make-argument (default 10.0).
    pub gravity: f64,
}

impl Default for PendulumConfig {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
            gravity: DEFAULT_GRAVITY,
        }
    }
}

impl PendulumConfig {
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
    pub fn with_initial_state(mut self, state: PendulumState) -> Self {
        self.initial_state = Some(state);
        self
    }

    #[must_use]
    pub fn with_gravity(mut self, gravity: f64) -> Self {
        self.gravity = gravity;
        self
    }
}

impl EnvConfig for PendulumConfig {
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}

pub struct PendulumEnv {
    cfg: PendulumConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: SmallRng,
    state: Option<PendulumState>,
}

impl PendulumEnv {
    #[must_use]
    pub const fn state(&self) -> Option<PendulumState> {
        self.state
    }

    pub fn action(torque: f32) -> GymnasiumResult<ContinuousAction> {
        continuous_action(torque)
    }

    pub fn spec() -> GymnasiumResult<EnvSpec> {
        // Per-step reward is -(angle^2 + 0.1*thetadot^2 + 0.001*torque^2), so the
        // minimum is attained at the bounds and the maximum is the upright rest.
        let min_reward =
            -(PI * PI + 0.1 * (MAX_SPEED * MAX_SPEED) + 0.001 * f64::from(MAX_TORQUE * MAX_TORQUE));
        EnvSpec::new_rs(PENDULUM_ID, std::any::type_name::<Self>())?
            .with_max_episode_steps(PENDULUM_MAX_EPISODE_STEPS)?
            .with_reward_range(Some(min_reward), Some(0.0))
            .map(|spec| {
                spec.with_provider("gymnasium_rs").with_render_modes(vec![
                    RenderMode::None,
                    RenderMode::Text,
                    RenderMode::Human,
                ])
            })
    }

    fn sample_initial_state(&mut self) -> PendulumState {
        PendulumState::new(
            self.rng.random_range(-RESET_THETA_BOUND..RESET_THETA_BOUND),
            self.rng
                .random_range(-RESET_THETADOT_BOUND..RESET_THETADOT_BOUND),
        )
    }

    fn reset_state(&mut self) -> PendulumState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| self.sample_initial_state())
    }

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "Pendulum theta={:.6} thetadot={:.6}",
                state.theta, state.thetadot,
            ),
            None => "Pendulum <needs reset>".to_string(),
        }
    }
}

impl Env for PendulumEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = PendulumConfig;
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
        Ok(Self {
            rng: cfg
                .seed
                .map_or_else(SmallRng::from_os_rng, SmallRng::seed_from_u64),
            cfg,
            action_space: BoxSpace::new_identical_bounds(vec![1], -MAX_TORQUE, MAX_TORQUE)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![3],
                vec![
                    (-1.0, 1.0),
                    (-1.0, 1.0),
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
        let torque = extract_continuous_action(&action, "Pendulum")?;
        let state = self.state.ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("Pendulum step called before reset".to_string())
        })?;

        // Gymnasium clips (not rejects) out-of-bounds torques, in f32 — the
        // reference's action dtype — before promoting to f64 for the dynamics.
        let torque = torque.clamp(-MAX_TORQUE, MAX_TORQUE);
        let u = f64::from(torque);
        let g = self.cfg.gravity;

        // Reward is computed on the PRE-step state and the applied torque. The
        // torque term is squared and scaled in f32 (numpy keeps the f32 action
        // dtype through `0.001 * u**2`) before joining the f64 sum — this
        // grouping reproduces the reference bit-for-bit.
        let an = angle_normalize(state.theta);
        let costs = an * an
            + 0.1 * (state.thetadot * state.thetadot)
            + f64::from(0.001_f32 * (torque * torque));

        let newthdot = state.thetadot
            + (3.0 * g / (2.0 * LENGTH) * state.theta.sin() + 3.0 / (MASS * (LENGTH * LENGTH)) * u)
                * DT;
        let newthdot = newthdot.clamp(-MAX_SPEED, MAX_SPEED);
        let newth = state.theta + newthdot * DT;

        let next = PendulumState::new(newth, newthdot);
        self.state = Some(next);

        // The pendulum never terminates; the 200-step truncation is applied
        // externally by the registry's TimeLimit wrapper.
        Ok(StepReturn {
            observation: next.observation()?,
            reward: (-costs) as f32,
            terminated: false,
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
                "Pendulum RGB rendering is not implemented in the headless env crate".to_string(),
            )),
            RenderMode::Other(ref mode) if mode == "ansi" => {
                Ok(Box::new(RenderFrame::text(self.render_text())))
            }
            RenderMode::Other(ref mode) => Err(GymnasiumError::ValueError(format!(
                "Pendulum render mode '{mode}' is not supported",
            ))),
        }
    }
}

pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<PendulumEnv>(PendulumEnv::spec()?)
}

/// Wrap `x` into `[-pi, pi)`. Mirrors Gymnasium's
/// `((x + pi) % (2 * pi)) - pi`: numpy's `%` is a floored modulo, which for a
/// positive divisor computes `fmod` and then conditionally adds the divisor —
/// exactly `rem_euclid`, so the two are bit-identical.
fn angle_normalize(x: f64) -> f64 {
    (x + PI).rem_euclid(2.0 * PI) - PI
}
