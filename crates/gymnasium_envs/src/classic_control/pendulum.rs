use std::{f64::consts::PI, time::Duration};

use gymnasium_core::{
    space::BoxSpace, Env, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderMode,
    RenderOutput, ResetOptions, ResetReturn, StepReturn,
};
use rand::{rngs::StdRng, RngExt};

use super::{
    continuous_action, extract_continuous_action, finish_spec, impl_classic_config, observation,
    render_frame, seeded_rng, validate_finite_config, validate_state_field, ContinuousAction,
    Observation,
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
///
/// The GPU-resident sibling (`pendulum_cubecl`, feature `cubecl-wgpu`) stores
/// the SAME angle wrapped into `[-pi, pi]` instead; both representations are
/// equivalent because observation, dynamics, and reward only consume the angle
/// through 2π-periodic or normalized forms. That crossing contract is pinned by
/// `cpu_and_gpu_pendulum_agree_across_pi_boundary_crossings` in the sibling.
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
    /// Set the gravitational acceleration used by the dynamics. Must be finite;
    /// validated at construction ([`Env::new`]).
    #[must_use]
    pub fn with_gravity(mut self, gravity: f64) -> Self {
        self.gravity = gravity;
        self
    }
}

impl_classic_config!(PendulumConfig, PendulumState);

pub struct PendulumEnv {
    cfg: PendulumConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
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
            .with_decision_interval(Duration::from_millis(50))?
            .with_reward_range(Some(min_reward), Some(0.0))
            .map(finish_spec)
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
        validate_finite_config("Pendulum", "gravity", cfg.gravity)?;
        if let Some(state) = cfg.initial_state {
            // The angle deliberately stays unbounded (it accumulates across
            // steps and the observation trig-encodes it); only the angular
            // velocity has a declared observation-space domain.
            validate_finite_config("Pendulum", "initial_state theta", state.theta)?;
            validate_state_field(
                "Pendulum",
                "thetadot",
                state.thetadot,
                -MAX_SPEED..=MAX_SPEED,
            )?;
        }

        Ok(Self {
            rng: seeded_rng(cfg.seed),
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
        // reference's action dtype.
        let torque = torque.clamp(-MAX_TORQUE, MAX_TORQUE);
        let g = self.cfg.gravity;

        // Reward is computed on the PRE-step state and the applied torque. The
        // torque term is squared and scaled in f32 (numpy keeps the f32 action
        // dtype through `0.001 * u**2`) before joining the f64 sum — this
        // grouping reproduces the reference bit-for-bit.
        let an = angle_normalize(state.theta);
        let costs = an * an
            + 0.1 * (state.thetadot * state.thetadot)
            + f64::from(0.001_f32 * (torque * torque));

        // numpy evaluates `3.0 / (m * l**2) * u` with `u` still float32 (NEP 50:
        // python-float * float32 stays float32), so this torque-acceleration
        // term is computed in f32 before joining the f64 dynamics sum; promoting
        // the torque to f64 first would diverge from the reference by ~1e-9 for
        // any torque not exactly representable in f32. The gravity term stays
        // f64 (both its operands are f64 in the reference).
        let torque_accel = f64::from((3.0 / (MASS * (LENGTH * LENGTH))) as f32 * torque);
        let newthdot =
            state.thetadot + (3.0 * g / (2.0 * LENGTH) * state.theta.sin() + torque_accel) * DT;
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
            "Pendulum",
            || self.render_text(),
            || {
                self.state
                    .ok_or_else(|| {
                        GymnasiumError::EnvLifecycleError(
                            "Pendulum scene render requires reset before render".to_string(),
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
