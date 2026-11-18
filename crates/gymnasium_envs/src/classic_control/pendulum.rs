//! Gymnasium-compatible Pendulum dynamics and configuration.

use std::any;
use std::f64::consts::PI;
use std::time::Duration;

use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    Env, EnvSpec, GymnasiumResult, Info, Registry, RenderMode, RenderOutput, ResetOptions,
    ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use super::contract::{self, ClassicState};
use super::lanes::{self, LaneDynamics, LaneStep};
use super::pendulum_params::PendulumParams;
use super::{
    ContinuousAction, Observation, RenderSize, actions, impl_classic_config,
    impl_classic_parameterized, lifecycle, numeric, render, validation,
};

/// Canonical registry ID for the Pendulum environment.
pub const PENDULUM_ID: &str = "rs/classic_control/pendulum";

/// Registry time limit for Pendulum, in environment steps.
pub const PENDULUM_MAX_EPISODE_STEPS: u64 = 200;

/// Internal Pendulum state: the joint angle and its angular velocity.
///
/// `theta` is NOT wrapped — it accumulates across steps exactly like the
/// Gymnasium reference (only the reward normalizes the angle into `[-pi, pi)`).
/// The observation trig-encodes the angle, so the state (2-dim) differs from
/// the observation (3-dim `[cos theta, sin theta, thetadot]`).
///
/// The device-resident sibling (`pendulum_cubecl`, features `cubecl-wgpu`/`cubecl-cpu`) stores
/// the SAME angle wrapped into `[-pi, pi]` instead; both representations are
/// equivalent because observation, dynamics, and reward only consume the angle
/// through 2π-periodic or normalized forms. That crossing contract is pinned by
/// `cpu_and_gpu_pendulum_agree_across_pi_boundary_crossings` in the sibling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PendulumState {
    /// Joint angle in radians; the host state accumulates without wrapping.
    pub theta: f64,
    /// Angular velocity in radians per second.
    pub thetadot: f64,
}

impl PendulumState {
    /// Construct a state from an angle in radians and angular velocity.
    #[must_use]
    pub const fn new(theta: f64, thetadot: f64) -> Self {
        Self { theta, thetadot }
    }

    /// The observation tensor `[cos theta, sin theta, thetadot]` of this state, narrowed to `f32`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always the three values passed, so this does not fail in practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        let (sin_theta, cos_theta) = super::separate_sin_cos(self.theta);
        numeric::observation([cos_theta, sin_theta, self.thetadot])
    }
}

impl ClassicState for PendulumState {
    type Params = PendulumParams;
    const ENV_NAME: &'static str = "Pendulum";
    const FIELD_NAMES: &'static [&'static str] = &["theta", "thetadot"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [theta, thetadot] = values else {
            return None;
        };
        Some(Self::new(*theta, *thetadot))
    }

    fn validate(&self, params: &PendulumParams) -> GymnasiumResult<()> {
        let max_speed = params.max_speed;
        validation::validate_finite_config("Pendulum", "initial_state theta", self.theta)?;
        validation::validate_state_field(
            "Pendulum",
            "thetadot",
            self.thetadot,
            -max_speed..=max_speed,
        )
    }
}

/// Construction options for [`PendulumEnv`].
#[derive(Clone, Debug, Default)]
pub struct PendulumConfig {
    /// Optional random-generator seed used for reset sampling.
    pub seed: Option<u64>,
    /// Output requested from calls to `render`.
    pub render_mode: RenderMode,
    /// Optional state used by every reset instead of sampling a new state.
    pub initial_state: Option<PendulumState>,
    /// Physics, reset distribution, and declared bounds, owned by [`PendulumParams`].
    pub params: PendulumParams,
}

impl PendulumConfig {
    /// Set the gravitational acceleration used by the dynamics. Must be finite;
    /// validated at construction ([`Env::new`]).
    #[must_use]
    pub fn with_gravity(mut self, gravity: f64) -> Self {
        self.params.gravity = gravity;
        self
    }

    /// Replace the whole parameter set.
    #[must_use]
    pub fn with_params(mut self, params: PendulumParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(PendulumConfig, PendulumState, PendulumParams);

/// Gymnasium-compatible torque-controlled Pendulum environment.
#[derive(Debug)]
pub struct PendulumEnv {
    cfg: PendulumConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<PendulumState>,
}

impl PendulumEnv {
    /// Return the current state, or `None` before the first reset.
    #[must_use]
    pub const fn state(&self) -> Option<PendulumState> {
        self.state
    }

    /// Build the one-element continuous action tensor holding `torque`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always `[1]`, so this does not fail in practice. `torque` is not checked here;
    /// [`Env::step`] refuses a non-finite value and clips one outside the bounds.
    pub fn action(torque: f32) -> GymnasiumResult<ContinuousAction> {
        actions::continuous_action(torque)
    }

    /// The registration spec: canonical ID, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvSpec::new_rs`], [`EnvSpec::with_max_episode_steps`],
    /// [`EnvSpec::with_decision_interval`] and [`EnvSpec::with_reward_range`]. The inputs are fixed
    /// values that satisfy them, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(PENDULUM_ID, any::type_name::<Self>())?
            .with_max_episode_steps(PENDULUM_MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(50))?
            .with_reward_range(
                Some(Self::reward_lower_bound(&PendulumParams::default())),
                Some(0.0),
            )
            .map(render::finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        let params = self.cfg.params;
        spec.with_decision_interval(Duration::from_secs_f64(params.dt))?
            .with_reward_range(Some(Self::reward_lower_bound(&params)), Some(0.0))
    }

    fn reward_lower_bound(params: &PendulumParams) -> f64 {
        // Match step's f32 torque term and f64 state terms, then the emitted
        // reward dtype. Using the original f64 torque bound can underestimate
        // the cost of the action space's rounded f32 endpoint.
        let torque = params.max_torque_f32();
        let max_cost = PI * PI
            + 0.1 * (params.max_speed * params.max_speed)
            + f64::from(0.001_f32 * (torque * torque));
        f64::from((-max_cost) as f32)
    }

    fn reset_state(&mut self) -> PendulumState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| sample_initial_state(&self.cfg.params, &mut self.rng))
    }

    fn reset_core(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_core_with(None, None)
    }

    /// One reset, optionally pinned to an exact state and tagged.
    ///
    /// A pinned state consumes no draw from the generator, so replaying a recorded level leaves
    /// the random stream exactly where a caller's own seeding put it.
    fn reset_core_with(
        &mut self,
        pinned: Option<PendulumState>,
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
            info: contract::reset_info(&self.cfg.params, tag),
        })
    }

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "Pendulum theta={:.6} thetadot={:.6}\n{}",
                state.theta,
                state.thetadot,
                super::visual::pendulum_strip(state),
            ),
            None => lifecycle::needs_reset_text("Pendulum"),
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
        validation::validate_finite_config("Pendulum", "gravity", cfg.params.gravity)?;
        contract::validate_params_and_state(&cfg.params, cfg.initial_state)?;
        let params = cfg.params;

        Ok(Self {
            rng: validation::seeded_rng(cfg.seed),
            cfg,
            action_space: BoxSpace::new_identical_bounds(
                vec![1],
                -params.max_torque_f32(),
                params.max_torque_f32(),
            )?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![3],
                vec![
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-(params.max_speed as f32), params.max_speed as f32),
                ],
            )?,
            state: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let torque = actions::extract_continuous_action(&action, "Pendulum")?;
        let state = self
            .state
            .ok_or_else(|| lifecycle::step_before_reset("Pendulum"))?;

        let step = Self::step_lane(&self.cfg.params, state, &mut (), &[torque], &mut self.rng)?;
        self.state = Some(step.state);

        // The pendulum never terminates; the 200-step truncation is applied
        // externally by the registry's TimeLimit wrapper.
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
        contract::decode_reset_request::<Self, PendulumState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        // Decode and validate the whole candidate before reseeding or publishing parameters.
        let (pinned, tag) = contract::decode_reset_request::<Self, PendulumState>(self, &options)?
            .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render::render_frame(
            &self.cfg.render_mode,
            "Pendulum",
            RenderSize::Fixed {
                width: 500,
                height: 500,
            },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| lifecycle::scene_before_reset("Pendulum"))?;
                Ok(super::visual::pendulum_scene(state, &self.cfg.params))
            },
        )
    }

    /// Real time, one frame per `dt`. Gymnasium publishes 30, which plays faster than the
    /// simulation runs.
    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

impl_classic_parameterized! {
    /// Pendulum's parameters are readable and writable through the shared contract.
    ///
    /// Writes take effect on the next step for the physics fields and on the next reset for the
    /// reset-distribution fields. Neither touches the state nor the random number generator, so an
    /// outer loop can retarget a live environment without perturbing the trajectory it is scoring.
    PendulumEnv, PendulumState, PendulumParams
}

fn sample_initial_state(params: &PendulumParams, rng: &mut StdRng) -> PendulumState {
    use rand::RngExt;

    let theta_bound = params.reset_theta_bound;
    let thetadot_bound = params.reset_thetadot_bound;
    PendulumState::new(
        if theta_bound == 0.0 {
            0.0
        } else {
            rng.random_range(-theta_bound..theta_bound)
        },
        if thetadot_bound == 0.0 {
            0.0
        } else {
            rng.random_range(-thetadot_bound..thetadot_bound)
        },
    )
}

/// Pendulum's per-lane dynamics, shared with [`super::batch::HostBatchEnv`].
impl LaneDynamics for PendulumEnv {
    type Params = PendulumParams;
    type State = PendulumState;
    type Memory = ();
    type ActionElem = f32;

    const ENV_NAME: &'static str = "Pendulum";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[3];
    const OBSERVATION_LEN: usize = 3;
    const LANE_STEP_NS: u64 = 56;

    fn validate_construction(params: &PendulumParams) -> GymnasiumResult<()> {
        validation::validate_finite_config("Pendulum", "gravity", params.gravity)?;
        contract::validate_params_and_state::<PendulumState>(params, None)
    }

    fn admit_action(_params: &PendulumParams, action: &[f32]) -> GymnasiumResult<()> {
        lanes::admit_finite("Pendulum", 1, action)
    }

    fn sample_state(params: &PendulumParams, rng: &mut StdRng) -> PendulumState {
        sample_initial_state(params, rng)
    }

    fn step_lane(
        params: &PendulumParams,
        state: PendulumState,
        _memory: &mut (),
        action: &[f32],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<PendulumState>> {
        // Gymnasium clips (not rejects) out-of-bounds torques, in f32 — the
        // reference's action dtype.
        let torque = action[0].clamp(-params.max_torque_f32(), params.max_torque_f32());
        let g = params.gravity;

        // Reward is computed on the PRE-step state and the applied torque. The
        // torque term is squared and scaled in f32 (numpy keeps the f32 action
        // dtype through `0.001 * u**2`) before joining the f64 sum — this
        // grouping reproduces the reference bit-for-bit. The f64 squares are
        // numpy-scalar `**2`, i.e. `pow` calls.
        let sq = super::scalar_square;
        let costs = sq(angle_normalize(state.theta))
            + 0.1 * sq(state.thetadot)
            + f64::from(0.001_f32 * (torque * torque));

        // numpy evaluates `3.0 / (m * l**2) * u` with `u` still float32 (NEP 50:
        // python-float * float32 stays float32), so this torque-acceleration
        // term is computed in f32 before joining the f64 dynamics sum; promoting
        // the torque to f64 first would diverge from the reference by ~1e-9 for
        // any torque not exactly representable in f32. The gravity term stays
        // f64 (both its operands are f64 in the reference).
        let mass = params.mass;
        let length = params.length;
        let dt = params.dt;
        let torque_accel = f64::from((3.0 / (mass * sq(length))) as f32 * torque);
        let newthdot =
            state.thetadot + (3.0 * g / (2.0 * length) * state.theta.sin() + torque_accel) * dt;
        let newthdot = newthdot.clamp(-params.max_speed, params.max_speed);
        let newth = state.theta + newthdot * dt;

        Ok(LaneStep {
            state: PendulumState::new(newth, newthdot),
            reward: (-costs) as f32,
            terminated: false,
        })
    }

    fn write_observation(_params: &PendulumParams, state: &PendulumState, out: &mut [f32]) {
        let (sin_theta, cos_theta) = super::separate_sin_cos(state.theta);
        numeric::write_f64_observation(out, [cos_theta, sin_theta, state.thetadot]);
    }

    fn frame_rate(params: &PendulumParams) -> u32 {
        (1.0 / params.dt).round() as u32
    }

    fn scene(params: &PendulumParams, state: &PendulumState) -> Scene {
        super::visual::pendulum_scene(*state, params)
    }
}

/// Register [`PendulumEnv`] in `registry` under [`PendulumEnv::spec`].
///
/// # Errors
///
/// Returns
/// [`GymnasiumError::RegistrationError`](gymnasium_core::GymnasiumError::RegistrationError) if
/// the canonical ID is already registered in `registry` as an ID or alias.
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
