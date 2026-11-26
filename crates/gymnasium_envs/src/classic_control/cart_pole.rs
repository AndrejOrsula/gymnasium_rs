//! Gymnasium-compatible CartPole dynamics and configuration.

use std::any;
use std::time::Duration;

use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use super::cart_pole_params::CartPoleParams;
use super::contract::{self, ClassicState};
use super::lanes::{self, LaneDynamics, LaneStep};
use super::{
    DiscreteAction, Observation, RenderSize, actions, impl_classic_config,
    impl_classic_parameterized, lifecycle, numeric, render, validation,
};
use crate::catalog::options;

/// Canonical registry ID for the Rust CartPole environment.
pub const CART_POLE_ID: &str = "rs/classic_control/cart_pole";
/// Episode limit applied by the registry wrapper; bare `step` does not truncate.
pub const CART_POLE_MAX_EPISODE_STEPS: u64 = 500;

// Physics lives in `cart_pole_params`, the single owner shared by this environment, the resident
// kernels, and the visual owner. Nothing here needs a threshold without an instance any more:
// the visual owner takes the parameters it draws from, and the stateless name-and-observation
// scene function asks the schema for its defaults.

/// CartPole position and velocity state, in meters and radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartPoleState {
    /// Cart position along the track, in meters.
    pub x: f64,
    /// Cart velocity along the track, in meters per second.
    pub x_dot: f64,
    /// Pole angle from vertical, in radians.
    pub theta: f64,
    /// Pole angular velocity, in radians per second.
    pub theta_dot: f64,
}

impl CartPoleState {
    /// Creates a state from cart position, cart velocity, pole angle and angular velocity.
    #[must_use]
    pub const fn new(x: f64, x_dot: f64, theta: f64, theta_dot: f64) -> Self {
        Self {
            x,
            x_dot,
            theta,
            theta_dot,
        }
    }

    /// The observation tensor `[x, x_dot, theta, theta_dot]` of this state, narrowed to `f32`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always the four values passed, so this does not fail in practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        numeric::observation([self.x, self.x_dot, self.theta, self.theta_dot])
    }
}

impl ClassicState for CartPoleState {
    type Params = CartPoleParams;
    const ENV_NAME: &'static str = "CartPole";
    const FIELD_NAMES: &'static [&'static str] = &["x", "x_dot", "theta", "theta_dot"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [x, x_dot, theta, theta_dot] = values else {
            return None;
        };
        Some(Self::new(*x, *x_dot, *theta, *theta_dot))
    }

    /// Positions inside the observation space's `2 * threshold` domains; velocities finite and
    /// representable as `f32` observations.
    fn validate(&self, params: &CartPoleParams) -> GymnasiumResult<()> {
        let x_domain = -(params.x_threshold * 2.0)..=(params.x_threshold * 2.0);
        let theta_domain =
            -(params.theta_threshold_radians * 2.0)..=(params.theta_threshold_radians * 2.0);
        validation::validate_state_field("CartPole", "x", self.x, x_domain)?;
        validation::validate_observable_config("CartPole", "initial_state x_dot", self.x_dot)?;
        validation::validate_state_field("CartPole", "theta", self.theta, theta_domain)?;
        validation::validate_observable_config(
            "CartPole",
            "initial_state theta_dot",
            self.theta_dot,
        )
    }
}

/// Configuration for the native CartPole environment.
#[derive(Clone, Debug, Default)]
pub struct CartPoleConfig {
    /// Seed for the environment's random number generator.
    pub seed: Option<u64>,
    /// Output format used by rendering.
    pub render_mode: RenderMode,
    /// Optional state to install on reset.
    pub initial_state: Option<CartPoleState>,
    /// Physics, reset distribution, and declared bounds, owned by [`CartPoleParams`].
    pub params: CartPoleParams,
}

impl CartPoleConfig {
    /// Set the `[low, high)` range every reset draws all four state fields from.
    ///
    /// Validated at construction ([`Env::new`]): the bounds must be finite,
    /// ordered (`low < high`), and fit inside both failure thresholds
    /// (`x_threshold` and `theta_threshold_radians`), because one range feeds
    /// every field and a reset must not start in a terminal state.
    #[must_use]
    pub fn with_reset_bounds(mut self, low: f64, high: f64) -> Self {
        self.params.reset_low = low;
        self.params.reset_high = high;
        self
    }

    /// Replace the whole parameter set.
    /// Selects whether the Sutton-Barto reward is used.
    #[must_use]
    pub fn with_params(mut self, params: CartPoleParams) -> Self {
        self.params = params;
        self
    }

    /// Selects the Sutton and Barto reward convention (`0.0` per surviving step, `-1.0` from the
    /// terminating step on) instead of `1.0` per step.
    #[must_use]
    pub fn with_sutton_barto_reward(mut self, enabled: bool) -> Self {
        self.params.sutton_barto_reward = enabled;
        self
    }
}

impl_classic_config!(CartPoleConfig, CartPoleState, CartPoleParams);

/// Validate every configuration invariant shared by scalar and accelerated
/// CartPole implementations before either constructs state or acquires a
/// provider runtime.
pub(super) fn validate_cart_pole_config(cfg: &CartPoleConfig) -> GymnasiumResult<()> {
    // One reset range feeds all four state fields, so it must fit the
    // tightest per-field domain (the pole angle's); the positions' wider
    // `[-2 * X_THRESHOLD, 2 * X_THRESHOLD]` domain then holds a fortiori.
    let theta_domain =
        -(cfg.params.theta_threshold_radians * 2.0)..=(cfg.params.theta_threshold_radians * 2.0);
    validation::validate_reset_range(
        "CartPole",
        cfg.params.reset_low,
        cfg.params.reset_high,
        theta_domain,
    )?;
    contract::validate_params_and_state(&cfg.params, cfg.initial_state)
}

pub(super) fn observation_space(
    x_threshold: f64,
    theta_threshold_radians: f64,
) -> GymnasiumResult<BoxSpace<f32>> {
    let high = [
        x_threshold * 2.0,
        f64::INFINITY,
        theta_threshold_radians * 2.0,
        f64::INFINITY,
    ];
    BoxSpace::new_independent_bounds(
        vec![4],
        high.into_iter()
            .map(|value| (-(value as f32), value as f32))
            .collect(),
    )
}

/// Draw a reset state uniformly from `params`' reset bounds, one draw per field in field order.
///
/// The scalar and host-vector environments both reset through this function, so a shared seed
/// yields the same draws from either.
pub(super) fn sample_initial_state(params: &CartPoleParams, rng: &mut StdRng) -> CartPoleState {
    use rand::RngExt;

    let low = params.reset_low;
    let high = params.reset_high;
    CartPoleState::new(
        rng.random_range(low..high),
        rng.random_range(low..high),
        rng.random_range(low..high),
        rng.random_range(low..high),
    )
}

/// Whether `state` lies beyond the cart-position or pole-angle threshold.
///
/// The predicate reads the instance's parameters, not the schema defaults: a caller that narrows
/// the pole angle must get an environment that terminates there.
pub(super) fn is_terminated(params: &CartPoleParams, state: CartPoleState) -> bool {
    state.x < -params.x_threshold
        || state.x > params.x_threshold
        || state.theta < -params.theta_threshold_radians
        || state.theta > params.theta_threshold_radians
}

/// Reward for one step of a lane whose post-termination counter is `steps_beyond_terminated`,
/// advancing that counter when the step `terminated`.
///
/// The default regime pays 1.0 per surviving step and for the terminating step, then 0.0 for
/// every step after it; `sutton_barto_reward` pays 0.0 per surviving step and -1.0 from the
/// terminating step on.
pub(super) fn step_reward(
    params: &CartPoleParams,
    steps_beyond_terminated: &mut Option<u64>,
    terminated: bool,
) -> f32 {
    let sutton_barto = params.sutton_barto_reward;
    if terminated {
        if let Some(steps) = steps_beyond_terminated {
            *steps += 1;
            if sutton_barto { -1.0 } else { 0.0 }
        } else {
            *steps_beyond_terminated = Some(0);
            if sutton_barto { -1.0 } else { 1.0 }
        }
    } else if sutton_barto {
        0.0
    } else {
        1.0
    }
}

/// Native CartPole environment implementing Gymnasium's scalar environment interface.
#[derive(Debug)]
pub struct CartPoleEnv {
    cfg: CartPoleConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<CartPoleState>,
    steps_beyond_terminated: Option<u64>,
}

impl CartPoleEnv {
    /// Current state, or `None` before the first reset.
    #[must_use]
    pub const fn state(&self) -> Option<CartPoleState> {
        self.state
    }

    /// Build the one-element discrete action tensor holding `action`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always `[1]`, so this does not fail in practice. `action` is not checked
    /// against the action space here; [`Env::step`] refuses an out-of-range action.
    pub fn action(action: usize) -> GymnasiumResult<DiscreteAction> {
        actions::discrete_action(action)
    }

    /// The registration spec: canonical ID, alias, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvSpec::new_rs`], [`EnvSpec::with_alias`],
    /// [`EnvSpec::with_max_episode_steps`], [`EnvSpec::with_reward_threshold`],
    /// [`EnvSpec::with_decision_interval`] and [`EnvSpec::with_reward_range`]. The inputs are fixed
    /// values that satisfy them, so this does not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(CART_POLE_ID, any::type_name::<Self>())?
            .with_options(
                options::options_for::<Self>(),
                options::options_role_for::<Self>(),
            )
            .with_alias("rs/classic_control/cartpole")?
            .with_max_episode_steps(CART_POLE_MAX_EPISODE_STEPS)?
            // Gymnasium's registered `reward_threshold` for the same task.
            .with_reward_threshold(475.0)?
            .with_decision_interval(Duration::from_millis(20))?
            // The declared range must bound every accepted configuration: the
            // default regime emits 0.0/1.0 while `sutton_barto_reward` emits
            // -1.0/0.0, so the metadata covers their union.
            .with_reward_range(Some(-1.0), Some(1.0))
            .map(render::finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        spec.with_decision_interval(Duration::from_secs_f64(self.cfg.params.tau))
    }

    fn reset_state(&mut self) -> CartPoleState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| sample_initial_state(&self.cfg.params, &mut self.rng))
    }

    fn reset_core(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_core_with(None, None)
    }

    /// One reset, optionally pinned to an exact state and tagged.
    ///
    /// A pinned state consumes no draw, so replaying a recorded level leaves the random stream
    /// where the caller's seeding put it.
    fn reset_core_with(
        &mut self,
        pinned: Option<CartPoleState>,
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
        self.steps_beyond_terminated = None;

        Ok(ResetReturn {
            observation: state.observation()?,
            info: contract::reset_info(&self.cfg.params, tag),
        })
    }

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "CartPole x={:.6} x_dot={:.6} theta={:.6} theta_dot={:.6}\n{}",
                state.x,
                state.x_dot,
                state.theta,
                state.theta_dot,
                super::visual::cart_pole_strip(state, &self.cfg.params),
            ),
            None => lifecycle::needs_reset_text("CartPole"),
        }
    }
}

/// Gymnasium's CartPole frame size, shared by the scalar and host-vector environments.
pub(crate) const CART_POLE_RENDER_SIZE: RenderSize = RenderSize::Fixed {
    width: 600,
    height: 400,
};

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
        validate_cart_pole_config(&cfg)?;

        let observation_space =
            observation_space(cfg.params.x_threshold, cfg.params.theta_threshold_radians)?;

        Ok(Self {
            rng: validation::seeded_rng(cfg.seed),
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
        let action = actions::extract_discrete_action(&self.action_space, &action, "CartPole")?;
        let state = self
            .state
            .ok_or_else(|| lifecycle::step_before_reset("CartPole"))?;

        let step = Self::step_lane(
            &self.cfg.params,
            state,
            &mut self.steps_beyond_terminated,
            &[action],
            &mut self.rng,
        )?;
        self.state = Some(step.state);
        Ok(StepReturn {
            observation: step.state.observation()?,
            reward: step.reward,
            terminated: step.terminated,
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
        contract::decode_reset_request::<Self, CartPoleState>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        // Decode and validate the whole candidate before reseeding or publishing parameters.
        let (pinned, tag) = contract::decode_reset_request::<Self, CartPoleState>(self, &options)?
            .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render::render_frame(
            &self.cfg.render_mode,
            "CartPole",
            CART_POLE_RENDER_SIZE,
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| lifecycle::scene_before_reset("CartPole"))?;
                Ok(super::visual::cart_pole_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

impl_classic_parameterized! {
    /// CartPole's parameters, through the shared contract.
    CartPoleEnv, CartPoleState, CartPoleParams
}

/// CartPole's per-lane dynamics, shared with [`super::batch::HostBatchEnv`].
impl LaneDynamics for CartPoleEnv {
    type Params = CartPoleParams;
    type State = CartPoleState;
    /// Steps taken after the episode terminated, which decide the reward of those steps.
    type Memory = Option<u64>;
    type ActionElem = usize;

    const ENV_NAME: &'static str = "CartPole";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[4];
    const OBSERVATION_LEN: usize = 4;
    const LANE_STEP_NS: u64 = 19;

    fn validate_construction(params: &CartPoleParams) -> GymnasiumResult<()> {
        validate_cart_pole_config(&CartPoleConfig::default().with_params(*params))
    }

    fn admit_action(_params: &CartPoleParams, action: &[usize]) -> GymnasiumResult<()> {
        lanes::admit_discrete("CartPole", 2, action)
    }

    fn sample_state(params: &CartPoleParams, rng: &mut StdRng) -> CartPoleState {
        sample_initial_state(params, rng)
    }

    fn step_lane(
        params: &CartPoleParams,
        state: CartPoleState,
        steps_beyond_terminated: &mut Option<u64>,
        action: &[usize],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<CartPoleState>> {
        let force = if action[0] == 1 {
            params.force_mag
        } else {
            -params.force_mag
        };
        let (sin_theta, cos_theta) = super::separate_sin_cos(state.theta);

        let total_mass = params.total_mass();
        let polemass_length = params.polemass_length();
        let temp = (force + polemass_length * state.theta_dot.powi(2) * sin_theta) / total_mass;
        let theta_acc = (params.gravity * sin_theta - cos_theta * temp)
            / (params.length * (4.0 / 3.0 - params.mass_pole * cos_theta.powi(2) / total_mass));
        let x_acc = temp - polemass_length * theta_acc * cos_theta / total_mass;

        let next = CartPoleState::new(
            state.x + params.tau * state.x_dot,
            state.x_dot + params.tau * x_acc,
            state.theta + params.tau * state.theta_dot,
            state.theta_dot + params.tau * theta_acc,
        );

        for (field, value) in [
            ("x", next.x),
            ("x_dot", next.x_dot),
            ("theta", next.theta),
            ("theta_dot", next.theta_dot),
        ] {
            // The observation is published as f32, so a finite f64 beyond the f32
            // range would still reach the caller as an infinity.
            if !(value as f32).is_finite() {
                return Err(GymnasiumError::EnvLifecycleError(format!(
                    "CartPole step produced a non-finite {field} value"
                )));
            }
        }

        let terminated = is_terminated(params, next);
        let reward = step_reward(params, steps_beyond_terminated, terminated);
        Ok(LaneStep {
            state: next,
            reward,
            terminated,
        })
    }

    fn write_observation(_params: &CartPoleParams, state: &CartPoleState, out: &mut [f32]) {
        numeric::write_f64_observation(out, [state.x, state.x_dot, state.theta, state.theta_dot]);
    }

    fn frame_rate(params: &CartPoleParams) -> u32 {
        (1.0 / params.tau).round() as u32
    }

    fn scene(params: &CartPoleParams, state: &CartPoleState) -> Scene {
        super::visual::cart_pole_scene(*state, params)
    }
}

/// Register [`CartPoleEnv`] in `registry` under [`CartPoleEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the canonical ID or its alias
/// `rs/classic_control/cartpole` is already registered in `registry` as an ID or alias.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<CartPoleEnv>(CartPoleEnv::spec()?)
}
