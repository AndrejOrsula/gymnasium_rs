use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParameterizedEnv, Registry,
    RenderMode, RenderOutput, ResetOptions, ResetReturn, StepReturn,
    space::{BoxSpace, DiscreteSpace},
};
use rand::{RngExt, rngs::StdRng};
use std::time::Duration;

use super::cart_pole_params::{CART_POLE_PARAM_SCHEMA, CartPoleParams};
use super::{
    DiscreteAction, Observation, discrete_action, extract_discrete_action, finish_spec,
    impl_classic_config, observation, render_frame, seeded_rng, validate_observable_config,
    validate_reset_range, validate_state_field,
};

pub const CART_POLE_ID: &str = "rs/classic_control/cart_pole";
pub const CART_POLE_MAX_EPISODE_STEPS: u64 = 500;

// Physics lives in `cart_pole_params`, the single owner shared by this environment, the resident
// kernels, and the visual owner. Nothing here needs a threshold without an instance any more:
// the visual owner takes the parameters it draws from, and the stateless name-and-observation
// scene door asks the schema for its defaults.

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
    /// Physics, reset distribution, and declared bounds, owned by [`CartPoleParams`].
    pub params: CartPoleParams,
}

impl Default for CartPoleConfig {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
            params: CartPoleParams::default(),
        }
    }
}

impl CartPoleConfig {
    /// Set the `[low, high)` range every reset draws all four state fields from.
    ///
    /// Validated at construction ([`Env::new`]): the bounds must be finite,
    /// ordered (`low < high`), and stay within the tightest per-field state
    /// domain the observation space declares (the pole angle's
    /// `[-2 * THETA_THRESHOLD, 2 * THETA_THRESHOLD]`), because one range feeds
    /// every field.
    #[must_use]
    pub fn with_reset_bounds(mut self, low: f64, high: f64) -> Self {
        self.params.reset_low = low;
        self.params.reset_high = high;
        self
    }

    /// Replace the whole parameter set.
    #[must_use]
    pub fn with_params(mut self, params: CartPoleParams) -> Self {
        self.params = params;
        self
    }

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
    let x_domain = -(cfg.params.x_threshold * 2.0)..=(cfg.params.x_threshold * 2.0);
    let theta_domain =
        -(cfg.params.theta_threshold_radians * 2.0)..=(cfg.params.theta_threshold_radians * 2.0);
    validate_reset_range(
        "CartPole",
        cfg.params.reset_low,
        cfg.params.reset_high,
        theta_domain.clone(),
    )?;
    CART_POLE_PARAM_SCHEMA.check_values(&cfg.params.to_values())?;
    cfg.params.validate()?;
    if let Some(state) = cfg.initial_state {
        validate_state_field("CartPole", "x", state.x, x_domain)?;
        validate_observable_config("CartPole", "initial_state x_dot", state.x_dot)?;
        validate_state_field("CartPole", "theta", state.theta, theta_domain)?;
        validate_observable_config("CartPole", "initial_state theta_dot", state.theta_dot)?;
    }
    Ok(())
}

pub struct CartPoleEnv {
    cfg: CartPoleConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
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
            .with_decision_interval(Duration::from_millis(20))?
            // The declared range must bound every accepted configuration: the
            // default regime emits 0.0/1.0 while `sutton_barto_reward` emits
            // -1.0/0.0, so the metadata covers their union.
            .with_reward_range(Some(-1.0), Some(1.0))
            .map(finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        spec.with_decision_interval(Duration::from_secs_f64(self.cfg.params.tau))
    }

    fn sample_initial_state(&mut self) -> CartPoleState {
        let low = self.cfg.params.reset_low;
        let high = self.cfg.params.reset_high;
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
                let params = self.cfg.params;
                let x_domain = -(params.x_threshold * 2.0)..=(params.x_threshold * 2.0);
                let theta_domain = -(params.theta_threshold_radians * 2.0)
                    ..=(params.theta_threshold_radians * 2.0);
                validate_state_field("CartPole", "x", state.x, x_domain)?;
                validate_observable_config("CartPole", "initial_state x_dot", state.x_dot)?;
                validate_state_field("CartPole", "theta", state.theta, theta_domain)?;
                validate_observable_config("CartPole", "initial_state theta_dot", state.theta_dot)?;
                state
            }
            None => self.reset_state(),
        };
        self.state = Some(state);
        self.steps_beyond_terminated = None;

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
        validate_cart_pole_config(&cfg)?;

        let high = [
            cfg.params.x_threshold * 2.0,
            f64::INFINITY,
            cfg.params.theta_threshold_radians * 2.0,
            f64::INFINITY,
        ];
        let observation_space = BoxSpace::new_independent_bounds(
            vec![4],
            high.into_iter()
                .map(|value| (-(value as f32), value as f32))
                .collect(),
        )?;

        Ok(Self {
            rng: seeded_rng(cfg.seed),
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

        let params = self.cfg.params;
        let force = if action == 1 {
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

        let terminated = next.x < -params.x_threshold
            || next.x > params.x_threshold
            || next.theta < -params.theta_threshold_radians
            || next.theta > params.theta_threshold_radians;

        let reward = if terminated {
            if let Some(steps) = &mut self.steps_beyond_terminated {
                *steps += 1;
                if self.cfg.params.sutton_barto_reward {
                    -1.0
                } else {
                    0.0
                }
            } else {
                self.steps_beyond_terminated = Some(0);
                if self.cfg.params.sutton_barto_reward {
                    -1.0
                } else {
                    1.0
                }
            }
        } else if self.cfg.params.sutton_barto_reward {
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
                let [x, x_dot, theta, theta_dot] = values.as_slice() else {
                    return Err(GymnasiumError::ValueError(format!(
                        "CartPole initial_state needs exactly 4 values \
                         [x, x_dot, theta, theta_dot], got {}",
                        values.len()
                    )));
                };
                Some(CartPoleState::new(*x, *x_dot, *theta, *theta_dot))
            }
            None => None,
        };
        self.validate_reset_candidate(&params, request.initial_state.as_deref())?;

        if let Some(seed) = request.seed {
            self.rng = seeded_rng(Some(seed));
        }
        if request.params.is_some() {
            // Validated above with the candidate, against these same current parameters.
            self.cfg.params = params;
        }
        self.reset_core_with(pinned, request.tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render_frame(
            &self.cfg.render_mode,
            "CartPole",
            || self.render_text(),
            || {
                let state = self.state.ok_or_else(|| {
                    GymnasiumError::EnvLifecycleError(
                        "CartPole scene render requires reset before render".to_string(),
                    )
                })?;
                Ok(super::visual::cart_pole_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some((1.0 / self.cfg.params.tau).round() as u32)
    }
}

/// CartPole's parameters, through the shared contract.
impl ParameterizedEnv for CartPoleEnv {
    type Params = CartPoleParams;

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
        let [x, x_dot, theta, theta_dot] = values else {
            return Err(GymnasiumError::ValueError(format!(
                "CartPole initial_state needs exactly 4 values [x, x_dot, theta, theta_dot], got {}",
                values.len()
            )));
        };
        let x_domain = -(params.x_threshold * 2.0)..=(params.x_threshold * 2.0);
        let theta_domain =
            -(params.theta_threshold_radians * 2.0)..=(params.theta_threshold_radians * 2.0);
        validate_state_field("CartPole", "x", *x, x_domain)?;
        validate_observable_config("CartPole", "initial_state x_dot", *x_dot)?;
        validate_state_field("CartPole", "theta", *theta, theta_domain)?;
        validate_observable_config("CartPole", "initial_state theta_dot", *theta_dot)
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.cfg.params = params;
        Ok(())
    }
}

pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<CartPoleEnv>(CartPoleEnv::spec()?)
}
