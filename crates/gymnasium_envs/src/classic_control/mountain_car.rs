use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParameterizedEnv, Registry,
    RenderMode, RenderOutput, ResetOptions, ResetReturn, StepReturn,
    space::{BoxSpace, DiscreteSpace},
};
use rand::{RngExt, rngs::StdRng};

use super::mountain_car_params::{MOUNTAIN_CAR_PARAM_SCHEMA, MountainCarParams};
use super::{
    DiscreteAction, Observation, discrete_action, extract_discrete_action, finish_spec,
    impl_classic_config, observation, render_frame, seeded_rng, validate_finite_config,
    validate_reset_range, validate_state_field,
};

pub const MOUNTAIN_CAR_ID: &str = "rs/classic_control/mountain_car";
pub const MOUNTAIN_CAR_MAX_EPISODE_STEPS: u64 = 200;

// Physics lives in `mountain_car_params`, the single owner. The visual owner takes the
// parameters it draws from, so no value needs re-binding here without an instance.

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
    /// Physics, reset distribution, and declared bounds, owned by [`MountainCarParams`].
    pub params: MountainCarParams,
    /// Whether the terminating step reports `is_success` in its `Info`.
    ///
    /// Off by default, and deliberately a config flag rather than a schema field: it changes
    /// what the environment REPORTS, not what it simulates, and a contract switch in the schema
    /// would make every randomization loop able to turn it on by accident. Default recordings and
    /// goldens are therefore unmoved.
    pub report_success: bool,
}

impl Default for MountainCarConfig {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
            report_success: false,
            params: MountainCarParams::default(),
        }
    }
}

impl MountainCarConfig {
    /// Report `is_success` in the terminating step's `Info`.
    ///
    /// The key follows the Gymnasium-Robotics convention, so a consumer that already reads it
    /// needs no adapter. It is emitted only on the step that terminates, and only when this is on.
    #[must_use]
    pub fn with_report_success(mut self, enabled: bool) -> Self {
        self.report_success = enabled;
        self
    }

    /// Set the `[low, high)` range every reset draws the initial position from.
    ///
    /// Validated at construction ([`Env::new`]): the bounds must be finite,
    /// ordered (`low < high`), and stay within the observation space's position
    /// domain `[MIN_POSITION, MAX_POSITION]`.
    #[must_use]
    pub fn with_reset_bounds(mut self, low: f64, high: f64) -> Self {
        self.params.reset_low = low;
        self.params.reset_high = high;
        self
    }

    /// Set the minimum velocity required (alongside the goal position) to
    /// terminate. Must be finite; validated at construction ([`Env::new`]).
    #[must_use]
    pub fn with_goal_velocity(mut self, goal_velocity: f64) -> Self {
        self.params.goal_velocity = goal_velocity;
        self
    }

    /// Replace the whole parameter set.
    #[must_use]
    pub fn with_params(mut self, params: MountainCarParams) -> Self {
        self.params = params;
        self
    }
}

impl_classic_config!(MountainCarConfig, MountainCarState, MountainCarParams);

pub struct MountainCarEnv {
    cfg: MountainCarConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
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
            .map(finish_spec)
    }

    fn sample_initial_state(&mut self) -> MountainCarState {
        MountainCarState::new(
            self.rng
                .random_range(self.cfg.params.reset_low..self.cfg.params.reset_high),
            0.0,
        )
    }

    fn reset_state(&mut self) -> MountainCarState {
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
        pinned: Option<MountainCarState>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = match pinned {
            Some(state) => {
                let params = self.cfg.params;
                validate_state_field(
                    "MountainCar",
                    "position",
                    state.position,
                    params.min_position..=params.max_position,
                )?;
                validate_state_field(
                    "MountainCar",
                    "velocity",
                    state.velocity,
                    -params.max_speed..=params.max_speed,
                )?;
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

    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "MountainCar position={:.6} velocity={:.6}\n{}",
                state.position,
                state.velocity,
                super::visual::mountain_car_strip(
                    state.position,
                    self.cfg.params.goal_position,
                    self.cfg.params.min_position,
                    self.cfg.params.max_position,
                ),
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
        validate_reset_range(
            "MountainCar",
            cfg.params.reset_low,
            cfg.params.reset_high,
            cfg.params.min_position..=cfg.params.max_position,
        )?;
        validate_finite_config("MountainCar", "goal_velocity", cfg.params.goal_velocity)?;
        MOUNTAIN_CAR_PARAM_SCHEMA.check_values(&cfg.params.to_values())?;
        cfg.params.validate()?;
        if let Some(state) = cfg.initial_state {
            validate_state_field(
                "MountainCar",
                "position",
                state.position,
                cfg.params.min_position..=cfg.params.max_position,
            )?;
            validate_state_field(
                "MountainCar",
                "velocity",
                state.velocity,
                -cfg.params.max_speed..=cfg.params.max_speed,
            )?;
        }

        let params = cfg.params;
        Ok(Self {
            rng: seeded_rng(cfg.seed),
            cfg,
            action_space: DiscreteSpace::new(3)?,
            observation_space: BoxSpace::new_independent_bounds(
                vec![2],
                vec![
                    (params.min_position as f32, params.max_position as f32),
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
        let action = extract_discrete_action(&self.action_space, &action, "MountainCar")?;
        let state = self.state.ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("MountainCar step called before reset".to_string())
        })?;

        let params = self.cfg.params;
        // Same grouping as Gymnasium: v + ((a - 1) * force + cos(3p) * -gravity).
        let mut velocity = state.velocity
            + ((action as f64 - 1.0) * params.force
                + (3.0 * state.position).cos() * -params.gravity);
        velocity = velocity.clamp(-params.max_speed, params.max_speed);

        let mut position = state.position + velocity;
        position = position.clamp(params.min_position, params.max_position);
        if position == params.min_position && velocity < 0.0 {
            velocity = 0.0;
        }

        let next = MountainCarState::new(position, velocity);
        let terminated = position >= params.goal_position && velocity >= params.goal_velocity;
        self.state = Some(next);

        let mut info = Info::new();
        if terminated && self.cfg.report_success {
            info.insert(
                gymnasium_core::IS_SUCCESS_KEY,
                gymnasium_core::InfoValue::Bool(true),
            );
        }

        Ok(StepReturn {
            observation: next.observation()?,
            reward: -1.0,
            terminated,
            truncated: false,
            info,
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
                let [position, velocity] = values.as_slice() else {
                    return Err(GymnasiumError::ValueError(format!(
                        "MountainCar initial_state needs exactly 2 values [position, velocity], \
                         got {}",
                        values.len()
                    )));
                };
                Some(MountainCarState::new(*position, *velocity))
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
            "MountainCar",
            || self.render_text(),
            || {
                let state = self.state.ok_or_else(|| {
                    GymnasiumError::EnvLifecycleError(
                        "MountainCar scene render requires reset before render".to_string(),
                    )
                })?;
                Ok(super::visual::mountain_car_scene(state, &self.cfg.params))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(30)
    }
}

/// MountainCar's parameters, through the shared contract.
impl ParameterizedEnv for MountainCarEnv {
    type Params = MountainCarParams;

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
        let [position, velocity] = values else {
            return Err(GymnasiumError::ValueError(format!(
                "MountainCar initial_state needs exactly 2 values [position, velocity], got {}",
                values.len()
            )));
        };
        validate_state_field(
            "MountainCar",
            "position",
            *position,
            params.min_position..=params.max_position,
        )?;
        validate_state_field(
            "MountainCar",
            "velocity",
            *velocity,
            -params.max_speed..=params.max_speed,
        )
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.cfg.params = params;
        Ok(())
    }
}

pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<MountainCarEnv>(MountainCarEnv::spec()?)
}
