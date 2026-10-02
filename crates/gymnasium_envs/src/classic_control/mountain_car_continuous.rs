use gymnasium_core::{
    Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParameterizedEnv, Registry,
    RenderMode, RenderOutput, ResetOptions, ResetReturn, StepReturn, space::BoxSpace,
};
use rand::{RngExt, rngs::StdRng};

use super::mountain_car_continuous_params::{
    MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA, MountainCarContinuousParams,
};
use super::{
    ContinuousAction, Observation, continuous_action, extract_continuous_action, finish_spec,
    impl_classic_config, observation, render_frame, seeded_rng, validate_finite_config,
    validate_reset_range, validate_state_field,
};

pub const MOUNTAIN_CAR_CONTINUOUS_ID: &str = "rs/classic_control/mountain_car_continuous";
pub const MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS: u64 = 999;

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
    /// Physics, reset distribution, and declared bounds, owned by
    /// [`MountainCarContinuousParams`].
    pub params: MountainCarContinuousParams,
    /// Whether the terminating step reports `is_success` in its `Info`.
    ///
    /// Off by default, and deliberately a config flag rather than a schema field: it changes
    /// what the environment REPORTS, not what it simulates, and a contract switch in the schema
    /// would make every randomization loop able to turn it on by accident. Default recordings and
    /// goldens are therefore unmoved.
    pub report_success: bool,
}

impl Default for MountainCarContinuousConfig {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
            report_success: false,
            params: MountainCarContinuousParams::default(),
        }
    }
}

impl MountainCarContinuousConfig {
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

    /// Replace the whole parameter set.
    #[must_use]
    pub fn with_params(mut self, params: MountainCarContinuousParams) -> Self {
        self.params = params;
        self
    }

    /// Set the minimum velocity required (alongside the goal position) to
    /// terminate. Must be finite; validated at construction ([`Env::new`]).
    #[must_use]
    pub fn with_goal_velocity(mut self, goal_velocity: f64) -> Self {
        self.params.goal_velocity = goal_velocity;
        self
    }
}

impl_classic_config!(
    MountainCarContinuousConfig,
    MountainCarContinuousState,
    MountainCarContinuousParams
);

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
            .with_reward_range(
                Some(Self::reward_lower_bound(
                    &MountainCarContinuousParams::default(),
                )),
                Some(100.0),
            )
            .map(finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        spec.with_reward_range(
            Some(Self::reward_lower_bound(&self.cfg.params)),
            Some(100.0),
        )
    }

    fn reward_lower_bound(params: &MountainCarContinuousParams) -> f64 {
        // Bound in-action-space penalties using the consumed f32 endpoints,
        // step's f64 multiplication order and the final f32 reward rounding.
        // Accepted out-of-space actions retain their unbounded raw penalty.
        let (low, high) = params.action_bounds_f32();
        let action = f64::from(low.abs().max(high.abs()));
        f64::from((-(action * action * 0.1)) as f32)
    }

    fn sample_initial_state(&mut self) -> MountainCarContinuousState {
        MountainCarContinuousState::new(
            self.rng
                .random_range(self.cfg.params.reset_low..self.cfg.params.reset_high),
            0.0,
        )
    }

    fn reset_state(&mut self) -> MountainCarContinuousState {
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
        pinned: Option<MountainCarContinuousState>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = match pinned {
            Some(state) => {
                self.validate_state(&state)?;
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

    /// Apply the same state rules construction applies, against the current parameters.
    fn validate_state(&self, state: &MountainCarContinuousState) -> GymnasiumResult<()> {
        let params = self.cfg.params;
        validate_state_field(
            "MountainCarContinuous",
            "position",
            state.position,
            params.min_position..=params.max_position,
        )?;
        validate_state_field(
            "MountainCarContinuous",
            "velocity",
            state.velocity,
            -params.max_speed..=params.max_speed,
        )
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
            cfg.params.reset_low,
            cfg.params.reset_high,
            cfg.params.min_position..=cfg.params.max_position,
        )?;
        validate_finite_config(
            "MountainCarContinuous",
            "goal_velocity",
            cfg.params.goal_velocity,
        )?;
        MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA.check_values(&cfg.params.to_values())?;
        cfg.params.validate()?;
        if let Some(state) = cfg.initial_state {
            validate_state_field(
                "MountainCarContinuous",
                "position",
                state.position,
                cfg.params.min_position..=cfg.params.max_position,
            )?;
            validate_state_field(
                "MountainCarContinuous",
                "velocity",
                state.velocity,
                -cfg.params.max_speed..=cfg.params.max_speed,
            )?;
        }

        // Bind the parameters before the config moves into the struct: the spaces are built from
        // them and `Config` is not `Copy`.
        let params = cfg.params;
        Ok(Self {
            rng: seeded_rng(cfg.seed),
            cfg,
            action_space: {
                let (low, high) = params.action_bounds_f32();
                BoxSpace::new_identical_bounds(vec![1], low, high)?
            },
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
        let params = self.cfg.params;
        let (min_action, max_action) = params.action_bounds_f32();
        let force = f64::from(raw.clamp(min_action, max_action));
        let mut velocity =
            state.velocity + force * params.power - params.gravity * (3.0 * state.position).cos();
        velocity = velocity.clamp(-params.max_speed, params.max_speed);

        let mut position = state.position + velocity;
        position = position.clamp(params.min_position, params.max_position);
        // At the left wall a still-negative velocity is zeroed (an inelastic stop),
        // exactly as in the reference.
        if position == params.min_position && velocity < 0.0 {
            velocity = 0.0;
        }

        let next = MountainCarContinuousState::new(position, velocity);
        let terminated = position >= params.goal_position && velocity >= params.goal_velocity;
        self.state = Some(next);

        // Reward = 100 on the terminal step, minus `0.1 * a^2` on the RAW action,
        // computed in f64 (matching Gymnasium's `math.pow(a, 2) * 0.1` grouping)
        // then narrowed to the f32 reward dtype. A finite raw action above about
        // 6e19 in magnitude narrows to `-inf`, where Gymnasium's float64 reward
        // stays finite: the f32 reward dtype cannot represent it.
        let mut reward = if terminated { 100.0_f64 } else { 0.0 };
        reward -= f64::from(raw) * f64::from(raw) * 0.1;

        let mut info = Info::new();
        if terminated && self.cfg.report_success {
            info.insert(
                gymnasium_core::IS_SUCCESS_KEY,
                gymnasium_core::InfoValue::Bool(true),
            );
        }

        Ok(StepReturn {
            observation: next.observation()?,
            reward: reward as f32,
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
                        "MountainCarContinuous initial_state needs exactly 2 values \
                         [position, velocity], got {}",
                        values.len()
                    )));
                };
                Some(MountainCarContinuousState::new(*position, *velocity))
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
            "MountainCarContinuous",
            || self.render_text(),
            || {
                let state = self.state.ok_or_else(|| {
                    GymnasiumError::EnvLifecycleError(
                        "MountainCarContinuous scene render requires reset before render"
                            .to_string(),
                    )
                })?;
                Ok(super::visual::mountain_car_continuous_scene(
                    state,
                    &self.cfg.params,
                ))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(30)
    }
}

/// MountainCarContinuous's parameters, through the shared contract.
impl ParameterizedEnv for MountainCarContinuousEnv {
    type Params = MountainCarContinuousParams;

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
                "MountainCarContinuous initial_state needs exactly 2 values [position, velocity], got {}",
                values.len()
            )));
        };
        validate_state_field(
            "MountainCarContinuous",
            "position",
            *position,
            params.min_position..=params.max_position,
        )?;
        validate_state_field(
            "MountainCarContinuous",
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
    registry.register::<MountainCarContinuousEnv>(MountainCarContinuousEnv::spec()?)
}
