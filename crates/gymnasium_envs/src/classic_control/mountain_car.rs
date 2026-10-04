use gymnasium_core::{
    Env, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParameterizedEnv, Registry, RenderMode,
    RenderOutput, ResetOptions, ResetReturn, Scene, StepReturn,
    space::{BoxSpace, DiscreteSpace},
};
use rand::{RngExt, rngs::StdRng};

use super::contract::{ClassicState, decode_reset_request, reset_info, validate_params_and_state};
use super::lanes::{LaneDynamics, LaneStep, admit_discrete};
use super::mountain_car_params::MountainCarParams;
use super::{
    DiscreteAction, Observation, discrete_action, extract_discrete_action, finish_spec,
    impl_classic_config, observation, render_frame, seeded_rng, validate_finite_config,
    validate_reset_range, validate_state_field, write_f64_observation,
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

impl ClassicState for MountainCarState {
    type Params = MountainCarParams;
    const ENV_NAME: &'static str = "MountainCar";
    const FIELD_NAMES: &'static [&'static str] = &["position", "velocity"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [position, velocity] = values else {
            return None;
        };
        Some(Self::new(*position, *velocity))
    }

    fn validate(&self, params: &MountainCarParams) -> GymnasiumResult<()> {
        validate_state_field(
            "MountainCar",
            "position",
            self.position,
            params.min_position..=params.max_position,
        )?;
        validate_state_field(
            "MountainCar",
            "velocity",
            self.velocity,
            -params.max_speed..=params.max_speed,
        )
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
            // Gymnasium's registered `reward_threshold` for the same task.
            .with_reward_threshold(-110.0)?
            .with_reward_range(Some(-1.0), Some(-1.0))
            .map(finish_spec)
    }

    fn reset_state(&mut self) -> MountainCarState {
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
        pinned: Option<MountainCarState>,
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
            info: reset_info(&self.cfg.params, tag),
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
        validate_mountain_car_params(&cfg.params, cfg.initial_state)?;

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

        let step = Self::step_lane(&self.cfg.params, state, &mut (), &[action], &mut self.rng)?;
        let terminated = step.terminated;
        self.state = Some(step.state);

        let mut info = Info::new();
        if terminated && self.cfg.report_success {
            info.insert(
                gymnasium_core::IS_SUCCESS_KEY,
                gymnasium_core::InfoValue::Bool(true),
            );
        }

        Ok(StepReturn {
            observation: step.state.observation()?,
            reward: step.reward,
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
        let (pinned, tag) = decode_reset_request::<Self, MountainCarState>(self, &options)?
            .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render_frame(
            &self.cfg.render_mode,
            "MountainCar",
            super::RenderSize::Fixed {
                width: 600,
                height: 400,
            },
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
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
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
        MountainCarState::validate_values(initial_state, params)
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.cfg.params = params;
        Ok(())
    }
}

/// Every check the constructor applies to the parameters, then to the pinned initial state.
fn validate_mountain_car_params(
    params: &MountainCarParams,
    initial_state: Option<MountainCarState>,
) -> GymnasiumResult<()> {
    validate_reset_range(
        "MountainCar",
        params.reset_low,
        params.reset_high,
        params.min_position..=params.max_position,
    )?;
    validate_finite_config("MountainCar", "goal_velocity", params.goal_velocity)?;
    validate_params_and_state(params, initial_state)
}

fn sample_initial_state(params: &MountainCarParams, rng: &mut StdRng) -> MountainCarState {
    MountainCarState::new(rng.random_range(params.reset_low..params.reset_high), 0.0)
}

/// MountainCar's per-lane dynamics, shared with [`super::batch::HostBatchEnv`]. The scalar
/// step's `is_success` info stays with the scalar environment.
impl LaneDynamics for MountainCarEnv {
    type Params = MountainCarParams;
    type State = MountainCarState;
    type Memory = ();
    type ActionElem = usize;

    const ENV_NAME: &'static str = "MountainCar";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[2];
    const OBSERVATION_LEN: usize = 2;

    fn validate_construction(params: &MountainCarParams) -> GymnasiumResult<()> {
        validate_mountain_car_params(params, None)
    }

    fn admit_action(_params: &MountainCarParams, action: &[usize]) -> GymnasiumResult<()> {
        admit_discrete("MountainCar", 3, action)
    }

    fn sample_state(params: &MountainCarParams, rng: &mut StdRng) -> MountainCarState {
        sample_initial_state(params, rng)
    }

    fn step_lane(
        params: &MountainCarParams,
        state: MountainCarState,
        _memory: &mut (),
        action: &[usize],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<MountainCarState>> {
        // Same grouping as Gymnasium: v + ((a - 1) * force + cos(3p) * -gravity).
        let mut velocity = state.velocity
            + ((action[0] as f64 - 1.0) * params.force
                + (3.0 * state.position).cos() * -params.gravity);
        velocity = velocity.clamp(-params.max_speed, params.max_speed);

        let mut position = state.position + velocity;
        position = position.clamp(params.min_position, params.max_position);
        if position == params.min_position && velocity < 0.0 {
            velocity = 0.0;
        }

        let next = MountainCarState::new(position, velocity);
        let terminated = position >= params.goal_position && velocity >= params.goal_velocity;

        Ok(LaneStep {
            state: next,
            reward: -1.0,
            terminated,
        })
    }

    fn write_observation(_params: &MountainCarParams, state: &MountainCarState, out: &mut [f32]) {
        write_f64_observation(out, [state.position, state.velocity]);
    }

    fn frame_rate(_params: &MountainCarParams) -> u32 {
        30
    }

    fn scene(params: &MountainCarParams, state: &MountainCarState) -> Scene {
        super::visual::mountain_car_scene(*state, params)
    }
}

pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<MountainCarEnv>(MountainCarEnv::spec()?)
}
