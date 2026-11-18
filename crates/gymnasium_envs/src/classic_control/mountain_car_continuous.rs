//! Continuous-action MountainCar dynamics and configuration.

use std::any;

use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    Env, EnvSpec, GymnasiumResult, Info, InfoValue, Registry, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use super::contract::{self, ClassicState};
use super::lanes::{self, LaneDynamics, LaneStep};
use super::mountain_car_continuous_params::MountainCarContinuousParams;
use super::{
    ContinuousAction, MOUNTAIN_CAR_ID, Observation, RenderSize, actions, impl_classic_config,
    impl_classic_parameterized, lifecycle, numeric, render, validation,
};
use crate::catalog::options;

/// Registry time limit for continuous MountainCar, in environment steps.
pub const MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS: u64 = 999;

/// Internal state: the car's position along the track and its velocity. The
/// observation IS the state (2-dim `[position, velocity]`), unlike Pendulum.
///
/// The state stays `f64` between steps. Gymnasium stores it as float32 after every step (and
/// NumPy 2 then steps in float32) and groups the velocity update as
/// `v + (force * power - 0.0025 * cos(3p))`, so long episodes drift from Gymnasium in the low
/// float32 bits: up to 5.4e-5 per observation element across 300 seeded episodes, with no
/// termination step changed. Matching it would change default trajectories, so the
/// drift is kept.
/// Continuous MountainCar's track position and horizontal velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MountainCarContinuousState {
    /// Position along the track, bounded by the configured position limits.
    pub position: f64,
    /// Horizontal velocity, bounded by the configured maximum speed.
    pub velocity: f64,
}

impl MountainCarContinuousState {
    /// Construct a state from a track position and horizontal velocity.
    #[must_use]
    pub const fn new(position: f64, velocity: f64) -> Self {
        Self { position, velocity }
    }

    /// The observation tensor `[position, velocity]` of this state, narrowed to `f32`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always the two values passed, so this does not fail in practice.
    pub fn observation(self) -> GymnasiumResult<Observation> {
        numeric::observation([self.position, self.velocity])
    }
}

impl ClassicState for MountainCarContinuousState {
    type Params = MountainCarContinuousParams;
    const ENV_NAME: &'static str = "MountainCarContinuous";
    const FIELD_NAMES: &'static [&'static str] = &["position", "velocity"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [position, velocity] = values else {
            return None;
        };
        Some(Self::new(*position, *velocity))
    }

    fn validate(&self, params: &MountainCarContinuousParams) -> GymnasiumResult<()> {
        validation::validate_state_field(
            "MountainCarContinuous",
            "position",
            self.position,
            params.min_position..=params.max_position,
        )?;
        validation::validate_state_field(
            "MountainCarContinuous",
            "velocity",
            self.velocity,
            -params.max_speed..=params.max_speed,
        )
    }
}

/// Construction options for [`MountainCarContinuousEnv`].
#[derive(Clone, Debug, Default)]
pub struct MountainCarContinuousConfig {
    /// Optional random-generator seed used for reset sampling.
    pub seed: Option<u64>,
    /// Output requested from calls to `render`.
    pub render_mode: RenderMode,
    /// Optional state used by every reset instead of sampling a new state.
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

/// Gymnasium-style continuous-action MountainCar environment.
#[derive(Debug)]
pub struct MountainCarContinuousEnv {
    cfg: MountainCarContinuousConfig,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<MountainCarContinuousState>,
}

impl MountainCarContinuousEnv {
    /// Return the current state, or `None` before the first reset.
    #[must_use]
    pub const fn state(&self) -> Option<MountainCarContinuousState> {
        self.state
    }

    /// Build the one-element continuous action tensor holding `force`.
    ///
    /// # Errors
    ///
    /// Propagates
    /// [`TensorLike::from_shape_vec`](gymnasium_core::backend::TensorLike::from_shape_vec) errors;
    /// the shape is always `[1]`, so this does not fail in practice. `force` is not checked here;
    /// [`Env::step`] refuses a non-finite value and clips one outside the bounds.
    pub fn action(force: f32) -> GymnasiumResult<ContinuousAction> {
        actions::continuous_action(force)
    }

    /// The registration spec: canonical ID, alias, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvSpec::new_rs`], [`EnvSpec::with_alias`],
    /// [`EnvSpec::with_max_episode_steps`], [`EnvSpec::with_reward_threshold`] and
    /// [`EnvSpec::with_reward_range`]. The inputs are fixed values that satisfy them, so this does
    /// not fail in practice.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(MOUNTAIN_CAR_ID, any::type_name::<Self>())?
            .with_options(
                options::options_for::<Self>(),
                options::options_role_for::<Self>(),
            )
            .with_alias("rs/classic_control/mountaincarcontinuous")?
            .with_max_episode_steps(MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS)?
            // Gymnasium's registered `reward_threshold` for the same task.
            .with_reward_threshold(90.0)?
            .with_reward_range(
                Some(Self::reward_lower_bound(
                    &MountainCarContinuousParams::default(),
                )),
                Some(100.0),
            )
            .map(render::finish_spec)
    }

    pub(crate) fn instance_spec_from(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        spec.with_reward_range(
            Some(Self::reward_lower_bound(&self.cfg.params)),
            Some(100.0),
        )
    }

    #[must_use]
    fn reward_lower_bound(params: &MountainCarContinuousParams) -> f64 {
        // Bound in-action-space penalties using the consumed f32 endpoints,
        // step's f64 multiplication order and the final f32 reward rounding.
        // Accepted out-of-space actions retain their unbounded raw penalty.
        let (low, high) = params.action_bounds_f32();
        let action = f64::from(low.abs().max(high.abs()));
        f64::from((-(action * action * 0.1)) as f32)
    }

    fn reset_state(&mut self) -> MountainCarContinuousState {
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
        pinned: Option<MountainCarContinuousState>,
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

    #[must_use]
    fn render_text(&self) -> String {
        match self.state {
            Some(state) => format!(
                "MountainCarContinuous position={:.6} velocity={:.6}",
                state.position, state.velocity,
            ),
            None => lifecycle::needs_reset_text("MountainCarContinuous"),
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
        validate_mountain_car_continuous_params(&cfg.params, cfg.initial_state)?;

        // Bind the parameters before the config moves into the struct: the spaces are built from
        // them and `Config` is not `Copy`.
        let params = cfg.params;
        Ok(Self {
            rng: validation::seeded_rng(cfg.seed),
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
        let raw = actions::extract_continuous_action(&action, "MountainCarContinuous")?;
        let state = self
            .state
            .ok_or_else(|| lifecycle::step_before_reset("MountainCarContinuous"))?;

        let step = Self::step_lane(&self.cfg.params, state, &mut (), &[raw], &mut self.rng)?;
        let terminated = step.terminated;
        self.state = Some(step.state);

        let mut info = Info::new();
        if terminated && self.cfg.report_success {
            info.insert(gymnasium_core::IS_SUCCESS_KEY, InfoValue::Bool(true));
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
        contract::decode_reset_request::<Self, MountainCarContinuousState>(self, options)
            .map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        // Decode and validate the whole candidate before reseeding or publishing parameters.
        let (pinned, tag) =
            contract::decode_reset_request::<Self, MountainCarContinuousState>(self, &options)?
                .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        render::render_frame(
            &self.cfg.render_mode,
            "MountainCarContinuous",
            RenderSize::Fixed {
                width: 600,
                height: 400,
            },
            || self.render_text(),
            || {
                let state = self
                    .state
                    .ok_or_else(|| lifecycle::scene_before_reset("MountainCarContinuous"))?;
                Ok(super::visual::mountain_car_continuous_scene(
                    state,
                    &self.cfg.params,
                ))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(<Self as LaneDynamics>::frame_rate(&self.cfg.params))
    }
}

impl_classic_parameterized! {
    /// MountainCarContinuous's parameters, through the shared contract.
    MountainCarContinuousEnv, MountainCarContinuousState, MountainCarContinuousParams
}

/// Every check the constructor applies to the parameters, then to the pinned initial state.
fn validate_mountain_car_continuous_params(
    params: &MountainCarContinuousParams,
    initial_state: Option<MountainCarContinuousState>,
) -> GymnasiumResult<()> {
    validation::validate_reset_range(
        "MountainCarContinuous",
        params.reset_low,
        params.reset_high,
        params.min_position..=params.max_position,
    )?;
    validation::validate_finite_config(
        "MountainCarContinuous",
        "goal_velocity",
        params.goal_velocity,
    )?;
    contract::validate_params_and_state(params, initial_state)
}

fn sample_initial_state(
    params: &MountainCarContinuousParams,
    rng: &mut StdRng,
) -> MountainCarContinuousState {
    use rand::RngExt;

    MountainCarContinuousState::new(rng.random_range(params.reset_low..params.reset_high), 0.0)
}

/// MountainCarContinuous's per-lane dynamics, shared with [`super::batch::HostBatchEnv`]. The
/// scalar step's `is_success` info stays with the scalar environment.
impl LaneDynamics for MountainCarContinuousEnv {
    type Params = MountainCarContinuousParams;
    type State = MountainCarContinuousState;
    type Memory = ();
    type ActionElem = f32;

    const ENV_NAME: &'static str = "MountainCarContinuous";
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = &[2];
    const OBSERVATION_LEN: usize = 2;
    const LANE_STEP_NS: u64 = 11;

    fn validate_construction(params: &MountainCarContinuousParams) -> GymnasiumResult<()> {
        validate_mountain_car_continuous_params(params, None)
    }

    fn admit_action(_params: &MountainCarContinuousParams, action: &[f32]) -> GymnasiumResult<()> {
        lanes::admit_finite("MountainCarContinuous", 1, action)
    }

    fn sample_state(
        params: &MountainCarContinuousParams,
        rng: &mut StdRng,
    ) -> MountainCarContinuousState {
        sample_initial_state(params, rng)
    }

    fn step_lane(
        params: &MountainCarContinuousParams,
        state: MountainCarContinuousState,
        _memory: &mut (),
        action: &[f32],
        _rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<MountainCarContinuousState>> {
        // Gymnasium clips (not rejects) the force into `[min_action, max_action]`
        // in f32 (the action dtype) before the f64 dynamics; the reward penalty
        // below uses the RAW action, so the clip and the penalty deliberately see
        // different values.
        let raw = action[0];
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

        // Reward = 100 on the terminal step, minus `0.1 * a^2` on the RAW action,
        // computed in f64 (matching Gymnasium's `math.pow(a, 2) * 0.1` grouping)
        // then narrowed to the f32 reward dtype. A finite raw action above about
        // 6e19 in magnitude narrows to `-inf`, where Gymnasium's float64 reward
        // stays finite: the f32 reward dtype cannot represent it.
        let mut reward = if terminated { 100.0_f64 } else { 0.0 };
        reward -= f64::from(raw) * f64::from(raw) * 0.1;

        Ok(LaneStep {
            state: next,
            reward: reward as f32,
            terminated,
        })
    }

    fn write_observation(
        _params: &MountainCarContinuousParams,
        state: &MountainCarContinuousState,
        out: &mut [f32],
    ) {
        numeric::write_f64_observation(out, [state.position, state.velocity]);
    }

    fn frame_rate(_params: &MountainCarContinuousParams) -> u32 {
        30
    }

    fn scene(params: &MountainCarContinuousParams, state: &MountainCarContinuousState) -> Scene {
        super::visual::mountain_car_continuous_scene(*state, params)
    }
}

/// Register [`MountainCarContinuousEnv`] in `registry` under
/// [`MountainCarContinuousEnv::spec`].
///
/// # Errors
///
/// Returns
/// [`GymnasiumError::RegistrationError`](gymnasium_core::GymnasiumError::RegistrationError) if
/// the canonical ID or its alias `rs/classic_control/mountaincarcontinuous` is already
/// registered in `registry` as an ID or alias.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<MountainCarContinuousEnv>(MountainCarContinuousEnv::spec()?)
}
