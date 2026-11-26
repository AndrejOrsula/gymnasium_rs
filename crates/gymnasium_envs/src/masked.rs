//! The environment layer shared by the masked discrete decision rows (the board games and the
//! combinatorial-optimization rows): one generic [`MaskedEnv`] over a [`MaskedTask`] that supplies
//! its rules, reset distribution, features, reward, text frame and scene.
//!
//! # Action masking
//!
//! Every row has a `Discrete(n)` action space whose legal subset depends on the state. The layer
//! publishes that subset twice, as `1.0`/`0.0` per action:
//!
//! - as the **last `n` elements of the observation**, so lane-major vectors and host batches carry
//!   the mask in the same contiguous buffer as the features, with no per-step info map;
//! - as `info["action_mask"]` (a list of `0`/`1` integers, Gymnasium's `int8` mask convention) in
//!   every scalar reset and step `Info`.
//!
//! A task computes its legal set as a `u128` bit set (bit `a` set when action `a` is legal), so a
//! row has at most 128 actions. A state is terminal exactly when no action is legal; the step that
//! reaches it reports `terminated`.
//!
//! # Illegal actions
//!
//! An action inside `0..n` that the mask forbids is not an error, so random and unmasked policies
//! can still step every row: it forfeits the episode. The state stays as it was, the step pays the
//! task's forfeit reward (its `illegal_reward` parameter, or for a row whose remaining episode
//! can cost more, a penalty scaled by what is left) and terminates, and `info["illegal_action"]` is `true`. Any
//! step after termination (a forfeit or a terminal state) pays `0` and terminates again without
//! changing the state. An action outside `0..n` is refused, as on every discrete row.
//!
//! The trait is public so it can bound the public environment type, but callers name the concrete
//! row types (`FourInARowEnv`, ...), never implement or call it.

use std::fmt::Debug;
use std::marker::PhantomData;
use std::time::Duration;
use std::{any, iter};

use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvConfig, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, InfoValue,
    ParameterizedEnv, Registry, RenderMode, RenderOutput, ResetOptions, ResetReturn, Scene,
    StepReturn,
};
use rand::rngs::StdRng;

use crate::classic_control::contract::{self, ClassicState};
use crate::classic_control::lanes::{self, LaneDynamics, LaneStep};
use crate::classic_control::{self, ClassicConfig, DiscreteAction, Observation, RenderSize};
use crate::task_params::ResetState;

/// Info key of the published action mask.
pub const ACTION_MASK_KEY: &str = "action_mask";
/// Info key set to `true` on the step an illegal action forfeits.
pub const ILLEGAL_ACTION_KEY: &str = "illegal_action";

/// One masked discrete row: its rules, reset distribution, features and presentation.
pub trait MaskedTask: Debug + Send + Sync + 'static {
    /// The row's parameter set; it must include the forfeit reward [`Self::illegal_reward`] reads.
    type Params: EnvParams + Copy + PartialEq + Debug + Default + Send + Sync;
    /// One episode's state; its reset-option fields pin the instance or position.
    type State: ResetState<Params = Self::Params>;

    /// Registration ID.
    const ID: &'static str;
    /// Name used in messages and text frames.
    const NAME: &'static str;
    /// Number of discrete actions, at most 128.
    const NUM_ACTIONS: usize;
    /// Feature values ahead of the mask in the observation.
    const FEATURE_LEN: usize;
    /// The observation shape, `[FEATURE_LEN + NUM_ACTIONS]`.
    const OBSERVATION_SHAPE: &'static [usize];
    /// Registered episode limit.
    const MAX_EPISODE_STEPS: u64;
    /// Nominal serial cost of one lane-step at the default parameters, in nanoseconds.
    const LANE_STEP_NS: u64;
    /// Declared reward range at the schema defaults.
    const REWARD_RANGE: (Option<f64>, Option<f64>);
    /// Real-time display rate.
    const FRAME_RATE: u32;
    /// Raster size of the `Image` render.
    const RENDER_SIZE: (usize, usize);

    /// Reward of the step an illegal action forfeits from `state`; a row whose remaining
    /// episode could cost more than a fixed penalty scales it with what is left.
    fn illegal_reward(params: &Self::Params, state: &Self::State) -> f64;

    /// Draw a reset state.
    fn sample(params: &Self::Params, rng: &mut StdRng) -> Self::State;

    /// The legal actions of `state` as a bit set; empty exactly when `state` is terminal.
    fn legal_actions(params: &Self::Params, state: &Self::State) -> u128;

    /// Apply the legal `action` (and any built-in opponent's reply): the next state and the
    /// step's reward. Must not fail: a host batch draws `rng` on worker threads.
    fn advance(
        params: &Self::Params,
        state: &Self::State,
        action: usize,
        rng: &mut StdRng,
    ) -> (Self::State, f64);

    /// Write the [`Self::FEATURE_LEN`] feature values, each in `[0, 1]`.
    fn write_features(params: &Self::Params, state: &Self::State, out: &mut [f32]);

    /// Task-specific info keys for the scalar paths (scores, tour length, ...).
    fn info(_params: &Self::Params, _state: &Self::State, _info: &mut Info) {}

    /// The text frame (without the trailing mask line the layer appends).
    fn text(params: &Self::Params, state: &Self::State) -> String;

    /// The drawable scene.
    fn scene(params: &Self::Params, state: &Self::State) -> Scene;

    /// Recover the state the features encode for stateless scene rendering; `None` when the
    /// features are not a reachable encoding.
    fn state_from_features(params: &Self::Params, features: &[f32]) -> Option<Self::State>;
}

/// Seed, rendering, initial-state and parameter choices for a [`MaskedEnv`].
#[derive(Clone, Debug)]
pub struct MaskedConfig<T: MaskedTask> {
    /// Seed for the environment's reproducible reset stream.
    pub seed: Option<u64>,
    /// Output mode used by [`Env::render`].
    pub render_mode: RenderMode,
    /// Optional state used on construction and ordinary reset.
    pub initial_state: Option<T::State>,
    /// Task parameters.
    pub params: T::Params,
    task: PhantomData<T>,
}

impl<T: MaskedTask> Default for MaskedConfig<T> {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
            params: T::Params::default(),
            task: PhantomData,
        }
    }
}

impl<T: MaskedTask> MaskedConfig<T> {
    /// Set the reproducible reset seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Set the output mode used by rendering.
    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    /// Pin every reset to this exact state instead of drawing one; validated when the
    /// environment is built.
    #[must_use]
    pub fn with_initial_state(mut self, state: T::State) -> Self {
        self.initial_state = Some(state);
        self
    }

    /// Replace the task parameters.
    #[must_use]
    pub fn with_params(mut self, params: T::Params) -> Self {
        self.params = params;
        self
    }
}

impl<T: MaskedTask> EnvConfig for MaskedConfig<T> {
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}

impl<T: MaskedTask> ClassicConfig for MaskedConfig<T> {
    type Params = T::Params;

    fn from_seed_render(seed: Option<u64>, render_mode: RenderMode) -> Self {
        let cfg = Self::default().with_render_mode(render_mode);
        match seed {
            Some(seed) => cfg.with_seed(seed),
            None => cfg,
        }
    }

    fn params_mut(&mut self) -> &mut T::Params {
        &mut self.params
    }
}

/// A masked discrete row: `Discrete(T::NUM_ACTIONS)` actions and a `Box([T::FEATURE_LEN +
/// T::NUM_ACTIONS])` observation in `[0, 1]` whose tail is the action mask (see the
/// [module documentation](self)).
#[derive(Debug)]
pub struct MaskedEnv<T: MaskedTask> {
    /// Boxed with the state below: a pinned state can be hundreds of bytes (the block tower),
    /// and the erased catalog enums hold environments inline.
    cfg: Box<MaskedConfig<T>>,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    state: Option<Box<T::State>>,
    /// Whether an illegal action forfeited the current episode.
    forfeited: bool,
}

impl<T: MaskedTask> MaskedEnv<T> {
    /// Copy of the current state, or `None` before the first successful reset.
    #[must_use]
    pub fn state(&self) -> Option<T::State> {
        self.state.as_deref().copied()
    }

    /// The legal actions of the current state as `0`/`1` per action, or `None` before the first
    /// reset. After a forfeit the mask is the one the forfeited state had.
    #[must_use]
    pub fn action_mask(&self) -> Option<Vec<bool>> {
        let state = self.state()?;
        let legal = T::legal_actions(&self.cfg.params, &state);
        Some((0..T::NUM_ACTIONS).map(|a| legal >> a & 1 == 1).collect())
    }

    /// Build the one-element action tensor.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] only if `ndarray` rejects the one-element
    /// shape, which cannot happen. The value is not checked here; [`Env::step`] refuses one
    /// outside the action space.
    pub fn action(value: usize) -> GymnasiumResult<DiscreteAction> {
        classic_control::discrete_action(value)
    }

    /// The registration spec: canonical ID, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates the [`EnvSpec`] builders' errors; the fixed inputs satisfy them.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        let (low, high) = T::REWARD_RANGE;
        EnvSpec::new_rs(T::ID, any::type_name::<Self>())?
            .with_max_episode_steps(T::MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_secs_f64(1.0 / f64::from(T::FRAME_RATE)))?
            .with_reward_range(low, high)
            .map(classic_control::finish_spec)
    }

    /// Draw the scene of the state an observation encodes; `None` for a malformed observation
    /// (wrong length, a non-binary mask, a mask that disagrees with the features, or features
    /// no state produces) or parameters the schema refuses.
    #[must_use]
    pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
        let params = match params {
            Some(values) => T::Params::from_values_checked(values).ok()?,
            None => T::Params::default(),
        };
        let state = decode_observation::<T>(&params, observation)?;
        Some(T::scene(&params, &state))
    }

    fn observation_of(params: &T::Params, state: &T::State) -> GymnasiumResult<Observation> {
        use gymnasium_core::backend::TensorLike;

        let mut values = vec![0.0; T::FEATURE_LEN + T::NUM_ACTIONS];
        write_observation::<T>(params, state, &mut values);
        TensorLike::from_shape_vec(T::OBSERVATION_SHAPE, values)
    }

    fn info_of(params: &T::Params, state: &T::State, mut info: Info) -> Info {
        let legal = T::legal_actions(params, state);
        info.insert(
            ACTION_MASK_KEY,
            InfoValue::List(
                (0..T::NUM_ACTIONS)
                    .map(|a| InfoValue::I64(i64::from(legal >> a & 1 == 1)))
                    .collect(),
            ),
        );
        T::info(params, state, &mut info);
        info
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<T::State>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = match pinned {
            Some(state) => {
                ResetState::validate(&state, &self.cfg.params)?;
                state
            }
            None => self
                .cfg
                .initial_state
                .unwrap_or_else(|| T::sample(&self.cfg.params, &mut self.rng)),
        };
        self.store(state);
        self.forfeited = false;
        Ok(ResetReturn {
            observation: Self::observation_of(&self.cfg.params, &state)?,
            info: Self::info_of(
                &self.cfg.params,
                &state,
                contract::reset_info(&self.cfg.params, tag),
            ),
        })
    }

    /// Overwrite the boxed state in place, allocating only on the first reset.
    fn store(&mut self, state: T::State) {
        match &mut self.state {
            Some(slot) => **slot = state,
            None => self.state = Some(Box::new(state)),
        }
    }

    fn render_text(&self) -> String {
        match self.state() {
            Some(state) => {
                let legal = T::legal_actions(&self.cfg.params, &state);
                let actions: Vec<String> = (0..T::NUM_ACTIONS)
                    .filter(|a| legal >> a & 1 == 1)
                    .map(|a| a.to_string())
                    .collect();
                format!(
                    "{}\nlegal: {}\n",
                    T::text(&self.cfg.params, &state).trim_end(),
                    if actions.is_empty() {
                        "none (episode over)".to_string()
                    } else {
                        actions.join(" ")
                    }
                )
            }
            None => classic_control::needs_reset_text(T::NAME),
        }
    }
}

/// Write the features then the mask of `state` into `out`.
fn write_observation<T: MaskedTask>(params: &T::Params, state: &T::State, out: &mut [f32]) {
    let (features, mask) = out.split_at_mut(T::FEATURE_LEN);
    T::write_features(params, state, features);
    let legal = T::legal_actions(params, state);
    for (action, slot) in mask.iter_mut().enumerate() {
        *slot = f32::from(u8::from(legal >> action & 1 == 1));
    }
}

/// The state an observation encodes, accepted only when re-encoding it reproduces the
/// observation exactly (features and mask).
fn decode_observation<T: MaskedTask>(params: &T::Params, observation: &[f32]) -> Option<T::State> {
    if observation.len() != T::FEATURE_LEN + T::NUM_ACTIONS {
        return None;
    }
    let state = T::state_from_features(params, &observation[..T::FEATURE_LEN])?;
    let mut encoded = vec![0.0; observation.len()];
    write_observation::<T>(params, &state, &mut encoded);
    (encoded == observation).then_some(state)
}

impl<T: MaskedTask> Env for MaskedEnv<T> {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = MaskedConfig<T>;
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

    fn new(cfg: Self::Config) -> GymnasiumResult<Self> {
        debug_assert!(T::NUM_ACTIONS <= 128, "{} has too many actions", T::NAME);
        debug_assert_eq!(
            T::OBSERVATION_SHAPE.iter().product::<usize>(),
            T::FEATURE_LEN + T::NUM_ACTIONS,
            "masked observations must include features followed by one value per action"
        );
        contract::validate_params_and_state(&cfg.params, cfg.initial_state)?;
        Ok(Self {
            rng: classic_control::seeded_rng(cfg.seed),
            cfg: Box::new(cfg),
            action_space: DiscreteSpace::new(T::NUM_ACTIONS)?,
            observation_space: BoxSpace::new_identical_bounds(
                T::OBSERVATION_SHAPE.to_vec(),
                0.0,
                1.0,
            )?,
            state: None,
            forfeited: false,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let action =
            classic_control::extract_discrete_action(&self.action_space, &action, T::NAME)?;
        let raw = [action];
        <Self as LaneDynamics>::admit_action(&self.cfg.params, &raw)?;
        let state = self
            .state()
            .ok_or_else(|| classic_control::step_before_reset(T::NAME))?;
        let legal_before = T::legal_actions(&self.cfg.params, &state);
        let mut forfeited = self.forfeited;
        let step = Self::step_lane(&self.cfg.params, state, &mut forfeited, &raw, &mut self.rng)?;
        let forfeit_now = forfeited && !self.forfeited;
        self.forfeited = forfeited;
        self.store(step.state);
        let mut info = Info::new();
        if forfeit_now {
            debug_assert_eq!(
                legal_before >> action & 1,
                0,
                "a newly forfeited action must have been illegal in the prior state"
            );
            info.insert(ILLEGAL_ACTION_KEY, InfoValue::Bool(true));
        }
        Ok(StepReturn {
            observation: Self::observation_of(&self.cfg.params, &step.state)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: false,
            info: Self::info_of(&self.cfg.params, &step.state, info),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_core_with(None, None)
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        contract::decode_reset_request::<Self, T::State>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (pinned, tag) = contract::decode_reset_request::<Self, T::State>(self, &options)?
            .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        let (width, height) = T::RENDER_SIZE;
        classic_control::render_frame(
            &self.cfg.render_mode,
            T::NAME,
            RenderSize::Fixed { width, height },
            || self.render_text(),
            || {
                let state = self
                    .state()
                    .ok_or_else(|| classic_control::scene_before_reset(T::NAME))?;
                Ok(T::scene(&self.cfg.params, &state))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(T::FRAME_RATE)
    }
}

impl<T: MaskedTask> ParameterizedEnv for MaskedEnv<T> {
    type Params = T::Params;

    fn params(&self) -> &Self::Params {
        &self.cfg.params
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        self.validate_params(params)?;
        match initial_state {
            Some(values) => T::State::validate_values(Some(values), params),
            None => self
                .cfg
                .initial_state
                .map_or(Ok(()), |state| ResetState::validate(&state, params)),
        }
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.cfg.params = params;
        Ok(())
    }
}

impl<T: MaskedTask> LaneDynamics for MaskedEnv<T> {
    type Params = T::Params;
    type State = T::State;
    /// Whether an illegal action forfeited the episode.
    type Memory = bool;
    type ActionElem = usize;

    const ENV_NAME: &'static str = T::NAME;
    const ACTION_DIM: usize = 1;
    const OBSERVATION_SHAPE: &'static [usize] = T::OBSERVATION_SHAPE;
    const OBSERVATION_LEN: usize = T::FEATURE_LEN + T::NUM_ACTIONS;
    const LANE_STEP_NS: u64 = T::LANE_STEP_NS;

    fn validate_construction(params: &T::Params) -> GymnasiumResult<()> {
        contract::validate_params_and_state::<T::State>(params, None)
    }

    fn admit_action(_params: &T::Params, action: &[usize]) -> GymnasiumResult<()> {
        lanes::admit_discrete(T::NAME, T::NUM_ACTIONS, action)
    }

    fn sample_state(params: &T::Params, rng: &mut StdRng) -> T::State {
        T::sample(params, rng)
    }

    fn step_lane(
        params: &T::Params,
        state: T::State,
        forfeited: &mut bool,
        action: &[usize],
        rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<T::State>> {
        let [action] = action else {
            return Err(GymnasiumError::ValueError(format!(
                "{} action must have 1 element, got {}",
                T::NAME,
                action.len()
            )));
        };
        let legal = T::legal_actions(params, &state);
        if *forfeited || legal == 0 {
            return Ok(LaneStep {
                state,
                reward: 0.0,
                terminated: true,
            });
        }
        if legal >> action & 1 == 0 {
            *forfeited = true;
            return Ok(LaneStep {
                state,
                reward: T::illegal_reward(params, &state) as f32,
                terminated: true,
            });
        }
        let (next, reward) = T::advance(params, &state, *action, rng);
        Ok(LaneStep {
            terminated: T::legal_actions(params, &next) == 0,
            state: next,
            reward: reward as f32,
        })
    }

    fn write_observation(params: &T::Params, state: &T::State, out: &mut [f32]) {
        write_observation::<T>(params, state, out);
    }

    fn scene(params: &T::Params, state: &T::State) -> Scene {
        T::scene(params, state)
    }

    fn frame_rate(_params: &T::Params) -> u32 {
        T::FRAME_RATE
    }
}

/// Register the masked row `T` in `registry` under [`MaskedEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register_task<T: MaskedTask>(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<MaskedEnv<T>>(MaskedEnv::<T>::spec()?)
}

/// Lowest set bit of a non-empty legal set, then the next ones: the legal actions in order.
pub(crate) fn legal_iter(mut legal: u128) -> impl Iterator<Item = usize> {
    iter::from_fn(move || {
        if legal == 0 {
            return None;
        }
        let action = legal.trailing_zeros() as usize;
        legal &= legal - 1;
        Some(action)
    })
}

/// A uniform draw from a non-empty bit set.
pub(crate) fn uniform_member(set: u128, rng: &mut StdRng) -> usize {
    use rand::RngExt;

    debug_assert_ne!(set, 0, "uniform_member requires at least one legal action");
    let pick = rng.random_range(0..set.count_ones());
    legal_iter(set).nth(pick as usize).unwrap_or(0)
}

/// A uniform draw from a non-empty `u64` bit set.
pub(crate) fn uniform_bit(set: u64, rng: &mut StdRng) -> usize {
    uniform_member(u128::from(set), rng)
}
