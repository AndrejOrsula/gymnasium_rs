//! Two-player arcade sports rows: the agent plays one side of a planar ball game against a
//! built-in scripted opponent, on one generic [`ArcadeEnv`] over an [`ArcadeTask`] that supplies
//! the game's physics, serve distribution, opponent, observation and presentation.
//!
//! # Rows
//!
//! - `rs/arcade/volleyball` ([`volleyball`]): two dome-shaped players either side of a fence keep
//!   a ball off their floor, with the court, physics, `Discrete(6)` action table and 12-value
//!   observation of the open-source `slimevolleygym` benchmark.
//! - `rs/arcade/air_hockey` ([`air_hockey`]): a mallet driven by `Box([2])` velocity commands
//!   strikes a puck into the opponent's goal on a low-friction table.
//! - `rs/arcade/paddle_ball` ([`paddle_ball`]): the two-paddle table-tennis video game, with
//!   `Discrete(3)` paddle moves and speed-up and angled returns.
//!
//! # Layer contract
//!
//! The task picks its action kind ([`DiscreteActions`] or [`ContinuousActions`]); a discrete
//! action outside `0..n` is refused, and a continuous command must be finite and is clipped to
//! `[-1, 1]` by the task. Each step advances the game by one decision under the agent's action
//! and the opponent's reply, and pays `+1` for each point the agent wins and `-1` for each it
//! loses (plus any per-task shaping). The step that ends the match (a side reaching its target
//! or losing its last life) reports `terminated`; stepping a finished match again pays `0`,
//! terminates again and leaves the state unchanged. Registered episode limits truncate long
//! matches.
//!
//! All physics runs in `f64` with `+`, `-`, `*`, `/` and `sqrt` only, which IEEE 754 rounds
//! exactly, so seeded trajectories are bit-identical across targets; the opponent's randomness
//! and every serve draw from the environment's stream a fixed number of times per step.
//!
//! The trait is public so it can bound the public environment type, but callers name the
//! concrete row types (`VolleyballEnv`, ...), never implement or call it.

pub mod air_hockey;
pub mod paddle_ball;
pub mod volleyball;

pub use air_hockey::{
    AIR_HOCKEY_ID, AirHockey, AirHockeyConfig, AirHockeyEnv, AirHockeyParams, AirHockeyState,
};
pub use paddle_ball::{
    PADDLE_BALL_ID, PaddleBall, PaddleBallConfig, PaddleBallEnv, PaddleBallParams, PaddleBallState,
};
pub use volleyball::{
    VOLLEYBALL_ID, Volleyball, VolleyballConfig, VolleyballEnv, VolleyballParams, VolleyballState,
};

use std::fmt::Debug;
use std::marker::PhantomData;
use std::time::Duration;

use gymnasium_core::backend::{DType, TensorLike};
use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    Env, EnvConfig, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParameterizedEnv,
    Registry, RenderMode, RenderOutput, ResetOptions, ResetReturn, Scene, Space, StepReturn,
};
use rand::rngs::StdRng;

use crate::classic_control::contract::{self, ClassicState};
use crate::classic_control::lanes::{self, LaneDynamics, LaneStep};
use crate::classic_control::{
    self, ClassicConfig, ContinuousAction, DiscreteAction, Observation, RenderSize,
    needs_reset_text, scene_before_reset, step_before_reset,
};
use crate::task_params::ResetState;

/// An arcade row's action kind: its element type, tensor, space and admission rule.
pub trait ArcadeActions: Debug + Send + Sync + 'static {
    /// One action element: `usize` for a discrete row, `f32` for a continuous one.
    type Elem: DType + Copy + PartialEq + Debug + Send + Sync;
    /// The action tensor.
    type Tensor: TensorLike<Self::Elem> + Debug;
    /// The action space.
    type Space: Space<Self::Elem, Self::Tensor> + Clone + Debug + Send + Sync;
    /// Action elements per step.
    const DIM: usize;

    /// The action space.
    ///
    /// # Errors
    ///
    /// Propagates the space constructor's error; the fixed inputs satisfy it.
    fn space() -> GymnasiumResult<Self::Space>;

    /// The elements of a scalar action, refused exactly where [`Self::admit`] refuses them (and
    /// for a wrong shape or a non-contiguous tensor).
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] naming the problem.
    fn extract(
        space: &Self::Space,
        action: &Self::Tensor,
        name: &str,
    ) -> GymnasiumResult<Vec<Self::Elem>>;

    /// Refuse one lane's action elements exactly where the scalar environment refuses them.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] naming the problem.
    fn admit(name: &str, action: &[Self::Elem]) -> GymnasiumResult<()>;
}

/// `Discrete(N)` actions.
#[derive(Clone, Copy, Debug)]
pub struct DiscreteActions<const N: usize>;

impl<const N: usize> ArcadeActions for DiscreteActions<N> {
    type Elem = usize;
    type Tensor = DiscreteAction;
    type Space = DiscreteSpace;
    const DIM: usize = 1;

    fn space() -> GymnasiumResult<DiscreteSpace> {
        DiscreteSpace::new(N)
    }

    fn extract(
        space: &DiscreteSpace,
        action: &DiscreteAction,
        name: &str,
    ) -> GymnasiumResult<Vec<usize>> {
        let value = classic_control::extract_discrete_action(space, action, name)?;
        Ok(vec![value])
    }

    fn admit(name: &str, action: &[usize]) -> GymnasiumResult<()> {
        lanes::admit_discrete(name, N, action)
    }
}

/// `Box([D])` commands in `[-1, 1]`; finite values outside are clipped by the task.
#[derive(Clone, Copy, Debug)]
pub struct ContinuousActions<const D: usize>;

impl<const D: usize> ArcadeActions for ContinuousActions<D> {
    type Elem = f32;
    type Tensor = ContinuousAction;
    type Space = BoxSpace<f32>;
    const DIM: usize = D;

    fn space() -> GymnasiumResult<BoxSpace<f32>> {
        BoxSpace::new_identical_bounds(vec![D], -1.0, 1.0)
    }

    fn extract(
        _space: &BoxSpace<f32>,
        action: &ContinuousAction,
        name: &str,
    ) -> GymnasiumResult<Vec<f32>> {
        if action.shape() != [D] {
            return Err(GymnasiumError::ValueError(format!(
                "{name} action must have shape [{D}], got {:?}",
                action.shape()
            )));
        }
        if action.as_slice_memory_order().is_none() {
            return Err(GymnasiumError::ValueError(format!(
                "{name} action must be contiguous"
            )));
        }
        let values: Vec<f32> = action.iter().copied().collect();
        Self::admit(name, &values)?;
        Ok(values)
    }

    fn admit(name: &str, action: &[f32]) -> GymnasiumResult<()> {
        lanes::admit_finite(name, D, action)
    }
}

/// One arcade row: its physics, serve distribution, opponent, observation and presentation.
pub trait ArcadeTask: Debug + Send + Sync + 'static {
    /// The row's parameter set.
    type Params: EnvParams + Copy + PartialEq + Debug + Default + Send + Sync;
    /// One match's state; its reset-option fields pin a position.
    type State: ResetState<Params = Self::Params>;
    /// The action kind.
    type Actions: ArcadeActions;

    /// Registration ID.
    const ID: &'static str;
    /// Name used in messages and text frames.
    const NAME: &'static str;
    /// The observation shape (one axis).
    const OBSERVATION_SHAPE: &'static [usize];
    /// Observation length, the product of [`Self::OBSERVATION_SHAPE`].
    const OBSERVATION_LEN: usize;
    /// Uniform bounds of every observation value.
    const OBSERVATION_BOUNDS: (f32, f32);
    /// Registered episode limit.
    const MAX_EPISODE_STEPS: u64;
    /// Nominal serial cost of one lane-step at the default parameters, in nanoseconds.
    const LANE_STEP_NS: u64;
    /// Declared reward range at the schema defaults.
    const REWARD_RANGE: (Option<f64>, Option<f64>);
    /// Decisions per second of game time.
    const FRAME_RATE: u32;
    /// Raster size `(width, height)` of the `Image` render.
    const RENDER_SIZE: (usize, usize);

    /// Draw a reset state.
    fn sample(params: &Self::Params, rng: &mut StdRng) -> Self::State;

    /// Advance one decision under the agent's admitted action and the opponent's reply: the
    /// next state and the step's reward. Must not fail: a host batch draws `rng` on worker
    /// threads.
    fn advance(
        params: &Self::Params,
        state: &Self::State,
        action: &[<Self::Actions as ArcadeActions>::Elem],
        rng: &mut StdRng,
    ) -> (Self::State, f64);

    /// Whether the match is over.
    fn terminated(params: &Self::Params, state: &Self::State) -> bool;

    /// Write the [`Self::OBSERVATION_LEN`] observation values.
    fn write_observation(params: &Self::Params, state: &Self::State, out: &mut [f32]);

    /// Task-specific info keys (score, lives, the opponent's action, ...).
    fn info(params: &Self::Params, state: &Self::State, info: &mut Info);

    /// The text frame.
    fn text(params: &Self::Params, state: &Self::State) -> String;

    /// Draw the scene an observation shows; `None` for a malformed observation. The
    /// environment renders its own observation through this same function.
    fn scene_from_observation(params: &Self::Params, observation: &[f32]) -> Option<Scene>;
}

/// Seed, rendering, initial-state and parameter choices for an [`ArcadeEnv`].
#[derive(Clone, Debug)]
pub struct ArcadeConfig<T: ArcadeTask> {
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

impl<T: ArcadeTask> Default for ArcadeConfig<T> {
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

impl<T: ArcadeTask> ArcadeConfig<T> {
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

impl<T: ArcadeTask> EnvConfig for ArcadeConfig<T> {
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}

impl<T: ArcadeTask> ClassicConfig for ArcadeConfig<T> {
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

/// An arcade row against a built-in opponent (see the [module documentation](self)).
#[derive(Debug)]
pub struct ArcadeEnv<T: ArcadeTask> {
    cfg: Box<ArcadeConfig<T>>,
    action_space: <T::Actions as ArcadeActions>::Space,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    /// Boxed so the erased catalog enums, which hold environments inline, stay small.
    state: Option<Box<T::State>>,
}

impl<T: ArcadeTask> ArcadeEnv<T> {
    /// Copy of the current state, or `None` before the first successful reset.
    #[must_use]
    pub fn state(&self) -> Option<T::State> {
        self.state.as_deref().copied()
    }

    /// Build an action tensor from its elements (one index for a discrete row).
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] if `elements` does not hold exactly the
    /// row's action elements. Values are not checked here; [`Env::step`] refuses inadmissible
    /// ones.
    pub fn action(
        elements: Vec<<T::Actions as ArcadeActions>::Elem>,
    ) -> GymnasiumResult<<T::Actions as ArcadeActions>::Tensor> {
        TensorLike::from_shape_vec(&[<T::Actions as ArcadeActions>::DIM], elements)
    }

    /// The registration spec: canonical ID, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates the [`EnvSpec`] builders' errors; the fixed inputs satisfy them.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        let (low, high) = T::REWARD_RANGE;
        EnvSpec::new_rs(T::ID, std::any::type_name::<Self>())?
            .with_max_episode_steps(T::MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_secs_f64(1.0 / f64::from(T::FRAME_RATE)))?
            .with_reward_range(low, high)
            .map(classic_control::finish_spec)
    }

    /// Draw the scene an observation shows, or `None` for a malformed observation or
    /// parameters the schema refuses.
    #[must_use]
    pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
        let params = match params {
            Some(values) => T::Params::from_values_checked(values).ok()?,
            None => T::Params::default(),
        };
        let (low, high) = T::OBSERVATION_BOUNDS;
        if observation.len() != T::OBSERVATION_LEN
            || observation
                .iter()
                .any(|value| !value.is_finite() || *value < low || *value > high)
        {
            return None;
        }
        T::scene_from_observation(&params, observation)
    }

    fn observation_values(params: &T::Params, state: &T::State) -> Vec<f32> {
        let mut values = vec![0.0; T::OBSERVATION_LEN];
        T::write_observation(params, state, &mut values);
        values
    }

    fn observation_of(params: &T::Params, state: &T::State) -> GymnasiumResult<Observation> {
        TensorLike::from_shape_vec(
            T::OBSERVATION_SHAPE,
            Self::observation_values(params, state),
        )
    }

    fn info_of(params: &T::Params, state: &T::State, mut info: Info) -> Info {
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
        Ok(ResetReturn {
            observation: Self::observation_of(&self.cfg.params, &state)?,
            info: Self::info_of(
                &self.cfg.params,
                &state,
                contract::reset_info(&self.cfg.params, tag),
            ),
        })
    }

    /// Replace the current state, reusing its box.
    fn store(&mut self, state: T::State) {
        match &mut self.state {
            Some(slot) => **slot = state,
            None => self.state = Some(Box::new(state)),
        }
    }
}

impl<T: ArcadeTask> Env for ArcadeEnv<T> {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = <T::Actions as ArcadeActions>::Elem;
    type ActionTensorLike = <T::Actions as ArcadeActions>::Tensor;
    type Config = ArcadeConfig<T>;
    type ActionSpace = <T::Actions as ArcadeActions>::Space;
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
        debug_assert_eq!(
            T::OBSERVATION_SHAPE.iter().product::<usize>(),
            T::OBSERVATION_LEN
        );
        contract::validate_params_and_state(&cfg.params, cfg.initial_state)?;
        let (low, high) = T::OBSERVATION_BOUNDS;
        Ok(Self {
            rng: classic_control::seeded_rng(cfg.seed),
            cfg: Box::new(cfg),
            action_space: <T::Actions as ArcadeActions>::space()?,
            observation_space: BoxSpace::new_identical_bounds(
                T::OBSERVATION_SHAPE.to_vec(),
                low,
                high,
            )?,
            state: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let elements =
            <T::Actions as ArcadeActions>::extract(&self.action_space, &action, T::NAME)?;
        <Self as LaneDynamics>::admit_action(&self.cfg.params, &elements)?;
        let state = self.state().ok_or_else(|| step_before_reset(T::NAME))?;
        let step = Self::step_lane(&self.cfg.params, state, &mut (), &elements, &mut self.rng)?;
        self.store(step.state);
        Ok(StepReturn {
            observation: Self::observation_of(&self.cfg.params, &step.state)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: false,
            info: Self::info_of(&self.cfg.params, &step.state, Info::new()),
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
            || match self.state() {
                Some(state) => T::text(&self.cfg.params, &state),
                None => needs_reset_text(T::NAME),
            },
            || {
                let state = self.state().ok_or_else(|| scene_before_reset(T::NAME))?;
                let observation = Self::observation_values(&self.cfg.params, &state);
                T::scene_from_observation(&self.cfg.params, &observation).ok_or_else(|| {
                    GymnasiumError::ValueError(format!(
                        "{} could not draw its own observation",
                        T::NAME
                    ))
                })
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some(T::FRAME_RATE)
    }
}

impl<T: ArcadeTask> ParameterizedEnv for ArcadeEnv<T> {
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

impl<T: ArcadeTask> LaneDynamics for ArcadeEnv<T> {
    type Params = T::Params;
    type State = T::State;
    type Memory = ();
    type ActionElem = <T::Actions as ArcadeActions>::Elem;

    const ENV_NAME: &'static str = T::NAME;
    const ACTION_DIM: usize = <T::Actions as ArcadeActions>::DIM;
    const OBSERVATION_SHAPE: &'static [usize] = T::OBSERVATION_SHAPE;
    const OBSERVATION_LEN: usize = T::OBSERVATION_LEN;
    const LANE_STEP_NS: u64 = T::LANE_STEP_NS;

    fn validate_construction(params: &T::Params) -> GymnasiumResult<()> {
        contract::validate_params_and_state::<T::State>(params, None)
    }

    fn admit_action(_params: &T::Params, action: &[Self::ActionElem]) -> GymnasiumResult<()> {
        <T::Actions as ArcadeActions>::admit(T::NAME, action)
    }

    fn sample_state(params: &T::Params, rng: &mut StdRng) -> T::State {
        T::sample(params, rng)
    }

    fn step_lane(
        params: &T::Params,
        state: T::State,
        _memory: &mut (),
        action: &[Self::ActionElem],
        rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<T::State>> {
        if T::terminated(params, &state) {
            return Ok(LaneStep {
                state,
                reward: 0.0,
                terminated: true,
            });
        }
        let (next, reward) = T::advance(params, &state, action, rng);
        Ok(LaneStep {
            terminated: T::terminated(params, &next),
            state: next,
            reward: reward as f32,
        })
    }

    fn write_observation(params: &T::Params, state: &T::State, out: &mut [f32]) {
        T::write_observation(params, state, out);
    }

    fn scene(params: &T::Params, state: &T::State) -> Scene {
        let observation = Self::observation_values(params, state);
        T::scene_from_observation(params, &observation).unwrap_or(Scene {
            primitives: Vec::new(),
            aspect_ratio: 1.0,
        })
    }

    fn frame_rate(_params: &T::Params) -> u32 {
        T::FRAME_RATE
    }
}

/// Register the arcade row `T` in `registry` under [`ArcadeEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register_task<T: ArcadeTask>(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<ArcadeEnv<T>>(ArcadeEnv::<T>::spec()?)
}

/// One body's planar position and velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
}

impl Body {
    pub(crate) const fn at(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            vx: 0.0,
            vy: 0.0,
        }
    }

    /// This body seen from the side whose direction is `dir` (`1` right, `-1` left).
    pub(crate) fn seen_from(self, dir: f64) -> [f64; 4] {
        [self.x * dir, self.y, self.vx * dir, self.vy]
    }

    pub(crate) fn finite(self) -> bool {
        [self.x, self.y, self.vx, self.vy]
            .iter()
            .all(|value| value.is_finite())
    }

    pub(crate) fn speed(self) -> f64 {
        (self.vx * self.vx + self.vy * self.vy).sqrt()
    }
}

/// A uniform draw in `[0, 1)`.
pub(crate) fn uniform(rng: &mut StdRng) -> f64 {
    use rand::RngExt;

    rng.random_range(0.0..1.0)
}

/// A uniform draw in `[low, high)`.
pub(crate) fn uniform_in(rng: &mut StdRng, low: f64, high: f64) -> f64 {
    low + (high - low) * uniform(rng)
}

/// A count reset field: a non-negative integral value, or `u32::MAX` (which every row's
/// validation refuses) for any other.
pub(crate) fn count(value: f64) -> u32 {
    if value.fract() == 0.0 && (0.0..f64::from(u32::MAX)).contains(&value) {
        value as u32
    } else {
        u32::MAX
    }
}

/// `segments + 1` points of an elliptical arc (radii in frame units per axis) counter-clockwise
/// from `start` over `sweep` radians, for scenes only.
pub(crate) fn arc_points(
    centre: (f32, f32),
    radius: (f32, f32),
    start: f32,
    sweep: f32,
    segments: usize,
) -> Vec<(f32, f32)> {
    let step = sweep / segments as f32;
    (0..=segments)
        .map(|index| {
            let angle = start + step * index as f32;
            (
                centre.0 + radius.0 * angle.cos(),
                centre.1 + radius.1 * angle.sin(),
            )
        })
        .collect()
}
