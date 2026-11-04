//! The environment layer shared by every articulated-body task (the Gymnasium MuJoCo rows and the
//! DeepMind Control Suite rows on Rapier, planar and spatial, and on the analytic chain solver):
//! one generic [`LocomotionEnv`]
//! over a [`LocomotionTask`] that supplies its [`Mechanism`] (the model and its simulation), reset
//! distribution, observation, reward, termination and view.
//!
//! The trait is public so it can bound the public environment type, but it lives in a private
//! module: callers name the concrete task environments (`HalfCheetahEnv`, ...), never implement
//! or call the trait.

use std::fmt::Debug;
use std::marker::PhantomData;
use std::time::Duration;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    Env, EnvConfig, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, ParameterizedEnv,
    Registry, RenderMode, RenderOutput, ResetOptions, ResetReturn, Scene, StepReturn,
};
use rand::rngs::StdRng;

use crate::classic_control::contract;
use crate::classic_control::{self, ClassicConfig, ContinuousAction, Observation, RenderSize};

/// Largest magnitude any published generalized coordinate or rate may take in a reset state.
const STATE_MAGNITUDE_MAX: f64 = 1.0e3;
/// Slack beyond a joint's range that a reset state may take. Rapier's joint limits are soft, so
/// a live state under full actuation can sit slightly past a range (Ant's hips by about 0.1 rad)
/// and must stay re-pinnable.
const RANGE_SLACK: f64 = 0.25;

/// An `f64` or `bool` parameter field, transported as `f64` (`bool` as exactly `0` or `1`).
pub(crate) trait ParamScalar: Copy {
    fn to_param(self) -> f64;
    fn from_param(value: f64) -> Self;
}

impl ParamScalar for f64 {
    fn to_param(self) -> f64 {
        self
    }
    fn from_param(value: f64) -> Self {
        value
    }
}

impl ParamScalar for bool {
    fn to_param(self) -> f64 {
        f64::from(u8::from(self))
    }
    fn from_param(value: f64) -> Self {
        value != 0.0
    }
}

/// A field default as its `f64` transport, in a `const` context.
macro_rules! param_default {
    (f64, $value:expr) => {
        $value
    };
    (bool, $value:expr) => {
        if $value { 1.0 } else { 0.0 }
    };
}
pub(crate) use param_default;

/// Declare a task's parameter struct and its schema from one table: each field's type (`f64` or
/// `bool`), kind, default, hard domain, default sampling range, mutability and doc.
macro_rules! task_params {
    (
        $(#[$meta:meta])*
        $name:ident {
            $(
                $(#[$fmeta:meta])*
                $field:ident: $ty:ident = ($kind:ident, $default:expr, ($lo:expr, $hi:expr), ($dlo:expr, $dhi:expr), $mutability:ident, $doc:literal)
            ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $name {
            $( $(#[$fmeta])* pub $field: $ty, )+
        }

        impl $name {
            const FIELDS: &'static [gymnasium_core::ParamField] = &[
                $(
                    gymnasium_core::ParamField::new(
                        stringify!($field),
                        gymnasium_core::ParamKind::$kind,
                        $crate::physics::locomotion::param_default!($ty, $default),
                        ($lo, $hi),
                    )
                    .with_mutability(gymnasium_core::ParamMutability::$mutability)
                    .with_default_range($dlo, $dhi)
                    .with_doc($doc),
                )+
            ];
        }

        impl Default for $name {
            fn default() -> Self {
                Self { $( $field: $default, )+ }
            }
        }

        impl gymnasium_core::EnvParams for $name {
            fn schema() -> gymnasium_core::ParamSchema {
                gymnasium_core::ParamSchema::new(Self::FIELDS)
            }

            fn defaults() -> Self {
                Self::default()
            }

            fn to_values(&self) -> Vec<f64> {
                vec![$( $crate::physics::locomotion::ParamScalar::to_param(self.$field) ),+]
            }

            fn from_values(values: &[f64]) -> gymnasium_core::GymnasiumResult<Self> {
                if values.len() != Self::FIELDS.len() {
                    return Err(gymnasium_core::GymnasiumError::ValueError(format!(
                        "{} needs exactly {} parameter values, got {}",
                        stringify!($name),
                        Self::FIELDS.len(),
                        values.len()
                    )));
                }
                let mut values = values.iter().copied();
                Ok(Self {
                    $( $field: <$ty as $crate::physics::locomotion::ParamScalar>::from_param(
                        values.next().unwrap_or_default(),
                    ), )+
                })
            }
        }
    };
}
pub(crate) use task_params;

/// Declare a task's reset state: `qpos` and `qvel` arrays in MuJoCo order, with field names
/// for reset options (`<qpos name>` then `<qpos name>_vel`, or explicit rate names when the
/// counts differ, as for a free joint's quaternion).
macro_rules! task_state {
    ($(#[$meta:meta])* $name:ident, $nq:literal, [$($q:literal),+ $(,)?]) => {
        $crate::physics::locomotion::task_state!(
            $(#[$meta])* $name, $nq, [$($q),+], $nq, [$(concat!($q, "_vel")),+]
        );
    };
    (
        $(#[$meta:meta])* $name:ident,
        $nq:literal, [$($q:expr),+ $(,)?],
        $nv:literal, [$($v:expr),+ $(,)?]
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $name {
            /// Generalized coordinates, in MuJoCo order and convention.
            pub qpos: [f64; $nq],
            /// Generalized rates.
            pub qvel: [f64; $nv],
        }

        impl $name {
            /// Store a state without validating it; the environment validates it on admission.
            #[must_use]
            pub const fn new(qpos: [f64; $nq], qvel: [f64; $nv]) -> Self {
                Self { qpos, qvel }
            }
        }

        impl $crate::physics::locomotion::TaskState for $name {
            const FIELD_NAMES: &'static [&'static str] = &[$($q,)+ $($v,)+];

            fn from_slices(qpos: &[f64], qvel: &[f64]) -> Option<Self> {
                Some(Self {
                    qpos: qpos.try_into().ok()?,
                    qvel: qvel.try_into().ok()?,
                })
            }

            fn qpos(&self) -> &[f64] {
                &self.qpos
            }

            fn qvel(&self) -> &[f64] {
                &self.qvel
            }
        }
    };
}
pub(crate) use task_state;

/// An articulated model and its live simulation, planar or spatial.
pub trait Mechanism: Debug + Send + Sync + 'static {
    type Sim: Debug + Send + Sync;

    /// Number of generalized coordinates.
    fn nq(&self) -> usize;
    /// Number of generalized rates.
    fn nv(&self) -> usize;
    /// Number of actuators.
    fn nu(&self) -> usize;
    /// Each limited coordinate's `qpos` index and MuJoCo-convention range.
    fn ranges(&self) -> Vec<(usize, (f64, f64))>;
    /// Build the simulation at `qpos`, `qvel` with fixed substep `substep_dt`.
    fn build(&self, qpos: &[f64], qvel: &[f64], substep_dt: f64) -> Self::Sim;
    /// Advance `substeps` substeps under actuator controls `ctrl`.
    fn step(&self, sim: &mut Self::Sim, ctrl: &[f64], substeps: usize);
    fn qpos(&self, sim: &Self::Sim) -> Vec<f64>;
    fn qvel(&self, sim: &Self::Sim) -> Vec<f64>;
    /// The whole model's center of mass `[x, y, z]` (`y` is zero for planar models).
    fn center_of_mass(&self, sim: &Self::Sim) -> [f64; 3];
    /// A one-line pose summary for the text frame.
    fn describe(&self, qpos: &[f64]) -> String;
    /// One `#` (touching the ground) or `.` per link, for the text frame.
    fn contact_strip(&self, sim: &Self::Sim) -> String;
    /// The scene of the pose `qpos` under a camera tracking the root, vertical extent `view` and
    /// frame `aspect`.
    fn scene(&self, qpos: &[f64], view: (f64, f64), aspect: f32) -> Scene;
}

/// A task's reset state as generalized coordinates and rates.
pub trait TaskState: Copy + PartialEq + Debug + Send + Sync + 'static {
    /// Reset-option field names: every `qpos` name, then every `qvel` name.
    const FIELD_NAMES: &'static [&'static str];
    fn from_slices(qpos: &[f64], qvel: &[f64]) -> Option<Self>;
    fn qpos(&self) -> &[f64];
    fn qvel(&self) -> &[f64];
}

/// What one transition produced, as the task scores it.
#[derive(Debug)]
pub struct Transition {
    pub reward: f64,
    pub terminated: bool,
    pub info: Info,
}

/// The pre-step quantities a task's reward may compare against.
#[derive(Clone, Debug)]
pub struct Before {
    pub qpos: Vec<f64>,
    pub center_of_mass: [f64; 3],
}

/// One task: mechanism, timing, reset distribution, observation, reward and view.
pub trait LocomotionTask: Debug + Send + Sync + 'static {
    type Params: EnvParams + Copy + PartialEq + Debug + Default + Send + Sync;
    type State: TaskState;
    type Mechanism: Mechanism;

    const ID: &'static str;
    const NAME: &'static str;
    const MAX_EPISODE_STEPS: u64;
    /// Physics substeps per decision.
    const FRAME_SKIP: usize;
    const SUBSTEP_DT: f64;
    /// Nominal serial cost of one world-step in nanoseconds (sizes the threaded vector step).
    const LANE_STEP_NS: u64;
    const RENDER_SIZE: (usize, usize);
    const REWARD_RANGE: (Option<f64>, Option<f64>);
    /// Vertical extent `(bottom, top)` of the tracking camera, in world meters.
    const VIEW: (f64, f64);
    /// Every action element's bound: the action space is `[-ACTION_BOUND, ACTION_BOUND]^nu`.
    const ACTION_BOUND: f32 = 1.0;

    fn model(params: &Self::Params) -> Self::Mechanism;

    /// Draw a reset state.
    fn sample(params: &Self::Params, model: &Self::Mechanism, rng: &mut StdRng) -> Self::State;

    /// Zero-control substeps run after building a sampled state, before the first observation
    /// (DeepMind Control lets its randomized poses settle).
    fn settle_substeps() -> usize {
        0
    }

    /// Task-specific admission rules beyond finiteness, magnitude and joint ranges.
    fn validate_state(_params: &Self::Params, _state: &Self::State) -> GymnasiumResult<()> {
        Ok(())
    }

    fn observation(
        params: &Self::Params,
        model: &Self::Mechanism,
        sim: &<Self::Mechanism as Mechanism>::Sim,
    ) -> Vec<f64>;

    fn observation_bounds(params: &Self::Params, model: &Self::Mechanism) -> Vec<(f32, f32)>;

    /// Score a step. `ctrl` is the action as given, before the actuators clip it to the action
    /// space.
    fn transition(
        params: &Self::Params,
        model: &Self::Mechanism,
        before: &Before,
        sim: &<Self::Mechanism as Mechanism>::Sim,
        ctrl: &[f64],
    ) -> Transition;

    /// The `qpos` an observation encodes (`rootx` may be any value: the camera tracks it), or
    /// `None` when the observation is malformed for this task.
    fn qpos_from_observation(
        params: &Self::Params,
        model: &Self::Mechanism,
        obs: &[f32],
    ) -> Option<Vec<f64>>;
}

/// Seed, rendering, initial-state and parameter choices for a [`LocomotionEnv`].
#[derive(Clone, Debug)]
pub struct LocomotionConfig<T: LocomotionTask> {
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

impl<T: LocomotionTask> Default for LocomotionConfig<T> {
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

impl<T: LocomotionTask> LocomotionConfig<T> {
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

    /// Pin every reset to this exact initial state instead of drawing one; validated when the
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

impl<T: LocomotionTask> EnvConfig for LocomotionConfig<T> {
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}

impl<T: LocomotionTask> ClassicConfig for LocomotionConfig<T> {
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

/// A decoded, validated reset request: parameters, pinned state, one-shot seed and tag.
type ResetCandidate<T> = (
    <T as LocomotionTask>::Params,
    Option<<T as LocomotionTask>::State>,
    Option<u64>,
    Option<String>,
);

#[derive(Debug)]
struct Episode<T: LocomotionTask> {
    sim: <T::Mechanism as Mechanism>::Sim,
    state: T::State,
}

/// A planar Rapier task environment; see the task's own type alias for its contract.
#[derive(Debug)]
pub struct LocomotionEnv<T: LocomotionTask> {
    cfg: LocomotionConfig<T>,
    model: T::Mechanism,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    episode: Option<Episode<T>>,
}

impl<T: LocomotionTask> LocomotionEnv<T> {
    /// Nominal serial cost of one world-step in nanoseconds, which sizes the catalog vector's
    /// threaded step (`crate::threading`) and nothing else.
    pub(crate) const LANE_STEP_NS: u64 = T::LANE_STEP_NS;

    /// The current state (generalized coordinates and rates), or `None` before the first reset.
    #[must_use]
    pub fn state(&self) -> Option<T::State> {
        self.episode.as_ref().map(|episode| episode.state)
    }

    /// Number of actuators, the action length.
    #[must_use]
    pub fn action_dim(&self) -> usize {
        self.model.nu()
    }

    /// Build an action tensor from per-actuator controls (values are clipped to the action bound
    /// by the step, and non-finite values refused there).
    ///
    /// # Errors
    ///
    /// Propagates [`TensorLike::from_shape_vec`] errors; a one-dimensional shape of the values'
    /// length always succeeds.
    pub fn action(values: &[f32]) -> GymnasiumResult<ContinuousAction> {
        TensorLike::from_shape_vec(&[values.len()], values.to_vec())
    }

    /// The registration spec: canonical ID, episode limit and declared metadata.
    ///
    /// # Errors
    ///
    /// Propagates the [`EnvSpec`] builders' validation errors; the task's constant metadata
    /// satisfies them.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(T::ID, std::any::type_name::<Self>())?
            .with_max_episode_steps(T::MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_secs_f64(Self::dt()))?
            .with_reward_range(T::REWARD_RANGE.0, T::REWARD_RANGE.1)
            .map(classic_control::finish_spec)
    }

    /// Register this environment in `registry` under [`Self::spec`].
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
    pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
        registry.register::<Self>(Self::spec()?)
    }

    /// Seconds per decision.
    #[must_use]
    pub fn dt() -> f64 {
        T::FRAME_SKIP as f64 * T::SUBSTEP_DT
    }

    /// Stateless scene adapter for consumers that hold only an observation and parameters.
    #[must_use]
    pub fn scene_from_observation(obs: &[f32], params: Option<&[f64]>) -> Option<Scene> {
        if obs.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let params = match params {
            Some(values) => T::Params::from_values_checked(values).ok()?,
            None => T::Params::default(),
        };
        let model = T::model(&params);
        let observation_space = observation_space(T::observation_bounds(&params, &model)).ok()?;
        let tensor: Observation = TensorLike::from_shape_vec(&[obs.len()], obs.to_vec()).ok()?;
        if gymnasium_core::Space::check(&observation_space, &tensor)
            .issue()
            .is_some()
        {
            return None;
        }
        let qpos = T::qpos_from_observation(&params, &model, obs)?;
        Some(draw::<T>(&model, &qpos))
    }

    fn validate_state(
        params: &T::Params,
        model: &T::Mechanism,
        state: &T::State,
    ) -> GymnasiumResult<()> {
        for (name, value) in T::State::FIELD_NAMES
            .iter()
            .zip(state.qpos().iter().chain(state.qvel()))
        {
            if !value.is_finite() || value.abs() > STATE_MAGNITUDE_MAX {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "{} initial_state {name} must be finite with magnitude at most \
                     {STATE_MAGNITUDE_MAX}, got {value}",
                    T::NAME
                )));
            }
        }
        for (coordinate, (low, high)) in model.ranges() {
            {
                let value = state.qpos()[coordinate];
                if value < low - RANGE_SLACK || value > high + RANGE_SLACK {
                    return Err(GymnasiumError::InvalidConfigError(format!(
                        "{} initial_state {} must be within its joint range [{low}, {high}] \
                         (with {RANGE_SLACK} rad slack), got {value}",
                        T::NAME,
                        T::State::FIELD_NAMES[coordinate],
                    )));
                }
            }
        }
        T::validate_state(params, state)
    }

    fn decode_state(values: &[f64], model: &T::Mechanism) -> GymnasiumResult<T::State> {
        let nq = model.nq();
        if values.len() != nq + model.nv() {
            return Err(GymnasiumError::ValueError(format!(
                "{} initial_state needs exactly {} values [{}], got {}",
                T::NAME,
                nq + model.nv(),
                T::State::FIELD_NAMES.join(", "),
                values.len()
            )));
        }
        T::State::from_slices(&values[..nq], &values[nq..]).ok_or_else(|| {
            GymnasiumError::ValueError(format!("{} initial_state has the wrong layout", T::NAME))
        })
    }

    /// Decode and validate a whole reset request before anything is reseeded or published.
    fn reset_candidate(&self, options: &ResetOptions) -> GymnasiumResult<ResetCandidate<T>> {
        let request = options.native_scalar_reset()?;
        let mut params = self.cfg.params;
        if let Some(map) = request.params {
            params.apply_map(map, true)?;
        }
        params.validate()?;
        <T::Params as EnvParams>::schema().check_values(&params.to_values())?;
        let model = T::model(&params);
        let requested = request
            .initial_state
            .as_deref()
            .map(|values| Self::decode_state(values, &model))
            .transpose()?;
        let state = requested.or(self.cfg.initial_state);
        if let Some(state) = &state {
            Self::validate_state(&params, &model, state)?;
        }
        Ok((params, state, request.seed, request.tag.map(str::to_owned)))
    }

    fn install(
        &mut self,
        params: T::Params,
        pinned: Option<T::State>,
        seed: Option<u64>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let mut seeded = seed.map(|seed| classic_control::seeded_rng(Some(seed)));
        let model = T::model(&params);
        let (state, settle) = if let Some(state) = pinned {
            (state, 0)
        } else {
            let rng = seeded.as_mut().unwrap_or(&mut self.rng);
            (T::sample(&params, &model, rng), T::settle_substeps())
        };
        let mut sim = model.build(state.qpos(), state.qvel(), T::SUBSTEP_DT);
        if settle > 0 {
            model.step(&mut sim, &vec![0.0; model.nu()], settle);
        }
        let state = read_state::<T>(&model, &sim)?;
        let observation = classic_control::observation(T::observation(&params, &model, &sim))?;
        if let Some(rng) = seeded {
            self.rng = rng;
        }
        self.cfg.params = params;
        self.model = model;
        self.episode = Some(Episode { sim, state });
        Ok(ResetReturn {
            observation,
            info: contract::reset_info(&params, tag),
        })
    }

    fn render_text(&self) -> String {
        match &self.episode {
            Some(episode) => format!(
                "{} {}\n{}",
                T::NAME,
                self.model.describe(episode.state.qpos()),
                self.model.contact_strip(&episode.sim)
            ),
            None => format!("{} <needs reset>", T::NAME),
        }
    }
}

/// A box over `bounds`, with identical bounds when every element shares one pair (the catalog
/// publishes the same layout).
fn observation_space(bounds: Vec<(f32, f32)>) -> GymnasiumResult<BoxSpace<f32>> {
    match bounds.first() {
        Some(&(low, high)) if bounds.iter().all(|&pair| pair == (low, high)) => {
            BoxSpace::new_identical_bounds(vec![bounds.len()], low, high)
        }
        _ => BoxSpace::new_independent_bounds(vec![bounds.len()], bounds),
    }
}

/// The published state of a live simulation, refusing non-finite or beyond-`f32` values.
fn read_state<T: LocomotionTask>(
    model: &T::Mechanism,
    sim: &<T::Mechanism as Mechanism>::Sim,
) -> GymnasiumResult<T::State> {
    let qpos = model.qpos(sim);
    let qvel = model.qvel(sim);
    if qpos
        .iter()
        .chain(&qvel)
        .any(|value| !(*value as f32).is_finite())
    {
        return Err(GymnasiumError::EnvLifecycleError(format!(
            "{} physics produced a non-finite state",
            T::NAME
        )));
    }
    T::State::from_slices(&qpos, &qvel).ok_or_else(|| {
        GymnasiumError::EnvLifecycleError(format!("{} state has the wrong layout", T::NAME))
    })
}

impl<T: LocomotionTask> Env for LocomotionEnv<T> {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = LocomotionConfig<T>;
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

    fn new(cfg: Self::Config) -> GymnasiumResult<Self> {
        <T::Params as EnvParams>::schema().check_values(&cfg.params.to_values())?;
        cfg.params.validate()?;
        let model = T::model(&cfg.params);
        if let Some(state) = &cfg.initial_state {
            Self::validate_state(&cfg.params, &model, state)?;
        }
        let bounds = T::observation_bounds(&cfg.params, &model);
        Ok(Self {
            rng: classic_control::seeded_rng(cfg.seed),
            action_space: BoxSpace::new_identical_bounds(
                vec![model.nu()],
                -T::ACTION_BOUND,
                T::ACTION_BOUND,
            )?,
            observation_space: observation_space(bounds)?,
            model,
            cfg,
            episode: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let nu = self.model.nu();
        if action.shape() != [nu] {
            return Err(GymnasiumError::ValueError(format!(
                "{} action must have shape [{nu}], got {:?}",
                T::NAME,
                action.shape()
            )));
        }
        if action.as_slice_memory_order().is_none() {
            return Err(GymnasiumError::ValueError(format!(
                "{} action must be contiguous",
                T::NAME
            )));
        }
        // Index logically: a reversed view is contiguous, but its memory order is reversed.
        // The rewards price the action as given (Gymnasium's `data.ctrl`, DeepMind Control's
        // `physics.control()`); the actuators see it clipped to the action space, as MuJoCo's
        // `ctrlrange` clamps it.
        let (mut ctrl, mut applied) = (Vec::with_capacity(nu), Vec::with_capacity(nu));
        for index in 0..nu {
            let value = action[[index].as_slice()];
            if !value.is_finite() {
                return Err(GymnasiumError::ValueError(format!(
                    "{} action must be finite, got {value} at dimension {index}",
                    T::NAME
                )));
            }
            ctrl.push(f64::from(value));
            applied.push(f64::from(value.clamp(-T::ACTION_BOUND, T::ACTION_BOUND)));
        }
        let Some(episode) = self.episode.as_mut() else {
            return Err(classic_control::step_before_reset(T::NAME));
        };
        let before = Before {
            qpos: episode.state.qpos().to_vec(),
            center_of_mass: self.model.center_of_mass(&episode.sim),
        };
        self.model.step(&mut episode.sim, &applied, T::FRAME_SKIP);
        let state = read_state::<T>(&self.model, &episode.sim)?;
        episode.state = state;
        let transition = T::transition(&self.cfg.params, &self.model, &before, &episode.sim, &ctrl);
        let observation = classic_control::observation(T::observation(
            &self.cfg.params,
            &self.model,
            &episode.sim,
        ))?;
        Ok(StepReturn {
            observation,
            reward: transition.reward as f32,
            terminated: transition.terminated,
            truncated: false,
            info: transition.info,
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.install(self.cfg.params, self.cfg.initial_state, None, None)
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        self.reset_candidate(options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (params, state, seed, tag) = self.reset_candidate(&options)?;
        self.install(params, state, seed, tag.as_deref())
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        classic_control::render_frame(
            &self.cfg.render_mode,
            T::NAME,
            RenderSize::Fixed {
                width: T::RENDER_SIZE.0,
                height: T::RENDER_SIZE.1,
            },
            || self.render_text(),
            || {
                let episode = self
                    .episode
                    .as_ref()
                    .ok_or_else(|| classic_control::scene_before_reset(T::NAME))?;
                // Draw what the published observation encodes, so `render()` and the stateless
                // replay of that observation are the same scene by construction.
                let obs: Vec<f32> = T::observation(&self.cfg.params, &self.model, &episode.sim)
                    .into_iter()
                    .map(|value| value as f32)
                    .collect();
                let qpos = T::qpos_from_observation(&self.cfg.params, &self.model, &obs)
                    .ok_or_else(|| {
                        GymnasiumError::EnvLifecycleError(format!(
                            "{} observation does not encode a drawable pose",
                            T::NAME
                        ))
                    })?;
                Ok(draw::<T>(&self.model, &qpos))
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some((1.0 / Self::dt()).round() as u32)
    }
}

impl<T: LocomotionTask> ParameterizedEnv for LocomotionEnv<T> {
    type Params = T::Params;

    fn params(&self) -> &Self::Params {
        &self.cfg.params
    }

    fn validate_params(&self, params: &Self::Params) -> GymnasiumResult<()> {
        contract::validate_write(self.params(), params)?;
        if let Some(state) = &self.cfg.initial_state {
            Self::validate_state(params, &T::model(params), state)?;
        }
        Ok(())
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        self.validate_params(params)?;
        let model = T::model(params);
        if let Some(values) = initial_state {
            Self::validate_state(params, &model, &Self::decode_state(values, &model)?)?;
        }
        Ok(())
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.cfg.params = params;
        Ok(())
    }
}

/// The task's scene of `qpos`, at the task's view and render aspect.
fn draw<T: LocomotionTask>(model: &T::Mechanism, qpos: &[f64]) -> Scene {
    let aspect = T::RENDER_SIZE.0 as f32 / T::RENDER_SIZE.1 as f32;
    model.scene(qpos, T::VIEW, aspect)
}

/// Box-Muller standard normal draw (two uniform draws) with `libm` transcendentals, for
/// Gymnasium's Gaussian reset noise.
pub(crate) fn standard_normal(rng: &mut StdRng) -> f64 {
    use rand::RngExt;

    let u1: f64 = rng.random_range(f64::MIN_POSITIVE..1.0);
    let u2: f64 = rng.random::<f64>();
    libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(2.0 * std::f64::consts::PI * u2)
}

/// One uniform draw from `[-scale, scale)`, or zero (and no draw) when `scale` is zero.
pub(crate) fn uniform_noise(rng: &mut StdRng, scale: f64) -> f64 {
    use rand::RngExt;

    if scale > 0.0 {
        rng.random_range(-scale..scale)
    } else {
        0.0
    }
}

pub(crate) use super::planar::{randomized_joints, randomized_limited_joints};
