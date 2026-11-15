//! Private family-erasure owner of the native catalog (see the seam map in
//! [`super`]): the [`AnyNativeFamilyEnv`] and [`AnyNativeFamilyVectorEnv`]
//! handles that present both action families behind one surface. Consumers
//! that never choose an action themselves (text previews, live terminal views)
//! drive them with actions sampled from the wrapped family's own action space;
//! host adapters that do choose actions (the Python extension, the web demo)
//! hold the same handles and reach the typed family only where their action
//! conversion genuinely differs, stepping a scalar handle through
//! [`AnyNativeFamilyEnv::step_action`]. The typed `Env`/`VectorEnv` families
//! stay in the sibling `erased` owner; this module only forwards to them and
//! returns the observation-typed results, so a consumer written against it
//! works for every catalog row without matching on the action family.

use std::collections::BTreeMap;

use gymnasium_core::backend::{DType, TensorLike};
use gymnasium_core::space::{self, BoxSpace};
use gymnasium_core::{
    DynResetReturn, DynStepReturn, Env, EnvSpec, GymnasiumError, GymnasiumResult, Info, InfoValue,
    ParamSchema, RenderOutput, ResetOptions, ResetReturn, StepReturn, VectorAutoResetMode,
    VectorEnv, VectorInfo, VectorResetOptions, VectorResetReturn, VectorStepReturn,
    VectorWorkerStep,
};
use rand::rngs::StdRng;

use super::{
    AnyNativeContinuousEnv, AnyNativeContinuousVectorEnv, AnyNativeEnv, AnyNativeVectorEnv,
    NativeActionKind, NativeEnvCatalog, NativeEnvConfig, NativeVectorEnvConfig,
};
use crate::classic_control::Observation;

/// Scalar Rust-native environment of either action family, driven by actions
/// sampled from its own action space or chosen by the caller.
///
/// Observations, rewards, and render output are family-independent, so
/// consumers that only need to advance an environment (previews, live views)
/// hold this type instead of matching on [`NativeActionKind`]. Typed access
/// stays available through [`Self::as_discrete`]/[`Self::as_continuous`] or by
/// matching the variants.
#[derive(Debug)]
pub enum AnyNativeFamilyEnv {
    /// A discrete-action catalog environment.
    Discrete(AnyNativeEnv),
    /// A continuous-action catalog environment.
    Continuous(AnyNativeContinuousEnv),
}

impl AnyNativeFamilyEnv {
    /// Registration metadata for the wrapped environment.
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        match self {
            Self::Discrete(env) => env.spec(),
            Self::Continuous(env) => env.spec(),
        }
    }

    /// Canonical environment ID, independent of any alias used to construct it.
    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec().id()
    }

    /// Whether this handle wraps a discrete- or continuous-action environment.
    #[must_use]
    pub const fn action_kind(&self) -> NativeActionKind {
        match self {
            Self::Discrete(_) => NativeActionKind::Discrete,
            Self::Continuous(_) => NativeActionKind::Continuous,
        }
    }

    /// Typed discrete handle when this variant is discrete; otherwise `None`.
    #[must_use]
    pub const fn as_discrete(&self) -> Option<&AnyNativeEnv> {
        match self {
            Self::Discrete(env) => Some(env),
            Self::Continuous(_) => None,
        }
    }

    /// Typed continuous handle when this variant is continuous; otherwise `None`.
    #[must_use]
    pub const fn as_continuous(&self) -> Option<&AnyNativeContinuousEnv> {
        match self {
            Self::Continuous(env) => Some(env),
            Self::Discrete(_) => None,
        }
    }

    /// Exact single-observation shape declared by the observation space.
    #[must_use]
    pub fn observation_shape(&self) -> &[usize] {
        self.observation_space().shape()
    }

    /// The observation space, an `f32` box for every catalog row whatever its
    /// action family.
    #[must_use]
    pub fn observation_space(&self) -> &BoxSpace<f32> {
        match self {
            Self::Discrete(env) => Env::observation_space(env),
            Self::Continuous(env) => Env::observation_space(env),
        }
    }

    /// Reset the wrapped environment.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped environment's [`Env::reset`].
    pub fn reset(&mut self) -> GymnasiumResult<DynResetReturn<Observation>> {
        match self {
            Self::Discrete(env) => env.reset().map(dyn_reset),
            Self::Continuous(env) => env.reset().map(dyn_reset),
        }
    }

    /// Reset with explicit options (a seed, reset-time parameter writes, an
    /// initial state); see [`Env::reset_with`].
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped environment's [`Env::reset_with`].
    pub fn reset_with(
        &mut self,
        options: ResetOptions,
    ) -> GymnasiumResult<DynResetReturn<Observation>> {
        match self {
            Self::Discrete(env) => env.reset_with(options).map(dyn_reset),
            Self::Continuous(env) => env.reset_with(options).map(dyn_reset),
        }
    }

    /// Step with an action the caller chose, given as host values.
    ///
    /// The values are encoded through the wrapped family's own door
    /// ([`AnyNativeEnv::discrete_action`] or
    /// [`AnyNativeContinuousEnv::continuous_action_values`]) before stepping,
    /// so encoding, admission and their errors are exactly those of stepping
    /// the typed family directly. An action of the other family is a
    /// `TypeError` and steps nothing.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::TypeError`] if `action` belongs to the other action family.
    /// Otherwise propagates errors from [`AnyNativeEnv::discrete_action`] or
    /// [`AnyNativeContinuousEnv::continuous_action_values`] (a value count that does not match the
    /// action shape) and from the wrapped environment's [`Env::step`].
    pub fn step_action(
        &mut self,
        action: NativeFamilyAction,
    ) -> GymnasiumResult<DynStepReturn<Observation, f32>> {
        match (self, action) {
            (Self::Discrete(env), NativeFamilyAction::Discrete(action)) => {
                let action = env.discrete_action(action)?;
                env.step(action).map(dyn_step)
            }
            (Self::Continuous(env), NativeFamilyAction::Continuous(values)) => {
                let action = env.continuous_action_values(values)?;
                env.step(action).map(dyn_step)
            }
            (env, action) => Err(GymnasiumError::TypeError(format!(
                "{} takes {} actions, got a {} action",
                env.env_id(),
                env.action_kind().as_str(),
                action.action_kind().as_str()
            ))),
        }
    }

    /// Sample one action from the wrapped environment's action space with
    /// `rng` and step with it.
    ///
    /// Discrete spaces draw a uniform index and continuous boxes draw a
    /// uniform in-bounds vector, so a fixed seed replays the same action stream
    /// as sampling the typed family directly.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`space::SpaceSampleUniform::sample`] and from the wrapped environment's
    /// [`Env::step`].
    pub fn step_sampled(
        &mut self,
        rng: &mut StdRng,
    ) -> GymnasiumResult<DynStepReturn<Observation, f32>> {
        use gymnasium_core::space::SpaceSampleUniform;

        match self {
            Self::Discrete(env) => {
                let action = Env::action_space(env).sample(rng)?;
                env.step(action).map(dyn_step)
            }
            Self::Continuous(env) => {
                let action = Env::action_space(env).sample(rng)?;
                env.step(action).map(dyn_step)
            }
        }
    }

    /// Render one frame of the wrapped environment.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped environment's [`Env::render`].
    pub fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        match self {
            Self::Discrete(env) => env.render(),
            Self::Continuous(env) => env.render(),
        }
    }

    /// Render one frame and convert it to text; see [`AnyNativeEnv::render_text`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`AnyNativeEnv::render_text`] or
    /// [`AnyNativeContinuousEnv::render_text`].
    pub fn render_text(&mut self) -> GymnasiumResult<String> {
        match self {
            Self::Discrete(env) => env.render_text(),
            Self::Continuous(env) => env.render_text(),
        }
    }

    /// The parameter schema this environment publishes.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        match self {
            Self::Discrete(env) => env.params_schema(),
            Self::Continuous(env) => env.params_schema(),
        }
    }

    /// Every parameter of this environment, by canonical name.
    #[must_use]
    pub fn params_map(&self) -> BTreeMap<String, InfoValue> {
        match self {
            Self::Discrete(env) => env.params_map(),
            Self::Continuous(env) => env.params_map(),
        }
    }

    /// Write the named parameters, leaving the rest alone.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`AnyNativeEnv::set_params_map`] or
    /// [`AnyNativeContinuousEnv::set_params_map`].
    pub fn set_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.set_params_map(map),
            Self::Continuous(env) => env.set_params_map(map),
        }
    }

    /// Write parameters from the `name=value` text form a command line carries.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`AnyNativeEnv::set_params_text`] or
    /// [`AnyNativeContinuousEnv::set_params_text`].
    pub fn set_params_text(&mut self, text: &str) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.set_params_text(text),
            Self::Continuous(env) => env.set_params_text(text),
        }
    }

    /// Returns the natural render cadence of the wrapped environment, if it reports one.
    #[must_use]
    pub fn render_fps(&self) -> Option<u32> {
        match self {
            Self::Discrete(env) => env.render_fps(),
            Self::Continuous(env) => env.render_fps(),
        }
    }

    /// Close the wrapped environment.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped environment's [`Env::close`].
    pub fn close(&mut self) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.close(),
            Self::Continuous(env) => env.close(),
        }
    }
}

/// One action for an [`AnyNativeFamilyEnv`], in host values and tagged with
/// the action family it belongs to; see [`AnyNativeFamilyEnv::step_action`].
#[derive(Clone, Debug, PartialEq)]
pub enum NativeFamilyAction {
    /// An index into a discrete action space.
    Discrete(usize),
    /// The row-major values of one continuous action, in the declared shape.
    Continuous(Vec<f32>),
}

impl NativeFamilyAction {
    /// The action family this action belongs to.
    #[must_use]
    pub const fn action_kind(&self) -> NativeActionKind {
        match self {
            Self::Discrete(_) => NativeActionKind::Discrete,
            Self::Continuous(_) => NativeActionKind::Continuous,
        }
    }
}

/// Move a typed family's reset return into the family-independent shape.
fn dyn_reset<E>(reset: ResetReturn<E>) -> DynResetReturn<Observation>
where
    E: Env<TensorLike = Observation, InfoType = Info>,
{
    DynResetReturn {
        observation: reset.observation,
        info: reset.info,
    }
}

/// Move a typed family's step return into the family-independent shape.
fn dyn_step<E>(step: StepReturn<E>) -> DynStepReturn<Observation, f32>
where
    E: Env<TensorLike = Observation, RewardType = f32, InfoType = Info>,
{
    DynStepReturn {
        observation: step.observation,
        reward: step.reward,
        terminated: step.terminated,
        truncated: step.truncated,
        info: step.info,
    }
}

/// Vector over Rust-native environments of either action family, driven
/// by per-worker sampled actions or, through its typed variants, by batched
/// actions the caller chose. The vector counterpart of [`AnyNativeFamilyEnv`].
#[derive(Debug)]
pub enum AnyNativeFamilyVectorEnv {
    /// A discrete-action catalog vector.
    Discrete(AnyNativeVectorEnv),
    /// A continuous-action catalog vector.
    Continuous(AnyNativeContinuousVectorEnv),
}

/// Reset result of an [`AnyNativeFamilyVectorEnv`], keeping the typed family
/// return so no field is copied.
#[derive(Debug)]
pub enum NativeFamilyVectorReset {
    /// Reset return for a discrete-action family vector.
    Discrete(VectorResetReturn<AnyNativeVectorEnv>),
    /// Reset return for a continuous-action family vector.
    Continuous(VectorResetReturn<AnyNativeContinuousVectorEnv>),
}

/// Owned fields of a family-vector reset, in vector lane order.
#[derive(Debug, PartialEq)]
pub struct NativeFamilyVectorResetParts {
    /// Observations returned by reset.
    pub observations: Observation,
    /// Reset information for every vector lane.
    pub infos: VectorInfo,
    /// One flag per lane, marking which lanes were reset.
    pub reset_mask: Vec<bool>,
}

impl NativeFamilyVectorReset {
    /// Observations returned by reset, in vector lane order.
    #[must_use]
    pub const fn observations(&self) -> &Observation {
        match self {
            Self::Discrete(reset) => &reset.observations,
            Self::Continuous(reset) => &reset.observations,
        }
    }

    /// One flag per lane; `true` marks a lane reset by the vector operation.
    #[must_use]
    pub fn reset_mask(&self) -> &[bool] {
        match self {
            Self::Discrete(reset) => &reset.reset_mask,
            Self::Continuous(reset) => &reset.reset_mask,
        }
    }

    /// Move out the observations, infos and reset mask, for consumers that
    /// hand the fields on by value.
    #[must_use]
    pub fn into_parts(self) -> NativeFamilyVectorResetParts {
        match self {
            Self::Discrete(reset) => NativeFamilyVectorResetParts {
                observations: reset.observations,
                infos: reset.infos,
                reset_mask: reset.reset_mask,
            },
            Self::Continuous(reset) => NativeFamilyVectorResetParts {
                observations: reset.observations,
                infos: reset.infos,
                reset_mask: reset.reset_mask,
            },
        }
    }
}

/// Step result of an [`AnyNativeFamilyVectorEnv`], keeping the typed family
/// return so no field is copied.
#[derive(Debug)]
pub enum NativeFamilyVectorStep {
    /// Step return for a discrete-action family vector.
    Discrete(VectorStepReturn<AnyNativeVectorEnv>),
    /// Step return for a continuous-action family vector.
    Continuous(VectorStepReturn<AnyNativeContinuousVectorEnv>),
}

impl NativeFamilyVectorStep {
    /// Observations returned by the step, in vector lane order.
    #[must_use]
    pub const fn observations(&self) -> &Observation {
        match self {
            Self::Discrete(step) => &step.observations,
            Self::Continuous(step) => &step.observations,
        }
    }

    /// Rewards returned by the last step, in vector lane order.
    #[must_use]
    pub fn rewards(&self) -> &[f32] {
        match self {
            Self::Discrete(step) => &step.rewards,
            Self::Continuous(step) => &step.rewards,
        }
    }

    /// Whether each lane terminated on the last step.
    #[must_use]
    pub fn terminations(&self) -> &[bool] {
        match self {
            Self::Discrete(step) => &step.terminations,
            Self::Continuous(step) => &step.terminations,
        }
    }

    /// Whether each lane was truncated on the last step.
    #[must_use]
    pub fn truncations(&self) -> &[bool] {
        match self {
            Self::Discrete(step) => &step.truncations,
            Self::Continuous(step) => &step.truncations,
        }
    }

    /// Classify every worker after one whole-return validation pass; see
    /// [`VectorStepReturn::worker_steps`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`VectorStepReturn::worker_steps`].
    pub fn worker_steps(&self, expected: usize) -> GymnasiumResult<Vec<VectorWorkerStep>> {
        match self {
            Self::Discrete(step) => step.worker_steps(expected),
            Self::Continuous(step) => step.worker_steps(expected),
        }
    }
}

impl AnyNativeFamilyVectorEnv {
    /// Registration metadata for the wrapped vector environment.
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        match self {
            Self::Discrete(env) => env.spec(),
            Self::Continuous(env) => env.spec(),
        }
    }

    /// Canonical environment ID, independent of any alias used to construct it.
    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec().id()
    }

    /// Whether this vector wraps discrete- or continuous-action workers.
    #[must_use]
    pub const fn action_kind(&self) -> NativeActionKind {
        match self {
            Self::Discrete(_) => NativeActionKind::Discrete,
            Self::Continuous(_) => NativeActionKind::Continuous,
        }
    }

    /// Typed discrete vector when this variant is discrete; otherwise `None`.
    #[must_use]
    pub const fn as_discrete(&self) -> Option<&AnyNativeVectorEnv> {
        match self {
            Self::Discrete(env) => Some(env),
            Self::Continuous(_) => None,
        }
    }

    /// Typed continuous vector when this variant is continuous; otherwise `None`.
    #[must_use]
    pub const fn as_continuous(&self) -> Option<&AnyNativeContinuousVectorEnv> {
        match self {
            Self::Continuous(env) => Some(env),
            Self::Discrete(_) => None,
        }
    }

    /// Number of independent workers in the wrapped vector.
    #[must_use]
    pub fn num_envs(&self) -> usize {
        match self {
            Self::Discrete(env) => env.num_envs(),
            Self::Continuous(env) => env.num_envs(),
        }
    }

    /// Reset policy applied to workers after termination or truncation.
    #[must_use]
    pub fn auto_reset_mode(&self) -> VectorAutoResetMode {
        match self {
            Self::Discrete(env) => env.auto_reset_mode(),
            Self::Continuous(env) => env.auto_reset_mode(),
        }
    }

    /// Exact single-worker observation shape declared by the observation space.
    #[must_use]
    pub fn observation_shape(&self) -> &[usize] {
        self.observation_space().shape()
    }

    /// The single-worker observation space, an `f32` box for every catalog
    /// row whatever its action family.
    #[must_use]
    pub fn observation_space(&self) -> &BoxSpace<f32> {
        match self {
            Self::Discrete(env) => env.observation_space(),
            Self::Continuous(env) => env.observation_space(),
        }
    }

    /// Reset the wrapped vector with `options`.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped vector's [`VectorEnv::reset`].
    pub fn reset(
        &mut self,
        options: VectorResetOptions,
    ) -> GymnasiumResult<NativeFamilyVectorReset> {
        match self {
            Self::Discrete(env) => env.reset(options).map(NativeFamilyVectorReset::Discrete),
            Self::Continuous(env) => env.reset(options).map(NativeFamilyVectorReset::Continuous),
        }
    }

    /// Sample one action per worker, each from that worker's own `rngs` entry,
    /// batch them, and step the vector.
    ///
    /// `rngs` must yield exactly [`Self::num_envs`] generators; a mismatch is
    /// rejected before any sampling or stepping.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `rngs` does not yield exactly
    /// [`Self::num_envs`] generators. Otherwise propagates errors from
    /// [`space::SpaceSampleUniform::sample`], from batching the sampled actions with
    /// [`gymnasium_core::batch_tensors`], and from the wrapped vector's [`VectorEnv::step`].
    pub fn step_sampled_per_worker<'rng>(
        &mut self,
        rngs: impl IntoIterator<Item = &'rng mut StdRng>,
    ) -> GymnasiumResult<NativeFamilyVectorStep> {
        let num_envs = self.num_envs();
        let rngs = rngs.into_iter().collect::<Vec<_>>();
        if rngs.len() != num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "{} vector step expected one RNG per worker ({num_envs}), got {}",
                self.env_id(),
                rngs.len()
            )));
        }
        match self {
            Self::Discrete(env) => {
                let actions = sample_per_worker(env.action_space(), rngs)?;
                let actions = gymnasium_core::batch_tensors::<usize, _>(actions.iter())?;
                env.step(actions).map(NativeFamilyVectorStep::Discrete)
            }
            Self::Continuous(env) => {
                let actions = sample_per_worker(env.action_space(), rngs)?;
                let actions = gymnasium_core::batch_tensors::<f32, _>(actions.iter())?;
                env.step(actions).map(NativeFamilyVectorStep::Continuous)
            }
        }
    }

    /// Render one frame per worker.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped vector's [`VectorEnv::render`].
    pub fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        match self {
            Self::Discrete(env) => env.render(),
            Self::Continuous(env) => env.render(),
        }
    }

    /// Render one frame per worker and convert each to text; see
    /// [`AnyNativeVectorEnv::render_texts`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`AnyNativeVectorEnv::render_texts`] or
    /// [`AnyNativeContinuousVectorEnv::render_texts`].
    pub fn render_texts(&mut self) -> GymnasiumResult<Vec<String>> {
        match self {
            Self::Discrete(env) => env.render_texts(),
            Self::Continuous(env) => env.render_texts(),
        }
    }

    /// The parameter schema every lane of this vector environment publishes.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        match self {
            Self::Discrete(env) => env.params_schema(),
            Self::Continuous(env) => env.params_schema(),
        }
    }

    /// One lane's parameters, by canonical name.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `worker_index` is not below
    /// [`Self::num_envs`].
    pub fn worker_params_map(
        &self,
        worker_index: usize,
    ) -> GymnasiumResult<BTreeMap<String, InfoValue>> {
        match self {
            Self::Discrete(env) => env.worker_params_map(worker_index),
            Self::Continuous(env) => env.worker_params_map(worker_index),
        }
    }

    /// Retarget one lane, leaving every other lane's level untouched.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`AnyNativeVectorEnv::set_worker_params_map`] or
    /// [`AnyNativeContinuousVectorEnv::set_worker_params_map`].
    pub fn set_worker_params_map(
        &mut self,
        worker_index: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.set_worker_params_map(worker_index, map),
            Self::Continuous(env) => env.set_worker_params_map(worker_index, map),
        }
    }

    /// Give every lane the same parameters.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`AnyNativeVectorEnv::set_all_params_map`] or
    /// [`AnyNativeContinuousVectorEnv::set_all_params_map`].
    pub fn set_all_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.set_all_params_map(map),
            Self::Continuous(env) => env.set_all_params_map(map),
        }
    }

    /// Returns the natural render cadence of the wrapped workers, if available.
    ///
    /// The first worker is authoritative for these homogeneous catalog vectors;
    /// an empty vector has no native cadence.
    #[must_use]
    pub fn render_fps(&self) -> Option<u32> {
        match self {
            Self::Discrete(env) => env.render_fps(),
            Self::Continuous(env) => env.render_fps(),
        }
    }

    /// Close every worker of the wrapped vector.
    ///
    /// # Errors
    ///
    /// Propagates errors from the wrapped vector's [`VectorEnv::close`].
    pub fn close(&mut self) -> GymnasiumResult<()> {
        match self {
            Self::Discrete(env) => env.close(),
            Self::Continuous(env) => env.close(),
        }
    }
}

fn sample_per_worker<A, T, S>(space: &S, rngs: Vec<&mut StdRng>) -> GymnasiumResult<Vec<T>>
where
    A: DType,
    T: TensorLike<A>,
    S: space::SpaceSampleUniform<A, T>,
{
    use gymnasium_core::space::SpaceSampleUniform;

    rngs.into_iter()
        .map(|rng| SpaceSampleUniform::sample(space, rng))
        .collect()
}

impl NativeEnvCatalog {
    /// Construct a scalar environment of whichever action family the ID
    /// registers, for consumers that drive it with sampled actions.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedEnvironmentCapability`] if `cfg.env_id()` names a
    /// resident-only row, and [`GymnasiumError::ValueError`] if it is neither a registered ID nor
    /// an alias. Otherwise propagates errors from [`Self::make_discrete`] or
    /// [`Self::make_continuous`], whichever the row's action family selects.
    pub fn make_family(&self, cfg: NativeEnvConfig) -> GymnasiumResult<AnyNativeFamilyEnv> {
        match self.host_action_kind(cfg.env_id(), cfg.options())? {
            NativeActionKind::Discrete => self.make_discrete(cfg).map(AnyNativeFamilyEnv::Discrete),
            NativeActionKind::Continuous => self
                .make_continuous(cfg)
                .map(AnyNativeFamilyEnv::Continuous),
        }
    }

    /// Construct a vector of whichever action family the ID registers,
    /// for consumers that drive it with sampled actions.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedEnvironmentCapability`] if `cfg.env_id()` names a
    /// resident-only row, and [`GymnasiumError::ValueError`] if it is neither a registered ID nor
    /// an alias. Otherwise propagates errors from [`Self::make_discrete_vector`] or
    /// [`Self::make_continuous_vector`], whichever the row's action family selects.
    pub fn make_family_vector(
        &self,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<AnyNativeFamilyVectorEnv> {
        self.admit_vectorization(&cfg)?;
        match self.host_action_kind(cfg.env_id(), cfg.options())? {
            NativeActionKind::Discrete => self
                .make_discrete_vector(cfg)
                .map(AnyNativeFamilyVectorEnv::Discrete),
            NativeActionKind::Continuous => self
                .make_continuous_vector(cfg)
                .map(AnyNativeFamilyVectorEnv::Continuous),
        }
    }

    /// The family preflight both `make_family*` doors share: refuse a resident-only row with its
    /// truthful reason, then resolve which typed door the row's action family needs.
    fn host_action_kind(
        &self,
        env_id: &str,
        options: &BTreeMap<String, String>,
    ) -> GymnasiumResult<NativeActionKind> {
        self.reject_resident_only(env_id)?;
        Ok(self.descriptor_with_options(env_id, options)?.action_kind())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host action through the family door replays the typed family's own
    /// encode-and-step path, for every host row's every variant and both reset doors.
    #[test]
    fn step_action_and_reset_with_replay_the_typed_families() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let variants = catalog
            .ids()
            .into_iter()
            .flat_map(|id| catalog.variants(id).unwrap());
        for variant in variants {
            let id = variant.row_id();
            let cfg = || {
                NativeEnvConfig::new(variant.row_id())
                    .with_options(variant.options().clone())
                    .with_seed(3)
            };
            let mut family = catalog.make_family(cfg()).unwrap();
            let options = || ResetOptions::new().with_seed(11);
            let reset = family.reset_with(options()).unwrap().observation;
            let (action, typed_reset, typed_step) = match family.action_kind() {
                NativeActionKind::Discrete => {
                    let mut typed = catalog.make_discrete(cfg()).unwrap();
                    let reset = typed.reset_with(options()).unwrap().observation;
                    let step = typed.step(typed.discrete_action(1).unwrap()).unwrap();
                    (NativeFamilyAction::Discrete(1), reset, step.observation)
                }
                NativeActionKind::Continuous => {
                    let mut typed = catalog.make_continuous(cfg()).unwrap();
                    let len = Env::action_space(&typed).shape().iter().product::<usize>();
                    let values = vec![0.25; len];
                    let reset = typed.reset_with(options()).unwrap().observation;
                    let action = typed.continuous_action_values(values.clone()).unwrap();
                    let step = typed.step(action).unwrap();
                    (
                        NativeFamilyAction::Continuous(values),
                        reset,
                        step.observation,
                    )
                }
            };
            assert_eq!(family.observation_space().shape(), reset.shape(), "{id}");
            assert_eq!(
                reset.to_vec().unwrap(),
                typed_reset.to_vec().unwrap(),
                "{id}"
            );
            let step = family.step_action(action).unwrap();
            assert_eq!(
                step.observation.to_vec().unwrap(),
                typed_step.to_vec().unwrap(),
                "{id} host-action step diverged from the typed family"
            );
        }
    }

    #[test]
    fn step_action_refuses_the_other_family_without_stepping() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let mut env = catalog
            .make_family(
                NativeEnvConfig::new("rs/classic_control/cart_pole")
                    .with_option("action", "discrete")
                    .with_seed(3),
            )
            .unwrap();
        env.reset().unwrap();
        let Err(error) = env.step_action(NativeFamilyAction::Continuous(vec![0.0])) else {
            panic!("a continuous action must not step a discrete environment");
        };
        assert!(matches!(error, GymnasiumError::TypeError(_)), "{error:?}");
        assert!(
            error
                .to_string()
                .contains("takes discrete actions, got a continuous action"),
            "{error}"
        );

        let mut typed = catalog
            .make_discrete(
                NativeEnvConfig::new("rs/classic_control/cart_pole")
                    .with_option("action", "discrete")
                    .with_seed(3),
            )
            .unwrap();
        typed.reset().unwrap();
        let expected = typed.step(typed.discrete_action(0).unwrap()).unwrap();
        let step = env.step_action(NativeFamilyAction::Discrete(0)).unwrap();
        assert_eq!(
            step.observation.to_vec().unwrap(),
            expected.observation.to_vec().unwrap()
        );
    }

    #[test]
    fn vector_reset_parts_match_the_accessors() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let mut vector = catalog
            .make_family_vector(
                NativeVectorEnvConfig::new("rs/classic_control/pendulum", 2).with_seed(3),
            )
            .unwrap();
        assert_eq!(
            vector.observation_space().shape(),
            vector.observation_shape()
        );
        let reset = vector.reset(VectorResetOptions::new()).unwrap();
        let observations = reset.observations().to_vec().unwrap();
        let mask = reset.reset_mask().to_vec();
        let parts = reset.into_parts();
        assert_eq!(parts.observations.to_vec().unwrap(), observations);
        assert_eq!(parts.reset_mask, mask);
    }
}
