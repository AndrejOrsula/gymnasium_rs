use rand::{rngs::StdRng, SeedableRng};
use std::collections::BTreeMap;

use num_traits::Zero;

use super::{CheckOptions, CheckReport, Env, EnvCheckMode, RenderOutput, ResetOptions};
use crate::{
    backend::{DType, TensorLike},
    space::{SpaceCheck, SpaceCheckIssue, SpaceSampleUniform},
    GymnasiumError, Info, InfoValue, Result, Space,
};

/// Autoreset behavior for vectorized environments.
///
/// The variants intentionally mirror Gymnasium's current vector autoreset modes while keeping the
/// Rust API explicit about whether final observations are returned directly or carried separately.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VectorAutoResetMode {
    /// Reset a completed worker on the next call to [`VectorEnv::step`].
    #[default]
    NextStep,
    /// Reset a completed worker during the same [`VectorEnv::step`] call and return the reset
    /// observation while preserving the final observation in [`VectorStepReturn::final_observations`].
    SameStep,
    /// Never reset automatically. Completed workers must be reset through a reset mask.
    Disabled,
}

impl VectorAutoResetMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NextStep => "next_step",
            Self::SameStep => "same_step",
            Self::Disabled => "disabled",
        }
    }
}

/// Reset options for [`VectorEnv::reset`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VectorResetOptions {
    reset_mask: Option<Vec<bool>>,
    worker_options: Option<Vec<ResetOptions>>,
}

impl VectorResetOptions {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            reset_mask: None,
            worker_options: None,
        }
    }

    #[must_use]
    pub fn with_reset_mask(mut self, mask: impl Into<Vec<bool>>) -> Self {
        self.reset_mask = Some(mask.into());
        self
    }

    #[must_use]
    pub fn reset_mask(&self) -> Option<&[bool]> {
        self.reset_mask.as_deref()
    }

    /// Set one [`ResetOptions`] value per vector worker.
    ///
    /// The vector length is validated by [`Self::resolve`]. Options for a
    /// worker excluded by `reset_mask` must be empty.
    #[must_use]
    pub fn with_worker_options(mut self, options: impl Into<Vec<ResetOptions>>) -> Self {
        self.worker_options = Some(options.into());
        self
    }

    /// Set optional one-shot reset seeds for every vector worker.
    #[must_use]
    pub fn with_worker_seeds(mut self, seeds: impl Into<Vec<Option<u64>>>) -> Self {
        self.worker_options = Some(
            seeds
                .into()
                .into_iter()
                .map(|seed| {
                    seed.map_or_else(ResetOptions::new, |seed| {
                        ResetOptions::new().with_seed(seed)
                    })
                })
                .collect(),
        );
        self
    }

    #[must_use]
    pub fn worker_options(&self) -> Option<&[ResetOptions]> {
        self.worker_options.as_deref()
    }

    /// Validate worker counts, mask semantics, and inactive-worker options.
    pub fn resolve(self, num_envs: usize) -> Result<VectorResetPlan> {
        let reset_mask = normalize_reset_mask(num_envs, self.reset_mask.as_deref())?;
        let worker_options = match self.worker_options {
            Some(worker_options) => {
                if worker_options.len() != num_envs {
                    return Err(GymnasiumError::ValueError(format!(
                        "Vector worker reset options must have length {num_envs}, got {}",
                        worker_options.len()
                    )));
                }
                worker_options
            }
            None => vec![ResetOptions::new(); num_envs],
        };

        for (worker_index, (should_reset, options)) in reset_mask
            .iter()
            .copied()
            .zip(worker_options.iter())
            .enumerate()
        {
            if !should_reset && !options.is_empty() {
                return Err(vector_worker_error(
                    "reset option validation",
                    worker_index,
                    GymnasiumError::ValueError(
                        "non-empty reset options were supplied for a worker excluded by reset_mask"
                            .to_string(),
                    ),
                ));
            }
        }

        Ok(VectorResetPlan {
            reset_mask,
            worker_options,
        })
    }
}

/// Validated reset mask and one reset option value per vector worker.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorResetPlan {
    reset_mask: Vec<bool>,
    worker_options: Vec<ResetOptions>,
}

impl VectorResetPlan {
    #[must_use]
    pub fn reset_mask(&self) -> &[bool] {
        &self.reset_mask
    }

    #[must_use]
    pub fn worker_options(&self) -> &[ResetOptions] {
        &self.worker_options
    }

    /// Reject non-empty worker options for a vector implementation that does
    /// not support per-worker seed or info reset controls.
    pub fn require_empty_worker_options(&self) -> Result<()> {
        for (worker_index, options) in self.worker_options.iter().enumerate() {
            if !options.is_empty() {
                return Err(vector_worker_error(
                    "reset",
                    worker_index,
                    GymnasiumError::UnsupportedResetOptions {
                        seed_requested: options.seed().is_some(),
                        info_keys: options.info().keys().cloned().collect(),
                    },
                ));
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn into_parts(self) -> (Vec<bool>, Vec<ResetOptions>) {
        (self.reset_mask, self.worker_options)
    }
}

/// Dict-of-arrays representation for vector environment info.
///
/// Each key maps to one value slot per worker. `None` means that worker did not provide that key.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorInfo {
    num_envs: usize,
    values: BTreeMap<String, Vec<Option<InfoValue>>>,
}

impl VectorInfo {
    #[must_use]
    pub fn new(num_envs: usize) -> Self {
        Self {
            num_envs,
            values: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn from_infos(infos: impl IntoIterator<Item = Info>) -> Self {
        let infos = infos.into_iter().collect::<Vec<_>>();
        let mut vector_info = Self::new(infos.len());
        for (worker_index, info) in infos.into_iter().enumerate() {
            vector_info
                .insert_worker_info(worker_index, info)
                .expect("worker index produced from VectorInfo range is valid");
        }
        vector_info
    }

    pub fn from_optional_infos(
        num_envs: usize,
        infos: impl IntoIterator<Item = Option<Info>>,
    ) -> Result<Self> {
        let infos = infos.into_iter().collect::<Vec<_>>();
        if infos.len() != num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "VectorInfo expected {num_envs} worker info entries, got {}",
                infos.len()
            )));
        }

        let mut vector_info = Self::new(num_envs);
        for (worker_index, info) in infos.into_iter().enumerate() {
            if let Some(info) = info {
                vector_info.insert_worker_info(worker_index, info)?;
            }
        }
        Ok(vector_info)
    }

    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[must_use]
    pub fn values(&self) -> &BTreeMap<String, Vec<Option<InfoValue>>> {
        &self.values
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&[Option<InfoValue>]> {
        self.values.get(key).map(Vec::as_slice)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn insert_column(
        &mut self,
        key: impl Into<String>,
        values: Vec<Option<InfoValue>>,
    ) -> Result<Option<Vec<Option<InfoValue>>>> {
        if values.len() != self.num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "VectorInfo column must have {} values, got {}",
                self.num_envs,
                values.len()
            )));
        }
        Ok(self.values.insert(key.into(), values))
    }

    pub fn insert_worker_info(&mut self, worker_index: usize, info: Info) -> Result<()> {
        if worker_index >= self.num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "Worker index {worker_index} is outside VectorInfo with {} workers",
                self.num_envs
            )));
        }

        for (key, value) in info {
            self.values
                .entry(key)
                .or_insert_with(|| vec![None; self.num_envs])[worker_index] = Some(value);
        }
        Ok(())
    }

    pub fn worker_info(&self, worker_index: usize) -> Result<Info> {
        if worker_index >= self.num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "Worker index {worker_index} is outside VectorInfo with {} workers",
                self.num_envs
            )));
        }

        Ok(self
            .values
            .iter()
            .filter_map(|(key, values)| {
                values
                    .get(worker_index)
                    .and_then(Clone::clone)
                    .map(|value| (key.clone(), value))
            })
            .collect())
    }

    pub fn to_infos(&self) -> Vec<Info> {
        (0..self.num_envs)
            .map(|worker_index| {
                self.worker_info(worker_index)
                    .expect("worker index produced from VectorInfo range is valid")
            })
            .collect()
    }
}

/// A single space repeated across a leading vector dimension.
#[derive(Clone, Debug)]
pub struct BatchSpace<S> {
    single: S,
    num_envs: usize,
    shape: Vec<usize>,
}

impl<S> BatchSpace<S> {
    pub fn new<A, T>(single: S, num_envs: usize) -> Result<Self>
    where
        A: DType,
        T: TensorLike<A>,
        S: Space<A, T>,
    {
        if num_envs == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "Vector environments must contain at least one worker".to_string(),
            ));
        }

        let mut shape = Vec::with_capacity(single.shape().len() + 1);
        shape.push(num_envs);
        shape.extend_from_slice(single.shape());
        Ok(Self {
            single,
            num_envs,
            shape,
        })
    }

    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[must_use]
    pub const fn single_space(&self) -> &S {
        &self.single
    }
}

impl<A, T, S> Space<A, T> for BatchSpace<S>
where
    A: DType,
    T: TensorLike<A>,
    S: Space<A, T>,
{
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn contains(&self, value: &T) -> bool {
        self.check(value).is_valid()
    }

    fn check(&self, value: &T) -> SpaceCheck {
        if value.shape().as_ref() != self.shape.as_slice() {
            return SpaceCheck::Invalid(SpaceCheckIssue::WrongShape {
                expected: self.shape.clone(),
                actual: value.shape().into_owned(),
            });
        }

        let Ok(worker_values) =
            split_batched_tensor::<A, T>(value, self.num_envs, self.single.shape())
        else {
            return SpaceCheck::Invalid(SpaceCheckIssue::Rejected);
        };

        worker_values
            .iter()
            .enumerate()
            .find_map(|(worker_index, value)| {
                self.single.check(value).issue().map(|_| {
                    SpaceCheck::Invalid(SpaceCheckIssue::InvalidValue {
                        index: worker_index,
                    })
                })
            })
            .unwrap_or(SpaceCheck::Valid)
    }
}

impl<A, T, S> SpaceSampleUniform<A, T> for BatchSpace<S>
where
    A: DType,
    T: TensorLike<A>,
    S: SpaceSampleUniform<A, T>,
{
    fn sample(&self, rng: &mut StdRng) -> Result<T> {
        let worker_values = (0..self.num_envs)
            .map(|_| self.single.sample(rng))
            .collect::<Result<Vec<_>>>()?;
        batch_tensors::<A, T>(worker_values.iter())
    }
}

/// Return value of [`VectorEnv::reset`].
pub struct VectorResetReturn<V: VectorEnv> {
    pub observations: V::BatchedTensorLike,
    pub infos: VectorInfo,
    pub reset_mask: Vec<bool>,
}

/// Return value of [`VectorEnv::step`].
pub struct VectorStepReturn<V: VectorEnv> {
    pub observations: V::BatchedTensorLike,
    pub rewards: Vec<V::RewardType>,
    pub terminations: Vec<bool>,
    pub truncations: Vec<bool>,
    pub infos: VectorInfo,
    pub auto_reset_mask: Vec<bool>,
    pub final_observation_mask: Vec<bool>,
    pub final_observations: Option<V::BatchedTensorLike>,
    pub final_infos: VectorInfo,
}

/// Semantic classification of one worker's vector step result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorWorkerStepKind {
    /// The worker produced an environment transition.
    Transition,
    /// The worker was reset at the start of this step after ending on an earlier step.
    NextStepAutoReset,
    /// The worker ended and was reset during this step.
    SameStepAutoReset,
}

impl VectorWorkerStepKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Transition => "transition",
            Self::NextStepAutoReset => "next_step_auto_reset",
            Self::SameStepAutoReset => "same_step_auto_reset",
        }
    }
}

/// Observation tensor source to use for a classified vector worker step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorStepObservationSource {
    Observations,
    FinalObservations,
}

/// Info source to use for a classified vector worker step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorStepInfoSource {
    Infos,
    FinalInfos,
}

/// Caller-facing interpretation of one worker entry inside [`VectorStepReturn`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VectorWorkerStep {
    worker_index: usize,
    kind: VectorWorkerStepKind,
    terminated: bool,
    truncated: bool,
    has_final_observation: bool,
}

impl VectorWorkerStep {
    #[must_use]
    pub const fn worker_index(self) -> usize {
        self.worker_index
    }

    #[must_use]
    pub const fn kind(self) -> VectorWorkerStepKind {
        self.kind
    }

    #[must_use]
    pub const fn terminated(self) -> bool {
        self.terminated
    }

    #[must_use]
    pub const fn truncated(self) -> bool {
        self.truncated
    }

    #[must_use]
    pub const fn done(self) -> bool {
        self.terminated || self.truncated
    }

    #[must_use]
    pub const fn records_transition(self) -> bool {
        !matches!(self.kind, VectorWorkerStepKind::NextStepAutoReset)
    }

    #[must_use]
    pub const fn records_reset(self) -> bool {
        matches!(
            self.kind,
            VectorWorkerStepKind::NextStepAutoReset | VectorWorkerStepKind::SameStepAutoReset
        )
    }

    #[must_use]
    pub const fn transition_observation_source(self) -> Option<VectorStepObservationSource> {
        if !self.records_transition() {
            None
        } else if self.has_final_observation {
            Some(VectorStepObservationSource::FinalObservations)
        } else {
            Some(VectorStepObservationSource::Observations)
        }
    }

    #[must_use]
    pub const fn transition_info_source(self) -> Option<VectorStepInfoSource> {
        match self.kind {
            VectorWorkerStepKind::Transition => Some(VectorStepInfoSource::Infos),
            VectorWorkerStepKind::SameStepAutoReset => Some(VectorStepInfoSource::FinalInfos),
            VectorWorkerStepKind::NextStepAutoReset => None,
        }
    }

    #[must_use]
    pub const fn reset_observation_source(self) -> Option<VectorStepObservationSource> {
        if self.records_reset() {
            Some(VectorStepObservationSource::Observations)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn reset_info_source(self) -> Option<VectorStepInfoSource> {
        if self.records_reset() {
            Some(VectorStepInfoSource::Infos)
        } else {
            None
        }
    }
}

impl<V> VectorStepReturn<V>
where
    V: VectorEnv,
{
    pub fn validate_worker_lengths(&self, expected: usize) -> Result<()> {
        validate_vector_step_len("rewards", self.rewards.len(), expected)?;
        validate_vector_step_len("terminations", self.terminations.len(), expected)?;
        validate_vector_step_len("truncations", self.truncations.len(), expected)?;
        validate_vector_step_len("infos", self.infos.num_envs(), expected)?;
        validate_vector_step_len("auto_reset_mask", self.auto_reset_mask.len(), expected)?;
        validate_vector_step_len(
            "final_observation_mask",
            self.final_observation_mask.len(),
            expected,
        )?;
        validate_vector_step_len("final_infos", self.final_infos.num_envs(), expected)?;
        Ok(())
    }

    pub fn worker_step(&self, worker_index: usize) -> Result<VectorWorkerStep> {
        let num_workers = self.rewards.len();
        self.validate_worker_lengths(num_workers)?;
        if worker_index >= num_workers {
            return Err(GymnasiumError::ValueError(format!(
                "Worker index {worker_index} is outside vector step return with {num_workers} workers"
            )));
        }

        let terminated = self.terminations[worker_index];
        let truncated = self.truncations[worker_index];
        let done = terminated || truncated;
        let auto_reset = self.auto_reset_mask[worker_index];
        let has_final_observation = self.final_observation_mask[worker_index];

        if has_final_observation && !done {
            return Err(GymnasiumError::ValueError(format!(
                "final_observation_mask is true for worker {worker_index}, but the worker is not \
                 terminated or truncated"
            )));
        }
        if auto_reset && done && !has_final_observation {
            return Err(GymnasiumError::ValueError(format!(
                "same-step autoreset worker {worker_index} is missing a final observation"
            )));
        }

        let kind = match (auto_reset, done) {
            (true, false) => VectorWorkerStepKind::NextStepAutoReset,
            (true, true) => VectorWorkerStepKind::SameStepAutoReset,
            (false, _) => VectorWorkerStepKind::Transition,
        };

        Ok(VectorWorkerStep {
            worker_index,
            kind,
            terminated,
            truncated,
            has_final_observation,
        })
    }
}

/// Common contract for wrapper-based and native batched vector environments.
pub trait VectorEnv {
    type DType: DType;
    type TensorLike: TensorLike<Self::DType>;
    type BatchedTensorLike: TensorLike<Self::DType>;

    type ActionDType: DType;
    type ActionTensorLike: TensorLike<Self::ActionDType>;
    type BatchedActionTensorLike: TensorLike<Self::ActionDType>;

    type ActionSpace: Space<Self::ActionDType, Self::ActionTensorLike>;
    type ObservationSpace: Space<Self::DType, Self::TensorLike>;
    type BatchedActionSpace: Space<Self::ActionDType, Self::BatchedActionTensorLike>;
    type BatchedObservationSpace: Space<Self::DType, Self::BatchedTensorLike>;

    type RewardType: num_traits::Float;

    fn num_envs(&self) -> usize;

    fn auto_reset_mode(&self) -> VectorAutoResetMode;

    fn action_space(&self) -> &Self::ActionSpace;

    fn observation_space(&self) -> &Self::ObservationSpace;

    fn batched_action_space(&self) -> &Self::BatchedActionSpace;

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace;

    /// Reset selected workers.
    ///
    /// Implementations must call [`VectorResetOptions::resolve`] before
    /// mutating worker state. They must either consume every non-empty worker
    /// option or reject unsupported options through
    /// [`VectorResetPlan::require_empty_worker_options`].
    fn reset(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<Self>>
    where
        Self: Sized;

    fn step(&mut self, actions: Self::BatchedActionTensorLike) -> Result<VectorStepReturn<Self>>
    where
        Self: Sized;

    fn render(&mut self) -> Result<Vec<RenderOutput>> {
        Ok(Vec::new())
    }

    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WorkerState {
    NeedsReset,
    Ready,
    Done,
    Closed,
}

/// Synchronous vectorization wrapper for ordinary scalar [`Env`] instances.
pub struct SyncVectorEnv<E: Env> {
    envs: Vec<E>,
    action_space: E::ActionSpace,
    observation_space: E::ObservationSpace,
    batched_action_space: BatchSpace<E::ActionSpace>,
    batched_observation_space: BatchSpace<E::ObservationSpace>,
    auto_reset_mode: VectorAutoResetMode,
    states: Vec<WorkerState>,
    last_observations: Vec<Option<E::TensorLike>>,
}

impl<E> SyncVectorEnv<E>
where
    E: Env,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    pub fn from_envs(envs: Vec<E>, auto_reset_mode: VectorAutoResetMode) -> Result<Self> {
        let first = envs.first().ok_or_else(|| {
            GymnasiumError::InvalidConfigError(
                "SyncVectorEnv requires at least one worker".to_string(),
            )
        })?;
        let action_space = first.action_space().clone();
        let observation_space = first.observation_space().clone();

        for (worker_index, env) in envs.iter().enumerate().skip(1) {
            if env.action_space().shape() != action_space.shape() {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Worker {worker_index} action space shape {:?} does not match {:?}",
                    env.action_space().shape(),
                    action_space.shape()
                )));
            }
            if env.observation_space().shape() != observation_space.shape() {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Worker {worker_index} observation space shape {:?} does not match {:?}",
                    env.observation_space().shape(),
                    observation_space.shape()
                )));
            }
        }

        let num_envs = envs.len();
        Ok(Self {
            envs,
            batched_action_space: BatchSpace::new::<E::ActionDType, E::ActionTensorLike>(
                action_space.clone(),
                num_envs,
            )?,
            batched_observation_space: BatchSpace::new::<E::DType, E::TensorLike>(
                observation_space.clone(),
                num_envs,
            )?,
            action_space,
            observation_space,
            auto_reset_mode,
            states: vec![WorkerState::NeedsReset; num_envs],
            last_observations: (0..num_envs).map(|_| None).collect(),
        })
    }

    pub fn from_env_fns<I, F>(env_fns: I, auto_reset_mode: VectorAutoResetMode) -> Result<Self>
    where
        I: IntoIterator<Item = F>,
        F: FnMut() -> Result<E>,
    {
        let mut envs = Vec::new();
        for mut env_fn in env_fns {
            envs.push(env_fn()?);
        }
        Self::from_envs(envs, auto_reset_mode)
    }

    #[must_use]
    pub fn envs(&self) -> &[E] {
        &self.envs
    }

    #[must_use]
    pub fn envs_mut(&mut self) -> &mut [E] {
        &mut self.envs
    }

    #[must_use]
    pub fn into_envs(self) -> Vec<E> {
        self.envs
    }

    fn ensure_not_closed(&self, operation: &str) -> Result<()> {
        if self.states.contains(&WorkerState::Closed) {
            Err(GymnasiumError::EnvLifecycleError(format!(
                "{operation} called after close"
            )))
        } else {
            Ok(())
        }
    }
}

impl<E> VectorEnv for SyncVectorEnv<E>
where
    E: Env<InfoType = Info>,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    type DType = E::DType;
    type TensorLike = E::TensorLike;
    type BatchedTensorLike = E::TensorLike;
    type ActionDType = E::ActionDType;
    type ActionTensorLike = E::ActionTensorLike;
    type BatchedActionTensorLike = E::ActionTensorLike;
    type ActionSpace = E::ActionSpace;
    type ObservationSpace = E::ObservationSpace;
    type BatchedActionSpace = BatchSpace<E::ActionSpace>;
    type BatchedObservationSpace = BatchSpace<E::ObservationSpace>;
    type RewardType = E::RewardType;

    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        &self.batched_action_space
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        &self.batched_observation_space
    }

    fn reset(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_not_closed("reset")?;
        let num_envs = self.num_envs();
        let (reset_mask, worker_options) = options.resolve(num_envs)?.into_parts();
        let mut reset_infos = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        let mut reset_observations = (0..num_envs).map(|_| None).collect::<Vec<_>>();

        for (worker_index, (should_reset, worker_options)) in reset_mask
            .iter()
            .copied()
            .zip(worker_options.into_iter())
            .enumerate()
        {
            if should_reset {
                let reset = self.envs[worker_index]
                    .reset_with(worker_options)
                    .map_err(|source| vector_worker_error("reset", worker_index, source))?;
                reset_infos[worker_index] = Some(reset.info);
                reset_observations[worker_index] = Some(reset.observation);
                self.states[worker_index] = WorkerState::Ready;
            }
        }

        let observations = {
            let mut refs = Vec::with_capacity(num_envs);
            for worker_index in 0..num_envs {
                if reset_mask[worker_index] {
                    refs.push(
                        reset_observations[worker_index]
                            .as_ref()
                            .expect("reset observation exists for reset worker"),
                    );
                } else {
                    refs.push(self.last_observation(worker_index)?);
                }
            }
            batch_tensors::<E::DType, E::TensorLike>(refs)
        }?;

        for (worker_index, observation) in reset_observations.iter_mut().enumerate() {
            if let Some(observation) = observation.take() {
                self.last_observations[worker_index] = Some(observation);
            }
        }

        Ok(VectorResetReturn {
            observations,
            infos: VectorInfo::from_optional_infos(num_envs, reset_infos)?,
            reset_mask,
        })
    }

    fn step(&mut self, actions: Self::BatchedActionTensorLike) -> Result<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_not_closed("step")?;
        if let Some(issue) = self.batched_action_space.check(&actions).issue() {
            return Err(GymnasiumError::SpaceError(format!(
                "Vector action rejected by batched_action_space: {issue}"
            )));
        }

        for (worker_index, state) in self.states.iter().copied().enumerate() {
            match (state, self.auto_reset_mode) {
                (WorkerState::NeedsReset, _) => {
                    return Err(GymnasiumError::EnvLifecycleError(format!(
                        "Vector worker {worker_index} step called before reset"
                    )));
                }
                (WorkerState::Closed, _) => {
                    return Err(GymnasiumError::EnvLifecycleError(
                        "step called after close".to_string(),
                    ));
                }
                (WorkerState::Done, VectorAutoResetMode::Disabled) => {
                    return Err(GymnasiumError::EnvLifecycleError(format!(
                        "Vector worker {worker_index} step called after episode ended; call \
                         reset with a reset mask first"
                    )));
                }
                (WorkerState::Done, VectorAutoResetMode::SameStep) => {
                    return Err(GymnasiumError::EnvLifecycleError(format!(
                        "Vector worker {worker_index} is unexpectedly pending same-step reset"
                    )));
                }
                (WorkerState::Done | WorkerState::Ready, VectorAutoResetMode::NextStep)
                | (
                    WorkerState::Ready,
                    VectorAutoResetMode::SameStep | VectorAutoResetMode::Disabled,
                ) => {}
            }
        }

        let actions = split_batched_tensor::<E::ActionDType, E::ActionTensorLike>(
            &actions,
            self.num_envs(),
            self.action_space.shape(),
        )?;
        let num_envs = self.num_envs();
        let mut observations = Vec::with_capacity(num_envs);
        let mut infos = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        let mut final_infos = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        let mut rewards = Vec::with_capacity(num_envs);
        let mut terminations = Vec::with_capacity(num_envs);
        let mut truncations = Vec::with_capacity(num_envs);
        let mut auto_reset_mask = vec![false; num_envs];
        let mut final_observation_mask = vec![false; num_envs];
        let mut final_observation_values = (0..num_envs).map(|_| None).collect::<Vec<_>>();

        for (worker_index, action) in actions.into_iter().enumerate() {
            match self.states[worker_index] {
                WorkerState::NeedsReset => {
                    return Err(GymnasiumError::EnvLifecycleError(format!(
                        "Vector worker {worker_index} step called before reset"
                    )));
                }
                WorkerState::Closed => {
                    return Err(GymnasiumError::EnvLifecycleError(
                        "step called after close".to_string(),
                    ));
                }
                WorkerState::Done => match self.auto_reset_mode {
                    VectorAutoResetMode::NextStep => {
                        let reset = self.envs[worker_index].reset().map_err(|source| {
                            vector_worker_error("autoreset", worker_index, source)
                        })?;
                        rewards.push(E::RewardType::zero());
                        terminations.push(false);
                        truncations.push(false);
                        infos[worker_index] = Some(reset.info);
                        observations.push(reset.observation);
                        auto_reset_mask[worker_index] = true;
                        self.states[worker_index] = WorkerState::Ready;
                    }
                    VectorAutoResetMode::SameStep => {
                        return Err(GymnasiumError::EnvLifecycleError(format!(
                            "Vector worker {worker_index} is unexpectedly pending same-step reset"
                        )));
                    }
                    VectorAutoResetMode::Disabled => {
                        return Err(GymnasiumError::EnvLifecycleError(format!(
                            "Vector worker {worker_index} step called after episode ended; call \
                             reset with a reset mask first"
                        )));
                    }
                },
                WorkerState::Ready => {
                    let step = self.envs[worker_index]
                        .step(action)
                        .map_err(|source| vector_worker_error("step", worker_index, source))?;
                    let done = step.terminated || step.truncated;
                    rewards.push(step.reward);
                    terminations.push(step.terminated);
                    truncations.push(step.truncated);

                    if done {
                        final_observation_mask[worker_index] = true;
                        final_observation_values[worker_index] = Some(step.observation);
                        final_infos[worker_index] = Some(step.info.clone());

                        match self.auto_reset_mode {
                            VectorAutoResetMode::NextStep | VectorAutoResetMode::Disabled => {
                                infos[worker_index] = Some(step.info);
                                let final_observation = final_observation_values[worker_index]
                                    .take()
                                    .expect("final observation was just stored");
                                observations.push(final_observation);
                                self.states[worker_index] = WorkerState::Done;
                            }
                            VectorAutoResetMode::SameStep => {
                                let reset = self.envs[worker_index].reset().map_err(|source| {
                                    vector_worker_error("autoreset", worker_index, source)
                                })?;
                                observations.push(reset.observation);
                                infos[worker_index] = Some(reset.info);
                                auto_reset_mask[worker_index] = true;
                                self.states[worker_index] = WorkerState::Ready;
                            }
                        }
                    } else {
                        observations.push(step.observation);
                        infos[worker_index] = Some(step.info);
                        self.states[worker_index] = WorkerState::Ready;
                    }
                }
            }
        }

        let batched_observations = batch_tensors::<E::DType, E::TensorLike>(observations.iter())?;
        let final_observations = if final_observation_mask.iter().any(|value| *value) {
            let final_refs = (0..num_envs)
                .map(|worker_index| {
                    final_observation_values[worker_index]
                        .as_ref()
                        .unwrap_or(&observations[worker_index])
                })
                .collect::<Vec<_>>();
            Some(batch_tensors::<E::DType, E::TensorLike>(final_refs)?)
        } else {
            None
        };

        for (worker_index, observation) in observations.into_iter().enumerate() {
            self.last_observations[worker_index] = Some(observation);
        }

        Ok(VectorStepReturn {
            observations: batched_observations,
            rewards,
            terminations,
            truncations,
            infos: VectorInfo::from_optional_infos(num_envs, infos)?,
            auto_reset_mask,
            final_observation_mask,
            final_observations,
            final_infos: VectorInfo::from_optional_infos(num_envs, final_infos)?,
        })
    }

    fn render(&mut self) -> Result<Vec<RenderOutput>> {
        self.ensure_not_closed("render")?;
        self.envs
            .iter_mut()
            .enumerate()
            .map(|(worker_index, env)| {
                env.render()
                    .map_err(|source| vector_worker_error("render", worker_index, source))
            })
            .collect()
    }

    fn close(&mut self) -> Result<()> {
        if self
            .states
            .iter()
            .all(|state| *state == WorkerState::Closed)
        {
            return Ok(());
        }

        for (worker_index, env) in self.envs.iter_mut().enumerate() {
            env.close()
                .map_err(|source| vector_worker_error("close", worker_index, source))?;
        }
        self.states.fill(WorkerState::Closed);
        Ok(())
    }
}

impl<E> SyncVectorEnv<E>
where
    E: Env,
{
    fn last_observation(&self, worker_index: usize) -> Result<&E::TensorLike> {
        self.last_observations[worker_index]
            .as_ref()
            .ok_or_else(|| {
                GymnasiumError::EnvLifecycleError(format!(
                    "Vector worker {worker_index} has no cached observation; reset it first"
                ))
            })
    }
}

pub fn check_vector_env<V>(env: &mut V, options: CheckOptions) -> Result<CheckReport>
where
    V: VectorEnv,
    V::BatchedActionSpace: SpaceSampleUniform<V::ActionDType, V::BatchedActionTensorLike>,
{
    let mut report = CheckReport::default();
    let mut rng = StdRng::seed_from_u64(options.seed);

    if env.num_envs() == 0 {
        report.push("num_envs", "vector environment has zero workers");
    }

    if env.batched_action_space().shape().first() != Some(&env.num_envs()) {
        report.push(
            "batched_action_space",
            "batched action space does not start with num_envs",
        );
    }

    if env.batched_observation_space().shape().first() != Some(&env.num_envs()) {
        report.push(
            "batched_observation_space",
            "batched observation space does not start with num_envs",
        );
    }

    if let Ok(action) = sample_vector_action(env, &mut rng, &mut report, "sample_before_reset") {
        if env.step(action).is_ok() {
            report.push(
                "step_before_reset",
                "step succeeded before vector reset; call reset before the first step",
            );
        }
    }

    match env.reset(VectorResetOptions::new()) {
        Ok(reset) => {
            if let Some(issue) = env
                .batched_observation_space()
                .check(&reset.observations)
                .issue()
            {
                report.push(
                    "reset_observation_space",
                    format!("reset observations rejected by batched_observation_space: {issue}"),
                );
            }
            if reset.reset_mask.len() != env.num_envs() || reset.infos.num_envs() != env.num_envs()
            {
                report.push(
                    "reset_lengths",
                    "reset return lengths do not match num_envs",
                );
            }
        }
        Err(err) => report.push("reset", format!("reset failed: {err}")),
    }

    if let Ok(action) = sample_vector_action(env, &mut rng, &mut report, "sample_after_reset") {
        match env.step(action) {
            Ok(step) => {
                if let Some(issue) = env
                    .batched_observation_space()
                    .check(&step.observations)
                    .issue()
                {
                    report.push(
                        "step_observation_space",
                        format!("step observations rejected by batched_observation_space: {issue}"),
                    );
                }

                if step.rewards.len() != env.num_envs()
                    || step.terminations.len() != env.num_envs()
                    || step.truncations.len() != env.num_envs()
                    || step.auto_reset_mask.len() != env.num_envs()
                    || step.final_observation_mask.len() != env.num_envs()
                    || step.infos.num_envs() != env.num_envs()
                    || step.final_infos.num_envs() != env.num_envs()
                {
                    report.push("step_lengths", "step return lengths do not match num_envs");
                }
            }
            Err(err) => report.push("step_after_reset", format!("step failed: {err}")),
        }
    }

    if let Err(err) = env.render() {
        report.push("render", format!("render failed: {err}"));
    }

    let close_action = sample_vector_action(env, &mut rng, &mut report, "sample_before_close");
    if let Err(err) = env.close() {
        report.push("close", format!("close failed: {err}"));
    } else {
        if env.reset(VectorResetOptions::new()).is_ok() {
            report.push("reset_after_close", "reset succeeded after close");
        }
        if env.render().is_ok() {
            report.push("render_after_close", "render succeeded after close");
        }
        if let Ok(action) = close_action {
            if env.step(action).is_ok() {
                report.push("step_after_close", "step succeeded after close");
            }
        }
    }

    if options.mode == EnvCheckMode::Strict && report.has_issues() {
        Err(GymnasiumError::EnvCheckError(report.summary()))
    } else {
        Ok(report)
    }
}

fn sample_vector_action<V>(
    env: &V,
    rng: &mut StdRng,
    report: &mut CheckReport,
    check: &'static str,
) -> Result<V::BatchedActionTensorLike>
where
    V: VectorEnv,
    V::BatchedActionSpace: SpaceSampleUniform<V::ActionDType, V::BatchedActionTensorLike>,
{
    let action = env.batched_action_space().sample(rng).map_err(|err| {
        report.push(check, format!("batched_action_space.sample failed: {err}"));
        err
    })?;

    if let Some(issue) = env.batched_action_space().check(&action).issue() {
        report.push(
            check,
            format!("sampled action rejected by batched_action_space: {issue}"),
        );
    }

    Ok(action)
}

pub fn batch_tensors<'a, A, T>(tensors: impl IntoIterator<Item = &'a T>) -> Result<T>
where
    A: DType,
    T: TensorLike<A> + 'a,
{
    let tensors = tensors.into_iter().collect::<Vec<_>>();
    let first = tensors.first().ok_or_else(|| {
        GymnasiumError::ValueError("Cannot batch an empty tensor collection".to_string())
    })?;
    let single_shape = first.shape();
    let mut shape = Vec::with_capacity(single_shape.len() + 1);
    shape.push(tensors.len());
    shape.extend_from_slice(single_shape.as_ref());
    let single_len = num_elements(single_shape.as_ref())?;
    let mut values = Vec::with_capacity(tensors.len() * single_len);

    for (worker_index, tensor) in tensors.into_iter().enumerate() {
        if tensor.shape().as_ref() != single_shape.as_ref() {
            return Err(GymnasiumError::ValueError(format!(
                "Cannot batch tensor for worker {worker_index}: expected shape {:?}, got {:?}",
                single_shape.as_ref(),
                tensor.shape()
            )));
        }
        if !tensor.is_contiguous() {
            return Err(GymnasiumError::ValueError(format!(
                "Cannot batch non-contiguous tensor for worker {worker_index}"
            )));
        }
        // Borrowed-host fast path: append straight from the backend's own storage. The closure
        // reports the observed element count so the (unchanged) mismatch diagnostic can be raised
        // after the provider guard has been released. `Ok(None)` = no sound borrowed path, so the
        // owned export below runs instead; `Err` propagates as a read failure rather than
        // degrading into a silent copy.
        let borrowed_len = tensor
            .with_host_read(|view| {
                if view.len() == single_len {
                    values.extend_from_slice(view);
                }
                view.len()
            })
            .map_err(|err| {
                GymnasiumError::ValueError(format!(
                    "Cannot read tensor values for worker {worker_index}: {err}"
                ))
            })?;
        if let Some(borrowed_len) = borrowed_len {
            if borrowed_len != single_len {
                return Err(GymnasiumError::ValueError(format!(
                    "Cannot batch tensor for worker {worker_index}: expected {single_len} values, \
                     got {borrowed_len}"
                )));
            }
            continue;
        }

        let tensor_values = tensor.to_vec().map_err(|err| {
            GymnasiumError::ValueError(format!(
                "Cannot read tensor values for worker {worker_index}: {err}"
            ))
        })?;
        if tensor_values.len() != single_len {
            return Err(GymnasiumError::ValueError(format!(
                "Cannot batch tensor for worker {worker_index}: expected {single_len} values, got \
                 {}",
                tensor_values.len()
            )));
        }
        values.extend(tensor_values);
    }

    T::from_shape_vec(&shape, values)
}

pub fn split_batched_tensor<A, T>(
    tensor: &T,
    num_envs: usize,
    single_shape: &[usize],
) -> Result<Vec<T>>
where
    A: DType,
    T: TensorLike<A>,
{
    let mut expected_shape = Vec::with_capacity(single_shape.len() + 1);
    expected_shape.push(num_envs);
    expected_shape.extend_from_slice(single_shape);
    if tensor.shape().as_ref() != expected_shape.as_slice() {
        return Err(GymnasiumError::ValueError(format!(
            "Batched tensor has wrong shape: expected {expected_shape:?}, got {:?}",
            tensor.shape()
        )));
    }
    if !tensor.is_contiguous() {
        return Err(GymnasiumError::ValueError(
            "Batched tensor must be contiguous".to_string(),
        ));
    }

    let single_len = num_elements(single_shape)?;

    // Borrowed-host fast path: carve the per-worker chunks directly out of the backend's storage,
    // paying one copy per chunk instead of a whole-tensor export plus a per-chunk copy. Tensor
    // construction deliberately happens after the provider guard is released. `Ok(None)` = no
    // sound borrowed path (owned export below); `Err` propagates.
    let borrowed_chunks = tensor
        .with_host_read(|view| {
            if view.len() != single_len * num_envs {
                return Err(GymnasiumError::ValueError(format!(
                    "Batched tensor has wrong element count: expected {}, got {}",
                    single_len * num_envs,
                    view.len()
                )));
            }
            Ok(view
                .chunks(single_len)
                .map(<[A]>::to_vec)
                .collect::<Vec<Vec<A>>>())
        })
        .map_err(|err| {
            GymnasiumError::ValueError(format!("Batched tensor values are not available: {err}"))
        })?;
    if let Some(chunks) = borrowed_chunks {
        return chunks?
            .into_iter()
            .map(|chunk| T::from_shape_vec(single_shape, chunk))
            .collect();
    }

    let values = tensor.to_vec().map_err(|err| {
        GymnasiumError::ValueError(format!("Batched tensor values are not available: {err}"))
    })?;
    if values.len() != single_len * num_envs {
        return Err(GymnasiumError::ValueError(format!(
            "Batched tensor has wrong element count: expected {}, got {}",
            single_len * num_envs,
            values.len()
        )));
    }

    values
        .chunks(single_len)
        .map(|chunk| T::from_shape_vec(single_shape, chunk.to_vec()))
        .collect()
}

fn normalize_reset_mask(num_envs: usize, mask: Option<&[bool]>) -> Result<Vec<bool>> {
    let mask = match mask {
        Some(mask) => {
            if mask.len() != num_envs {
                return Err(GymnasiumError::ValueError(format!(
                    "Reset mask must have length {num_envs}, got {}",
                    mask.len()
                )));
            }
            if !mask.iter().any(|value| *value) {
                return Err(GymnasiumError::ValueError(
                    "Reset mask must reset at least one worker".to_string(),
                ));
            }
            mask.to_vec()
        }
        None => vec![true; num_envs],
    };
    Ok(mask)
}

fn vector_worker_error(
    operation: &'static str,
    worker_index: usize,
    source: GymnasiumError,
) -> GymnasiumError {
    GymnasiumError::VectorWorkerError {
        operation,
        worker_index,
        source: Box::new(source),
    }
}

fn validate_vector_step_len(field: &str, actual: usize, expected: usize) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(GymnasiumError::ValueError(format!(
            "{field} must have {expected} worker entries, got {actual}"
        )))
    }
}

fn num_elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |num_elements, dim| {
        num_elements.checked_mul(*dim).ok_or_else(|| {
            GymnasiumError::SpaceError(format!(
                "Tensor shape element count overflows usize ({shape:?})"
            ))
        })
    })
}
