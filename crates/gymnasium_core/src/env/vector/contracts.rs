use std::collections::BTreeMap;
use std::fmt::{Debug, Formatter, Result as FmtResult};

use num_traits::Float;

use super::super::contracts::ResetOptions;
use super::super::info::{Info, InfoValue};
use super::super::render::RenderOutput;
use crate::backend::{DType, TensorLike};
use crate::space::Space;
use crate::utils::error::GymnasiumError;
use crate::utils::result::Result;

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
    /// Return the stable snake-case name used in diagnostics and serialized metadata.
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
    pub(super) reset_mask: Option<Vec<bool>>,
    pub(super) worker_options: Option<Vec<ResetOptions>>,
    pub(super) base_seed: Option<u64>,
}

impl VectorResetOptions {
    /// Create reset options with no mask, per-worker options, or base seed.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            reset_mask: None,
            worker_options: None,
            base_seed: None,
        }
    }

    /// Select the workers that `VectorEnv::reset` resets.
    ///
    /// The mask length must match the vector width; omitted masks select every worker.
    #[must_use]
    pub fn with_reset_mask(mut self, mask: impl Into<Vec<bool>>) -> Self {
        self.reset_mask = Some(mask.into());
        self
    }

    /// Return the configured worker selection mask, if present.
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

    /// Broadcast a base seed across selected workers: worker `i` receives `seed + i`.
    ///
    /// Addition is checked and returns an error rather than wrapping. Explicit per-worker seeds
    /// supplied with [`Self::with_worker_options`] or [`Self::with_worker_seeds`] take precedence.
    /// Workers excluded by `reset_mask` do not receive a seed, but all broadcast additions are
    /// still checked for overflow.
    #[must_use]
    pub const fn with_base_seed(mut self, seed: u64) -> Self {
        self.base_seed = Some(seed);
        self
    }

    /// Return the configured one-shot options for each worker, if present.
    #[must_use]
    pub fn worker_options(&self) -> Option<&[ResetOptions]> {
        self.worker_options.as_deref()
    }
}

/// Validated reset mask and one reset option value per vector worker.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorResetPlan {
    pub(super) reset_mask: Vec<bool>,
    pub(super) worker_options: Vec<ResetOptions>,
}

impl VectorResetPlan {
    /// Return the validated worker selection mask.
    #[must_use]
    pub fn reset_mask(&self) -> &[bool] {
        &self.reset_mask
    }

    /// Return the validated options, with one entry per worker.
    #[must_use]
    pub fn worker_options(&self) -> &[ResetOptions] {
        &self.worker_options
    }

    /// Consume the plan and return its mask and per-worker options.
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
    /// Create empty info columns for a vector with `num_envs` workers.
    #[must_use]
    pub fn new(num_envs: usize) -> Self {
        Self {
            num_envs,
            values: BTreeMap::new(),
        }
    }

    /// Collect one [`Info`] per worker; the vector width is the number of infos.
    ///
    /// # Panics
    ///
    /// Does not panic: every worker index it inserts comes from the collected infos' own range,
    /// so the internal width check cannot fail.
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

    /// Collect exactly `num_envs` optional worker infos; `None` leaves that worker's slots empty.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `infos` yields more or fewer than `num_envs`
    /// entries. An overlong iterator is rejected as soon as the extra entry is observed.
    pub fn from_optional_infos(
        num_envs: usize,
        infos: impl IntoIterator<Item = Option<Info>>,
    ) -> Result<Self> {
        let mut vector_info = Self::new(num_envs);
        let mut info_count = 0_usize;
        for info in infos {
            // Reject an overlong iterator as soon as the first extra entry is observed. Besides
            // reporting the malformed return deterministically, this keeps a hostile or
            // accidentally unbounded iterator from being consumed past the vector width.
            if info_count == num_envs {
                return Err(GymnasiumError::ValueError(format!(
                    "VectorInfo expected {num_envs} worker info entries, got more than {num_envs}"
                )));
            }
            if let Some(info) = info {
                vector_info.insert_worker_info(info_count, info)?;
            }
            info_count += 1;
        }
        if info_count != num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "VectorInfo expected {num_envs} worker info entries, got {info_count}"
            )));
        }
        Ok(vector_info)
    }

    /// Return the number of workers represented by this info batch.
    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Return all per-key columns in key order.
    #[must_use]
    pub fn values(&self) -> &BTreeMap<String, Vec<Option<InfoValue>>> {
        &self.values
    }

    /// Return one column by key, with one optional value per worker.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&[Option<InfoValue>]> {
        self.values.get(key).map(Vec::as_slice)
    }

    /// Return the number of keys represented by columns.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Return whether this batch contains no info columns.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Insert or replace one key's per-worker column, returning the previous column.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `values.len()` differs from
    /// [`Self::num_envs`]; the info is unchanged then.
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

    /// Merge one worker's info into the columns, creating missing columns as needed.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `worker_index` is not below
    /// [`Self::num_envs`].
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

    /// Reassemble one worker's info from the columns, skipping absent slots.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `worker_index` is not below
    /// [`Self::num_envs`].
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

    /// Reassemble every worker's info, in worker order.
    ///
    /// # Panics
    ///
    /// Does not panic: it only requests worker indices below [`Self::num_envs`].
    #[must_use]
    pub fn to_infos(&self) -> Vec<Info> {
        (0..self.num_envs)
            .map(|worker_index| {
                self.worker_info(worker_index)
                    .expect("worker index produced from VectorInfo range is valid")
            })
            .collect()
    }
}

/// Return value of [`VectorEnv::reset`].
pub struct VectorResetReturn<V: VectorEnv> {
    /// Batched observations produced by resetting the selected workers.
    pub observations: V::BatchedTensorLike,
    /// Reset info, represented as one optional value per key and worker.
    pub infos: VectorInfo,
    /// Mask identifying workers reset by this call.
    pub reset_mask: Vec<bool>,
}

/// Return value of [`VectorEnv::step`].
pub struct VectorStepReturn<V: VectorEnv> {
    /// Batched observations returned after stepping and any configured autoresets.
    pub observations: V::BatchedTensorLike,
    /// Reward produced by each worker's step, in worker order.
    pub rewards: Vec<V::RewardType>,
    /// Whether each worker's step ended its episode by termination.
    pub terminations: Vec<bool>,
    /// Whether each worker's step ended its episode by truncation.
    pub truncations: Vec<bool>,
    /// Step info, represented as one optional value per key and worker.
    pub infos: VectorInfo,
    /// Workers this call reset automatically: under `NextStep`, at the start of the step (their
    /// row is the reset observation); under `SameStep`, at its end, after the episode ended.
    pub auto_reset_mask: Vec<bool>,
    /// Workers whose episode ended (terminated or truncated) on this step.
    pub final_observation_mask: Vec<bool>,
    /// Present exactly when any [`Self::final_observation_mask`] entry is true. Masked rows hold
    /// the terminal observations. [`crate::env::vector::SyncVectorEnv`] fills them in every autoreset mode: under
    /// `SameStep` they differ from the reset rows in [`Self::observations`], while under
    /// `NextStep` and `Disabled` they copy the terminal rows already there. Unmasked rows copy
    /// [`Self::observations`]. Gymnasium returns final observations only under `SameStep`.
    pub final_observations: Option<V::BatchedTensorLike>,
    /// Terminal-step infos of the masked workers; under `NextStep` and `Disabled`
    /// [`crate::env::vector::SyncVectorEnv`] also returns them in [`Self::infos`].
    pub final_infos: VectorInfo,
}

// Manual impls bound only the stored associated types, not the vector environment itself.
impl<V: VectorEnv> Debug for VectorResetReturn<V>
where
    V::BatchedTensorLike: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("VectorResetReturn")
            .field("observations", &self.observations)
            .field("infos", &self.infos)
            .field("reset_mask", &self.reset_mask)
            .finish()
    }
}

impl<V: VectorEnv> Debug for VectorStepReturn<V>
where
    V::BatchedTensorLike: Debug,
    V::RewardType: Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("VectorStepReturn")
            .field("observations", &self.observations)
            .field("rewards", &self.rewards)
            .field("terminations", &self.terminations)
            .field("truncations", &self.truncations)
            .field("infos", &self.infos)
            .field("auto_reset_mask", &self.auto_reset_mask)
            .field("final_observation_mask", &self.final_observation_mask)
            .field("final_observations", &self.final_observations)
            .field("final_infos", &self.final_infos)
            .finish()
    }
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
    /// Return the stable snake-case name for this step classification.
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
    /// Use the observation in the ordinary step return.
    Observations,
    /// Use the terminal observation saved separately from a same-step reset.
    FinalObservations,
}

/// Info source to use for a classified vector worker step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorStepInfoSource {
    /// Use the info in the ordinary step return.
    Infos,
    /// Use the terminal-step info saved separately from a same-step reset.
    FinalInfos,
}

/// Caller-facing interpretation of one worker entry inside [`VectorStepReturn`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VectorWorkerStep {
    pub(super) worker_index: usize,
    pub(super) kind: VectorWorkerStepKind,
    pub(super) terminated: bool,
    pub(super) truncated: bool,
    pub(super) has_final_observation: bool,
}

impl VectorWorkerStep {
    /// Return this worker's index in the vector batch.
    #[must_use]
    pub const fn worker_index(self) -> usize {
        self.worker_index
    }

    /// Return the semantic kind of this worker's step result.
    #[must_use]
    pub const fn kind(self) -> VectorWorkerStepKind {
        self.kind
    }

    /// Return whether the worker terminated naturally on this step.
    #[must_use]
    pub const fn terminated(self) -> bool {
        self.terminated
    }

    /// Return whether the worker's episode was truncated on this step.
    #[must_use]
    pub const fn truncated(self) -> bool {
        self.truncated
    }

    /// Return whether termination or truncation ended the worker's episode.
    #[must_use]
    pub const fn done(self) -> bool {
        self.terminated || self.truncated
    }

    /// Return whether this result records an environment transition.
    #[must_use]
    pub const fn records_transition(self) -> bool {
        !matches!(self.kind, VectorWorkerStepKind::NextStepAutoReset)
    }

    /// Return whether this result records an automatic reset.
    #[must_use]
    pub const fn records_reset(self) -> bool {
        matches!(
            self.kind,
            VectorWorkerStepKind::NextStepAutoReset | VectorWorkerStepKind::SameStepAutoReset
        )
    }

    /// Identify the observation field containing this transition's observation, if any.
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

    /// Identify the info field containing this transition's info, if any.
    #[must_use]
    pub const fn transition_info_source(self) -> Option<VectorStepInfoSource> {
        match self.kind {
            VectorWorkerStepKind::Transition => Some(VectorStepInfoSource::Infos),
            VectorWorkerStepKind::SameStepAutoReset => Some(VectorStepInfoSource::FinalInfos),
            VectorWorkerStepKind::NextStepAutoReset => None,
        }
    }

    /// Identify the observation field containing the reset observation, if reset occurred.
    #[must_use]
    pub const fn reset_observation_source(self) -> Option<VectorStepObservationSource> {
        if self.records_reset() {
            Some(VectorStepObservationSource::Observations)
        } else {
            None
        }
    }

    /// Identify the info field containing the reset info, if reset occurred.
    #[must_use]
    pub const fn reset_info_source(self) -> Option<VectorStepInfoSource> {
        if self.records_reset() {
            Some(VectorStepInfoSource::Infos)
        } else {
            None
        }
    }
}

/// Common contract for wrapper-based and native batched vector environments.
pub trait VectorEnv {
    /// Scalar observation element type used by this environment.
    type DType: DType;
    /// Observation tensor type for one worker.
    type TensorLike: TensorLike<Self::DType>;
    /// Observation tensor type for a batch of workers.
    type BatchedTensorLike: TensorLike<Self::DType>;

    /// Scalar action element type used by this environment.
    type ActionDType: DType;
    /// Action tensor type for one worker.
    type ActionTensorLike: TensorLike<Self::ActionDType>;
    /// Action tensor type for a batch of workers.
    type BatchedActionTensorLike: TensorLike<Self::ActionDType>;

    /// Action space for one worker.
    type ActionSpace: Space<Self::ActionDType, Self::ActionTensorLike>;
    /// Observation space for one worker.
    type ObservationSpace: Space<Self::DType, Self::TensorLike>;
    /// Action space for a batch of workers.
    type BatchedActionSpace: Space<Self::ActionDType, Self::BatchedActionTensorLike>;
    /// Observation space for a batch of workers.
    type BatchedObservationSpace: Space<Self::DType, Self::BatchedTensorLike>;

    /// Floating-point reward type returned for each worker.
    type RewardType: Float;

    /// Return the number of workers in the vector environment.
    fn num_envs(&self) -> usize;

    /// Return the autoreset policy used after workers finish episodes.
    fn auto_reset_mode(&self) -> VectorAutoResetMode;

    /// Return the action space of one worker.
    fn action_space(&self) -> &Self::ActionSpace;

    /// Return the observation space of one worker.
    fn observation_space(&self) -> &Self::ObservationSpace;

    /// Return the action space for batched actions.
    fn batched_action_space(&self) -> &Self::BatchedActionSpace;

    /// Return the observation space for batched observations.
    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace;

    /// Reset selected workers.
    ///
    /// Implementations must call [`VectorResetOptions::resolve`] before
    /// mutating worker state. They must either consume every non-empty worker
    /// option or reject unsupported options through
    /// [`VectorResetPlan::require_empty_worker_options`].
    ///
    /// # Errors
    ///
    /// Implementations return an error, before touching any worker, when
    /// [`VectorResetOptions::resolve`] rejects `options` or a worker option is unsupported
    /// (for example through [`VectorResetPlan::require_empty_worker_options`]), and an error
    /// when a worker reset fails or the batched result cannot be assembled. [`crate::env::vector::SyncVectorEnv`]
    /// reports these as [`GymnasiumError::VectorOperationError`] whose disposition states
    /// whether workers may have changed.
    fn reset(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<Self>>
    where
        Self: Sized;

    /// Step every worker with one batched action.
    ///
    /// # Errors
    ///
    /// Implementations return an error when a worker needs a reset or is closed, the batched
    /// actions cannot be split or are invalid, a worker step or autoreset fails, or the batched
    /// result cannot be assembled. [`crate::env::vector::SyncVectorEnv`] reports provider failures as
    /// [`GymnasiumError::VectorOperationError`] whose disposition states whether workers may
    /// have changed.
    fn step(&mut self, actions: Self::BatchedActionTensorLike) -> Result<VectorStepReturn<Self>>
    where
        Self: Sized;

    /// Render every worker. The default returns no outputs.
    ///
    /// # Errors
    ///
    /// Implementations return an error when a worker's render fails.
    fn render(&mut self) -> Result<Vec<RenderOutput>> {
        Ok(Vec::new())
    }

    /// Close every worker. The default does nothing.
    ///
    /// # Errors
    ///
    /// Implementations return an error when a worker's close fails.
    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}
