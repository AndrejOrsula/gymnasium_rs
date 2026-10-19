//! Vectorized environment contracts: the [`VectorEnv`] trait, its typed
//! reset/step return values, per-worker step classification, batched spaces,
//! and tensor batching/splitting.
//!
//! # Private seam map
//!
//! The vector runtime's cross-cutting concerns each have ONE private owner:
//!
//! - `validation` — the single coherence rule set for vector returns and reset
//!   plans: [`VectorResetOptions::resolve`]/[`VectorResetPlan`] reset-mask and
//!   worker-option validation, [`VectorResetReturn`]/[`VectorStepReturn`]
//!   structural and producer validation, per-worker
//!   [`VectorWorkerStep`] classification, and the vector worker/operation
//!   error constructors. [`SyncVectorEnv`] and the vector wrappers prove
//!   their returns through this one owner; other implementations, such as the
//!   native catalog batches, build their returns directly, and
//!   [`check_vector_env`] checks any implementation.
//! - `autoreset` — the shared autoreset state machine:
//!   [`SyncVectorEnv`]'s per-worker lifecycle states, next-step/same-step
//!   reset scheduling, poison/close bookkeeping, and in-place recovery rules.
//!
//! Native `async_env` transports provider calls to persistent workers and feeds their replies
//! through that same state machine; admission and publication remain on the caller.
//!
//! This module keeps the public contract types. Public helpers live in
//! sibling files and are re-exported here: `batch_space` holds the
//! [`BatchSpace`] batched space, `checker` the [`check_vector_env`]
//! conformance checker, and `batching` the
//! [`batch_tensors`]/[`split_batched_tensor`] tensor layout owners.

use std::collections::BTreeMap;

use super::{RenderOutput, ResetOptions};
use crate::{
    GymnasiumError, Info, InfoValue, Result, Space,
    backend::{DType, TensorLike},
};

#[cfg(not(target_arch = "wasm32"))]
mod async_env;
mod autoreset;
mod batch_space;
mod batching;
mod checker;
mod validation;

#[cfg(not(target_arch = "wasm32"))]
pub use async_env::AsyncVectorEnv;
pub use autoreset::SyncVectorEnv;
pub use batch_space::BatchSpace;
pub use batching::{batch_tensors, split_batched_tensor};
pub use checker::{check_vector_env, check_vector_env_with_factory};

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
    base_seed: Option<u64>,
}

impl VectorResetOptions {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            reset_mask: None,
            worker_options: None,
            base_seed: None,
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

    #[must_use]
    pub fn worker_options(&self) -> Option<&[ResetOptions]> {
        self.worker_options.as_deref()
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
    /// Workers whose episode ended (terminated or truncated) on this step.
    pub final_observation_mask: Vec<bool>,
    /// Present exactly when any [`Self::final_observation_mask`] entry is true. Masked rows hold
    /// the terminal observations. [`SyncVectorEnv`] fills them in every autoreset mode: under
    /// `SameStep` they differ from the reset rows in [`Self::observations`], while under
    /// `NextStep` and `Disabled` they copy the terminal rows already there. Unmasked rows copy
    /// [`Self::observations`]. Gymnasium returns final observations only under `SameStep`.
    pub final_observations: Option<V::BatchedTensorLike>,
    /// Terminal-step infos of the masked workers; under `NextStep` and `Disabled`
    /// [`SyncVectorEnv`] also returns them in [`Self::infos`].
    pub final_infos: VectorInfo,
}

// Manual impls bound only the stored associated types, not the vector environment itself.
impl<V: VectorEnv> std::fmt::Debug for VectorResetReturn<V>
where
    V::BatchedTensorLike: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorResetReturn")
            .field("observations", &self.observations)
            .field("infos", &self.infos)
            .field("reset_mask", &self.reset_mask)
            .finish()
    }
}

impl<V: VectorEnv> std::fmt::Debug for VectorStepReturn<V>
where
    V::BatchedTensorLike: std::fmt::Debug,
    V::RewardType: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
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
    ///
    /// # Errors
    ///
    /// Implementations return an error, before touching any worker, when
    /// [`VectorResetOptions::resolve`] rejects `options` or a worker option is unsupported
    /// (for example through [`VectorResetPlan::require_empty_worker_options`]), and an error
    /// when a worker reset fails or the batched result cannot be assembled. [`SyncVectorEnv`]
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
    /// result cannot be assembled. [`SyncVectorEnv`] reports provider failures as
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_infos_requires_exact_worker_width() {
        let mut first = Info::new();
        first.insert("value", 1_u64);
        let vector_info = VectorInfo::from_optional_infos(2, [Some(first), None])
            .expect("matching optional-info width must be accepted");
        assert_eq!(vector_info.num_envs(), 2);
        assert_eq!(
            vector_info.get("value"),
            Some([Some(InfoValue::U64(1)), None].as_slice())
        );

        for infos in [
            vec![Some(Info::new())],
            vec![Some(Info::new()), None, Some(Info::new())],
        ] {
            let error = VectorInfo::from_optional_infos(2, infos)
                .expect_err("a width mismatch must be rejected");
            assert!(matches!(error, GymnasiumError::ValueError(_)));
        }
    }
}
