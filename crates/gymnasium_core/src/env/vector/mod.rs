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
//!   error constructors. Every implementation (the sync wrapper here, native
//!   catalog vectors, resident adapters) proves its returns through this one
//!   owner.
//! - `autoreset` — the synchronous autoreset state machine:
//!   [`SyncVectorEnv`]'s per-worker lifecycle states, next-step/same-step
//!   reset scheduling, poison/close bookkeeping, and in-place recovery rules.
//!
//! This module keeps the public contract types, the [`BatchSpace`] batched
//! space, the [`check_vector_env`] conformance checker, and the
//! [`batch_tensors`]/[`split_batched_tensor`] tensor layout owners.

use rand::{rngs::StdRng, SeedableRng};
use std::collections::BTreeMap;

use super::{CheckOptions, CheckReport, EnvCheckMode, RenderOutput, ResetOptions};
use crate::{
    backend::{DType, TensorLike},
    space::{try_reserve_space, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform, SpaceSemantics},
    GymnasiumError, Info, InfoValue, Result, Space,
};

mod autoreset;
mod validation;

pub use autoreset::SyncVectorEnv;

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

        let single_shape = single.fixed_tensor_shape().map_err(|issue| {
            GymnasiumError::SpaceError(format!(
                "BatchSpace::new cannot batch a space without a fixed tensor shape: {issue}"
            ))
        })?;
        let shape_capacity = single_shape.len().checked_add(1).ok_or_else(|| {
            GymnasiumError::ValueError(
                "Cannot represent a batched shape with this tensor rank".to_string(),
            )
        })?;
        let mut shape = try_reserve_space(shape_capacity, "a BatchSpace shape")?;
        shape.push(num_envs);
        shape.extend_from_slice(single_shape);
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

    fn semantics(&self) -> SpaceSemantics<A> {
        SpaceSemantics::Batch {
            shape: self.shape.clone(),
            single: Box::new(self.single.semantics()),
        }
    }

    fn matches_semantics(&self, other: &SpaceSemantics<A>) -> bool {
        match other {
            SpaceSemantics::Shape { .. } => true,
            SpaceSemantics::Batch { shape, single } => {
                self.shape == *shape
                    && single.matches_tensor_shape(self.single.shape())
                    && self.single.matches_semantics(single)
            }
            _ => false,
        }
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

        // Fast path: validate each worker over a borrowed run of the batch. The
        // previous route split the batch into `num_envs` owned tensors purely so
        // the single space could be asked about each one, copying the whole batch
        // on every check. A detected read failure or storage mismatch is final for this
        // check; only an unavailable borrowed path may fall through to the owned route.
        let single_shape = &self.shape[1..];
        // `split_batched_tensor` rejects a non-contiguous batch outright, so the
        // borrowed route must refuse one too rather than validating elements in
        // memory order.
        if value.is_contiguous() {
            if let Ok(single_len) = num_elements(single_shape) {
                if single_len != 0 {
                    let expected_total = self.num_envs.checked_mul(single_len);
                    let borrowed = value.with_host_read(|values| {
                        if Some(values.len()) != expected_total {
                            return None;
                        }
                        Some(
                            values
                                .chunks(single_len)
                                .enumerate()
                                .find_map(|(worker_index, chunk)| {
                                    self.single.check_batched_values(chunk).issue().map(|_| {
                                        SpaceCheck::Invalid(SpaceCheckIssue::InvalidValue {
                                            index: worker_index,
                                        })
                                    })
                                })
                                .unwrap_or(SpaceCheck::Valid),
                        )
                    });
                    match borrowed {
                        Ok(Some(Some(check))) => return check,
                        Ok(Some(None)) | Err(_) => {
                            return SpaceCheck::Invalid(SpaceCheckIssue::Rejected);
                        }
                        Ok(None) => {}
                    }
                }
            }
        }

        let Ok(worker_values) = split_batched_tensor::<A, T>(value, self.num_envs, single_shape)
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

    /// A batch is unbounded exactly when its single space is: delegate and re-batch, preserving
    /// `num_envs` and the leading vector dimension.
    fn unbounded_like(&self) -> Option<Self> {
        let single = self.single.unbounded_like()?;
        Self::new::<A, T>(single, self.num_envs).ok()
    }
}

impl<A, T, S> SpaceSampleUniform<A, T> for BatchSpace<S>
where
    A: DType,
    T: TensorLike<A>,
    S: SpaceSampleUniform<A, T>,
{
    fn sample(&self, rng: &mut StdRng) -> Result<T> {
        let mut worker_values = try_reserve_space(self.num_envs, "BatchSpace worker samples")?;
        for _ in 0..self.num_envs {
            worker_values.push(self.single.sample(rng)?);
        }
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

/// Exercise vector lifecycle and complete reset/step return contracts with sampled actions.
///
/// The initial reset requests every worker and must acknowledge each one. A failed or invalid
/// reset skips normal stepping/rendering; a failed or invalid step skips normal rendering.
/// Samples rejected by the action space are never passed to the environment. Close is attempted
/// before strict-mode failure, and post-close rejection is probed only after successful close.
/// These destructive probes do not recover provider state or contain arbitrary provider panics.
pub fn check_vector_env<V>(env: &mut V, options: CheckOptions) -> Result<CheckReport>
where
    V: VectorEnv,
    V::BatchedActionSpace: SpaceSampleUniform<V::ActionDType, V::BatchedActionTensorLike>,
{
    use validation::VectorReturnValidationError;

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

    let reset_valid = match env.reset(VectorResetOptions::new()) {
        Ok(reset) => match reset.validate_with_diagnostics(env, env.batched_observation_space()) {
            Ok(()) => {
                let full_reset = reset.reset_mask.iter().all(|reset| *reset);
                if !full_reset {
                    report.push("reset_mask", "full reset did not acknowledge every worker");
                }
                full_reset
            }
            Err(error) => {
                let check = match &error {
                    VectorReturnValidationError::Lengths(_) => "reset_lengths",
                    VectorReturnValidationError::Observations(_) => "reset_observation_space",
                    VectorReturnValidationError::Contract(_) => "reset_contract",
                };
                report.push(
                    check,
                    format!("invalid reset return: {}", error.into_error()),
                );
                false
            }
        },
        Err(err) => {
            report.push("reset", format!("reset failed: {err}"));
            false
        }
    };

    let mut can_render = reset_valid;
    if reset_valid {
        if let Ok(action) = sample_vector_action(env, &mut rng, &mut report, "sample_after_reset") {
            match env.step(action) {
                Ok(step) => {
                    if let Err(error) =
                        step.validate_with_diagnostics(env, env.batched_observation_space())
                    {
                        let check = match &error {
                            VectorReturnValidationError::Lengths(_) => "step_lengths",
                            VectorReturnValidationError::Observations(_) => {
                                "step_observation_space"
                            }
                            VectorReturnValidationError::Contract(_) => "step_contract",
                        };
                        report.push(
                            check,
                            format!("invalid step return: {}", error.into_error()),
                        );
                        can_render = false;
                    }
                }
                Err(err) => {
                    report.push("step_after_reset", format!("step failed: {err}"));
                    can_render = false;
                }
            }
        }
    }

    if can_render {
        if let Err(err) = env.render() {
            report.push("render", format!("render failed: {err}"));
        }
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
        return Err(GymnasiumError::SpaceError(issue.to_string()));
    }

    Ok(action)
}

pub fn batch_tensors<'a, A, T>(tensors: impl IntoIterator<Item = &'a T>) -> Result<T>
where
    A: DType,
    T: TensorLike<A> + 'a,
{
    let mut tensors = tensors.into_iter();
    let (minimum_tensor_count, maximum_tensor_count) = tensors.size_hint();
    let first = tensors.next().ok_or_else(|| {
        GymnasiumError::ValueError("Cannot batch an empty tensor collection".to_string())
    })?;
    let single_shape = first.shape().into_owned();
    let shape_capacity = single_shape.len().checked_add(1).ok_or_else(|| {
        GymnasiumError::ValueError(
            "Cannot represent a batched shape with this tensor rank".to_string(),
        )
    })?;
    let mut shape = try_reserve_space(shape_capacity, "a batched tensor shape")?;
    shape.push(0);
    shape.extend_from_slice(single_shape.as_slice());
    let single_len = num_elements(single_shape.as_slice())?;
    if minimum_tensor_count.checked_mul(single_len).is_none() {
        return Err(GymnasiumError::SpaceError(format!(
            "Batched tensor element count overflows usize ({minimum_tensor_count} * {single_len})"
        )));
    }
    // A finite upper bound is a trusted capacity hint, not a substitute for the per-worker
    // checks below: iterators may yield fewer entries, and a malformed tensor must still report
    // its worker-specific error in the incremental loop. If the hint's total overflows, leave
    // capacity growth to those incremental fallible reservations so a smaller actual iterator
    // can still succeed.
    let mut values = Vec::new();
    let mut upper_capacity_reserved = false;
    let mut worker_count = 0usize;

    for tensor in std::iter::once(first).chain(tensors) {
        let worker_index = worker_count;
        worker_count = worker_count.checked_add(1).ok_or_else(|| {
            GymnasiumError::SpaceError("Batched tensor worker count overflows usize".to_string())
        })?;
        if tensor.shape().as_ref() != single_shape.as_slice() {
            return Err(GymnasiumError::ValueError(format!(
                "Cannot batch tensor for worker {worker_index}: expected shape {:?}, got {:?}",
                single_shape.as_slice(),
                tensor.shape()
            )));
        }
        if !tensor.is_contiguous() {
            return Err(GymnasiumError::ValueError(format!(
                "Cannot batch non-contiguous tensor for worker {worker_index}"
            )));
        }
        if !upper_capacity_reserved {
            if let Some(capacity) =
                maximum_tensor_count.and_then(|tensor_count| tensor_count.checked_mul(single_len))
            {
                values.try_reserve_exact(capacity).map_err(|error| {
                    GymnasiumError::ValueError(format!(
                        "Cannot reserve {capacity} values for batched tensor: {error}"
                    ))
                })?;
            }
            upper_capacity_reserved = true;
        }
        values.try_reserve_exact(single_len).map_err(|error| {
            GymnasiumError::ValueError(format!(
                "Cannot reserve {single_len} values for batched tensor worker {worker_index}: {error}"
            ))
        })?;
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

    shape[0] = worker_count;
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
    let shape_capacity = single_shape.len().checked_add(1).ok_or_else(|| {
        GymnasiumError::ValueError(
            "Cannot represent a batched shape with this tensor rank".to_string(),
        )
    })?;
    let mut expected_shape = try_reserve_space(shape_capacity, "a split batched tensor shape")?;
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
    let total_len = num_envs.checked_mul(single_len).ok_or_else(|| {
        GymnasiumError::SpaceError(format!(
            "Batched tensor element count overflows usize ({} * {single_len})",
            num_envs
        ))
    })?;
    let mut workers = try_reserve_space(num_envs, "split batched tensor outputs")?;

    // Borrowed-host fast path: carve the per-worker chunks directly out of the backend's storage,
    // paying one copy per chunk instead of a whole-tensor export plus a per-chunk copy. Tensor
    // construction deliberately happens after the provider guard is released. `Ok(None)` = no
    // sound borrowed path (owned export below); `Err` propagates.
    let borrowed_chunks = tensor
        .with_host_read(|view| {
            if view.len() != total_len {
                return Err(GymnasiumError::ValueError(format!(
                    "Batched tensor has wrong element count: expected {}, got {}",
                    total_len,
                    view.len()
                )));
            }
            let mut chunks = try_reserve_space(num_envs, "split batched tensor chunks")?;
            if single_len == 0 {
                chunks.resize_with(num_envs, Vec::new);
            } else {
                for chunk in view.chunks(single_len) {
                    let mut values =
                        try_reserve_space(chunk.len(), "a split batched tensor chunk")?;
                    values.extend_from_slice(chunk);
                    chunks.push(values);
                }
            }
            Ok(chunks)
        })
        .map_err(|err| {
            GymnasiumError::ValueError(format!("Batched tensor values are not available: {err}"))
        })?;
    if let Some(chunks) = borrowed_chunks {
        for chunk in chunks? {
            workers.push(T::from_shape_vec(single_shape, chunk)?);
        }
        return Ok(workers);
    }

    let values = tensor.to_vec().map_err(|err| {
        GymnasiumError::ValueError(format!("Batched tensor values are not available: {err}"))
    })?;
    if values.len() != total_len {
        return Err(GymnasiumError::ValueError(format!(
            "Batched tensor has wrong element count: expected {}, got {}",
            total_len,
            values.len()
        )));
    }

    if single_len == 0 {
        for _ in 0..num_envs {
            workers.push(T::from_shape_vec(single_shape, Vec::new())?);
        }
        return Ok(workers);
    }

    for chunk in values.chunks(single_len) {
        let mut chunk_values = try_reserve_space(chunk.len(), "a split batched tensor chunk")?;
        chunk_values.extend_from_slice(chunk);
        workers.push(T::from_shape_vec(single_shape, chunk_values)?);
    }
    Ok(workers)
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
