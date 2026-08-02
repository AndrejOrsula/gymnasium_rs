//! Experimental trajectory recording and interchange utilities.
//!
//! This module is intentionally a data boundary, not a replay buffer or trainer. It records
//! reset observations and transitions into owned episode batches so downstream crates can decide
//! how to sample, prioritize, shard, or train on them.

use crate::{
    backend::{DType, TensorLike},
    split_batched_tensor, Env, GymnasiumError, GymnasiumResult, Info, InfoValue, VectorEnv,
    VectorResetReturn, VectorStepInfoSource, VectorStepObservationSource, VectorStepReturn,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    marker::PhantomData,
    time::{SystemTime, UNIX_EPOCH},
};

#[cfg(feature = "arrow")]
mod arrow;
mod jsonl;
mod writer;

#[cfg(feature = "arrow")]
pub use arrow::{
    summarize_arrow_ipc, ArrowColumnSummary, ArrowIpcSummary, ArrowIpcTrajectoryWriter,
};
pub use jsonl::{JsonlTrajectoryReader, JsonlTrajectoryWriter};
pub use writer::TrajectoryWriter;

pub const DATASET_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
pub struct DatasetMetadata {
    name: String,
    env_id: String,
    gymnasium_rs_version: String,
    package_version: Option<String>,
    created_unix_seconds: u64,
    schema_version: u32,
    tags: BTreeMap<String, String>,
}

impl DatasetMetadata {
    #[must_use]
    pub fn new(name: impl Into<String>, env_id: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            env_id: env_id.into(),
            gymnasium_rs_version: env!("CARGO_PKG_VERSION").to_string(),
            package_version: None,
            created_unix_seconds: current_unix_seconds(),
            schema_version: DATASET_SCHEMA_VERSION,
            tags: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn with_package_version(mut self, version: impl Into<String>) -> Self {
        self.package_version = Some(version.into());
        self
    }

    #[must_use]
    pub fn with_tag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.tags.insert(key.into(), value.into());
        self
    }

    #[must_use]
    pub fn with_tags<I, K, V>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.tags.extend(
            tags.into_iter()
                .map(|(key, value)| (key.into(), value.into())),
        );
        self
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    #[must_use]
    pub fn gymnasium_rs_version(&self) -> &str {
        &self.gymnasium_rs_version
    }

    #[must_use]
    pub fn package_version(&self) -> Option<&str> {
        self.package_version.as_deref()
    }

    #[must_use]
    pub const fn created_unix_seconds(&self) -> u64 {
        self.created_unix_seconds
    }

    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[must_use]
    pub fn tags(&self) -> &BTreeMap<String, String> {
        &self.tags
    }
}

fn current_unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

#[derive(Clone, Copy, Debug, Default, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AutoResetMode {
    #[default]
    None,
    NextStep,
    SameStep,
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
pub struct RecorderOptions {
    info_filter: InfoFilter,
    auto_reset_mode: AutoResetMode,
    store_final_observation: bool,
}

impl Default for RecorderOptions {
    fn default() -> Self {
        Self {
            info_filter: InfoFilter::none(),
            auto_reset_mode: AutoResetMode::None,
            store_final_observation: true,
        }
    }
}

impl RecorderOptions {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_info_filter(mut self, filter: InfoFilter) -> Self {
        self.info_filter = filter;
        self
    }

    #[must_use]
    pub const fn with_auto_reset_mode(mut self, mode: AutoResetMode) -> Self {
        self.auto_reset_mode = mode;
        self
    }

    #[must_use]
    pub const fn with_store_final_observation(mut self, enabled: bool) -> Self {
        self.store_final_observation = enabled;
        self
    }

    #[must_use]
    pub const fn info_filter(&self) -> &InfoFilter {
        &self.info_filter
    }

    #[must_use]
    pub const fn auto_reset_mode(&self) -> AutoResetMode {
        self.auto_reset_mode
    }

    #[must_use]
    pub const fn store_final_observation(&self) -> bool {
        self.store_final_observation
    }
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
pub struct InfoFilter {
    key_paths: Option<BTreeSet<String>>,
    value_kinds: Option<BTreeSet<InfoValueKind>>,
}

impl InfoFilter {
    #[must_use]
    pub const fn all() -> Self {
        Self {
            key_paths: None,
            value_kinds: None,
        }
    }

    #[must_use]
    pub const fn none() -> Self {
        Self {
            key_paths: Some(BTreeSet::new()),
            value_kinds: Some(BTreeSet::new()),
        }
    }

    #[must_use]
    pub fn key_paths<I, S>(paths: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            key_paths: Some(paths.into_iter().map(Into::into).collect()),
            value_kinds: None,
        }
    }

    #[must_use]
    pub fn with_value_kinds<I>(mut self, kinds: I) -> Self
    where
        I: IntoIterator<Item = InfoValueKind>,
    {
        self.value_kinds = Some(kinds.into_iter().collect());
        self
    }

    #[must_use]
    pub fn filter(&self, info: &Info) -> Info {
        info.iter()
            .filter_map(|(key, value)| {
                let path = key.as_str();
                self.filter_value(path, value)
                    .map(|value| (key.clone(), value))
            })
            .collect()
    }

    fn filter_value(&self, path: &str, value: &InfoValue) -> Option<InfoValue> {
        if !self.path_allowed(path) {
            return None;
        }

        match value {
            InfoValue::Map(values) => {
                let filtered = values
                    .iter()
                    .filter_map(|(key, value)| {
                        let child_path = format!("{path}.{key}");
                        self.filter_value(&child_path, value)
                            .map(|value| (key.clone(), value))
                    })
                    .collect::<BTreeMap<_, _>>();

                if filtered.is_empty() && !self.kind_allowed(InfoValueKind::Map) {
                    None
                } else {
                    Some(InfoValue::Map(filtered))
                }
            }
            InfoValue::List(values) => {
                if !self.kind_allowed(InfoValueKind::List) {
                    return None;
                }
                Some(InfoValue::List(values.clone()))
            }
            _ if self.kind_allowed(InfoValueKind::from(value)) => Some(value.clone()),
            _ => None,
        }
    }

    fn path_allowed(&self, path: &str) -> bool {
        self.key_paths.as_ref().is_none_or(|paths| {
            paths.contains(path)
                || paths.iter().any(|allowed| {
                    allowed
                        .strip_prefix(path)
                        .is_some_and(|rest| rest.starts_with('.'))
                })
        })
    }

    fn kind_allowed(&self, kind: InfoValueKind) -> bool {
        self.value_kinds
            .as_ref()
            .is_none_or(|kinds| kinds.contains(&kind))
    }
}

#[derive(
    Clone, Copy, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq, PartialOrd, Ord,
)]
pub enum InfoValueKind {
    Null,
    Bool,
    I64,
    U64,
    F64,
    String,
    List,
    Map,
}

impl From<&InfoValue> for InfoValueKind {
    fn from(value: &InfoValue) -> Self {
        match value {
            InfoValue::Null => Self::Null,
            InfoValue::Bool(_) => Self::Bool,
            InfoValue::I64(_) => Self::I64,
            InfoValue::U64(_) => Self::U64,
            InfoValue::F64(_) => Self::F64,
            InfoValue::String(_) => Self::String,
            InfoValue::List(_) => Self::List,
            InfoValue::Map(_) => Self::Map,
        }
    }
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
pub struct TensorRecord<T> {
    shape: Vec<usize>,
    values: Vec<T>,
}

impl<T> TensorRecord<T>
where
    T: DType,
{
    pub fn from_tensor<A>(tensor: &A) -> GymnasiumResult<Self>
    where
        A: TensorLike<T>,
    {
        if !tensor.is_contiguous() {
            return Err(GymnasiumError::ValueError(
                "Cannot record non-contiguous tensor; call ensure_contiguous first".to_string(),
            ));
        }
        Ok(Self {
            shape: tensor.shape().into_owned(),
            values: tensor.to_vec().map_err(|err| {
                GymnasiumError::ValueError(format!("Cannot record tensor values: {err}"))
            })?,
        })
    }

    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[must_use]
    pub fn values(&self) -> &[T] {
        &self.values
    }

    pub fn into_tensor<A>(self) -> GymnasiumResult<A>
    where
        A: TensorLike<T>,
    {
        A::from_shape_vec(self.shape.as_slice(), self.values)
    }
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
pub struct ResetRecord<O> {
    observation: TensorRecord<O>,
    info: Info,
}

impl<O> ResetRecord<O> {
    #[must_use]
    pub const fn observation(&self) -> &TensorRecord<O> {
        &self.observation
    }

    #[must_use]
    pub const fn info(&self) -> &Info {
        &self.info
    }
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
pub struct Transition<O, A, R> {
    action: TensorRecord<A>,
    observation: TensorRecord<O>,
    reward: R,
    terminated: bool,
    truncated: bool,
    final_observation: Option<TensorRecord<O>>,
    info: Info,
}

#[derive(Clone, Copy, Debug)]
pub struct StepRecordRef<'a, OT, AT, R> {
    pub action: &'a AT,
    pub observation: &'a OT,
    pub reward: R,
    pub terminated: bool,
    pub truncated: bool,
    pub info: &'a Info,
}

impl<'a, OT, AT, R> StepRecordRef<'a, OT, AT, R> {
    #[must_use]
    pub const fn new(
        action: &'a AT,
        observation: &'a OT,
        reward: R,
        terminated: bool,
        truncated: bool,
        info: &'a Info,
    ) -> Self {
        Self {
            action,
            observation,
            reward,
            terminated,
            truncated,
            info,
        }
    }
}

impl<O, A, R> Transition<O, A, R> {
    #[must_use]
    pub const fn action(&self) -> &TensorRecord<A> {
        &self.action
    }

    #[must_use]
    pub const fn observation(&self) -> &TensorRecord<O> {
        &self.observation
    }

    #[must_use]
    pub const fn reward(&self) -> &R {
        &self.reward
    }

    #[must_use]
    pub const fn terminated(&self) -> bool {
        self.terminated
    }

    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }

    #[must_use]
    pub const fn final_observation(&self) -> Option<&TensorRecord<O>> {
        self.final_observation.as_ref()
    }

    #[must_use]
    pub const fn info(&self) -> &Info {
        &self.info
    }
}

/// Borrowed, algorithm-facing view of one recorded transition.
///
/// Unlike [`Transition`], this view exposes both the observation before the
/// action and the resulting observation. Both are borrowed from the episode;
/// constructing a view does not clone tensor storage.
#[derive(Clone, Copy, Debug)]
pub struct TransitionView<'a, O, A, R> {
    step_index: usize,
    observation: &'a TensorRecord<O>,
    action: &'a TensorRecord<A>,
    next_observation: &'a TensorRecord<O>,
    reward: &'a R,
    terminated: bool,
    truncated: bool,
    info: &'a Info,
}

impl<'a, O, A, R> TransitionView<'a, O, A, R> {
    /// Zero-based transition index within the episode.
    #[must_use]
    pub const fn step_index(&self) -> usize {
        self.step_index
    }

    /// Observation before the action was applied.
    #[must_use]
    pub const fn observation(&self) -> &'a TensorRecord<O> {
        self.observation
    }

    #[must_use]
    pub const fn action(&self) -> &'a TensorRecord<A> {
        self.action
    }

    /// Observation produced by the transition.
    ///
    /// For an autoreset transition this selects `final_observation`, when
    /// recorded, rather than a following episode's reset observation.
    #[must_use]
    pub const fn next_observation(&self) -> &'a TensorRecord<O> {
        self.next_observation
    }

    #[must_use]
    pub const fn reward(&self) -> &'a R {
        self.reward
    }

    #[must_use]
    pub const fn terminated(&self) -> bool {
        self.terminated
    }

    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }

    #[must_use]
    pub const fn info(&self) -> &'a Info {
        self.info
    }
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
pub struct Episode<O, A, R> {
    worker_index: Option<usize>,
    auto_reset_mode: AutoResetMode,
    reset: ResetRecord<O>,
    transitions: Vec<Transition<O, A, R>>,
}

impl<O, A, R> Episode<O, A, R> {
    #[must_use]
    pub const fn worker_index(&self) -> Option<usize> {
        self.worker_index
    }

    #[must_use]
    pub const fn auto_reset_mode(&self) -> AutoResetMode {
        self.auto_reset_mode
    }

    #[must_use]
    pub const fn reset(&self) -> &ResetRecord<O> {
        &self.reset
    }

    #[must_use]
    pub fn transitions(&self) -> &[Transition<O, A, R>] {
        &self.transitions
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.transitions.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.transitions.is_empty()
    }

    /// Borrow this episode in state/action/next-state form.
    #[must_use]
    pub const fn view(&self) -> EpisodeView<'_, O, A, R> {
        EpisodeView { episode: self }
    }
}

/// Borrowed view of a recorded episode.
#[derive(Clone, Copy, Debug)]
pub struct EpisodeView<'a, O, A, R> {
    episode: &'a Episode<O, A, R>,
}

impl<'a, O, A, R> EpisodeView<'a, O, A, R> {
    #[must_use]
    pub const fn worker_index(self) -> Option<usize> {
        self.episode.worker_index()
    }

    #[must_use]
    pub const fn auto_reset_mode(self) -> AutoResetMode {
        self.episode.auto_reset_mode()
    }

    #[must_use]
    pub const fn reset(self) -> &'a ResetRecord<O> {
        self.episode.reset()
    }

    /// Iterate over zero-copy state/action/next-state transition views.
    #[must_use]
    pub const fn transitions(self) -> TransitionViewIter<'a, O, A, R> {
        TransitionViewIter {
            episode: self.episode,
            next_index: 0,
        }
    }

    #[must_use]
    pub fn len(self) -> usize {
        self.episode.len()
    }

    #[must_use]
    pub fn is_empty(self) -> bool {
        self.episode.is_empty()
    }
}

impl<'a, O, A, R> IntoIterator for EpisodeView<'a, O, A, R> {
    type IntoIter = TransitionViewIter<'a, O, A, R>;
    type Item = TransitionView<'a, O, A, R>;

    fn into_iter(self) -> Self::IntoIter {
        self.transitions()
    }
}

/// Iterator returned by [`EpisodeView::transitions`].
#[derive(Clone, Debug)]
pub struct TransitionViewIter<'a, O, A, R> {
    episode: &'a Episode<O, A, R>,
    next_index: usize,
}

impl<'a, O, A, R> Iterator for TransitionViewIter<'a, O, A, R> {
    type Item = TransitionView<'a, O, A, R>;

    fn next(&mut self) -> Option<Self::Item> {
        let step_index = self.next_index;
        let transition = self.episode.transitions.get(step_index)?;
        let observation = if step_index == 0 {
            self.episode.reset.observation()
        } else {
            self.episode.transitions[step_index - 1].observation()
        };
        let next_observation = transition
            .final_observation()
            .unwrap_or_else(|| transition.observation());
        self.next_index += 1;

        Some(TransitionView {
            step_index,
            observation,
            action: transition.action(),
            next_observation,
            reward: transition.reward(),
            terminated: transition.terminated(),
            truncated: transition.truncated(),
            info: transition.info(),
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.episode.len().saturating_sub(self.next_index);
        (remaining, Some(remaining))
    }
}

impl<O, A, R> ExactSizeIterator for TransitionViewIter<'_, O, A, R> {}
impl<O, A, R> std::iter::FusedIterator for TransitionViewIter<'_, O, A, R> {}

impl<'a, O, A, R> IntoIterator for &'a Episode<O, A, R> {
    type IntoIter = TransitionViewIter<'a, O, A, R>;
    type Item = TransitionView<'a, O, A, R>;

    fn into_iter(self) -> Self::IntoIter {
        self.view().transitions()
    }
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
pub struct TrajectoryBatch<O, A, R> {
    metadata: DatasetMetadata,
    episodes: Vec<Episode<O, A, R>>,
}

impl<O, A, R> TrajectoryBatch<O, A, R> {
    #[must_use]
    pub const fn new(metadata: DatasetMetadata, episodes: Vec<Episode<O, A, R>>) -> Self {
        Self { metadata, episodes }
    }

    #[must_use]
    pub const fn metadata(&self) -> &DatasetMetadata {
        &self.metadata
    }

    #[must_use]
    pub fn episodes(&self) -> &[Episode<O, A, R>] {
        &self.episodes
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Episode<O, A, R>> {
        self.episodes.iter()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.episodes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.episodes.is_empty()
    }
}

impl<'a, O, A, R> IntoIterator for &'a TrajectoryBatch<O, A, R> {
    type IntoIter = std::slice::Iter<'a, Episode<O, A, R>>;
    type Item = &'a Episode<O, A, R>;

    fn into_iter(self) -> Self::IntoIter {
        self.episodes.iter()
    }
}

#[derive(Clone, Debug)]
pub struct ScalarTrajectoryRecorder<E>
where
    E: Env,
{
    inner: WorkerTrajectoryRecorder<E::DType, E::ActionDType, E::RewardType>,
    _env: PhantomData<E>,
}

impl<E> Default for ScalarTrajectoryRecorder<E>
where
    E: Env<InfoType = Info>,
{
    fn default() -> Self {
        Self::new(RecorderOptions::default())
    }
}

impl<E> ScalarTrajectoryRecorder<E>
where
    E: Env<InfoType = Info>,
{
    #[must_use]
    pub fn new(options: RecorderOptions) -> Self {
        Self {
            inner: WorkerTrajectoryRecorder::new(None, options),
            _env: PhantomData,
        }
    }

    pub fn record_reset(
        &mut self,
        observation: &E::TensorLike,
        info: &Info,
    ) -> GymnasiumResult<()> {
        self.inner.record_reset(observation, info)
    }

    pub fn record_step(
        &mut self,
        action: &E::ActionTensorLike,
        observation: &E::TensorLike,
        reward: E::RewardType,
        terminated: bool,
        truncated: bool,
        info: &Info,
    ) -> GymnasiumResult<()> {
        self.inner
            .record_step(action, observation, reward, terminated, truncated, info)
    }

    #[must_use]
    pub fn completed_episodes(&self) -> &[Episode<E::DType, E::ActionDType, E::RewardType>] {
        self.inner.completed_episodes()
    }

    pub fn take_completed(&mut self) -> Vec<Episode<E::DType, E::ActionDType, E::RewardType>> {
        self.inner.take_completed()
    }

    #[must_use]
    pub fn into_trajectory_batch(
        self,
        metadata: DatasetMetadata,
    ) -> TrajectoryBatch<E::DType, E::ActionDType, E::RewardType> {
        self.inner.into_trajectory_batch(metadata)
    }
}

#[derive(Clone, Debug)]
pub struct VectorTrajectoryRecorder<O, A, R> {
    workers: Vec<WorkerTrajectoryRecorder<O, A, R>>,
}

impl<O, A, R> VectorTrajectoryRecorder<O, A, R>
where
    O: DType,
    A: DType,
    R: Copy,
{
    #[must_use]
    pub fn new(num_workers: usize, options: RecorderOptions) -> Self {
        Self {
            workers: (0..num_workers)
                .map(|worker_index| {
                    WorkerTrajectoryRecorder::new(Some(worker_index), options.clone())
                })
                .collect(),
        }
    }

    pub fn record_reset<V>(&mut self, env: &V, reset: &VectorResetReturn<V>) -> GymnasiumResult<()>
    where
        V: VectorEnv<DType = O>,
    {
        let num_workers = self.workers.len();
        if env.num_envs() != num_workers {
            return Err(GymnasiumError::ValueError(format!(
                "Vector recorder owns {num_workers} worker(s), but the producer owns {}",
                env.num_envs()
            )));
        }
        reset.validate_for(env)?;

        let observations = split_recorder_batched_tensor::<O, V::BatchedTensorLike>(
            "reset observations",
            &reset.observations,
            num_workers,
        )?;
        let infos = reset.infos.to_infos();

        let prepared_resets = (0..num_workers)
            .filter(|&worker_index| reset.reset_mask[worker_index])
            .map(|worker_index| {
                self.workers[worker_index]
                    .stage_reset(&observations[worker_index], &infos[worker_index])
                    .map(|reset| (worker_index, reset))
            })
            .collect::<GymnasiumResult<Vec<_>>>()?;

        for (worker_index, reset) in prepared_resets {
            self.workers[worker_index].commit_reset(reset);
        }

        Ok(())
    }

    pub fn record_worker_reset<T>(
        &mut self,
        worker_index: usize,
        observation: &T,
        info: &Info,
    ) -> GymnasiumResult<()>
    where
        T: TensorLike<O>,
    {
        let worker = self.worker_mut(worker_index)?;
        let reset = worker.stage_reset(observation, info)?;
        worker.commit_reset(reset);
        Ok(())
    }

    pub fn record_step<V>(
        &mut self,
        env: &V,
        actions: &V::BatchedActionTensorLike,
        step: &VectorStepReturn<V>,
    ) -> GymnasiumResult<()>
    where
        V: VectorEnv<DType = O, ActionDType = A, RewardType = R>,
    {
        let num_workers = self.workers.len();
        if env.num_envs() != num_workers {
            return Err(GymnasiumError::ValueError(format!(
                "Vector recorder owns {num_workers} worker(s), but the producer owns {}",
                env.num_envs()
            )));
        }
        let worker_steps = step.worker_steps_for(env)?;

        let actions = split_recorder_batched_tensor::<A, V::BatchedActionTensorLike>(
            "actions",
            actions,
            num_workers,
        )?;
        let observations = split_recorder_batched_tensor::<O, V::BatchedTensorLike>(
            "step observations",
            &step.observations,
            num_workers,
        )?;
        let final_observations = if step.final_observation_mask.iter().any(|value| *value) {
            let final_observations = step.final_observations.as_ref().ok_or_else(|| {
                GymnasiumError::ValueError(
                    "final_observation_mask contains true but final_observations is missing"
                        .to_string(),
                )
            })?;
            Some(split_recorder_batched_tensor::<O, V::BatchedTensorLike>(
                "final observations",
                final_observations,
                num_workers,
            )?)
        } else {
            None
        };
        let infos = step.infos.to_infos();
        let final_infos = step.final_infos.to_infos();
        let mut prepared_operations = Vec::with_capacity(num_workers);

        for (worker_index, worker_step) in worker_steps.into_iter().enumerate() {
            let mut worker_operations = Vec::with_capacity(2);

            if worker_step.records_transition() {
                let observation_source =
                    worker_step.transition_observation_source().ok_or_else(|| {
                        GymnasiumError::ValueError(format!(
                            "worker {worker_index} has no transition observation source"
                        ))
                    })?;
                let observation = match observation_source {
                    VectorStepObservationSource::Observations => &observations[worker_index],
                    VectorStepObservationSource::FinalObservations => final_observations
                        .as_ref()
                        .and_then(|observations| observations.get(worker_index))
                        .ok_or_else(|| {
                            GymnasiumError::ValueError(format!(
                                "worker {worker_index} needs a final observation"
                            ))
                        })?,
                };
                let info_source = worker_step.transition_info_source().ok_or_else(|| {
                    GymnasiumError::ValueError(format!(
                        "worker {worker_index} has no transition info source"
                    ))
                })?;
                let info = match info_source {
                    VectorStepInfoSource::Infos => &infos[worker_index],
                    VectorStepInfoSource::FinalInfos => &final_infos[worker_index],
                };

                let transition = self.workers[worker_index].stage_step(StepRecordRef::new(
                    &actions[worker_index],
                    observation,
                    step.rewards[worker_index],
                    worker_step.terminated(),
                    worker_step.truncated(),
                    info,
                ))?;
                worker_operations.push(PreparedWorkerOperation::Step(transition));
            }

            if worker_step.records_reset() {
                let observation = observations.get(worker_index).ok_or_else(|| {
                    GymnasiumError::ValueError(format!(
                        "worker {worker_index} has no reset observation"
                    ))
                })?;
                let info = infos.get(worker_index).ok_or_else(|| {
                    GymnasiumError::ValueError(format!("worker {worker_index} has no reset info"))
                })?;
                let reset = self.workers[worker_index].stage_reset(observation, info)?;
                worker_operations.push(PreparedWorkerOperation::Reset(reset));
            }

            prepared_operations.push((worker_index, worker_operations));
        }

        for (worker_index, operations) in prepared_operations {
            let worker = &mut self.workers[worker_index];
            for operation in operations {
                worker.commit(operation);
            }
        }

        Ok(())
    }

    pub fn record_worker_step<OT, AT>(
        &mut self,
        worker_index: usize,
        step: StepRecordRef<'_, OT, AT, R>,
    ) -> GymnasiumResult<()>
    where
        OT: TensorLike<O>,
        AT: TensorLike<A>,
    {
        let worker = self.worker_mut(worker_index)?;
        let transition = worker.stage_step(step)?;
        worker.commit(PreparedWorkerOperation::Step(transition));
        Ok(())
    }

    pub fn completed_episodes(&self) -> impl Iterator<Item = &Episode<O, A, R>> {
        self.workers
            .iter()
            .flat_map(WorkerTrajectoryRecorder::completed_episodes)
    }

    pub fn take_completed(&mut self) -> Vec<Episode<O, A, R>> {
        self.workers
            .iter_mut()
            .flat_map(WorkerTrajectoryRecorder::take_completed)
            .collect()
    }

    #[must_use]
    pub fn into_trajectory_batch(self, metadata: DatasetMetadata) -> TrajectoryBatch<O, A, R> {
        TrajectoryBatch::new(
            metadata,
            self.workers
                .into_iter()
                .flat_map(WorkerTrajectoryRecorder::into_completed_episodes)
                .collect(),
        )
    }

    fn worker_mut(
        &mut self,
        worker_index: usize,
    ) -> GymnasiumResult<&mut WorkerTrajectoryRecorder<O, A, R>> {
        let worker_count = self.workers.len();
        self.workers.get_mut(worker_index).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Worker index {worker_index} is outside the vector recorder with {} workers",
                worker_count
            ))
        })
    }
}

fn split_recorder_batched_tensor<A, T>(
    field: &str,
    tensor: &T,
    num_workers: usize,
) -> GymnasiumResult<Vec<T>>
where
    A: DType,
    T: TensorLike<A>,
{
    let shape = tensor.shape();
    let Some((&leading_dim, single_shape)) = shape.as_ref().split_first() else {
        return Err(GymnasiumError::ValueError(format!(
            "{field} must have a leading worker dimension"
        )));
    };
    if leading_dim != num_workers {
        return Err(GymnasiumError::ValueError(format!(
            "{field} must have leading worker dimension {num_workers}, got {leading_dim}"
        )));
    }
    split_batched_tensor::<A, T>(tensor, num_workers, single_shape)
}

enum PreparedWorkerOperation<O, A, R> {
    Reset(ResetRecord<O>),
    Step(Transition<O, A, R>),
}

#[derive(Clone, Debug)]
struct WorkerTrajectoryRecorder<O, A, R> {
    worker_index: Option<usize>,
    options: RecorderOptions,
    current: Option<Episode<O, A, R>>,
    completed: Vec<Episode<O, A, R>>,
}

impl<O, A, R> WorkerTrajectoryRecorder<O, A, R>
where
    O: DType,
    A: DType,
    R: Copy,
{
    fn new(worker_index: Option<usize>, options: RecorderOptions) -> Self {
        Self {
            worker_index,
            options,
            current: None,
            completed: Vec::new(),
        }
    }

    fn record_reset<T>(&mut self, observation: &T, info: &Info) -> GymnasiumResult<()>
    where
        T: TensorLike<O>,
    {
        let reset = self.stage_reset(observation, info)?;
        self.commit_reset(reset);
        Ok(())
    }

    fn stage_reset<T>(&self, observation: &T, info: &Info) -> GymnasiumResult<ResetRecord<O>>
    where
        T: TensorLike<O>,
    {
        Ok(ResetRecord {
            observation: TensorRecord::from_tensor(observation)?,
            info: self.options.info_filter.filter(info),
        })
    }

    fn commit_reset(&mut self, reset: ResetRecord<O>) {
        if let Some(episode) = self.current.take() {
            self.completed.push(episode);
        }

        self.current = Some(Episode {
            worker_index: self.worker_index,
            auto_reset_mode: self.options.auto_reset_mode,
            reset,
            transitions: Vec::new(),
        });
    }

    fn record_step<OT, AT>(
        &mut self,
        action: &AT,
        observation: &OT,
        reward: R,
        terminated: bool,
        truncated: bool,
        info: &Info,
    ) -> GymnasiumResult<()>
    where
        OT: TensorLike<O>,
        AT: TensorLike<A>,
    {
        let transition = self.stage_step(StepRecordRef::new(
            action,
            observation,
            reward,
            terminated,
            truncated,
            info,
        ))?;
        self.commit(PreparedWorkerOperation::Step(transition));
        Ok(())
    }

    fn stage_step<OT, AT>(
        &self,
        step: StepRecordRef<'_, OT, AT, R>,
    ) -> GymnasiumResult<Transition<O, A, R>>
    where
        OT: TensorLike<O>,
        AT: TensorLike<A>,
    {
        let observation = TensorRecord::from_tensor(step.observation)?;
        let final_observation =
            if self.options.store_final_observation && (step.terminated || step.truncated) {
                Some(observation.clone())
            } else {
                None
            };
        let transition = Transition {
            action: TensorRecord::from_tensor(step.action)?,
            observation,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
            final_observation,
            info: self.options.info_filter.filter(step.info),
        };

        if self.current.is_none() {
            return Err(GymnasiumError::EnvLifecycleError(
                "Cannot record a transition before recording a reset observation".to_string(),
            ));
        }

        Ok(transition)
    }

    fn commit(&mut self, operation: PreparedWorkerOperation<O, A, R>) {
        match operation {
            PreparedWorkerOperation::Reset(reset) => self.commit_reset(reset),
            PreparedWorkerOperation::Step(transition) => self.commit_step(transition),
        }
    }

    fn commit_step(&mut self, transition: Transition<O, A, R>) {
        let done = transition.terminated || transition.truncated;
        self.current
            .as_mut()
            .expect("staged transition requires an active episode")
            .transitions
            .push(transition);

        if done {
            let episode = self
                .current
                .take()
                .expect("staged transition left an active episode");
            self.completed.push(episode);
        }
    }

    fn completed_episodes(&self) -> &[Episode<O, A, R>] {
        &self.completed
    }

    fn take_completed(&mut self) -> Vec<Episode<O, A, R>> {
        std::mem::take(&mut self.completed)
    }

    fn into_completed_episodes(mut self) -> Vec<Episode<O, A, R>> {
        if let Some(episode) = self.current.take() {
            self.completed.push(episode);
        }
        self.completed
    }

    fn into_trajectory_batch(self, metadata: DatasetMetadata) -> TrajectoryBatch<O, A, R> {
        TrajectoryBatch::new(metadata, self.into_completed_episodes())
    }
}
