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
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Write},
    marker::PhantomData,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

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

    pub fn record_reset<V>(&mut self, reset: &VectorResetReturn<V>) -> GymnasiumResult<()>
    where
        V: VectorEnv<DType = O>,
    {
        self.validate_worker_len("reset_mask", reset.reset_mask.len())?;
        self.validate_worker_len("reset infos", reset.infos.num_envs())?;

        let observations = split_recorder_batched_tensor::<O, V::BatchedTensorLike>(
            "reset observations",
            &reset.observations,
            self.workers.len(),
        )?;
        let infos = reset.infos.to_infos();

        for worker_index in 0..self.workers.len() {
            if reset.reset_mask[worker_index] {
                self.record_worker_reset(
                    worker_index,
                    &observations[worker_index],
                    &infos[worker_index],
                )?;
            }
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
        self.worker_mut(worker_index)?
            .record_reset(observation, info)
    }

    pub fn record_step<V>(
        &mut self,
        actions: &V::BatchedActionTensorLike,
        step: &VectorStepReturn<V>,
    ) -> GymnasiumResult<()>
    where
        V: VectorEnv<DType = O, ActionDType = A, RewardType = R>,
    {
        let num_workers = self.workers.len();
        step.validate_worker_lengths(num_workers)?;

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

        for worker_index in 0..num_workers {
            let worker_step = step.worker_step(worker_index)?;

            if worker_step.records_transition() {
                let observation = match worker_step
                    .transition_observation_source()
                    .expect("transition source exists when a transition is recorded")
                {
                    VectorStepObservationSource::Observations => &observations[worker_index],
                    VectorStepObservationSource::FinalObservations => &final_observations
                        .as_ref()
                        .expect("final observations are present when any final mask is true")
                        [worker_index],
                };
                let info = match worker_step
                    .transition_info_source()
                    .expect("transition info source exists when a transition is recorded")
                {
                    VectorStepInfoSource::Infos => &infos[worker_index],
                    VectorStepInfoSource::FinalInfos => &final_infos[worker_index],
                };

                self.record_worker_step(
                    worker_index,
                    StepRecordRef::new(
                        &actions[worker_index],
                        observation,
                        step.rewards[worker_index],
                        worker_step.terminated(),
                        worker_step.truncated(),
                        info,
                    ),
                )?;
            }

            if worker_step.records_reset() {
                self.record_worker_reset(
                    worker_index,
                    &observations[worker_index],
                    &infos[worker_index],
                )?;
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
        self.worker_mut(worker_index)?.record_step(
            step.action,
            step.observation,
            step.reward,
            step.terminated,
            step.truncated,
            step.info,
        )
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

    fn validate_worker_len(&self, field: &str, actual: usize) -> GymnasiumResult<()> {
        let expected = self.workers.len();
        if actual == expected {
            Ok(())
        } else {
            Err(GymnasiumError::ValueError(format!(
                "{field} must have {expected} worker entries, got {actual}"
            )))
        }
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
        if let Some(episode) = self.current.take() {
            self.completed.push(episode);
        }

        self.current = Some(Episode {
            worker_index: self.worker_index,
            auto_reset_mode: self.options.auto_reset_mode,
            reset: ResetRecord {
                observation: TensorRecord::from_tensor(observation)?,
                info: self.options.info_filter.filter(info),
            },
            transitions: Vec::new(),
        });
        Ok(())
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
        let observation = TensorRecord::from_tensor(observation)?;
        let final_observation = if self.options.store_final_observation && (terminated || truncated)
        {
            Some(observation.clone())
        } else {
            None
        };
        let transition = Transition {
            action: TensorRecord::from_tensor(action)?,
            observation,
            reward,
            terminated,
            truncated,
            final_observation,
            info: self.options.info_filter.filter(info),
        };

        let episode = self.current.as_mut().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError(
                "Cannot record a transition before recording a reset observation".to_string(),
            )
        })?;
        episode.transitions.push(transition);

        if terminated || truncated {
            let episode = self.current.take().expect("current episode is present");
            self.completed.push(episode);
        }

        Ok(())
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

pub struct JsonlTrajectoryWriter<W: Write> {
    writer: BufWriter<W>,
}

/// Streaming reader for batches written by [`JsonlTrajectoryWriter`].
///
/// Appended files are returned one batch at a time. Physical blank lines are
/// ignored but still count toward line-numbered diagnostics.
pub struct JsonlTrajectoryReader<B: BufRead> {
    reader: B,
    line: String,
    line_number: usize,
    pending_metadata: Option<(DatasetMetadata, usize)>,
}

impl JsonlTrajectoryWriter<File> {
    pub fn create(path: impl AsRef<Path>) -> GymnasiumResult<Self> {
        let writer = File::create(path)?;
        Ok(Self::new(writer))
    }

    pub fn append(path: impl AsRef<Path>) -> GymnasiumResult<Self> {
        let writer = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self::new(writer))
    }
}

impl<W> JsonlTrajectoryWriter<W>
where
    W: Write,
{
    #[must_use]
    pub fn new(writer: W) -> Self {
        Self {
            writer: BufWriter::new(writer),
        }
    }

    pub fn write_batch<O, A, R>(&mut self, batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<()>
    where
        O: serde::Serialize,
        A: serde::Serialize,
        R: serde::Serialize,
    {
        let metadata_record: JsonlRecord<&DatasetMetadata, &Episode<O, A, R>> =
            JsonlRecord::Metadata(batch.metadata());
        serde_json::to_writer(&mut self.writer, &metadata_record).map_err(|err| {
            GymnasiumError::ValueError(format!("Failed to serialize metadata: {err}"))
        })?;
        self.writer.write_all(b"\n")?;

        for episode in batch.episodes() {
            let episode_record: JsonlRecord<&DatasetMetadata, &Episode<O, A, R>> =
                JsonlRecord::Episode(episode);
            serde_json::to_writer(&mut self.writer, &episode_record).map_err(|err| {
                GymnasiumError::ValueError(format!("Failed to serialize episode: {err}"))
            })?;
            self.writer.write_all(b"\n")?;
        }

        self.writer.flush()?;
        Ok(())
    }
}

impl JsonlTrajectoryReader<BufReader<File>> {
    /// Opens a trajectory JSONL file for buffered streaming reads.
    pub fn open(path: impl AsRef<Path>) -> GymnasiumResult<Self> {
        Ok(Self::new(BufReader::new(File::open(path)?)))
    }
}

impl<B> JsonlTrajectoryReader<B>
where
    B: BufRead,
{
    /// Wraps an existing buffered reader at physical line one.
    #[must_use]
    pub fn new(reader: B) -> Self {
        Self {
            reader,
            line: String::new(),
            line_number: 0,
            pending_metadata: None,
        }
    }

    /// Reads the next appended trajectory batch.
    ///
    /// A metadata record starts a batch and the next metadata record starts the
    /// following batch. EOF returns the active final batch once, then `None`.
    pub fn next_batch<O, A, R>(&mut self) -> GymnasiumResult<Option<TrajectoryBatch<O, A, R>>>
    where
        O: serde::de::DeserializeOwned,
        A: serde::de::DeserializeOwned,
        R: serde::de::DeserializeOwned,
    {
        let mut metadata = match self.pending_metadata.take() {
            Some((metadata, line_number)) => {
                validate_jsonl_metadata(&metadata, line_number)?;
                Some(metadata)
            }
            None => None,
        };
        let mut episodes = Vec::new();

        loop {
            self.line.clear();
            if self.reader.read_line(&mut self.line)? == 0 {
                return Ok(metadata.map(|metadata| TrajectoryBatch::new(metadata, episodes)));
            }
            self.line_number = self.line_number.saturating_add(1);
            if self.line.trim().is_empty() {
                continue;
            }

            let record =
                serde_json::from_str::<JsonlRecord<DatasetMetadata, Episode<O, A, R>>>(&self.line)
                    .map_err(|err| {
                        GymnasiumError::ValueError(format!(
                            "Failed to deserialize trajectory record at line {}: {err}",
                            self.line_number
                        ))
                    })?;

            match record {
                JsonlRecord::Metadata(next_metadata) => {
                    if let Some(current_metadata) = metadata.take() {
                        self.pending_metadata = Some((next_metadata, self.line_number));
                        return Ok(Some(TrajectoryBatch::new(current_metadata, episodes)));
                    }
                    validate_jsonl_metadata(&next_metadata, self.line_number)?;
                    metadata = Some(next_metadata);
                }
                JsonlRecord::Episode(episode) => {
                    if metadata.is_none() {
                        return Err(GymnasiumError::ValueError(format!(
                            "Trajectory episode at line {} appeared before metadata",
                            self.line_number
                        )));
                    }
                    episodes.push(episode);
                }
            }
        }
    }
}

fn validate_jsonl_metadata(metadata: &DatasetMetadata, line_number: usize) -> GymnasiumResult<()> {
    if metadata.schema_version() != DATASET_SCHEMA_VERSION {
        return Err(GymnasiumError::ValueError(format!(
            "Unsupported dataset schema version {} at line {line_number}; expected {}",
            metadata.schema_version(),
            DATASET_SCHEMA_VERSION
        )));
    }
    Ok(())
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
enum JsonlRecord<M, E> {
    Metadata(M),
    Episode(E),
}

#[cfg(feature = "arrow")]
pub use arrow::{summarize_arrow_ipc, ArrowColumnSummary, ArrowIpcSummary};

#[cfg(feature = "arrow")]
mod arrow {
    use super::{AutoResetMode, TrajectoryBatch};
    use crate::backend::DType;
    use crate::{GymnasiumError, GymnasiumResult};
    use arrow_array::{
        Array, ArrayRef, BooleanArray, Float64Array, RecordBatch, StringArray, UInt64Array,
    };
    use arrow_ipc::reader::FileReader;
    use arrow_ipc::writer::FileWriter;
    use arrow_schema::{DataType, Field, Schema};
    use std::{collections::HashMap, fs::File, path::Path, sync::Arc};

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct ArrowIpcSummary {
        metadata: HashMap<String, String>,
        columns: Vec<ArrowColumnSummary>,
        num_batches: usize,
        num_rows: usize,
        num_reset_rows: usize,
        num_transition_rows: usize,
    }

    impl ArrowIpcSummary {
        pub fn metadata(&self) -> &HashMap<String, String> {
            &self.metadata
        }

        pub fn columns(&self) -> &[ArrowColumnSummary] {
            &self.columns
        }

        pub fn num_batches(&self) -> usize {
            self.num_batches
        }

        pub fn num_rows(&self) -> usize {
            self.num_rows
        }

        pub fn num_reset_rows(&self) -> usize {
            self.num_reset_rows
        }

        pub fn num_transition_rows(&self) -> usize {
            self.num_transition_rows
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct ArrowColumnSummary {
        name: String,
        data_type: DataType,
        nullable: bool,
    }

    impl ArrowColumnSummary {
        pub fn name(&self) -> &str {
            &self.name
        }

        pub fn data_type(&self) -> &DataType {
            &self.data_type
        }

        pub fn nullable(&self) -> bool {
            self.nullable
        }
    }

    pub fn summarize_arrow_ipc(path: impl AsRef<Path>) -> GymnasiumResult<ArrowIpcSummary> {
        let file = File::open(path)?;
        let reader = FileReader::try_new(file, None).map_err(|err| {
            GymnasiumError::ValueError(format!("Failed to read Arrow IPC file: {err}"))
        })?;
        let schema = reader.schema();
        validate_arrow_schema(schema.as_ref())?;

        let mut summary = ArrowIpcSummary {
            metadata: schema.metadata().clone(),
            columns: arrow_columns(schema.as_ref()),
            num_batches: 0,
            num_rows: 0,
            num_reset_rows: 0,
            num_transition_rows: 0,
        };

        for batch in reader {
            let batch = batch.map_err(|err| {
                GymnasiumError::ValueError(format!("Failed to read Arrow IPC batch: {err}"))
            })?;
            validate_arrow_schema(batch.schema().as_ref())?;
            count_rows(&batch, &mut summary)?;
        }

        Ok(summary)
    }

    impl<O, A, R> TrajectoryBatch<O, A, R>
    where
        O: DType + serde::Serialize,
        A: DType + serde::Serialize,
        R: Copy + Into<f64>,
    {
        pub fn to_arrow_record_batch(&self) -> GymnasiumResult<RecordBatch> {
            let mut episode_indices = Vec::new();
            let mut step_indices = Vec::new();
            let mut row_types = Vec::new();
            let mut worker_indices = Vec::new();
            let mut auto_reset_modes = Vec::new();
            let mut reset_observation_shapes = Vec::new();
            let mut reset_observation_values = Vec::new();
            let mut reset_infos = Vec::new();
            let mut rewards = Vec::new();
            let mut terminated = Vec::new();
            let mut truncated = Vec::new();
            let mut observation_shapes = Vec::new();
            let mut observation_values = Vec::new();
            let mut action_shapes = Vec::new();
            let mut action_values = Vec::new();
            let mut final_observation_shapes = Vec::new();
            let mut final_observation_values = Vec::new();
            let mut infos = Vec::new();

            for (episode_index, episode) in self.episodes().iter().enumerate() {
                episode_indices.push(episode_index as u64);
                step_indices.push(None);
                row_types.push("reset");
                worker_indices.push(episode.worker_index().map(|index| index as u64));
                auto_reset_modes.push(auto_reset_mode_name(episode.auto_reset_mode()));
                reset_observation_shapes
                    .push(Some(to_json(episode.reset().observation().shape())?));
                reset_observation_values
                    .push(Some(to_json(episode.reset().observation().values())?));
                reset_infos.push(Some(to_json(episode.reset().info())?));
                rewards.push(None);
                terminated.push(None);
                truncated.push(None);
                observation_shapes.push(None);
                observation_values.push(None);
                action_shapes.push(None);
                action_values.push(None);
                final_observation_shapes.push(None);
                final_observation_values.push(None);
                infos.push(None);

                for (step_index, transition) in episode.transitions().iter().enumerate() {
                    episode_indices.push(episode_index as u64);
                    step_indices.push(Some(step_index as u64));
                    row_types.push("transition");
                    worker_indices.push(episode.worker_index().map(|index| index as u64));
                    auto_reset_modes.push(auto_reset_mode_name(episode.auto_reset_mode()));
                    reset_observation_shapes.push(None);
                    reset_observation_values.push(None);
                    reset_infos.push(None);
                    rewards.push(Some((*transition.reward()).into()));
                    terminated.push(Some(transition.terminated()));
                    truncated.push(Some(transition.truncated()));
                    observation_shapes.push(Some(to_json(transition.observation().shape())?));
                    observation_values.push(Some(to_json(transition.observation().values())?));
                    action_shapes.push(Some(to_json(transition.action().shape())?));
                    action_values.push(Some(to_json(transition.action().values())?));

                    if let Some(final_observation) = transition.final_observation() {
                        final_observation_shapes.push(Some(to_json(final_observation.shape())?));
                        final_observation_values.push(Some(to_json(final_observation.values())?));
                    } else {
                        final_observation_shapes.push(None);
                        final_observation_values.push(None);
                    }

                    infos.push(Some(to_json(transition.info())?));
                }
            }

            let arrays: Vec<ArrayRef> = vec![
                Arc::new(UInt64Array::from(episode_indices)),
                Arc::new(UInt64Array::from(step_indices)),
                Arc::new(StringArray::from(row_types)),
                Arc::new(UInt64Array::from(worker_indices)),
                Arc::new(StringArray::from(auto_reset_modes)),
                Arc::new(StringArray::from(reset_observation_shapes)),
                Arc::new(StringArray::from(reset_observation_values)),
                Arc::new(StringArray::from(reset_infos)),
                Arc::new(Float64Array::from(rewards)),
                Arc::new(BooleanArray::from(terminated)),
                Arc::new(BooleanArray::from(truncated)),
                Arc::new(StringArray::from(observation_shapes)),
                Arc::new(StringArray::from(observation_values)),
                Arc::new(StringArray::from(action_shapes)),
                Arc::new(StringArray::from(action_values)),
                Arc::new(StringArray::from(final_observation_shapes)),
                Arc::new(StringArray::from(final_observation_values)),
                Arc::new(StringArray::from(infos)),
            ];

            RecordBatch::try_new(Arc::new(arrow_schema(self)), arrays)
                .map_err(|err| GymnasiumError::ValueError(format!("Invalid Arrow batch: {err}")))
        }

        pub fn write_arrow_ipc(&self, path: impl AsRef<Path>) -> GymnasiumResult<()> {
            let batch = self.to_arrow_record_batch()?;
            let file = File::create(path)?;
            let schema = batch.schema();
            let mut writer = FileWriter::try_new(file, schema.as_ref()).map_err(|err| {
                GymnasiumError::ValueError(format!("Failed to create Arrow writer: {err}"))
            })?;
            writer.write(&batch).map_err(|err| {
                GymnasiumError::ValueError(format!("Failed to write Arrow batch: {err}"))
            })?;
            writer.finish().map_err(|err| {
                GymnasiumError::ValueError(format!("Failed to finish Arrow file: {err}"))
            })?;
            Ok(())
        }
    }

    fn arrow_schema<O, A, R>(batch: &TrajectoryBatch<O, A, R>) -> Schema {
        Schema::new_with_metadata(
            required_arrow_fields()
                .into_iter()
                .map(|(name, data_type, nullable)| Field::new(name, data_type, nullable))
                .collect::<Vec<_>>(),
            arrow_metadata(batch),
        )
    }

    fn validate_arrow_schema(schema: &Schema) -> GymnasiumResult<()> {
        match schema.metadata().get("gymnasium_rs.arrow_schema") {
            Some(version) if version == "experimental" => {}
            Some(version) => {
                return Err(GymnasiumError::ValueError(format!(
                    "Unsupported gymnasium_rs.arrow_schema metadata: {version}"
                )));
            }
            None => {
                return Err(GymnasiumError::ValueError(
                    "Missing gymnasium_rs.arrow_schema metadata".to_string(),
                ));
            }
        }

        for (name, expected_data_type, expected_nullable) in required_arrow_fields() {
            let field = schema.field_with_name(name).map_err(|_| {
                GymnasiumError::ValueError(format!("Missing Arrow column `{name}`"))
            })?;
            if field.data_type() != &expected_data_type {
                return Err(GymnasiumError::ValueError(format!(
                    "Arrow column `{name}` has type {:?}, expected {:?}",
                    field.data_type(),
                    expected_data_type
                )));
            }
            if field.is_nullable() != expected_nullable {
                return Err(GymnasiumError::ValueError(format!(
                    "Arrow column `{name}` nullable={}, expected {}",
                    field.is_nullable(),
                    expected_nullable
                )));
            }
        }

        Ok(())
    }

    fn arrow_columns(schema: &Schema) -> Vec<ArrowColumnSummary> {
        schema
            .fields()
            .iter()
            .map(|field| ArrowColumnSummary {
                name: field.name().clone(),
                data_type: field.data_type().clone(),
                nullable: field.is_nullable(),
            })
            .collect()
    }

    fn count_rows(batch: &RecordBatch, summary: &mut ArrowIpcSummary) -> GymnasiumResult<()> {
        let row_type = batch
            .column_by_name("row_type")
            .and_then(|column| column.as_any().downcast_ref::<StringArray>())
            .ok_or_else(|| {
                GymnasiumError::ValueError("Arrow column `row_type` is not Utf8".to_string())
            })?;

        summary.num_batches += 1;
        summary.num_rows += batch.num_rows();

        for row_index in 0..row_type.len() {
            if row_type.is_null(row_index) {
                return Err(GymnasiumError::ValueError(format!(
                    "Arrow row_type is null at row {row_index}"
                )));
            }

            match row_type.value(row_index) {
                "reset" => summary.num_reset_rows += 1,
                "transition" => summary.num_transition_rows += 1,
                other => {
                    return Err(GymnasiumError::ValueError(format!(
                        "Unsupported Arrow row_type `{other}` at row {row_index}"
                    )));
                }
            }
        }

        Ok(())
    }

    fn required_arrow_fields() -> Vec<(&'static str, DataType, bool)> {
        vec![
            ("episode_index", DataType::UInt64, false),
            ("step_index", DataType::UInt64, true),
            ("row_type", DataType::Utf8, false),
            ("worker_index", DataType::UInt64, true),
            ("auto_reset_mode", DataType::Utf8, false),
            ("reset_observation_shape", DataType::Utf8, true),
            ("reset_observation_values", DataType::Utf8, true),
            ("reset_info", DataType::Utf8, true),
            ("reward", DataType::Float64, true),
            ("terminated", DataType::Boolean, true),
            ("truncated", DataType::Boolean, true),
            ("observation_shape", DataType::Utf8, true),
            ("observation_values", DataType::Utf8, true),
            ("action_shape", DataType::Utf8, true),
            ("action_values", DataType::Utf8, true),
            ("final_observation_shape", DataType::Utf8, true),
            ("final_observation_values", DataType::Utf8, true),
            ("info", DataType::Utf8, true),
        ]
    }

    fn arrow_metadata<O, A, R>(batch: &TrajectoryBatch<O, A, R>) -> HashMap<String, String> {
        HashMap::from([
            (
                "gymnasium_rs.schema_version".to_string(),
                batch.metadata().schema_version().to_string(),
            ),
            (
                "gymnasium_rs.dataset_name".to_string(),
                batch.metadata().name().to_string(),
            ),
            (
                "gymnasium_rs.env_id".to_string(),
                batch.metadata().env_id().to_string(),
            ),
            (
                "gymnasium_rs.created_unix_seconds".to_string(),
                batch.metadata().created_unix_seconds().to_string(),
            ),
            (
                "gymnasium_rs.arrow_schema".to_string(),
                "experimental".to_string(),
            ),
        ])
    }

    fn auto_reset_mode_name(mode: AutoResetMode) -> &'static str {
        match mode {
            AutoResetMode::None => "none",
            AutoResetMode::NextStep => "next_step",
            AutoResetMode::SameStep => "same_step",
        }
    }

    fn to_json<T>(value: T) -> GymnasiumResult<String>
    where
        T: serde::Serialize,
    {
        serde_json::to_string(&value).map_err(|err| {
            GymnasiumError::ValueError(format!("Failed to serialize Arrow field: {err}"))
        })
    }
}

#[cfg(test)]
mod jsonl_reader_tests {
    use super::*;
    use std::io::Cursor;

    type TestBatch = TrajectoryBatch<i64, i64, f64>;

    fn episode(reset_value: i64, reward: f64) -> Episode<i64, i64, f64> {
        Episode {
            worker_index: None,
            auto_reset_mode: AutoResetMode::None,
            reset: ResetRecord {
                observation: TensorRecord {
                    shape: vec![1],
                    values: vec![reset_value],
                },
                info: Info::new(),
            },
            transitions: vec![Transition {
                action: TensorRecord {
                    shape: vec![1],
                    values: vec![0],
                },
                observation: TensorRecord {
                    shape: vec![1],
                    values: vec![reset_value + 1],
                },
                reward,
                terminated: true,
                truncated: false,
                final_observation: None,
                info: Info::new(),
            }],
        }
    }

    fn batch(name: &str, reset_value: i64, reward: f64) -> TestBatch {
        TrajectoryBatch::new(
            DatasetMetadata::new(name, "rs/classic_control/cart_pole"),
            vec![episode(reset_value, reward)],
        )
    }

    fn write_batches(batches: &[&TestBatch]) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let mut writer = JsonlTrajectoryWriter::new(&mut bytes);
            for batch in batches {
                writer.write_batch(*batch).unwrap();
            }
        }
        bytes
    }

    #[test]
    fn jsonl_reader_round_trips_one_batch_and_finishes_with_none() {
        let expected = batch("single", 1, 2.5);
        let bytes = write_batches(&[&expected]);
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes));

        assert_eq!(
            reader.next_batch::<i64, i64, f64>().unwrap(),
            Some(expected)
        );
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), None);
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), None);
    }

    #[test]
    fn jsonl_reader_preserves_appended_and_empty_batches() {
        let first = batch("first", 1, 1.0);
        let empty = TrajectoryBatch::new(
            DatasetMetadata::new("empty", "rs/classic_control/cart_pole"),
            Vec::<Episode<i64, i64, f64>>::new(),
        );
        let third = batch("third", 3, 3.0);
        let bytes = write_batches(&[&first, &empty, &third]);
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes));

        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(first));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(empty));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(third));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), None);
    }

    #[test]
    fn jsonl_reader_open_reads_a_writer_created_file() {
        let expected = batch("file", 7, 4.0);
        let path = std::env::temp_dir().join(format!(
            "gymnasium-jsonl-reader-{}-{}.jsonl",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let mut writer = JsonlTrajectoryWriter::create(&path).unwrap();
            writer.write_batch(&expected).unwrap();
        }

        let mut reader = JsonlTrajectoryReader::open(&path).unwrap();
        assert_eq!(
            reader.next_batch::<i64, i64, f64>().unwrap(),
            Some(expected)
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn jsonl_reader_reports_episode_before_metadata_at_physical_line() {
        let record: JsonlRecord<DatasetMetadata, Episode<i64, i64, f64>> =
            JsonlRecord::Episode(episode(1, 1.0));
        let input = format!("\n \n{}\n", serde_json::to_string(&record).unwrap());
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(input));

        let error = reader.next_batch::<i64, i64, f64>().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Trajectory episode at line 3 appeared before metadata"),
            "{error}"
        );
    }

    #[test]
    fn jsonl_reader_reports_malformed_truncated_and_unknown_records_at_physical_line() {
        for (input, expected) in [
            ("\n{\"type\":\"metadata\",\"payload\":not-json}\n", "line 2"),
            ("\n\n{\"type\":\"metadata\",\"payload\":", "line 3"),
            ("\n\n\n{\"type\":\"unknown\",\"payload\":{}}\n", "line 4"),
        ] {
            let mut reader = JsonlTrajectoryReader::new(Cursor::new(input));
            let error = reader.next_batch::<i64, i64, f64>().unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "expected {expected} in {error}"
            );
        }
    }

    #[test]
    fn jsonl_reader_defers_lookahead_schema_error_until_the_next_batch() {
        let valid = batch("valid", 1, 1.0);
        let mut invalid_metadata = DatasetMetadata::new("future", "rs/test");
        invalid_metadata.schema_version = DATASET_SCHEMA_VERSION + 1;
        let invalid: JsonlRecord<DatasetMetadata, Episode<i64, i64, f64>> =
            JsonlRecord::Metadata(invalid_metadata);
        let mut bytes = write_batches(&[&valid]);
        bytes.extend_from_slice(serde_json::to_string(&invalid).unwrap().as_bytes());
        bytes.push(b'\n');
        let invalid_line = bytes.iter().filter(|byte| **byte == b'\n').count();
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes));

        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(valid));
        let error = reader.next_batch::<i64, i64, f64>().unwrap_err();
        assert!(
            error.to_string().contains(&format!(
                "Unsupported dataset schema version {} at line {invalid_line}",
                DATASET_SCHEMA_VERSION + 1
            )),
            "{error}"
        );
    }

    #[test]
    fn jsonl_reader_accepts_blank_only_input_as_empty() {
        let mut reader = JsonlTrajectoryReader::new(Cursor::new("\n \n\t\n"));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), None);
    }
}
