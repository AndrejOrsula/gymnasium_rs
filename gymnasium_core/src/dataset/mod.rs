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
    io::{BufWriter, Write},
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
        serde_json::to_writer(
            &mut self.writer,
            &JsonlRecord::<O, A, R>::Metadata(batch.metadata()),
        )
        .map_err(|err| {
            GymnasiumError::ValueError(format!("Failed to serialize metadata: {err}"))
        })?;
        self.writer.write_all(b"\n")?;

        for episode in batch.episodes() {
            serde_json::to_writer(&mut self.writer, &JsonlRecord::Episode(episode)).map_err(
                |err| GymnasiumError::ValueError(format!("Failed to serialize episode: {err}")),
            )?;
            self.writer.write_all(b"\n")?;
        }

        self.writer.flush()?;
        Ok(())
    }
}

#[derive(serde::Serialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
enum JsonlRecord<'a, O, A, R> {
    Metadata(&'a DatasetMetadata),
    Episode(&'a Episode<O, A, R>),
}

#[cfg(feature = "arrow")]
mod arrow {
    use super::{AutoResetMode, TrajectoryBatch};
    use crate::backend::DType;
    use crate::{GymnasiumError, GymnasiumResult};
    use arrow_array::{
        ArrayRef, BooleanArray, Float64Array, RecordBatch, StringArray, UInt64Array,
    };
    use arrow_ipc::writer::FileWriter;
    use arrow_schema::{DataType, Field, Schema};
    use std::{collections::HashMap, fs::File, path::Path, sync::Arc};

    impl<O, A, R> TrajectoryBatch<O, A, R>
    where
        O: DType + serde::Serialize,
        A: DType + serde::Serialize,
        R: Copy + Into<f64>,
    {
        pub fn write_arrow_ipc(&self, path: impl AsRef<Path>) -> GymnasiumResult<()> {
            let schema = Arc::new(Schema::new_with_metadata(
                vec![
                    Field::new("episode_index", DataType::UInt64, false),
                    Field::new("step_index", DataType::UInt64, false),
                    Field::new("worker_index", DataType::UInt64, true),
                    Field::new("auto_reset_mode", DataType::Utf8, false),
                    Field::new("reward", DataType::Float64, false),
                    Field::new("terminated", DataType::Boolean, false),
                    Field::new("truncated", DataType::Boolean, false),
                    Field::new("observation_shape", DataType::Utf8, false),
                    Field::new("observation_values", DataType::Utf8, false),
                    Field::new("action_shape", DataType::Utf8, false),
                    Field::new("action_values", DataType::Utf8, false),
                    Field::new("final_observation_shape", DataType::Utf8, true),
                    Field::new("final_observation_values", DataType::Utf8, true),
                    Field::new("info", DataType::Utf8, false),
                ],
                arrow_metadata(self),
            ));

            let mut episode_indices = Vec::new();
            let mut step_indices = Vec::new();
            let mut worker_indices = Vec::new();
            let mut auto_reset_modes = Vec::new();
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
                for (step_index, transition) in episode.transitions().iter().enumerate() {
                    episode_indices.push(episode_index as u64);
                    step_indices.push(step_index as u64);
                    worker_indices.push(episode.worker_index().map(|index| index as u64));
                    auto_reset_modes.push(auto_reset_mode_name(episode.auto_reset_mode()));
                    rewards.push((*transition.reward()).into());
                    terminated.push(transition.terminated());
                    truncated.push(transition.truncated());
                    observation_shapes.push(to_json(transition.observation().shape())?);
                    observation_values.push(to_json(transition.observation().values())?);
                    action_shapes.push(to_json(transition.action().shape())?);
                    action_values.push(to_json(transition.action().values())?);

                    if let Some(final_observation) = transition.final_observation() {
                        final_observation_shapes.push(Some(to_json(final_observation.shape())?));
                        final_observation_values.push(Some(to_json(final_observation.values())?));
                    } else {
                        final_observation_shapes.push(None);
                        final_observation_values.push(None);
                    }

                    infos.push(to_json(transition.info())?);
                }
            }

            let arrays: Vec<ArrayRef> = vec![
                Arc::new(UInt64Array::from(episode_indices)),
                Arc::new(UInt64Array::from(step_indices)),
                Arc::new(UInt64Array::from(worker_indices)),
                Arc::new(StringArray::from(auto_reset_modes)),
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

            let batch = RecordBatch::try_new(schema.clone(), arrays)
                .map_err(|err| GymnasiumError::ValueError(format!("Invalid Arrow batch: {err}")))?;
            let file = File::create(path)?;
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
