//! Private recorder-state owner of the dataset domain (see the seam map in
//! [`super`]): the scalar/vector recorder facades and the per-worker
//! stage-then-commit episode state machine. Recording stages every record
//! through the [`super::validation`] owner before any episode state mutates,
//! so a rejected record leaves the active episode untouched.

use super::validation::EpisodeContinuity;
use super::{
    DatasetMetadata, Episode, RecorderOptions, ResetRecord, StepRecordRef, TensorRecord,
    TrajectoryBatch, Transition,
};
use crate::backend::{DType, TensorLike};
use crate::{
    ActiveEpisodeLimit, Env, GymnasiumError, GymnasiumResult, Info, InfoValue, VectorEnv,
    VectorResetReturn, VectorStepInfoSource, VectorStepObservationSource, VectorStepReturn,
    VectorWorkerStep, split_batched_tensor,
};
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::mem;

/// Records episodes from one environment and retains completed episodes in memory.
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
    /// Creates a recorder with the supplied retention and episode limits.
    #[must_use]
    pub fn new(options: RecorderOptions) -> Self {
        Self {
            inner: WorkerTrajectoryRecorder::new(None, options),
            _env: PhantomData,
        }
    }

    /// Starts a new active episode from a reset, first completing any active
    /// episode that has not ended.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `observation` is non-contiguous,
    /// cannot be read, or its shape does not match its values, and
    /// [`GymnasiumError::ActiveEpisodeLimitExceeded`] if the reset alone exceeds
    /// the active-episode byte budget. The recorder is unchanged on error.
    pub fn record_reset(
        &mut self,
        observation: &E::TensorLike,
        info: &Info,
    ) -> GymnasiumResult<()> {
        self.inner.record_reset(observation, info)
    }

    /// Appends one transition to the active episode, completing it when
    /// `terminated` or `truncated` is set.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvLifecycleError`] if no episode is active (no
    /// reset recorded since the last completed episode).
    /// Returns [`GymnasiumError::ActiveEpisodeLimitExceeded`] if the transition
    /// would exceed the active-episode transition or byte budget, and
    /// [`GymnasiumError::ValueError`] if a tensor cannot be recorded (as in
    /// [`Self::record_reset`]) or the observation or action shape differs from the
    /// episode's earlier records. The recorder is unchanged on error.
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

    /// Returns completed episodes retained by this recorder.
    #[must_use]
    pub fn completed_episodes(&self) -> &[Episode<E::DType, E::ActionDType, E::RewardType>] {
        self.inner.completed_episodes()
    }

    /// Removes and returns completed episodes retained by this recorder.
    pub fn take_completed(&mut self) -> Vec<Episode<E::DType, E::ActionDType, E::RewardType>> {
        self.inner.take_completed()
    }

    /// Number of transitions currently retained by the active episode.
    #[must_use]
    pub fn active_episode_transitions(&self) -> usize {
        self.inner.active_episode_transitions()
    }

    /// Deterministic logical bytes currently retained by the active episode.
    #[must_use]
    pub fn active_episode_bytes(&self) -> usize {
        self.inner.active_episode_bytes()
    }

    /// Largest transition count accepted for any active episode, including an
    /// episode whose terminal transition has just been committed.
    #[must_use]
    pub fn peak_active_episode_transitions(&self) -> usize {
        self.inner.peak_active_episode_transitions()
    }

    /// Largest deterministic logical byte count accepted for any active
    /// episode, including an episode whose terminal transition has just been
    /// committed.
    #[must_use]
    pub fn peak_active_episode_bytes(&self) -> usize {
        self.inner.peak_active_episode_bytes()
    }

    /// Number of active episodes currently retained by this recorder.
    #[must_use]
    pub fn active_episode_count(&self) -> usize {
        self.inner.active_episode_count()
    }

    /// Converts completed and active episodes into a trajectory batch.
    #[must_use]
    pub fn into_trajectory_batch(
        self,
        metadata: DatasetMetadata,
    ) -> TrajectoryBatch<E::DType, E::ActionDType, E::RewardType> {
        self.inner.into_trajectory_batch(metadata)
    }
}

/// Records episodes independently for each worker in a vector environment.
#[derive(Clone, Debug)]
pub struct VectorTrajectoryRecorder<O, A, R> {
    workers: Vec<WorkerTrajectoryRecorder<O, A, R>>,
    /// Reused classification and operation staging buffers. They are cleared on every call and
    /// before returning an error, so an incomplete step never leaks into a later commit.
    worker_steps: Vec<VectorWorkerStep>,
    prepared_operations: Vec<Vec<PreparedWorkerOperation<O, A, R>>>,
}

impl<O, A, R> VectorTrajectoryRecorder<O, A, R>
where
    O: DType,
    A: DType,
    R: Copy,
{
    /// Creates one recorder per worker with shared recording options.
    #[must_use]
    pub fn new(num_workers: usize, options: RecorderOptions) -> Self {
        Self {
            workers: (0..num_workers)
                .map(|worker_index| {
                    WorkerTrajectoryRecorder::new(Some(worker_index), options.clone())
                })
                .collect(),
            worker_steps: Vec::with_capacity(num_workers),
            prepared_operations: (0..num_workers).map(|_| Vec::with_capacity(2)).collect(),
        }
    }

    /// Records a reset for every worker selected by `reset.reset_mask`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `env` does not have this
    /// recorder's worker count or the observations lack a matching leading worker
    /// dimension, propagates errors from [`VectorResetReturn::validate_for`], and
    /// returns the per-worker errors of [`ScalarTrajectoryRecorder::record_reset`].
    /// No worker is updated on error.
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

        let prepared_resets = (0..num_workers)
            .filter(|&worker_index| reset.reset_mask[worker_index])
            .map(|worker_index| {
                self.workers[worker_index]
                    .stage_worker_reset(
                        &observations[worker_index],
                        reset.infos.worker_info(worker_index)?,
                    )
                    .map(|reset| (worker_index, reset))
            })
            .collect::<GymnasiumResult<Vec<_>>>()?;

        for (worker_index, reset) in prepared_resets {
            self.workers[worker_index].commit_reset(reset);
        }

        Ok(())
    }

    /// Records a reset for one worker.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `worker_index` is out of range;
    /// otherwise as [`ScalarTrajectoryRecorder::record_reset`].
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

    /// Records one vector step: a transition for every worker whose step records
    /// one, and the follow-up reset for every worker that reset in the same step.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `env` does not have this
    /// recorder's worker count, a batched tensor lacks a matching leading worker
    /// dimension, or final observations are flagged but missing; propagates
    /// errors from validating `step` against `env`; and returns the per-worker
    /// errors of [`ScalarTrajectoryRecorder::record_step`] and
    /// [`ScalarTrajectoryRecorder::record_reset`]. No worker is updated on error.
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
        self.clear_step_staging();
        let staged = (|| {
            step.for_each_worker_step_for(env, |_, worker_step| {
                self.worker_steps.push(worker_step);
                Ok(())
            })?;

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
            for worker_index in 0..num_workers {
                let worker = &self.workers[worker_index];
                let worker_step = self.worker_steps[worker_index];
                let worker_operations = &mut self.prepared_operations[worker_index];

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
                    // Each worker copies only the info its transition records.
                    let info = match info_source {
                        VectorStepInfoSource::Infos => step.infos.worker_info(worker_index)?,
                        VectorStepInfoSource::FinalInfos => {
                            step.final_infos.worker_info(worker_index)?
                        }
                    };

                    let transition = worker.stage_worker_step(
                        &actions[worker_index],
                        observation,
                        step.rewards[worker_index],
                        worker_step,
                        info,
                    )?;
                    worker_operations.push(PreparedWorkerOperation::Step(transition));
                }

                if worker_step.records_reset() {
                    let observation = observations.get(worker_index).ok_or_else(|| {
                        GymnasiumError::ValueError(format!(
                            "worker {worker_index} has no reset observation"
                        ))
                    })?;
                    let reset = worker
                        .stage_worker_reset(observation, step.infos.worker_info(worker_index)?)?;
                    worker_operations.push(PreparedWorkerOperation::Reset(reset));
                }
            }
            Ok(())
        })();

        if let Err(error) = staged {
            self.clear_step_staging();
            return Err(error);
        }

        for (worker, operations) in self
            .workers
            .iter_mut()
            .zip(self.prepared_operations.iter_mut())
        {
            for operation in operations.drain(..) {
                worker.commit(operation);
            }
        }
        self.worker_steps.clear();
        Ok(())
    }

    /// Records one transition for one worker.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `worker_index` is out of range;
    /// otherwise as [`ScalarTrajectoryRecorder::record_step`].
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

    /// Returns completed episodes across workers in worker order.
    pub fn completed_episodes(&self) -> impl Iterator<Item = &Episode<O, A, R>> {
        self.workers
            .iter()
            .flat_map(WorkerTrajectoryRecorder::completed_episodes)
    }

    /// Removes and returns completed episodes across workers in worker order.
    pub fn take_completed(&mut self) -> Vec<Episode<O, A, R>> {
        self.workers
            .iter_mut()
            .flat_map(WorkerTrajectoryRecorder::take_completed)
            .collect()
    }

    /// Largest active transition count across workers.
    #[must_use]
    pub fn max_active_episode_transitions(&self) -> usize {
        self.workers
            .iter()
            .map(WorkerTrajectoryRecorder::active_episode_transitions)
            .max()
            .unwrap_or(0)
    }

    /// Largest logical active-episode byte count across workers.
    #[must_use]
    pub fn max_active_episode_bytes(&self) -> usize {
        self.workers
            .iter()
            .map(WorkerTrajectoryRecorder::active_episode_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Largest transition count accepted for any active episode, including an
    /// episode whose terminal transition has just been committed.
    #[must_use]
    pub fn peak_active_episode_transitions(&self) -> usize {
        self.workers
            .iter()
            .map(WorkerTrajectoryRecorder::peak_active_episode_transitions)
            .max()
            .unwrap_or(0)
    }

    /// Largest deterministic logical byte count accepted for any active
    /// episode, including an episode whose terminal transition has just been
    /// committed.
    #[must_use]
    pub fn peak_active_episode_bytes(&self) -> usize {
        self.workers
            .iter()
            .map(WorkerTrajectoryRecorder::peak_active_episode_bytes)
            .max()
            .unwrap_or(0)
    }

    /// Number of active episodes currently retained across workers.
    #[must_use]
    pub fn active_episode_count(&self) -> usize {
        self.workers
            .iter()
            .filter(|worker| worker.active_episode_count() != 0)
            .count()
    }

    /// Converts completed and active episodes into a trajectory batch.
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
                "Worker index {worker_index} is outside the vector recorder with {worker_count} workers"
            ))
        })
    }

    fn clear_step_staging(&mut self) {
        self.worker_steps.clear();
        for operations in &mut self.prepared_operations {
            operations.clear();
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
enum PreparedWorkerOperation<O, A, R> {
    Reset(ResetRecord<O>),
    Step(Transition<O, A, R>),
}

#[derive(Clone, Debug)]
struct WorkerTrajectoryRecorder<O, A, R> {
    worker_index: Option<usize>,
    options: RecorderOptions,
    current: Option<Episode<O, A, R>>,
    current_bytes: usize,
    peak_active_episode_transitions: usize,
    peak_active_episode_bytes: usize,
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
            current_bytes: 0,
            peak_active_episode_transitions: 0,
            peak_active_episode_bytes: 0,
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
        self.stage_filtered_reset(observation, self.options.info_filter.filter(info))
    }

    /// [`Self::stage_reset`] for an info the caller owns, which an unselective filter keeps
    /// without copying it again.
    fn stage_worker_reset<T>(&self, observation: &T, info: Info) -> GymnasiumResult<ResetRecord<O>>
    where
        T: TensorLike<O>,
    {
        self.stage_filtered_reset(observation, self.options.info_filter.filter_owned(info))
    }

    /// Stages a reset whose info has already passed this recorder's filter.
    fn stage_filtered_reset<T>(
        &self,
        observation: &T,
        info: Info,
    ) -> GymnasiumResult<ResetRecord<O>>
    where
        T: TensorLike<O>,
    {
        let reset = ResetRecord {
            observation: TensorRecord::from_tensor(observation)?,
            info,
        };
        let observed = empty_episode_logical_bytes::<O, A, R>(&reset);
        self.check_bytes(observed)?;
        Ok(reset)
    }

    fn commit_reset(&mut self, reset: ResetRecord<O>) {
        if let Some(episode) = self.current.take() {
            self.completed.push(episode);
        }

        self.current_bytes = empty_episode_logical_bytes::<O, A, R>(&reset);
        self.current = Some(Episode {
            worker_index: self.worker_index,
            auto_reset_mode: self.options.auto_reset_mode,
            reset,
            transitions: Vec::new(),
        });
        self.observe_active_episode();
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
        self.stage_filtered_step(
            step.action,
            step.observation,
            step.reward,
            step.terminated,
            step.truncated,
            self.options.info_filter.filter(step.info),
        )
    }

    /// [`Self::stage_step`] for a vector worker whose info the caller owns, which an unselective
    /// filter keeps without copying it again.
    fn stage_worker_step<OT, AT>(
        &self,
        action: &AT,
        observation: &OT,
        reward: R,
        worker_step: VectorWorkerStep,
        info: Info,
    ) -> GymnasiumResult<Transition<O, A, R>>
    where
        OT: TensorLike<O>,
        AT: TensorLike<A>,
    {
        self.stage_filtered_step(
            action,
            observation,
            reward,
            worker_step.terminated(),
            worker_step.truncated(),
            self.options.info_filter.filter_owned(info),
        )
    }

    /// Stages a transition whose info has already passed this recorder's filter.
    fn stage_filtered_step<OT, AT>(
        &self,
        action: &AT,
        observation: &OT,
        reward: R,
        terminated: bool,
        truncated: bool,
        info: Info,
    ) -> GymnasiumResult<Transition<O, A, R>>
    where
        OT: TensorLike<O>,
        AT: TensorLike<A>,
    {
        let Some(current) = self.current.as_ref() else {
            return Err(GymnasiumError::EnvLifecycleError(
                "Cannot record a transition before recording a reset observation".to_string(),
            ));
        };
        let transition_index = current.transitions.len();
        if transition_index >= self.options.max_active_episode_transitions() {
            return Err(active_episode_limit_error(
                self.worker_index,
                ActiveEpisodeLimit::Transitions,
                self.options.max_active_episode_transitions(),
                transition_index.saturating_add(1),
            ));
        }

        let observation = TensorRecord::from_tensor(observation)?;
        let final_observation = (self.options.store_final_observation && (terminated || truncated))
            .then(|| observation.clone());
        let transition = Transition {
            action: TensorRecord::from_tensor(action)?,
            observation,
            reward,
            terminated,
            truncated,
            final_observation,
            info,
        };

        EpisodeContinuity::resume(current)
            .admit_transition(
                transition_index,
                transition.observation.shape(),
                transition.action.shape(),
                transition.terminated,
                transition.truncated,
            )
            .map_err(|error| {
                GymnasiumError::ValueError(format!(
                    "{error}; the transition was staged only and the active episode was not modified"
                ))
            })?;

        let observed = self
            .current_bytes
            .saturating_add(transition_logical_bytes(&transition));
        if observed > self.options.max_active_episode_bytes() {
            return Err(active_episode_limit_error(
                self.worker_index,
                ActiveEpisodeLimit::Bytes,
                self.options.max_active_episode_bytes(),
                observed,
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
        // Accumulate the one new transition instead of re-walking every
        // transition already committed to this episode. `commit_reset` seeds
        // `current_bytes` with the empty-episode base, and each transition's
        // bytes are added in commit order, so the running total matches a full
        // walk of the episode.
        let added_bytes = transition_logical_bytes(&transition);
        self.current
            .as_mut()
            .expect("staged transition requires an active episode")
            .transitions
            .push(transition);

        let committed_bytes = self.current_bytes.saturating_add(added_bytes);
        let committed_transitions = self.current.as_ref().map_or(0, Episode::len);
        self.peak_active_episode_transitions = self
            .peak_active_episode_transitions
            .max(committed_transitions);
        self.peak_active_episode_bytes = self.peak_active_episode_bytes.max(committed_bytes);

        if done {
            let episode = self
                .current
                .take()
                .expect("staged transition left an active episode");
            self.completed.push(episode);
            self.current_bytes = 0;
        } else {
            self.current_bytes = committed_bytes;
        }
    }

    fn completed_episodes(&self) -> &[Episode<O, A, R>] {
        &self.completed
    }

    fn take_completed(&mut self) -> Vec<Episode<O, A, R>> {
        mem::take(&mut self.completed)
    }

    fn active_episode_transitions(&self) -> usize {
        self.current.as_ref().map_or(0, Episode::len)
    }

    fn active_episode_bytes(&self) -> usize {
        self.current_bytes
    }

    fn peak_active_episode_transitions(&self) -> usize {
        self.peak_active_episode_transitions
    }

    fn peak_active_episode_bytes(&self) -> usize {
        self.peak_active_episode_bytes
    }

    fn active_episode_count(&self) -> usize {
        usize::from(self.current.is_some())
    }

    fn observe_active_episode(&mut self) {
        self.peak_active_episode_transitions = self
            .peak_active_episode_transitions
            .max(self.active_episode_transitions());
        self.peak_active_episode_bytes = self
            .peak_active_episode_bytes
            .max(self.active_episode_bytes());
    }

    fn check_bytes(&self, observed: usize) -> GymnasiumResult<()> {
        let limit = self.options.max_active_episode_bytes();
        if observed > limit {
            return Err(active_episode_limit_error(
                self.worker_index,
                ActiveEpisodeLimit::Bytes,
                limit,
                observed,
            ));
        }
        Ok(())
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

fn active_episode_limit_error(
    worker_index: Option<usize>,
    resource: ActiveEpisodeLimit,
    limit: usize,
    observed: usize,
) -> GymnasiumError {
    GymnasiumError::ActiveEpisodeLimitExceeded {
        worker_index,
        resource,
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
        observed: u64::try_from(observed).unwrap_or(u64::MAX),
    }
}

fn saturating_add_bytes(total: &mut usize, value: usize) {
    *total = total.saturating_add(value);
}

fn tensor_logical_bytes<T>(tensor: &TensorRecord<T>) -> usize {
    tensor
        .shape
        .len()
        .saturating_mul(size_of::<usize>())
        .saturating_add(tensor.values.len().saturating_mul(size_of::<T>()))
}

fn info_value_logical_bytes(value: &InfoValue) -> usize {
    let mut total = size_of::<InfoValue>();
    match value {
        InfoValue::String(string) => saturating_add_bytes(&mut total, string.len()),
        InfoValue::List(values) => {
            saturating_add_bytes(
                &mut total,
                values.len().saturating_mul(size_of::<InfoValue>()),
            );
            for value in values {
                saturating_add_bytes(&mut total, info_value_logical_bytes(value));
            }
        }
        InfoValue::Map(values) => {
            saturating_add_bytes(&mut total, size_of::<BTreeMap<String, InfoValue>>());
            for (key, value) in values {
                saturating_add_bytes(&mut total, size_of::<(String, InfoValue)>());
                saturating_add_bytes(&mut total, key.len());
                saturating_add_bytes(&mut total, info_value_logical_bytes(value));
            }
        }
        InfoValue::Null
        | InfoValue::Bool(_)
        | InfoValue::I64(_)
        | InfoValue::U64(_)
        | InfoValue::F64(_) => {}
    }
    total
}

fn info_logical_bytes(info: &Info) -> usize {
    let mut total = size_of::<Info>();
    for (key, value) in info.iter() {
        saturating_add_bytes(&mut total, size_of::<(String, InfoValue)>());
        saturating_add_bytes(&mut total, key.len());
        saturating_add_bytes(&mut total, info_value_logical_bytes(value));
    }
    total
}

fn reset_record_logical_bytes<O>(reset: &ResetRecord<O>) -> usize {
    size_of::<ResetRecord<O>>()
        .saturating_add(tensor_logical_bytes(&reset.observation))
        .saturating_add(info_logical_bytes(&reset.info))
}

fn empty_episode_logical_bytes<O, A, R>(reset: &ResetRecord<O>) -> usize {
    size_of::<Episode<O, A, R>>().saturating_add(reset_record_logical_bytes(reset))
}

/// A batch's deterministic logical bytes: its own record header plus every episode under the
/// accounting the active-episode byte budget uses (record headers, tensor shapes and values, info
/// payloads; allocator capacity and the shared metadata excluded). The threaded writer charges its
/// queue with this value; the header keeps every charge positive, so its budget also bounds how
/// many empty batches it holds.
pub(super) fn batch_logical_bytes<O, A, R>(batch: &TrajectoryBatch<O, A, R>) -> usize {
    let mut total = size_of::<TrajectoryBatch<O, A, R>>();
    for episode in &batch.episodes {
        total = total.saturating_add(empty_episode_logical_bytes::<O, A, R>(&episode.reset));
        for transition in &episode.transitions {
            total = total.saturating_add(transition_logical_bytes(transition));
        }
    }
    total
}

fn transition_logical_bytes<O, A, R>(transition: &Transition<O, A, R>) -> usize {
    size_of::<Transition<O, A, R>>()
        .saturating_add(tensor_logical_bytes(&transition.action))
        .saturating_add(tensor_logical_bytes(&transition.observation))
        .saturating_add(
            transition
                .final_observation
                .as_ref()
                .map_or(0, tensor_logical_bytes),
        )
        .saturating_add(info_logical_bytes(&transition.info))
}
