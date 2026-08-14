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
use crate::{
    backend::{DType, TensorLike},
    split_batched_tensor, Env, GymnasiumError, GymnasiumResult, Info, VectorEnv, VectorResetReturn,
    VectorStepInfoSource, VectorStepObservationSource, VectorStepReturn,
};
use std::marker::PhantomData;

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

        let Some(current) = self.current.as_ref() else {
            return Err(GymnasiumError::EnvLifecycleError(
                "Cannot record a transition before recording a reset observation".to_string(),
            ));
        };
        EpisodeContinuity::resume(current)
            .admit_transition(
                current.transitions.len(),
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
