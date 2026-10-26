//! Stepping: admission, next-step reset preparation, the per-worker step and autoreset pass, and
//! publication of the assembled batch.

use std::fmt::{Debug, Formatter, Result as FmtResult};

use super::{
    SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetPreparationPhase,
    VectorStepReturn, WorkerState,
};
use crate::env::{Env, ResetReturn, StepReturn};
use crate::utils::error;
use crate::{
    EnvironmentOperation, GymnasiumError, Info, MutationDisposition, Result, VectorOperation,
};

/// Per-worker results gathered by one step, published together only once every worker has
/// succeeded and the batch has been proved.
struct StepBatch<E: Env> {
    observations: Vec<E::TensorLike>,
    infos: Vec<Option<E::InfoType>>,
    final_infos: Vec<Option<E::InfoType>>,
    rewards: Vec<E::RewardType>,
    terminations: Vec<bool>,
    truncations: Vec<bool>,
    auto_reset_mask: Vec<bool>,
    final_observation_mask: Vec<bool>,
    any_final_observation: bool,
    /// Same-step terminal observations by worker: empty until the first worker ends under
    /// same-step autoreset, then one slot per worker.
    final_observation_values: Vec<Option<E::TensorLike>>,
    committed_workers: Vec<usize>,
}

/// One worker's step as the shared step loop receives it, in worker order.
pub(in crate::env::vector) enum WorkerStep<E: Env> {
    /// Run the worker's step on the calling thread when the loop reaches it. A worker pending
    /// its next-step reset ignores this action, as the serial loop always has.
    Pending(E::ActionTensorLike),
    /// The worker's step already ran ahead of the loop (`SyncVectorEnv::step_threaded`); the loop
    /// consumes its result exactly where it would have run the step.
    Ran(Result<StepReturn<E>>),
    /// The worker's step never ran: an earlier worker's step was refused before any inner step
    /// ran, and the loop stops at that earlier worker before reaching this one.
    NotRun,
}

impl<E: Env> StepBatch<E> {
    /// A batch for `num_envs` workers that reuses `scratch`'s buffers; the buffers handed to the
    /// caller on publication are allocated afresh.
    fn new(scratch: StepScratch<E>, num_envs: usize) -> Self {
        let StepScratch {
            mut observations,
            mut infos,
            mut final_infos,
            mut final_observation_values,
            mut committed_workers,
        } = scratch;
        observations.clear();
        observations.reserve(num_envs);
        infos.clear();
        infos.resize_with(num_envs, || None);
        final_infos.clear();
        final_infos.resize_with(num_envs, || None);
        final_observation_values.clear();
        committed_workers.clear();
        committed_workers.reserve(num_envs);
        Self {
            observations,
            infos,
            final_infos,
            rewards: Vec::with_capacity(num_envs),
            terminations: Vec::with_capacity(num_envs),
            truncations: Vec::with_capacity(num_envs),
            auto_reset_mask: vec![false; num_envs],
            final_observation_mask: vec![false; num_envs],
            any_final_observation: false,
            final_observation_values,
            committed_workers,
        }
    }
}

/// The buffers of a [`StepBatch`] that publication does not hand to the caller, kept by the
/// vector between steps so that a steady-state step does not allocate them again. Every buffer
/// is empty between steps; a failed step drops them, and the next step allocates them anew.
pub(super) struct StepScratch<E: Env> {
    observations: Vec<E::TensorLike>,
    infos: Vec<Option<E::InfoType>>,
    final_infos: Vec<Option<E::InfoType>>,
    final_observation_values: Vec<Option<E::TensorLike>>,
    committed_workers: Vec<usize>,
}

impl<E: Env> Default for StepScratch<E> {
    fn default() -> Self {
        Self {
            observations: Vec::new(),
            infos: Vec::new(),
            final_infos: Vec::new(),
            final_observation_values: Vec::new(),
            committed_workers: Vec::new(),
        }
    }
}

impl<E: Env> Debug for StepScratch<E> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("StepScratch")
            .field("observations_capacity", &self.observations.capacity())
            .field("infos_capacity", &self.infos.capacity())
            .field("final_infos_capacity", &self.final_infos.capacity())
            .field(
                "final_observation_values_capacity",
                &self.final_observation_values.capacity(),
            )
            .field(
                "committed_workers_capacity",
                &self.committed_workers.capacity(),
            )
            .finish()
    }
}

impl<E> SyncVectorEnv<E>
where
    E: Env,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    fn ensure_step_allowed(&self) -> Result<()> {
        if self.close_started {
            return Err(super::super::validation::vector_operation_error(
                VectorOperation::Step,
                None,
                Vec::new(),
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError("step called after close began".to_string()),
            ));
        }
        if self.poisoned {
            return Err(super::super::validation::vector_operation_error(
                VectorOperation::Step,
                None,
                Vec::new(),
                MutationDisposition::Poisoned,
                GymnasiumError::EnvLifecycleError(
                    "step called while vector environment is poisoned; perform a full reset or close"
                        .to_string(),
                ),
            ));
        }
        Ok(())
    }

    /// Refuse a step that cannot run on every worker, then split the batched actions per worker.
    /// Nothing has been touched when this fails.
    pub(in crate::env::vector) fn admit_step(
        &self,
        actions: &E::ActionTensorLike,
    ) -> Result<Vec<E::ActionTensorLike>>
    where
        E: Env<InfoType = Info>,
    {
        use crate::space::Space;

        self.ensure_step_allowed()?;
        if let Some(issue) = self.batched_action_space.check(actions).issue() {
            return Err(super::sync_vector_env::refuse(
                VectorOperation::Step,
                None,
                GymnasiumError::SpaceError(format!(
                    "Vector action rejected by batched_action_space: {issue}"
                )),
            ));
        }

        for (worker_index, state) in self.states.iter().copied().enumerate() {
            match (state, self.auto_reset_mode) {
                (WorkerState::NeedsReset, _) => {
                    return Err(super::sync_vector_env::refuse(
                        VectorOperation::Step,
                        Some(worker_index),
                        GymnasiumError::EnvLifecycleError(format!(
                            "Vector worker {worker_index} step called before reset"
                        )),
                    ));
                }
                (WorkerState::Closed, _) => {
                    return Err(super::super::validation::vector_operation_error(
                        VectorOperation::Step,
                        Some(worker_index),
                        Vec::new(),
                        MutationDisposition::Closed,
                        GymnasiumError::EnvLifecycleError("step called after close".to_string()),
                    ));
                }
                (WorkerState::Done, VectorAutoResetMode::Disabled) => {
                    return Err(super::sync_vector_env::refuse(
                        VectorOperation::Step,
                        Some(worker_index),
                        GymnasiumError::EnvLifecycleError(format!(
                            "Vector worker {worker_index} step called after episode ended; call \
                             reset with a reset mask first"
                        )),
                    ));
                }
                (WorkerState::Done, VectorAutoResetMode::SameStep) => {
                    return Err(super::sync_vector_env::refuse(
                        VectorOperation::Step,
                        Some(worker_index),
                        GymnasiumError::EnvLifecycleError(format!(
                            "Vector worker {worker_index} is unexpectedly pending same-step reset"
                        )),
                    ));
                }
                (WorkerState::Done | WorkerState::Ready, VectorAutoResetMode::NextStep)
                | (
                    WorkerState::Ready,
                    VectorAutoResetMode::SameStep | VectorAutoResetMode::Disabled,
                ) => {}
            }
        }

        super::super::batching::split_batched_tensor::<E::ActionDType, E::ActionTensorLike>(
            actions,
            self.num_envs(),
            self.action_space.shape(),
        )
        .map_err(|source| super::sync_vector_env::refuse(VectorOperation::Step, None, source))
    }

    /// Prepare one candidate per worker that ended on an earlier step, in worker order, before any
    /// worker is touched. Nothing has been touched when this fails.
    pub(super) fn prepare_next_step_resets<P, F>(&self, prepare: &mut F) -> Result<Vec<P>>
    where
        E: Env<InfoType = Info>,
        F: FnMut(&[E], &[usize], VectorResetPreparationPhase) -> Result<Vec<P>>,
    {
        let next_indices = if self.auto_reset_mode == VectorAutoResetMode::NextStep {
            self.states
                .iter()
                .enumerate()
                .filter_map(|(index, state)| matches!(state, WorkerState::Done).then_some(index))
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        if next_indices.is_empty() {
            return Ok(Vec::new());
        }
        let prepared = error::catch_provider_call(EnvironmentOperation::SetParams, || {
            prepare(
                &self.envs,
                &next_indices,
                VectorResetPreparationPhase::NextStep,
            )
        })
        .map_err(|source| super::sync_vector_env::refuse(VectorOperation::Step, None, source))?;
        if prepared.len() != next_indices.len() {
            return Err(super::sync_vector_env::refuse(
                VectorOperation::Step,
                None,
                GymnasiumError::ValueError(format!(
                    "next-step reset preparation returned {} workers, expected {}",
                    prepared.len(),
                    next_indices.len()
                )),
            ));
        }
        Ok(prepared)
    }

    /// Commit one prepared candidate to a worker and reset it, as either autoreset mode does.
    ///
    /// The worker joins the committed prefix as soon as it has changed: after a parameter write
    /// that reports a commit, otherwise after the reset. `already_recorded` marks a worker that
    /// joined earlier in this step (a same-step reset follows the worker's own real step). A reset
    /// the worker reports as unchanged while the prefix is still empty is a refusal, exactly as in
    /// an explicit reset; any other reset failure poisons.
    fn commit_and_reset_worker<P, C>(
        &mut self,
        worker_index: usize,
        candidate: &P,
        already_recorded: bool,
        committed_workers: &mut Vec<usize>,
        commit: &mut C,
    ) -> Result<ResetReturn<E>>
    where
        C: FnMut(usize, &mut E, &P) -> Result<bool>,
    {
        let committed = match error::catch_provider_call(EnvironmentOperation::SetParams, || {
            commit(worker_index, &mut self.envs[worker_index], candidate)
        }) {
            Ok(committed) => committed,
            Err(source) => {
                return Err(self.poison(
                    VectorOperation::Step,
                    worker_index,
                    std::mem::take(committed_workers),
                    source,
                ));
            }
        };
        if committed && !already_recorded {
            committed_workers.push(worker_index);
        }
        let reset = match error::catch_provider_call(EnvironmentOperation::Reset, || {
            self.envs[worker_index].reset()
        }) {
            Ok(reset) => reset,
            // Nothing has been committed and the worker says it changed nothing: the vector is
            // as it was, and the worker stays pending its autoreset.
            Err(source) if committed_workers.is_empty() && error::reports_unchanged(&source) => {
                return Err(super::sync_vector_env::refuse(
                    VectorOperation::Step,
                    Some(worker_index),
                    source,
                ));
            }
            Err(source) => {
                return Err(self.poison(
                    VectorOperation::Step,
                    worker_index,
                    std::mem::take(committed_workers),
                    source,
                ));
            }
        };
        // A reported parameter commit above already recorded this worker.
        if !committed && !already_recorded {
            committed_workers.push(worker_index);
        }
        Ok(reset)
    }

    /// Prepare, commit and reset one worker that ended during this step.
    fn same_step_reset<P, F, C>(
        &mut self,
        worker_index: usize,
        committed_workers: &mut Vec<usize>,
        prepare: &mut F,
        commit: &mut C,
    ) -> Result<ResetReturn<E>>
    where
        F: FnMut(&[E], &[usize], VectorResetPreparationPhase) -> Result<Vec<P>>,
        C: FnMut(usize, &mut E, &P) -> Result<bool>,
    {
        let prepared = match error::catch_provider_call(EnvironmentOperation::SetParams, || {
            prepare(
                &self.envs,
                &[worker_index],
                VectorResetPreparationPhase::SameStep,
            )
        }) {
            Ok(prepared) => prepared,
            Err(source) => {
                return Err(self.poison(
                    VectorOperation::Step,
                    worker_index,
                    std::mem::take(committed_workers),
                    source,
                ));
            }
        };
        if prepared.len() != 1 {
            return Err(self.poison(
                VectorOperation::Step,
                worker_index,
                std::mem::take(committed_workers),
                GymnasiumError::ValueError(
                    "same-step reset preparation must return one worker".to_string(),
                ),
            ));
        }
        // The worker's own step already recorded it in the committed prefix.
        self.commit_and_reset_worker(worker_index, &prepared[0], true, committed_workers, commit)
    }

    /// Step with an injected reset preparation seam. The ordinary vector path
    /// supplies no-op callbacks; randomization uses the same method so
    /// NextStep candidates are staged before their resets and SameStep
    /// candidates are prepared only after a real terminal step.
    pub(crate) fn step_with_preparation<P, F, C>(
        &mut self,
        actions: E::ActionTensorLike,
        mut prepare: F,
        commit: C,
    ) -> Result<VectorStepReturn<Self>>
    where
        E: Env<InfoType = Info>,
        F: FnMut(&[E], &[usize], VectorResetPreparationPhase) -> Result<Vec<P>>,
        C: FnMut(usize, &mut E, &P) -> Result<bool>,
    {
        let actions = self.admit_step(&actions)?;
        let next_prepared = self.prepare_next_step_resets(&mut prepare)?;
        self.step_workers(
            actions.into_iter().map(WorkerStep::Pending),
            &next_prepared,
            prepare,
            commit,
        )
    }

    /// The step loop shared by the serial and threaded paths: visit every worker in order,
    /// resetting a worker pending its next-step reset, otherwise taking its step (running it
    /// now when it is still [`WorkerStep::Pending`]) and, under same-step autoreset, resetting
    /// it once it ends; then publish. The first failure in worker order stops the loop.
    pub(in crate::env::vector) fn step_workers<P, F, C>(
        &mut self,
        steps: impl IntoIterator<Item = WorkerStep<E>>,
        next_prepared: &[P],
        mut prepare: F,
        mut commit: C,
    ) -> Result<VectorStepReturn<Self>>
    where
        E: Env<InfoType = Info>,
        F: FnMut(&[E], &[usize], VectorResetPreparationPhase) -> Result<Vec<P>>,
        C: FnMut(usize, &mut E, &P) -> Result<bool>,
    {
        use num_traits::Zero;

        let num_envs = self.num_envs();
        let mut batch = StepBatch::<E>::new(std::mem::take(&mut self.step_scratch), num_envs);
        let mut next_cursor = 0_usize;

        for (worker_index, worker_step) in steps.into_iter().enumerate() {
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
                        let candidate = &next_prepared[next_cursor];
                        next_cursor += 1;
                        let reset = self.commit_and_reset_worker(
                            worker_index,
                            candidate,
                            false,
                            &mut batch.committed_workers,
                            &mut commit,
                        )?;
                        batch.rewards.push(E::RewardType::zero());
                        batch.terminations.push(false);
                        batch.truncations.push(false);
                        batch.infos[worker_index] = Some(reset.info);
                        batch.observations.push(reset.observation);
                        batch.auto_reset_mask[worker_index] = true;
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
                    let step = match worker_step {
                        WorkerStep::Pending(action) => {
                            error::catch_provider_call(EnvironmentOperation::Step, || {
                                self.envs[worker_index].step(action)
                            })
                        }
                        WorkerStep::Ran(result) => result,
                        WorkerStep::NotRun => Err(GymnasiumError::EnvLifecycleError(format!(
                            "Vector worker {worker_index} step was not run"
                        ))),
                    };
                    let step = match step {
                        Ok(step) => step,
                        Err(source) => {
                            return Err(self.poison(
                                VectorOperation::Step,
                                worker_index,
                                batch.committed_workers,
                                source,
                            ));
                        }
                    };
                    batch.committed_workers.push(worker_index);
                    let done = step.terminated || step.truncated;
                    batch.rewards.push(step.reward);
                    batch.terminations.push(step.terminated);
                    batch.truncations.push(step.truncated);

                    if done {
                        batch.final_observation_mask[worker_index] = true;
                        batch.any_final_observation = true;

                        match self.auto_reset_mode {
                            VectorAutoResetMode::NextStep | VectorAutoResetMode::Disabled => {
                                batch.final_infos[worker_index] = Some(step.info.clone());
                                batch.infos[worker_index] = Some(step.info);
                                batch.observations.push(step.observation);
                                self.states[worker_index] = WorkerState::Done;
                            }
                            VectorAutoResetMode::SameStep => {
                                batch.final_infos[worker_index] = Some(step.info);
                                if batch.final_observation_values.is_empty() {
                                    batch
                                        .final_observation_values
                                        .resize_with(num_envs, || None);
                                }
                                batch.final_observation_values[worker_index] =
                                    Some(step.observation);

                                let reset = self.same_step_reset(
                                    worker_index,
                                    &mut batch.committed_workers,
                                    &mut prepare,
                                    &mut commit,
                                )?;
                                batch.observations.push(reset.observation);
                                batch.infos[worker_index] = Some(reset.info);
                                batch.auto_reset_mask[worker_index] = true;
                                self.states[worker_index] = WorkerState::Ready;
                            }
                        }
                    } else {
                        batch.observations.push(step.observation);
                        batch.infos[worker_index] = Some(step.info);
                        self.states[worker_index] = WorkerState::Ready;
                    }
                }
            }
        }

        self.publish_step(batch)
    }

    /// Assemble and prove the batched step return, then publish the per-worker observations and
    /// autoreset mask. Every worker has already been stepped, so a failure here poisons.
    fn publish_step(&mut self, batch: StepBatch<E>) -> Result<VectorStepReturn<Self>>
    where
        E: Env<InfoType = Info>,
    {
        let StepBatch {
            mut observations,
            mut infos,
            mut final_infos,
            rewards,
            terminations,
            truncations,
            auto_reset_mask,
            final_observation_mask,
            any_final_observation,
            mut final_observation_values,
            mut committed_workers,
        } = batch;
        let num_envs = self.num_envs();

        let batched_observations =
            match error::catch_provider_call(EnvironmentOperation::Step, || {
                super::super::batching::batch_tensors::<E::DType, E::TensorLike>(
                    observations.iter(),
                )
            }) {
                Ok(observations) => observations,
                Err(source) => {
                    return Err(self.poison_unpublished(
                        VectorOperation::Step,
                        committed_workers,
                        source,
                    ));
                }
            };
        let final_observations = if any_final_observation {
            match error::catch_provider_call(EnvironmentOperation::Step, || {
                super::super::batching::batch_tensors::<E::DType, E::TensorLike>((0..num_envs).map(
                    |worker_index| {
                        final_observation_values
                            .get(worker_index)
                            .and_then(Option::as_ref)
                            .unwrap_or(&observations[worker_index])
                    },
                ))
            }) {
                Ok(observations) => Some(observations),
                Err(source) => {
                    return Err(self.poison_unpublished(
                        VectorOperation::Step,
                        committed_workers,
                        source,
                    ));
                }
            }
        } else {
            None
        };

        let vector_infos = match VectorInfo::from_optional_infos(num_envs, infos.drain(..)) {
            Ok(infos) => infos,
            Err(source) => {
                return Err(self.poison_unpublished(
                    VectorOperation::Step,
                    committed_workers,
                    source,
                ));
            }
        };
        let vector_final_infos =
            match VectorInfo::from_optional_infos(num_envs, final_infos.drain(..)) {
                Ok(infos) => infos,
                Err(source) => {
                    return Err(self.poison_unpublished(
                        VectorOperation::Step,
                        committed_workers,
                        source,
                    ));
                }
            };

        let step_return = VectorStepReturn {
            observations: batched_observations,
            rewards,
            terminations,
            truncations,
            infos: vector_infos,
            auto_reset_mask,
            final_observation_mask,
            final_observations,
            final_infos: vector_final_infos,
        };
        if let Err(source) = error::catch_provider_call(EnvironmentOperation::Step, || {
            step_return.validate_for(self)
        }) {
            return Err(self.poison_unpublished(VectorOperation::Step, committed_workers, source));
        }
        for (worker_index, observation) in observations.drain(..).enumerate() {
            self.last_observations[worker_index] = Some(observation);
        }
        self.autoreset_last_step
            .copy_from_slice(&step_return.auto_reset_mask);
        final_observation_values.clear();
        committed_workers.clear();
        self.step_scratch = StepScratch {
            observations,
            infos,
            final_infos,
            final_observation_values,
            committed_workers,
        };
        Ok(step_return)
    }
}
