//! Threaded stepping for vectors of wrapped `Send` environments: every worker's inner step runs
//! ahead of the shared step loop, spread over scoped threads, while wrapper hooks, autoresets,
//! error selection and publication stay on the calling thread in worker order.

use std::num::NonZeroUsize;

use super::step::WorkerStep;
use super::{SyncVectorEnv, VectorResetPreparationPhase, VectorStepReturn, WorkerState};
use crate::env::{Env, StepReturn};
use crate::utils::error;
use crate::wrappers::WrappedEnv;
use crate::{EnvironmentOperation, GymnasiumError, Info, MutationDisposition, Result};

/// One worker's inner step, run on whichever thread owns its chunk.
struct InnerStep<'step, E: Env> {
    env: &'step mut E,
    action: Option<E::ActionTensorLike>,
    result: &'step mut Option<Result<StepReturn<E>>>,
}

impl<E> SyncVectorEnv<WrappedEnv<E>>
where
    E: Env<InfoType = Info> + Send,
    E::ActionTensorLike: Send,
    E::TensorLike: Send,
    E::RewardType: Send,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    /// [`VectorEnv::step`](crate::VectorEnv::step), with the workers' inner environment steps
    /// spread over up to `threads` threads (the calling thread included).
    ///
    /// Admission, every wrapper hook, next-step and same-step autoresets, error selection and
    /// publication run on the calling thread in worker order, as in
    /// [`VectorEnv::step`](crate::VectorEnv::step). Only each ready worker's inner
    /// [`Env::step`] moves: the workers are split into contiguous chunks, one per thread, each
    /// thread stepping its own workers' environments in order, and the results are gathered by
    /// worker index. The hooks run in three passes rather than per worker: every ready worker's
    /// action and pre-step hooks, then the inner steps, then every post-step and output hook.
    /// Each worker's stack and inner environment therefore see the same calls, in the same
    /// order, as on one thread; when the workers share no state (such as Rapier rows, which each
    /// own their world), every output is identical to the serial step's, and the first failure
    /// reported is the same worker's with the same source.
    ///
    /// The difference is on failure only. The serial step stops at the failing worker, so its
    /// error lists a committed prefix; here every ready worker's step may already have run, so
    /// the error's `committed_workers` also lists, in ascending order, every other worker whose
    /// inner step ran (completed or failed), and a refusal that left the serial aggregate
    /// unchanged instead poisons it with [`MutationDisposition::ProviderUnknown`] whenever such
    /// a worker exists. Workers whose wrappers refuse a step before any inner step runs keep the
    /// serial behavior: no inner step at or after the refusing worker runs.
    ///
    /// One thread, or one ready worker, runs every inner step on the calling thread without
    /// spawning. A threaded step spawns its scoped threads per call.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`VectorEnv::step`](crate::VectorEnv::step), with the failure
    /// report widened as described above.
    pub fn step_threaded(
        &mut self,
        actions: E::ActionTensorLike,
        threads: NonZeroUsize,
    ) -> Result<VectorStepReturn<Self>> {
        let mut prepare =
            |_envs: &[WrappedEnv<E>], indices: &[usize], _phase: VectorResetPreparationPhase| {
                Ok(vec![(); indices.len()])
            };
        let commit = |_worker_index: usize, _env: &mut WrappedEnv<E>, _candidate: &()| Ok(false);
        let actions = self.admit_step(&actions)?;
        let next_prepared = self.prepare_next_step_resets(&mut prepare)?;
        let (steps, ran) = self.run_steps_ahead(actions, threads);
        self.step_workers(steps, &next_prepared, prepare, commit)
            .map_err(|error| self.include_workers_run_ahead(error, &ran))
    }

    /// Begin every ready worker's step in worker order, run the inner steps on up to `threads`
    /// threads, then finish them in worker order. Returns one [`WorkerStep`] per worker and the
    /// workers whose inner step ran, ascending.
    fn run_steps_ahead(
        &mut self,
        actions: Vec<E::ActionTensorLike>,
        threads: NonZeroUsize,
    ) -> (Vec<WorkerStep<WrappedEnv<E>>>, Vec<usize>) {
        let num_envs = self.envs.len();
        let mut steps = Vec::with_capacity(num_envs);
        let mut inner_actions = Vec::with_capacity(num_envs);
        let mut refused = false;
        for (worker_index, action) in actions.into_iter().enumerate() {
            let inner_action = if self.states[worker_index] != WorkerState::Ready {
                // Only a worker pending its next-step reset reaches here (admission refused
                // every other state); the loop resets it and ignores its action.
                steps.push(WorkerStep::Pending(action));
                None
            } else if refused {
                steps.push(WorkerStep::NotRun);
                None
            } else {
                match error::catch_provider_call(EnvironmentOperation::Step, || {
                    self.envs[worker_index].begin_step(action)
                }) {
                    Ok(inner_action) => {
                        steps.push(WorkerStep::NotRun);
                        Some(inner_action)
                    }
                    Err(source) => {
                        // The serial loop stops here, so no later worker's step may run.
                        refused = true;
                        steps.push(WorkerStep::Ran(Err(source)));
                        None
                    }
                }
            };
            inner_actions.push(inner_action);
        }

        let mut inner_results = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        let mut jobs = Vec::new();
        for ((env, action), result) in self
            .envs
            .iter_mut()
            .zip(inner_actions)
            .zip(inner_results.iter_mut())
        {
            if let Some(action) = action {
                jobs.push(InnerStep {
                    env: env.inner_mut_for_step(),
                    action: Some(action),
                    result,
                });
            }
        }
        run_inner_steps(&mut jobs, threads);
        drop(jobs);

        let mut ran = Vec::new();
        for (worker_index, inner) in inner_results.into_iter().enumerate() {
            let Some(inner) = inner else {
                continue;
            };
            ran.push(worker_index);
            let finished = error::catch_provider_call(EnvironmentOperation::Step, || {
                self.envs[worker_index].finish_step(inner)
            });
            steps[worker_index] = WorkerStep::Ran(finished.map(|step| StepReturn {
                observation: step.observation,
                reward: step.reward,
                terminated: step.terminated,
                truncated: step.truncated,
                info: step.info,
            }));
        }
        (steps, ran)
    }

    /// Widen a failure of [`Self::step_threaded`] by the workers whose inner step ran ahead of
    /// the loop but which the loop never reached (or reached as the failing worker).
    fn include_workers_run_ahead(
        &mut self,
        error: GymnasiumError,
        ran: &[usize],
    ) -> GymnasiumError {
        let GymnasiumError::VectorOperationError {
            operation,
            failed_worker,
            mut committed_workers,
            disposition,
            source,
        } = error
        else {
            return error;
        };
        let reported = committed_workers.len();
        for &worker_index in ran {
            if failed_worker != Some(worker_index) && !committed_workers.contains(&worker_index) {
                committed_workers.push(worker_index);
            }
        }
        let disposition = if committed_workers.len() == reported {
            disposition
        } else {
            committed_workers.sort_unstable();
            // Other workers changed, so the aggregate is no longer as it was: a refusal becomes
            // the poison the serial loop reports once its committed prefix is non-empty.
            self.poisoned = true;
            if disposition == MutationDisposition::Unchanged {
                MutationDisposition::ProviderUnknown
            } else {
                disposition
            }
        };
        super::super::validation::vector_operation_error(
            operation,
            failed_worker,
            committed_workers,
            disposition,
            *source,
        )
    }
}

/// Run every job's inner step, splitting the jobs into contiguous chunks over up to `threads`
/// threads: the calling thread runs the first chunk and one scoped thread each of the others.
/// A panic inside an inner step is caught as that worker's error; any other panic resumes on
/// the calling thread.
fn run_inner_steps<E>(jobs: &mut [InnerStep<'_, E>], threads: NonZeroUsize)
where
    E: Env + Send,
    E::ActionTensorLike: Send,
    E::TensorLike: Send,
    E::RewardType: Send,
    E::InfoType: Send,
{
    let workers = threads.get().min(jobs.len());
    if workers <= 1 {
        run_chunk(jobs);
        return;
    }
    let chunk = jobs.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let mut chunks = jobs.chunks_mut(chunk);
        let first = chunks.next();
        let handles = chunks
            .map(|jobs| scope.spawn(move || run_chunk(jobs)))
            .collect::<Vec<_>>();
        if let Some(first) = first {
            run_chunk(first);
        }
        for handle in handles {
            if let Err(payload) = handle.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
}

/// Step each job's environment in order, on the current thread.
fn run_chunk<E: Env>(jobs: &mut [InnerStep<'_, E>]) {
    for job in jobs {
        if let Some(action) = job.action.take() {
            *job.result = Some(error::catch_provider_call(
                EnvironmentOperation::Step,
                || job.env.step(action),
            ));
        }
    }
}
