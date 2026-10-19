//! Private autoreset owner of the vector runtime (see the seam map in
//! [`super`]): [`SyncVectorEnv`]'s per-worker lifecycle state machine —
//! next-step/same-step reset scheduling, poison and close bookkeeping, and
//! full-reset recovery. Reset plans and produced returns are proved through
//! the sibling `validation` owner before worker state is published.
//!
//! The owner is split along its lifecycle: `construction` assembles workers
//! and derives the shared spaces, `access` holds the observing and mutable
//! doors, `reset` and `step` own the two scheduling paths, `threaded` runs a
//! step's inner environment calls on several threads for wrapped `Send`
//! workers, and `params` the per-lane parameter doors. Render and close stay
//! here with the shared state.

use super::validation::vector_operation_error;
use super::{
    BatchSpace, VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions, VectorResetPlan,
    VectorResetReturn, VectorStepReturn, batch_tensors, split_batched_tensor,
};
use crate::env::{Env, RenderOutput};
use crate::{
    EnvironmentOperation, GymnasiumError, Info, MutationDisposition, Result, VectorOperation,
    utils::error::catch_provider_call,
};

mod access;
mod construction;
mod params;
mod reset;
pub(super) mod step;
mod threaded;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WorkerState {
    NeedsReset,
    Ready,
    Done,
    Closed,
}

/// Point at which a wrapper prepares the parameters for an automatic reset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum VectorResetPreparationPhase {
    /// A worker ended on an earlier step and is reset at the start of this step.
    NextStep,
    /// A worker ended during this step and is reset immediately afterward.
    SameStep,
}

/// Synchronous vectorization wrapper for ordinary scalar [`Env`] instances.
///
/// A reset, step or render failure classified as [`MutationDisposition::ProviderUnknown`] or
/// [`MutationDisposition::Poisoned`] poisons the aggregate. While poisoned, stepping, rendering
/// and partial resets are rejected; a successful full-worker reset is the only in-place recovery and clears
/// the poison. Closing remains allowed and attempts every not-yet-attempted worker exactly once.
/// A failed close is terminal for this aggregate and is never retried, because the provider's
/// close state is unknown.
#[derive(Debug)]
pub struct SyncVectorEnv<E: Env> {
    pub(super) envs: Vec<E>,
    action_space: E::ActionSpace,
    observation_space: E::ObservationSpace,
    batched_action_space: BatchSpace<E::ActionSpace>,
    batched_observation_space: BatchSpace<E::ObservationSpace>,
    auto_reset_mode: VectorAutoResetMode,
    pub(super) states: Vec<WorkerState>,
    last_observations: Vec<Option<E::TensorLike>>,
    /// Which lanes the most recent successful [`VectorEnv::step`] autoreset (its
    /// `auto_reset_mask`), each cleared again once an explicit reset touches that lane. Backs
    /// [`SyncVectorEnv::autoreset_last_step`]/[`SyncVectorEnv::reset_checked`].
    autoreset_last_step: Vec<bool>,
    pub(super) poisoned: bool,
    close_attempted: Vec<bool>,
    /// Whether any lane has had a close attempted. `close_attempted` entries are
    /// only ever set, never cleared, so this monotone flag answers the
    /// "any close attempted" lifecycle guards without scanning every lane.
    pub(super) close_started: bool,
    close_failed: bool,
    /// Step buffers kept between steps (see `step::StepScratch`).
    step_scratch: step::StepScratch<E>,
}

/// A typed refusal raised before any worker was touched: the aggregate is exactly as it was.
pub(super) fn refuse(
    operation: VectorOperation,
    failed_worker: Option<usize>,
    source: GymnasiumError,
) -> GymnasiumError {
    vector_operation_error(
        operation,
        failed_worker,
        Vec::new(),
        MutationDisposition::Unchanged,
        source,
    )
}

impl<E: Env> SyncVectorEnv<E> {
    /// Poison the aggregate after a provider call failed at `failed_worker`. The call may have
    /// changed that worker before reporting, so its state is unknown until a full reset.
    fn poison(
        &mut self,
        operation: VectorOperation,
        failed_worker: usize,
        committed_workers: Vec<usize>,
        source: GymnasiumError,
    ) -> GymnasiumError {
        self.poisoned = true;
        vector_operation_error(
            operation,
            Some(failed_worker),
            committed_workers,
            MutationDisposition::ProviderUnknown,
            source,
        )
    }

    /// Poison the aggregate after every provider call succeeded but the batched return could not
    /// be assembled or proved, so the committed workers' results were never published.
    fn poison_unpublished(
        &mut self,
        operation: VectorOperation,
        committed_workers: Vec<usize>,
        source: GymnasiumError,
    ) -> GymnasiumError {
        self.poisoned = true;
        vector_operation_error(
            operation,
            None,
            committed_workers,
            MutationDisposition::Poisoned,
            source,
        )
    }

    fn ensure_render_allowed(&self) -> Result<()> {
        if self.close_started {
            return Err(vector_operation_error(
                VectorOperation::Render,
                None,
                Vec::new(),
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError("render called after close began".to_string()),
            ));
        }
        if self.poisoned {
            return Err(vector_operation_error(
                VectorOperation::Render,
                None,
                Vec::new(),
                MutationDisposition::Poisoned,
                GymnasiumError::EnvLifecycleError(
                    "render called while vector environment is poisoned; perform a full reset or close"
                        .to_string(),
                ),
            ));
        }
        Ok(())
    }
}

impl<E> VectorEnv for SyncVectorEnv<E>
where
    E: Env<InfoType = Info>,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    type DType = E::DType;
    type TensorLike = E::TensorLike;
    type BatchedTensorLike = E::TensorLike;
    type ActionDType = E::ActionDType;
    type ActionTensorLike = E::ActionTensorLike;
    type BatchedActionTensorLike = E::ActionTensorLike;
    type ActionSpace = E::ActionSpace;
    type ObservationSpace = E::ObservationSpace;
    type BatchedActionSpace = BatchSpace<E::ActionSpace>;
    type BatchedObservationSpace = BatchSpace<E::ObservationSpace>;
    type RewardType = E::RewardType;

    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        &self.batched_action_space
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        &self.batched_observation_space
    }

    fn reset(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        self.reset_with_preparation::<(), _, _>(
            options,
            |envs, _plan| Ok(vec![None; envs.len()]),
            |_worker_index, _env, _candidate| Ok(false),
        )
    }

    fn step(&mut self, actions: Self::BatchedActionTensorLike) -> Result<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        self.step_with_preparation::<(), _, _>(
            actions,
            |_envs, indices, _phase| Ok(vec![(); indices.len()]),
            |_worker_index, _env, _candidate| Ok(false),
        )
    }

    fn render(&mut self) -> Result<Vec<RenderOutput>> {
        self.ensure_render_allowed()?;

        let mut outputs = Vec::with_capacity(self.envs.len());
        let mut committed_workers = Vec::with_capacity(self.envs.len());
        for worker_index in 0..self.envs.len() {
            match catch_provider_call(EnvironmentOperation::Render, || {
                self.envs[worker_index].render()
            }) {
                Ok(output) => {
                    outputs.push(output);
                    committed_workers.push(worker_index);
                }
                Err(source) => {
                    // A render provider may have changed external state before returning or
                    // unwinding. The aggregate cannot observe that boundary, so recovery is a
                    // full reset (or close), just like a failed step/reset provider call.
                    return Err(self.poison(
                        VectorOperation::Render,
                        worker_index,
                        committed_workers,
                        source,
                    ));
                }
            }
        }
        Ok(outputs)
    }

    fn close(&mut self) -> Result<()> {
        if self.close_attempted.iter().all(|attempted| *attempted) {
            if self.close_failed {
                return Err(vector_operation_error(
                    VectorOperation::Close,
                    None,
                    Vec::new(),
                    MutationDisposition::Closed,
                    GymnasiumError::EnvLifecycleError(
                        "close was already attempted for every worker and at least one provider failed"
                            .to_string(),
                    ),
                ));
            }
            return Ok(());
        }

        let mut committed_workers = Vec::new();
        let mut failures = Vec::new();
        for (worker_index, env) in self.envs.iter_mut().enumerate() {
            if self.close_attempted[worker_index] {
                continue;
            }
            self.close_attempted[worker_index] = true;
            self.close_started = true;
            match catch_provider_call(EnvironmentOperation::Close, || env.close()) {
                Ok(()) => {
                    committed_workers.push(worker_index);
                    self.states[worker_index] = WorkerState::Closed;
                }
                Err(source) => failures.push((worker_index, source)),
            }
        }

        let mut failures = failures.into_iter();
        let Some((failed_worker, first_source)) = failures.next() else {
            return Ok(());
        };
        let additional = failures
            .map(|(worker, error)| format!("worker {worker}: {error}"))
            .collect::<Vec<_>>();
        let source = if additional.is_empty() {
            first_source
        } else {
            GymnasiumError::DependencyError(format!(
                "{first_source}; additional close failures: {}",
                additional.join("; ")
            ))
        };
        self.close_failed = true;
        Err(vector_operation_error(
            VectorOperation::Close,
            Some(failed_worker),
            committed_workers,
            MutationDisposition::ProviderUnknown,
            source,
        ))
    }
}
