//! Core type and public trait implementation for persistent asynchronous vectors.

use std::fmt::{self, Debug, Formatter};
use std::time::{Duration, Instant};

use super::super::autoreset::SyncVectorEnv;
use super::super::{
    BatchSpace, VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorResetPlan,
    VectorResetReturn, VectorStepReturn,
};
use super::worker::Worker;
use crate::env::{Env, RenderOutput};
use crate::{GymnasiumError, Info, MutationDisposition, Result};

#[derive(Debug)]
pub(super) enum Pending {
    Reset(VectorResetPlan),
    Step { actions_dispatched: bool },
}

/// A vector with one persistent OS thread owning each scalar provider.
///
/// Admission and publication reuse [`SyncVectorEnv`]'s autoreset state machine. Only one
/// split-phase call may be pending. A wait timeout retains that call and all collected replies;
/// a subsequent wait continues it. Provider failures poison the vector until a full reset.
///
/// [`VectorEnv::close`] and destruction join every worker. **Drop can block indefinitely if a
/// provider is stuck inside step, reset, render or close. Rust cannot terminate such threads.**
/// [`Self::close_timeout`] bounds waiting and retains unfinished workers for a later close.
/// This type is unavailable on wasm32.
pub struct AsyncVectorEnv<E: Env<InfoType = Info> + 'static> {
    pub(super) inner: SyncVectorEnv<Worker<E>>,
    pub(super) pending: Option<Pending>,
    pub(super) close_failed: bool,
}

impl<E: Env<InfoType = Info> + 'static> Debug for AsyncVectorEnv<E> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncVectorEnv")
            .field("num_envs", &self.inner.envs.len())
            .field("pending", &self.pending)
            .finish_non_exhaustive()
    }
}

impl<E> AsyncVectorEnv<E>
where
    E: Env<InfoType = Info> + Send + 'static,
    E::TensorLike: Send,
    E::ActionTensorLike: Send,
    E::RewardType: Send,
{
    /// Construct persistent workers from acquired providers.
    ///
    /// # Errors
    /// Returns the construction errors of [`SyncVectorEnv::from_envs`] or a thread-spawn error.
    /// Acquired providers are closed and started threads joined on failure.
    pub fn from_envs(envs: Vec<E>, mode: VectorAutoResetMode) -> Result<Self> {
        Self::from_sync(SyncVectorEnv::from_envs(envs, mode)?)
    }

    /// Construct providers in factory order, then move each to its persistent thread.
    ///
    /// # Errors
    /// Returns factory, space-compatibility or thread-spawn errors after cleanup.
    pub fn from_env_fns<I, F>(factories: I, mode: VectorAutoResetMode) -> Result<Self>
    where
        I: IntoIterator<Item = F>,
        F: FnMut() -> Result<E>,
    {
        Self::from_sync(SyncVectorEnv::from_env_fns(factories, mode)?)
    }

    fn from_sync(inner: SyncVectorEnv<E>) -> Result<Self> {
        Ok(Self {
            inner: inner.map_fresh_workers(Worker::start)?,
            pending: None,
            close_failed: false,
        })
    }

    /// Last known aggregate lifecycle disposition.
    #[must_use]
    pub fn disposition(&self) -> MutationDisposition {
        self.inner.disposition()
    }

    pub(super) fn idle(&self, _call: &'static str) -> Result<()> {
        if self.inner.close_started {
            return Err(GymnasiumError::EnvLifecycleError(
                "call after close began".to_string(),
            ));
        }
        if let Some(pending) = &self.pending {
            return Err(GymnasiumError::AlreadyPendingCall(match pending {
                Pending::Reset(_) => "reset",
                Pending::Step { .. } => "step",
            }));
        }
        Ok(())
    }

    pub(super) fn waiting(&self, step: bool) -> Result<()> {
        if self.inner.close_started {
            return Err(GymnasiumError::EnvLifecycleError(
                "wait after close began".to_string(),
            ));
        }
        if !matches!(
            (&self.pending, step),
            (Some(Pending::Step { .. }), true) | (Some(Pending::Reset(_)), false)
        ) {
            return Err(GymnasiumError::NoAsyncCall(if step {
                "step"
            } else {
                "reset"
            }));
        }
        Ok(())
    }

    pub(super) fn deadline(timeout: Option<Duration>) -> Option<Instant> {
        timeout.and_then(|timeout| Instant::now().checked_add(timeout))
    }

    pub(super) fn account(&mut self, error: GymnasiumError, ran: Vec<usize>) -> GymnasiumError {
        match error {
            GymnasiumError::VectorOperationError {
                operation,
                failed_worker,
                disposition,
                source,
                ..
            } => {
                self.inner.poisoned = true;
                super::super::validation::vector_operation_error(
                    operation,
                    failed_worker,
                    ran,
                    if disposition == MutationDisposition::Poisoned {
                        disposition
                    } else {
                        MutationDisposition::ProviderUnknown
                    },
                    *source,
                )
            }
            other => other,
        }
    }
}

impl<E> VectorEnv for AsyncVectorEnv<E>
where
    E: Env<InfoType = Info> + Send + 'static,
    E::TensorLike: Send,
    E::ActionTensorLike: Send,
    E::RewardType: Send,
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
        self.inner.num_envs()
    }
    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.inner.auto_reset_mode()
    }
    fn action_space(&self) -> &Self::ActionSpace {
        self.inner.action_space()
    }
    fn observation_space(&self) -> &Self::ObservationSpace {
        self.inner.observation_space()
    }
    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        self.inner.batched_action_space()
    }
    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        self.inner.batched_observation_space()
    }
    fn step(&mut self, actions: Self::BatchedActionTensorLike) -> Result<VectorStepReturn<Self>> {
        self.step_async(actions)?;
        self.step_wait(None)
    }
    fn reset(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<Self>> {
        self.reset_async(options)?;
        self.reset_wait(None)
    }
    fn render(&mut self) -> Result<Vec<RenderOutput>> {
        self.idle("render")?;
        self.inner.render()
    }
    fn close(&mut self) -> Result<()> {
        self.close_until(None)
    }
}
