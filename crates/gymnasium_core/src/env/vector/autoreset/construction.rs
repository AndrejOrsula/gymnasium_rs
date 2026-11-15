//! Worker assembly: the construction guard that closes acquired workers when construction fails,
//! and the shared-space derivation construction and space refresh both prove.

use std::mem;

use super::step::StepScratch;
use super::{BatchSpace, SyncVectorEnv, VectorAutoResetMode, WorkerState, vector_operation_error};
use crate::env::Env;
use crate::space::SpaceCompatibility;
use crate::utils::error::catch_provider_call;
use crate::{
    EnvironmentOperation, GymnasiumError, MutationDisposition, Result, Space, VectorOperation,
};

/// Owns environments while [`SyncVectorEnv`] is being assembled.
///
/// Construction can fail after any number of environments have been acquired. The guard keeps
/// those environments alive until either construction succeeds or every acquired environment has
/// had `close` attempted. Its `Drop` implementation is deliberately best-effort for unwinding
/// paths, where no primary error can be returned to the caller.
struct ConstructionGuard<E: Env> {
    envs: Vec<E>,
    close_attempted: Vec<bool>,
    active: bool,
}

impl<E: Env> ConstructionGuard<E> {
    fn new(envs: Vec<E>) -> Self {
        let close_attempted = vec![false; envs.len()];
        Self {
            envs,
            close_attempted,
            active: true,
        }
    }

    fn push(&mut self, env: E) {
        self.envs.push(env);
        self.close_attempted.push(false);
    }

    fn fail(mut self, primary: GymnasiumError) -> GymnasiumError {
        match self.close_all() {
            Ok(()) => primary,
            Err(cleanup) => GymnasiumError::PrimaryAndCleanupError {
                primary: Box::new(primary),
                cleanup: Box::new(cleanup),
            },
        }
    }

    fn complete(mut self) -> Vec<E> {
        self.active = false;
        mem::take(&mut self.envs)
    }

    fn close_all(&mut self) -> Result<()> {
        let mut committed_workers = Vec::new();
        let mut failures = Vec::new();
        for worker_index in 0..self.envs.len() {
            if self.close_attempted[worker_index] {
                continue;
            }
            // Mark the stage before entering provider code. A panic or reentrant path must not
            // make this guard attempt that provider a second time.
            self.close_attempted[worker_index] = true;
            match catch_provider_call(EnvironmentOperation::Close, || {
                self.envs[worker_index].close()
            }) {
                Ok(()) => committed_workers.push(worker_index),
                Err(source) => failures.push((worker_index, source)),
            }
        }

        let mut failures = failures.into_iter();
        let Some((first_worker, first_source)) = failures.next() else {
            return Ok(());
        };
        let additional = failures
            .map(|(worker, source)| format!("worker {worker}: {source}"))
            .collect::<Vec<_>>();
        let source = if additional.is_empty() {
            first_source
        } else {
            GymnasiumError::DependencyError(format!(
                "worker {first_worker}: {first_source}; additional close failures: {}",
                additional.join("; ")
            ))
        };
        Err(vector_operation_error(
            VectorOperation::Close,
            Some(first_worker),
            committed_workers,
            MutationDisposition::ProviderUnknown,
            source,
        ))
    }
}

impl<E: Env> Drop for ConstructionGuard<E> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }

        for worker_index in 0..self.envs.len() {
            if self.close_attempted[worker_index] {
                continue;
            }
            // Mark before provider code, including during unwinding. This keeps cleanup
            // at-most-once even if a provider itself panics.
            self.close_attempted[worker_index] = true;
            let close_result = catch_provider_call(EnvironmentOperation::Close, || {
                self.envs[worker_index].close()
            });
            match close_result {
                Ok(()) => tracing::debug!(
                    worker_index,
                    "closed vector worker while unwinding failed construction"
                ),
                Err(source) => tracing::warn!(
                    worker_index,
                    error = ?source,
                    "failed to close vector worker while unwinding failed construction"
                ),
            }
        }
    }
}

/// The per-worker and batched spaces every worker shares, derived from worker 0 once every other
/// worker's spaces have been proved compatible with it.
pub(super) struct WorkerSpaces<E: Env> {
    pub(super) action: E::ActionSpace,
    pub(super) observation: E::ObservationSpace,
    pub(super) batched_action: BatchSpace<E::ActionSpace>,
    pub(super) batched_observation: BatchSpace<E::ObservationSpace>,
}

impl<E> WorkerSpaces<E>
where
    E: Env,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    pub(super) fn derive(envs: &[E]) -> Result<Self> {
        let Some(first) = envs.first() else {
            return Err(GymnasiumError::InvalidConfigError(
                "SyncVectorEnv requires at least one worker".to_string(),
            ));
        };
        let action_space = first.action_space().clone();
        let observation_space = first.observation_space().clone();
        for (worker_index, env) in envs.iter().enumerate().skip(1) {
            if matches!(
                action_space.compatibility(env.action_space()),
                SpaceCompatibility::Incompatible { .. }
            ) {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Worker {worker_index} action space is semantically incompatible with worker 0"
                )));
            }
            if matches!(
                observation_space.compatibility(env.observation_space()),
                SpaceCompatibility::Incompatible { .. }
            ) {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Worker {worker_index} observation space is semantically incompatible with worker 0"
                )));
            }
        }
        let num_envs = envs.len();
        let batched_action_space =
            BatchSpace::new::<E::ActionDType, E::ActionTensorLike>(action_space.clone(), num_envs)?;
        let batched_observation_space =
            BatchSpace::new::<E::DType, E::TensorLike>(observation_space.clone(), num_envs)?;
        Ok(Self {
            action: action_space,
            observation: observation_space,
            batched_action: batched_action_space,
            batched_observation: batched_observation_space,
        })
    }
}

impl<E> SyncVectorEnv<E>
where
    E: Env,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    /// Build a vector environment from already constructed workers.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] when there are no workers or a worker's
    /// action or observation space is incompatible with worker 0's, and propagates errors from
    /// [`BatchSpace::new`] for either space. Every acquired worker is closed before the error is
    /// returned; if any close fails, the result is [`GymnasiumError::PrimaryAndCleanupError`]
    /// whose cleanup is a [`GymnasiumError::VectorOperationError`] for [`VectorOperation::Close`].
    pub fn from_envs(envs: Vec<E>, auto_reset_mode: VectorAutoResetMode) -> Result<Self> {
        let guard = ConstructionGuard::new(envs);
        Self::from_construction_guard(guard, auto_reset_mode)
    }

    fn from_construction_guard(
        guard: ConstructionGuard<E>,
        auto_reset_mode: VectorAutoResetMode,
    ) -> Result<Self> {
        let spaces = match WorkerSpaces::derive(&guard.envs) {
            Ok(spaces) => spaces,
            Err(source) => return Err(guard.fail(source)),
        };
        let num_envs = guard.envs.len();
        let envs = guard.complete();
        Ok(Self {
            envs,
            batched_action_space: spaces.batched_action,
            batched_observation_space: spaces.batched_observation,
            action_space: spaces.action,
            observation_space: spaces.observation,
            auto_reset_mode,
            states: vec![WorkerState::NeedsReset; num_envs],
            last_observations: (0..num_envs).map(|_| None).collect(),
            autoreset_last_step: vec![false; num_envs],
            poisoned: false,
            close_attempted: vec![false; num_envs],
            close_started: false,
            close_failed: false,
            step_scratch: StepScratch::default(),
        })
    }

    /// Build a vector environment by calling each factory in order.
    ///
    /// # Errors
    ///
    /// Propagates the first factory error, after closing the workers built so far.
    /// Otherwise returns [`GymnasiumError::InvalidConfigError`] when there are no workers or a worker's
    /// action or observation space is incompatible with worker 0's, and propagates errors from
    /// [`BatchSpace::new`] for either space. Every acquired worker is closed before the error is
    /// returned; if any close fails, the result is [`GymnasiumError::PrimaryAndCleanupError`]
    /// whose cleanup is a [`GymnasiumError::VectorOperationError`] for [`VectorOperation::Close`].
    pub fn from_env_fns<I, F>(env_fns: I, auto_reset_mode: VectorAutoResetMode) -> Result<Self>
    where
        I: IntoIterator<Item = F>,
        F: FnMut() -> Result<E>,
    {
        let mut guard = ConstructionGuard::new(Vec::new());
        for mut env_fn in env_fns {
            match env_fn() {
                Ok(env) => guard.push(env),
                Err(source) => return Err(guard.fail(source)),
            }
        }
        Self::from_construction_guard(guard, auto_reset_mode)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<E: Env> SyncVectorEnv<E> {
    pub(in crate::env::vector) fn map_fresh_workers<
        F: Env<ActionSpace = E::ActionSpace, ObservationSpace = E::ObservationSpace>,
    >(
        self,
        mut map: impl FnMut(E) -> Result<F>,
    ) -> Result<SyncVectorEnv<F>> {
        let mut remaining = ConstructionGuard::new(self.envs);
        let mut acquired = ConstructionGuard::new(Vec::new());
        // Keep unstarted providers guarded while each worker thread is acquired.
        while !remaining.envs.is_empty() {
            let env = remaining.envs.remove(0);
            remaining.close_attempted.remove(0);
            match map(env) {
                Ok(worker) => acquired.push(worker),
                Err(source) => return Err(remaining.fail(acquired.fail(source))),
            }
        }
        Ok(SyncVectorEnv {
            envs: acquired.complete(),
            action_space: self.action_space,
            observation_space: self.observation_space,
            batched_action_space: self.batched_action_space,
            batched_observation_space: self.batched_observation_space,
            auto_reset_mode: self.auto_reset_mode,
            states: self.states,
            last_observations: (0..self.last_observations.len()).map(|_| None).collect(),
            autoreset_last_step: self.autoreset_last_step,
            poisoned: false,
            close_attempted: self.close_attempted,
            close_started: false,
            close_failed: false,
            step_scratch: StepScratch::default(),
        })
    }
}
