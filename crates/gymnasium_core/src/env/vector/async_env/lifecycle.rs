//! Shutdown queues, bounded close waits and terminal cleanup accounting.

use super::{
    AsyncVectorEnv, Duration, Env, GymnasiumError, Info, Instant, MutationDisposition, Result,
    VectorOperation,
};

impl<E> AsyncVectorEnv<E>
where
    E: Env<InfoType = Info> + Send + 'static,
    E::TensorLike: Send,
    E::ActionTensorLike: Send,
    E::RewardType: Send,
{
    /// Queue close for every worker and wait up to `timeout` for all providers to finish.
    ///
    /// A timeout leaves the vector closing and unusable; a later close continues joining.
    /// Drop still joins without a deadline, including when provider code is stuck.
    ///
    /// # Errors
    /// Returns timeout or provider-close errors. Every provider is closed at most once.
    pub fn close_timeout(&mut self, timeout: Duration) -> Result<()> {
        self.close_until(Self::deadline(Some(timeout)))
    }

    pub(super) fn close_until(&mut self, deadline: Option<Instant>) -> Result<()> {
        self.inner.close_started = true;
        self.pending = None;
        for worker in &mut self.inner.envs {
            worker.shutdown();
        }
        let mut join_failure = None;
        for worker in &mut self.inner.envs {
            if let Err(error) = worker.join(deadline) {
                if matches!(error, GymnasiumError::AsyncTimeout(_)) {
                    return Err(error);
                }
                join_failure.get_or_insert(error);
            }
        }
        if let Some(error) = join_failure {
            return Err(error);
        }
        if self.close_failed {
            return Err(super::super::validation::vector_operation_error(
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
        let mut failures = Vec::new();
        let mut committed = Vec::new();
        for (index, worker) in self.inner.envs.iter_mut().enumerate() {
            // Keep a completion marker so a subsequent close never reads the channel again.
            if let Some(result) = worker.close_result.replace(Ok(())) {
                committed.push(index);
                if let Err(error) = result {
                    failures.push((index, error));
                }
            }
        }
        let mut failures = failures.into_iter();
        if let Some((index, first)) = failures.next() {
            self.close_failed = true;
            let additional = failures
                .map(|(worker, error)| format!("worker {worker}: {error}"))
                .collect::<Vec<_>>();
            let source = if additional.is_empty() {
                first
            } else {
                GymnasiumError::DependencyError(format!(
                    "{first}; additional close failures: {}",
                    additional.join("; ")
                ))
            };
            return Err(super::super::validation::vector_operation_error(
                VectorOperation::Close,
                Some(index),
                committed,
                MutationDisposition::ProviderUnknown,
                source,
            ));
        }
        Ok(())
    }
}

impl<E: Env<InfoType = Info> + 'static> Drop for AsyncVectorEnv<E> {
    fn drop(&mut self) {
        // Queue every shutdown before any Worker destructor joins. A stuck low-index
        // provider must not prevent other providers from receiving their close command.
        for worker in &mut self.inner.envs {
            worker.shutdown();
        }
    }
}
