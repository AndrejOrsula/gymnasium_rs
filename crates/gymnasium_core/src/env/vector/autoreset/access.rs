//! Observing and mutable doors: worker borrows, the aggregate disposition, cached-space refresh,
//! and the autoreset bookkeeping a caller can inspect.

use super::super::validation;
use super::SyncVectorEnv;
use super::construction::WorkerSpaces;
use crate::env::Env;
use crate::{GymnasiumError, MutationDisposition, Result, VectorOperation};

impl<E> SyncVectorEnv<E>
where
    E: Env,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    /// Borrows the scalar environments owned by this vector.
    #[must_use]
    pub fn envs(&self) -> &[E] {
        &self.envs
    }

    /// Returns the aggregate's last known mutation disposition.
    ///
    /// A mutable escape or a failed worker operation poisons the aggregate until a successful
    /// full reset. Once close starts, the owner is terminal and reports [`MutationDisposition::Closed`].
    #[must_use]
    pub fn disposition(&self) -> MutationDisposition {
        if self.close_started {
            MutationDisposition::Closed
        } else if self.poisoned {
            MutationDisposition::Poisoned
        } else {
            MutationDisposition::Unchanged
        }
    }

    fn ensure_mutable_access_allowed(&self) -> Result<()> {
        if self.close_started {
            Err(validation::vector_operation_error(
                VectorOperation::Reset,
                None,
                Vec::new(),
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError(
                    "mutable worker access called after close began".to_string(),
                ),
            ))
        } else {
            Ok(())
        }
    }

    /// Fallibly borrow all workers through the compatibility mutable-access door.
    ///
    /// Any mutable escape can change provider lifecycle or space state without this owner being
    /// able to observe which fields changed. The owner is therefore pessimistically poisoned and
    /// requires a successful full reset before stepping. Use [`Self::with_envs_mut`] when the
    /// cached spaces also need to be refreshed automatically.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::VectorOperationError`] for [`VectorOperation::Reset`] with
    /// [`MutationDisposition::Closed`] (source [`GymnasiumError::EnvLifecycleError`]) once close
    /// has begun.
    pub fn try_envs_mut(&mut self) -> Result<&mut [E]> {
        self.ensure_mutable_access_allowed()?;
        self.poisoned = true;
        Ok(&mut self.envs)
    }

    /// Mutably borrow all workers through the legacy slice API.
    ///
    /// This compatibility door pessimistically poisons the aggregate. It panics after close;
    /// callers that need a typed terminal error should use [`Self::try_envs_mut`]. Direct field
    /// mutation can also invalidate cached spaces, so call [`Self::refresh_spaces`] before the
    /// recovery reset when worker spaces may have changed.
    ///
    /// # Panics
    ///
    /// Panics once close has begun; use [`Self::try_envs_mut`] to receive that refusal as an
    /// error instead.
    #[must_use]
    pub fn envs_mut(&mut self) -> &mut [E] {
        self.try_envs_mut()
            .expect("SyncVectorEnv::envs_mut called after close")
    }

    /// Mutate all workers and refresh the aggregate's cached spaces afterwards.
    ///
    /// The owner remains poisoned even when refresh succeeds because arbitrary worker mutation
    /// may also have changed lifecycle state. A successful full reset is still required.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::VectorOperationError`] for [`VectorOperation::Reset`] with
    /// [`MutationDisposition::Closed`] (source [`GymnasiumError::EnvLifecycleError`]) once close
    /// has begun; `mutate` is not called then.
    /// If re-deriving the cached spaces fails, because a worker's space became incompatible with
    /// worker 0 ([`GymnasiumError::InvalidConfigError`]) or cannot be batched (see
    /// [`BatchSpace::new`](crate::BatchSpace::new)), returns
    /// [`GymnasiumError::VectorOperationError`] for [`VectorOperation::Reset`] with
    /// [`MutationDisposition::Poisoned`] wrapping that error.
    pub fn with_envs_mut<R>(&mut self, mutate: impl FnOnce(&mut [E]) -> R) -> Result<R>
    where
        E::ActionSpace: Clone,
        E::ObservationSpace: Clone,
    {
        self.ensure_mutable_access_allowed()?;
        self.poisoned = true;
        let result = mutate(&mut self.envs);
        self.refresh_spaces_inner().map_err(|source| {
            validation::vector_operation_error(
                VectorOperation::Reset,
                None,
                Vec::new(),
                MutationDisposition::Poisoned,
                source,
            )
        })?;
        Ok(result)
    }

    /// Refresh cached worker and batched spaces after a legacy [`Self::envs_mut`] mutation.
    ///
    /// This does not clear the pessimistic poison. Call a successful full reset afterwards.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::VectorOperationError`] for [`VectorOperation::Reset`] with
    /// [`MutationDisposition::Closed`] (source [`GymnasiumError::EnvLifecycleError`]) once close
    /// has begun.
    /// If re-deriving the cached spaces fails, because a worker's space became incompatible with
    /// worker 0 ([`GymnasiumError::InvalidConfigError`]) or cannot be batched (see
    /// [`BatchSpace::new`](crate::BatchSpace::new)), returns
    /// [`GymnasiumError::VectorOperationError`] for [`VectorOperation::Reset`] with
    /// [`MutationDisposition::Poisoned`] wrapping that error.
    pub fn refresh_spaces(&mut self) -> Result<()>
    where
        E::ActionSpace: Clone,
        E::ObservationSpace: Clone,
    {
        self.ensure_mutable_access_allowed()?;
        self.poisoned = true;
        self.refresh_spaces_inner().map_err(|source| {
            validation::vector_operation_error(
                VectorOperation::Reset,
                None,
                Vec::new(),
                MutationDisposition::Poisoned,
                source,
            )
        })
    }

    fn refresh_spaces_inner(&mut self) -> Result<()>
    where
        E::ActionSpace: Clone,
        E::ObservationSpace: Clone,
    {
        let spaces = WorkerSpaces::derive(&self.envs)?;
        self.action_space = spaces.action;
        self.observation_space = spaces.observation;
        self.batched_action_space = spaces.batched_action;
        self.batched_observation_space = spaces.batched_observation;
        Ok(())
    }

    /// Consumes the vector and returns its scalar environments.
    #[must_use]
    pub fn into_envs(self) -> Vec<E> {
        self.envs
    }

    /// Which lanes the most recent successful [`VectorEnv::step`] autoreset (both the same-step
    /// resets of [`VectorAutoResetMode::SameStep`] and the synthetic reset entries of
    /// [`VectorAutoResetMode::NextStep`]), with a lane's flag cleared again once an explicit
    /// [`VectorEnv::reset`] touches it. All `false` before the first step.
    ///
    /// This exposes the autoreset bookkeeping the env already performs so a caller holding the
    /// "don't masked-reset a lane that was just autoreset" invariant can enforce it — or use
    /// [`SyncVectorEnv::reset_checked`], which enforces it here.
    ///
    /// [`VectorEnv::step`]: super::VectorEnv::step
    /// [`VectorEnv::reset`]: super::VectorEnv::reset
    /// [`VectorAutoResetMode::SameStep`]: super::VectorAutoResetMode::SameStep
    /// [`VectorAutoResetMode::NextStep`]: super::VectorAutoResetMode::NextStep
    #[must_use]
    pub fn autoreset_last_step(&self) -> &[bool] {
        &self.autoreset_last_step
    }
}
