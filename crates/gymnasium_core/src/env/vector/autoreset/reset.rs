//! Explicit resets: plan admission, staged parameter preparation, provider resets, and the
//! full-reset recovery that clears the poison.

use super::{
    SyncVectorEnv, VectorEnv, VectorInfo, VectorResetOptions, VectorResetPlan, VectorResetReturn,
    WorkerState, batch_tensors,
};
use crate::env::Env;
use crate::utils::error;
use crate::{
    EnvironmentOperation, GymnasiumError, Info, MutationDisposition, Result, VectorOperation,
};

impl<E> SyncVectorEnv<E>
where
    E: Env,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    /// [`VectorEnv::reset`], but rejecting an explicit `reset_mask` that selects a lane the most
    /// recent step already autoreset (per [`SyncVectorEnv::autoreset_last_step`]).
    ///
    /// A masked reset is typically issued to give specific lanes a fresh episode (e.g. to correct
    /// per-lane statistics); selecting a lane that was autoreset in the same scheduling step
    /// double-resets the fresh episode the autoreset just started, which is almost always a
    /// caller bookkeeping bug. The rejection happens before any worker is touched
    /// ([`MutationDisposition::Unchanged`]). A full reset (no explicit mask) is an intentional
    /// global restart and is never rejected. Semantically legal double resets remain available
    /// through plain [`VectorEnv::reset`], whose behavior is unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::VectorOperationError`] for [`VectorOperation::Reset`] with
    /// [`MutationDisposition::Unchanged`], wrapping [`GymnasiumError::EnvLifecycleError`], when a
    /// correctly sized `reset_mask` selects a lane the previous step autoreset. Otherwise
    /// propagates errors from [`VectorEnv::reset`].
    pub fn reset_checked(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<Self>>
    where
        E: Env<InfoType = Info>,
    {
        if let Some(reset_mask) = options.reset_mask.as_deref()
            && reset_mask.len() == self.envs.len()
        {
            for (worker_index, selected) in reset_mask.iter().copied().enumerate() {
                if selected && self.autoreset_last_step[worker_index] {
                    return Err(super::refuse(
                        VectorOperation::Reset,
                        Some(worker_index),
                        GymnasiumError::EnvLifecycleError(format!(
                            "Vector worker {worker_index} was autoreset by the previous step; \
                                 a masked reset selecting it would double-reset the fresh episode \
                                 (use an unmasked full reset, or plain reset, if that is intended)"
                        )),
                    ));
                }
            }
        }
        // A wrong-length mask falls through to reset's own resolution error.
        VectorEnv::reset(self, options)
    }

    fn ensure_reset_allowed(&self, reset_mask: &[bool]) -> Result<()> {
        if self.close_started {
            return Err(super::vector_operation_error(
                VectorOperation::Reset,
                None,
                Vec::new(),
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError("reset called after close began".to_string()),
            ));
        }
        if self.poisoned && !reset_mask.iter().all(|reset| *reset) {
            return Err(super::vector_operation_error(
                VectorOperation::Reset,
                None,
                Vec::new(),
                MutationDisposition::Poisoned,
                GymnasiumError::EnvLifecycleError(
                    "poisoned vector environment requires a full-worker reset".to_string(),
                ),
            ));
        }
        Ok(())
    }

    /// Resolve and admit the complete reset before dispatching any provider call.
    pub(in crate::env::vector) fn admit_reset(
        &self,
        options: VectorResetOptions,
    ) -> Result<VectorResetPlan>
    where
        E: Env<InfoType = Info>,
    {
        let plan = options
            .resolve(self.num_envs())
            .map_err(|source| super::refuse(VectorOperation::Reset, None, source))?;
        let reset_mask = plan.reset_mask();
        self.ensure_reset_allowed(reset_mask)?;
        for (worker_index, should_reset) in reset_mask.iter().copied().enumerate() {
            if !should_reset && self.last_observations[worker_index].is_none() {
                return Err(super::refuse(
                    VectorOperation::Reset,
                    Some(worker_index),
                    GymnasiumError::EnvLifecycleError(format!(
                        "Vector worker {worker_index} has no cached observation; reset it first"
                    )),
                ));
            }
        }
        // Admit every selected worker's options before the first one resets, so an option one
        // worker refuses cannot leave earlier workers reset and the vector poisoned.
        for (worker_index, should_reset) in reset_mask.iter().copied().enumerate() {
            if !should_reset {
                continue;
            }
            let options = &plan.worker_options()[worker_index];
            error::catch_provider_call(EnvironmentOperation::Reset, || {
                self.envs[worker_index].preflight_reset_with(options)
            })
            .map_err(|source| super::refuse(VectorOperation::Reset, Some(worker_index), source))?;
        }

        Ok(plan)
    }

    /// Run a reset after a read-only plan check and an optional staged
    /// parameter preparation. The ordinary vector path supplies no-op
    /// callbacks; randomization wrappers use the same seam so all candidates
    /// are sampled and validated before the first provider reset is attempted.
    pub(crate) fn reset_with_preparation<P, F, C>(
        &mut self,
        options: VectorResetOptions,
        prepare: F,
        mut commit: C,
    ) -> Result<VectorResetReturn<Self>>
    where
        E: Env<InfoType = Info>,
        F: FnOnce(&[E], &VectorResetPlan) -> Result<Vec<Option<P>>>,
        C: FnMut(usize, &mut E, &P) -> Result<bool>,
    {
        let plan = self.admit_reset(options)?;
        let reset_mask = plan.reset_mask();

        let prepared = error::catch_provider_call(EnvironmentOperation::SetParams, || {
            prepare(&self.envs, &plan)
        })
        .map_err(|source| super::refuse(VectorOperation::Reset, None, source))?;
        if prepared.len() != self.num_envs() {
            return Err(super::refuse(
                VectorOperation::Reset,
                None,
                GymnasiumError::ValueError(format!(
                    "reset preparation returned {} workers, expected {}",
                    prepared.len(),
                    self.num_envs()
                )),
            ));
        }

        let mut committed_workers = Vec::with_capacity(self.num_envs());
        let mut params_committed = vec![false; self.num_envs()];
        for (worker_index, selected) in reset_mask.iter().copied().enumerate() {
            if !selected {
                continue;
            }
            let Some(candidate) = prepared[worker_index].as_ref() else {
                continue;
            };
            match error::catch_provider_call(EnvironmentOperation::SetParams, || {
                commit(worker_index, &mut self.envs[worker_index], candidate)
            }) {
                Ok(committed) => {
                    params_committed[worker_index] = committed;
                    if committed {
                        committed_workers.push(worker_index);
                    }
                }
                Err(source) => {
                    return Err(self.poison(
                        VectorOperation::Reset,
                        worker_index,
                        committed_workers,
                        source,
                    ));
                }
            }
        }

        // The already validated plan now enters the provider reset owner.
        // Parameter writes above are already part of the operation's committed prefix.
        self.reset_after_preparation(plan, committed_workers, params_committed)
    }

    pub(in crate::env::vector) fn reset_after_preparation(
        &mut self,
        plan: VectorResetPlan,
        mut committed_workers: Vec<usize>,
        params_committed: Vec<bool>,
    ) -> Result<VectorResetReturn<Self>>
    where
        E: Env<InfoType = Info>,
    {
        let num_envs = self.num_envs();
        let (reset_mask, worker_options) = plan.into_parts();
        let mut reset_infos = vec![None; num_envs];
        let mut reset_observations = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        // Parameter commits performed by the preparation seam already occupy this prefix.

        for (worker_index, (should_reset, worker_options)) in
            reset_mask.iter().copied().zip(worker_options).enumerate()
        {
            if should_reset {
                let reset_options = if params_committed[worker_index] {
                    worker_options.without_reserved_params()
                } else {
                    worker_options
                };
                let reset = match error::catch_provider_call(EnvironmentOperation::Reset, || {
                    self.envs[worker_index].reset_with(reset_options)
                }) {
                    Ok(reset) => reset,
                    // Nothing has been committed and the worker says it changed nothing (an
                    // option its preflight did not cover): the vector is as it was.
                    Err(source)
                        if committed_workers.is_empty() && error::reports_unchanged(&source) =>
                    {
                        return Err(super::refuse(
                            VectorOperation::Reset,
                            Some(worker_index),
                            source,
                        ));
                    }
                    Err(source) => {
                        return Err(self.poison(
                            VectorOperation::Reset,
                            worker_index,
                            committed_workers,
                            source,
                        ));
                    }
                };
                reset_infos[worker_index] = Some(reset.info);
                reset_observations[worker_index] = Some(reset.observation);
                // A parameter commit already recorded this worker in the prefix.
                if !params_committed[worker_index] {
                    committed_workers.push(worker_index);
                }
            }
        }

        let observations_result = error::catch_provider_call(EnvironmentOperation::Reset, || {
            batch_tensors::<E::DType, E::TensorLike>((0..num_envs).map(|worker_index| {
                if reset_mask[worker_index] {
                    reset_observations[worker_index]
                        .as_ref()
                        .expect("successful reset always stores its observation")
                } else {
                    self.last_observations[worker_index]
                        .as_ref()
                        .expect("unreset observations were preflighted")
                }
            }))
        });
        let observations = match observations_result {
            Ok(observations) => observations,
            Err(source) => {
                return Err(self.poison_unpublished(
                    VectorOperation::Reset,
                    committed_workers,
                    source,
                ));
            }
        };

        let infos = match VectorInfo::from_optional_infos(num_envs, reset_infos) {
            Ok(infos) => infos,
            Err(source) => {
                return Err(self.poison_unpublished(
                    VectorOperation::Reset,
                    committed_workers,
                    source,
                ));
            }
        };

        let reset_return = VectorResetReturn {
            observations,
            infos,
            reset_mask,
        };
        if let Err(source) = error::catch_provider_call(EnvironmentOperation::Reset, || {
            reset_return.validate_for(self)
        }) {
            return Err(self.poison_unpublished(VectorOperation::Reset, committed_workers, source));
        }

        for (worker_index, observation) in reset_observations.iter_mut().enumerate() {
            if let Some(observation) = observation.take() {
                self.last_observations[worker_index] = Some(observation);
                self.states[worker_index] = WorkerState::Ready;
                // An explicit reset supersedes any autoreset the previous step performed.
                self.autoreset_last_step[worker_index] = false;
            }
        }
        self.poisoned = false;
        Ok(reset_return)
    }
}
