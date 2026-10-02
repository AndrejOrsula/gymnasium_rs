//! Private autoreset owner of the vector runtime (see the seam map in
//! [`super`]): [`SyncVectorEnv`]'s per-worker lifecycle state machine —
//! next-step/same-step reset scheduling, poison and close bookkeeping, and
//! full-reset recovery. Reset plans and produced returns are proved through
//! the sibling `validation` owner before worker state is published.

use num_traits::Zero;

use super::validation::vector_operation_error;
use super::{
    BatchSpace, VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions, VectorResetPlan,
    VectorResetReturn, VectorStepReturn, batch_tensors, split_batched_tensor,
};
use crate::env::{Env, RenderOutput};
use crate::{
    EnvParams, EnvironmentOperation, GymnasiumError, Info, MutationDisposition, Result, Space,
    VectorOperation,
    space::SpaceCompatibility,
    utils::error::{catch_provider_call, reports_unchanged},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WorkerState {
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
        std::mem::take(&mut self.envs)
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

/// Synchronous vectorization wrapper for ordinary scalar [`Env`] instances.
///
/// A reset, step or render failure classified as [`MutationDisposition::ProviderUnknown`] or
/// [`MutationDisposition::Poisoned`] poisons the aggregate. While poisoned, stepping, rendering
/// and partial resets are rejected; a successful full-worker reset is the only in-place recovery and clears
/// the poison. Closing remains allowed and attempts every not-yet-attempted worker exactly once.
/// A failed close is terminal for this aggregate and is never retried, because the provider's
/// close state is unknown.
pub struct SyncVectorEnv<E: Env> {
    envs: Vec<E>,
    action_space: E::ActionSpace,
    observation_space: E::ObservationSpace,
    batched_action_space: BatchSpace<E::ActionSpace>,
    batched_observation_space: BatchSpace<E::ObservationSpace>,
    auto_reset_mode: VectorAutoResetMode,
    states: Vec<WorkerState>,
    last_observations: Vec<Option<E::TensorLike>>,
    /// Which lanes the most recent successful [`VectorEnv::step`] autoreset (its
    /// `auto_reset_mask`), each cleared again once an explicit reset touches that lane. Backs
    /// [`SyncVectorEnv::autoreset_last_step`]/[`SyncVectorEnv::reset_checked`].
    autoreset_last_step: Vec<bool>,
    poisoned: bool,
    close_attempted: Vec<bool>,
    /// Whether any lane has had a close attempted. `close_attempted` entries are
    /// only ever set, never cleared, so this monotone flag answers the
    /// "any close attempted" lifecycle guards without scanning every lane.
    close_started: bool,
    close_failed: bool,
}

impl<E> SyncVectorEnv<E>
where
    E: Env,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    pub fn from_envs(envs: Vec<E>, auto_reset_mode: VectorAutoResetMode) -> Result<Self> {
        let guard = ConstructionGuard::new(envs);
        Self::from_construction_guard(guard, auto_reset_mode)
    }

    fn from_construction_guard(
        guard: ConstructionGuard<E>,
        auto_reset_mode: VectorAutoResetMode,
    ) -> Result<Self> {
        let Some(first) = guard.envs.first() else {
            return Err(guard.fail(GymnasiumError::InvalidConfigError(
                "SyncVectorEnv requires at least one worker".to_string(),
            )));
        };
        let action_space = first.action_space().clone();
        let observation_space = first.observation_space().clone();

        for (worker_index, env) in guard.envs.iter().enumerate().skip(1) {
            if matches!(
                action_space.compatibility(env.action_space()),
                SpaceCompatibility::Incompatible { .. }
            ) {
                return Err(guard.fail(GymnasiumError::InvalidConfigError(format!(
                    "Worker {worker_index} action space is semantically incompatible with worker 0"
                ))));
            }
            if matches!(
                observation_space.compatibility(env.observation_space()),
                SpaceCompatibility::Incompatible { .. }
            ) {
                return Err(guard.fail(GymnasiumError::InvalidConfigError(format!(
                    "Worker {worker_index} observation space is semantically incompatible with \
                     worker 0"
                ))));
            }
        }

        let num_envs = guard.envs.len();
        let batched_action_space = match BatchSpace::new::<E::ActionDType, E::ActionTensorLike>(
            action_space.clone(),
            num_envs,
        ) {
            Ok(space) => space,
            Err(source) => return Err(guard.fail(source)),
        };
        let batched_observation_space =
            match BatchSpace::new::<E::DType, E::TensorLike>(observation_space.clone(), num_envs) {
                Ok(space) => space,
                Err(source) => return Err(guard.fail(source)),
            };
        let envs = guard.complete();
        Ok(Self {
            envs,
            batched_action_space,
            batched_observation_space,
            action_space,
            observation_space,
            auto_reset_mode,
            states: vec![WorkerState::NeedsReset; num_envs],
            last_observations: (0..num_envs).map(|_| None).collect(),
            autoreset_last_step: vec![false; num_envs],
            poisoned: false,
            close_attempted: vec![false; num_envs],
            close_started: false,
            close_failed: false,
        })
    }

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
            Err(vector_operation_error(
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
    #[must_use]
    pub fn envs_mut(&mut self) -> &mut [E] {
        self.try_envs_mut()
            .expect("SyncVectorEnv::envs_mut called after close")
    }

    /// Mutate all workers and refresh the aggregate's cached spaces afterwards.
    ///
    /// The owner remains poisoned even when refresh succeeds because arbitrary worker mutation
    /// may also have changed lifecycle state. A successful full reset is still required.
    pub fn with_envs_mut<R>(&mut self, mutate: impl FnOnce(&mut [E]) -> R) -> Result<R>
    where
        E::ActionSpace: Clone,
        E::ObservationSpace: Clone,
    {
        self.ensure_mutable_access_allowed()?;
        self.poisoned = true;
        let result = mutate(&mut self.envs);
        self.refresh_spaces_inner().map_err(|source| {
            vector_operation_error(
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
    pub fn refresh_spaces(&mut self) -> Result<()>
    where
        E::ActionSpace: Clone,
        E::ObservationSpace: Clone,
    {
        self.ensure_mutable_access_allowed()?;
        self.poisoned = true;
        self.refresh_spaces_inner().map_err(|source| {
            vector_operation_error(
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
        let Some(first) = self.envs.first() else {
            return Err(GymnasiumError::InvalidConfigError(
                "SyncVectorEnv requires at least one worker".to_string(),
            ));
        };
        let action_space = first.action_space().clone();
        let observation_space = first.observation_space().clone();
        for (worker_index, env) in self.envs.iter().enumerate().skip(1) {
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
        let num_envs = self.envs.len();
        let batched_action_space =
            BatchSpace::new::<E::ActionDType, E::ActionTensorLike>(action_space.clone(), num_envs)?;
        let batched_observation_space =
            BatchSpace::new::<E::DType, E::TensorLike>(observation_space.clone(), num_envs)?;
        self.action_space = action_space;
        self.observation_space = observation_space;
        self.batched_action_space = batched_action_space;
        self.batched_observation_space = batched_observation_space;
        Ok(())
    }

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
    #[must_use]
    pub fn autoreset_last_step(&self) -> &[bool] {
        &self.autoreset_last_step
    }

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
    pub fn reset_checked(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<Self>>
    where
        E: Env<InfoType = Info>,
    {
        if let Some(reset_mask) = options.reset_mask.as_deref()
            && reset_mask.len() == self.envs.len()
        {
            for (worker_index, selected) in reset_mask.iter().copied().enumerate() {
                if selected && self.autoreset_last_step[worker_index] {
                    return Err(vector_operation_error(
                        VectorOperation::Reset,
                        Some(worker_index),
                        Vec::new(),
                        MutationDisposition::Unchanged,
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

    fn ensure_step_allowed(&self) -> Result<()> {
        if self.close_started {
            return Err(vector_operation_error(
                VectorOperation::Step,
                None,
                Vec::new(),
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError("step called after close began".to_string()),
            ));
        }
        if self.poisoned {
            return Err(vector_operation_error(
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

    fn ensure_reset_allowed(&self, reset_mask: &[bool]) -> Result<()> {
        if self.close_started {
            return Err(vector_operation_error(
                VectorOperation::Reset,
                None,
                Vec::new(),
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError("reset called after close began".to_string()),
            ));
        }
        if self.poisoned && !reset_mask.iter().all(|reset| *reset) {
            return Err(vector_operation_error(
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
        let plan = options.resolve(self.num_envs()).map_err(|source| {
            vector_operation_error(
                VectorOperation::Reset,
                None,
                Vec::new(),
                MutationDisposition::Unchanged,
                source,
            )
        })?;
        let reset_mask = plan.reset_mask();
        self.ensure_reset_allowed(reset_mask)?;
        for (worker_index, should_reset) in reset_mask.iter().copied().enumerate() {
            if !should_reset && self.last_observations[worker_index].is_none() {
                return Err(vector_operation_error(
                    VectorOperation::Reset,
                    Some(worker_index),
                    Vec::new(),
                    MutationDisposition::Unchanged,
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
            catch_provider_call(EnvironmentOperation::Reset, || {
                self.envs[worker_index].preflight_reset_with(options)
            })
            .map_err(|source| {
                vector_operation_error(
                    VectorOperation::Reset,
                    Some(worker_index),
                    Vec::new(),
                    MutationDisposition::Unchanged,
                    source,
                )
            })?;
        }

        let prepared = catch_provider_call(EnvironmentOperation::SetParams, || {
            prepare(&self.envs, &plan)
        })
        .map_err(|source| {
            vector_operation_error(
                VectorOperation::Reset,
                None,
                Vec::new(),
                MutationDisposition::Unchanged,
                source,
            )
        })?;
        if prepared.len() != self.num_envs() {
            return Err(vector_operation_error(
                VectorOperation::Reset,
                None,
                Vec::new(),
                MutationDisposition::Unchanged,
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
            match catch_provider_call(EnvironmentOperation::SetParams, || {
                commit(worker_index, &mut self.envs[worker_index], candidate)
            }) {
                Ok(committed) => {
                    params_committed[worker_index] = committed;
                    if committed {
                        committed_workers.push(worker_index);
                    }
                }
                Err(source) => {
                    self.poisoned = true;
                    return Err(vector_operation_error(
                        VectorOperation::Reset,
                        Some(worker_index),
                        committed_workers,
                        MutationDisposition::ProviderUnknown,
                        source,
                    ));
                }
            }
        }

        // The already validated plan now enters the provider reset owner.
        // Parameter writes above are already part of the operation's committed prefix.
        self.reset_after_preparation(plan, committed_workers, params_committed)
    }

    fn reset_after_preparation(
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
        let mut reset_infos = (0..num_envs).map(|_| None).collect::<Vec<_>>();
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
                let reset = match catch_provider_call(EnvironmentOperation::Reset, || {
                    self.envs[worker_index].reset_with(reset_options)
                }) {
                    Ok(reset) => reset,
                    // Nothing has been committed and the worker says it changed nothing (an
                    // option its preflight did not cover): the vector is as it was.
                    Err(source) if committed_workers.is_empty() && reports_unchanged(&source) => {
                        return Err(vector_operation_error(
                            VectorOperation::Reset,
                            Some(worker_index),
                            committed_workers,
                            MutationDisposition::Unchanged,
                            source,
                        ));
                    }
                    Err(source) => {
                        self.poisoned = true;
                        return Err(vector_operation_error(
                            VectorOperation::Reset,
                            Some(worker_index),
                            committed_workers,
                            MutationDisposition::ProviderUnknown,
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

        let observations_result = catch_provider_call(EnvironmentOperation::Reset, || {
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
                self.poisoned = true;
                return Err(vector_operation_error(
                    VectorOperation::Reset,
                    None,
                    committed_workers,
                    MutationDisposition::Poisoned,
                    source,
                ));
            }
        };

        let infos = match VectorInfo::from_optional_infos(num_envs, reset_infos) {
            Ok(infos) => infos,
            Err(source) => {
                self.poisoned = true;
                return Err(vector_operation_error(
                    VectorOperation::Reset,
                    None,
                    committed_workers,
                    MutationDisposition::Poisoned,
                    source,
                ));
            }
        };

        let reset_return = VectorResetReturn {
            observations,
            infos,
            reset_mask,
        };
        if let Err(source) = catch_provider_call(EnvironmentOperation::Reset, || {
            reset_return.validate_for(self)
        }) {
            self.poisoned = true;
            return Err(vector_operation_error(
                VectorOperation::Reset,
                None,
                committed_workers,
                MutationDisposition::Poisoned,
                source,
            ));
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

    /// Step with an injected reset preparation seam. The ordinary vector path
    /// supplies no-op callbacks; randomization uses the same method so
    /// NextStep candidates are staged before their resets and SameStep
    /// candidates are prepared only after a real terminal step.
    pub(crate) fn step_with_preparation<P, F, C>(
        &mut self,
        actions: E::ActionTensorLike,
        mut prepare: F,
        mut commit: C,
    ) -> Result<VectorStepReturn<Self>>
    where
        E: Env<InfoType = Info>,
        F: FnMut(&[E], &[usize], VectorResetPreparationPhase) -> Result<Vec<P>>,
        C: FnMut(usize, &mut E, &P) -> Result<bool>,
    {
        self.ensure_step_allowed()?;
        if let Some(issue) = self.batched_action_space.check(&actions).issue() {
            return Err(vector_operation_error(
                VectorOperation::Step,
                None,
                Vec::new(),
                MutationDisposition::Unchanged,
                GymnasiumError::SpaceError(format!(
                    "Vector action rejected by batched_action_space: {issue}"
                )),
            ));
        }

        for (worker_index, state) in self.states.iter().copied().enumerate() {
            match (state, self.auto_reset_mode) {
                (WorkerState::NeedsReset, _) => {
                    return Err(vector_operation_error(
                        VectorOperation::Step,
                        Some(worker_index),
                        Vec::new(),
                        MutationDisposition::Unchanged,
                        GymnasiumError::EnvLifecycleError(format!(
                            "Vector worker {worker_index} step called before reset"
                        )),
                    ));
                }
                (WorkerState::Closed, _) => {
                    return Err(vector_operation_error(
                        VectorOperation::Step,
                        Some(worker_index),
                        Vec::new(),
                        MutationDisposition::Closed,
                        GymnasiumError::EnvLifecycleError("step called after close".to_string()),
                    ));
                }
                (WorkerState::Done, VectorAutoResetMode::Disabled) => {
                    return Err(vector_operation_error(
                        VectorOperation::Step,
                        Some(worker_index),
                        Vec::new(),
                        MutationDisposition::Unchanged,
                        GymnasiumError::EnvLifecycleError(format!(
                            "Vector worker {worker_index} step called after episode ended; call \
                             reset with a reset mask first"
                        )),
                    ));
                }
                (WorkerState::Done, VectorAutoResetMode::SameStep) => {
                    return Err(vector_operation_error(
                        VectorOperation::Step,
                        Some(worker_index),
                        Vec::new(),
                        MutationDisposition::Unchanged,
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

        let actions = split_batched_tensor::<E::ActionDType, E::ActionTensorLike>(
            &actions,
            self.num_envs(),
            self.action_space.shape(),
        )
        .map_err(|source| {
            vector_operation_error(
                VectorOperation::Step,
                None,
                Vec::new(),
                MutationDisposition::Unchanged,
                source,
            )
        })?;

        let next_indices = if self.auto_reset_mode == VectorAutoResetMode::NextStep {
            self.states
                .iter()
                .enumerate()
                .filter_map(|(index, state)| matches!(state, WorkerState::Done).then_some(index))
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let next_prepared = if next_indices.is_empty() {
            Vec::new()
        } else {
            let prepared = catch_provider_call(EnvironmentOperation::SetParams, || {
                prepare(
                    &self.envs,
                    &next_indices,
                    VectorResetPreparationPhase::NextStep,
                )
            })
            .map_err(|source| {
                vector_operation_error(
                    VectorOperation::Step,
                    None,
                    Vec::new(),
                    MutationDisposition::Unchanged,
                    source,
                )
            })?;
            if prepared.len() != next_indices.len() {
                return Err(vector_operation_error(
                    VectorOperation::Step,
                    None,
                    Vec::new(),
                    MutationDisposition::Unchanged,
                    GymnasiumError::ValueError(format!(
                        "next-step reset preparation returned {} workers, expected {}",
                        prepared.len(),
                        next_indices.len()
                    )),
                ));
            }
            prepared
        };

        let num_envs = self.num_envs();
        let mut observations = Vec::with_capacity(num_envs);
        let mut infos = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        let mut final_infos = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        let mut rewards = Vec::with_capacity(num_envs);
        let mut terminations = Vec::with_capacity(num_envs);
        let mut truncations = Vec::with_capacity(num_envs);
        let mut auto_reset_mask = vec![false; num_envs];
        let mut final_observation_mask = vec![false; num_envs];
        let mut any_final_observation = false;
        let mut final_observation_values = None;
        let mut committed_workers = Vec::with_capacity(num_envs);
        let mut next_cursor = 0_usize;

        for (worker_index, action) in actions.into_iter().enumerate() {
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
                        let committed =
                            match catch_provider_call(EnvironmentOperation::SetParams, || {
                                commit(worker_index, &mut self.envs[worker_index], candidate)
                            }) {
                                Ok(committed) => committed,
                                Err(source) => {
                                    self.poisoned = true;
                                    return Err(vector_operation_error(
                                        VectorOperation::Step,
                                        Some(worker_index),
                                        committed_workers,
                                        MutationDisposition::ProviderUnknown,
                                        source,
                                    ));
                                }
                            };
                        if committed {
                            committed_workers.push(worker_index);
                        }
                        let reset = match catch_provider_call(EnvironmentOperation::Reset, || {
                            self.envs[worker_index].reset()
                        }) {
                            Ok(reset) => reset,
                            Err(source) => {
                                self.poisoned = true;
                                return Err(vector_operation_error(
                                    VectorOperation::Step,
                                    Some(worker_index),
                                    committed_workers,
                                    MutationDisposition::ProviderUnknown,
                                    source,
                                ));
                            }
                        };
                        // The parameter commit above already recorded this worker.
                        if !committed {
                            committed_workers.push(worker_index);
                        }
                        rewards.push(E::RewardType::zero());
                        terminations.push(false);
                        truncations.push(false);
                        infos[worker_index] = Some(reset.info);
                        observations.push(reset.observation);
                        auto_reset_mask[worker_index] = true;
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
                    let step = match catch_provider_call(EnvironmentOperation::Step, || {
                        self.envs[worker_index].step(action)
                    }) {
                        Ok(step) => step,
                        Err(source) => {
                            self.poisoned = true;
                            return Err(vector_operation_error(
                                VectorOperation::Step,
                                Some(worker_index),
                                committed_workers,
                                MutationDisposition::ProviderUnknown,
                                source,
                            ));
                        }
                    };
                    committed_workers.push(worker_index);
                    let done = step.terminated || step.truncated;
                    rewards.push(step.reward);
                    terminations.push(step.terminated);
                    truncations.push(step.truncated);

                    if done {
                        final_observation_mask[worker_index] = true;
                        any_final_observation = true;

                        match self.auto_reset_mode {
                            VectorAutoResetMode::NextStep | VectorAutoResetMode::Disabled => {
                                final_infos[worker_index] = Some(step.info.clone());
                                infos[worker_index] = Some(step.info);
                                observations.push(step.observation);
                                self.states[worker_index] = WorkerState::Done;
                            }
                            VectorAutoResetMode::SameStep => {
                                final_infos[worker_index] = Some(step.info);
                                let final_observations = final_observation_values
                                    .get_or_insert_with(|| {
                                        (0..num_envs).map(|_| None).collect::<Vec<_>>()
                                    });
                                final_observations[worker_index] = Some(step.observation);

                                let prepared = match catch_provider_call(
                                    EnvironmentOperation::SetParams,
                                    || {
                                        prepare(
                                            &self.envs,
                                            &[worker_index],
                                            VectorResetPreparationPhase::SameStep,
                                        )
                                    },
                                ) {
                                    Ok(prepared) => prepared,
                                    Err(source) => {
                                        self.poisoned = true;
                                        return Err(vector_operation_error(
                                            VectorOperation::Step,
                                            Some(worker_index),
                                            committed_workers,
                                            MutationDisposition::ProviderUnknown,
                                            source,
                                        ));
                                    }
                                };
                                if prepared.len() != 1 {
                                    self.poisoned = true;
                                    return Err(vector_operation_error(
                                        VectorOperation::Step,
                                        Some(worker_index),
                                        committed_workers,
                                        MutationDisposition::ProviderUnknown,
                                        GymnasiumError::ValueError(
                                            "same-step reset preparation must return one worker"
                                                .to_string(),
                                        ),
                                    ));
                                }
                                if let Err(source) =
                                    catch_provider_call(EnvironmentOperation::SetParams, || {
                                        commit(
                                            worker_index,
                                            &mut self.envs[worker_index],
                                            &prepared[0],
                                        )
                                    })
                                {
                                    self.poisoned = true;
                                    return Err(vector_operation_error(
                                        VectorOperation::Step,
                                        Some(worker_index),
                                        committed_workers,
                                        MutationDisposition::ProviderUnknown,
                                        source,
                                    ));
                                }
                                let reset =
                                    match catch_provider_call(EnvironmentOperation::Reset, || {
                                        self.envs[worker_index].reset()
                                    }) {
                                        Ok(reset) => reset,
                                        Err(source) => {
                                            self.poisoned = true;
                                            return Err(vector_operation_error(
                                                VectorOperation::Step,
                                                Some(worker_index),
                                                committed_workers,
                                                MutationDisposition::ProviderUnknown,
                                                source,
                                            ));
                                        }
                                    };
                                observations.push(reset.observation);
                                infos[worker_index] = Some(reset.info);
                                auto_reset_mask[worker_index] = true;
                                self.states[worker_index] = WorkerState::Ready;
                            }
                        }
                    } else {
                        observations.push(step.observation);
                        infos[worker_index] = Some(step.info);
                        self.states[worker_index] = WorkerState::Ready;
                    }
                }
            }
        }

        let batched_observations = match catch_provider_call(EnvironmentOperation::Step, || {
            batch_tensors::<E::DType, E::TensorLike>(observations.iter())
        }) {
            Ok(observations) => observations,
            Err(source) => {
                self.poisoned = true;
                return Err(vector_operation_error(
                    VectorOperation::Step,
                    None,
                    committed_workers,
                    MutationDisposition::Poisoned,
                    source,
                ));
            }
        };
        let final_observations = if any_final_observation {
            let final_observation_values = final_observation_values.as_ref();
            match catch_provider_call(EnvironmentOperation::Step, || {
                batch_tensors::<E::DType, E::TensorLike>((0..num_envs).map(|worker_index| {
                    final_observation_values
                        .and_then(|values| values[worker_index].as_ref())
                        .unwrap_or(&observations[worker_index])
                }))
            }) {
                Ok(observations) => Some(observations),
                Err(source) => {
                    self.poisoned = true;
                    return Err(vector_operation_error(
                        VectorOperation::Step,
                        None,
                        committed_workers,
                        MutationDisposition::Poisoned,
                        source,
                    ));
                }
            }
        } else {
            None
        };

        let infos = match VectorInfo::from_optional_infos(num_envs, infos) {
            Ok(infos) => infos,
            Err(source) => {
                self.poisoned = true;
                return Err(vector_operation_error(
                    VectorOperation::Step,
                    None,
                    committed_workers,
                    MutationDisposition::Poisoned,
                    source,
                ));
            }
        };
        let final_infos = match VectorInfo::from_optional_infos(num_envs, final_infos) {
            Ok(infos) => infos,
            Err(source) => {
                self.poisoned = true;
                return Err(vector_operation_error(
                    VectorOperation::Step,
                    None,
                    committed_workers,
                    MutationDisposition::Poisoned,
                    source,
                ));
            }
        };

        let step_return = VectorStepReturn {
            observations: batched_observations,
            rewards,
            terminations,
            truncations,
            infos,
            auto_reset_mask,
            final_observation_mask,
            final_observations,
            final_infos,
        };
        if let Err(source) = catch_provider_call(EnvironmentOperation::Step, || {
            step_return.validate_for(self)
        }) {
            self.poisoned = true;
            return Err(vector_operation_error(
                VectorOperation::Step,
                None,
                committed_workers,
                MutationDisposition::Poisoned,
                source,
            ));
        }
        for (worker_index, observation) in observations.into_iter().enumerate() {
            self.last_observations[worker_index] = Some(observation);
        }
        self.autoreset_last_step
            .copy_from_slice(&step_return.auto_reset_mask);
        Ok(step_return)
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
            |envs, _plan| Ok((0..envs.len()).map(|_| None).collect()),
            |_worker_index, _env, _candidate| Ok(false),
        )
    }

    fn step(&mut self, actions: Self::BatchedActionTensorLike) -> Result<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        self.step_with_preparation::<(), _, _>(
            actions,
            |_envs, indices, _phase| Ok((0..indices.len()).map(|_| ()).collect()),
            |_worker_index, _env, _candidate| Ok(false),
        )
    }

    fn render(&mut self) -> Result<Vec<RenderOutput>> {
        self.ensure_render_allowed()?;

        let mut outputs = Vec::with_capacity(self.envs.len());
        let mut committed_workers = Vec::with_capacity(self.envs.len());
        for (worker_index, env) in self.envs.iter_mut().enumerate() {
            match catch_provider_call(EnvironmentOperation::Render, || env.render()) {
                Ok(output) => {
                    outputs.push(output);
                    committed_workers.push(worker_index);
                }
                Err(source) => {
                    // A render provider may have changed external state before returning or
                    // unwinding. The aggregate cannot observe that boundary, so recovery is a
                    // full reset (or close), just like a failed step/reset provider call.
                    self.poisoned = true;
                    return Err(vector_operation_error(
                        VectorOperation::Render,
                        Some(worker_index),
                        committed_workers,
                        MutationDisposition::ProviderUnknown,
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

/// Per-lane parameter doors.
///
/// These are inherent methods rather than a trait so that a `SyncVectorEnv` over an environment
/// with no parameters is entirely unaffected: the bound is checked per method, at the call site.
///
/// The point of a per-lane door is that an outer procedure can retarget one lane, leaving the
/// other lanes' trajectories untouched. That is what a level-design or curriculum loop needs
/// while the batch keeps stepping, and it is why these writes touch no worker state, no space,
/// and no random number generator.
impl<E: Env + crate::ParameterizedEnv> SyncVectorEnv<E> {
    /// The parameters of one lane.
    pub fn worker_params(&self, worker_index: usize) -> Result<&E::Params> {
        let env = self.envs.get(worker_index).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "worker index {worker_index} is out of range for {} workers",
                self.envs.len()
            ))
        })?;
        Ok(env.params())
    }

    fn ensure_params_allowed(&self) -> Result<()> {
        if self.close_started || self.poisoned {
            return Err(vector_operation_error(
                VectorOperation::SetParams,
                None,
                Vec::new(),
                self.disposition(),
                GymnasiumError::EnvLifecycleError(
                    "parameter write requires a healthy vector environment".to_string(),
                ),
            ));
        }
        Ok(())
    }

    fn preflight_params(&self, worker_index: usize, candidate: &E::Params) -> Result<()> {
        let env = self.envs.get(worker_index).ok_or_else(|| {
            vector_operation_error(
                VectorOperation::SetParams,
                Some(worker_index),
                Vec::new(),
                MutationDisposition::Unchanged,
                GymnasiumError::ValueError(format!(
                    "worker index {worker_index} is out of range for {} workers",
                    self.envs.len()
                )),
            )
        })?;
        catch_provider_call(EnvironmentOperation::SetParams, || {
            env.validate_params(candidate)
        })
        .map_err(|source| {
            vector_operation_error(
                VectorOperation::SetParams,
                Some(worker_index),
                Vec::new(),
                MutationDisposition::Unchanged,
                source,
            )
        })
    }

    fn commit_params(
        &mut self,
        worker_index: usize,
        params: E::Params,
        committed_workers: &mut Vec<usize>,
    ) -> Result<()> {
        match catch_provider_call(EnvironmentOperation::SetParams, || {
            self.envs[worker_index].set_params(params)
        }) {
            Ok(()) => {
                committed_workers.push(worker_index);
                Ok(())
            }
            Err(source) => {
                self.poisoned = true;
                Err(vector_operation_error(
                    VectorOperation::SetParams,
                    Some(worker_index),
                    std::mem::take(committed_workers),
                    MutationDisposition::ProviderUnknown,
                    source,
                ))
            }
        }
    }

    /// Retarget one lane after non-mutating per-instance preflight.
    pub fn set_worker_params(&mut self, worker_index: usize, params: E::Params) -> Result<()> {
        self.ensure_params_allowed()?;
        self.preflight_params(worker_index, &params)?;
        self.commit_params(worker_index, params, &mut Vec::new())
    }

    /// Retarget every lane from one parameter set per lane.
    ///
    /// Preflight, including copying every candidate, leaves every lane unchanged on rejection.
    /// A provider failure during commit reports completed workers and poisons the aggregate;
    /// no rollback is attempted.
    pub fn set_all_params(&mut self, params: &[E::Params]) -> Result<()> {
        self.ensure_params_allowed()?;
        if params.len() != self.envs.len() {
            return Err(vector_operation_error(
                VectorOperation::SetParams,
                None,
                Vec::new(),
                MutationDisposition::Unchanged,
                GymnasiumError::ValueError(format!(
                    "expected one parameter set per worker ({}), got {}",
                    self.envs.len(),
                    params.len()
                )),
            ));
        }
        for (worker_index, candidate) in params.iter().enumerate() {
            self.preflight_params(worker_index, candidate)?;
        }
        let mut prepared = Vec::with_capacity(params.len());
        for (worker_index, candidate) in params.iter().enumerate() {
            let candidate =
                catch_provider_call(EnvironmentOperation::SetParams, || Ok(candidate.clone()))
                    .map_err(|source| {
                        vector_operation_error(
                            VectorOperation::SetParams,
                            Some(worker_index),
                            Vec::new(),
                            MutationDisposition::Unchanged,
                            source,
                        )
                    })?;
            prepared.push(candidate);
        }
        let mut committed_workers = Vec::with_capacity(params.len());
        for (worker_index, candidate) in prepared.into_iter().enumerate() {
            self.commit_params(worker_index, candidate, &mut committed_workers)?;
        }
        Ok(())
    }

    /// Apply the same partial `Dynamic` parameter map to every lane.
    pub fn set_all_params_map(
        &mut self,
        map: &std::collections::BTreeMap<String, crate::InfoValue>,
    ) -> Result<()> {
        self.ensure_params_allowed()?;
        let mut updated = Vec::with_capacity(self.envs.len());
        for (worker_index, env) in self.envs.iter().enumerate() {
            let params = catch_provider_call(EnvironmentOperation::SetParams, || {
                let mut params = env.params().clone();
                params.apply_map(map, true)?;
                Ok(params)
            })
            .map_err(|source| {
                vector_operation_error(
                    VectorOperation::SetParams,
                    Some(worker_index),
                    Vec::new(),
                    MutationDisposition::Unchanged,
                    source,
                )
            })?;
            updated.push(params);
        }
        self.set_all_params(&updated)
    }

    /// Apply a partial `Dynamic` parameter map to ONE lane, leaving every other lane alone.
    ///
    /// This is the door a population-based or level-replay loop needs: lanes hold different
    /// levels at the same time, so a write to one lane must not be a write to the batch.
    pub fn set_worker_params_map(
        &mut self,
        worker_index: usize,
        map: &std::collections::BTreeMap<String, crate::InfoValue>,
    ) -> Result<()> {
        self.ensure_params_allowed()?;
        let current = self.envs.get(worker_index).ok_or_else(|| {
            vector_operation_error(
                VectorOperation::SetParams,
                Some(worker_index),
                Vec::new(),
                MutationDisposition::Unchanged,
                GymnasiumError::ValueError(format!(
                    "worker index {worker_index} is out of range for {} workers",
                    self.envs.len()
                )),
            )
        })?;
        let params = catch_provider_call(EnvironmentOperation::SetParams, || {
            let mut params = current.params().clone();
            params.apply_map(map, true)?;
            Ok(params)
        })
        .map_err(|source| {
            vector_operation_error(
                VectorOperation::SetParams,
                Some(worker_index),
                Vec::new(),
                MutationDisposition::Unchanged,
                source,
            )
        })?;
        self.set_worker_params(worker_index, params)
    }
}
