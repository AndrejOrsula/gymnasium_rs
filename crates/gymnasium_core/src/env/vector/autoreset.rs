//! Private autoreset owner of the vector runtime (see the seam map in
//! [`super`]): [`SyncVectorEnv`]'s per-worker lifecycle state machine —
//! next-step/same-step reset scheduling, poison and close bookkeeping, and
//! full-reset recovery. Reset plans and produced returns are proved through
//! the sibling `validation` owner before worker state is published.

use num_traits::Zero;

use super::validation::{vector_operation_error, vector_worker_error};
use super::{
    batch_tensors, split_batched_tensor, BatchSpace, VectorAutoResetMode, VectorEnv, VectorInfo,
    VectorResetOptions, VectorResetReturn, VectorStepReturn,
};
use crate::env::{Env, RenderOutput};
use crate::{
    space::SpaceCompatibility, GymnasiumError, Info, MutationDisposition, Result, Space,
    VectorOperation,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WorkerState {
    NeedsReset,
    Ready,
    Done,
    Closed,
}

/// Synchronous vectorization wrapper for ordinary scalar [`Env`] instances.
///
/// A reset/step failure classified as [`MutationDisposition::ProviderUnknown`] or
/// [`MutationDisposition::Poisoned`] poisons the aggregate. While poisoned, stepping and partial
/// resets are rejected; a successful full-worker reset is the only in-place recovery and clears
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
    close_failed: bool,
}

impl<E> SyncVectorEnv<E>
where
    E: Env,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    pub fn from_envs(envs: Vec<E>, auto_reset_mode: VectorAutoResetMode) -> Result<Self> {
        let first = envs.first().ok_or_else(|| {
            GymnasiumError::InvalidConfigError(
                "SyncVectorEnv requires at least one worker".to_string(),
            )
        })?;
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
                    "Worker {worker_index} observation space is semantically incompatible with \
                     worker 0"
                )));
            }
        }

        let num_envs = envs.len();
        Ok(Self {
            envs,
            batched_action_space: BatchSpace::new::<E::ActionDType, E::ActionTensorLike>(
                action_space.clone(),
                num_envs,
            )?,
            batched_observation_space: BatchSpace::new::<E::DType, E::TensorLike>(
                observation_space.clone(),
                num_envs,
            )?,
            action_space,
            observation_space,
            auto_reset_mode,
            states: vec![WorkerState::NeedsReset; num_envs],
            last_observations: (0..num_envs).map(|_| None).collect(),
            autoreset_last_step: vec![false; num_envs],
            poisoned: false,
            close_attempted: vec![false; num_envs],
            close_failed: false,
        })
    }

    pub fn from_env_fns<I, F>(env_fns: I, auto_reset_mode: VectorAutoResetMode) -> Result<Self>
    where
        I: IntoIterator<Item = F>,
        F: FnMut() -> Result<E>,
    {
        let mut envs = Vec::new();
        for mut env_fn in env_fns {
            envs.push(env_fn()?);
        }
        Self::from_envs(envs, auto_reset_mode)
    }

    #[must_use]
    pub fn envs(&self) -> &[E] {
        &self.envs
    }

    #[must_use]
    pub fn envs_mut(&mut self) -> &mut [E] {
        &mut self.envs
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
        if let Some(reset_mask) = options.reset_mask.as_deref() {
            if reset_mask.len() == self.envs.len() {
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
        }
        VectorEnv::reset(self, options)
    }

    fn ensure_not_closed(&self, operation: &str) -> Result<()> {
        if self.close_attempted.iter().any(|attempted| *attempted) {
            Err(GymnasiumError::EnvLifecycleError(format!(
                "{operation} called after close"
            )))
        } else if self.poisoned {
            Err(GymnasiumError::EnvLifecycleError(format!(
                "{operation} called while vector environment is poisoned; perform a full reset or close"
            )))
        } else {
            Ok(())
        }
    }

    fn ensure_step_allowed(&self) -> Result<()> {
        if self.close_attempted.iter().any(|attempted| *attempted) {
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
        if self.close_attempted.iter().any(|attempted| *attempted) {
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
        let num_envs = self.num_envs();
        let plan = options.resolve(num_envs).map_err(|source| {
            vector_operation_error(
                VectorOperation::Reset,
                None,
                Vec::new(),
                MutationDisposition::Unchanged,
                source,
            )
        })?;
        let (reset_mask, worker_options) = plan.into_parts();
        self.ensure_reset_allowed(&reset_mask)?;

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

        let mut reset_infos = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        let mut reset_observations = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        let mut committed_workers = Vec::new();

        for (worker_index, (should_reset, worker_options)) in
            reset_mask.iter().copied().zip(worker_options).enumerate()
        {
            if should_reset {
                let reset = match self.envs[worker_index].reset_with(worker_options) {
                    Ok(reset) => reset,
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
                committed_workers.push(worker_index);
            }
        }

        let observations_result = {
            let mut refs = Vec::with_capacity(num_envs);
            for worker_index in 0..num_envs {
                if reset_mask[worker_index] {
                    refs.push(
                        reset_observations[worker_index]
                            .as_ref()
                            .expect("successful reset always stores its observation"),
                    );
                } else {
                    refs.push(
                        self.last_observations[worker_index]
                            .as_ref()
                            .expect("unreset observations were preflighted"),
                    );
                }
            }
            batch_tensors::<E::DType, E::TensorLike>(refs)
        };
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
        if let Err(source) = reset_return.validate_for(self) {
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

    fn step(&mut self, actions: Self::BatchedActionTensorLike) -> Result<VectorStepReturn<Self>>
    where
        Self: Sized,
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
        let num_envs = self.num_envs();
        let mut observations = Vec::with_capacity(num_envs);
        let mut infos = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        let mut final_infos = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        let mut rewards = Vec::with_capacity(num_envs);
        let mut terminations = Vec::with_capacity(num_envs);
        let mut truncations = Vec::with_capacity(num_envs);
        let mut auto_reset_mask = vec![false; num_envs];
        let mut final_observation_mask = vec![false; num_envs];
        let mut final_observation_values = (0..num_envs).map(|_| None).collect::<Vec<_>>();
        let mut committed_workers = Vec::with_capacity(num_envs);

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
                        let reset = match self.envs[worker_index].reset() {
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
                        committed_workers.push(worker_index);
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
                    let step = match self.envs[worker_index].step(action) {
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
                        final_observation_values[worker_index] = Some(step.observation);
                        final_infos[worker_index] = Some(step.info.clone());

                        match self.auto_reset_mode {
                            VectorAutoResetMode::NextStep | VectorAutoResetMode::Disabled => {
                                infos[worker_index] = Some(step.info);
                                let final_observation = final_observation_values[worker_index]
                                    .take()
                                    .expect("final observation was just stored");
                                observations.push(final_observation);
                                self.states[worker_index] = WorkerState::Done;
                            }
                            VectorAutoResetMode::SameStep => {
                                let reset = match self.envs[worker_index].reset() {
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

        let batched_observations =
            match batch_tensors::<E::DType, E::TensorLike>(observations.iter()) {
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
        let final_observations = if final_observation_mask.iter().any(|value| *value) {
            let final_refs = (0..num_envs)
                .map(|worker_index| {
                    final_observation_values[worker_index]
                        .as_ref()
                        .unwrap_or(&observations[worker_index])
                })
                .collect::<Vec<_>>();
            match batch_tensors::<E::DType, E::TensorLike>(final_refs) {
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

        for (worker_index, observation) in observations.into_iter().enumerate() {
            self.last_observations[worker_index] = Some(observation);
        }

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
        if let Err(source) = step_return.validate_for(self) {
            self.poisoned = true;
            return Err(vector_operation_error(
                VectorOperation::Step,
                None,
                committed_workers,
                MutationDisposition::Poisoned,
                source,
            ));
        }
        self.autoreset_last_step
            .copy_from_slice(&step_return.auto_reset_mask);
        Ok(step_return)
    }

    fn render(&mut self) -> Result<Vec<RenderOutput>> {
        self.ensure_not_closed("render")?;
        self.envs
            .iter_mut()
            .enumerate()
            .map(|(worker_index, env)| {
                env.render()
                    .map_err(|source| vector_worker_error("render", worker_index, source))
            })
            .collect()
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
            match env.close() {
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
