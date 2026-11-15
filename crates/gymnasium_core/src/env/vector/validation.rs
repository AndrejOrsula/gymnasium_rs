//! Private validation owner of the vector runtime (see the seam map in
//! [`super`]): reset-plan resolution, vector return coherence rules,
//! per-worker step classification, and the vector worker/operation error
//! constructors. Every vector implementation proves its reset/step returns
//! through this one rule set.

use std::mem;
use std::result;

use crate::backend::{DType, TensorLike};
use crate::env::ResetOptions;
use crate::space::{SpaceCheck, try_reserve_space};
use crate::{GymnasiumError, MutationDisposition, Result, Space, VectorOperation};

use super::{
    VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorResetPlan, VectorResetReturn,
    VectorStepReturn, VectorWorkerStep, VectorWorkerStepKind,
};

/// Preserve checker issue categories without repeating observation-space reads.
pub(super) enum VectorReturnValidationError {
    Lengths(GymnasiumError),
    Observations(GymnasiumError),
    Contract(GymnasiumError),
}

impl VectorReturnValidationError {
    pub(super) fn into_error(self) -> GymnasiumError {
        match self {
            Self::Lengths(error) | Self::Observations(error) | Self::Contract(error) => error,
        }
    }
}

impl VectorResetOptions {
    /// Validate worker counts, mask semantics, and inactive-worker options.
    ///
    /// An all-false mask is a valid post-reset no-op. The vector owner still
    /// requires cached observations before it can return that no-op result.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when the reset mask or the worker options do not
    /// have `num_envs` entries, [`GymnasiumError::VectorWorkerError`] wrapping a
    /// [`GymnasiumError::ValueError`] when a worker excluded by the mask has non-empty options,
    /// and [`GymnasiumError::InvalidConfigError`] when the base seed plus a worker index
    /// overflows `u64`, for any worker, masked or not.
    pub fn resolve(self, num_envs: usize) -> Result<VectorResetPlan> {
        let reset_mask = normalize_reset_mask(num_envs, self.reset_mask)?;
        let mut worker_options = match self.worker_options {
            Some(worker_options) => {
                if worker_options.len() != num_envs {
                    return Err(GymnasiumError::ValueError(format!(
                        "Vector worker reset options must have length {num_envs}, got {}",
                        worker_options.len()
                    )));
                }
                worker_options
            }
            None => vec![ResetOptions::new(); num_envs],
        };

        for (worker_index, (&should_reset, options)) in
            reset_mask.iter().zip(&worker_options).enumerate()
        {
            if !should_reset && !options.is_empty() {
                return Err(vector_worker_error(
                    "reset option validation",
                    worker_index,
                    GymnasiumError::ValueError(
                        "non-empty reset options were supplied for a worker excluded by reset_mask"
                            .to_string(),
                    ),
                ));
            }
        }

        // Broadcast after per-worker validation so mask and option errors take precedence over
        // seed overflow, which is still checked for every lane, including masked ones.
        if let Some(base_seed) = self.base_seed {
            for (worker_index, (&should_reset, options)) in
                reset_mask.iter().zip(&mut worker_options).enumerate()
            {
                let seed = base_seed.checked_add(worker_index as u64).ok_or_else(|| {
                    GymnasiumError::InvalidConfigError(format!(
                        "Vector worker seed overflows u64 at worker {worker_index}"
                    ))
                })?;
                if should_reset && options.seed().is_none() {
                    *options = mem::take(options).with_seed(seed);
                }
            }
        }

        Ok(VectorResetPlan {
            reset_mask,
            worker_options,
        })
    }
}

impl VectorResetPlan {
    /// Reject non-empty worker options for a vector implementation that does
    /// not support per-worker seed or info reset controls.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::VectorWorkerError`] wrapping
    /// [`GymnasiumError::UnsupportedResetOptions`] for the first worker with a seed or info.
    pub fn require_empty_worker_options(&self) -> Result<()> {
        for (worker_index, options) in self.worker_options.iter().enumerate() {
            if !options.is_empty() {
                return Err(vector_worker_error(
                    "reset",
                    worker_index,
                    GymnasiumError::UnsupportedResetOptions {
                        seed_requested: options.seed().is_some(),
                        info_keys: options.info().keys().cloned().collect(),
                    },
                ));
            }
        }
        Ok(())
    }
}

impl<V> VectorResetReturn<V>
where
    V: VectorEnv,
{
    /// Validate reset fields that do not require the producer's observation space.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `reset_mask` does not have `expected` entries
    /// or `infos` is not `expected` workers wide.
    pub fn validate_structure(&self, expected: usize) -> Result<()> {
        validate_vector_step_len("reset_mask", self.reset_mask.len(), expected)?;
        validate_vector_step_len("infos", self.infos.num_envs(), expected)?;
        Ok(())
    }

    /// Validate one complete reset result against its producing environment.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::validate_for_with_space`] with the producer's
    /// [`VectorEnv::batched_observation_space`].
    pub fn validate_for(&self, env: &V) -> Result<()> {
        self.validate_for_with_space(env, env.batched_observation_space())
    }

    /// [`VectorResetReturn::validate_for`], but proving the observations against a caller-supplied
    /// batched observation space instead of the producer's own — the seam a wrapper adapter uses
    /// when a [`VectorWrapper`](crate::wrappers::vector::VectorWrapper) declares a transformed
    /// observation space that the already-wrapped observations legally inhabit while the inner
    /// environment's bounded space would reject them.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when [`Self::validate_structure`] fails for
    /// `env.num_envs()` workers or the observations are not members of
    /// `batched_observation_space`.
    pub fn validate_for_with_space<S>(&self, env: &V, batched_observation_space: &S) -> Result<()>
    where
        S: Space<V::DType, V::BatchedTensorLike>,
    {
        self.validate_with_diagnostics(env, batched_observation_space)
            .map_err(VectorReturnValidationError::into_error)
    }

    pub(super) fn validate_with_diagnostics<S>(
        &self,
        env: &V,
        batched_observation_space: &S,
    ) -> result::Result<(), VectorReturnValidationError>
    where
        S: Space<V::DType, V::BatchedTensorLike>,
    {
        let expected = env.num_envs();
        self.validate_structure(expected)
            .map_err(VectorReturnValidationError::Lengths)?;
        validate_vector_observations(
            "reset observations",
            batched_observation_space,
            &self.observations,
        )
        .map_err(VectorReturnValidationError::Observations)
    }
}

impl<V> VectorStepReturn<V>
where
    V: VectorEnv,
{
    /// Validate shape-independent vector-return structure.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `rewards`, `terminations`, `truncations`,
    /// `auto_reset_mask` or `final_observation_mask` does not have `expected` entries or
    /// `infos`/`final_infos` is not `expected` workers wide; when `final_observations` is present
    /// without any `final_observation_mask` entry set, or absent with one set; when a worker has
    /// a final observation without being terminated or truncated; or when a worker that ended
    /// and was autoreset lacks a final observation.
    pub fn validate_structure(&self, expected: usize) -> Result<()> {
        self.validate_structure_fields(expected)?;

        for worker_index in 0..expected {
            self.worker_step_unchecked(worker_index)?;
        }
        Ok(())
    }

    fn validate_structure_fields(&self, expected: usize) -> Result<()> {
        self.validate_worker_lengths(expected)?;
        self.validate_final_observation_presence()
    }

    fn validate_final_observation_presence(&self) -> Result<()> {
        let has_any_final = self.final_observation_mask.iter().any(|value| *value);
        match (has_any_final, self.final_observations.is_some()) {
            (true, false) => {
                return Err(GymnasiumError::ValueError(
                    "final_observation_mask contains true but final_observations is absent"
                        .to_string(),
                ));
            }
            (false, true) => {
                return Err(GymnasiumError::ValueError(
                    "final_observations is present but final_observation_mask contains no true entries"
                        .to_string(),
                ));
            }
            _ => {}
        }
        Ok(())
    }

    /// Validate one complete step result against its producing environment and autoreset mode.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::validate_for_with_space`] with the producer's
    /// [`VectorEnv::batched_observation_space`].
    pub fn validate_for(&self, env: &V) -> Result<()> {
        self.validate_for_with_space(env, env.batched_observation_space())
    }

    /// [`VectorStepReturn::validate_for`], but proving the primary and final observations against
    /// a caller-supplied batched observation space instead of the producer's own — the seam a
    /// wrapper adapter uses when a
    /// [`VectorWrapper`](crate::wrappers::vector::VectorWrapper) declares a transformed
    /// observation space that the already-wrapped observations legally inhabit while the inner
    /// environment's bounded space would reject them.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when [`Self::validate_structure`] fails for
    /// `env.num_envs()` workers, when the observations or the final observations are not members
    /// of `batched_observation_space`, or when a worker's step kind is impossible under
    /// `env.auto_reset_mode()` (any autoreset under `Disabled`, a same-step autoreset under
    /// `NextStep`, or under `SameStep` a next-step autoreset or an `auto_reset_mask` entry that
    /// differs from whether the worker ended).
    pub fn validate_for_with_space<S>(&self, env: &V, batched_observation_space: &S) -> Result<()>
    where
        S: Space<V::DType, V::BatchedTensorLike>,
    {
        self.validate_with_diagnostics(env, batched_observation_space)
            .map_err(VectorReturnValidationError::into_error)
    }

    pub(super) fn validate_with_diagnostics<S>(
        &self,
        env: &V,
        batched_observation_space: &S,
    ) -> result::Result<(), VectorReturnValidationError>
    where
        S: Space<V::DType, V::BatchedTensorLike>,
    {
        let expected = env.num_envs();
        let mode = env.auto_reset_mode();
        // Length checks read only field metadata. Keep their diagnostic distinct while sharing
        // the complete structural rules and checking each observation tensor only once.
        self.validate_worker_lengths(expected)
            .map_err(VectorReturnValidationError::Lengths)?;
        self.validate_final_observation_presence()
            .map_err(VectorReturnValidationError::Contract)?;
        // Classify every worker once. A structural error is reported now, but an autoreset-mode
        // violation ranks after the observation checks, so only the first one is kept until then.
        let mut mode_error = None;
        for worker_index in 0..expected {
            let worker = self
                .worker_step_unchecked(worker_index)
                .map_err(VectorReturnValidationError::Contract)?;
            if mode_error.is_none() {
                mode_error = self.check_worker_mode(worker, mode).err();
            }
        }
        validate_vector_observations(
            "step observations",
            batched_observation_space,
            &self.observations,
        )
        .map_err(VectorReturnValidationError::Observations)?;
        if let Some(final_observations) = &self.final_observations {
            validate_vector_observations(
                "final observations",
                batched_observation_space,
                final_observations,
            )
            .map_err(VectorReturnValidationError::Contract)?;
        }

        mode_error.map_or(Ok(()), |error| {
            Err(VectorReturnValidationError::Contract(error))
        })
    }

    /// Check that every per-worker field has `expected` entries.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] naming the first of `rewards`, `terminations`,
    /// `truncations`, `infos`, `auto_reset_mask`, `final_observation_mask` or `final_infos`
    /// whose width differs from `expected`.
    pub fn validate_worker_lengths(&self, expected: usize) -> Result<()> {
        validate_vector_step_len("rewards", self.rewards.len(), expected)?;
        validate_vector_step_len("terminations", self.terminations.len(), expected)?;
        validate_vector_step_len("truncations", self.truncations.len(), expected)?;
        validate_vector_step_len("infos", self.infos.num_envs(), expected)?;
        validate_vector_step_len("auto_reset_mask", self.auto_reset_mask.len(), expected)?;
        validate_vector_step_len(
            "final_observation_mask",
            self.final_observation_mask.len(),
            expected,
        )?;
        validate_vector_step_len("final_infos", self.final_infos.num_envs(), expected)?;
        Ok(())
    }

    /// Classify one worker after validating the whole return's structure.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::validate_structure`], using `rewards.len()` as the worker
    /// count, and returns [`GymnasiumError::ValueError`] when `worker_index` is out of range.
    pub fn worker_step(&self, worker_index: usize) -> Result<VectorWorkerStep> {
        let num_workers = self.rewards.len();
        self.validate_structure(num_workers)?;
        if worker_index >= num_workers {
            return Err(GymnasiumError::ValueError(format!(
                "Worker index {worker_index} is outside vector step return with {num_workers} workers"
            )));
        }

        self.worker_step_unchecked(worker_index)
    }

    /// Classify every worker after one whole-return validation pass.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::validate_structure`], and returns
    /// [`GymnasiumError::ValueError`] when the classification vector cannot be reserved.
    pub fn worker_steps(&self, expected: usize) -> Result<Vec<VectorWorkerStep>> {
        self.validate_structure(expected)?;
        let mut workers = try_reserve_space(expected, "vector worker step classifications")?;
        for worker_index in 0..expected {
            workers.push(self.worker_step_unchecked(worker_index)?);
        }
        Ok(workers)
    }

    /// Visit each classified worker without allocating a per-call classification vector.
    pub(crate) fn for_each_worker_step<F>(&self, expected: usize, mut visit: F) -> Result<()>
    where
        F: FnMut(usize, VectorWorkerStep) -> Result<()>,
    {
        self.validate_structure_fields(expected)?;
        for worker_index in 0..expected {
            let worker = self.worker_step_unchecked(worker_index)?;
            visit(worker_index, worker)?;
        }
        Ok(())
    }

    /// Visit structurally valid workers under the producer's autoreset mode, without reading
    /// observation tensors. Callbacks must stage any mutation until this entire pass succeeds.
    pub(crate) fn for_each_worker_step_in_mode<F>(
        &self,
        expected: usize,
        mode: VectorAutoResetMode,
        mut visit: F,
    ) -> Result<()>
    where
        F: FnMut(usize, VectorWorkerStep) -> Result<()>,
    {
        self.for_each_worker_step(expected, |worker_index, worker| {
            self.check_worker_mode(worker, mode)?;
            visit(worker_index, worker)
        })
    }

    /// Reject a classified worker whose step kind the producer's autoreset mode cannot emit.
    fn check_worker_mode(&self, worker: VectorWorkerStep, mode: VectorAutoResetMode) -> Result<()> {
        let worker_index = worker.worker_index();
        let legal = match mode {
            VectorAutoResetMode::Disabled => worker.kind() == VectorWorkerStepKind::Transition,
            VectorAutoResetMode::NextStep => {
                worker.kind() != VectorWorkerStepKind::SameStepAutoReset
            }
            VectorAutoResetMode::SameStep => {
                worker.kind() != VectorWorkerStepKind::NextStepAutoReset
                    && worker.done() == self.auto_reset_mask[worker_index]
            }
        };
        if legal {
            Ok(())
        } else {
            Err(GymnasiumError::ValueError(format!(
                "worker {worker_index} returned '{}' under '{}' autoreset mode",
                worker.kind().as_str(),
                mode.as_str(),
            )))
        }
    }

    /// Visit each classified worker while allowing the callback to update this return.
    ///
    /// Callers that need all-or-nothing mutation must complete a separate read-only
    /// [`Self::for_each_worker_step`] pass first; this seam only removes the temporary
    /// classification vector from the commit pass.
    pub(crate) fn for_each_worker_step_mut<F>(
        &mut self,
        expected: usize,
        mut visit: F,
    ) -> Result<()>
    where
        F: FnMut(usize, VectorWorkerStep, &mut Self) -> Result<()>,
    {
        self.validate_structure_fields(expected)?;
        for worker_index in 0..expected {
            let worker = self.worker_step_unchecked(worker_index)?;
            visit(worker_index, worker, self)?;
        }
        Ok(())
    }

    /// Validate this return against its producer, then visit each classified worker without
    /// allocating a per-call classification vector.
    #[cfg(feature = "dataset")]
    pub(crate) fn for_each_worker_step_for<F>(&self, env: &V, mut visit: F) -> Result<()>
    where
        F: FnMut(usize, VectorWorkerStep) -> Result<()>,
    {
        self.validate_for(env)?;
        for worker_index in 0..env.num_envs() {
            let worker = self.worker_step_unchecked(worker_index)?;
            visit(worker_index, worker)?;
        }
        Ok(())
    }

    fn worker_step_unchecked(&self, worker_index: usize) -> Result<VectorWorkerStep> {
        let terminated = self.terminations[worker_index];
        let truncated = self.truncations[worker_index];
        let done = terminated || truncated;
        let auto_reset = self.auto_reset_mask[worker_index];
        let has_final_observation = self.final_observation_mask[worker_index];

        if has_final_observation && !done {
            return Err(GymnasiumError::ValueError(format!(
                "final_observation_mask is true for worker {worker_index}, but the worker is not \
                 terminated or truncated"
            )));
        }
        if auto_reset && done && !has_final_observation {
            return Err(GymnasiumError::ValueError(format!(
                "same-step autoreset worker {worker_index} is missing a final observation"
            )));
        }

        let kind = match (auto_reset, done) {
            (true, false) => VectorWorkerStepKind::NextStepAutoReset,
            (true, true) => VectorWorkerStepKind::SameStepAutoReset,
            (false, _) => VectorWorkerStepKind::Transition,
        };

        Ok(VectorWorkerStep {
            worker_index,
            kind,
            terminated,
            truncated,
            has_final_observation,
        })
    }
}

fn normalize_reset_mask(num_envs: usize, mask: Option<Vec<bool>>) -> Result<Vec<bool>> {
    match mask {
        Some(mask) if mask.len() != num_envs => Err(GymnasiumError::ValueError(format!(
            "Reset mask must have length {num_envs}, got {}",
            mask.len()
        ))),
        Some(mask) => Ok(mask),
        None => Ok(vec![true; num_envs]),
    }
}

pub(super) fn vector_worker_error(
    operation: &'static str,
    worker_index: usize,
    source: GymnasiumError,
) -> GymnasiumError {
    GymnasiumError::VectorWorkerError {
        operation,
        worker_index,
        source: Box::new(source),
    }
}

pub(crate) fn vector_operation_error(
    operation: VectorOperation,
    failed_worker: Option<usize>,
    committed_workers: Vec<usize>,
    disposition: MutationDisposition,
    source: GymnasiumError,
) -> GymnasiumError {
    GymnasiumError::VectorOperationError {
        operation,
        failed_worker,
        committed_workers,
        disposition,
        source: Box::new(source),
    }
}

fn validate_vector_step_len(field: &str, actual: usize, expected: usize) -> Result<()> {
    if actual == expected {
        Ok(())
    } else {
        Err(GymnasiumError::ValueError(format!(
            "{field} must have {expected} worker entries, got {actual}"
        )))
    }
}

fn validate_vector_observations<A, T, S>(label: &str, space: &S, value: &T) -> Result<()>
where
    A: DType,
    T: TensorLike<A>,
    S: Space<A, T>,
{
    match space.check(value) {
        SpaceCheck::Valid => Ok(()),
        SpaceCheck::Invalid(issue) => Err(GymnasiumError::ValueError(format!(
            "{label} are invalid for batched_observation_space: {issue}"
        ))),
    }
}

#[cfg(test)]
mod reset_seed_tests {
    use super::*;

    #[test]
    fn base_seed_broadcasts_by_worker_index_and_preserves_explicit_options() {
        let explicit = ResetOptions::new().with_seed(99);
        let plan = VectorResetOptions::new()
            .with_base_seed(7)
            .with_worker_options([ResetOptions::new(), explicit, ResetOptions::new()])
            .resolve(3)
            .unwrap();
        assert_eq!(
            plan.worker_options()
                .iter()
                .map(ResetOptions::seed)
                .collect::<Vec<_>>(),
            [Some(7), Some(99), Some(9)]
        );
    }

    #[test]
    fn base_seed_checks_overflow_and_accepts_maximum_exact_value() {
        let plan = VectorResetOptions::new()
            .with_base_seed(u64::MAX - 1)
            .resolve(2)
            .unwrap();
        assert_eq!(
            plan.worker_options()
                .iter()
                .map(ResetOptions::seed)
                .collect::<Vec<_>>(),
            [Some(u64::MAX - 1), Some(u64::MAX)]
        );
        let error = VectorResetOptions::new()
            .with_base_seed(u64::MAX)
            .resolve(2)
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            GymnasiumError::InvalidConfigError(
                "Vector worker seed overflows u64 at worker 1".to_owned()
            )
            .to_string()
        );
    }

    #[test]
    fn base_seed_overflow_does_not_precede_masked_option_errors() {
        let error = VectorResetOptions::new()
            .with_reset_mask([true, false])
            .with_worker_options([ResetOptions::new(), ResetOptions::new().with_seed(3)])
            .with_base_seed(u64::MAX)
            .resolve(2)
            .unwrap_err();
        let expected = VectorResetOptions::new()
            .with_reset_mask([true, false])
            .with_worker_options([ResetOptions::new(), ResetOptions::new().with_seed(3)])
            .resolve(2)
            .unwrap_err();
        assert_eq!(error.to_string(), expected.to_string());
        assert!(
            error
                .to_string()
                .contains("non-empty reset options were supplied for a worker excluded")
        );
    }

    #[test]
    fn base_seed_does_not_seed_masked_workers_but_checks_the_full_broadcast() {
        let plan = VectorResetOptions::new()
            .with_reset_mask([true, false])
            .with_base_seed(7)
            .resolve(2)
            .unwrap();
        assert_eq!(plan.worker_options()[0].seed(), Some(7));
        assert_eq!(plan.worker_options()[1].seed(), None);
        assert!(
            VectorResetOptions::new()
                .with_reset_mask([true, false])
                .with_base_seed(u64::MAX)
                .resolve(2)
                .is_err()
        );
    }
}
