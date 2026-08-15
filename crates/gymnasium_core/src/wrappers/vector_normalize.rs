//! Vector-level observation-normalization [`VectorWrapper`].

use core::marker::PhantomData;

use num_traits::{Float, ToPrimitive};

use crate::{
    backend::TensorLike,
    env::VectorEnv,
    wrappers::{
        normalize::NormalizeObservationState,
        stats::{validate_epsilon, RunningMeanStd},
        vector::VectorWrapper,
    },
    GymnasiumError, Result,
};

/// Which rows of a batch a normalization pass touches, and whether it advances statistics.
enum Pass<'a> {
    /// Primary observations: every worker row updates the shared estimator, then every row is
    /// normalized with the resulting statistics.
    Primary,
    /// Final observations: transform-only. Only rows selected by the mask are normalized, with
    /// the current statistics, and no row advances the estimator.
    FinalOnly(&'a [bool]),
}

/// A [`VectorWrapper`] that rescales batched observations to (approximately) zero mean and unit
/// variance with **one** per-dimension running mean/variance estimator shared across *all*
/// `num_envs` worker lanes: `(x - μ) / sqrt(σ² + ε)`. The vectorized analogue of the scalar
/// [`NormalizeObservation`](super::normalize::NormalizeObservation).
///
/// Sharing is the entire point of this type. Attaching the scalar wrapper inside each worker of a
/// [`SyncVectorEnv`](crate::env::SyncVectorEnv) would give every worker its own estimator, each
/// seeing only `1 / num_envs` of the trajectory stream; the estimator here folds every worker row
/// of every batch into a single set of statistics, matching Gymnasium's vector
/// `NormalizeObservation`.
///
/// # Semantics
///
/// - Both [`VectorEnv::step`] and [`VectorEnv::reset`] observations are updated and normalized:
///   [`WrappedVectorEnv`](super::vector::WrappedVectorEnv) routes both through
///   [`VectorWrapper::wrap_batched_observation`].
/// - Within one batch, *all* `num_envs` rows update the estimator first (in worker order), and
///   only then is every row normalized with the resulting statistics. Autoreset lanes are
///   included: the scalar wrapper normalizes reset observations too, so excluding them would
///   break single-worker equivalence with it.
/// - [`VectorWrapper::wrap_final_observations`] is transform-only: masked rows are normalized with
///   the statistics as of *after* the primary batch update, but contribute no update of their own.
///   A final observation was already counted when it was that worker's primary observation.
/// - Statistics accumulate across episodes and are never reset, matching the scalar wrapper and
///   Gymnasium.
/// - Running vectors are sized lazily from the first batch's row length. A later batch whose row
///   length disagrees is rejected with [`GymnasiumError::ValueError`] rather than silently
///   discarding the accumulated statistics.
///
/// Values move through [`TensorLike::to_vec`] and [`TensorLike::replace_from_vec`], so backends
/// retain responsibility for safe synchronization, copying, repacking and device-preserving
/// replacement. The statistics update is staged on a copy and only committed once the backend
/// replacement succeeds, so an export/import error cannot advance wrapper state without changing
/// the observations. Non-finite values in primary or final observation batches are rejected before
/// either the batch or running statistics are changed.
pub struct VectorNormalizeObservation<V: VectorEnv> {
    stats: RunningMeanStd,
    epsilon: f64,
    marker: PhantomData<fn() -> V>,
}

impl<V: VectorEnv> VectorNormalizeObservation<V> {
    /// Create a normalizer with the default numerical-stability epsilon (`1e-8`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            stats: RunningMeanStd::new(),
            epsilon: 1e-8,
            marker: PhantomData,
        }
    }

    /// Set the numerical-stability epsilon added to the variance before the square root.
    ///
    /// This legacy fluent builder retains source compatibility. Use
    /// [`VectorNormalizeObservation::try_with_epsilon`] when invalid configuration should be
    /// rejected at construction time; an invalid value supplied here is rejected by the next
    /// fallible wrapper operation.
    #[must_use]
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Set epsilon while rejecting non-finite or non-positive values immediately.
    pub fn try_with_epsilon(mut self, epsilon: f64) -> Result<Self> {
        validate_epsilon(epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Number of worker rows folded into the shared running statistics so far.
    ///
    /// This counts *rows*, not batches: after a reset plus `k` steps of an `n`-worker
    /// environment it is `n * (k + 1)`.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.stats.count()
    }

    fn validate_configuration(&self) -> Result<()> {
        validate_epsilon(self.epsilon)
    }

    /// Snapshot the shared running mean/variance statistics for checkpointing.
    ///
    /// Deliberately reuses the scalar wrapper's
    /// [`NormalizeObservationState`]: the two
    /// wrappers maintain the identical estimator, so a single-worker vector run and a scalar run
    /// produce interchangeable snapshots.
    #[must_use]
    pub fn state(&self) -> NormalizeObservationState {
        NormalizeObservationState {
            mean: self.stats.mean().to_vec(),
            m2: self.stats.m2().to_vec(),
            count: self.stats.count(),
        }
    }

    /// Restore previously snapshotted running statistics, e.g. when resuming training from a
    /// checkpoint.
    ///
    /// Returns [`GymnasiumError::ValueError`] instead of panicking when `state` cannot be
    /// installed:
    /// - `state.mean` and `state.m2` disagree in length (an internally inconsistent state), or
    /// - this wrapper has already established a row dimensionality (from a prior batch) that
    ///   differs from `state.mean`'s length.
    ///
    /// A wrapper that has not yet observed anything has no established dimensionality yet, so it
    /// accepts any internally consistent state and adopts its dimensionality.
    pub fn set_state(&mut self, state: NormalizeObservationState) -> Result<()> {
        let staged = RunningMeanStd::from_parts(state.mean, state.m2, state.count)?;
        let established = self.stats.mean().len();
        if established != 0 && established != staged.mean().len() {
            return Err(GymnasiumError::ValueError(format!(
                "NormalizeObservationState dimensionality mismatch: wrapper expects {} \
                 element(s), state has {}",
                established,
                staged.mean().len()
            )));
        }
        self.stats = staged;
        Ok(())
    }
}

impl<V: VectorEnv> Default for VectorNormalizeObservation<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: VectorEnv> VectorNormalizeObservation<V>
where
    V::DType: Float,
{
    /// Shared body of both observation hooks, so the primary and final-observation paths cannot
    /// drift apart in anything but the row selection and the stat-update policy encoded in
    /// `pass`.
    fn normalize_batch(
        &mut self,
        env: &V,
        observations: &mut V::BatchedTensorLike,
        pass: Pass<'_>,
    ) -> Result<()> {
        self.validate_configuration()?;
        let num_envs = env.num_envs();
        let values = observations.to_vec()?;
        if let Pass::FinalOnly(mask) = &pass {
            if mask.len() != num_envs {
                return Err(GymnasiumError::ValueError(format!(
                    "VectorNormalizeObservation final-observation mask has {} element(s), expected {}",
                    mask.len(),
                    num_envs
                )));
            }
        }

        let mut sample_values = Vec::with_capacity(values.len());
        for (index, value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(GymnasiumError::ValueError(format!(
                    "VectorNormalizeObservation sample value at index {index} must be finite"
                )));
            }
            let converted = value.to_f64().ok_or_else(|| {
                GymnasiumError::TypeError(format!(
                    "VectorNormalizeObservation sample value at index {index} cannot be converted to f64"
                ))
            })?;
            if !converted.is_finite() {
                return Err(GymnasiumError::ValueError(format!(
                    "VectorNormalizeObservation sample value at index {index} must be finite"
                )));
            }
            sample_values.push(converted);
        }

        if num_envs == 0 || values.is_empty() {
            return Ok(());
        }
        if values.len() % num_envs != 0 {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeObservation expects a batched observation whose element count is \
                 divisible by num_envs ({num_envs}), got {} element(s)",
                values.len()
            )));
        }
        let row_len = values.len() / num_envs;
        if row_len == 0 {
            return Ok(());
        }

        let established = self.stats.mean().len();
        if established != 0 && established != row_len {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeObservation dimensionality mismatch: expected {established} \
                 element(s) per worker row, got {row_len}"
            )));
        }

        let selected = |worker_index: usize| match pass {
            Pass::Primary => true,
            Pass::FinalOnly(mask) => mask.get(worker_index).copied().unwrap_or(false),
        };

        let mut rows: Vec<Vec<f64>> = sample_values
            .chunks(row_len)
            .map(ToOwned::to_owned)
            .collect();

        // The primary pass stages the update on a copy of the running statistics until the
        // backend replacement succeeds, so an export/import error cannot advance wrapper state
        // without changing the observations. The final-observation pass is transform-only: it
        // normalizes with the current statistics directly and pays no statistics clone.
        let staged = match &pass {
            Pass::Primary => {
                let mut staged = self.stats.clone();
                // Every worker row updates the shared estimator before any row is normalized, so
                // all lanes of one batch are normalized with the same statistics.
                for row in &rows {
                    staged.update(row)?;
                }
                Some(staged)
            }
            Pass::FinalOnly(_) => None,
        };
        let stats = staged.as_ref().unwrap_or(&self.stats);
        for (worker_index, row) in rows.iter_mut().enumerate() {
            if selected(worker_index) {
                stats.normalize_in_place(row, self.epsilon)?;
            }
        }

        let mut converted_values = Vec::with_capacity(values.len());
        for (worker_index, (chunk, row)) in values.chunks(row_len).zip(rows.iter()).enumerate() {
            if !selected(worker_index) {
                // Not normalized: preserve the original dtype values exactly.
                converted_values.extend(chunk.iter().cloned());
                continue;
            }
            for (index, normalized) in row.iter().enumerate() {
                let converted = num_traits::cast::<f64, V::DType>(*normalized).ok_or_else(|| {
                    GymnasiumError::TypeError(format!(
                        "VectorNormalizeObservation normalized value at row {worker_index}, index {index} cannot be represented by the observation dtype"
                    ))
                })?;
                if !converted.is_finite() {
                    return Err(GymnasiumError::ValueError(format!(
                        "VectorNormalizeObservation normalized value at row {worker_index}, index {index} became non-finite"
                    )));
                }
                converted_values.push(converted);
            }
        }

        observations.replace_from_vec(converted_values)?;
        if let Some(staged) = staged {
            self.stats = staged;
        }
        Ok(())
    }
}

impl<V: VectorEnv> VectorWrapper<V> for VectorNormalizeObservation<V>
where
    V::DType: Float,
{
    fn pre_step(&mut self, _env: &V) -> Result<()> {
        self.validate_configuration()
    }

    fn pre_reset(&mut self, _env: &V) -> Result<()> {
        self.validate_configuration()
    }

    fn wrap_batched_observation(
        &mut self,
        env: &V,
        observations: &mut V::BatchedTensorLike,
    ) -> Result<()> {
        self.normalize_batch(env, observations, Pass::Primary)
    }

    fn wrap_final_observations(
        &mut self,
        env: &V,
        observations: &mut V::BatchedTensorLike,
        mask: &[bool],
    ) -> Result<()> {
        self.normalize_batch(env, observations, Pass::FinalOnly(mask))
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use super::*;
    use crate::env::{
        Env, EnvConfig, Info, ResetReturn, StepReturn, SyncVectorEnv, VectorAutoResetMode,
    };
    use crate::space::{BoxSpace, DiscreteSpace};

    type Obs = ndarray::Array<f32, ndarray::IxDyn>;
    type Act = ndarray::Array<usize, ndarray::IxDyn>;

    #[derive(Clone, Copy)]
    struct ProbeConfig;

    impl EnvConfig for ProbeConfig {}

    /// Minimal [`Env`]; `step`/`reset` are never exercised here, the hooks are driven directly
    /// against hand-built batches.
    struct ProbeEnv {
        action_space: DiscreteSpace,
        observation_space: BoxSpace<f32>,
    }

    impl Env for ProbeEnv {
        type DType = f32;
        type TensorLike = Obs;
        type ActionDType = usize;
        type ActionTensorLike = Act;
        type Config = ProbeConfig;
        type ActionSpace = DiscreteSpace;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = Info;

        fn action_space(&self) -> &Self::ActionSpace {
            &self.action_space
        }

        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }

        fn new(_cfg: Self::Config) -> Result<Self>
        where
            Self: Sized,
        {
            Ok(Self {
                action_space: DiscreteSpace::new(2)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by VectorNormalizeObservation unit tests")
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by VectorNormalizeObservation unit tests")
        }
    }

    type ProbeVectorEnv = SyncVectorEnv<ProbeEnv>;

    fn probe_env(num_envs: usize) -> ProbeVectorEnv {
        SyncVectorEnv::from_envs(
            (0..num_envs)
                .map(|_| ProbeEnv::new(ProbeConfig).expect("probe env"))
                .collect(),
            VectorAutoResetMode::Disabled,
        )
        .expect("probe vector env")
    }

    fn batch(num_envs: usize, values: Vec<f32>) -> Obs {
        let row_len = values.len() / num_envs;
        Obs::from_shape_vec(ndarray::IxDyn(&[num_envs, row_len]), values).expect("valid batch")
    }

    fn flat(observations: &Obs) -> Vec<f32> {
        observations.as_slice().expect("contiguous batch").to_vec()
    }

    #[test]
    fn every_worker_row_updates_the_single_shared_estimator() {
        let env = probe_env(3);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        let mut observations = batch(3, vec![1.0, 2.0, 3.0]);

        wrapper
            .wrap_batched_observation(&env, &mut observations)
            .expect("batch must normalize");

        assert_eq!(
            wrapper.count(),
            3,
            "one update per worker row, not per batch"
        );
        let state = wrapper.state();
        assert_eq!(
            state.mean.len(),
            1,
            "row dimensionality is elements / num_envs"
        );
        assert!(
            (state.mean[0] - 2.0).abs() < 1e-12,
            "mean over all three lanes"
        );
    }

    #[test]
    fn final_observations_are_transform_only_and_respect_the_mask() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        let mut primary = batch(2, vec![0.0, 4.0]);
        wrapper
            .wrap_batched_observation(&env, &mut primary)
            .expect("primary batch must normalize");
        let stats_after_primary = wrapper.state();

        let mut finals = batch(2, vec![10.0, 20.0]);
        wrapper
            .wrap_final_observations(&env, &mut finals, &[true, false])
            .expect("final batch must normalize");

        assert_eq!(
            wrapper.state(),
            stats_after_primary,
            "final observations must not advance the shared statistics"
        );
        let finals = flat(&finals);
        let variance = stats_after_primary.m2[0] / stats_after_primary.count as f64;
        let expected = ((10.0 - stats_after_primary.mean[0]) / (variance + 1e-8).sqrt()) as f32;
        assert!(
            (finals[0] - expected).abs() <= expected.abs() * 1e-6,
            "masked row must be normalized with the post-primary statistics: \
             got {} expected {expected}",
            finals[0]
        );
        assert_eq!(
            finals[1], 20.0,
            "an unmasked row must be left exactly as the environment produced it"
        );
    }

    #[test]
    fn a_row_length_change_is_rejected_without_discarding_statistics() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        wrapper
            .wrap_batched_observation(&env, &mut batch(2, vec![1.0, 2.0]))
            .expect("first batch establishes the row dimensionality");
        let before = wrapper.state();

        let err = wrapper
            .wrap_batched_observation(&env, &mut batch(2, vec![1.0, 2.0, 3.0, 4.0]))
            .expect_err("a later batch with a different row length must be rejected");

        assert!(
            matches!(err, GymnasiumError::ValueError(_)),
            "unexpected error variant: {err:?}"
        );
        assert_eq!(
            wrapper.state(),
            before,
            "a rejected batch must leave the statistics unchanged"
        );
    }

    #[test]
    fn a_batch_that_is_not_divisible_by_num_envs_is_rejected() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        let mut ragged =
            Obs::from_shape_vec(ndarray::IxDyn(&[3]), vec![1.0, 2.0, 3.0]).expect("valid tensor");

        let err = wrapper
            .wrap_batched_observation(&env, &mut ragged)
            .expect_err("an element count that is not a multiple of num_envs must be rejected");

        assert!(
            matches!(err, GymnasiumError::ValueError(_)),
            "unexpected error variant: {err:?}"
        );
        assert_eq!(wrapper.count(), 0);
    }

    #[test]
    fn non_finite_batch_is_rejected_before_mutation() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        let mut observations = batch(2, vec![1.0, f32::NAN]);

        let error = wrapper
            .wrap_batched_observation(&env, &mut observations)
            .expect_err("a non-finite observation must be rejected");

        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert_eq!(flat(&observations)[0], 1.0);
        assert!(flat(&observations)[1].is_nan());
        assert_eq!(wrapper.count(), 0);
    }

    #[test]
    fn set_state_rejects_a_dimensionality_mismatch_and_an_inconsistent_state() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        wrapper
            .wrap_batched_observation(&env, &mut batch(2, vec![1.0, 2.0]))
            .expect("first batch establishes the row dimensionality");

        let mismatched = NormalizeObservationState {
            mean: vec![0.0, 0.0],
            m2: vec![0.0, 0.0],
            count: 2,
        };
        assert!(
            matches!(
                wrapper.set_state(mismatched),
                Err(GymnasiumError::ValueError(_))
            ),
            "a state whose dimensionality differs from the established one must be rejected"
        );

        let inconsistent = NormalizeObservationState {
            mean: vec![0.0],
            m2: vec![0.0, 0.0],
            count: 1,
        };
        assert!(
            matches!(
                VectorNormalizeObservation::<ProbeVectorEnv>::new().set_state(inconsistent),
                Err(GymnasiumError::ValueError(_))
            ),
            "a state whose mean/m2 lengths disagree must be rejected"
        );

        let before = wrapper.state();
        let invalid = NormalizeObservationState {
            mean: vec![f64::NAN, 0.0],
            m2: vec![0.0, 0.0],
            count: 2,
        };
        assert!(
            matches!(
                wrapper.set_state(invalid),
                Err(GymnasiumError::ValueError(_))
            ),
            "a state with a non-finite mean must be rejected"
        );
        assert_eq!(
            wrapper.state(),
            before,
            "rejected state must not mutate the wrapper"
        );
    }

    #[test]
    fn with_epsilon_overrides_the_default_variance_floor() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new().with_epsilon(1.0);
        let mut observations = batch(2, vec![0.0, 0.0]);

        wrapper
            .wrap_batched_observation(&env, &mut observations)
            .expect("batch must normalize");

        // Zero variance plus epsilon 1.0 leaves the centered value unscaled.
        assert_eq!(flat(&observations), vec![0.0, 0.0]);

        let mut next = batch(2, vec![2.0, 2.0]);
        wrapper
            .wrap_batched_observation(&env, &mut next)
            .expect("batch must normalize");
        let state = wrapper.state();
        let variance = state.m2[0] / state.count as f64;
        let expected = ((2.0 - state.mean[0]) / (variance + 1.0).sqrt()) as f32;
        assert!((flat(&next)[0] - expected).abs() < 1e-6);
    }

    #[test]
    fn try_with_epsilon_rejects_non_finite_configuration() {
        let error = VectorNormalizeObservation::<ProbeVectorEnv>::new()
            .try_with_epsilon(f64::INFINITY)
            .err()
            .expect("non-finite epsilon must be rejected");
        assert!(matches!(error, GymnasiumError::ValueError(_)));
    }
}
