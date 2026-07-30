//! Observation-normalization [`Wrapper`].

use core::marker::PhantomData;

use num_traits::{Float, ToPrimitive};

use crate::{
    backend::TensorLike, env::Env, wrappers::stats::RunningMeanStd, wrappers::Wrapper,
    GymnasiumError, Result,
};

/// A [`Wrapper`] that rescales each observation to (approximately) zero mean and unit variance
/// with a per-dimension running mean/variance maintained by Welford's online algorithm:
/// `(x - μ) / sqrt(σ² + ε)`. The analogue of Gymnasium's `NormalizeObservation`.
///
/// The transform only rescales values, so it is shape-preserving and fits the standard
/// [`Wrapper`] contract without changing the observation space. It applies to float observations
/// (`E::DType: Float`) and updates on every observation returned by both
/// [`Env::reset`] and [`Env::step`].
///
/// Statistics accumulate across episodes (never reset), matching Gymnasium. Running vectors are
/// sized lazily on the first observation. Values are normalized in place through
/// [`TensorLike::with_host_write`] when the backend offers a borrowed host view, and otherwise
/// move through the owned [`TensorLike::to_vec`] / [`TensorLike::replace_from_vec`] round-trip, so
/// backends retain responsibility for safe synchronization, copying, repacking, and
/// device-preserving replacement.
pub struct NormalizeObservation<E: Env> {
    mean: Vec<f64>,
    m2: Vec<f64>,
    count: u64,
    epsilon: f64,
    marker: PhantomData<fn() -> E>,
}

/// A checkpointable snapshot of [`NormalizeObservation`]'s running mean/variance statistics.
///
/// Obtained via [`NormalizeObservation::state`] and installed via
/// [`NormalizeObservation::set_state`] so a training run can persist and resume the
/// normalization statistics across a process restart instead of silently restarting them from
/// scratch.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizeObservationState {
    /// Per-dimension running mean.
    pub mean: Vec<f64>,
    /// Per-dimension Welford `m2` (sum of squared differences from the running mean).
    pub m2: Vec<f64>,
    /// Number of observations folded into the running statistics so far.
    pub count: u64,
}

impl<E: Env> NormalizeObservation<E> {
    /// Create a normalizer with the default numerical-stability epsilon (`1e-8`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            mean: Vec::new(),
            m2: Vec::new(),
            count: 0,
            epsilon: 1e-8,
            marker: PhantomData,
        }
    }

    /// Set the numerical-stability epsilon added to the variance before the square root.
    #[must_use]
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Number of observations folded into the running statistics so far.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Snapshot the running mean/variance statistics for checkpointing.
    #[must_use]
    pub fn state(&self) -> NormalizeObservationState {
        NormalizeObservationState {
            mean: self.mean.clone(),
            m2: self.m2.clone(),
            count: self.count,
        }
    }

    /// Restore previously snapshotted running statistics, e.g. when resuming training from a
    /// checkpoint.
    ///
    /// Returns [`GymnasiumError::ValueError`] instead of panicking when `state` cannot be
    /// installed:
    /// - `state.mean` and `state.m2` disagree in length (an internally inconsistent state), or
    /// - this wrapper has already established a dimensionality (from a prior
    ///   [`Wrapper::wrap_observation`] call) that differs from `state.mean`'s length.
    ///
    /// A wrapper that has not yet observed anything (fresh, or newly constructed for restoring a
    /// checkpoint) has no established dimensionality yet, so it accepts any internally consistent
    /// state and adopts its dimensionality.
    pub fn set_state(&mut self, state: NormalizeObservationState) -> Result<()> {
        if state.mean.len() != state.m2.len() {
            return Err(GymnasiumError::ValueError(format!(
                "NormalizeObservationState is internally inconsistent: mean has {} element(s) \
                 but m2 has {}",
                state.mean.len(),
                state.m2.len()
            )));
        }
        if !self.mean.is_empty() && self.mean.len() != state.mean.len() {
            return Err(GymnasiumError::ValueError(format!(
                "NormalizeObservationState dimensionality mismatch: wrapper expects {} \
                 element(s), state has {}",
                self.mean.len(),
                state.mean.len()
            )));
        }
        self.mean = state.mean;
        self.m2 = state.m2;
        self.count = state.count;
        Ok(())
    }
}

impl<E: Env> Default for NormalizeObservation<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: Env> NormalizeObservation<E>
where
    E::DType: Float,
{
    /// Stages the Welford update for `values` and rewrites them in place with the normalized
    /// result, returning the staged statistics.
    ///
    /// The staged statistics are deliberately NOT installed here: the caller commits them only
    /// once the normalized values have actually reached the backend, so an export/import error
    /// cannot advance wrapper state without changing the observation.
    fn stage_and_normalize(&self, values: &mut [E::DType]) -> Result<RunningMeanStd> {
        let mut sample: Vec<f64> = values.iter().map(|v| v.to_f64().unwrap_or(0.0)).collect();

        let mut staged =
            RunningMeanStd::from_parts(self.mean.clone(), self.m2.clone(), self.count)?;
        staged.update(&sample)?;
        staged.normalize_in_place(&mut sample, self.epsilon);

        for (value, normalized) in values.iter_mut().zip(sample.iter()) {
            if normalized.is_nan() {
                // NaN elements pass through `RunningMeanStd::normalize_in_place` untouched;
                // leave the already-NaN value as-is rather than trying to "fix" upstream NaN.
                continue;
            }
            if let Some(converted) = num_traits::cast(*normalized) {
                *value = converted;
            }
        }

        Ok(staged)
    }

    /// Installs previously staged statistics.
    fn commit(&mut self, staged: &RunningMeanStd) {
        self.mean = staged.mean().to_vec();
        self.m2 = staged.m2().to_vec();
        self.count = staged.count();
    }
}

impl<E: Env> Wrapper<E> for NormalizeObservation<E>
where
    E::DType: Float,
{
    fn wrap_observation(&mut self, _env: &E, observation: &mut E::TensorLike) -> Result<()> {
        // Borrowed-host fast path: normalize in place without an owned round-trip. The write has
        // already landed by the time the closure returns, so the staged statistics are committed
        // straight after (an error inside the closure leaves both the values and the statistics
        // untouched). `Ok(None)` means the backend has no sound borrowed path and the owned
        // fallback below runs instead; an `Err` is a detected aliasing conflict and propagates
        // rather than degrading into a silent copy.
        if let Some(staged) = observation.with_host_write(|values| {
            if values.is_empty() {
                return Ok(None);
            }
            self.stage_and_normalize(values).map(Some)
        })? {
            if let Some(staged) = staged? {
                self.commit(&staged);
            }
            return Ok(());
        }

        let mut values = observation.to_vec()?;
        let n = values.len();
        if n == 0 {
            return Ok(());
        }

        // Stage the Welford update on a copy of the running statistics until backend
        // replacement succeeds, so an export/import error cannot advance wrapper state
        // without changing the observation.
        let staged = self.stage_and_normalize(&mut values)?;

        observation.replace_from_vec(values)?;
        self.commit(&staged);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(any(feature = "burn", feature = "ndarray", feature = "serde"))]
    use super::*;
    #[cfg(any(feature = "burn", feature = "ndarray"))]
    use crate::env::{EnvConfig, ResetReturn, StepReturn};
    #[cfg(any(feature = "burn", feature = "ndarray"))]
    use crate::space::BoxSpace;

    #[cfg(any(feature = "burn", feature = "ndarray"))]
    #[derive(Clone, Copy)]
    struct TestEnvConfig;

    #[cfg(any(feature = "burn", feature = "ndarray"))]
    impl EnvConfig for TestEnvConfig {}

    /// Minimal [`Env`] whose observation/action tensor backend is generic, so the same
    /// scaffolding can be reused with any [`TensorLike`] implementation under test. Its
    /// `step`/`reset` are never exercised here: [`NormalizeObservation::wrap_observation`] is
    /// called directly against a hand-built observation.
    #[cfg(any(feature = "burn", feature = "ndarray"))]
    struct TestEnv<T> {
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
        marker: PhantomData<fn() -> T>,
    }

    #[cfg(any(feature = "burn", feature = "ndarray"))]
    impl<T> Env for TestEnv<T>
    where
        T: TensorLike<f32>,
    {
        type DType = f32;
        type TensorLike = T;
        type ActionDType = f32;
        type ActionTensorLike = T;
        type Config = TestEnvConfig;
        type ActionSpace = BoxSpace<f32>;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = ();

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
                action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)?,
                marker: PhantomData,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by NormalizeObservation tests")
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by NormalizeObservation tests")
        }
    }

    #[cfg(feature = "ndarray")]
    type ArrayF32 = ndarray::Array<f32, ndarray::IxDyn>;

    #[cfg(feature = "ndarray")]
    fn array(data: Vec<f32>) -> ArrayF32 {
        ndarray::Array::from_shape_vec(ndarray::IxDyn(&[data.len()]), data)
            .expect("valid test array")
    }

    #[cfg(feature = "ndarray")]
    struct RejectingReplacementTensor {
        shape: Vec<usize>,
        values: Vec<f32>,
    }

    #[cfg(feature = "ndarray")]
    impl TensorLike<f32> for RejectingReplacementTensor {
        fn shape(&self) -> std::borrow::Cow<'_, [usize]> {
            std::borrow::Cow::Borrowed(&self.shape)
        }

        fn from_shape_vec(_shape: &[usize], _data: Vec<f32>) -> Result<Self> {
            Err(GymnasiumError::ValueError(
                "replacement deliberately rejected".to_string(),
            ))
        }

        fn is_contiguous(&self) -> bool {
            true
        }

        fn ensure_contiguous(&mut self) -> Result<()> {
            Ok(())
        }

        fn to_vec(&self) -> Result<Vec<f32>> {
            Ok(self.values.clone())
        }
    }

    /// Dynamic-rank burn tensors DO expose a borrowed host view, so this
    /// exercises the `with_host_write` fast path end to end against a real backend.
    /// The genuinely borrow-less backends are covered by
    /// [`normalization_over_a_backend_without_borrowed_slices`] below.
    #[cfg(feature = "burn")]
    #[test]
    fn normalization_over_a_burn_backend_with_borrowed_host_views() {
        use crate::backend::burn::BurnTensor;

        let env = TestEnv::<BurnTensor<f32>>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<BurnTensor<f32>>>::new();
        let mut observation =
            BurnTensor::<f32>::from_shape_vec(&[2], vec![1.0, 2.0]).expect("valid burn tensor");

        // Precondition: this backend really is on the borrowed path.
        assert!(
            observation
                .with_host_read(<[f32]>::to_vec)
                .expect("no conflict")
                .is_some(),
            "fixture must exercise the borrowed-view path"
        );

        wrapper
            .wrap_observation(&env, &mut observation)
            .expect("borrowed-view normalization must succeed");

        assert_eq!(wrapper.count(), 1);
        assert_eq!(
            observation.to_vec().expect("export normalized values"),
            vec![0.0, 0.0]
        );
    }

    /// The owned fallback against a backend that genuinely reports capability
    /// absence: ranked burn tensors inherit the `Ok(None)` defaults because their
    /// storage is not necessarily a host slice.
    #[cfg(feature = "burn")]
    #[test]
    fn normalization_over_a_backend_without_borrowed_slices() {
        type RankedBurnTensor1 = burn::tensor::Tensor<burn_ndarray::NdArray<f32>, 1>;

        let env = TestEnv::<RankedBurnTensor1>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<RankedBurnTensor1>>::new();
        let mut observation =
            <RankedBurnTensor1 as TensorLike<f32>>::from_shape_vec(&[2], vec![1.0, 2.0])
                .expect("valid ranked burn tensor");

        // Precondition: this backend really has no borrowed path.
        assert!(
            <RankedBurnTensor1 as TensorLike<f32>>::with_host_read(&observation, <[f32]>::to_vec)
                .expect("no conflict")
                .is_none(),
            "fixture must exercise the owned fallback"
        );

        wrapper
            .wrap_observation(&env, &mut observation)
            .expect("owned tensor export/import must support normalization");

        assert_eq!(wrapper.count(), 1);
        assert_eq!(
            <RankedBurnTensor1 as TensorLike<f32>>::to_vec(&observation)
                .expect("export normalized values"),
            vec![0.0, 0.0]
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn nan_observation_does_not_poison_running_statistics() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();

        // Seed the running mean/variance with a couple of ordinary observations.
        wrapper
            .wrap_observation(&env, &mut array(vec![1.0]))
            .expect("normal observation must normalize successfully");
        wrapper
            .wrap_observation(&env, &mut array(vec![2.0]))
            .expect("normal observation must normalize successfully");

        // A NaN observation must be skipped rather than folded into the Welford estimator.
        let mut nan_observation = array(vec![f32::NAN]);
        wrapper
            .wrap_observation(&env, &mut nan_observation)
            .expect("a NaN element must not cause an error");
        assert!(nan_observation[0].is_nan(), "NaN value is left as-is");

        assert!(
            wrapper.mean[0].is_finite(),
            "mean must remain finite after a NaN observation, got {}",
            wrapper.mean[0]
        );
        assert!(
            wrapper.m2[0].is_finite(),
            "m2 must remain finite after a NaN observation, got {}",
            wrapper.m2[0]
        );

        // Normalizing a subsequent, ordinary observation must still produce a finite value —
        // if the NaN had poisoned `mean`/`m2`, this would now be NaN forever.
        let mut next_observation = array(vec![1.5]);
        wrapper
            .wrap_observation(&env, &mut next_observation)
            .expect("normal observation must normalize successfully");
        assert!(
            next_observation[0].is_finite(),
            "subsequent normalization must not be poisoned by the earlier NaN"
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn replacement_failure_keeps_observation_and_statistics_unchanged() {
        let env =
            TestEnv::<RejectingReplacementTensor>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<RejectingReplacementTensor>>::new();
        let mut observation = RejectingReplacementTensor {
            shape: vec![2],
            values: vec![1.0, 2.0],
        };

        let error = wrapper
            .wrap_observation(&env, &mut observation)
            .expect_err("replacement must fail");

        assert!(error.to_string().contains("deliberately rejected"));
        assert_eq!(observation.values, vec![1.0, 2.0]);
        assert_eq!(
            wrapper.state(),
            NormalizeObservationState {
                mean: Vec::new(),
                m2: Vec::new(),
                count: 0,
            }
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn state_round_trip_reproduces_bit_identical_normalization() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut original = NormalizeObservation::<TestEnv<ArrayF32>>::new();

        // Fold a handful of observations into the running statistics.
        for values in [vec![1.0, -2.0], vec![3.0, 4.0], vec![-1.5, 0.5]] {
            original
                .wrap_observation(&env, &mut array(values))
                .expect("observation must normalize successfully");
        }

        // Snapshot mid-training, then restore onto a completely fresh wrapper.
        let snapshot = original.state();
        let mut restored = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        restored
            .set_state(snapshot.clone())
            .expect("restoring a freshly snapshotted state must succeed");
        assert_eq!(
            restored.state(),
            snapshot,
            "state() immediately after set_state() must equal the snapshot"
        );

        // Drive both wrappers with identical subsequent inputs and compare outputs bit-for-bit.
        let mut original_next = array(vec![2.0, -3.0]);
        let mut restored_next = array(vec![2.0, -3.0]);
        original
            .wrap_observation(&env, &mut original_next)
            .expect("original wrapper must normalize successfully");
        restored
            .wrap_observation(&env, &mut restored_next)
            .expect("restored wrapper must normalize successfully");

        assert_eq!(
            original_next[0].to_bits(),
            restored_next[0].to_bits(),
            "restored wrapper must reproduce bit-identical output (dim 0)"
        );
        assert_eq!(
            original_next[1].to_bits(),
            restored_next[1].to_bits(),
            "restored wrapper must reproduce bit-identical output (dim 1)"
        );
        assert_eq!(
            original.state(),
            restored.state(),
            "running statistics must stay in lockstep after the restore"
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn set_state_rejects_dimensionality_mismatch_against_established_shape() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        wrapper
            .wrap_observation(&env, &mut array(vec![1.0, 2.0]))
            .expect("observation must normalize successfully");

        let mismatched_state = NormalizeObservationState {
            mean: vec![0.0, 0.0, 0.0],
            m2: vec![0.0, 0.0, 0.0],
            count: 3,
        };

        let result = wrapper.set_state(mismatched_state);

        let err = result.expect_err(
            "restoring a state with a different dimensionality than the wrapper's established \
             shape must be rejected, not silently accepted or panicked on",
        );
        assert!(
            matches!(err, GymnasiumError::ValueError(_)),
            "unexpected error variant: {err:?}"
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn set_state_rejects_internally_inconsistent_state() {
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();

        let inconsistent_state = NormalizeObservationState {
            mean: vec![0.0, 0.0],
            m2: vec![0.0, 0.0, 0.0],
            count: 1,
        };

        let result = wrapper.set_state(inconsistent_state);

        let err = result
            .expect_err("a state whose mean/m2 lengths disagree with each other must be rejected");
        assert!(
            matches!(err, GymnasiumError::ValueError(_)),
            "unexpected error variant: {err:?}"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn state_serde_round_trip() {
        let state = NormalizeObservationState {
            mean: vec![1.0, -2.5, 3.75],
            m2: vec![0.25, 4.0, 0.0],
            count: 7,
        };

        let json = serde_json::to_string(&state).expect("state must serialize");
        let restored: NormalizeObservationState =
            serde_json::from_str(&json).expect("state must deserialize");

        assert_eq!(state, restored, "serde round-trip must be lossless");
    }
}
