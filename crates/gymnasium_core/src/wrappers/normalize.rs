//! Observation-normalization [`Wrapper`].

use core::marker::PhantomData;

use num_traits::{Float, ToPrimitive};

use crate::{backend::TensorLike, env::Env, wrappers::Wrapper, GymnasiumError, Result};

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
/// sized lazily on the first observation. Values move through [`TensorLike::to_vec`] and
/// [`TensorLike::replace_from_vec`], so backends retain responsibility for safe synchronization,
/// copying, repacking, and device-preserving replacement.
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

impl<E: Env> Wrapper<E> for NormalizeObservation<E>
where
    E::DType: Float,
{
    fn wrap_observation(&mut self, _env: &E, observation: &mut E::TensorLike) -> Result<()> {
        let mut values = observation.to_vec()?;
        let n = values.len();
        if n == 0 {
            return Ok(());
        }

        // Stage statistics until backend replacement succeeds, so an export/import
        // error cannot advance wrapper state without changing the observation.
        let mut mean = if self.mean.len() == n {
            self.mean.clone()
        } else {
            vec![0.0; n]
        };
        let mut m2 = if self.m2.len() == n {
            self.m2.clone()
        } else {
            vec![0.0; n]
        };
        let next_count = if self.mean.len() == n {
            self.count + 1
        } else {
            1
        };
        let count = next_count as f64;
        for (index, value) in values.iter_mut().enumerate() {
            let x = value.to_f64().unwrap_or(0.0);
            if x.is_nan() {
                // Skip folding a NaN element into the running estimator: `self.mean`/`self.m2`
                // are never reset, so one NaN observation would otherwise permanently poison
                // this dimension's statistics. Leave the already-NaN value as-is rather than
                // trying to "fix" upstream NaN.
                continue;
            }
            // Welford online mean/variance.
            let delta = x - mean[index];
            mean[index] += delta / count;
            let delta2 = x - mean[index];
            m2[index] += delta * delta2;
            let variance = if next_count > 1 {
                m2[index] / count
            } else {
                0.0
            };
            let normalized = (x - mean[index]) / (variance + self.epsilon).sqrt();
            if let Some(converted) = num_traits::cast(normalized) {
                *value = converted;
            }
        }

        observation.replace_from_vec(values)?;
        self.mean = mean;
        self.m2 = m2;
        self.count = next_count;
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

    #[cfg(feature = "burn")]
    #[test]
    fn owned_export_normalizes_backend_without_borrowed_slices() {
        use crate::backend::burn::BurnTensor;

        let env = TestEnv::<BurnTensor<f32>>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<BurnTensor<f32>>>::new();
        let mut observation =
            BurnTensor::<f32>::from_shape_vec(&[2], vec![1.0, 2.0]).expect("valid burn tensor");

        wrapper
            .wrap_observation(&env, &mut observation)
            .expect("owned tensor export/import must support normalization");

        assert_eq!(wrapper.count(), 1);
        assert_eq!(
            observation.to_vec().expect("export normalized values"),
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
