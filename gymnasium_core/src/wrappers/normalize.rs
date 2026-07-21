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
/// [`Env::reset`](crate::env::Env::reset) and [`Env::step`](crate::env::Env::step).
///
/// Statistics accumulate across episodes (never reset), matching Gymnasium. The running vectors
/// are sized lazily on the first observation and require contiguous storage:
/// [`Wrapper::wrap_observation`] returns a [`crate::GymnasiumError::ValueError`] for a
/// non-contiguous observation rather than silently skipping normalization.
pub struct NormalizeObservation<E: Env> {
    mean: Vec<f64>,
    m2: Vec<f64>,
    count: u64,
    epsilon: f64,
    marker: PhantomData<fn() -> E>,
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
        // SAFETY: `observation` is an exclusive `&mut` reference for the duration of this
        // call; no other handle to the same underlying buffer is alive here.
        let observation_slice = unsafe { observation.as_slice_mut() };
        let Some(values) = observation_slice else {
            return Err(GymnasiumError::ValueError(
                "NormalizeObservation requires a contiguous observation tensor".to_string(),
            ));
        };
        let n = values.len();
        if n == 0 {
            return Ok(());
        }
        // (Re)size the running vectors to the observation dimensionality on first use.
        if self.mean.len() != n {
            self.mean = vec![0.0; n];
            self.m2 = vec![0.0; n];
            self.count = 0;
        }
        self.count += 1;
        let count = self.count as f64;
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
            let delta = x - self.mean[index];
            self.mean[index] += delta / count;
            let delta2 = x - self.mean[index];
            self.m2[index] += delta * delta2;
            let variance = if self.count > 1 {
                self.m2[index] / count
            } else {
                0.0
            };
            let normalized = (x - self.mean[index]) / (variance + self.epsilon).sqrt();
            if let Some(converted) = num_traits::cast(normalized) {
                *value = converted;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{EnvConfig, ResetReturn, StepReturn};
    use crate::space::BoxSpace;

    #[derive(Clone, Copy)]
    struct TestEnvConfig;

    impl EnvConfig for TestEnvConfig {}

    /// Minimal [`Env`] whose observation/action tensor backend is generic, so the same
    /// scaffolding can be reused with any [`TensorLike`] implementation under test. Its
    /// `step`/`reset` are never exercised here: [`NormalizeObservation::wrap_observation`] is
    /// called directly against a hand-built observation.
    struct TestEnv<T> {
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
        marker: PhantomData<fn() -> T>,
    }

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

    #[cfg(feature = "burn")]
    #[test]
    fn non_contiguous_observation_returns_error_instead_of_silently_passing_through() {
        use crate::backend::burn::BurnTensor;

        let env = TestEnv::<BurnTensor<f32>>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<BurnTensor<f32>>>::new();
        // `BurnTensor::as_slice_mut` always returns `None`: an entire backend that never
        // exposes contiguous storage, matching the real Burn/PyTensor case this guards.
        let mut observation =
            BurnTensor::<f32>::from_shape_vec(&[2], vec![1.0, 2.0]).expect("valid burn tensor");

        let result = wrapper.wrap_observation(&env, &mut observation);

        let err =
            result.expect_err("non-contiguous observation must be rejected, not passed through");
        assert!(
            err.to_string().contains("contiguous"),
            "unexpected error message: {err}"
        );
        assert_eq!(
            wrapper.count(),
            0,
            "running statistics must stay untouched when normalization cannot run"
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
}
