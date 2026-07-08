//! Observation-normalization [`Wrapper`].

use core::marker::PhantomData;

use num_traits::{Float, ToPrimitive};

use crate::{backend::TensorLike, env::Env, wrappers::Wrapper, Result};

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
/// are sized lazily on the first observation and require contiguous storage; a non-contiguous
/// observation is passed through unchanged rather than mis-normalized.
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
        let Some(values) = observation.as_slice_mut() else {
            // Non-contiguous storage: pass through rather than silently mis-normalize.
            return Ok(());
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
