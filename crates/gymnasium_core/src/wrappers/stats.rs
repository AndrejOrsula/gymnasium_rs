//! Shared per-dimension Welford running mean/variance estimator.
//!
//! Extracted from the scalar [`super::normalize::NormalizeObservation`] /
//! [`super::normalize_reward::NormalizeReward`] wrappers so the vector wrappers (Track C) can
//! share the identical online algorithm instead of duplicating it, while the scalar wrappers keep
//! delegating to it internally.

use crate::{GymnasiumError, Result};

/// Per-dimension Welford running mean/variance. NaN elements are skipped per dimension
/// (matching the scalar `NormalizeObservation` contract): a NaN sample element neither updates
/// that dimension's `mean`/`m2` nor is it overwritten by [`RunningMeanStd::normalize_in_place`].
///
/// Dimensions are sized lazily from the first non-empty sample passed to [`RunningMeanStd::update`]
/// (mirroring the scalar wrappers' lazy-dim-sizing behavior on their very first observation).
/// Once sized, a later `update` call with a differently-shaped sample is rejected with
/// [`GymnasiumError::ValueError`] rather than silently discarding the accumulated statistics.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RunningMeanStd {
    mean: Vec<f64>,
    m2: Vec<f64>,
    count: u64,
}

impl RunningMeanStd {
    /// Create an empty estimator with no established dimensionality yet.
    pub(crate) fn new() -> Self {
        Self {
            mean: Vec::new(),
            m2: Vec::new(),
            count: 0,
        }
    }

    /// Fold one sample into the running statistics using Welford's online algorithm.
    ///
    /// Lazily sizes `mean`/`m2` to `sample.len()` on the first call (when no dimensionality has
    /// been established yet, i.e. `self.mean` is empty). On every later call, `sample.len()` must
    /// match the established dimensionality, else this returns
    /// [`GymnasiumError::ValueError`] and leaves the statistics unchanged.
    ///
    /// NaN elements are skipped per dimension: `self.mean`/`self.m2` at that index are left
    /// untouched (a NaN sample must not permanently poison a dimension's statistics), but
    /// `self.count` still advances so the single running divisor stays uniform across dimensions
    /// (matching the pre-extraction scalar-wrapper behavior).
    pub(crate) fn update(&mut self, sample: &[f64]) -> Result<()> {
        let n = sample.len();
        if self.mean.is_empty() && n > 0 {
            self.mean = vec![0.0; n];
            self.m2 = vec![0.0; n];
        } else if self.mean.len() != n {
            return Err(GymnasiumError::ValueError(format!(
                "RunningMeanStd dimensionality mismatch: expected {} element(s), got {}",
                self.mean.len(),
                n
            )));
        }

        self.count += 1;
        let count = self.count as f64;
        for ((mean, m2), &x) in self
            .mean
            .iter_mut()
            .zip(self.m2.iter_mut())
            .zip(sample.iter())
        {
            if x.is_nan() {
                // Skip folding a NaN element into the running estimator: `mean`/`m2` are never
                // reset, so one NaN sample would otherwise permanently poison this dimension's
                // statistics.
                continue;
            }
            let delta = x - *mean;
            *mean += delta / count;
            let delta2 = x - *mean;
            *m2 += delta * delta2;
        }
        Ok(())
    }

    /// Normalize `values` in place: `(x - mean) / sqrt(m2/count + epsilon)` per dimension.
    ///
    /// Identity (no-op) while `count == 0` (no statistics established yet). NaN elements pass
    /// through untouched, matching [`RunningMeanStd::update`]'s NaN-skip contract. `values` is
    /// zipped against the established `mean`/`m2`, so elements beyond the established
    /// dimensionality (or when `values` is shorter) are simply not visited.
    pub(crate) fn normalize_in_place(&self, values: &mut [f64], epsilon: f64) {
        if self.count == 0 {
            return;
        }
        let count = self.count as f64;
        for ((value, mean), m2) in values.iter_mut().zip(self.mean.iter()).zip(self.m2.iter()) {
            if value.is_nan() {
                continue;
            }
            let variance = m2 / count;
            *value = (*value - mean) / (variance + epsilon).sqrt();
        }
    }

    /// Per-dimension running mean.
    pub(crate) fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Per-dimension Welford `m2` (sum of squared differences from the running mean).
    pub(crate) fn m2(&self) -> &[f64] {
        &self.m2
    }

    /// Number of samples folded into the running statistics so far.
    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    /// Validated resurrection of previously snapshotted parts (e.g. from a wrapper's
    /// checkpointed state). Returns [`GymnasiumError::ValueError`] when `mean`/`m2` disagree in
    /// length (an internally inconsistent state) instead of constructing an unsound estimator.
    pub(crate) fn from_parts(mean: Vec<f64>, m2: Vec<f64>, count: u64) -> Result<Self> {
        if mean.len() != m2.len() {
            return Err(GymnasiumError::ValueError(format!(
                "RunningMeanStd is internally inconsistent: mean has {} element(s) but m2 has {}",
                mean.len(),
                m2.len()
            )));
        }
        Ok(Self { mean, m2, count })
    }
}

impl Default for RunningMeanStd {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two-pass mean/variance oracle (population variance, matching Welford's `m2 / count`)
    /// for a single dimension, used to check the online algorithm against a straightforward
    /// non-incremental computation.
    fn two_pass_mean_variance(samples: &[f64]) -> (f64, f64) {
        let n = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / n;
        let variance = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        (mean, variance)
    }

    #[test]
    fn welford_matches_two_pass_oracle_on_a_fixed_sequence() {
        let sequence: [f64; 6] = [1.0, -2.0, 3.5, 0.25, -7.0, 4.0];

        let mut estimator = RunningMeanStd::new();
        for &x in &sequence {
            estimator.update(&[x]).expect("scalar update must succeed");
        }

        let (expected_mean, expected_variance) = two_pass_mean_variance(&sequence);
        let got_mean = estimator.mean()[0];
        let got_variance = estimator.m2()[0] / estimator.count() as f64;

        assert_eq!(estimator.count(), sequence.len() as u64);
        assert!(
            (got_mean - expected_mean).abs() < 1e-9,
            "mean mismatch: got {got_mean}, expected {expected_mean}"
        );
        assert!(
            (got_variance - expected_variance).abs() < 1e-9,
            "variance mismatch: got {got_variance}, expected {expected_variance}"
        );
    }

    #[test]
    fn welford_matches_two_pass_oracle_multi_dimensional() {
        let rows: [[f64; 2]; 4] = [[1.0, 10.0], [2.0, 8.0], [3.0, 12.0], [-1.0, 9.0]];

        let mut estimator = RunningMeanStd::new();
        for row in &rows {
            estimator.update(row).expect("row update must succeed");
        }

        for dim in 0..2 {
            let column: Vec<f64> = rows.iter().map(|row| row[dim]).collect();
            let (expected_mean, expected_variance) = two_pass_mean_variance(&column);
            let got_mean = estimator.mean()[dim];
            let got_variance = estimator.m2()[dim] / estimator.count() as f64;
            assert!(
                (got_mean - expected_mean).abs() < 1e-9,
                "dim {dim} mean mismatch: got {got_mean}, expected {expected_mean}"
            );
            assert!(
                (got_variance - expected_variance).abs() < 1e-9,
                "dim {dim} variance mismatch: got {got_variance}, expected {expected_variance}"
            );
        }
    }

    #[test]
    fn update_skips_nan_elements_without_poisoning_that_dimension() {
        let mut estimator = RunningMeanStd::new();
        estimator.update(&[1.0]).expect("normal sample");
        estimator.update(&[2.0]).expect("normal sample");

        estimator
            .update(&[f64::NAN])
            .expect("a NaN element must not cause an error");

        assert!(
            estimator.mean()[0].is_finite(),
            "mean must remain finite after a NaN sample, got {}",
            estimator.mean()[0]
        );
        assert!(
            estimator.m2()[0].is_finite(),
            "m2 must remain finite after a NaN sample, got {}",
            estimator.m2()[0]
        );
        // count still advances even though the NaN sample was skipped for mean/m2.
        assert_eq!(estimator.count(), 3);

        estimator.update(&[1.5]).expect("subsequent normal sample");
        assert!(
            estimator.mean()[0].is_finite(),
            "subsequent update must not be poisoned by the earlier NaN"
        );
    }

    #[test]
    fn normalize_in_place_skips_nan_values_leaving_them_untouched() {
        let mut estimator = RunningMeanStd::new();
        estimator.update(&[1.0, 2.0]).expect("update must succeed");
        estimator.update(&[3.0, 4.0]).expect("update must succeed");

        let mut values = [f64::NAN, 4.0];
        estimator.normalize_in_place(&mut values, 1e-8);

        assert!(values[0].is_nan(), "NaN element must be left untouched");
        assert!(values[1].is_finite(), "non-NaN element must be normalized");
    }

    #[test]
    fn update_lazily_sizes_dimensions_on_first_sample() {
        let mut estimator = RunningMeanStd::new();
        assert_eq!(estimator.mean().len(), 0);

        estimator
            .update(&[1.0, 2.0, 3.0])
            .expect("first sample establishes dimensionality");

        assert_eq!(estimator.mean().len(), 3);
        assert_eq!(estimator.m2().len(), 3);
        assert_eq!(estimator.count(), 1);
    }

    #[test]
    fn update_rejects_a_later_dimensionality_mismatch() {
        let mut estimator = RunningMeanStd::new();
        estimator
            .update(&[1.0, 2.0])
            .expect("first sample establishes dimensionality");

        let before = estimator.clone();
        let err = estimator
            .update(&[1.0, 2.0, 3.0])
            .expect_err("a later sample with a different length must be rejected");
        assert!(
            matches!(err, GymnasiumError::ValueError(_)),
            "unexpected error variant: {err:?}"
        );
        assert_eq!(
            estimator, before,
            "a rejected update must leave statistics unchanged"
        );
    }

    #[test]
    fn from_parts_validates_length_agreement() {
        let ok = RunningMeanStd::from_parts(vec![1.0, 2.0], vec![0.1, 0.2], 5)
            .expect("matching lengths must be accepted");
        assert_eq!(ok.mean(), &[1.0, 2.0]);
        assert_eq!(ok.m2(), &[0.1, 0.2]);
        assert_eq!(ok.count(), 5);

        let err = RunningMeanStd::from_parts(vec![1.0, 2.0], vec![0.1, 0.2, 0.3], 5)
            .expect_err("mismatched lengths must be rejected");
        assert!(
            matches!(err, GymnasiumError::ValueError(_)),
            "unexpected error variant: {err:?}"
        );
    }

    #[test]
    fn normalize_in_place_is_identity_while_count_is_zero() {
        let estimator = RunningMeanStd::new();
        let mut values = [1.0, -2.0, f64::NAN];

        estimator.normalize_in_place(&mut values, 1e-8);

        assert_eq!(values[0], 1.0, "no statistics established yet: identity");
        assert_eq!(values[1], -2.0, "no statistics established yet: identity");
        assert!(
            values[2].is_nan(),
            "NaN element must remain NaN (and untouched) under the identity no-op"
        );
    }
}
