//! Shared per-dimension Welford running mean/variance estimator.
//!
//! Extracted from the scalar [`super::normalize::NormalizeObservation`] /
//! [`super::normalize_reward::NormalizeReward`] wrappers so the vector wrappers (Track C) can
//! share the identical online algorithm instead of duplicating it, while the scalar wrappers keep
//! delegating to it internally.

use crate::{GymnasiumError, Result};

/// Per-dimension Welford running mean/variance.
///
/// Dimensions are sized lazily from the first non-empty sample passed to [`RunningMeanStd::update`]
/// (mirroring the scalar wrappers' lazy-dim-sizing behavior on their very first observation).
/// Once sized, a later `update` call with a differently-shaped sample is rejected with
/// [`GymnasiumError::ValueError`] rather than silently discarding the accumulated statistics.
/// Every sample value must be finite. Validation happens before any dimension, count, or sample
/// output is changed, so a rejected sample leaves the estimator unchanged.
#[derive(Debug, PartialEq)]
pub(crate) struct RunningMeanStd {
    mean: Vec<f64>,
    m2: Vec<f64>,
    count: u64,
}

impl Clone for RunningMeanStd {
    fn clone(&self) -> Self {
        Self {
            mean: self.mean.clone(),
            m2: self.m2.clone(),
            count: self.count,
        }
    }

    /// Refill `self`'s existing buffers, so a staging copy taken every step reuses them
    /// instead of allocating (the derived impl would clone into fresh vectors).
    fn clone_from(&mut self, source: &Self) {
        self.mean.clone_from(&source.mean);
        self.m2.clone_from(&source.m2);
        self.count = source.count;
    }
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
    /// Every element must be finite. Non-finite samples are rejected before the estimator is
    /// resized or its count is advanced. The complete Welford update validates every dimension
    /// first, then recomputes the same pure arithmetic while committing, so an arithmetic error
    /// leaves the estimator unchanged without staging full-size replacement vectors.
    pub(crate) fn update(&mut self, sample: &[f64]) -> Result<()> {
        if let Some(index) = sample.iter().position(|value| !value.is_finite()) {
            return Err(GymnasiumError::ValueError(format!(
                "RunningMeanStd sample value at index {index} must be finite"
            )));
        }

        let n = sample.len();
        if n == 0 && self.mean.is_empty() {
            return Ok(());
        }
        if !(self.mean.is_empty() && n > 0) && self.mean.len() != n {
            return Err(GymnasiumError::ValueError(format!(
                "RunningMeanStd dimensionality mismatch: expected {} element(s), got {}",
                self.mean.len(),
                n
            )));
        }

        let next_count = checked_next_count(self.count)?;
        let needs_dimensions = self.mean.is_empty() && n > 0;

        // Validate the complete update before changing either vector. For an established
        // estimator each dimension is independent; for the first sample the prior values are
        // the implicit zero vectors that will be installed after this pass succeeds.
        for (index, &x) in sample.iter().enumerate() {
            let (mean, m2) = if needs_dimensions {
                (0.0, 0.0)
            } else {
                (self.mean[index], self.m2[index])
            };
            checked_welford_update(mean, m2, next_count, x, index)?;
        }

        if needs_dimensions {
            self.mean = vec![0.0; n];
            self.m2 = vec![0.0; n];
        }
        for (index, &x) in sample.iter().enumerate() {
            let (updated_mean, updated_m2) =
                checked_welford_update(self.mean[index], self.m2[index], next_count, x, index)
                    .expect("validated Welford update must remain finite");
            self.mean[index] = updated_mean;
            self.m2[index] = updated_m2;
        }
        self.count = next_count;
        Ok(())
    }

    /// Normalize `values` in place: `(x - mean) / sqrt(m2/count + epsilon)` per dimension.
    ///
    /// Identity (no-op) while `count == 0` (no statistics established yet). Every value must be
    /// finite. Every arithmetic result is validated before the input slice is mutated, so an error
    /// leaves it unchanged. `values` is zipped against the established `mean`/`m2`, so elements
    /// beyond the established dimensionality (or when `values` is shorter) are simply not visited.
    pub(crate) fn normalize_in_place(&self, values: &mut [f64], epsilon: f64) -> Result<()> {
        validate_epsilon(epsilon)?;
        if let Some(index) = values.iter().position(|value| !value.is_finite()) {
            return Err(GymnasiumError::ValueError(format!(
                "RunningMeanStd value at index {index} must be finite"
            )));
        }
        if self.count == 0 {
            return Ok(());
        }
        let count = self.count as f64;
        // Validate every arithmetic result before mutating the caller's slice. A second pass
        // writes the already-proven transform directly, avoiding a full-size staging allocation
        // while retaining the method's all-or-nothing mutation contract.
        for ((&value, &mean), &m2) in values.iter().zip(self.mean.iter()).zip(self.m2.iter()) {
            let variance = m2 / count;
            if !variance.is_finite() || variance < 0.0 {
                return Err(GymnasiumError::ValueError(
                    "RunningMeanStd variance became invalid while normalizing".to_string(),
                ));
            }
            let variance_with_epsilon = variance + epsilon;
            if !variance_with_epsilon.is_finite() || variance_with_epsilon <= 0.0 {
                return Err(GymnasiumError::ValueError(
                    "RunningMeanStd variance plus epsilon became invalid while normalizing"
                        .to_string(),
                ));
            }
            let centered = value - mean;
            if !centered.is_finite() {
                return Err(GymnasiumError::ValueError(
                    "RunningMeanStd centering overflowed while normalizing".to_string(),
                ));
            }
            let normalized_value = centered / variance_with_epsilon.sqrt();
            if !normalized_value.is_finite() {
                return Err(GymnasiumError::ValueError(
                    "RunningMeanStd normalization became non-finite".to_string(),
                ));
            }
        }

        for ((value, &mean), &m2) in values.iter_mut().zip(self.mean.iter()).zip(self.m2.iter()) {
            let variance = m2 / count;
            let variance_with_epsilon = variance + epsilon;
            *value = (*value - mean) / variance_with_epsilon.sqrt();
        }
        Ok(())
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

    /// Consume the estimator and return its owned statistics buffers.
    pub(crate) fn into_parts(self) -> (Vec<f64>, Vec<f64>, u64) {
        (self.mean, self.m2, self.count)
    }

    /// Install a validated dim-1 state without constructing replacement vectors on every update.
    ///
    /// The reward wrappers run their complete arithmetic validation before calling this method;
    /// the only allocation is the first transition that establishes the scalar dimension.
    pub(crate) fn commit_scalar(&mut self, mean: f64, m2: f64, count: u64) {
        if self.mean.is_empty() {
            self.mean.push(mean);
            self.m2.push(m2);
        } else {
            debug_assert_eq!(self.mean.len(), 1);
            debug_assert_eq!(self.m2.len(), 1);
            self.mean[0] = mean;
            self.m2[0] = m2;
        }
        self.count = count;
    }

    /// Rebuilds an estimator from parts that a validated estimator produced.
    ///
    /// This skips the checks in [`RunningMeanStd::from_parts`]. Callers must own the
    /// parts and must only ever have written them from an already validated
    /// estimator, so re-checking them each step would prove a property the caller
    /// already established. Use [`RunningMeanStd::from_parts`] for any externally
    /// supplied state.
    pub(crate) fn from_validated_parts(mean: Vec<f64>, m2: Vec<f64>, count: u64) -> Self {
        debug_assert_eq!(mean.len(), m2.len(), "validated parts must agree in length");
        Self { mean, m2, count }
    }

    /// Validated resurrection of previously snapshotted parts (e.g. from a wrapper's
    /// checkpointed state). Returns [`GymnasiumError::ValueError`] when the vectors disagree in
    /// length, contain non-finite or negative `m2` values, or describe a non-zero state with no
    /// samples. The input vectors are validated before the estimator is constructed.
    pub(crate) fn from_parts(mean: Vec<f64>, m2: Vec<f64>, count: u64) -> Result<Self> {
        if mean.len() != m2.len() {
            return Err(GymnasiumError::ValueError(format!(
                "RunningMeanStd is internally inconsistent: mean has {} element(s) but m2 has {}",
                mean.len(),
                m2.len()
            )));
        }

        if let Some(index) = mean.iter().position(|value| !value.is_finite()) {
            return Err(GymnasiumError::ValueError(format!(
                "RunningMeanStd mean at index {index} must be finite"
            )));
        }
        if let Some(index) = m2
            .iter()
            .position(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(GymnasiumError::ValueError(format!(
                "RunningMeanStd m2 at index {index} must be finite and non-negative"
            )));
        }
        if count == 0
            && mean
                .iter()
                .zip(m2.iter())
                .any(|(&mean, &m2)| mean != 0.0 || m2 != 0.0)
        {
            return Err(GymnasiumError::ValueError(
                "RunningMeanStd count is zero but mean/m2 are non-zero".to_string(),
            ));
        }
        if count > 0 && mean.is_empty() {
            return Err(GymnasiumError::ValueError(
                "RunningMeanStd count is non-zero but no dimensions are established".to_string(),
            ));
        }
        Ok(Self { mean, m2, count })
    }
}

/// Compute one Welford dimension without allocating or mutating an estimator.
///
/// Callers that need to preserve all-or-nothing state can run this pure helper for every input
/// first, then repeat it while committing the already-proven values. The scalar reward wrappers
/// also use it to avoid manufacturing a one-element `RunningMeanStd` for every reward.
pub(crate) fn checked_welford_update(
    mean: f64,
    m2: f64,
    next_count: u64,
    x: f64,
    index: usize,
) -> Result<(f64, f64)> {
    let count = next_count as f64;
    let delta = x - mean;
    if !delta.is_finite() {
        return Err(GymnasiumError::ValueError(format!(
            "RunningMeanStd mean update overflow at index {index}"
        )));
    }
    let updated_mean = mean + delta / count;
    if !updated_mean.is_finite() {
        return Err(GymnasiumError::ValueError(format!(
            "RunningMeanStd mean became non-finite at index {index}"
        )));
    }
    let delta2 = x - updated_mean;
    if !delta2.is_finite() {
        return Err(GymnasiumError::ValueError(format!(
            "RunningMeanStd variance update overflow at index {index}"
        )));
    }
    let increment = delta * delta2;
    if !increment.is_finite() || increment < 0.0 {
        return Err(GymnasiumError::ValueError(format!(
            "RunningMeanStd variance update became invalid at index {index}"
        )));
    }
    let updated_m2 = m2 + increment;
    if !updated_m2.is_finite() || updated_m2 < 0.0 {
        return Err(GymnasiumError::ValueError(format!(
            "RunningMeanStd m2 became invalid at index {index}"
        )));
    }
    Ok((updated_mean, updated_m2))
}

/// Advance a sample count without allowing it to wrap.
pub(crate) fn checked_next_count(count: u64) -> Result<u64> {
    count.checked_add(1).ok_or_else(|| {
        GymnasiumError::ValueError(
            "RunningMeanStd sample count overflow: cannot accept another sample".to_string(),
        )
    })
}

/// Scale a finite scalar by a validated dim-1 running variance without allocating.
pub(crate) fn checked_scale_value(value: f64, m2: f64, count: u64, epsilon: f64) -> Result<f64> {
    validate_epsilon(epsilon)?;
    if !value.is_finite() {
        return Err(GymnasiumError::ValueError(
            "RunningMeanStd value to scale must be finite".to_string(),
        ));
    }
    if count == 0 {
        return Ok(value);
    }
    let variance = m2 / count as f64;
    if !variance.is_finite() || variance < 0.0 {
        return Err(GymnasiumError::ValueError(
            "RunningMeanStd variance became invalid while scaling".to_string(),
        ));
    }
    let variance_with_epsilon = variance + epsilon;
    if !variance_with_epsilon.is_finite() || variance_with_epsilon <= 0.0 {
        return Err(GymnasiumError::ValueError(
            "RunningMeanStd variance plus epsilon became invalid while scaling".to_string(),
        ));
    }
    let normalized = value / variance_with_epsilon.sqrt();
    if !normalized.is_finite() {
        return Err(GymnasiumError::ValueError(
            "RunningMeanStd scaling became non-finite".to_string(),
        ));
    }
    Ok(normalized)
}

/// Validate the numerical-stability epsilon used by all normalizers.
pub(crate) fn validate_epsilon(epsilon: f64) -> Result<()> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(GymnasiumError::ValueError(format!(
            "normalizer epsilon must be finite and greater than zero, got {epsilon}"
        )));
    }
    Ok(())
}

/// Validate a reward discount factor before it can participate in state updates.
///
/// A discount factor is only meaningful within `[0, 1)`: `gamma >= 1` makes the running
/// discounted return diverge instead of discounting, and a negative gamma alternates its
/// sign. Non-finite values are covered by the same interval check plus an explicit NaN
/// rejection.
pub(crate) fn validate_gamma(gamma: f64) -> Result<()> {
    if !gamma.is_finite() || !(0.0..1.0).contains(&gamma) {
        return Err(GymnasiumError::ValueError(format!(
            "normalizer gamma must be within [0, 1), got {gamma}"
        )));
    }
    Ok(())
}

/// Compute one discounted return without allowing floating-point overflow to enter wrapper
/// state.
pub(crate) fn checked_discounted_return(previous: f64, gamma: f64, reward: f64) -> Result<f64> {
    if !previous.is_finite() || !gamma.is_finite() || !reward.is_finite() {
        return Err(GymnasiumError::ValueError(
            "discounted-return inputs must be finite".to_string(),
        ));
    }
    let discounted_return = previous * gamma + reward;
    if !discounted_return.is_finite() {
        return Err(GymnasiumError::ValueError(
            "discounted return became non-finite".to_string(),
        ));
    }
    Ok(discounted_return)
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
    fn update_rejects_non_finite_samples_without_mutation() {
        let mut estimator = RunningMeanStd::new();
        estimator.update(&[1.0]).expect("normal sample");
        estimator.update(&[2.0]).expect("normal sample");
        let before = estimator.clone();

        let err = estimator
            .update(&[f64::NAN])
            .expect_err("a NaN sample must be rejected");
        assert!(matches!(err, GymnasiumError::ValueError(_)));
        assert_eq!(
            estimator, before,
            "a rejected non-finite sample must leave statistics unchanged"
        );

        let err = estimator
            .update(&[f64::INFINITY])
            .expect_err("an infinite sample must be rejected");
        assert!(matches!(err, GymnasiumError::ValueError(_)));
        assert_eq!(estimator, before);
    }

    #[test]
    fn normalize_in_place_rejects_non_finite_values_without_mutation() {
        let mut estimator = RunningMeanStd::new();
        estimator.update(&[1.0, 2.0]).expect("update must succeed");
        estimator.update(&[3.0, 4.0]).expect("update must succeed");

        let mut values = [f64::NAN, 4.0];
        let before = values;
        let err = estimator
            .normalize_in_place(&mut values, 1e-8)
            .expect_err("a non-finite value must be rejected");

        assert!(matches!(err, GymnasiumError::ValueError(_)));
        assert!(values[0].is_nan(), "the rejected NaN must remain unchanged");
        assert_eq!(values[1], before[1], "other values must remain unchanged");
    }

    #[test]
    fn normalize_in_place_validates_later_arithmetic_before_mutation() {
        let estimator = RunningMeanStd {
            mean: vec![0.0, 0.0],
            m2: vec![0.0, f64::INFINITY],
            count: 1,
        };
        let mut values = [1.0, 2.0];
        let before = values;

        let error = estimator
            .normalize_in_place(&mut values, 1e-8)
            .expect_err("a non-finite later variance must be rejected");

        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert_eq!(values, before, "no value may change before all checks pass");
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
    fn from_parts_rejects_invalid_statistics() {
        for (mean, m2, count) in [
            (vec![f64::NAN], vec![0.0], 1),
            (vec![0.0], vec![f64::INFINITY], 1),
            (vec![0.0], vec![-1.0], 1),
            (vec![1.0], vec![0.0], 0),
            (vec![], vec![], 1),
        ] {
            let err = RunningMeanStd::from_parts(mean, m2, count)
                .expect_err("invalid restored statistics must be rejected");
            assert!(matches!(err, GymnasiumError::ValueError(_)));
        }
    }

    #[test]
    fn update_rejects_count_overflow_without_mutation() {
        let mut estimator = RunningMeanStd::from_parts(vec![1.0], vec![0.0], u64::MAX)
            .expect("finite max-count state must be representable");
        let before = estimator.clone();

        let err = estimator
            .update(&[2.0])
            .expect_err("the count must not wrap around");

        assert!(matches!(err, GymnasiumError::ValueError(_)));
        assert_eq!(estimator, before);
    }

    #[test]
    fn normalize_in_place_is_identity_while_count_is_zero() {
        let estimator = RunningMeanStd::new();
        let mut values = [1.0, -2.0, 3.0];

        estimator
            .normalize_in_place(&mut values, 1e-8)
            .expect("finite values are an identity while count is zero");

        assert_eq!(values[0], 1.0, "no statistics established yet: identity");
        assert_eq!(values[1], -2.0, "no statistics established yet: identity");
        assert_eq!(values[2], 3.0, "no statistics established yet: identity");
    }
}
