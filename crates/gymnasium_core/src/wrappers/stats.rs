//! Shared normalization statistics for the scalar and vector normalizers.
//!
//! The scalar [`super::normalize::NormalizeObservation`] /
//! [`super::normalize_reward::NormalizeReward`] wrappers and their vector counterparts must apply
//! bit-identical arithmetic, validation order and error text, so every piece they share lives
//! here: the per-dimension Welford estimator [`RunningMeanStd`] with its staging double buffer
//! [`StagedEstimator`], the dtype widening/narrowing and frozen transform of the observation
//! normalizers, and the discounted-return scaler [`ReturnScaler`] of the reward normalizers. Each
//! scalar/vector pair drives this arithmetic through one shared normalizer
//! ([`super::normalize_shared`], [`super::normalize_reward_shared`]) that owns its configuration,
//! update mode, state validation and per-row transform, so the wrappers keep only their public
//! API, state types and lane selection.

use std::mem;

use num_traits::Float;

use crate::{GymnasiumError, Result};

/// Per-dimension Welford running mean/variance.
///
/// Dimensions are sized lazily from the first non-empty sample passed to [`RunningMeanStd::update`]
/// (mirroring the scalar wrappers' lazy-dim-sizing behavior on their very first observation).
/// Once sized, a later `update` call with a differently-shaped sample is rejected with
/// [`GymnasiumError::ValueError`] rather than silently discarding the accumulated statistics.
/// Every sample value must be finite. Validation happens before any dimension, count, or sample
/// output is changed, so a rejected sample leaves the estimator unchanged.
#[derive(Debug, Default, PartialEq)]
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
    #[must_use]
    #[cfg(test)]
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
    #[must_use]
    pub(crate) fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Per-dimension Welford `m2` (sum of squared differences from the running mean).
    #[must_use]
    pub(crate) fn m2(&self) -> &[f64] {
        &self.m2
    }

    /// Number of samples folded into the running statistics so far.
    #[must_use]
    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    /// Validate the frozen transform of one row without writing it.
    ///
    /// The frozen transform is `(x - mean) / sqrt(m2/count + epsilon)` per dimension with the
    /// current statistics, computed in f64 and narrowed back to the row dtype. NaN values pass
    /// through untouched, and narrowed results are not checked for finiteness (`±inf` stays
    /// `±inf`), unlike the updating path. `denominators` selects when `sqrt(m2/count + epsilon)`
    /// is proven. Callers establish `count > 0` and a row no longer than the statistics first.
    pub(crate) fn check_frozen<T: Float>(
        &self,
        row: &[T],
        epsilon: f64,
        denominators: FrozenDenominators,
        site: ErrorSite,
    ) -> Result<()> {
        for (index, value) in row.iter().enumerate() {
            if value.is_nan() {
                continue;
            }
            let widened = value.to_f64().ok_or_else(|| site.not_widenable(index))?;
            let denominator = self.frozen_denominator(index, epsilon);
            if denominators == FrozenDenominators::PerElement && !is_valid_denominator(denominator)
            {
                return Err(site.invalid_denominator());
            }
            num_traits::cast::<f64, T>((widened - self.mean[index]) / denominator)
                .ok_or_else(|| site.not_representable(index))?;
        }
        Ok(())
    }

    /// Prove every dimension's frozen denominator before any element is visited.
    ///
    /// This is the [`FrozenDenominators::Upfront`] policy: a degenerate dimension fails the whole
    /// call even when every value in that dimension is NaN or no row is selected.
    pub(crate) fn check_frozen_denominators(&self, epsilon: f64, site: ErrorSite) -> Result<()> {
        if (0..self.m2.len())
            .any(|index| !is_valid_denominator(self.frozen_denominator(index, epsilon)))
        {
            return Err(site.invalid_denominator());
        }
        Ok(())
    }

    /// Rewrite one row with the frozen transform proven by [`RunningMeanStd::check_frozen`].
    ///
    /// NaN values keep their original bits rather than round-tripping through f64.
    pub(crate) fn write_frozen<T: Float>(&self, row: &mut [T], epsilon: f64) {
        for (index, value) in row.iter_mut().enumerate() {
            if value.is_nan() {
                continue;
            }
            let widened = value
                .to_f64()
                .expect("sample conversion was validated in the preceding pass");
            *value = num_traits::cast::<f64, T>(self.frozen_value(index, widened, epsilon))
                .expect("normalized value cast was validated in the preceding pass");
        }
    }

    /// The frozen transform of one widened value: `(x - mean) / sqrt(m2/count + epsilon)`.
    #[must_use]
    pub(crate) fn frozen_value(&self, index: usize, x: f64, epsilon: f64) -> f64 {
        (x - self.mean[index]) / self.frozen_denominator(index, epsilon)
    }

    fn frozen_denominator(&self, index: usize, epsilon: f64) -> f64 {
        (self.m2[index] / self.count as f64 + epsilon).sqrt()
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
/// first, then repeat it while committing the already-proven values. [`ReturnScaler`] also uses
/// it to avoid manufacturing a one-element `RunningMeanStd` for every reward.
fn checked_welford_update(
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
fn checked_next_count(count: u64) -> Result<u64> {
    count.checked_add(1).ok_or_else(|| {
        GymnasiumError::ValueError(
            "RunningMeanStd sample count overflow: cannot accept another sample".to_string(),
        )
    })
}

/// Scale a finite scalar by a validated dim-1 running variance without allocating.
fn checked_scale_value(value: f64, m2: f64, count: u64, epsilon: f64) -> Result<f64> {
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
fn checked_discounted_return(previous: f64, gamma: f64, reward: f64) -> Result<f64> {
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

/// A live [`RunningMeanStd`] plus a spare whose buffers the next staged update reuses.
///
/// The observation normalizers stage each update on a copy of the live statistics and install it
/// only once the normalized values have reached the backend, so an export/import error cannot
/// advance state without changing the observation. Installing moves the outgoing statistics into
/// the spare, so steady-state staging refills existing buffers instead of allocating.
#[derive(Debug, Default)]
pub(crate) struct StagedEstimator {
    live: RunningMeanStd,
    spare: RunningMeanStd,
}

impl StagedEstimator {
    /// Create empty live and spare estimators.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// The installed statistics.
    #[must_use]
    pub(crate) fn live(&self) -> &RunningMeanStd {
        &self.live
    }

    /// Copy the live statistics into the spare buffers and hand them out for an update.
    ///
    /// The live statistics are only ever written from an already validated estimator, so the
    /// copy is not re-proven. Dropping the staged estimator (an error) only costs the spare.
    pub(crate) fn stage(&mut self) -> RunningMeanStd {
        let mut staged = mem::take(&mut self.spare);
        staged.clone_from(&self.live);
        staged
    }

    /// Install validated statistics (staged or restored), keeping the outgoing ones as the spare.
    pub(crate) fn install(&mut self, staged: RunningMeanStd) {
        self.spare = mem::replace(&mut self.live, staged);
    }
}

/// When the frozen observation transform proves `sqrt(m2/count + epsilon)`.
///
/// The scalar and vector observation normalizers historically differ here, and both behaviours
/// are part of their error contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FrozenDenominators {
    /// Checked as each element is visited, after its conversion; NaN elements skip the check.
    /// Used by the scalar normalizer.
    PerElement,
    /// Already proven for every dimension by [`RunningMeanStd::check_frozen_denominators`], before
    /// any element is visited. Used by the vector normalizer.
    Upfront,
}

fn is_valid_denominator(denominator: f64) -> bool {
    denominator.is_finite() && denominator > 0.0
}

/// Names the observation normalizer and locates an element in its error messages.
///
/// The scalar normalizer and the vector normalizer's widening pass locate an element by its flat
/// index (`index 3`); the vector normalizer's per-row passes add the worker row
/// (`row 1, index 0`, the index within the row).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ErrorSite {
    wrapper: &'static str,
    row: Option<usize>,
}

impl ErrorSite {
    /// Locate elements by their flat index.
    pub(crate) const fn flat(wrapper: &'static str) -> Self {
        Self { wrapper, row: None }
    }

    /// Locate elements by worker row and in-row index.
    pub(crate) const fn row(wrapper: &'static str, row: usize) -> Self {
        Self {
            wrapper,
            row: Some(row),
        }
    }

    fn locate(self, index: usize) -> String {
        match self.row {
            None => format!("index {index}"),
            Some(row) => format!("row {row}, index {index}"),
        }
    }

    fn non_finite_sample(self, index: usize) -> GymnasiumError {
        GymnasiumError::ValueError(format!(
            "{} sample value at {} must be finite",
            self.wrapper,
            self.locate(index)
        ))
    }

    fn not_widenable(self, index: usize) -> GymnasiumError {
        GymnasiumError::TypeError(format!(
            "{} sample value at {} cannot be converted to f64",
            self.wrapper,
            self.locate(index)
        ))
    }

    fn not_representable(self, index: usize) -> GymnasiumError {
        GymnasiumError::TypeError(format!(
            "{} normalized value at {} cannot be represented by the observation dtype",
            self.wrapper,
            self.locate(index)
        ))
    }

    fn non_finite_normalized(self, index: usize) -> GymnasiumError {
        GymnasiumError::ValueError(format!(
            "{} normalized value at {} became non-finite",
            self.wrapper,
            self.locate(index)
        ))
    }

    fn invalid_denominator(self) -> GymnasiumError {
        GymnasiumError::ValueError(format!(
            "{} frozen statistics produced a non-finite or non-positive denominator",
            self.wrapper
        ))
    }
}

/// Widen finite observation values into the reused `widened` buffer.
///
/// Each value is rejected when non-finite, unconvertible, or non-finite after conversion, in
/// that order, before the statistics or the observation change.
pub(crate) fn widen_finite<T: Float>(
    values: &[T],
    widened: &mut Vec<f64>,
    site: ErrorSite,
) -> Result<()> {
    widened.clear();
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(site.non_finite_sample(index));
        }
        let converted = value.to_f64().ok_or_else(|| site.not_widenable(index))?;
        if !converted.is_finite() {
            return Err(site.non_finite_sample(index));
        }
        widened.push(converted);
    }
    Ok(())
}

/// Prove that every normalized value narrows to a finite `T`, without writing anything.
///
/// Paired with [`write_narrowed`]: repeating the same deterministic cast in the write pass avoids
/// a full-size converted-values allocation while keeping mutation all-or-nothing.
pub(crate) fn check_narrow<T: Float>(normalized: &[f64], site: ErrorSite) -> Result<()> {
    for (index, normalized) in normalized.iter().enumerate() {
        let converted =
            num_traits::cast::<f64, T>(*normalized).ok_or_else(|| site.not_representable(index))?;
        if !converted.is_finite() {
            return Err(site.non_finite_normalized(index));
        }
    }
    Ok(())
}

/// Write normalized values proven by [`check_narrow`] back into `values`.
pub(crate) fn write_narrowed<T: Float>(normalized: &[f64], values: &mut [T]) {
    for (value, normalized) in values.iter_mut().zip(normalized) {
        *value = num_traits::cast::<f64, T>(*normalized)
            .expect("normalized value cast was validated in the preceding pass");
    }
}

/// The dim-1 Welford estimator of the discounted return that scales rewards.
///
/// Both reward normalizers fold each real transition's discounted return
/// `previous * gamma + reward` into one mean/variance and rescale the reward itself (not the
/// return, and without centering) by `sqrt(m2/count + epsilon)`, so this does not go through
/// [`RunningMeanStd::normalize_in_place`]. Native scalar fields avoid a one-element
/// `RunningMeanStd` per reward. [`ReturnScaler::step`] is pure, so callers prove a whole step or
/// batch before committing its result.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ReturnScaler {
    mean: f64,
    m2: f64,
    count: u64,
}

/// One proven reward step: the statistics and discounted return to commit, and the scaled reward.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReturnStep {
    pub(crate) scaler: ReturnScaler,
    pub(crate) discounted_return: f64,
    pub(crate) normalized: f64,
}

impl ReturnScaler {
    /// Running mean of the discounted return.
    #[must_use]
    pub(crate) fn mean(&self) -> f64 {
        self.mean
    }

    /// Welford `m2` of the discounted return.
    #[must_use]
    pub(crate) fn m2(&self) -> f64 {
        self.m2
    }

    /// Number of discounted returns folded in so far.
    #[must_use]
    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    /// Compute one finite reward's step without mutating anything.
    ///
    /// While updating, the discounted return advances and is folded into the statistics before
    /// the reward is scaled, so the scale includes the reward's own return. While frozen,
    /// `previous_return` and the statistics carry over unchanged and only the scale applies.
    pub(crate) fn step(
        self,
        previous_return: f64,
        reward: f64,
        gamma: f64,
        epsilon: f64,
        update_running_mean: bool,
    ) -> Result<ReturnStep> {
        let (scaler, discounted_return) = if update_running_mean {
            let discounted_return = checked_discounted_return(previous_return, gamma, reward)?;
            let count = checked_next_count(self.count)?;
            let (mean, m2) =
                checked_welford_update(self.mean, self.m2, count, discounted_return, 0)?;
            (Self { mean, m2, count }, discounted_return)
        } else {
            (self, previous_return)
        };
        let normalized = checked_scale_value(reward, scaler.m2, scaler.count, epsilon)?;
        Ok(ReturnStep {
            scaler,
            discounted_return,
            normalized,
        })
    }

    /// Validate restored state before the caller installs any of it.
    ///
    /// Every discounted return must be finite and a zero count must come with zero returns; the
    /// statistics then pass [`RunningMeanStd::from_parts`]'s checks as a dim-1 estimator.
    pub(crate) fn validate_state(
        discounted_returns: &[f64],
        mean: f64,
        m2: f64,
        count: u64,
        site: RewardSite,
    ) -> Result<Self> {
        if let Some(index) = discounted_returns
            .iter()
            .position(|value| !value.is_finite())
        {
            return Err(GymnasiumError::ValueError(format!(
                "{} discounted return{} must be finite",
                site.wrapper(),
                site.locate(index)
            )));
        }
        if count == 0 && discounted_returns.iter().any(|value| *value != 0.0) {
            let article = match site {
                RewardSite::Scalar(_) => "",
                RewardSite::Lanes(_) => "a ",
            };
            return Err(GymnasiumError::ValueError(format!(
                "{} count is zero but {article}discounted return is non-zero",
                site.wrapper()
            )));
        }
        let estimator = RunningMeanStd::from_parts(vec![mean], vec![m2], count)?;
        Ok(Self {
            mean: estimator.mean[0],
            m2: estimator.m2[0],
            count: estimator.count,
        })
    }
}

/// Names the reward normalizer, and for the vector one the lane, in its error messages.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RewardSite {
    /// A single reward stream: messages carry no location.
    Scalar(&'static str),
    /// Per-lane rewards: messages carry ` at index {lane}`.
    Lanes(&'static str),
}

impl RewardSite {
    fn wrapper(self) -> &'static str {
        match self {
            Self::Scalar(wrapper) | Self::Lanes(wrapper) => wrapper,
        }
    }

    fn locate(self, index: usize) -> String {
        match self {
            Self::Scalar(_) => String::new(),
            Self::Lanes(_) => format!(" at index {index}"),
        }
    }
}

/// Widen a reward to f64, rejecting it when non-finite, unconvertible, or non-finite after
/// conversion, in that order. `index` is the lane and is ignored by [`RewardSite::Scalar`].
pub(crate) fn checked_reward_to_f64<R: Float>(
    reward: R,
    index: usize,
    site: RewardSite,
) -> Result<f64> {
    let non_finite = || {
        GymnasiumError::ValueError(format!(
            "{} reward{} must be finite",
            site.wrapper(),
            site.locate(index)
        ))
    };
    if !reward.is_finite() {
        return Err(non_finite());
    }
    let converted = reward.to_f64().ok_or_else(|| {
        GymnasiumError::TypeError(format!(
            "{} reward{} cannot be converted to f64",
            site.wrapper(),
            site.locate(index)
        ))
    })?;
    if !converted.is_finite() {
        return Err(non_finite());
    }
    Ok(converted)
}

/// Narrow a scaled reward back to the reward dtype, rejecting unrepresentable or non-finite
/// results. `index` is the lane and is ignored by [`RewardSite::Scalar`].
pub(crate) fn checked_reward_from_f64<R: Float>(
    normalized: f64,
    index: usize,
    site: RewardSite,
) -> Result<R> {
    let converted = num_traits::cast::<f64, R>(normalized).ok_or_else(|| {
        GymnasiumError::TypeError(format!(
            "{} normalized value{} cannot be represented by the reward dtype",
            site.wrapper(),
            site.locate(index)
        ))
    })?;
    if !converted.is_finite() {
        return Err(GymnasiumError::ValueError(format!(
            "{} normalized reward{} became non-finite",
            site.wrapper(),
            site.locate(index)
        )));
    }
    Ok(converted)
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

    fn message(error: GymnasiumError) -> String {
        match error {
            GymnasiumError::ValueError(message) => format!("ValueError: {message}"),
            GymnasiumError::TypeError(message) => format!("TypeError: {message}"),
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn observation_error_sites_keep_each_wrappers_exact_text() {
        let mut widened = Vec::new();
        let error = widen_finite(
            &[1.0_f32, f32::NAN],
            &mut widened,
            ErrorSite::flat("NormalizeObservation"),
        )
        .expect_err("NaN must be rejected");
        assert_eq!(
            message(error),
            "ValueError: NormalizeObservation sample value at index 1 must be finite"
        );

        let error = check_narrow::<f32>(
            &[0.5, 1e300],
            ErrorSite::row("VectorNormalizeObservation", 2),
        )
        .expect_err("an f32 overflow must be rejected");
        assert_eq!(
            message(error),
            "ValueError: VectorNormalizeObservation normalized value at row 2, index 1 became \
             non-finite"
        );

        let stats = RunningMeanStd {
            mean: vec![0.0],
            m2: vec![0.0],
            count: 1,
        };
        let error = stats
            .check_frozen_denominators(-1.0, ErrorSite::flat("VectorNormalizeObservation"))
            .expect_err("a non-positive denominator must be rejected");
        assert_eq!(
            message(error),
            "ValueError: VectorNormalizeObservation frozen statistics produced a non-finite or \
             non-positive denominator"
        );
    }

    #[test]
    fn frozen_denominator_policies_differ_only_in_when_they_check() {
        let stats = RunningMeanStd {
            mean: vec![1.0, 0.0],
            m2: vec![4.0, f64::INFINITY],
            count: 2,
        };
        let site = ErrorSite::flat("NormalizeObservation");

        // Per element, the degenerate second denominator is never checked for a NaN value.
        let mut row = [3.0_f32, f32::NAN];
        stats
            .check_frozen(&row, 1e-8, FrozenDenominators::PerElement, site)
            .expect("NaN skips its denominator check");
        stats.write_frozen(&mut row, 1e-8);
        assert_eq!(row[0], ((3.0 - 1.0) / (4.0_f64 / 2.0 + 1e-8).sqrt()) as f32);
        assert!(row[1].is_nan());

        // A finite value reaches it and fails; upfront, the dimension fails regardless.
        let error = stats
            .check_frozen(&[3.0_f32, 1.0], 1e-8, FrozenDenominators::PerElement, site)
            .expect_err("the degenerate denominator must be rejected");
        assert_eq!(
            message(error),
            "ValueError: NormalizeObservation frozen statistics produced a non-finite or \
             non-positive denominator"
        );
        assert!(stats.check_frozen_denominators(1e-8, site).is_err());
        stats
            .check_frozen(&[3.0_f32, 1.0], 1e-8, FrozenDenominators::Upfront, site)
            .expect("the upfront policy leaves denominators to the caller");
    }

    #[test]
    fn staged_estimator_installs_only_what_it_is_given() {
        let mut estimator = StagedEstimator::new();
        let mut staged = estimator.stage();
        staged.update(&[1.0, 2.0]).expect("first sample");
        assert_eq!(estimator.live().count(), 0, "staging leaves live untouched");
        estimator.install(staged);
        assert_eq!(estimator.live().mean(), &[1.0, 2.0]);

        let mut dropped = estimator.stage();
        dropped.update(&[3.0, 4.0]).expect("second sample");
        drop(dropped);
        assert_eq!(
            estimator.live().count(),
            1,
            "a dropped stage changes nothing"
        );
        assert_eq!(estimator.stage(), estimator.live().clone());
    }

    #[test]
    fn return_scaler_step_matches_the_inline_arithmetic() {
        let scaler = ReturnScaler {
            mean: 0.5,
            m2: 2.0,
            count: 3,
        };
        let step = scaler.step(1.5, 2.0, 0.9, 1e-8, true).expect("finite step");
        let discounted_return = 1.5 * 0.9 + 2.0;
        let (mean, m2) =
            checked_welford_update(0.5, 2.0, 4, discounted_return, 0).expect("finite update");
        assert_eq!(step.discounted_return, discounted_return);
        assert_eq!(step.scaler, ReturnScaler { mean, m2, count: 4 });
        assert_eq!(step.normalized, 2.0 / (m2 / 4.0 + 1e-8).sqrt());

        let frozen = scaler
            .step(1.5, 2.0, 0.9, 1e-8, false)
            .expect("finite frozen step");
        assert_eq!(frozen.scaler, scaler);
        assert_eq!(frozen.discounted_return, 1.5);
        assert_eq!(frozen.normalized, 2.0 / (2.0_f64 / 3.0 + 1e-8).sqrt());
    }

    #[test]
    fn reward_sites_keep_each_wrappers_exact_text() {
        let scalar = RewardSite::Scalar("NormalizeReward");
        let lanes = RewardSite::Lanes("VectorNormalizeReward");

        let error = checked_reward_to_f64(f32::INFINITY, 0, scalar).expect_err("non-finite");
        assert_eq!(
            message(error),
            "ValueError: NormalizeReward reward must be finite"
        );
        let error = checked_reward_to_f64(f32::NAN, 3, lanes).expect_err("non-finite");
        assert_eq!(
            message(error),
            "ValueError: VectorNormalizeReward reward at index 3 must be finite"
        );
        let error = checked_reward_from_f64::<f32>(1e300, 0, scalar).expect_err("overflow");
        assert_eq!(
            message(error),
            "ValueError: NormalizeReward normalized reward became non-finite"
        );
        let error = checked_reward_from_f64::<f32>(1e300, 1, lanes).expect_err("overflow");
        assert_eq!(
            message(error),
            "ValueError: VectorNormalizeReward normalized reward at index 1 became non-finite"
        );

        let error = ReturnScaler::validate_state(&[f64::NAN], 0.0, 0.0, 1, scalar)
            .expect_err("non-finite return");
        assert_eq!(
            message(error),
            "ValueError: NormalizeReward discounted return must be finite"
        );
        let error = ReturnScaler::validate_state(&[0.0, f64::NAN], 0.0, 0.0, 1, lanes)
            .expect_err("non-finite return");
        assert_eq!(
            message(error),
            "ValueError: VectorNormalizeReward discounted return at index 1 must be finite"
        );
        let error = ReturnScaler::validate_state(&[1.0], 0.0, 0.0, 0, scalar)
            .expect_err("zero-count return");
        assert_eq!(
            message(error),
            "ValueError: NormalizeReward count is zero but discounted return is non-zero"
        );
        let error = ReturnScaler::validate_state(&[0.0, 1.0], 0.0, 0.0, 0, lanes)
            .expect_err("zero-count return");
        assert_eq!(
            message(error),
            "ValueError: VectorNormalizeReward count is zero but a discounted return is non-zero"
        );
        let error =
            ReturnScaler::validate_state(&[], 0.0, -1.0, 1, lanes).expect_err("negative m2");
        assert_eq!(
            message(error),
            "ValueError: RunningMeanStd m2 at index 0 must be finite and non-negative"
        );
    }
}
