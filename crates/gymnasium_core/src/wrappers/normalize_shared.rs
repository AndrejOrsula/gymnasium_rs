//! The observation normalizer shared by the scalar
//! [`NormalizeObservation`](super::normalize::NormalizeObservation) and the vector
//! [`VectorNormalizeObservation`](super::vector_normalize::VectorNormalizeObservation).
//!
//! Both wrappers are one normalizer over different row layouts: a scalar observation is a single
//! row, a vector batch is `num_envs` worker rows. [`ObservationNormalizer`] therefore owns
//! everything they share: configuration, update mode, the staged statistics and their state
//! contract, width checks, the per-row updating and frozen transforms, and the borrowed-view /
//! owned-fallback round-trip. Each wrapper keeps only its public API and, for the vector one, the
//! choice of rows a hook touches ([`Pass`]). The few places where the two error contracts
//! historically differ are named once, by [`Layout`].

use std::borrow::Cow;

use num_traits::Float;

use crate::backend::{DType, TensorLike};
use crate::space::Space;
use crate::wrappers::normalize::NormalizeObservationState;
use crate::wrappers::stats;
use crate::wrappers::stats::{ErrorSite, FrozenDenominators, RunningMeanStd, StagedEstimator};
use crate::{GymnasiumError, Result};

/// Which wrapper a normalizer serves. It names the wrapper in errors and fixes the error contract
/// each wrapper has always had.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Layout {
    /// `NormalizeObservation`: the whole observation is one row and every element is located by
    /// its flat index. Frozen denominators are checked as each element is visited, a frozen or
    /// empty observation must match the established width, and an updating observation of the
    /// wrong width is left to the estimator's own dimensionality error. The owned fallback
    /// re-imports every non-empty observation, even an unchanged one.
    Scalar,
    /// `VectorNormalizeObservation`: `num_envs` worker rows of equal length. Widening locates an
    /// element by its flat index, narrowing by worker row and in-row index. Frozen denominators
    /// are proven for every dimension before any row is visited, and the owned fallback
    /// re-imports a batch only when a row was rewritten.
    Vector,
}

impl Layout {
    const fn wrapper(self) -> &'static str {
        match self {
            Self::Scalar => "NormalizeObservation",
            Self::Vector => "VectorNormalizeObservation",
        }
    }
}

/// Which rows of a call are normalized, and which of them advance the statistics.
#[derive(Debug, Clone, Copy)]
pub(super) enum Pass<'mask> {
    /// Primary observations: the selected rows (every row when `None`) update the shared
    /// estimator, then every row is normalized with the resulting statistics.
    Primary(Option<&'mask [bool]>),
    /// Final observations: transform-only. Only rows selected by the mask are normalized, with
    /// the current statistics, and no row advances the estimator.
    FinalOnly(&'mask [bool]),
}

impl Pass<'_> {
    fn selects(self, row: usize) -> bool {
        match self {
            Self::Primary(_) => true,
            Self::FinalOnly(mask) => mask.get(row).copied().unwrap_or(false),
        }
    }

    fn selects_any(self, num_rows: usize) -> bool {
        (0..num_rows).any(|row| self.selects(row))
    }
}

/// What one transform did to a host slice.
struct Outcome {
    /// Whether an owned fallback must be re-imported into the tensor.
    reimport: bool,
    /// Updated statistics, installed once the values have reached the tensor.
    staged: Option<RunningMeanStd>,
}

impl Outcome {
    const UNCHANGED: Self = Self {
        reimport: false,
        staged: None,
    };
}

/// Configuration, statistics and transforms of one observation normalizer.
#[derive(Debug)]
pub(super) struct ObservationNormalizer {
    layout: Layout,
    stats: StagedEstimator,
    epsilon: f64,
    update_running_mean: bool,
    /// Reused scratch, never part of the state: the widened values.
    widened: Vec<f64>,
}

impl ObservationNormalizer {
    /// An updating normalizer with empty statistics and the default epsilon (`1e-8`).
    pub(super) fn new(layout: Layout) -> Self {
        Self {
            layout,
            stats: StagedEstimator::new(),
            epsilon: 1e-8,
            update_running_mean: true,
            widened: Vec::new(),
        }
    }

    /// Store `epsilon` unvalidated; the next fallible operation rejects an invalid value.
    pub(super) fn set_epsilon(&mut self, epsilon: f64) {
        self.epsilon = epsilon;
    }

    /// Store `epsilon` after validating it.
    pub(super) fn try_set_epsilon(&mut self, epsilon: f64) -> Result<()> {
        stats::validate_epsilon(epsilon)?;
        self.epsilon = epsilon;
        Ok(())
    }

    pub(super) fn validate_configuration(&self) -> Result<()> {
        stats::validate_epsilon(self.epsilon)
    }

    pub(super) fn count(&self) -> u64 {
        self.stats.live().count()
    }

    pub(super) fn update_running_mean(&self) -> bool {
        self.update_running_mean
    }

    /// Changing mode never touches the statistics.
    pub(super) fn set_update_running_mean(&mut self, update_running_mean: bool) {
        self.update_running_mean = update_running_mean;
    }

    pub(super) fn state(&self) -> NormalizeObservationState {
        let stats = self.stats.live();
        NormalizeObservationState {
            mean: stats.mean().to_vec(),
            m2: stats.m2().to_vec(),
            count: stats.count(),
        }
    }

    /// Validate `state`, then install it by move. An established width must match.
    pub(super) fn set_state(&mut self, state: NormalizeObservationState) -> Result<()> {
        let staged = RunningMeanStd::from_parts(state.mean, state.m2, state.count)?;
        let established = self.stats.live().mean().len();
        if established != 0 && established != staged.mean().len() {
            return Err(GymnasiumError::ValueError(format!(
                "NormalizeObservationState dimensionality mismatch: wrapper expects {} \
                 element(s), state has {}",
                established,
                staged.mean().len()
            )));
        }
        self.stats.install(staged);
        Ok(())
    }

    /// [`Self::set_state`] against a caller-declared row width; empty statistics declare none.
    pub(super) fn set_state_checked(
        &mut self,
        state: NormalizeObservationState,
        expected_dimensions: usize,
    ) -> Result<()> {
        if expected_dimensions == 0 {
            return Err(GymnasiumError::ValueError(format!(
                "{} set_state_checked expects a non-zero observation width",
                self.layout.wrapper()
            )));
        }
        if !state.mean.is_empty() && state.mean.len() != expected_dimensions {
            let unit = match self.layout {
                Layout::Scalar => "",
                Layout::Vector => " per worker row",
            };
            return Err(GymnasiumError::ValueError(format!(
                "NormalizeObservationState dimensionality mismatch: caller declared \
                 {expected_dimensions} element(s){unit}, state has {}",
                state.mean.len()
            )));
        }
        self.set_state(state)
    }

    /// Normalize one observation tensor in place: a scalar observation is `num_envs = 1` row
    /// selected by `Pass::Primary(None)`.
    ///
    /// The backend's borrowed host view is used when it offers one, else an owned export and
    /// re-import; a detected borrow conflict propagates rather than degrading into a silent copy.
    /// Every value and cast is proven before the tensor is written, so an error leaves both the
    /// tensor and the statistics unchanged. Updated statistics are committed only after the
    /// values have reached the tensor.
    pub(super) fn normalize<T, X>(
        &mut self,
        tensor: &mut X,
        num_envs: usize,
        pass: Pass<'_>,
    ) -> Result<()>
    where
        T: DType + Float,
        X: TensorLike<T>,
    {
        self.validate_configuration()?;
        self.validate_pass(num_envs, pass)?;
        if let Some(outcome) =
            tensor.with_host_write(|values| self.transform(values, num_envs, pass))?
        {
            self.commit(outcome?);
            return Ok(());
        }
        let mut values = tensor.to_vec()?;
        let outcome = self.transform(&mut values, num_envs, pass)?;
        if outcome.reimport {
            tensor.replace_from_vec(values)?;
        }
        self.commit(outcome);
        Ok(())
    }

    fn commit(&mut self, outcome: Outcome) {
        if let Some(staged) = outcome.staged {
            self.stats.install(staged);
        }
    }

    fn validate_pass(&self, num_envs: usize, pass: Pass<'_>) -> Result<()> {
        if let Pass::FinalOnly(mask) | Pass::Primary(Some(mask)) = pass
            && mask.len() != num_envs
        {
            return Err(GymnasiumError::ValueError(format!(
                "{} final-observation mask has {} element(s), expected {}",
                self.layout.wrapper(),
                mask.len(),
                num_envs
            )));
        }
        Ok(())
    }

    /// The row length of a `len`-element call, or `None` when it has nothing to normalize.
    fn row_len(&self, num_envs: usize, len: usize) -> Result<Option<usize>> {
        let established = self.stats.live().mean().len();
        match self.layout {
            Layout::Scalar => {
                let checked = len == 0 || !self.update_running_mean;
                if checked && established != 0 && len != established {
                    return Err(GymnasiumError::ValueError(format!(
                        "NormalizeObservation dimensionality mismatch: wrapper expects \
                         {established} element(s), got {len}"
                    )));
                }
                Ok((len > 0).then_some(len))
            }
            Layout::Vector => {
                if num_envs == 0 {
                    return Ok(None);
                }
                if !len.is_multiple_of(num_envs) {
                    return Err(GymnasiumError::ValueError(format!(
                        "VectorNormalizeObservation expects a batched observation whose element \
                         count is divisible by num_envs ({num_envs}), got {len} element(s)"
                    )));
                }
                let row_len = len / num_envs;
                if established != 0 && established != row_len {
                    return Err(GymnasiumError::ValueError(format!(
                        "VectorNormalizeObservation dimensionality mismatch: expected \
                         {established} element(s) per worker row, got {row_len}"
                    )));
                }
                Ok((row_len > 0).then_some(row_len))
            }
        }
    }

    /// Locate an element of `row` in a narrowing error.
    const fn row_site(&self, row: usize) -> ErrorSite {
        match self.layout {
            Layout::Scalar => ErrorSite::flat(self.layout.wrapper()),
            Layout::Vector => ErrorSite::row(self.layout.wrapper(), row),
        }
    }

    fn transform<T: Float>(
        &mut self,
        values: &mut [T],
        num_envs: usize,
        pass: Pass<'_>,
    ) -> Result<Outcome> {
        if self.update_running_mean {
            self.transform_updating(values, num_envs, pass)
        } else {
            self.transform_frozen(values, num_envs, pass)
        }
    }

    /// Widen, fold the counted rows into staged statistics, then normalize the selected rows with
    /// them, proving every narrowing cast before the first write.
    fn transform_updating<T: Float>(
        &mut self,
        values: &mut [T],
        num_envs: usize,
        pass: Pass<'_>,
    ) -> Result<Outcome> {
        stats::widen_finite(
            values,
            &mut self.widened,
            ErrorSite::flat(self.layout.wrapper()),
        )?;
        let Some(row_len) = self.row_len(num_envs, values.len())? else {
            return Ok(Outcome::UNCHANGED);
        };

        // A primary pass stages the update on a copy of the live statistics, refilling the spare
        // estimator's buffers; a final-observation pass is transform-only and pays no copy. Every
        // counted row updates the estimator before any row is normalized, so all rows of one call
        // are normalized with the same statistics.
        let staged = match pass {
            Pass::Primary(counted) => {
                let mut staged = self.stats.stage();
                for (row, sample) in self.widened.chunks(row_len).enumerate() {
                    if counted.is_none_or(|mask| mask[row]) {
                        staged.update(sample)?;
                    }
                }
                Some(staged)
            }
            Pass::FinalOnly(_) => None,
        };
        let stats = staged.as_ref().unwrap_or(self.stats.live());
        for (row, sample) in self.widened.chunks_mut(row_len).enumerate() {
            if pass.selects(row) {
                stats.normalize_in_place(sample, self.epsilon)?;
            }
        }
        if !pass.selects_any(num_envs) {
            return Ok(Outcome {
                reimport: false,
                staged,
            });
        }

        // Repeating each deterministic cast in the write pass avoids a converted-values
        // allocation while keeping the mutation all-or-nothing.
        for (row, normalized) in self.widened.chunks(row_len).enumerate() {
            if pass.selects(row) {
                stats::check_narrow::<T>(normalized, self.row_site(row))?;
            }
        }
        let row_writebacks = values
            .chunks_mut(row_len)
            .zip(self.widened.chunks(row_len))
            .enumerate();
        for (row, (chunk, normalized)) in row_writebacks {
            if pass.selects(row) {
                stats::write_narrowed(normalized, chunk);
            }
        }
        Ok(Outcome {
            reimport: true,
            staged,
        })
    }

    /// The frozen transform: the f64 normalization with the live statistics over the selected
    /// rows, touching neither the statistics nor NaN values. `count == 0` is the identity.
    fn transform_frozen<T: Float>(
        &self,
        values: &mut [T],
        num_envs: usize,
        pass: Pass<'_>,
    ) -> Result<Outcome> {
        let Some(row_len) = self.row_len(num_envs, values.len())? else {
            return Ok(Outcome::UNCHANGED);
        };
        let rewritten = Outcome {
            reimport: true,
            staged: None,
        };
        let stats = self.stats.live();
        if stats.count() == 0 {
            return Ok(match self.layout {
                Layout::Scalar => rewritten,
                Layout::Vector => Outcome::UNCHANGED,
            });
        }
        let denominators = match self.layout {
            Layout::Scalar => FrozenDenominators::PerElement,
            Layout::Vector => {
                // Every denominator is proven before any row, selected or not, is visited.
                stats.check_frozen_denominators(
                    self.epsilon,
                    ErrorSite::flat(self.layout.wrapper()),
                )?;
                FrozenDenominators::Upfront
            }
        };
        if !pass.selects_any(num_envs) {
            return Ok(Outcome::UNCHANGED);
        }

        for (row, chunk) in values.chunks(row_len).enumerate() {
            if pass.selects(row) {
                stats.check_frozen(chunk, self.epsilon, denominators, self.row_site(row))?;
            }
        }
        for (row, chunk) in values.chunks_mut(row_len).enumerate() {
            if pass.selects(row) {
                stats.write_frozen(chunk, self.epsilon);
            }
        }
        Ok(rewritten)
    }
}

/// A normalized observation need not stay inside the inner space's bounds: publish the space's
/// unbounded counterpart when it has one ([`Space::unbounded_like`]), else the space unchanged.
pub(super) fn unbounded<A, X, S>(space: Cow<'_, S>) -> Cow<'_, S>
where
    A: DType,
    X: TensorLike<A>,
    S: Space<A, X> + Clone,
{
    match space.unbounded_like() {
        Some(unbounded) => Cow::Owned(unbounded),
        None => space,
    }
}
