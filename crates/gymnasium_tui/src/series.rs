//! Generic bounded scalar-series storage.

use std::{collections::VecDeque, sync::Arc};

use thiserror::Error;

pub const DEFAULT_RECENT_CAPACITY: usize = 1_000;
pub const DEFAULT_HISTORY_CAPACITY: usize = 250;

/// Structural identity for one scalar stream.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SeriesKey(Arc<[String]>);

impl SeriesKey {
    #[must_use]
    pub fn from_parts<I, S>(parts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self(parts.into_iter().map(Into::into).collect())
    }

    #[must_use]
    pub fn parts(&self) -> &[String] {
        &self.0
    }
}

impl<const N: usize> From<[&str; N]> for SeriesKey {
    fn from(parts: [&str; N]) -> Self {
        Self::from_parts(parts)
    }
}

/// One accepted scalar sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarPoint {
    pub x: u64,
    pub value: f64,
}

/// Invalid bounded-series configuration.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum ScalarSeriesError {
    #[error("recent capacity must be at least one")]
    RecentCapacityTooSmall,
    #[error("history capacity must be at least two")]
    HistoryCapacityTooSmall,
}

/// Result of attempting to append one sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushOutcome {
    Accepted,
    RejectedNonFinite,
    RejectedNonMonotone { last_x: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct HistoryPoint {
    point: ScalarPoint,
    ordinal: u64,
}

/// Bounded recent samples plus deterministic lifelong decimated history.
#[derive(Clone, Debug)]
pub struct ScalarSeries {
    key: SeriesKey,
    label: String,
    recent_capacity: usize,
    history_capacity: usize,
    recent: VecDeque<HistoryPoint>,
    history: Vec<HistoryPoint>,
    history_stride: u64,
    next_ordinal: u64,
    bounds: Option<(f64, f64)>,
    non_finite_warnings: u64,
    monotonic_warnings: u64,
}

impl ScalarSeries {
    /// Creates an empty series with [`DEFAULT_RECENT_CAPACITY`] and
    /// [`DEFAULT_HISTORY_CAPACITY`].
    ///
    /// # Panics
    ///
    /// Never in practice: it panics only if the default capacities violate the
    /// [`Self::with_capacities`] minimums (recent at least one, history at least
    /// two), which the constants satisfy.
    #[must_use]
    pub fn new(key: SeriesKey, label: impl Into<String>) -> Self {
        Self::with_capacities(
            key,
            label,
            DEFAULT_RECENT_CAPACITY,
            DEFAULT_HISTORY_CAPACITY,
        )
        .expect("default capacities are valid")
    }

    /// Creates an empty series with explicit recent-ring and decimated-history
    /// capacities.
    ///
    /// # Errors
    ///
    /// Returns [`ScalarSeriesError::RecentCapacityTooSmall`] if
    /// `recent_capacity` is zero, or
    /// [`ScalarSeriesError::HistoryCapacityTooSmall`] if `history_capacity` is
    /// less than two. The recent capacity is checked first.
    pub fn with_capacities(
        key: SeriesKey,
        label: impl Into<String>,
        recent_capacity: usize,
        history_capacity: usize,
    ) -> Result<Self, ScalarSeriesError> {
        if recent_capacity < 1 {
            return Err(ScalarSeriesError::RecentCapacityTooSmall);
        }
        if history_capacity < 2 {
            return Err(ScalarSeriesError::HistoryCapacityTooSmall);
        }
        Ok(Self {
            key,
            label: label.into(),
            recent_capacity,
            history_capacity,
            recent: VecDeque::with_capacity(recent_capacity),
            history: Vec::with_capacity(history_capacity),
            history_stride: 1,
            next_ordinal: 0,
            bounds: None,
            non_finite_warnings: 0,
            monotonic_warnings: 0,
        })
    }

    #[must_use]
    pub fn key(&self) -> &SeriesKey {
        &self.key
    }

    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    #[must_use]
    pub fn recent_capacity(&self) -> usize {
        self.recent_capacity
    }

    #[must_use]
    pub fn history_capacity(&self) -> usize {
        self.history_capacity
    }

    #[must_use]
    pub fn history_stride(&self) -> u64 {
        self.history_stride
    }

    #[must_use]
    pub fn warning_count(&self) -> u64 {
        self.non_finite_warnings
            .saturating_add(self.monotonic_warnings)
    }

    #[must_use]
    pub fn non_finite_warning_count(&self) -> u64 {
        self.non_finite_warnings
    }

    #[must_use]
    pub fn monotonic_warning_count(&self) -> u64 {
        self.monotonic_warnings
    }

    #[must_use]
    pub fn bounds(&self) -> Option<(f64, f64)> {
        self.bounds
    }

    #[must_use]
    pub fn latest(&self) -> Option<ScalarPoint> {
        self.recent
            .back()
            .or_else(|| self.history.last())
            .map(|sample| sample.point)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.history.len() + self.recent.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.history.is_empty() && self.recent.is_empty()
    }

    /// Appends one finite sample with an exactly increasing `u64` x coordinate.
    ///
    /// # Panics
    ///
    /// Never in practice: it panics only if the recent ring were full yet
    /// empty, which the constructor's `recent_capacity >= 1` invariant rules
    /// out.
    pub fn push(&mut self, x: u64, value: f64) -> PushOutcome {
        if !value.is_finite() {
            self.non_finite_warnings = self.non_finite_warnings.saturating_add(1);
            return PushOutcome::RejectedNonFinite;
        }
        if let Some(last_x) = self.latest().map(|point| point.x)
            && x <= last_x
        {
            self.monotonic_warnings = self.monotonic_warnings.saturating_add(1);
            return PushOutcome::RejectedNonMonotone { last_x };
        }

        let sample = HistoryPoint {
            point: ScalarPoint { x, value },
            ordinal: self.next_ordinal,
        };
        self.next_ordinal = self.next_ordinal.saturating_add(1);
        if self.recent.len() == self.recent_capacity {
            let displaced = self
                .recent
                .pop_front()
                .expect("a full recent ring has a front");
            self.push_history(displaced);
        }
        self.recent.push_back(sample);
        self.bounds = Some(self.bounds.map_or((value, value), |(minimum, maximum)| {
            (minimum.min(value), maximum.max(value))
        }));
        PushOutcome::Accepted
    }

    /// Returns sorted, non-overlapping decimated history followed by recent data.
    #[must_use]
    pub fn points(&self) -> Vec<ScalarPoint> {
        self.points_iter().copied().collect()
    }

    /// Borrows stored points in sorted, non-overlapping history/recent order.
    pub(crate) fn points_iter(&self) -> impl Iterator<Item = &ScalarPoint> + '_ {
        let recent_start = self.recent.front().map(|sample| sample.point.x);
        self.history
            .iter()
            .filter(move |sample| recent_start.is_none_or(|x| sample.point.x < x))
            .chain(self.recent.iter())
            .map(|sample| &sample.point)
    }

    pub fn recent_points(&self) -> impl Iterator<Item = ScalarPoint> + '_ {
        self.recent.iter().map(|sample| sample.point)
    }

    fn push_history(&mut self, newest: HistoryPoint) {
        if let Some(previous_endpoint) = self.history.pop()
            && (self.history.is_empty() || previous_endpoint.ordinal % self.history_stride == 0)
        {
            self.history.push(previous_endpoint);
        }
        self.history.push(newest);

        while self.history.len() > self.history_capacity {
            let Some(next_stride) = self.history_stride.checked_mul(2) else {
                self.retain_history_endpoints();
                return;
            };
            self.history_stride = next_stride;
            let last = self.history.len() - 1;
            self.history.retain_with_index(|index, sample| {
                index == 0 || index == last || sample.ordinal % next_stride == 0
            });
        }
    }

    fn retain_history_endpoints(&mut self) {
        if self.history.len() <= 2 {
            return;
        }
        let last = *self.history.last().expect("non-empty history");
        self.history.truncate(1);
        self.history.push(last);
    }
}

trait RetainWithIndex<T> {
    fn retain_with_index(&mut self, keep: impl FnMut(usize, &T) -> bool);
}

impl<T> RetainWithIndex<T> for Vec<T> {
    fn retain_with_index(&mut self, mut keep: impl FnMut(usize, &T) -> bool) {
        let mut index = 0;
        self.retain(|value| {
            let result = keep(index, value);
            index += 1;
            result
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(recent: usize, history: usize) -> ScalarSeries {
        ScalarSeries::with_capacities(
            SeriesKey::from(["phase", "metric"]),
            "metric",
            recent,
            history,
        )
        .unwrap()
    }

    #[test]
    fn structural_keys_do_not_collapse_join_collisions() {
        let left = SeriesKey::from(["a/b", "c"]);
        let right = SeriesKey::from(["a", "b/c"]);
        assert_ne!(left, right);
        assert_eq!(left.parts(), ["a/b", "c"]);
    }

    #[test]
    fn capacities_are_validated() {
        assert_eq!(
            ScalarSeries::with_capacities(SeriesKey::from(["x"]), "x", 0, 2).unwrap_err(),
            ScalarSeriesError::RecentCapacityTooSmall
        );
        assert_eq!(
            ScalarSeries::with_capacities(SeriesKey::from(["x"]), "x", 1, 1).unwrap_err(),
            ScalarSeriesError::HistoryCapacityTooSmall
        );
    }

    #[test]
    fn rejects_nonfinite_and_nonmonotone_without_changing_data_or_bounds() {
        let mut values = series(2, 3);
        assert_eq!(values.push(3, 2.0), PushOutcome::Accepted);
        assert_eq!(values.push(4, f64::NAN), PushOutcome::RejectedNonFinite);
        assert_eq!(
            values.push(3, 4.0),
            PushOutcome::RejectedNonMonotone { last_x: 3 }
        );
        assert_eq!(
            values.push(2, f64::INFINITY),
            PushOutcome::RejectedNonFinite
        );
        assert_eq!(values.points(), [ScalarPoint { x: 3, value: 2.0 }]);
        assert_eq!(values.bounds(), Some((2.0, 2.0)));
        assert_eq!(values.non_finite_warning_count(), 2);
        assert_eq!(values.monotonic_warning_count(), 1);
        assert_eq!(values.warning_count(), 3);
    }

    #[test]
    fn warning_counters_saturate() {
        let mut values = series(1, 2);
        values.non_finite_warnings = u64::MAX;
        values.monotonic_warnings = u64::MAX;
        assert_eq!(values.push(0, f64::NAN), PushOutcome::RejectedNonFinite);
        assert_eq!(values.warning_count(), u64::MAX);
        assert_eq!(values.push(0, 1.0), PushOutcome::Accepted);
        assert_eq!(
            values.push(0, 2.0),
            PushOutcome::RejectedNonMonotone { last_x: 0 }
        );
        assert_eq!(values.warning_count(), u64::MAX);
    }

    #[test]
    fn repeated_compaction_is_bounded_monotone_and_preserves_endpoints() {
        let mut values = series(7, 9);
        for x in 0..100_000 {
            assert_eq!(values.push(x, x as f64), PushOutcome::Accepted);
            assert!(values.recent.len() <= 7);
            assert!(values.history.len() <= 9);
        }
        let points = values.points();
        assert_eq!(points.first().unwrap().x, 0);
        assert_eq!(points.last().unwrap().x, 99_999);
        assert!(points.windows(2).all(|pair| pair[0].x < pair[1].x));
        assert!(values.history_stride().is_power_of_two());
        assert_eq!(values.bounds(), Some((0.0, 99_999.0)));
    }

    #[test]
    fn decimation_is_deterministic_across_identical_streams() {
        let mut left = series(3, 4);
        let mut right = series(3, 4);
        for x in 0..10_000 {
            let value = (x % 17) as f64 - 8.0;
            left.push(x, value);
            right.push(x, value);
        }
        assert_eq!(left.points(), right.points());
        assert_eq!(left.history_stride(), right.history_stride());
    }

    #[test]
    fn tiny_valid_capacities_keep_first_and_latest_without_overlap() {
        let mut values = series(1, 2);
        for x in 10..100 {
            values.push(x, x as f64);
        }
        let points = values.points();
        assert_eq!(points.first().unwrap().x, 10);
        assert_eq!(points.last().unwrap().x, 99);
        assert!(points.len() <= 3);
        assert!(points.windows(2).all(|pair| pair[0].x < pair[1].x));
    }

    #[test]
    fn x_coordinates_remain_exact_near_u64_max() {
        let mut values = series(2, 3);
        for x in [u64::MAX - 2, u64::MAX - 1, u64::MAX] {
            assert_eq!(values.push(x, 1.0), PushOutcome::Accepted);
        }
        assert_eq!(
            values
                .points()
                .iter()
                .map(|point| point.x)
                .collect::<Vec<_>>(),
            [u64::MAX - 2, u64::MAX - 1, u64::MAX]
        );
    }
}
