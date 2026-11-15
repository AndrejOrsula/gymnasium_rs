//! Bounded, explicit host episode metrics for environment authors and collection loops.
//!
//! Observe each actual step once, at the point whose rewards/Info should be reported, then pass
//! the enriched step to a recorder. [`EpisodeMetrics`] and [`VectorEpisodeMetrics`] neither step
//! an environment nor export telemetry. They leave the legacy `episode` statistics key alone.
//! Only configured values are inspected; no observations or device buffers are read.
//!
//! ```
//! use gymnasium_core::{Info, metrics::{EpisodeMetric, EpisodeMetrics, MetricSource, MetricReduction}};
//! let mut metrics = EpisodeMetrics::new(vec![
//!     EpisodeMetric::new("return", MetricSource::Reward, MetricReduction::Sum)?,
//! ])?;
//! metrics.record(2.0, false, false, &mut Info::new())?;
//! let mut final_info = Info::new();
//! metrics.record(3.0, false, true, &mut final_info)?;
//! assert_eq!(metrics.summary().values()[0].value(), Some(5.0));
//! assert!(final_info.contains_key("episode_metrics"));
//! metrics.reset(); // Explicitly begin the next scalar episode.
//! # Ok::<(), gymnasium_core::GymnasiumError>(())
//! ```
//!
//! The optional [`EPISODE_METRICS_KEY`] map uses diagnostic version 1: `version: U64(1)`,
//! `length: U64`, and `metrics: Map`. Each configured name maps to `reduction: String`
//! (`sum`, `mean`, `min`, `max`, `last`), `count: U64` and `value: F64 | Null`. No samples means
//! Null, never an invented zero. This is existing Info/dataset schema 1 data; recorder filters
//! must include the required leaf paths (or use `InfoFilter::all()`), and existing byte/element
//! limits still apply. Selecting only the parent key does not retain its nested values. Clone
//! preserves in-memory observer state; these types introduce no durable checkpoint wire format.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::env::{MAX_DIAGNOSTIC_NAME_BYTES, validate_diagnostic_name};
use num_traits::ToPrimitive;

use crate::{
    Env, GymnasiumError, Info, InfoValue, Result, StepReturn, VectorEnv, VectorResetReturn,
    VectorStepInfoSource, VectorStepReturn,
};

/// Optional completed-episode diagnostic output key. Existing values are never overwritten.
pub const EPISODE_METRICS_KEY: &str = "episode_metrics";
/// Maximum metric definitions accepted in one catalog.
pub const MAX_EPISODE_METRICS: usize = 256;
/// Maximum UTF-8 byte length for a metric name.
pub const MAX_METRIC_NAME_BYTES: usize = MAX_DIAGNOSTIC_NAME_BYTES;
/// Maximum number of literal Info keys in one metric path.
pub const MAX_METRIC_PATH_SEGMENTS: usize = 8;
/// Maximum UTF-8 byte length of each Info path segment.
pub const MAX_METRIC_PATH_SEGMENT_BYTES: usize = 64;
/// Total metric slots allowed across all lanes of one vector observer.
pub const MAX_EPISODE_METRIC_ACCUMULATORS: usize = 1_048_576;

/// Reduction over the samples actually observed, in transition order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MetricReduction {
    /// Add all observed samples.
    Sum,
    /// Compute the mean of observed samples.
    Mean,
    /// Keep the smallest observed sample.
    Min,
    /// Keep the largest observed sample.
    Max,
    /// Keep the most recently observed sample.
    Last,
}

impl MetricReduction {
    const fn label(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Min => "min",
            Self::Max => "max",
            Self::Last => "last",
        }
    }
}

/// Policy for an absent Info path or an explicit Null anywhere on that path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MissingMetric {
    /// Reject a transition when the configured Info path is absent or null.
    Error,
    /// Skip the sample, including its contribution to a mean's denominator.
    Skip,
}

/// Value source at the point the observer is called; it never infers success from episode flags.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MetricSource {
    /// Read the reward returned for the actual transition.
    Reward,
    /// A sequence of literal Info map keys, not a dotted string or a list-index expression.
    /// Finite F64, exactly f64-representable I64/U64 and Bool (0/1) are accepted. A present
    /// wrong type or non-finite value is an error even with [`MissingMetric::Skip`].
    Info {
        /// Literal map keys traversed from the top-level Info map.
        path: Vec<String>,
        /// Policy applied when the path is absent or resolves to null.
        missing: MissingMetric,
    },
}

/// Validated, immutable definition of one named episode metric.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EpisodeMetric {
    name: String,
    source: MetricSource,
    reduction: MetricReduction,
}

impl EpisodeMetric {
    /// Validate one metric definition.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `name` does not match `[a-z][a-z0-9_]*` within
    /// [`MAX_METRIC_NAME_BYTES`], or an Info `path` is empty, has more than
    /// [`MAX_METRIC_PATH_SEGMENTS`] segments, or has an empty segment or one longer than
    /// [`MAX_METRIC_PATH_SEGMENT_BYTES`] bytes.
    pub fn new(
        name: impl Into<String>,
        source: MetricSource,
        reduction: MetricReduction,
    ) -> Result<Self> {
        let name = name.into();
        validate_diagnostic_name(&name)?;
        if let MetricSource::Info { path, .. } = &source
            && (path.is_empty()
                || path.len() > MAX_METRIC_PATH_SEGMENTS
                || path.iter().any(|segment| {
                    segment.is_empty() || segment.len() > MAX_METRIC_PATH_SEGMENT_BYTES
                }))
        {
            return Err(invalid(
                "metric Info path must contain 1–8 nonempty segments of at most 64 UTF-8 bytes each",
            ));
        }
        Ok(Self {
            name,
            source,
            reduction,
        })
    }

    /// Returns the configured metric name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    /// Returns the value source sampled for each transition.
    #[must_use]
    pub const fn source(&self) -> &MetricSource {
        &self.source
    }
    /// Returns the reduction applied to observed samples.
    #[must_use]
    pub const fn reduction(&self) -> MetricReduction {
        self.reduction
    }

    fn sample<'a>(
        &self,
        reward: f64,
        lookup: impl Fn(&str) -> Option<&'a InfoValue>,
    ) -> Result<Option<f64>> {
        match &self.source {
            MetricSource::Reward => finite(reward).map(Some),
            MetricSource::Info { path, missing } => {
                let mut selected = lookup(&path[0]);
                for segment in &path[1..] {
                    selected = match selected {
                        None | Some(InfoValue::Null) => None,
                        Some(InfoValue::Map(values)) => values.get(segment),
                        Some(_) => {
                            return Err(invalid("metric Info path traverses a non-map value"));
                        }
                    };
                }
                match selected {
                    None | Some(InfoValue::Null) if *missing == MissingMetric::Skip => Ok(None),
                    None | Some(InfoValue::Null) => {
                        Err(invalid("required metric Info value is missing"))
                    }
                    Some(value) => numeric(value).map(Some),
                }
            }
        }
    }
}

fn invalid(message: &str) -> GymnasiumError {
    GymnasiumError::ValueError(message.to_owned())
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(invalid(
            "episode metric value or arithmetic result must be finite",
        ))
    }
}

fn numeric(value: &InfoValue) -> Result<f64> {
    match value {
        InfoValue::F64(value) => finite(*value),
        InfoValue::Bool(value) => Ok(if *value { 1.0 } else { 0.0 }),
        InfoValue::I64(value) => {
            let converted = *value as f64;
            if converted as i128 != i128::from(*value) {
                return Err(invalid(
                    "episode metric integer is not exactly representable as f64",
                ));
            }
            Ok(converted)
        }
        InfoValue::U64(value) => {
            let converted = *value as f64;
            if converted as u128 != u128::from(*value) {
                return Err(invalid(
                    "episode metric integer is not exactly representable as f64",
                ));
            }
            Ok(converted)
        }
        InfoValue::Null | InfoValue::String(_) | InfoValue::List(_) | InfoValue::Map(_) => {
            Err(invalid("episode metric value must be numeric or boolean"))
        }
    }
}

fn catalog(metrics: Vec<EpisodeMetric>) -> Result<Arc<[EpisodeMetric]>> {
    if metrics.is_empty() || metrics.len() > MAX_EPISODE_METRICS {
        return Err(invalid(
            "episode metric catalog must contain 1–256 definitions",
        ));
    }
    let mut names = BTreeSet::new();
    for metric in &metrics {
        if !names.insert(metric.name.as_str()) {
            return Err(invalid("episode metric names must be unique"));
        }
    }
    Ok(metrics.into())
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Accumulator {
    count: u64,
    value: f64,
}

impl Accumulator {
    fn observed(self, value: f64, reduction: MetricReduction) -> Result<Self> {
        let count = self
            .count
            .checked_add(1)
            .ok_or_else(|| invalid("episode metric sample count exhausted"))?;
        let updated = if self.count == 0 {
            value
        } else {
            match reduction {
                MetricReduction::Sum => finite(self.value + value)?,
                MetricReduction::Mean => {
                    let magnitude = self.value.abs().max(value.abs());
                    let difference = value - self.value;
                    if magnitude > 0.0 && magnitude < f64::MIN_POSITIVE {
                        // Scale by an exact power of two so a subnormal delta/count is not
                        // rounded away before it is combined with the previous mean.
                        let previous = self.value / f64::MIN_POSITIVE;
                        let next = value / f64::MIN_POSITIVE;
                        (previous + (next - previous) / count as f64) * f64::MIN_POSITIVE
                    } else if difference.is_finite() {
                        self.value + difference / count as f64
                    } else {
                        // Opposite extreme finite values can have an infinite difference while
                        // their mean is finite. Scale the operands before combining them.
                        self.value * (1.0 - 1.0 / count as f64) + value / count as f64
                    }
                }
                MetricReduction::Min => self.value.min(value),
                MetricReduction::Max => self.value.max(value),
                MetricReduction::Last => value,
            }
        };
        Ok(Self {
            count,
            value: finite(updated)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Lane {
    length: u64,
    complete: bool,
}

impl Lane {
    fn next(self, done: bool) -> Result<Self> {
        if self.complete {
            return Err(invalid(
                "episode metrics require reset after the final transition",
            ));
        }
        let length = self
            .length
            .checked_add(1)
            .ok_or_else(|| invalid("episode metric step count exhausted"))?;
        Ok(Self {
            length,
            complete: done,
        })
    }
}

fn update<'a>(
    metrics: &[EpisodeMetric],
    values: &mut [Accumulator],
    reward: f64,
    lookup: impl Fn(&str) -> Option<&'a InfoValue>,
) -> Result<()> {
    for (metric, accumulator) in metrics.iter().zip(values) {
        let sample = metric
            .sample(reward, &lookup)
            .map_err(|error| invalid(&format!("metric '{}': {error}", metric.name)))?;
        if let Some(sample) = sample {
            *accumulator = accumulator.observed(sample, metric.reduction)?;
        }
    }
    Ok(())
}

fn selected_reward<R: ToPrimitive>(metrics: &[EpisodeMetric], reward: R) -> Result<f64> {
    if metrics
        .iter()
        .any(|metric| matches!(metric.source, MetricSource::Reward))
    {
        reward
            .to_f64()
            .ok_or_else(|| invalid("metric reward cannot be represented as f64"))
            .and_then(finite)
    } else {
        Ok(0.0)
    }
}

/// Current reduced value of one metric; a skipped/missing-only metric has `None` and count zero.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricValue {
    name: String,
    reduction: MetricReduction,
    count: u64,
    value: Option<f64>,
}

impl MetricValue {
    /// Returns the configured metric name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    /// Returns the reduction used for this value.
    #[must_use]
    pub const fn reduction(&self) -> MetricReduction {
        self.reduction
    }
    /// Returns the number of samples included in the reduction.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }
    /// Returns the reduced value, or `None` when no samples were included.
    #[must_use]
    pub const fn value(&self) -> Option<f64> {
        self.value
    }
}

/// Owned view of an observer's current values. A view may describe an unfinished episode.
#[derive(Clone, Debug, PartialEq)]
pub struct EpisodeMetricSummary {
    length: u64,
    values: Vec<MetricValue>,
}

impl EpisodeMetricSummary {
    /// Returns the number of observed transitions in this episode.
    #[must_use]
    pub const fn length(&self) -> u64 {
        self.length
    }
    /// Values in catalog order, including missing-only metrics.
    #[must_use]
    pub fn values(&self) -> &[MetricValue] {
        &self.values
    }

    fn new(metrics: &[EpisodeMetric], values: &[Accumulator], lane: Lane) -> Self {
        Self {
            length: lane.length,
            values: metrics
                .iter()
                .zip(values)
                .map(|(metric, accumulator)| MetricValue {
                    name: metric.name.clone(),
                    reduction: metric.reduction,
                    count: accumulator.count,
                    value: (accumulator.count != 0).then_some(accumulator.value),
                })
                .collect(),
        }
    }

    fn payload(self) -> InfoValue {
        let mut metrics = Info::new();
        for value in self.values {
            let mut fields = Info::new();
            fields.insert("reduction", value.reduction.label());
            fields.insert("count", value.count);
            fields.insert("value", value.value);
            metrics.insert(value.name, fields);
        }
        let mut payload = Info::new();
        payload.insert("version", 1_u64);
        payload.insert("length", self.length);
        payload.insert("metrics", metrics);
        payload.into()
    }
}

/// Explicit scalar observer. It never advances or resets an environment.
///
/// Call once per actual transition, then record the enriched Info. A final transition emits
/// [`EPISODE_METRICS_KEY`] and closes admission until [`Self::reset`]. Errors preserve all observer
/// state and Info, but cannot undo a provider step that already happened. Storage is bounded by
/// the catalog; no completed-episode history is retained.
#[derive(Clone, Debug, PartialEq)]
pub struct EpisodeMetrics {
    metrics: Arc<[EpisodeMetric]>,
    values: Vec<Accumulator>,
    lane: Lane,
}

impl EpisodeMetrics {
    /// Build a scalar observer over a metric catalog.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `metrics` is empty, has more than
    /// [`MAX_EPISODE_METRICS`] entries, or repeats a name.
    pub fn new(metrics: Vec<EpisodeMetric>) -> Result<Self> {
        let metrics = catalog(metrics)?;
        Ok(Self {
            values: vec![Accumulator::default(); metrics.len()],
            metrics,
            lane: Lane::default(),
        })
    }

    /// Abandon any partial aggregate and start an empty episode; provider reset is caller-owned.
    pub fn reset(&mut self) {
        self.values.fill(Accumulator::default());
        self.lane = Lane::default();
    }

    /// Reports whether the final transition has been recorded.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.lane.complete
    }
    /// Returns current values in metric catalog order.
    #[must_use]
    pub fn summary(&self) -> EpisodeMetricSummary {
        EpisodeMetricSummary::new(&self.metrics, &self.values, self.lane)
    }

    /// Observe selected values and publish a summary only on the final transition.
    ///
    /// Unselected reward/Info values are not inspected. Length counts calls, not seconds or
    /// repeated sub-steps. The ordinary and final paths stage every selected sample before commit.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`], leaving the observer and `info` unchanged, when
    /// the episode already completed without a [`Self::reset`], the step counter would overflow,
    /// this is the final transition and `info` already holds [`EPISODE_METRICS_KEY`], or
    /// a selected sample is invalid (a required Info value is missing or Null, an Info path traverses
    /// a non-map value, or a present value is not a finite `F64`, a `Bool`, or an `I64`/`U64`
    /// exactly representable as `f64`; a selected reward must be finite), or an accumulated sum,
    /// mean or count would become non-finite or overflow.
    pub fn record(
        &mut self,
        reward: f64,
        terminated: bool,
        truncated: bool,
        info: &mut Info,
    ) -> Result<()> {
        let lane = self.lane.next(terminated || truncated)?;
        if lane.complete && info.contains_key(EPISODE_METRICS_KEY) {
            return Err(invalid("Info already contains episode_metrics"));
        }
        let mut values = self.values.clone();
        update(&self.metrics, &mut values, reward, |key| info.get(key))?;
        if lane.complete {
            let payload = EpisodeMetricSummary::new(&self.metrics, &values, lane).payload();
            info.insert(EPISODE_METRICS_KEY, payload);
        }
        self.values = values;
        self.lane = lane;
        Ok(())
    }

    /// Observe the reward/Info visible in this scalar return; no observation is read or modified.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when a reward metric is configured and the reward
    /// cannot be represented as a finite `f64`, and otherwise propagates errors from [`Self::record`].
    pub fn record_step<E: Env<InfoType = Info>>(&mut self, step: &mut StepReturn<E>) -> Result<()> {
        let reward = selected_reward(&self.metrics, step.reward)?;
        self.record(reward, step.terminated, step.truncated, &mut step.info)
    }
}

/// Observer for a fixed-width vector stream, with atomic admission across all lanes.
///
/// SameStep terminal summaries accompany the actual transition in `final_infos`, unlike the
/// legacy vector episode-statistics wrapper's `episode` entry in primary `infos`. NextStep
/// synthetic rows only clear their lane; no synthetic reward/Info values become samples.
///
/// Width, Info dimensions, masks and autoreset classification are validated. Observation values
/// and spaces remain the environment/adapter's responsibility; this observer never reads tensors.
/// Flat state plus temporary staging is bounded by [`MAX_EPISODE_METRIC_ACCUMULATORS`].
#[derive(Clone, Debug, PartialEq)]
pub struct VectorEpisodeMetrics {
    metrics: Arc<[EpisodeMetric]>,
    values: Vec<Accumulator>,
    lanes: Vec<Lane>,
}

impl VectorEpisodeMetrics {
    /// Build a vector observer with one lane per worker.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `metrics` is empty, has more than
    /// [`MAX_EPISODE_METRICS`] entries or repeats a name, when `num_envs` is zero, or when
    /// `num_envs * metrics.len()` exceeds [`MAX_EPISODE_METRIC_ACCUMULATORS`].
    pub fn new(num_envs: usize, metrics: Vec<EpisodeMetric>) -> Result<Self> {
        let metrics = catalog(metrics)?;
        let slots = num_envs
            .checked_mul(metrics.len())
            .ok_or_else(|| invalid("vector episode metric slot count overflow"))?;
        if num_envs == 0 || slots > MAX_EPISODE_METRIC_ACCUMULATORS {
            return Err(invalid(
                "vector episode metric accumulator budget exceeded or worker count is zero",
            ));
        }
        Ok(Self {
            metrics,
            values: vec![Accumulator::default(); slots],
            lanes: vec![Lane::default(); num_envs],
        })
    }

    /// Returns the fixed number of worker lanes tracked by this observer.
    #[must_use]
    pub fn num_envs(&self) -> usize {
        self.lanes.len()
    }

    /// Current values of one lane.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `worker` is not below [`Self::num_envs`].
    pub fn summary(&self, worker: usize) -> Result<EpisodeMetricSummary> {
        let lane = *self
            .lanes
            .get(worker)
            .ok_or_else(|| invalid("episode metric worker index is outside vector width"))?;
        let start = worker * self.metrics.len();
        Ok(EpisodeMetricSummary::new(
            &self.metrics,
            &self.values[start..start + self.metrics.len()],
            lane,
        ))
    }

    fn validate_width(&self, width: usize) -> Result<()> {
        if width != self.num_envs() {
            return Err(invalid("vector episode metric worker count changed"));
        }
        Ok(())
    }

    /// Clear only lanes selected by a successful provider reset, preserving other partial episodes.
    /// A rejected width/mask/Info structure leaves all state untouched.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `env.num_envs()` differs from this
    /// observer's width, or [`VectorResetReturn::validate_structure`] rejects `reset`.
    pub fn record_reset<V: VectorEnv>(
        &mut self,
        env: &V,
        reset: &VectorResetReturn<V>,
    ) -> Result<()> {
        self.validate_width(env.num_envs())?;
        reset.validate_structure(self.num_envs())?;
        for (index, was_reset) in reset.reset_mask.iter().copied().enumerate() {
            if was_reset {
                self.lanes[index] = Lane::default();
                let start = index * self.metrics.len();
                self.values[start..start + self.metrics.len()].fill(Accumulator::default());
            }
        }
        Ok(())
    }

    /// Observe one whole returned vector batch before handing it to a recorder.
    ///
    /// Every selected value, counter, sum and output-key collision is admitted before any lane
    /// or Info changes. This is observer atomicity, not rollback of an already-stepped provider.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`], leaving every lane and Info unchanged, when
    /// `env.num_envs()` differs from this observer's width; the step return fails structural
    /// validation or holds a worker step kind impossible under `env.auto_reset_mode()`; a lane
    /// that already completed is stepped again without a reset, or its step counter would
    /// overflow; a finishing worker's transition Info already holds [`EPISODE_METRICS_KEY`]; a
    /// selected reward cannot be represented as a finite `f64`; or
    /// a selected sample is invalid (a required Info value is missing or Null, an Info path traverses
    /// a non-map value, or a present value is not a finite `F64`, a `Bool`, or an `I64`/`U64`
    /// exactly representable as `f64`; a selected reward must be finite), or an accumulated sum,
    /// mean or count would become non-finite or overflow.
    ///
    /// # Panics
    ///
    /// Does not panic: the internal `expect` on publishing a summary is unreachable, because the
    /// worker index and both Info widths are validated before anything is committed.
    pub fn record_step<V: VectorEnv>(
        &mut self,
        env: &V,
        step: &mut VectorStepReturn<V>,
    ) -> Result<()> {
        self.validate_width(env.num_envs())?;
        let width = self.num_envs();
        let mut values = self.values.clone();
        let mut lanes = self.lanes.clone();
        let mut payloads = Vec::new();
        step.for_each_worker_step_in_mode(width, env.auto_reset_mode(), |index, worker| {
            let start = index * self.metrics.len();
            let lane_values = &mut values[start..start + self.metrics.len()];
            if let Some(source) = worker.transition_info_source() {
                let info = match source {
                    VectorStepInfoSource::Infos => &step.infos,
                    VectorStepInfoSource::FinalInfos => &step.final_infos,
                };
                if worker.done()
                    && info
                        .get(EPISODE_METRICS_KEY)
                        .and_then(|column| column[index].as_ref())
                        .is_some()
                {
                    return Err(invalid(
                        "vector transition Info already contains episode_metrics",
                    ));
                }
                lanes[index] = lanes[index].next(worker.done())?;
                let reward = selected_reward(&self.metrics, step.rewards[index])?;
                update(&self.metrics, lane_values, reward, |key| {
                    info.get(key).and_then(|column| column[index].as_ref())
                })?;
                if worker.done() {
                    payloads.push((
                        index,
                        source,
                        EpisodeMetricSummary::new(&self.metrics, lane_values, lanes[index])
                            .payload(),
                    ));
                }
            }
            if worker.records_reset() {
                lanes[index] = Lane::default();
                lane_values.fill(Accumulator::default());
            }
            Ok(())
        })?;
        for (index, source, payload) in payloads {
            let info = match source {
                VectorStepInfoSource::Infos => &mut step.infos,
                VectorStepInfoSource::FinalInfos => &mut step.final_infos,
            };
            let mut entry = Info::new();
            entry.insert(EPISODE_METRICS_KEY, payload);
            info.insert_worker_info(index, entry)
                .expect("worker index and Info width were validated before commit");
        }
        self.values = values;
        self.lanes = lanes;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_counts_and_lengths_reject_before_wrapping() {
        let accumulator = Accumulator {
            count: u64::MAX,
            value: 1.0,
        };
        for reduction in [
            MetricReduction::Sum,
            MetricReduction::Mean,
            MetricReduction::Min,
            MetricReduction::Max,
            MetricReduction::Last,
        ] {
            assert!(accumulator.observed(1.0, reduction).is_err());
        }
        assert!(
            Lane {
                length: u64::MAX,
                complete: false
            }
            .next(false)
            .is_err()
        );
    }
}
