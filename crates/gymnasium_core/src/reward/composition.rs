use std::collections::{BTreeMap, BTreeSet};

use super::{RewardTerm, primitives};
use crate::env::{MAX_DIAGNOSTIC_NAME_BYTES, validate_diagnostic_name};
use crate::{GymnasiumError, Info, InfoValue, Result, RewardRange};

/// Maximum components in one immutable reward catalog.
pub const MAX_REWARD_COMPONENTS: usize = 256;
/// Maximum ASCII bytes in a component name, matching `[a-z][a-z0-9_]*`.
pub const MAX_REWARD_NAME_BYTES: usize = MAX_DIAGNOSTIC_NAME_BYTES;
/// Optional diagnostic key written by [`RewardOutcome::write_info`].
pub const REWARD_BREAKDOWN_KEY: &str = "reward_breakdown";

/// Which actual transitions receive a component's contribution.
///
/// Timing never infers success, physical time or autoreset state. A caller must not evaluate
/// synthetic reset outputs as transitions, or repeatedly evaluate an already-ended episode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RewardTiming {
    /// Every actual transition, including the final transition.
    EveryStep,
    /// Only when `terminated` is true; a timeout alone does not activate this term.
    OnTermination,
    /// When either `terminated` or `truncated` is true, once even if both are true.
    OnEpisodeEnd,
}

impl RewardTiming {
    const fn active(self, terminated: bool, truncated: bool) -> bool {
        match self {
            Self::EveryStep => true,
            Self::OnTermination => terminated,
            Self::OnEpisodeEnd => terminated || truncated,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::EveryStep => "every_step",
            Self::OnTermination => "on_termination",
            Self::OnEpisodeEnd => "on_episode_end",
        }
    }
}

/// Static scaling applied to weighted contributions before their ordered sum.
///
/// These modes do not update running statistics or subtract a baseline. Bounds use the sum of
/// each term's maximum absolute bound, avoiding denominators that depend on cancellation.
/// All-zero bounds use divisor one. Floating-point results are subject to ordinary rounding.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum RewardNormalization {
    /// Preserve the weighted contributions.
    #[default]
    None,
    /// Divide all contributions by their combined per-step magnitude bound.
    PerStepBound,
    /// Divide all contributions by `dense_bound * max_steps + event_bound`.
    ///
    /// The undiscounted episode magnitude is bounded by one only if the caller evaluates at
    /// most `max_steps` actual transitions and at most one final transition. Early termination
    /// does not rescale earlier rewards. This stateless helper does not enforce the horizon.
    EpisodeBound {
        /// Episode horizon in reward evaluations; must be positive.
        max_steps: u32,
    },
    /// Divide every-step contributions by `max_steps`, leaving event terms unchanged.
    ///
    /// This changes the relative weighting of dense and event terms; it is not a
    /// policy-invariant transformation. The horizon counts evaluations, not seconds or
    /// [`crate::ELAPSED_STEPS_KEY`] sub-steps, and must be positive.
    DenseHorizon {
        /// Episode horizon in reward evaluations; must be positive.
        max_steps: u32,
    },
}

impl RewardNormalization {
    fn divisors(self, dense_bound: f64, event_bound: f64) -> Result<(f64, f64)> {
        let nonzero = |bound: f64| if bound == 0.0 { 1.0 } else { bound };
        match self {
            Self::None => Ok((1.0, 1.0)),
            Self::PerStepBound => {
                let bound = nonzero(finite_sum(
                    dense_bound,
                    event_bound,
                    "reward magnitude bound",
                )?);
                Ok((bound, bound))
            }
            Self::EpisodeBound { max_steps } => {
                let horizon = horizon(max_steps)?;
                let bound = nonzero(finite_sum(
                    dense_bound * horizon,
                    event_bound,
                    "episode reward magnitude bound",
                )?);
                Ok((bound, bound))
            }
            Self::DenseHorizon { max_steps } => Ok((horizon(max_steps)?, 1.0)),
        }
    }
}

fn horizon(max_steps: u32) -> Result<f64> {
    if max_steps == 0 {
        return Err(GymnasiumError::ValueError(
            "reward horizon must be positive".to_owned(),
        ));
    }
    Ok(f64::from(max_steps))
}

/// One named, weighted term and its explicit activation timing.
///
/// Names contain 1–64 ASCII bytes matching `[a-z][a-z0-9_]*`. Names are diagnostic labels,
/// never a source of activation semantics. A composer additionally requires names to be unique.
#[derive(Clone, Debug, PartialEq)]
pub struct RewardComponent {
    name: String,
    term: RewardTerm,
    timing: RewardTiming,
}

impl RewardComponent {
    /// Name one validated term and fix its activation timing.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `name` does not match `[a-z][a-z0-9_]*` within
    /// [`MAX_REWARD_NAME_BYTES`] bytes.
    pub fn new(name: impl Into<String>, term: RewardTerm, timing: RewardTiming) -> Result<Self> {
        let name = name.into();
        validate_diagnostic_name(&name)?;
        Ok(Self { name, term, timing })
    }

    /// Returns the component's diagnostic name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the weighted reward term.
    #[must_use]
    pub const fn term(&self) -> &RewardTerm {
        &self.term
    }

    /// Returns the transitions on which this component is active.
    #[must_use]
    pub const fn timing(&self) -> RewardTiming {
        self.timing
    }

    fn interval(&self, divisor: f64) -> (f64, f64) {
        let range = self.term.range();
        // Validated RewardTerm always has finite, present bounds.
        let mut min = range.min.expect("reward term lower bound") / divisor;
        let mut max = range.max.expect("reward term upper bound") / divisor;
        if self.timing != RewardTiming::EveryStep {
            min = min.min(0.0);
            max = max.max(0.0);
        }
        (min, max)
    }
}

/// Immutable, bounded catalog of named host reward terms.
///
/// Inputs and contributions follow constructor order, including inactive or zero-weight terms.
/// Names never reorder floating-point sums. All values must be finite; inactive terms skip their
/// transform after input validation. Construction rejects unrepresentable magnitude bounds even
/// when particular signed terms could cancel. Nothing changes an environment's default reward.
///
/// ```
/// use gymnasium_core::reward::{
///     RewardComponent, RewardComposer, RewardNormalization, RewardShape, RewardTerm, RewardTiming,
/// };
/// let reward = RewardComposer::new(vec![
///     RewardComponent::new("tracking", RewardTerm::new(2.0, RewardShape::Gaussian { scale: 1.0 })?,
///         RewardTiming::EveryStep)?,
///     RewardComponent::new("bonus", RewardTerm::new(1.0, RewardShape::Constant)?,
///         RewardTiming::OnTermination)?,
/// ], RewardNormalization::DenseHorizon { max_steps: 100 })?;
/// assert_eq!(reward.evaluate(&[0.0, 0.0], false, false)?, 0.02);
/// let outcome = reward.evaluate_detailed(&[0.0, 0.0], true, false)?;
/// assert_eq!(outcome.raw_total(), 3.0);
/// assert_eq!(outcome.total(), 1.02);
/// let mut info = gymnasium_core::Info::new();
/// outcome.write_info(&mut info)?; // Optional; no metadata is emitted by evaluate itself.
/// # Ok::<(), gymnasium_core::GymnasiumError>(())
/// ```
#[derive(Clone, Debug)]
pub struct RewardComposer {
    components: Vec<RewardComponent>,
    normalization: RewardNormalization,
    dense_divisor: f64,
    event_divisor: f64,
    raw_range: RewardRange,
    range: RewardRange,
}

impl RewardComposer {
    /// Build an immutable catalog and precompute its normalization divisors and ranges.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `components` is empty or has more than
    /// [`MAX_REWARD_COMPONENTS`] entries, two components share a name, a
    /// [`RewardNormalization::EpisodeBound`] or [`RewardNormalization::DenseHorizon`] horizon is
    /// zero, or a summed magnitude bound, normalization bound or range endpoint is not finite.
    pub fn new(
        components: Vec<RewardComponent>,
        normalization: RewardNormalization,
    ) -> Result<Self> {
        if components.is_empty() || components.len() > MAX_REWARD_COMPONENTS {
            return Err(GymnasiumError::ValueError(format!(
                "reward catalog must contain 1–{MAX_REWARD_COMPONENTS} components"
            )));
        }
        let mut names = BTreeSet::new();
        let mut dense_bound = 0.0;
        let mut event_bound = 0.0;
        for component in &components {
            if !names.insert(component.name.as_str()) {
                return Err(GymnasiumError::ValueError(format!(
                    "duplicate reward component: {}",
                    component.name
                )));
            }
            let (min, max) = component.interval(1.0);
            let bound = min.abs().max(max.abs());
            let target = if component.timing == RewardTiming::EveryStep {
                &mut dense_bound
            } else {
                &mut event_bound
            };
            *target = finite_sum(*target, bound, "reward magnitude bound")?;
        }
        finite_sum(dense_bound, event_bound, "reward magnitude bound")?;
        let (dense_divisor, event_divisor) = normalization.divisors(dense_bound, event_bound)?;
        let raw_range = catalog_range(&components, 1.0, 1.0)?;
        let range = catalog_range(&components, dense_divisor, event_divisor)?;
        Ok(Self {
            components,
            normalization,
            dense_divisor,
            event_divisor,
            raw_range,
            range,
        })
    }

    /// Weighted terms in evaluation order.
    #[must_use]
    pub fn components(&self) -> &[RewardComponent] {
        &self.components
    }

    /// Scaling applied to the summed terms.
    #[must_use]
    pub const fn normalization(&self) -> RewardNormalization {
        self.normalization
    }

    /// Conservative weighted, unnormalized per-step interval, including inactive events' zero.
    #[must_use]
    pub const fn raw_range(&self) -> RewardRange {
        self.raw_range
    }

    /// Conservative normalized per-step interval; independent endpoints need not be attainable.
    #[must_use]
    pub const fn range(&self) -> RewardRange {
        self.range
    }

    /// Evaluate one actual transition without allocating successful-call storage.
    ///
    /// Requires exactly one finite metric per component. A constant still needs a finite
    /// placeholder. Errors leave the immutable catalog reusable. Flags describe the transition
    /// before any autoreset; no term is evaluated for a synthetic reset output.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `values.len()` differs from the component
    /// count, any value is not finite (including for inactive terms), an active term's
    /// [`RewardTerm::evaluate`] fails, or the raw or normalized running total becomes non-finite.
    pub fn evaluate(&self, values: &[f64], terminated: bool, truncated: bool) -> Result<f64> {
        self.evaluate_with(values, terminated, truncated, |_, _, _, _| {})
            .map(|(_, total)| total)
    }

    /// Evaluate a transition and allocate an owned, bounded diagnostic breakdown.
    ///
    /// # Errors
    ///
    /// Same conditions as [`Self::evaluate`].
    pub fn evaluate_detailed(
        &self,
        values: &[f64],
        terminated: bool,
        truncated: bool,
    ) -> Result<RewardOutcome> {
        let mut contributions = Vec::with_capacity(self.components.len());
        let (raw_total, total) = self.evaluate_with(
            values,
            terminated,
            truncated,
            |component, active, raw, reward| {
                contributions.push(RewardContribution {
                    name: component.name.clone(),
                    timing: component.timing,
                    active,
                    raw,
                    reward,
                });
            },
        )?;
        Ok(RewardOutcome {
            raw_total,
            total,
            contributions,
        })
    }

    fn evaluate_with(
        &self,
        values: &[f64],
        terminated: bool,
        truncated: bool,
        mut visit: impl FnMut(&RewardComponent, bool, f64, f64),
    ) -> Result<(f64, f64)> {
        if values.len() != self.components.len() {
            return Err(GymnasiumError::ValueError(format!(
                "reward catalog expects {} metrics, received {}",
                self.components.len(),
                values.len()
            )));
        }
        for &value in values {
            primitives::finite(value, "reward component input")?;
        }
        let mut raw_total = 0.0;
        let mut total = 0.0;
        for (component, &value) in self.components.iter().zip(values) {
            let active = component.timing.active(terminated, truncated);
            let raw = if active {
                component.term.evaluate(value)?
            } else {
                0.0
            };
            let divisor = if component.timing == RewardTiming::EveryStep {
                self.dense_divisor
            } else {
                self.event_divisor
            };
            // Direct division also handles subnormal bounds without an infinite reciprocal.
            let reward = raw / divisor;
            raw_total = finite_sum(raw_total, raw, "raw reward total")?;
            total = finite_sum(total, reward, "normalized reward total")?;
            visit(component, active, raw, reward);
        }
        Ok((raw_total, total))
    }
}

fn finite_sum(left: f64, right: f64, label: &str) -> Result<f64> {
    let total = left + right;
    primitives::finite(total, label)?;
    Ok(total)
}

fn catalog_range(
    components: &[RewardComponent],
    dense_divisor: f64,
    event_divisor: f64,
) -> Result<RewardRange> {
    let mut min = 0.0;
    let mut max = 0.0;
    for component in components {
        let divisor = if component.timing == RewardTiming::EveryStep {
            dense_divisor
        } else {
            event_divisor
        };
        let (lower, upper) = component.interval(divisor);
        min = finite_sum(min, lower, "reward lower bound")?;
        max = finite_sum(max, upper, "reward upper bound")?;
    }
    Ok(RewardRange {
        min: Some(min),
        max: Some(max),
    })
}

/// One evaluated component. Raw and reward values are zero when its timing is inactive.
///
/// `active` describes timing, not nonzero weight or success. Even a disabled every-step term
/// is active on every actual transition, with a zero contribution.
#[derive(Clone, Debug, PartialEq)]
pub struct RewardContribution {
    name: String,
    timing: RewardTiming,
    active: bool,
    raw: f64,
    reward: f64,
}

impl RewardContribution {
    /// Returns the component's diagnostic name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    /// Returns the component's configured activation timing.
    #[must_use]
    pub const fn timing(&self) -> RewardTiming {
        self.timing
    }
    /// Reports whether timing activated this component for the transition.
    #[must_use]
    pub const fn active(&self) -> bool {
        self.active
    }
    /// Weighted contribution before static normalization.
    #[must_use]
    pub const fn raw(&self) -> f64 {
        self.raw
    }
    /// Contribution after static normalization.
    #[must_use]
    pub const fn reward(&self) -> f64 {
        self.reward
    }
}

/// Owned diagnostics from one successful detailed evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct RewardOutcome {
    raw_total: f64,
    total: f64,
    contributions: Vec<RewardContribution>,
}

impl RewardOutcome {
    /// Returns the sum of contributions before static normalization.
    #[must_use]
    pub const fn raw_total(&self) -> f64 {
        self.raw_total
    }
    /// Returns the sum of contributions after static normalization.
    #[must_use]
    pub const fn total(&self) -> f64 {
        self.total
    }
    /// Contributions in catalog order, including zero/inactive entries.
    #[must_use]
    pub fn contributions(&self) -> &[RewardContribution] {
        &self.contributions
    }

    /// Attach diagnostics explicitly, refusing to overwrite an existing [`REWARD_BREAKDOWN_KEY`].
    ///
    /// Version 1 is an Info map with `version: U64(1)`, `raw_total: F64`, `total: F64` and
    /// `terms: Map`. Each named term maps to `timing: String`, `active: Bool`, `raw: F64` and
    /// `reward: F64`. Timing strings are `every_step`, `on_termination`, `on_episode_end`.
    /// Map iteration is sorted by name; sums were computed in catalog order. Values are finite.
    ///
    /// This optional payload uses the existing Info/dataset format. It emits no operational
    /// telemetry. On vector paths attach it to the actual scalar step before autoreset, so the
    /// vector layer can route terminal diagnostics to final info. Recording requires an Info
    /// filter that includes this key; existing recorder byte/element budgets still apply.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`], leaving `info` unchanged, when it already contains
    /// [`REWARD_BREAKDOWN_KEY`].
    pub fn write_info(&self, info: &mut Info) -> Result<()> {
        if info.contains_key(REWARD_BREAKDOWN_KEY) {
            return Err(GymnasiumError::ValueError(format!(
                "info already contains {REWARD_BREAKDOWN_KEY}"
            )));
        }
        let terms = self
            .contributions
            .iter()
            .map(|term| {
                let fields = BTreeMap::from([
                    (
                        "timing".to_owned(),
                        InfoValue::String(term.timing.label().to_owned()),
                    ),
                    ("active".to_owned(), InfoValue::Bool(term.active)),
                    ("raw".to_owned(), InfoValue::F64(term.raw)),
                    ("reward".to_owned(), InfoValue::F64(term.reward)),
                ]);
                (term.name.clone(), InfoValue::Map(fields))
            })
            .collect::<BTreeMap<_, _>>();
        let fields = BTreeMap::from([
            ("version".to_owned(), InfoValue::U64(1)),
            ("raw_total".to_owned(), InfoValue::F64(self.raw_total)),
            ("total".to_owned(), InfoValue::F64(self.total)),
            ("terms".to_owned(), InfoValue::Map(terms)),
        ]);
        info.insert(REWARD_BREAKDOWN_KEY, fields);
        Ok(())
    }
}
