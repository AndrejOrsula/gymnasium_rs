//! Per-field distributions over an environment's parameters, and the sampler that draws them.
//!
//! Sampling and design live OUTSIDE the environment. An environment knows what levels it will
//! accept; it has no opinion about which ones are worth visiting, and building that opinion into
//! it would make every consumer inherit one loop's curriculum. This module is the opinion, kept
//! separate and handed in.
//!
//! A draw is never silently repaired. Every sampled field goes through the schema's per-field
//! domain check and then the owner's cross-field `validate`, and a violation is an error. A
//! sampler that clamped instead would hand back a level the caller did not ask for and did not
//! know it got, which is the failure mode this whole contract exists to prevent.

use std::sync::Arc;

use rand::{RngExt, SeedableRng, rngs::ChaCha12Rng};

use crate::{EnvParams, GymnasiumError, ParamKind, ParamSchema, Result, Scale};

/// Reproducible generator owned by parameter samplers.
///
/// This is deliberately separate from native environment RNGs. ChaCha12
/// exposes a serialized state, so a candidate and its stream position can be
/// staged before a reset or parameter write crosses into provider code.
pub type SamplerRng = ChaCha12Rng;

// An implementation limit on materialized defaults, not on supported integer ranges. Wider
// ranges retain just two ranks in a pure callback. Explicit caller-owned Choice vectors remain
// unchanged.
const MAX_ENUMERATED_DEFAULT_CHOICES: u64 = 4_096;
const EXACT_INTEGER_PREFIX: u64 = 1 << 53;
const EXACT_INTEGER_PREFIX_BITS: u64 = (EXACT_INTEGER_PREFIX as f64).to_bits();

/// The distribution one parameter is drawn from.
#[derive(Clone)]
pub enum ParamDistribution {
    /// Always this value. Useful for pinning one field while others vary.
    Fixed(f64),
    /// Uniform over `[low, high)`.
    Uniform {
        /// Inclusive lower bound.
        low: f64,
        /// Exclusive upper bound.
        high: f64,
    },
    /// Uniform in the log domain over `[low, high)`, for fields whose useful range spans orders
    /// of magnitude. Both bounds must be strictly positive. Floating-point rounding outside
    /// this output interval rejects the draw without advancing the sampler RNG.
    LogUniform {
        /// Inclusive lower bound, strictly positive.
        low: f64,
        /// Exclusive upper bound, strictly positive.
        high: f64,
    },
    /// Uniform over an explicit set. This is how an `I64` or `Bool` field is randomized, since a
    /// continuous draw would have to be rounded and the rounding rule is not this module's to
    /// invent.
    Choice(Vec<f64>),
    /// A caller-supplied draw, given the sampler's own generator so it stays inside the same
    /// reproducible stream. Callbacks should be pure and deterministic with respect to that
    /// generator; external side effects and state changes cannot be rolled back on rejection.
    Custom(Arc<dyn Fn(&mut SamplerRng) -> f64 + Send + Sync>),
}

impl std::fmt::Debug for ParamDistribution {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fixed(value) => write!(formatter, "Fixed({value})"),
            Self::Uniform { low, high } => write!(formatter, "Uniform({low}, {high})"),
            Self::LogUniform { low, high } => write!(formatter, "LogUniform({low}, {high})"),
            Self::Choice(values) => write!(formatter, "Choice({values:?})"),
            Self::Custom(_) => formatter.write_str("Custom(<closure>)"),
        }
    }
}

impl ParamDistribution {
    /// The distribution a field's own declaration implies: its default range, on its own scale.
    ///
    /// This source-compatible constructor defers invalid declarations to sampling by returning
    /// an empty Choice. Prefer [`Self::try_from_field`] for an immediate, descriptive error.
    /// Wide integer ranges use a bounded representation rather than a vector of every value.
    #[must_use]
    pub fn from_field(field: &crate::ParamField) -> Self {
        Self::try_from_field(field).unwrap_or_else(|_| Self::Choice(Vec::new()))
    }

    /// Build a validated default distribution without allocating an unbounded list of values.
    ///
    /// Singleton float ranges are Fixed; other floats use the usual half-open Uniform or
    /// LogUniform range. Bool and I64 support is the set of exactly representable values inside
    /// the closed default range, with equal probability per distinct value. Fractional integer
    /// endpoints round inward. This can reject a range containing no value of the declared kind.
    ///
    /// Integer ranges enumerate at most 4,096 choices; larger ones use an equivalent indexed
    /// draw in a pure Custom callback. The usize index stream is preserved when the count fits
    /// usize; wider counts use u64 indices. Large integers are never silently rounded into
    /// duplicate choices. No callback runs or randomness is consumed during construction.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] if the field declaration is
    /// invalid (non-finite or crossed domain or default range, a default range
    /// outside the domain, a `Log` field without a strictly positive domain, a
    /// `Bool` field whose domain is not `[0, 1]`, or a default failing
    /// [`ParamField::check`](crate::ParamField::check)). Returns
    /// [`GymnasiumError::ValueError`] if an `I64` default range contains no exactly
    /// representable `i64`, or if the resulting distribution is unusable, such as a
    /// `Bool` default range containing neither `0` nor `1`.
    ///
    /// # Panics
    ///
    /// Does not panic in practice: the `expect` calls assert that enumerated
    /// offsets (fewer than 4,096) and drawn integer offsets stay within the
    /// admitted `i64` rank span, which the range checks above establish.
    pub fn try_from_field(field: &crate::ParamField) -> Result<Self> {
        field.validate_definition()?;
        let (low, high) = field.default_range;
        let distribution = match field.kind {
            ParamKind::F64 if low == high => Self::Fixed(low),
            ParamKind::F64 if matches!(field.scale, Scale::Log) => Self::LogUniform { low, high },
            ParamKind::F64 => Self::Uniform { low, high },
            ParamKind::I64 => {
                // 2^63 itself is outside i64, although `i64::MAX as f64` rounds to it.
                let low = low.ceil().max(i64::MIN as f64);
                let high = high.floor().min((-(i64::MIN as f64)).next_down());
                if low > high {
                    return Err(GymnasiumError::ValueError(format!(
                        "parameter `{}` default range contains no exactly representable i64 value",
                        field.name
                    )));
                }
                field.check(low)?;
                field.check(high)?;
                let first = integer_rank(low);
                let last = integer_rank(high);
                // All valid ranks lie within ±(2^53 + 10 * 2^52), so this cannot overflow i64.
                let count = (last - first + 1) as u64;
                if count <= MAX_ENUMERATED_DEFAULT_CHOICES {
                    Self::Choice(
                        (0..count)
                            .map(|offset| {
                                integer_from_rank(
                                    first
                                        + i64::try_from(offset)
                                            .expect("enumerated default offset fits i64"),
                                )
                            })
                            .collect(),
                    )
                } else if let Ok(count) = usize::try_from(count) {
                    Self::Custom(Arc::new(move |rng| {
                        let offset = i64::try_from(rng.random_range(0..count))
                            .expect("admitted integer rank span fits i64");
                        integer_from_rank(first + offset)
                    }))
                } else {
                    Self::Custom(Arc::new(move |rng| {
                        let offset = i64::try_from(rng.random_range(0..count))
                            .expect("admitted integer rank span fits i64");
                        integer_from_rank(first + offset)
                    }))
                }
            }
            ParamKind::Bool => Self::Choice(
                [0.0, 1.0]
                    .into_iter()
                    .filter(|value| (low..=high).contains(value))
                    .collect(),
            ),
        };
        distribution.validate_distribution().map_err(|error| {
            GymnasiumError::ValueError(format!(
                "parameter `{}` has an unusable default distribution: {error}",
                field.name
            ))
        })?;
        Ok(distribution)
    }

    fn validate_distribution(&self) -> Result<()> {
        let valid = match self {
            Self::Fixed(value) => value.is_finite(),
            Self::Uniform { low, high } => {
                low.is_finite() && high.is_finite() && low < high && (high - low).is_finite()
            }
            Self::LogUniform { low, high } => {
                low.is_finite()
                    && high.is_finite()
                    && *low > 0.0
                    && low < high
                    && low.ln() < high.ln()
            }
            Self::Choice(values) => {
                !values.is_empty() && values.iter().all(|value| value.is_finite())
            }
            Self::Custom(_) => true,
        };
        if !valid {
            return Err(GymnasiumError::ValueError(
                "parameter distribution needs finite values and a nonempty representable range"
                    .to_string(),
            ));
        }
        Ok(())
    }

    fn draw(&self, rng: &mut SamplerRng) -> Result<f64> {
        let value = match self {
            Self::Fixed(value) => *value,
            Self::Uniform { low, high } => rng.random_range(*low..*high),
            Self::LogUniform { low, high } => rng.random_range(low.ln()..high.ln()).exp(),
            Self::Choice(values) => values[rng.random_range(0..values.len())],
            Self::Custom(draw) => draw(rng),
        };
        if !value.is_finite() {
            return Err(GymnasiumError::ValueError(
                "parameter distribution produced a non-finite value".to_string(),
            ));
        }
        if let Self::Uniform { low, high } | Self::LogUniform { low, high } = self
            && !(*low..*high).contains(&value)
        {
            return Err(GymnasiumError::ValueError(format!(
                "parameter distribution produced {value} outside its interval [{low}, {high})"
            )));
        }
        Ok(value)
    }
}

/// Rank exactly representable integer f64 values without gaps. Above 2^53 every successive f64
/// bit pattern is integral; below it the integers themselves are consecutive. Reflection makes
/// the mapping monotone across negative values and zero. Callers first enforce the i64 domain.
fn integer_rank(value: f64) -> i64 {
    let magnitude = value.abs();
    let rank = if magnitude <= EXACT_INTEGER_PREFIX as f64 {
        magnitude as u64
    } else {
        EXACT_INTEGER_PREFIX + magnitude.to_bits() - EXACT_INTEGER_PREFIX_BITS
    };
    let rank = i64::try_from(rank).expect("admitted integer rank fits i64");
    if value < 0.0 { -rank } else { rank }
}

fn integer_from_rank(rank: i64) -> f64 {
    let magnitude = rank.unsigned_abs();
    let value = if magnitude <= EXACT_INTEGER_PREFIX {
        magnitude as f64
    } else {
        f64::from_bits(EXACT_INTEGER_PREFIX_BITS + magnitude - EXACT_INTEGER_PREFIX)
    };
    if rank < 0 { -value } else { value }
}

/// Draws whole parameter sets for one environment type.
///
/// Fields with no declared distribution keep the base value they came in with, so a sampler is a
/// partial description of a randomization and not a demand to specify every field.
pub struct ParamSampler<P: EnvParams> {
    entries: Vec<(usize, ParamDistribution)>,
    marker: std::marker::PhantomData<fn() -> P>,
}

impl<P: EnvParams> Default for ParamSampler<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: EnvParams> Clone for ParamSampler<P> {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            marker: std::marker::PhantomData,
        }
    }
}

impl<P: EnvParams> std::fmt::Debug for ParamSampler<P> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let schema = P::schema();
        formatter
            .debug_map()
            .entries(
                self.entries
                    .iter()
                    .map(|(index, dist)| (schema.fields()[*index].name, dist)),
            )
            .finish()
    }
}

impl<P: EnvParams> ParamSampler<P> {
    /// An empty sampler: it draws nothing and leaves every field at its base value.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            marker: std::marker::PhantomData,
        }
    }

    /// Randomize one field.
    ///
    /// The name may be canonical or an alias. A `Static` field is refused here rather than at the
    /// first draw, because a sampler that cannot be used is worth reporting when it is built.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `name` is neither a field name nor
    /// an alias in `P`'s schema, or if the field is not dynamically mutable. The
    /// distribution itself is validated only when sampling.
    pub fn with(mut self, name: &str, distribution: ParamDistribution) -> Result<Self> {
        let schema = P::schema();
        let index = schema.index_of(name).ok_or_else(|| {
            GymnasiumError::ValueError(format!("unknown parameter `{name}` for this schema"))
        })?;
        let field = &schema.fields()[index];
        if !field.mutability.is_dynamic() {
            return Err(GymnasiumError::ValueError(format!(
                "parameter `{}` is static and cannot be randomized: it defines a published \
                 space, shape, or spec that must not change for a constructed environment",
                field.name
            )));
        }
        self.entries.retain(|(existing, _)| *existing != index);
        self.entries.push((index, distribution));
        self.entries.sort_by_key(|(index, _)| *index);
        Ok(self)
    }

    /// Randomize every dynamic field over its own declared default range.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] if `P`'s schema fails
    /// [`ParamSchema::validate_schema`], and propagates errors from
    /// [`ParamDistribution::try_from_field`] for any dynamic field.
    pub fn over_default_ranges() -> Result<Self> {
        let schema = P::schema();
        schema.validate_schema()?;
        let mut sampler = Self::new();
        for field in schema.fields() {
            if field.mutability.is_dynamic() {
                sampler = sampler.with(field.name, ParamDistribution::try_from_field(field)?)?;
            }
        }
        Ok(sampler)
    }

    /// Whether this sampler draws anything at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The fields this sampler draws, in schema order.
    #[must_use]
    pub fn field_names(&self) -> Vec<&'static str> {
        let schema: ParamSchema = P::schema();
        self.entries
            .iter()
            .map(|(index, _)| schema.fields()[*index].name)
            .collect()
    }

    /// Draw one parameter set, starting from `base`.
    ///
    /// Draw order is schema order, so the same generator state yields the same level regardless
    /// of the order the distributions were declared in. The generator state is staged and is
    /// published only after the complete candidate passes validation. A rejected draw therefore
    /// leaves the caller's [`SamplerRng`] unchanged. A custom callback's external side effects
    /// cannot be rolled back.
    /// Retrying a rejected draw with the same distribution and RNG repeats the rejection;
    /// callers must change the request or deliberately choose another stream position.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if any configured distribution is
    /// invalid (non-finite values, an empty `Choice`, or an empty or
    /// unrepresentable range), a draw is non-finite or falls outside its
    /// `Uniform`/`LogUniform` interval, `base` yields too few values, or
    /// [`EnvParams::to_values`], a `Custom` callback, or reconstruction panics.
    /// Propagates errors from [`EnvParams::from_values_checked`] for the sampled
    /// values. `rng` is unchanged on every error.
    pub fn sample(&self, base: &P, rng: &mut SamplerRng) -> Result<P> {
        let mut staged = SamplerRng::deserialize_state(&rng.serialize_state());
        let params = self.sample_staged(base, &mut staged)?;
        *rng = staged;
        Ok(params)
    }

    /// [`Self::sample`] without its own staging copy: `rng` advances in place even when the
    /// draw is rejected. Only for callers that already draw from a staged stream and discard it
    /// on any error, so the published stream matches [`Self::sample`] exactly.
    pub(crate) fn sample_staged(&self, base: &P, rng: &mut SamplerRng) -> Result<P> {
        // Admit every distribution before any field consumes randomness.
        for (_, distribution) in &self.entries {
            distribution.validate_distribution()?;
        }
        let mut values =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| base.to_values())).map_err(
                |_| {
                    GymnasiumError::ValueError(
                        "parameter provider panicked while preparing base values".to_string(),
                    )
                },
            )?;
        for (index, distribution) in &self.entries {
            let draw =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| distribution.draw(rng)))
                    .map_err(|_| {
                        GymnasiumError::ValueError(
                            "parameter distribution callback panicked".to_string(),
                        )
                    })??;
            let Some(value) = values.get_mut(*index) else {
                return Err(GymnasiumError::ValueError(format!(
                    "parameter provider returned too few base values for sampled field index {index}"
                )));
            };
            *value = draw;
        }
        // Per-field domains, then the owner's cross-field rule. A rejection is an error: a
        // sampler that repaired the draw would hand back a level nobody asked for.
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            P::from_values_checked(&values)
        }))
        .map_err(|_| {
            GymnasiumError::ValueError(
                "parameter provider panicked while reconstructing sampled values".to_string(),
            )
        })?
    }
}

/// Derive the sampler's generator seed from the environment's reset seed.
///
/// The sampler must not consume the environment's own stream, or turning randomization on would
/// move the initial-state draws and every seeded comparison against an unwrapped environment
/// would fail for a reason that has nothing to do with the parameters. Mixing with the 64-bit
/// golden-ratio constant is the same trick `SplitMix64` uses to decorrelate adjacent seeds.
#[must_use]
pub fn derived_sampler_seed(seed: u64) -> u64 {
    seed ^ 0x9E37_79B9_7F4A_7C15
}

/// A generator for a sampler, from an optional reset seed.
#[must_use]
pub fn sampler_rng(seed: Option<u64>) -> SamplerRng {
    seed.map_or_else(rand::make_rng::<SamplerRng>, |seed| {
        SamplerRng::seed_from_u64(derived_sampler_seed(seed))
    })
}
