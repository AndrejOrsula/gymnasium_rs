use crate::{
    GymnasiumError, Result,
    backend::{DType, TensorLike},
};
use std::borrow::Cow;

pub mod composite;
mod r#dyn;
pub mod flat;
pub mod fundamental;

pub use composite::{DictSpace, TupleSpace};
pub use r#dyn::DynSpaceSampleUniform;
pub use flat::{FlatElement, FlatSpace, flatdim, flatten, flatten_space, unflatten};
pub use fundamental::{
    AlphanumericSpace, BoxBounds, BoxSpace, DiscreteSpace, MultiBinarySpace, MultiDiscreteSpace,
    TextSpace,
};

pub(crate) fn tensor_values<A, T>(value: &T) -> std::result::Result<Vec<A>, String>
where
    A: DType,
    T: TensorLike<A>,
{
    value.to_vec().map_err(|err| err.to_string())
}

/// Reserve space for values produced by a public space operation without allowing an allocator
/// failure or capacity overflow to unwind the caller.
pub(crate) fn try_reserve_space<T>(capacity: usize, description: &str) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(|error| {
        GymnasiumError::ValueError(format!(
            "Cannot reserve {capacity} values for {description}: {error}"
        ))
    })?;
    Ok(values)
}

/// Absolute tolerance of the probability-sum check, matching `np.isclose`'s default `atol`.
const PROBABILITY_SUM_ATOL: f64 = 1e-8;
/// Relative tolerance of the probability-sum check, matching `np.isclose`'s default `rtol`.
const PROBABILITY_SUM_RTOL: f64 = 1e-5;

/// Validate a probability vector exactly as [`sample_probability`] would, without drawing.
///
/// Entries must be finite and lie in `[0, 1]`, and their sum must equal one within
/// Python Gymnasium's `np.isclose(sum, 1)` tolerance (`1e-8 + 1e-5`).
pub(crate) fn validate_probability(probabilities: &[f64], expected: usize) -> Result<()> {
    if probabilities.len() != expected {
        return Err(GymnasiumError::ValueError(format!(
            "probability length must be {expected}, got {}",
            probabilities.len()
        )));
    }
    if probabilities
        .iter()
        .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
    {
        return Err(GymnasiumError::ValueError(
            "probabilities must be finite values in [0, 1]".into(),
        ));
    }
    let sum: f64 = probabilities.iter().sum();
    if (sum - 1.0).abs() > PROBABILITY_SUM_ATOL + PROBABILITY_SUM_RTOL {
        return Err(GymnasiumError::ValueError(format!(
            "probabilities must sum to one within 1e-8 + 1e-5 (np.isclose), got {sum}"
        )));
    }
    Ok(())
}

/// Choose from a normalized probability vector, rejecting malformed inputs and
/// never returning a zero-probability entry.
pub(crate) fn sample_probability(
    probabilities: &[f64],
    expected: usize,
    rng: &mut rand::rngs::StdRng,
) -> Result<usize> {
    validate_probability(probabilities, expected)?;
    Ok(draw_probability(probabilities, rng))
}

/// Draw from a probability vector already accepted by [`validate_probability`].
///
/// Draws only when more than one entry has positive weight. The draw is scaled by the actual
/// sum, so a sum inside the tolerance but not exactly one never biases toward the last entry.
pub(crate) fn draw_probability(probabilities: &[f64], rng: &mut rand::rngs::StdRng) -> usize {
    use rand::RngExt;
    let mut positive = probabilities
        .iter()
        .enumerate()
        .filter(|(_, probability)| **probability > 0.0);
    let Some((only, _)) = positive.next() else {
        unreachable!("validated probabilities sum to one, so one entry is positive")
    };
    if positive.next().is_none() {
        return only;
    }
    let sum: f64 = probabilities.iter().sum();
    let mut draw = rng.random_range(0.0..sum);
    let mut last_positive = only;
    for (index, &probability) in probabilities.iter().enumerate() {
        if probability > 0.0 {
            last_positive = index;
            if draw < probability {
                return index;
            }
            draw -= probability;
        }
    }
    // Rounding in the running subtraction can leave `draw` just above the final weight.
    last_positive
}

/// Return an index selected uniformly from enabled entries, or zero for an
/// empty mask. Uses no allocation and draws only when multiple choices exist.
pub(crate) fn sample_mask(mask: &[bool], rng: &mut rand::rngs::StdRng) -> usize {
    use rand::RngExt;
    let count = mask.iter().filter(|allowed| **allowed).count();
    if count < 2 {
        return mask.iter().position(|allowed| *allowed).unwrap_or(0);
    }
    let mut selected = rng.random_range(0..count);
    for (index, allowed) in mask.iter().enumerate() {
        if *allowed {
            if selected == 0 {
                return index;
            }
            selected -= 1;
        }
    }
    unreachable!("selected mask index is below the enabled count")
}

/// Shared `check()` preamble: reject non-contiguous tensors, then read the values.
///
/// Callers run their (per-space) shape/rank check first, then call this to get the
/// flattened values or an early `SpaceCheck::Invalid` on `NonContiguous`/`TensorReadError`.
pub(crate) fn checked_tensor_values<A, T>(
    value: &T,
) -> std::result::Result<Cow<'_, [A]>, SpaceCheck>
where
    A: DType,
    T: TensorLike<A>,
{
    if !value.is_contiguous() {
        return Err(SpaceCheck::Invalid(SpaceCheckIssue::NonContiguous));
    }

    tensor_values(value)
        .map(Cow::Owned)
        .map_err(|reason| SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError { reason }))
}

/// Borrowed-view flavour of [`checked_tensor_values`]: rejects non-contiguous tensors, then runs
/// `check` over the tensor's values without an owned export whenever the backend offers a
/// borrowed host view.
///
/// `check` is `Fn` rather than `FnOnce` so it can be handed to
/// [`TensorLike::with_host_read`] by reference and still be reusable for the owned fallback taken
/// on `Ok(None)` (no sound borrowed path). A provider-detected aliasing conflict (`Err`) is
/// surfaced as `TensorReadError` — exactly like an owned export failure — and never silently
/// retried as a copy.
pub(crate) fn with_checked_tensor_values<A, T>(
    value: &T,
    check: impl Fn(&[A]) -> SpaceCheck,
) -> SpaceCheck
where
    A: DType,
    T: TensorLike<A>,
{
    if !value.is_contiguous() {
        return SpaceCheck::Invalid(SpaceCheckIssue::NonContiguous);
    }

    match value.with_host_read(&check) {
        Ok(Some(result)) => result,
        Ok(None) => match tensor_values(value) {
            Ok(values) => check(&values),
            Err(reason) => SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError { reason }),
        },
        Err(err) => SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
            reason: err.to_string(),
        }),
    }
}

/// The alphabet used by a text space.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TextAlphabet {
    /// ASCII letters and decimal digits.
    AsciiAlphanumeric,
}

/// Semantic identity for a space, with the dtype kept in the type parameter.
///
/// The default [`Space::semantics`] implementation uses only the tensor shape so existing
/// external implementations remain source-compatible. Built-in spaces override it with the
/// values that affect membership. No runtime dtype tag is stored: `A` remains part of the Rust
/// type-level interface.
#[derive(Clone, Debug, PartialEq)]
pub enum SpaceSemantics<A: DType> {
    /// A space that exposes only its tensor shape through the default interface.
    Shape { shape: Vec<usize> },
    /// A bounded tensor space.
    Box {
        shape: Vec<usize>,
        bounds: BoxBounds<A>,
    },
    /// A scalar discrete space.
    Discrete { n: usize, start: usize },
    /// A binary tensor space, retaining both its element count and layout.
    MultiBinary { count: usize, shape: Vec<usize> },
    /// A tensor product of discrete ranges.
    MultiDiscrete {
        shape: Vec<usize>,
        nvec: Vec<A>,
        start: Vec<A>,
    },
    /// A variable-length text space.
    Text {
        min_len: usize,
        max_len: usize,
        alphabet: TextAlphabet,
    },
    /// An ordered tuple of nested spaces.
    Tuple { members: Vec<Self> },
    /// An ordered dictionary of named nested spaces.
    Dict { entries: Vec<(String, Self)> },
    /// A fixed-tensor batch, retaining the complete realized layout and one child witness.
    ///
    /// The leading dimension in `shape` is the worker count. The child is stored once,
    /// independent of that count; its declared capacity may differ from its fixed sample shape.
    Batch {
        shape: Vec<usize>,
        single: Box<Self>,
    },
}

impl<A: DType> SpaceSemantics<A> {
    // Composite compatibility must establish the same shape precondition that
    // Space::compatibility establishes before invoking a child's semantic hook.
    pub(crate) fn matches_tensor_shape(&self, expected: &[usize]) -> bool {
        match self {
            Self::Shape { shape }
            | Self::Box { shape, .. }
            | Self::Batch { shape, .. }
            | Self::MultiBinary { shape, .. }
            | Self::MultiDiscrete { shape, .. } => shape == expected,
            Self::Discrete { .. } => expected == [1],
            Self::Text { max_len, .. } => expected == [*max_len],
            Self::Tuple { .. } | Self::Dict { .. } => {
                expected.len() == 1 && self.flat_element_count() == Some(expected[0])
            }
        }
    }

    fn flat_element_count(&self) -> Option<usize> {
        match self {
            Self::Shape { shape }
            | Self::Box { shape, .. }
            | Self::Batch { shape, .. }
            | Self::MultiBinary { shape, .. }
            | Self::MultiDiscrete { shape, .. } => checked_element_count(shape),
            Self::Discrete { .. } => Some(1),
            Self::Text { max_len, .. } => Some(*max_len),
            Self::Tuple { members } => members.iter().try_fold(0_usize, |count, member| {
                count.checked_add(member.flat_element_count()?)
            }),
            Self::Dict { entries } => entries.iter().try_fold(0_usize, |count, (_, member)| {
                count.checked_add(member.flat_element_count()?)
            }),
        }
    }
}

/// Element count implied by `shape`: the product of its dimensions, or `None`
/// once that product overflows `usize`. An empty (scalar) shape counts one.
/// Callers attach their own error.
pub(crate) fn checked_element_count(shape: &[usize]) -> Option<usize> {
    shape
        .iter()
        .try_fold(1_usize, |count, &dim| count.checked_mul(dim))
}

/// Result of comparing two spaces through the owning [`Space`] interface.
#[derive(Clone, Debug, PartialEq)]
pub enum SpaceCompatibility<A: DType> {
    /// The spaces have the same typed semantic identity.
    Compatible,
    /// The spaces differ in shape or another membership-defining semantic.
    Incompatible {
        expected: SpaceSemantics<A>,
        actual: SpaceSemantics<A>,
    },
}

impl<A: DType> SpaceCompatibility<A> {
    #[must_use]
    pub const fn is_compatible(&self) -> bool {
        matches!(self, Self::Compatible)
    }

    #[must_use]
    pub const fn is_incompatible(&self) -> bool {
        !self.is_compatible()
    }
}

/// Typed reason that a space cannot be represented as one fixed tensor per worker.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpaceBatchabilityIssue {
    /// Text samples have lengths in a range rather than one fixed tensor shape.
    VariableLengthText {
        min_len: usize,
        max_len: usize,
        alphabet: TextAlphabet,
    },
    /// A nested member cannot participate in a fixed-tensor batch.
    Nested { path: String, issue: Box<Self> },
}

impl std::fmt::Display for SpaceBatchabilityIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::VariableLengthText {
                min_len,
                max_len,
                alphabet,
            } => write!(
                f,
                "text space has variable length {min_len}..={max_len} ({alphabet:?})"
            ),
            Self::Nested { path, issue } => {
                write!(
                    f,
                    "nested space {path} is not fixed-tensor batchable: {issue}"
                )
            }
        }
    }
}

impl std::error::Error for SpaceBatchabilityIssue {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::VariableLengthText { .. } => None,
            Self::Nested { issue, .. } => Some(issue.as_ref()),
        }
    }
}

/// Interface for all spaces that specify the valid values of actions and observations for each
/// environment.
///
/// There are two primary categories of spaces: [fundamental] and `composite`. Fundamental spaces
/// are the most basic spaces, and composite spaces combine together multiple fundamental spaces.
///
/// All spaces implement this trait and can be used interchangeably. For the full list of spaces,
/// see the [implementers](Space#implementers) of this trait.
pub trait Space<A: DType, T: TensorLike<A>> {
    /// Get the shape of the space.
    ///
    /// Each element is the MAXIMUM extent of the corresponding dimension. For every built-in
    /// space except [`TextSpace`] this is also the exact shape of every sample; a
    /// variable-length space such as [`TextSpace`] reports its capacity here (e.g.
    /// `[max_len]`) while realized samples vary within it. Callers that need a guaranteed
    /// realized sample shape (fixed-tensor batching) must use
    /// [`Space::fixed_tensor_shape`], which variable-length spaces reject with a typed
    /// issue instead of overstating this capacity.
    ///
    /// # Returns
    ///
    /// The shape of the space where each element represents the maximum size of the
    /// corresponding dimension.
    fn shape(&self) -> &[usize];

    /// Check if a value is valid for the space.
    ///
    /// # Arguments
    ///
    /// * `value` - The value to check.
    ///
    /// # Returns
    ///
    /// `true` if the value is valid for the space, `false` otherwise.
    ///
    /// The built-in spaces, fundamental and composite, refuse a tensor that is not contiguous
    /// ([`SpaceCheckIssue::NonContiguous`] from [`Space::check`]) before reading its values, so
    /// membership depends on layout where Gymnasium looks only at shape, dtype and values; call
    /// [`TensorLike::ensure_contiguous`] first for a strided or transposed view.
    fn contains(&self, value: &T) -> bool;

    /// Check if a value is valid for the space and return the first diagnostic issue.
    ///
    /// # Arguments
    ///
    /// * `value` - The value to check.
    ///
    /// # Returns
    ///
    /// [`SpaceCheck::Valid`] when the value is valid, otherwise [`SpaceCheck::Invalid`] with the
    /// first issue found.
    fn check(&self, value: &T) -> SpaceCheck {
        if self.contains(value) {
            SpaceCheck::Valid
        } else {
            SpaceCheck::Invalid(SpaceCheckIssue::Rejected)
        }
    }

    /// Check one worker-sized run of values taken from a batched tensor.
    ///
    /// [`BatchSpace`](crate::BatchSpace) validation calls this once per
    /// worker over borrowed sub-slices of the batch, and only distinguishes valid from
    /// invalid: it reports the worker index itself, so the returned issue is not
    /// forwarded. `values` is always contiguous, and its length is the element count of
    /// this space's fixed sample shape, which may differ from its declared capacity.
    ///
    /// The default materializes a tensor with [`Space::fixed_tensor_shape`] and defers to
    /// [`Space::check`]. Spaces
    /// whose membership test reads only values override this to skip that copy. An
    /// override must agree with [`Space::check`] on validity for such a run; it need not
    /// reproduce the same issue. Direct calls on spaces without a fixed shape retain the
    /// declared-capacity reconstruction; [`BatchSpace`](crate::BatchSpace) rejects those spaces
    /// at construction before using this helper.
    ///
    /// If a tensor implementation cannot represent a correctly sized run at all, the
    /// default reports that run as invalid, so batched validation names the offending
    /// worker rather than rejecting the whole batch. Every in-tree tensor builds such a
    /// run successfully, so this distinction is not reachable through them.
    fn check_batched_values(&self, values: &[A]) -> SpaceCheck {
        let shape = self.fixed_tensor_shape().unwrap_or_else(|_| self.shape());
        match T::from_shape_vec(shape, values.to_vec()) {
            Ok(value) => self.check(&value),
            Err(error) => SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
                reason: error.to_string(),
            }),
        }
    }

    /// Describe the membership-defining semantics of this space.
    ///
    /// Existing external implementations default to shape-only semantics. Built-in spaces
    /// override this method so callers do not accidentally treat equal-shaped but
    /// semantically different spaces as interchangeable.
    fn semantics(&self) -> SpaceSemantics<A> {
        SpaceSemantics::Shape {
            shape: self.shape().to_vec(),
        }
    }

    /// Return whether a semantic witness is compatible with this space.
    ///
    /// Existing external implementations keep shape-only compatibility by accepting every
    /// witness after [`Space::compatibility`] has compared shapes. Built-in spaces override this
    /// hook with their membership-defining values. A shape-only witness is accepted so a built-in
    /// space remains compatible with an external implementation that has not opted into semantic
    /// witnesses.
    #[doc(hidden)]
    fn matches_semantics(&self, _other: &SpaceSemantics<A>) -> bool {
        true
    }

    /// Compare this space with another space of the same type-level dtype and tensor backend.
    ///
    /// The result carries typed semantic witnesses for an incompatibility; callers do not need
    /// to parse a formatted error. Comparison is symmetric: each implementation evaluates the
    /// other's witness, while defaulted external implementations remain shape-only.
    fn compatibility(&self, other: &dyn Space<A, T>) -> SpaceCompatibility<A> {
        let expected = self.semantics();
        let actual = other.semantics();
        if self.shape() == other.shape()
            && self.matches_semantics(&actual)
            && other.matches_semantics(&expected)
        {
            SpaceCompatibility::Compatible
        } else {
            SpaceCompatibility::Incompatible { expected, actual }
        }
    }

    /// Return the fixed sample shape used by fixed-tensor batching.
    ///
    /// Existing external implementations are assumed to produce fixed tensors by default. A
    /// variable-length implementation must override this method with a typed rejection. Shapes
    /// containing zero dimensions remain valid fixed tensor shapes.
    ///
    /// # Errors
    ///
    /// Returns a [`SpaceBatchabilityIssue`] when samples do not share one fixed
    /// shape: [`SpaceBatchabilityIssue::VariableLengthText`] for a variable-length
    /// text space, or [`SpaceBatchabilityIssue::Nested`] when a composite member
    /// cannot be batched. The default implementation never fails.
    fn fixed_tensor_shape(&self) -> std::result::Result<&[usize], SpaceBatchabilityIssue> {
        Ok(self.shape())
    }

    /// Return a same-shaped version of this space whose per-value bounds are relaxed to the whole
    /// (unbounded) dtype range, or `None` when no such counterpart exists.
    ///
    /// This is the seam a value-rescaling wrapper (e.g. observation normalization) uses to declare
    /// its transformed observation space: the rescaled values keep the shape and dtype of the
    /// inner space but need not inhabit its bounds. The default is `None` — most spaces
    /// (discrete, text, integer-bounded boxes, external implementations) have no meaningful
    /// unbounded counterpart, and a wrapper receiving `None` must leave the space unchanged.
    /// Built-in float [`BoxSpace`]s override this with an
    /// `-inf..inf`-bounded box (valid for membership, unsampleable — mirroring Python Gymnasium's
    /// unbounded `Box`), and [`BatchSpace`](crate::BatchSpace) delegates to its single space.
    fn unbounded_like(&self) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }
}

pub trait SpaceSampleUniform<A: DType, T: TensorLike<A>>: Space<A, T> {
    /// Uniformly sample a random value from the space.
    ///
    /// # Arguments
    ///
    /// * `rng` - The random number generator to use.
    ///
    /// # Returns
    ///
    /// A random value from the space.
    ///
    /// # Errors
    ///
    /// Returns an error when the space cannot be sampled (for example
    /// [`GymnasiumError::SpaceError`] for a [`BoxSpace`] with non-finite bounds or
    /// an overflowing float span), when sample storage cannot be allocated, or when
    /// the tensor backend rejects the sampled values.
    fn sample(&self, rng: &mut rand::rngs::StdRng) -> Result<T>;

    /// Uniformly sample a random value from the space using a deterministic seed.
    ///
    /// This is a convenience wrapper around [`SpaceSampleUniform::sample`] for tests, examples,
    /// and reproducible smoke checks. Code that samples repeatedly should keep an RNG and pass it
    /// to [`SpaceSampleUniform::sample`] instead.
    ///
    /// # Errors
    ///
    /// Same as [`SpaceSampleUniform::sample`].
    fn sample_seeded(&self, seed: u64) -> Result<T> {
        use rand::SeedableRng;

        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        self.sample(&mut rng)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpaceCheck {
    Valid,
    Invalid(SpaceCheckIssue),
}

impl SpaceCheck {
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        matches!(self, Self::Valid)
    }

    #[must_use]
    pub const fn is_invalid(&self) -> bool {
        !self.is_valid()
    }

    #[must_use]
    pub const fn issue(&self) -> Option<&SpaceCheckIssue> {
        match self {
            Self::Valid => None,
            Self::Invalid(issue) => Some(issue),
        }
    }

    /// Converts this check into a `Result`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] carrying the issue's message when the
    /// check is [`SpaceCheck::Invalid`].
    pub fn into_result(self) -> Result<()> {
        match self {
            Self::Valid => Ok(()),
            Self::Invalid(issue) => Err(GymnasiumError::SpaceError(issue.to_string())),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpaceCheckIssue {
    WrongShape {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    WrongRank {
        expected: usize,
        actual: usize,
    },
    WrongElementCount {
        expected: usize,
        actual: usize,
    },
    WrongLength {
        min: usize,
        max: usize,
        actual: usize,
    },
    NonContiguous,
    OutOfBounds {
        index: usize,
    },
    InvalidValue {
        index: usize,
    },
    TensorReadError {
        reason: String,
    },
    Nested {
        path: String,
        issue: Box<Self>,
    },
    Rejected,
}

impl std::fmt::Display for SpaceCheckIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WrongShape { expected, actual } => {
                write!(f, "wrong shape: expected {expected:?}, got {actual:?}")
            }
            Self::WrongRank { expected, actual } => {
                write!(f, "wrong rank: expected {expected:?}, got {actual:?}")
            }
            Self::WrongElementCount { expected, actual } => write!(
                f,
                "wrong element count: expected {expected:?}, got {actual:?}"
            ),
            Self::WrongLength { min, max, actual } => {
                write!(
                    f,
                    "wrong length: expected {min:?}..={max:?}, got {actual:?}"
                )
            }
            Self::NonContiguous => f.write_str("tensor is not contiguous"),
            Self::OutOfBounds { index } => {
                write!(f, "value at index {index:?} is outside the space bounds")
            }
            Self::InvalidValue { index } => {
                write!(f, "value at index {index:?} is not valid for the space")
            }
            Self::TensorReadError { reason } => {
                write!(f, "tensor values could not be read: {reason}")
            }
            Self::Nested { path, issue } => {
                write!(f, "nested space {path} is invalid: {issue}")
            }
            Self::Rejected => f.write_str("value is not contained in the space"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        SpaceBatchabilityIssue, TextAlphabet, checked_element_count, sample_mask,
        sample_probability, validate_probability,
    };
    use rand::SeedableRng;
    use std::error::Error as _;

    #[test]
    fn nested_batchability_issue_exposes_its_member_issue_as_source() {
        let leaf = SpaceBatchabilityIssue::VariableLengthText {
            min_len: 1,
            max_len: 4,
            alphabet: TextAlphabet::AsciiAlphanumeric,
        };
        assert!(leaf.source().is_none());
        let nested = SpaceBatchabilityIssue::Nested {
            path: "[0]".to_owned(),
            issue: Box::new(leaf.clone()),
        };
        let source = nested.source().expect("nested issue has a source");
        assert_eq!(source.to_string(), leaf.to_string());
    }

    #[test]
    fn sample_mask_draws_only_enabled_entries_uniformly() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let mask = [true, false, true, false, true];
        let mut counts = [0usize; 5];
        for _ in 0..3000 {
            counts[sample_mask(&mask, &mut rng)] += 1;
        }
        assert_eq!((counts[1], counts[3]), (0, 0));
        for index in [0, 2, 4] {
            assert!((850..=1150).contains(&counts[index]), "{counts:?}");
        }
        // Zero or one enabled entries consume no randomness.
        let mut fresh = rand::rngs::StdRng::seed_from_u64(9);
        let mut used = rand::rngs::StdRng::seed_from_u64(9);
        assert_eq!(sample_mask(&[false; 3], &mut used), 0);
        assert_eq!(sample_mask(&[false, true, false], &mut used), 1);
        assert_eq!(
            sample_mask(&mask, &mut used),
            sample_mask(&mask, &mut fresh)
        );
    }

    #[test]
    fn sample_probability_follows_weights_and_skips_zero_entries() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let probability = [0.2, 0.0, 0.5, 0.3];
        let mut counts = [0usize; 4];
        for _ in 0..10_000 {
            counts[sample_probability(&probability, 4, &mut rng).expect("valid")] += 1;
        }
        assert_eq!(counts[1], 0);
        for (count, p) in counts.iter().zip(probability) {
            let frequency = *count as f64 / 10_000.0;
            assert!((frequency - p).abs() < 0.03, "{counts:?}");
        }
        assert_eq!(
            sample_probability(&[0.0, 1.0, 0.0], 3, &mut rng).expect("valid"),
            1
        );
    }

    #[test]
    fn probability_validation_matches_numpy_isclose_tolerance() {
        // Ten float32 tenths sum to 1 + 1.49e-8: rejected by a bare 1e-8 tolerance, accepted
        // by Python Gymnasium's `np.isclose(sum, 1)`.
        let tenths = [f64::from(0.1f32); 10];
        assert!(validate_probability(&tenths, 10).is_ok());
        assert!(validate_probability(&[0.5, 0.5 + 9e-6], 2).is_ok());
        for (probability, expected) in [
            (&[0.5, 0.5 + 2e-5][..], 2),
            (&[0.0, 0.0][..], 2),
            (&[f64::NAN, 1.0][..], 2),
            (&[-0.5, 1.5][..], 2),
            (&[1.0, f64::INFINITY][..], 2),
            (&[1.0][..], 2),
        ] {
            assert!(
                validate_probability(probability, expected).is_err(),
                "{probability:?}"
            );
        }
    }

    #[test]
    fn checked_element_count_multiplies_and_refuses_overflow() {
        assert_eq!(checked_element_count(&[]), Some(1));
        assert_eq!(checked_element_count(&[2, 3, 4]), Some(24));
        assert_eq!(checked_element_count(&[5, 0]), Some(0));
        assert_eq!(checked_element_count(&[usize::MAX, 2]), None);
        // Overflow is final even if a later dimension is zero.
        assert_eq!(checked_element_count(&[usize::MAX, 2, 0]), None);
    }
}
