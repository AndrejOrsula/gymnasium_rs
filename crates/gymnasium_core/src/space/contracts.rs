use super::BoxBounds;
use crate::backend::{DType, TensorLike};
use crate::{GymnasiumError, Result};
use rand::rngs::StdRng;
use std::error;
use std::fmt;
use std::fmt::{Display, Formatter};
use std::result;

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
    Shape {
        /// Maximum extent of each tensor dimension.
        shape: Vec<usize>,
    },
    /// A bounded tensor space.
    Box {
        /// Maximum extent of each tensor dimension.
        shape: Vec<usize>,
        /// Bounds applied to each element of the tensor.
        bounds: BoxBounds<A>,
    },
    /// A scalar discrete space.
    Discrete {
        /// Number of values in the discrete range.
        n: usize,
        /// First value in the discrete range.
        start: usize,
    },
    /// A binary tensor space, retaining both its element count and layout.
    MultiBinary {
        /// Number of binary elements.
        count: usize,
        /// Tensor dimensions of the binary space.
        shape: Vec<usize>,
    },
    /// A tensor product of discrete ranges.
    MultiDiscrete {
        /// Tensor dimensions of the discrete values.
        shape: Vec<usize>,
        /// Number of values available at each tensor position.
        nvec: Vec<A>,
        /// Starting value at each tensor position.
        start: Vec<A>,
    },
    /// A variable-length text space.
    Text {
        /// Minimum permitted character count.
        min_len: usize,
        /// Maximum permitted character count and tensor capacity.
        max_len: usize,
        /// Character set accepted by the space.
        alphabet: TextAlphabet,
    },
    /// An ordered tuple of nested spaces.
    Tuple {
        /// Child spaces in tuple order.
        members: Vec<Self>,
    },
    /// An ordered dictionary of named nested spaces.
    Dict {
        /// Named child spaces in dictionary order.
        entries: Vec<(String, Self)>,
    },
    /// A fixed-tensor batch, retaining the complete realized layout and one child witness.
    ///
    /// The leading dimension in `shape` is the worker count. The child is stored once,
    /// independent of that count; its declared capacity may differ from its fixed sample shape.
    Batch {
        /// Realized batch tensor dimensions, including the worker count.
        shape: Vec<usize>,
        /// Semantic witness for one worker's space.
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
#[must_use]
#[derive(Clone, Debug, PartialEq)]
pub enum SpaceCompatibility<A: DType> {
    /// The spaces have the same typed semantic identity.
    Compatible,
    /// The spaces differ in shape or another membership-defining semantic.
    Incompatible {
        /// Semantic witness for the space on which compatibility was called.
        expected: SpaceSemantics<A>,
        /// Semantic witness for the compared space.
        actual: SpaceSemantics<A>,
    },
}

impl<A: DType> SpaceCompatibility<A> {
    /// Returns whether the compared spaces have matching semantics.
    #[must_use]
    pub const fn is_compatible(&self) -> bool {
        matches!(self, Self::Compatible)
    }

    /// Returns whether the compared spaces differ in shape or membership semantics.
    #[must_use]
    pub const fn is_incompatible(&self) -> bool {
        !self.is_compatible()
    }
}

/// Typed reason that a space cannot be represented as one fixed tensor per worker.
#[must_use]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpaceBatchabilityIssue {
    /// Text samples have lengths in a range rather than one fixed tensor shape.
    VariableLengthText {
        /// Minimum permitted character count.
        min_len: usize,
        /// Maximum permitted character count.
        max_len: usize,
        /// Character set accepted by the text space.
        alphabet: TextAlphabet,
    },
    /// A nested member cannot participate in a fixed-tensor batch.
    Nested {
        /// Location of the nested space within its composite parent.
        path: String,
        /// Batchability issue reported by that child space.
        issue: Box<Self>,
    },
}

impl Display for SpaceBatchabilityIssue {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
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

impl error::Error for SpaceBatchabilityIssue {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::VariableLengthText { .. } => None,
            Self::Nested { issue, .. } => Some(issue.as_ref()),
        }
    }
}

/// Interface for all spaces that specify the valid values of actions and observations for each
/// environment.
///
/// There are two primary categories of spaces: [`crate::space::fundamental`] and `composite`. Fundamental spaces
/// are the most basic spaces, and composite spaces combine together multiple fundamental spaces.
///
/// All spaces implement this trait and can be used interchangeably. For the full list of spaces,
/// see the [implementers](Space#implementers) of this trait.
pub trait Space<A: DType, T: TensorLike<A>> {
    /// Get the shape of the space.
    ///
    /// Each element is the MAXIMUM extent of the corresponding dimension. For every built-in
    /// space except [`crate::space::TextSpace`] this is also the exact shape of every sample; a
    /// variable-length space such as [`crate::space::TextSpace`] reports its capacity here (e.g.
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
    fn fixed_tensor_shape(&self) -> result::Result<&[usize], SpaceBatchabilityIssue> {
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
    /// Built-in float [`crate::space::BoxSpace`]s override this with an
    /// `-inf..inf`-bounded box (valid for membership, unsampleable — mirroring Python Gymnasium's
    /// unbounded `Box`), and [`BatchSpace`](crate::BatchSpace) delegates to its single space.
    fn unbounded_like(&self) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }
}

/// Sampling interface for spaces that can draw values from a random generator.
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
    /// [`GymnasiumError::SpaceError`] for a [`crate::space::BoxSpace`] with non-finite bounds or
    /// an overflowing float span), when sample storage cannot be allocated, or when
    /// the tensor backend rejects the sampled values.
    fn sample(&self, rng: &mut StdRng) -> Result<T>;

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

        let mut rng = StdRng::seed_from_u64(seed);
        self.sample(&mut rng)
    }
}

/// Outcome of validating a tensor against a space.
#[must_use]
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpaceCheck {
    /// The tensor satisfies the space's membership rules.
    Valid,
    /// The tensor failed validation with a diagnostic issue.
    Invalid(SpaceCheckIssue),
}

impl SpaceCheck {
    /// Returns whether validation succeeded.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        matches!(self, Self::Valid)
    }

    /// Returns whether validation failed.
    #[must_use]
    pub const fn is_invalid(&self) -> bool {
        !self.is_valid()
    }

    /// Returns the diagnostic issue when validation failed.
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

/// Diagnostic reason that a tensor does not satisfy a space.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SpaceCheckIssue {
    /// The tensor's dimensions differ from the space's shape.
    WrongShape {
        /// Required tensor dimensions.
        expected: Vec<usize>,
        /// Actual tensor dimensions.
        actual: Vec<usize>,
    },
    /// The tensor has a different number of dimensions than the space.
    WrongRank {
        /// Required number of dimensions.
        expected: usize,
        /// Actual number of dimensions.
        actual: usize,
    },
    /// The tensor holds a different number of elements than the space.
    WrongElementCount {
        /// Required number of elements.
        expected: usize,
        /// Actual number of elements.
        actual: usize,
    },
    /// A variable-length value's element count lies outside `min..=max`.
    WrongLength {
        /// Minimum permitted number of elements.
        min: usize,
        /// Maximum permitted number of elements.
        max: usize,
        /// Actual number of elements.
        actual: usize,
    },
    /// The tensor layout is strided or otherwise not contiguous.
    NonContiguous,
    /// A value lies outside the space's declared bounds.
    OutOfBounds {
        /// Position of the value outside the declared bounds.
        index: usize,
    },
    /// A value violates a space rule other than its bounds.
    InvalidValue {
        /// Position of the value that violates a space rule.
        index: usize,
    },
    /// The tensor's values could not be read from its backend.
    TensorReadError {
        /// Backend error returned while reading tensor values.
        reason: String,
    },
    /// A child of a composite space rejected its part of the value.
    Nested {
        /// Location of the invalid child within its composite parent.
        path: String,
        /// Diagnostic returned by that child space.
        issue: Box<Self>,
    },
    /// The space's membership check rejected the value without a more specific issue.
    Rejected,
}

impl Display for SpaceCheckIssue {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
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
