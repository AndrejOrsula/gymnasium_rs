use crate::{
    backend::{DType, TensorLike},
    GymnasiumError, Result,
};
use std::borrow::Cow;

pub mod composite;
mod r#dyn;
pub mod fundamental;

pub use composite::{DictSpace, TupleSpace};
pub use fundamental::{
    AlphanumericSpace, BoxBounds, BoxSpace, DiscreteSpace, MultiBinarySpace, MultiDiscreteSpace,
    TextSpace,
};
pub use r#dyn::DynSpaceSampleUniform;

pub(crate) fn tensor_values<A, T>(value: &T) -> std::result::Result<Cow<'_, [A]>, String>
where
    A: DType,
    T: TensorLike<A>,
{
    value
        .to_vec()
        .map(Cow::Owned)
        .map_err(|err| err.to_string())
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
            Ok(values) => check(values.as_ref()),
            Err(reason) => SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError { reason }),
        },
        Err(err) => SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError {
            reason: err.to_string(),
        }),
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
    /// # Returns
    ///
    /// The shape of the space where each element represents the size of the corresponding dimension.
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
    fn sample(&self, rng: &mut rand::rngs::StdRng) -> Result<T>;

    /// Uniformly sample a random value from the space using a deterministic seed.
    ///
    /// This is a convenience wrapper around [`SpaceSampleUniform::sample`] for tests, examples,
    /// and reproducible smoke checks. Code that samples repeatedly should keep an RNG and pass it
    /// to [`SpaceSampleUniform::sample`] instead.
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
        issue: Box<SpaceCheckIssue>,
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
