//! Scalar integer spaces over half-open ranges.

use crate::backend::TensorLike;
use crate::space::{Space, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform, SpaceSemantics};
use crate::{GymnasiumError, Result, space};
use rand::distr::{Distribution, Uniform};
use rand::rngs::StdRng;
use std::any;
use std::fmt::{self, Debug, Formatter};
use std::ops::Range;

/// A scalar integer space covering the half-open range `start..end`.
#[derive(Clone)]
pub struct DiscreteSpace {
    range: Range<usize>,
    dist: Uniform<usize>,
}

impl<T> Space<usize, T> for DiscreteSpace
where
    T: TensorLike<usize>,
{
    fn shape(&self) -> &[usize] {
        &[1]
    }

    fn contains(&self, value: &T) -> bool {
        self.check(value).is_valid()
    }

    fn check(&self, value: &T) -> SpaceCheck {
        let actual_shape = value.shape();
        if actual_shape.as_ref() != [1] {
            return SpaceCheck::Invalid(SpaceCheckIssue::WrongShape {
                expected: vec![1],
                actual: actual_shape.into_owned(),
            });
        }

        space::with_checked_tensor_values(value, |values| self.check_values(values))
    }

    /// Batched validation hands this space one contiguous worker run at a time, so the
    /// shared value test runs directly on the borrowed slice with no tensor to rebuild.
    fn check_batched_values(&self, values: &[usize]) -> SpaceCheck {
        self.check_values(values)
    }

    fn semantics(&self) -> SpaceSemantics<usize> {
        SpaceSemantics::Discrete {
            n: self.range.end - self.range.start,
            start: self.range.start,
        }
    }

    fn matches_semantics(&self, other: &SpaceSemantics<usize>) -> bool {
        match other {
            SpaceSemantics::Shape { .. } => true,
            SpaceSemantics::Discrete { n, start } => {
                self.range.start == *start && self.range.end - self.range.start == *n
            }
            SpaceSemantics::Box { .. }
            | SpaceSemantics::MultiBinary { .. }
            | SpaceSemantics::MultiDiscrete { .. }
            | SpaceSemantics::Text { .. }
            | SpaceSemantics::Tuple { .. }
            | SpaceSemantics::Dict { .. }
            | SpaceSemantics::Batch { .. } => false,
        }
    }
}

impl<T> SpaceSampleUniform<usize, T> for DiscreteSpace
where
    T: TensorLike<usize>,
{
    fn sample(&self, rng: &mut StdRng) -> Result<T> {
        let value = Distribution::sample(&self.dist, rng);
        T::from_vec(vec![value])
    }
}

impl DiscreteSpace {
    /// Sample using an optional validity mask or probability vector.
    ///
    /// The mask and probability vector each have length `n`; they are mutually
    /// exclusive. A mask draws only when it enables multiple values; an empty
    /// mask returns `start`. A probability vector draws only when multiple
    /// entries have positive weight.
    /// Probabilities must be finite, lie in `[0, 1]`, and sum to one within
    /// Python Gymnasium's `np.isclose` tolerance (`1e-8 + 1e-5`).
    /// Zero-probability entries are never selected. With neither argument, use
    /// [`SpaceSampleUniform::sample`] to preserve the original sampling stream.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if both `mask` and `probability` are
    /// given, a mask or probability vector does not have length `n`, or a
    /// probability is non-finite, outside `[0, 1]`, or the vector does not sum to
    /// one within tolerance. Propagates tensor errors from
    /// [`TensorLike::from_vec`].
    pub fn sample_with_mask<T>(
        &self,
        rng: &mut StdRng,
        mask: Option<&[bool]>,
        probability: Option<&[f64]>,
    ) -> Result<T>
    where
        T: TensorLike<usize>,
    {
        if mask.is_some() && probability.is_some() {
            return Err(GymnasiumError::ValueError(
                "mask and probability are mutually exclusive".into(),
            ));
        }
        let offset = if let Some(mask) = mask {
            if mask.len() != self.range.end - self.range.start {
                return Err(GymnasiumError::ValueError(format!(
                    "Discrete mask length must be {}, got {}",
                    self.range.end - self.range.start,
                    mask.len()
                )));
            }
            space::sample_mask(mask, rng)
        } else if let Some(probability) = probability {
            space::sample_probability(probability, self.range.end - self.range.start, rng)?
        } else {
            Distribution::sample(&self.dist, rng) - self.range.start
        };
        T::from_vec(vec![self.range.start + offset])
    }

    /// Value-only membership test shared by [`Space::check`] and
    /// [`Space::check_batched_values`]: the caller has already proven the shape and
    /// contiguity, so only element count and range remain.
    fn check_values(&self, values: &[usize]) -> SpaceCheck {
        if values.len() != 1 {
            return SpaceCheck::Invalid(SpaceCheckIssue::WrongElementCount {
                expected: 1,
                actual: values.len(),
            });
        }

        if self.range.contains(&values[0]) {
            SpaceCheck::Valid
        } else {
            SpaceCheck::Invalid(SpaceCheckIssue::OutOfBounds { index: 0 })
        }
    }

    /// Creates the space `{0, 1, ..., n - 1}`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] if `n` is zero.
    pub fn new(n: usize) -> Result<Self> {
        Self::new_at(0, n)
    }

    /// Creates the space `{start, ..., start + n - 1}`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] if `n` is zero or `start + n`
    /// overflows `usize`.
    pub fn new_at(start: usize, n: usize) -> Result<Self> {
        if n == 0 {
            return Err(GymnasiumError::SpaceError(format!(
                "Discrete space must have at least one element \
                    ({n:?} [n] <= {:?} [ZERO])",
                0
            )));
        }

        if start.checked_add(n).is_none() {
            return Err(GymnasiumError::SpaceError(format!(
                "Discrete space overflows the maximum value of the data type \
                    ({start:?} [start] + {n:?} [n] > {:?} [MAX]!",
                usize::MAX
            )));
        }

        let end = start + n;
        Ok(Self {
            range: Range { start, end },
            dist: make_uniform(start, end)?,
        })
    }

    /// Creates the space covering the half-open range `start..end`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] if `start >= end`.
    pub fn from_bounds(start: usize, end: usize) -> Result<Self> {
        Self::from_range(Range { start, end })
    }

    /// Creates the space covering the half-open `range`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] if `range.start >= range.end`.
    pub fn from_range(range: Range<usize>) -> Result<Self> {
        if range.start >= range.end {
            return Err(GymnasiumError::SpaceError(format!(
                "Discrete space must have a valid range \
                    ({:?} [start] >= {:?} [end])",
                range.start, range.end,
            )));
        }

        let dist = make_uniform(range.start, range.end)?;
        Ok(Self { range, dist })
    }

    /// Inclusive lower endpoint of the represented discrete values.
    #[must_use]
    pub const fn start(&self) -> usize {
        self.range.start
    }

    /// Exclusive upper endpoint of the represented discrete values.
    #[must_use]
    pub const fn end(&self) -> usize {
        self.range.end
    }

    /// Tensor shape of a discrete sample, always `[1]`.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &[1]
    }
}

fn make_uniform(start: usize, end: usize) -> Result<Uniform<usize>> {
    Uniform::new(start, end).map_err(|err| {
        GymnasiumError::SpaceError(format!(
            "Discrete space cannot create sampling distribution: {err}"
        ))
    })
}

impl TryFrom<Range<usize>> for DiscreteSpace {
    type Error = GymnasiumError;
    fn try_from(range: Range<usize>) -> Result<Self> {
        Self::from_range(range)
    }
}

impl Debug for DiscreteSpace {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DiscreteSpace {{ start: {:?}, end: {:?}, dtype: {} }}",
            self.range.start,
            self.range.end,
            any::type_name::<usize>(),
        )
    }
}
