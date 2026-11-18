//! Variable-length ASCII-alphanumeric tensor spaces.

use crate::backend::{DType, TensorLike};
use crate::space::{
    Space, SpaceBatchabilityIssue, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform, SpaceSemantics,
    TextAlphabet,
};
use crate::{GymnasiumError, Result, space};
use num_traits::{ConstZero, PrimInt};
use rand::distr::uniform::SampleUniform;
use rand::distr::{Alphanumeric, Distribution, Uniform};
use rand::rngs::StdRng;
use std::fmt::{self, Debug, Formatter};
use std::marker::PhantomData;
use std::ops::{Range, RangeInclusive};
use std::{any, result};

/// A scalar, variable-length space of ASCII-alphanumeric character tensors.
///
/// Samples are rank-1 tensors whose length varies within `min_len..=max_len`;
/// the space deliberately has no fixed sample shape. [`Space::shape`] reports
/// the `[max_len]` capacity bound only, and [`Space::fixed_tensor_shape`]
/// rejects this space so fixed-tensor vector batching cannot silently pad or
/// truncate text values.
#[derive(Clone)]
pub struct AlphanumericSpace<V>
where
    V: DType + SampleUniform,
{
    _type: PhantomData<V>,
    len_range: RangeInclusive<usize>,
    dist_len: Uniform<usize>,
    dist_char: Alphanumeric,
    shape: [usize; 1],
}

/// Gymnasium-style text space over ASCII alphanumeric byte tensors (in practice `u8`; the
/// [`Space`] impl requires `Into<u8>`).
pub type TextSpace<V> = AlphanumericSpace<V>;

impl<T, V> Space<V, T> for AlphanumericSpace<V>
where
    T: TensorLike<V>,
    V: DType + SampleUniform + Into<u8> + Copy,
{
    /// The maximum sample capacity `[max_len]` — NOT a realized sample shape.
    ///
    /// This space is scalar and variable-length: realized samples are rank-1
    /// tensors whose length varies within `min_len..=max_len`, so no fixed
    /// tensor shape exists. Fixed-tensor batching must consult
    /// [`Space::fixed_tensor_shape`], which rejects this space with
    /// [`SpaceBatchabilityIssue::VariableLengthText`] instead of padding to or
    /// reporting `[max_len]` as if every sample realized it.
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn contains(&self, value: &T) -> bool {
        self.check(value).is_valid()
    }

    fn check(&self, value: &T) -> SpaceCheck {
        let actual_shape = value.shape();
        if actual_shape.len() != 1 {
            return SpaceCheck::Invalid(SpaceCheckIssue::WrongRank {
                expected: 1,
                actual: actual_shape.len(),
            });
        }

        let value = match space::checked_tensor_values(value) {
            Ok(value) => value,
            Err(check) => return check,
        };

        let len = value.len();
        if actual_shape[0] != len {
            return SpaceCheck::Invalid(SpaceCheckIssue::WrongElementCount {
                expected: actual_shape[0],
                actual: len,
            });
        }
        if !self.len_range.contains(&len) {
            return SpaceCheck::Invalid(SpaceCheckIssue::WrongLength {
                min: self.min_len(),
                max: self.max_len(),
                actual: len,
            });
        }

        value
            .iter()
            .position(|v| {
                let v: u8 = (*v).into();
                !v.is_ascii_alphanumeric()
            })
            .map_or(SpaceCheck::Valid, |index| {
                SpaceCheck::Invalid(SpaceCheckIssue::InvalidValue { index })
            })
    }

    fn semantics(&self) -> SpaceSemantics<V> {
        SpaceSemantics::Text {
            min_len: self.min_len(),
            max_len: self.max_len(),
            alphabet: TextAlphabet::AsciiAlphanumeric,
        }
    }

    fn matches_semantics(&self, other: &SpaceSemantics<V>) -> bool {
        match other {
            SpaceSemantics::Shape { .. } => true,
            SpaceSemantics::Text {
                min_len,
                max_len,
                alphabet,
            } => {
                self.min_len() == *min_len
                    && self.max_len() == *max_len
                    && *alphabet == TextAlphabet::AsciiAlphanumeric
            }
            SpaceSemantics::Box { .. }
            | SpaceSemantics::Discrete { .. }
            | SpaceSemantics::MultiBinary { .. }
            | SpaceSemantics::MultiDiscrete { .. }
            | SpaceSemantics::Tuple { .. }
            | SpaceSemantics::Dict { .. }
            | SpaceSemantics::Batch { .. } => false,
        }
    }

    fn fixed_tensor_shape(&self) -> result::Result<&[usize], SpaceBatchabilityIssue> {
        Err(SpaceBatchabilityIssue::VariableLengthText {
            min_len: self.min_len(),
            max_len: self.max_len(),
            alphabet: TextAlphabet::AsciiAlphanumeric,
        })
    }
}

impl<T, V> SpaceSampleUniform<V, T> for AlphanumericSpace<V>
where
    T: TensorLike<V>,
    V: DType + SampleUniform + Into<u8> + From<u8> + Copy,
{
    fn sample(&self, rng: &mut StdRng) -> Result<T> {
        let len = Distribution::sample(&self.dist_len, rng);
        let mut data = space::try_reserve_space(len, "an alphanumeric space sample")?;
        data.extend((0..len).map(|_| V::from(Distribution::sample(&self.dist_char, rng))));
        T::from_vec(data)
    }
}

impl<V> AlphanumericSpace<V>
where
    V: DType + SampleUniform,
{
    /// Creates a text space of `1..=max_len` ASCII alphanumeric characters.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] if `max_len` is zero.
    pub fn new(max_len: usize) -> Result<Self> {
        if max_len == 0 {
            return Err(GymnasiumError::SpaceError(
                "Alphanumeric space maximum length must be at least 1 char".to_string(),
            ));
        }

        Ok(Self {
            _type: PhantomData,
            len_range: 1..=max_len,
            dist_len: make_len_distribution(1, max_len)?,
            dist_char: Alphanumeric,
            shape: [max_len],
        })
    }

    /// Creates a text space of `min_len..=min_len + n - 1` ASCII alphanumeric
    /// characters.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] if `n` or `min_len` is zero, or
    /// `min_len + n - 1` overflows `usize`.
    pub fn new_at(min_len: usize, n: usize) -> Result<Self> {
        if n == 0 {
            return Err(GymnasiumError::SpaceError(format!(
                "Alphanumeric space must have a minimum length of at least 1 char \
                    ({n:?} [n] < 1 [MIN])",
            )));
        }

        if min_len == 0 {
            return Err(GymnasiumError::SpaceError(
                "Alphanumeric space minimum length must be at least 1 char".to_string(),
            ));
        }

        let Some(max_len) = min_len.checked_add(n - 1) else {
            return Err(GymnasiumError::SpaceError(format!(
                "Alphanumeric space overflows the maximum value of the data type \
                    ({min_len:?} [min_len] + {n:?} [n] - 1 > {:?} [MAX]!",
                usize::MAX
            )));
        };

        Ok(Self {
            _type: PhantomData,
            len_range: min_len..=max_len,
            dist_len: make_len_distribution(min_len, max_len)?,
            dist_char: Alphanumeric,
            shape: [max_len],
        })
    }

    /// Creates a text space whose length lies in the half-open `start..end`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::from_range`].
    pub fn from_bounds(start: usize, end: usize) -> Result<Self> {
        Self::from_range(start..end)
    }

    /// Creates a text space whose length lies in the half-open `range`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] if `range.start` is zero or
    /// `range.start >= range.end`.
    pub fn from_range(range: Range<usize>) -> Result<Self> {
        if range.start == 0 {
            return Err(GymnasiumError::SpaceError(format!(
                "Alphanumeric space must have a minimum length of at least 1 char \
                    ({:?} [min_len] < 1 [MIN])",
                range.start,
            )));
        }

        if range.start >= range.end {
            return Err(GymnasiumError::SpaceError(format!(
                "Alphanumeric space minimum length cannot be greater than the maximum length \
                    ({:?} [min_len] >= {:?} [max_len])",
                range.start, range.end,
            )));
        }

        let max_len = range.end - 1;
        let dist_len = make_len_distribution(range.start, max_len)?;
        let shape = [max_len];
        Ok(Self {
            _type: PhantomData,
            len_range: range.start..=max_len,
            dist_len,
            dist_char: Alphanumeric,
            shape,
        })
    }

    /// Minimum permitted length of a sampled text value.
    #[must_use]
    pub const fn min_len(&self) -> usize {
        *self.len_range.start()
    }

    /// Maximum permitted length of a sampled text value.
    #[must_use]
    pub const fn max_len(&self) -> usize {
        *self.len_range.end()
    }

    /// The maximum sample capacity `[max_len]` — NOT a realized sample shape.
    ///
    /// Realized samples are rank-1 tensors of variable length within
    /// `min_len..=max_len`; see the [`Space::shape`] implementation on this
    /// type for the full contract.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

fn make_len_distribution(start: usize, end: usize) -> Result<Uniform<usize>> {
    Uniform::new_inclusive(start, end).map_err(|err| {
        GymnasiumError::SpaceError(format!(
            "Alphanumeric space cannot create length distribution: {err}"
        ))
    })
}

impl<V> Debug for AlphanumericSpace<V>
where
    V: DType + SampleUniform + PrimInt + ConstZero + Debug,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AlphanumericSpace {{ min_len: {:?}, max_len: {:?}, dtype: {} }}",
            self.len_range.start(),
            self.len_range.end(),
            any::type_name::<V>(),
        )
    }
}
