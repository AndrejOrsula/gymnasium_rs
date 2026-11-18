//! Tensor spaces whose elements are binary values.

use crate::backend::TensorLike;
use crate::space::{Space, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform, SpaceSemantics};
use crate::{GymnasiumError, Result, space};
use rand::distr::{Distribution, Uniform};
use rand::rngs::StdRng;

/// Multi-dimensional binary space with values in `{0, 1}`.
#[derive(Clone, Debug)]
pub struct MultiBinarySpace {
    shape: Vec<usize>,
    dist: Uniform<u8>,
}

impl<T> Space<u8, T> for MultiBinarySpace
where
    T: TensorLike<u8>,
{
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn contains(&self, value: &T) -> bool {
        self.check(value).is_valid()
    }

    fn check(&self, value: &T) -> SpaceCheck {
        let actual_shape = value.shape();
        if actual_shape.as_ref() != self.shape.as_slice() {
            return SpaceCheck::Invalid(SpaceCheckIssue::WrongShape {
                expected: self.shape.clone(),
                actual: actual_shape.into_owned(),
            });
        }

        space::with_checked_tensor_values(value, |values| self.check_values(values))
    }

    /// Batched validation hands this space one contiguous worker run at a time, so the
    /// shared value test runs directly on the borrowed slice with no tensor to rebuild.
    fn check_batched_values(&self, values: &[u8]) -> SpaceCheck {
        self.check_values(values)
    }

    fn semantics(&self) -> SpaceSemantics<u8> {
        SpaceSemantics::MultiBinary {
            count: self.num_elements(),
            shape: self.shape.clone(),
        }
    }

    fn matches_semantics(&self, other: &SpaceSemantics<u8>) -> bool {
        match other {
            SpaceSemantics::Shape { .. } => true,
            SpaceSemantics::MultiBinary { count, shape } => {
                self.num_elements() == *count && self.shape == *shape
            }
            SpaceSemantics::Box { .. }
            | SpaceSemantics::Discrete { .. }
            | SpaceSemantics::MultiDiscrete { .. }
            | SpaceSemantics::Text { .. }
            | SpaceSemantics::Tuple { .. }
            | SpaceSemantics::Dict { .. }
            | SpaceSemantics::Batch { .. } => false,
        }
    }
}

impl<T> SpaceSampleUniform<u8, T> for MultiBinarySpace
where
    T: TensorLike<u8>,
{
    fn sample(&self, rng: &mut StdRng) -> Result<T> {
        let num_elements = self.num_elements();
        let mut data = space::try_reserve_space(num_elements, "a MultiBinary space sample")?;
        data.extend((0..num_elements).map(|_| Distribution::sample(&self.dist, rng)));
        T::from_shape_vec(self.shape.as_slice(), data)
    }
}

impl MultiBinarySpace {
    /// Sample with an optional fixed/random mask or per-element probability.
    ///
    /// A mask has one value per element: `0` fixes zero, `1` fixes one, and
    /// `2` requests an unbiased random bit. Probabilities must be finite and
    /// lie in `[0, 1]`; mask value `2` and probabilities strictly between the
    /// endpoints consume one random draw per element. Endpoint probabilities
    /// and fixed mask values consume none. The options are mutually exclusive
    /// and fully validated before the first draw, so an `Err` leaves `rng`
    /// untouched. With neither option, use [`SpaceSampleUniform::sample`] to
    /// preserve its RNG stream.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if both `mask` and `probability` are
    /// given, `mask` does not have one value per element or contains a value above
    /// `2`, `probability` does not have one value per element or contains a
    /// non-finite value or one outside `[0, 1]`, or sample storage cannot be
    /// allocated. Propagates tensor errors from [`TensorLike::from_shape_vec`],
    /// which runs after the draws.
    pub fn sample_with_mask<T>(
        &self,
        rng: &mut StdRng,
        mask: Option<&[u8]>,
        probability: Option<&[f64]>,
    ) -> Result<T>
    where
        T: TensorLike<u8>,
    {
        use rand::RngExt;
        if mask.is_some() && probability.is_some() {
            return Err(GymnasiumError::ValueError(
                "mask and probability are mutually exclusive".into(),
            ));
        }
        let len = self.num_elements();
        if let Some(mask) = mask
            && (mask.len() != len || mask.iter().any(|value| *value > 2))
        {
            return Err(GymnasiumError::ValueError(format!(
                "MultiBinary mask must have {len} values, each 0, 1, or 2"
            )));
        }
        if let Some(probability) = probability
            && (probability.len() != len
                || probability
                    .iter()
                    .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p)))
        {
            return Err(GymnasiumError::ValueError(format!(
                "MultiBinary probability must have {len} finite values in [0, 1]"
            )));
        }
        let mut values = space::try_reserve_space(len, "a MultiBinary space sample")?;
        for index in 0..len {
            values.push(if let Some(mask) = mask {
                match mask[index] {
                    0 | 1 => mask[index],
                    _ => Distribution::sample(&self.dist, rng),
                }
            } else if let Some(probability) = probability {
                let p = probability[index];
                if p == 0.0 {
                    0
                } else {
                    u8::from(p == 1.0 || rng.random::<f64>() < p)
                }
            } else {
                Distribution::sample(&self.dist, rng)
            });
        }
        T::from_shape_vec(self.shape.as_slice(), values)
    }

    /// Value-only membership test shared by [`Space::check`] and
    /// [`Space::check_batched_values`]: the caller has already proven the shape and
    /// contiguity, so only element count and binary values remain.
    fn check_values(&self, values: &[u8]) -> SpaceCheck {
        if values.len() != self.num_elements() {
            return SpaceCheck::Invalid(SpaceCheckIssue::WrongElementCount {
                expected: self.num_elements(),
                actual: values.len(),
            });
        }

        values
            .iter()
            .position(|value| *value > 1)
            .map_or(SpaceCheck::Valid, |index| {
                SpaceCheck::Invalid(SpaceCheckIssue::InvalidValue { index })
            })
    }

    /// Creates a binary space with the given shape.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] if the shape's element count is zero
    /// or overflows `usize`.
    pub fn new(shape: Vec<usize>) -> Result<Self> {
        let num_elements = super::num_elements("MultiBinary", &shape)?;
        if num_elements == 0 {
            return Err(GymnasiumError::SpaceError(
                "MultiBinary space must contain at least one element".to_string(),
            ));
        }

        Ok(Self {
            shape,
            dist: Uniform::new(0, 2).map_err(|err| {
                GymnasiumError::SpaceError(format!(
                    "MultiBinary space cannot create sampling distribution: {err}"
                ))
            })?,
        })
    }

    /// Creates a rank-one binary space with `n` elements.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] if `n` is zero.
    pub fn flat(n: usize) -> Result<Self> {
        Self::new(vec![n])
    }

    /// Tensor dimensions shared by every binary value in the space.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of binary elements, the product of the shape's dimensions.
    ///
    /// # Panics
    ///
    /// Does not panic in practice: [`Self::new`] rejects a shape whose element
    /// count overflows `usize`, and the private shape is never changed afterwards.
    #[must_use]
    pub fn num_elements(&self) -> usize {
        super::num_elements("MultiBinary", &self.shape).expect("validated MultiBinary shape")
    }
}
