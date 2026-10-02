use crate::space::{
    Space, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform, SpaceSemantics, try_reserve_space,
    with_checked_tensor_values,
};
use crate::{GymnasiumError, Result, backend::TensorLike};

/// Multi-dimensional binary space with values in `{0, 1}`.
#[derive(Clone, Debug)]
pub struct MultiBinarySpace {
    shape: Vec<usize>,
    dist: rand::distr::Uniform<u8>,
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

        with_checked_tensor_values(value, |values| self.check_values(values))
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
            _ => false,
        }
    }
}

impl<T> SpaceSampleUniform<u8, T> for MultiBinarySpace
where
    T: TensorLike<u8>,
{
    fn sample(&self, rng: &mut rand::rngs::StdRng) -> Result<T> {
        let num_elements = self.num_elements();
        let mut data = try_reserve_space(num_elements, "a MultiBinary space sample")?;
        data.extend((0..num_elements).map(|_| rand::distr::Distribution::sample(&self.dist, rng)));
        T::from_shape_vec(self.shape.as_slice(), data)
    }
}

impl MultiBinarySpace {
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

    pub fn new(shape: Vec<usize>) -> Result<Self> {
        let num_elements = num_elements(&shape)?;
        if num_elements == 0 {
            return Err(GymnasiumError::SpaceError(
                "MultiBinary space must contain at least one element".to_string(),
            ));
        }

        Ok(Self {
            shape,
            dist: rand::distr::Uniform::new(0, 2).map_err(|err| {
                GymnasiumError::SpaceError(format!(
                    "MultiBinary space cannot create sampling distribution: {err}"
                ))
            })?,
        })
    }

    pub fn flat(n: usize) -> Result<Self> {
        Self::new(vec![n])
    }

    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[must_use]
    pub fn num_elements(&self) -> usize {
        num_elements(&self.shape).expect("validated MultiBinary shape")
    }
}

fn num_elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |num_elements, dim| {
        num_elements.checked_mul(*dim).ok_or_else(|| {
            GymnasiumError::SpaceError(format!(
                "MultiBinary space shape element count overflows usize ({shape:?})"
            ))
        })
    })
}
