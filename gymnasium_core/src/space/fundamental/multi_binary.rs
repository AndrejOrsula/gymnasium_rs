use crate::space::{tensor_values, Space, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform};
use crate::{backend::TensorLike, GymnasiumError, Result};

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

        if !value.is_contiguous() {
            return SpaceCheck::Invalid(SpaceCheckIssue::NonContiguous);
        }

        let values = match tensor_values(value) {
            Ok(values) => values,
            Err(reason) => {
                return SpaceCheck::Invalid(SpaceCheckIssue::TensorReadError { reason });
            }
        };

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
}

impl<T> SpaceSampleUniform<u8, T> for MultiBinarySpace
where
    T: TensorLike<u8>,
{
    fn sample(&self, rng: &mut rand::rngs::SmallRng) -> Result<T> {
        let data = rand::distr::Distribution::sample_iter(&self.dist, rng)
            .take(self.num_elements())
            .collect::<Vec<u8>>();
        T::from_shape_vec(self.shape.as_slice(), data)
    }
}

impl MultiBinarySpace {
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
