use crate::space::{
    Space, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform, SpaceSemantics, try_reserve_space,
    with_checked_tensor_values,
};
use crate::{
    GymnasiumError, Result,
    backend::{DType, TensorLike},
};

/// Cartesian product of discrete spaces.
///
/// Each element `i` admits integer values in `start[i]..start[i] + nvec[i]`.
#[derive(Clone)]
pub struct MultiDiscreteSpace<V>
where
    V: DType + rand::distr::uniform::SampleUniform,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    shape: Vec<usize>,
    nvec: Vec<V>,
    start: Vec<V>,
    end: Vec<V>,
    dist: Vec<rand::distr::Uniform<V>>,
}

impl<T, V> Space<V, T> for MultiDiscreteSpace<V>
where
    T: TensorLike<V>,
    V: DType + rand::distr::uniform::SampleUniform + num_traits::PrimInt + std::fmt::Debug,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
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
    fn check_batched_values(&self, values: &[V]) -> SpaceCheck {
        self.check_values(values)
    }

    fn semantics(&self) -> SpaceSemantics<V> {
        SpaceSemantics::MultiDiscrete {
            shape: self.shape.clone(),
            nvec: self.nvec.clone(),
            start: self.start.clone(),
        }
    }

    fn matches_semantics(&self, other: &SpaceSemantics<V>) -> bool {
        match other {
            SpaceSemantics::Shape { .. } => true,
            SpaceSemantics::MultiDiscrete { shape, nvec, start } => {
                self.shape == *shape && self.nvec == *nvec && self.start == *start
            }
            _ => false,
        }
    }
}

impl<T, V> SpaceSampleUniform<V, T> for MultiDiscreteSpace<V>
where
    T: TensorLike<V>,
    V: DType + rand::distr::uniform::SampleUniform + num_traits::PrimInt + std::fmt::Debug,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    fn sample(&self, rng: &mut rand::rngs::StdRng) -> Result<T> {
        let mut data = try_reserve_space(self.dist.len(), "a MultiDiscrete space sample")?;
        data.extend(
            self.dist
                .iter()
                .map(|dist| rand::distr::Distribution::sample(dist, rng)),
        );
        T::from_shape_vec(self.shape.as_slice(), data)
    }
}

impl<V> MultiDiscreteSpace<V>
where
    V: DType + rand::distr::uniform::SampleUniform + num_traits::PrimInt + std::fmt::Debug,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    /// Value-only membership test shared by [`Space::check`] and
    /// [`Space::check_batched_values`]: the caller has already proven the shape and
    /// contiguity, so only element count and per-element ranges remain.
    fn check_values(&self, values: &[V]) -> SpaceCheck {
        if values.len() != self.nvec.len() {
            return SpaceCheck::Invalid(SpaceCheckIssue::WrongElementCount {
                expected: self.nvec.len(),
                actual: values.len(),
            });
        }

        values
            .iter()
            .zip(self.start.iter().zip(self.end.iter()))
            .position(|(value, (start, end))| value < start || end <= value)
            .map_or(SpaceCheck::Valid, |index| {
                SpaceCheck::Invalid(SpaceCheckIssue::OutOfBounds { index })
            })
    }

    pub fn new(nvec: Vec<V>) -> Result<Self> {
        Self::new_at(nvec.clone(), vec![V::zero(); nvec.len()])
    }

    pub fn new_with_shape(shape: Vec<usize>, nvec: Vec<V>) -> Result<Self> {
        Self::new_at_with_shape(shape, nvec.clone(), vec![V::zero(); nvec.len()])
    }

    pub fn new_at(nvec: Vec<V>, start: Vec<V>) -> Result<Self> {
        Self::new_at_with_shape(vec![nvec.len()], nvec, start)
    }

    pub fn new_at_with_shape(shape: Vec<usize>, nvec: Vec<V>, start: Vec<V>) -> Result<Self> {
        validate_space(&shape, &nvec, &start)?;

        let end = start
            .iter()
            .zip(nvec.iter())
            .map(|(start, n)| {
                start
                    .checked_add(n)
                    .expect("validated MultiDiscrete bounds")
            })
            .collect::<Vec<V>>();
        let dist = start
            .iter()
            .zip(end.iter())
            .map(|(start, end)| rand::distr::Uniform::new(*start, *end))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|err| {
                GymnasiumError::SpaceError(format!(
                    "MultiDiscrete space cannot create sampling distribution: {err}"
                ))
            })?;

        Ok(Self {
            shape,
            nvec,
            start,
            end,
            dist,
        })
    }

    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[must_use]
    pub fn nvec(&self) -> &[V] {
        &self.nvec
    }

    #[must_use]
    pub fn start(&self) -> &[V] {
        &self.start
    }

    #[must_use]
    pub fn end(&self) -> &[V] {
        &self.end
    }
}

fn validate_space<V>(shape: &[usize], nvec: &[V], start: &[V]) -> Result<()>
where
    V: num_traits::PrimInt + std::fmt::Debug,
{
    let num_elements = num_elements(shape)?;
    if num_elements == 0 {
        return Err(GymnasiumError::SpaceError(
            "MultiDiscrete space must contain at least one element".to_string(),
        ));
    }
    if nvec.len() != num_elements {
        return Err(GymnasiumError::SpaceError(format!(
            "MultiDiscrete nvec must match shape element count ({:?} [nvec] != {:?} [elements])",
            nvec.len(),
            num_elements,
        )));
    }
    if start.len() != nvec.len() {
        return Err(GymnasiumError::SpaceError(format!(
            "MultiDiscrete start must match nvec length ({:?} [start] != {:?} [nvec])",
            start.len(),
            nvec.len(),
        )));
    }

    for (index, (n, start)) in nvec.iter().zip(start.iter()).enumerate() {
        if *n <= V::zero() {
            return Err(GymnasiumError::SpaceError(format!(
                "MultiDiscrete nvec values must be positive ({n:?} @ index {index})"
            )));
        }
        if start.checked_add(n).is_none() {
            return Err(GymnasiumError::SpaceError(format!(
                "MultiDiscrete space overflows at index {index} ({start:?} + {n:?})"
            )));
        }
    }

    Ok(())
}

fn num_elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |num_elements, dim| {
        num_elements.checked_mul(*dim).ok_or_else(|| {
            GymnasiumError::SpaceError(format!(
                "MultiDiscrete space shape element count overflows usize ({shape:?})"
            ))
        })
    })
}

impl<V> std::fmt::Debug for MultiDiscreteSpace<V>
where
    V: DType + rand::distr::uniform::SampleUniform + num_traits::PrimInt + std::fmt::Debug,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MultiDiscreteSpace {{ shape: {:?}, nvec: {:?}, start: {:?}, dtype: {} }}",
            self.shape,
            self.nvec,
            self.start,
            std::any::type_name::<V>(),
        )
    }
}
