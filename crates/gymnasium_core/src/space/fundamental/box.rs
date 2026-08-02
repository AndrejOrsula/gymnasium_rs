use crate::space::{
    with_checked_tensor_values, Space, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform,
    SpaceSemantics,
};
use crate::{
    backend::{DType, TensorLike},
    GymnasiumError, Result,
};
use std::any::Any;

#[derive(Clone)]
pub struct BoxSpace<V>
where
    V: DType + rand::distr::uniform::SampleUniform,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    shape: Vec<usize>,
    bounds: BoxBounds<V>,
    dist: BoxDistribution<V>,
}

impl<T, V> Space<V, T> for BoxSpace<V>
where
    T: TensorLike<V>,
    V: DType + rand::distr::uniform::SampleUniform + std::cmp::PartialOrd + std::fmt::Debug,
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

        with_checked_tensor_values(value, |values| match &self.bounds {
            BoxBounds::Identical((low, high)) => values
                .iter()
                .position(|v| !(v >= low && v <= high))
                .map_or(SpaceCheck::Valid, |index| {
                    SpaceCheck::Invalid(SpaceCheckIssue::OutOfBounds { index })
                }),
            BoxBounds::Independent(bounds) => {
                if values.len() != bounds.len() {
                    return SpaceCheck::Invalid(SpaceCheckIssue::WrongElementCount {
                        expected: bounds.len(),
                        actual: values.len(),
                    });
                }

                values
                    .iter()
                    .zip(bounds.iter())
                    .position(|(v, (low, high))| !(v >= low && v <= high))
                    .map_or(SpaceCheck::Valid, |index| {
                        SpaceCheck::Invalid(SpaceCheckIssue::OutOfBounds { index })
                    })
            }
        })
    }

    fn semantics(&self) -> SpaceSemantics<V> {
        SpaceSemantics::Box {
            shape: self.shape.clone(),
            bounds: self.bounds.clone(),
        }
    }

    fn matches_semantics(&self, other: &SpaceSemantics<V>) -> bool {
        match other {
            SpaceSemantics::Shape { .. } => true,
            SpaceSemantics::Box { shape, bounds } => self.shape == *shape && self.bounds == *bounds,
            _ => false,
        }
    }
}

impl<T, V> SpaceSampleUniform<V, T> for BoxSpace<V>
where
    T: TensorLike<V>,
    V: DType + rand::distr::uniform::SampleUniform + std::cmp::PartialOrd + std::fmt::Debug,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    fn sample(&self, rng: &mut rand::rngs::StdRng) -> Result<T> {
        match &self.dist {
            BoxDistribution::Identical(dist) => {
                let dist = dist.as_ref().map_err(|err| {
                    GymnasiumError::SpaceError(format!("Box space cannot be sampled: {err}"))
                })?;
                let data = rand::distr::Distribution::sample_iter(dist, rng)
                    .take(num_elements(&self.shape)?)
                    .collect::<Vec<V>>();
                T::from_shape_vec(self.shape.as_slice(), data)
            }
            BoxDistribution::Independent(dists) => {
                let data = dists
                    .iter()
                    .map(|dist| {
                        dist.as_ref().map_or_else(
                            |err| {
                                Err(GymnasiumError::SpaceError(format!(
                                    "Box space cannot be sampled: {err}"
                                )))
                            },
                            |dist| Ok(rand::distr::Distribution::sample(dist, rng)),
                        )
                    })
                    .collect::<Result<Vec<V>>>()?;
                T::from_shape_vec(self.shape.as_slice(), data)
            }
        }
    }
}

impl<V> BoxSpace<V>
where
    V: DType + rand::distr::uniform::SampleUniform + std::cmp::PartialOrd + std::fmt::Debug + Copy,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    pub fn new(shape: Vec<usize>, bounds: BoxBounds<V>) -> Result<Self> {
        bounds.validate()?;
        let num_elements = num_elements(&shape)?;

        let dist = match &bounds {
            BoxBounds::Identical((low, high)) => {
                BoxDistribution::Identical(make_uniform(*low, *high))
            }
            BoxBounds::Independent(bounds) => {
                if bounds.len() != num_elements {
                    return Err(GymnasiumError::SpaceError(format!(
                        "Box space must have the same number of bounds as the number of elements \
                            ({:?} [bounds] != {:?} [elements])",
                        bounds.len(),
                        num_elements,
                    )));
                }
                BoxDistribution::Independent(
                    bounds
                        .iter()
                        .map(|(low, high)| make_uniform(*low, *high))
                        .collect(),
                )
            }
        };

        Ok(Self {
            shape,
            bounds,
            dist,
        })
    }

    pub fn new_identical_bounds(shape: Vec<usize>, low: V, high: V) -> Result<Self> {
        Self::new(shape, BoxBounds::Identical((low, high)))
    }

    pub fn new_independent_bounds(shape: Vec<usize>, bounds: Vec<(V, V)>) -> Result<Self> {
        Self::new(shape, BoxBounds::Independent(bounds))
    }

    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub const fn bounds(&self) -> &BoxBounds<V> {
        &self.bounds
    }
}

fn make_uniform<V>(low: V, high: V) -> UniformResult<V>
where
    V: DType + rand::distr::uniform::SampleUniform + std::fmt::Debug,
{
    if has_non_finite_float_bound(&low, &high) {
        return Err(format!("bounds {low:?}..{high:?} are not finite"));
    }

    rand::distr::Uniform::new(low, high).map_err(|err| err.to_string())
}

fn has_non_finite_float_bound<V>(low: &V, high: &V) -> bool
where
    V: DType,
{
    let low = low as &dyn Any;
    let high = high as &dyn Any;

    if let (Some(low), Some(high)) = (low.downcast_ref::<f32>(), high.downcast_ref::<f32>()) {
        return !low.is_finite() || !high.is_finite();
    }

    if let (Some(low), Some(high)) = (low.downcast_ref::<f64>(), high.downcast_ref::<f64>()) {
        return !low.is_finite() || !high.is_finite();
    }

    false
}

/// Unlike [`has_non_finite_float_bound`], infinite bounds are intentionally
/// accepted here: unbounded Box spaces (e.g. `-inf..inf`) are valid for
/// construction/containment (mirrors Python Gymnasium's `Box`), they merely
/// cannot be uniformly sampled from, which `make_uniform` already rejects
/// separately. Only NaN bounds make no sense at all and must be rejected.
fn has_nan_float_bound<V>(low: &V, high: &V) -> bool
where
    V: DType,
{
    let low = low as &dyn Any;
    let high = high as &dyn Any;

    if let (Some(low), Some(high)) = (low.downcast_ref::<f32>(), high.downcast_ref::<f32>()) {
        return low.is_nan() || high.is_nan();
    }

    if let (Some(low), Some(high)) = (low.downcast_ref::<f64>(), high.downcast_ref::<f64>()) {
        return low.is_nan() || high.is_nan();
    }

    false
}

fn num_elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |num_elements, dim| {
        num_elements.checked_mul(*dim).ok_or_else(|| {
            GymnasiumError::SpaceError(format!(
                "Box space shape element count overflows usize ({shape:?})"
            ))
        })
    })
}

#[derive(Clone, Debug, PartialEq)]
pub enum BoxBounds<V> {
    Identical((V, V)),
    Independent(Vec<(V, V)>),
}

impl<V> BoxBounds<V> {
    fn validate(&self) -> Result<()>
    where
        V: DType + std::fmt::Debug + PartialOrd,
    {
        match self {
            Self::Identical((low, high)) => {
                if low > high || has_nan_float_bound(low, high) {
                    return Err(GymnasiumError::SpaceError(format!(
                        "Box space must have valid bounds \
                            ({low:?} [low] > {high:?} [high] or NaN)",
                    )));
                }
            }
            Self::Independent(bounds) => {
                bounds
                    .iter()
                    .enumerate()
                    .try_for_each(|(i, (low, high))| -> Result<()> {
                        if low > high || has_nan_float_bound(low, high) {
                            return Err(GymnasiumError::SpaceError(format!(
                                "Box space must have valid bounds \
                                    ({low:?} [low] > {high:?} [high] or NaN @ index {i})",
                            )));
                        }
                        Ok(())
                    })?;
            }
        }

        Ok(())
    }
}

#[derive(Clone)]
enum BoxDistribution<V>
where
    V: DType + rand::distr::uniform::SampleUniform,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    Identical(UniformResult<V>),
    Independent(Vec<UniformResult<V>>),
}

type UniformResult<V> = std::result::Result<rand::distr::Uniform<V>, String>;

impl<V> std::fmt::Debug for BoxSpace<V>
where
    V: DType
        + rand::distr::uniform::SampleUniform
        + std::cmp::PartialOrd
        + num_traits::ConstZero
        + std::fmt::Debug,
    <V as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "BoxSpace {{ shape: {:?}, bounds: {:?} dtype: {} }}",
            self.shape,
            self.bounds,
            std::any::type_name::<V>(),
        )
    }
}
