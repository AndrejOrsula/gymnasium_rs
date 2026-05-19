use crate::space::{tensor_values, Space, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform};
use crate::{
    backend::{DType, TensorLike},
    GymnasiumError, Result,
};
use std::{any::Any, ops::Range};

#[derive(Clone)]
pub struct BoxSpace<V>
where
    V: DType + rand::distributions::uniform::SampleUniform,
    <V as rand::distributions::uniform::SampleUniform>::Sampler: Clone,
{
    shape: Vec<usize>,
    bounds: BoxBounds<V>,
    dist: BoxDistribution<V>,
}

impl<T, V> Space<V, T> for BoxSpace<V>
where
    T: TensorLike<V>,
    V: DType + rand::distributions::uniform::SampleUniform + std::cmp::PartialOrd + std::fmt::Debug,
    <V as rand::distributions::uniform::SampleUniform>::Sampler: Clone,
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

        match &self.bounds {
            BoxBounds::Identical((low, high)) => values
                .iter()
                .position(|v| v < low || high < v)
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
                    .position(|(v, (low, high))| v < low || high < v)
                    .map_or(SpaceCheck::Valid, |index| {
                        SpaceCheck::Invalid(SpaceCheckIssue::OutOfBounds { index })
                    })
            }
        }
    }
}

impl<T, V> SpaceSampleUniform<V, T> for BoxSpace<V>
where
    T: TensorLike<V>,
    V: DType + rand::distributions::uniform::SampleUniform + std::cmp::PartialOrd + std::fmt::Debug,
    <V as rand::distributions::uniform::SampleUniform>::Sampler: Clone,
{
    fn sample(&self, rng: &mut rand::rngs::SmallRng) -> Result<T> {
        match &self.dist {
            BoxDistribution::Identical(dist) => {
                let dist = dist.as_ref().map_err(|err| {
                    GymnasiumError::SpaceError(format!("Box space cannot be sampled: {err}"))
                })?;
                let data = rand::distributions::Distribution::sample_iter(dist, rng)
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
                            |dist| Ok(rand::distributions::Distribution::sample(dist, rng)),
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
    V: DType
        + rand::distributions::uniform::SampleUniform
        + std::cmp::PartialOrd
        + std::fmt::Debug
        + Copy,
    <V as rand::distributions::uniform::SampleUniform>::Sampler: Clone,
    rand::distributions::Uniform<V>: From<Range<V>>,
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
    V: DType + rand::distributions::uniform::SampleUniform + std::fmt::Debug,
    rand::distributions::Uniform<V>: From<Range<V>>,
{
    if has_non_finite_float_bound(&low, &high) {
        return Err(format!("bounds {low:?}..{high:?} are not finite"));
    }

    Ok(rand::distributions::Uniform::from(
        low.clone()..high.clone(),
    ))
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

fn num_elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |num_elements, dim| {
        num_elements.checked_mul(*dim).ok_or_else(|| {
            GymnasiumError::SpaceError(format!(
                "Box space shape element count overflows usize ({shape:?})"
            ))
        })
    })
}

#[derive(Clone, Debug)]
pub enum BoxBounds<V> {
    Identical((V, V)),
    Independent(Vec<(V, V)>),
}

impl<V> BoxBounds<V> {
    fn validate(&self) -> Result<()>
    where
        V: std::fmt::Debug + PartialOrd,
    {
        match self {
            Self::Identical((low, high)) => {
                if low >= high {
                    return Err(GymnasiumError::SpaceError(format!(
                        "Box space must have valid bounds \
                            ({low:?} [low] >= {high:?} [high])",
                    )));
                }
            }
            Self::Independent(bounds) => {
                bounds
                    .iter()
                    .enumerate()
                    .try_for_each(|(i, (low, high))| -> Result<()> {
                        if low >= high {
                            return Err(GymnasiumError::SpaceError(format!(
                                "Box space must have valid bounds \
                                    ({low:?} [low] >= {high:?} [high] @ index {i})",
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
    V: DType + rand::distributions::uniform::SampleUniform,
    <V as rand::distributions::uniform::SampleUniform>::Sampler: Clone,
{
    Identical(UniformResult<V>),
    Independent(Vec<UniformResult<V>>),
}

type UniformResult<V> = std::result::Result<rand::distributions::Uniform<V>, String>;

impl<V> std::fmt::Debug for BoxSpace<V>
where
    V: DType
        + rand::distributions::uniform::SampleUniform
        + std::cmp::PartialOrd
        + num_traits::ConstZero
        + std::fmt::Debug,
    <V as rand::distributions::uniform::SampleUniform>::Sampler: Clone,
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

// #[cfg(test)]
// mod tests {
//     use super::*;
//     use dfdx::{
//         shapes::Const,
//         tensor::{AutoDevice, TensorFrom},
//     };

//     const NUM_SAMPLES: usize = 10;

//     #[test]
//     fn trait_impls() {
//         // Arrange
//         fn trait_impls_noop<T: Sized + Send + Sync + Unpin + Clone + Debug>() {}

//         // Act (successful compilation serves as the assertion)
//         trait_impls_noop::<BoxSpace<(Const<1>,), usize, AutoDevice>>();
//     }

//     #[test]
//     fn invalid_bounds_u8() {
//         // Arrange
//         let dev = AutoDevice::default();

//         // Act + Assert
//         assert!(BoxSpace::new(
//             u8::MAX,
//             0,
//             (Const::<16>, Const::<16>, Const::<3>),
//             dev,
//             None
//         )
//         .is_err());
//     }

//     #[test]
//     fn invalid_bounds_f64() {
//         // Arrange
//         let dev = AutoDevice::default();

//         // Act + Assert
//         assert!(BoxSpace::new(f64::MIN_POSITIVE, 0.0, (Const::<8>,), dev, None).is_err());
//     }

//     #[test]
//     fn contains_u16() -> Result<()> {
//         // Arrange
//         let dev = AutoDevice::default();
//         let space: BoxSpace<_, u16, _> =
//             BoxSpace::new(10, 100, (Const::<2>, Const::<2>), dev.clone(), None)?;

//         // Act + Assert
//         assert!(space.contains(&dev.tensor([[10, 10], [10, 10]])));
//         assert!(space.contains(&dev.tensor([[50, 50], [50, 50]])));
//         assert!(space.contains(&dev.tensor([[100, 100], [100, 100]])));
//         assert!(!space.contains(&dev.tensor([[101, 50], [50, 50]])));
//         assert!(!space.contains(&dev.tensor([[50, 50], [50, 9]])));
//         assert!(!space.contains(&dev.tensor([[50, u16::MIN], [u16::MAX, 0]])));

//         Ok(())
//     }

//     #[test]
//     fn sample_f64() -> Result<()> {
//         // Arrange
//         let dev = AutoDevice::default();
//         let space: BoxSpace<(Const<3>,), f64, _> =
//             BoxSpace::new(-1.0, 1.0, Default::default(), dev, None)?;

//         let mut all_samples = Vec::new();
//         for _ in 0..NUM_SAMPLES {
//             // Act
//             let sample = space.sample();

//             // Assert (sample must be in space)
//             assert!(space.contains(&sample));

//             // Act
//             all_samples.push(sample);
//         }

//         // Assert (samples must differ)
//         let mut is_different = false;
//         'outer: for i in 0..NUM_SAMPLES {
//             for j in 0..NUM_SAMPLES {
//                 if i != j {
//                     is_different = true;
//                     break 'outer;
//                 }
//             }
//         }
//         assert!(
//             is_different,
//             "All samples are the same ({:?})",
//             all_samples[0]
//         );

//         Ok(())
//     }
// }
