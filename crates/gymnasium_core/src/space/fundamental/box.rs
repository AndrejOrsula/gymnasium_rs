use std::any::{self, Any};
use std::fmt::{self, Debug, Formatter};

use num_traits::ConstZero;
use rand::distr::uniform::SampleUniform;
use rand::distr::{Distribution, Uniform};
use rand::rngs::StdRng;

use crate::backend::{DType, TensorLike};
use crate::space::{Space, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform, SpaceSemantics};
use crate::{GymnasiumError, Result, space};

/// A Gymnasium `Box` space with a fixed tensor shape and validated value bounds.
#[derive(Clone)]
pub struct BoxSpace<V>
where
    V: DType + SampleUniform,
    <V as SampleUniform>::Sampler: Clone,
{
    shape: Vec<usize>,
    /// Element count of `shape`, computed once at construction. `shape` is
    /// immutable afterwards, so `check` and `sample` read this instead of
    /// refolding the checked product on every membership test or draw.
    num_elements: usize,
    bounds: BoxBounds<V>,
    dist: BoxDistribution<V>,
}

impl<V> BoxSpace<V>
where
    V: DType + SampleUniform + PartialOrd,
    <V as SampleUniform>::Sampler: Clone,
{
    /// Value-only membership test shared by [`Space::check`] and
    /// [`Space::check_batched_values`]: the caller has already proven the shape and
    /// contiguity, so only element count and bounds remain.
    fn check_values(&self, values: &[V]) -> SpaceCheck {
        match &self.bounds {
            BoxBounds::Identical((low, high)) => {
                if values.len() != self.num_elements {
                    return SpaceCheck::Invalid(SpaceCheckIssue::WrongElementCount {
                        expected: self.num_elements,
                        actual: values.len(),
                    });
                }

                values
                    .iter()
                    .position(|v| !(v >= low && v <= high))
                    .map_or(SpaceCheck::Valid, |index| {
                        SpaceCheck::Invalid(SpaceCheckIssue::OutOfBounds { index })
                    })
            }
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
        }
    }
}

impl<T, V> Space<V, T> for BoxSpace<V>
where
    T: TensorLike<V>,
    V: DType + SampleUniform + PartialOrd + Debug,
    <V as SampleUniform>::Sampler: Clone,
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
    fn check_batched_values(&self, values: &[V]) -> SpaceCheck {
        self.check_values(values)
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
            SpaceSemantics::Box { shape, bounds } => {
                self.shape == *shape && self.bounds.accepts_same_values(bounds, self.num_elements)
            }
            SpaceSemantics::Discrete { .. }
            | SpaceSemantics::MultiBinary { .. }
            | SpaceSemantics::MultiDiscrete { .. }
            | SpaceSemantics::Text { .. }
            | SpaceSemantics::Tuple { .. }
            | SpaceSemantics::Dict { .. }
            | SpaceSemantics::Batch { .. } => false,
        }
    }

    /// Float boxes relax to the fully unbounded `-inf..inf` box of the same shape (valid for
    /// membership, unsampleable — the documented semantics of infinite bounds on
    /// [`BoxSpace::new`]). Non-float dtypes have no infinities and return `None`.
    fn unbounded_like(&self) -> Option<Self> {
        let (low, high) = infinite_float_pair::<V>()?;
        Some(Self {
            shape: self.shape.clone(),
            num_elements: self.num_elements,
            bounds: BoxBounds::Identical((low.clone(), high.clone())),
            // Matches what `make_bound_sampler` produces for any non-finite float pair.
            dist: BoxDistribution::Identical(BoundSampler::Unsampleable(format!(
                "bounds {low:?}..{high:?} are not finite"
            ))),
        })
    }
}

/// The `(-inf, +inf)` pair for `V` when `V` is one of the primitive float dtypes, else `None`.
///
/// Mirrors the `dyn Any` dtype probing of [`has_non_finite_float_bound`]: `DType` is externally
/// implementable, so only the dtypes that provably have IEEE infinities participate.
fn infinite_float_pair<V: DType>() -> Option<(V, V)> {
    fn as_dtype<V: DType, S: 'static>(value: S) -> Option<V> {
        (&value as &dyn Any).downcast_ref::<V>().cloned()
    }

    if let (Some(low), Some(high)) = (
        as_dtype::<V, f32>(f32::NEG_INFINITY),
        as_dtype::<V, f32>(f32::INFINITY),
    ) {
        return Some((low, high));
    }
    if let (Some(low), Some(high)) = (
        as_dtype::<V, f64>(f64::NEG_INFINITY),
        as_dtype::<V, f64>(f64::INFINITY),
    ) {
        return Some((low, high));
    }
    None
}

impl<T, V> SpaceSampleUniform<V, T> for BoxSpace<V>
where
    T: TensorLike<V>,
    V: DType + SampleUniform + PartialOrd + Debug,
    <V as SampleUniform>::Sampler: Clone,
{
    fn sample(&self, rng: &mut StdRng) -> Result<T> {
        let num_elements = self.num_elements;
        match &self.dist {
            BoxDistribution::Identical(sampler) => {
                let data = match sampler {
                    BoundSampler::Singleton(value) => {
                        let mut data =
                            space::try_reserve_space(num_elements, "a Box space sample")?;
                        data.resize(num_elements, value.clone());
                        data
                    }
                    BoundSampler::Uniform(dist) => {
                        let mut data =
                            space::try_reserve_space(num_elements, "a Box space sample")?;
                        data.extend((0..num_elements).map(|_| Distribution::sample(dist, rng)));
                        data
                    }
                    BoundSampler::Unsampleable(err) => {
                        return Err(GymnasiumError::SpaceError(format!(
                            "Box space cannot be sampled: {err}"
                        )));
                    }
                };
                T::from_shape_vec(self.shape.as_slice(), data)
            }
            BoxDistribution::Independent(samplers) => {
                let mut data = space::try_reserve_space(samplers.len(), "a Box space sample")?;
                for sampler in samplers {
                    let value = match sampler {
                        BoundSampler::Singleton(value) => value.clone(),
                        BoundSampler::Uniform(dist) => Distribution::sample(dist, rng),
                        BoundSampler::Unsampleable(err) => {
                            return Err(GymnasiumError::SpaceError(format!(
                                "Box space cannot be sampled: {err}"
                            )));
                        }
                    };
                    data.push(value);
                }
                T::from_shape_vec(self.shape.as_slice(), data)
            }
        }
    }
}

impl<V> BoxSpace<V>
where
    V: DType + SampleUniform + PartialOrd + Debug + Copy,
    <V as SampleUniform>::Sampler: Clone,
{
    /// Create a Box space from validated bounds.
    ///
    /// Sampling semantics per bound pair, chosen to match membership
    /// ([`Space::contains`] accepts `low <= v <= high`):
    ///
    /// - `low == high` (finite): a singleton domain. Sampling deterministically
    ///   returns the single member value without consuming the RNG.
    /// - `low < high`, primitive integer dtype: a uniform draw over the
    ///   inclusive `[low, high]`, so the upper bound that membership accepts is
    ///   actually sampled.
    /// - `low < high`, float or externally implemented `SampleUniform` dtype:
    ///   the legacy half-open `[low, high)` draw. For floats this also mirrors
    ///   Python Gymnasium's bounded `Box` sampling.
    /// - non-finite float bounds: valid for construction and membership
    ///   (mirroring Python Gymnasium's unbounded `Box`), but uniform sampling is
    ///   rejected with a typed error.
    /// - finite float bounds whose span `high - low` overflows the dtype, such
    ///   as `-f32::MAX..f32::MAX`: also valid for construction and membership,
    ///   and also rejected by uniform sampling. Python Gymnasium samples a
    ///   float32 `Box` in float64 and so can draw from such a span; it cannot
    ///   for float64 either.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] if any bound pair has `low > high` or
    /// a NaN float bound, the shape's element count overflows `usize`, or
    /// [`BoxBounds::Independent`] does not hold exactly one pair per element.
    /// Returns [`GymnasiumError::ValueError`] if the per-element samplers cannot be
    /// allocated.
    pub fn new(shape: Vec<usize>, bounds: BoxBounds<V>) -> Result<Self> {
        bounds.validate()?;
        let num_elements = super::num_elements("Box", &shape)?;

        let dist = match &bounds {
            BoxBounds::Identical((low, high)) => {
                BoxDistribution::Identical(make_bound_sampler(*low, *high))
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
                let mut samplers =
                    space::try_reserve_space(bounds.len(), "Box space bound samplers")?;
                samplers.extend(
                    bounds
                        .iter()
                        .map(|(low, high)| make_bound_sampler(*low, *high)),
                );
                BoxDistribution::Independent(samplers)
            }
        };

        Ok(Self {
            shape,
            num_elements,
            bounds,
            dist,
        })
    }

    /// Creates a Box space whose elements all share the bounds `[low, high]`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::new`] with [`BoxBounds::Identical`].
    pub fn new_identical_bounds(shape: Vec<usize>, low: V, high: V) -> Result<Self> {
        Self::new(shape, BoxBounds::Identical((low, high)))
    }

    /// Creates a Box space with one `(low, high)` pair per element, in row-major
    /// order.
    ///
    /// # Errors
    ///
    /// Same as [`Self::new`] with [`BoxBounds::Independent`].
    pub fn new_independent_bounds(shape: Vec<usize>, bounds: Vec<(V, V)>) -> Result<Self> {
        Self::new(shape, BoxBounds::Independent(bounds))
    }

    /// Tensor dimensions shared by every value in the space.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Bounds applied to every element or stored independently in row-major order.
    pub const fn bounds(&self) -> &BoxBounds<V> {
        &self.bounds
    }
}

/// Build the per-bound sampler described on [`BoxSpace::new`].
///
/// Bound-pair validity (`low <= high`, no NaN) is owned by [`BoxBounds::validate`]
/// and has already been checked when this runs; this function only decides HOW a
/// valid pair samples. Every non-primitive-integer `low < high` pair keeps the
/// exact half-open `Uniform::new(low, high)` draw so external sampling streams
/// stay byte-identical.
fn make_bound_sampler<V>(low: V, high: V) -> BoundSampler<V>
where
    V: DType + SampleUniform + PartialOrd + Debug,
    <V as SampleUniform>::Sampler: Clone,
{
    if has_non_finite_float_bound(&low, &high) {
        return BoundSampler::Unsampleable(format!("bounds {low:?}..{high:?} are not finite"));
    }

    if low == high {
        return BoundSampler::Singleton(low);
    }

    let uniform = if is_primitive_integer_value(&low) {
        Uniform::new_inclusive(low, high)
    } else {
        // Preserve the earlier half-open stream for floats and every
        // externally implementable `SampleUniform` dtype. Only the primitive
        // integer families have an unambiguous inclusive membership contract here.
        Uniform::new(low, high)
    };
    match uniform {
        Ok(dist) => BoundSampler::Uniform(dist),
        Err(err) => BoundSampler::Unsampleable(err.to_string()),
    }
}

/// Whether the dtype behind `value` is one of Rust's primitive integer types.
///
/// `DType` and `SampleUniform` are externally implementable, so treating every
/// non-float as an integer would silently change custom sampling streams.
fn is_primitive_integer_value<V>(value: &V) -> bool
where
    V: DType,
{
    let value = value as &dyn Any;
    value.is::<u8>()
        || value.is::<u16>()
        || value.is::<u32>()
        || value.is::<u64>()
        || value.is::<u128>()
        || value.is::<usize>()
        || value.is::<i8>()
        || value.is::<i16>()
        || value.is::<i32>()
        || value.is::<i64>()
        || value.is::<i128>()
        || value.is::<isize>()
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
/// cannot be uniformly sampled from, which [`make_bound_sampler`] already
/// rejects separately. Only NaN bounds make no sense at all and must be
/// rejected.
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

/// Lower and upper bounds for a [`BoxSpace`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoxBounds<V> {
    /// One bound pair shared by every element.
    Identical((V, V)),
    /// One bound pair per element in row-major order.
    Independent(Vec<(V, V)>),
}

impl<V> BoxBounds<V> {
    /// Whether both bound sets admit the same values over `num_elements` elements, whichever
    /// representation each uses: `Identical(p)` equals `Independent` bounds that repeat `p` for
    /// every element, as Gymnasium compares bound arrays rather than how they were written.
    /// Bounds themselves are still compared exactly.
    fn accepts_same_values(&self, other: &Self, num_elements: usize) -> bool
    where
        V: PartialEq,
    {
        match (self, other) {
            (Self::Identical(left), Self::Identical(right)) => left == right,
            (Self::Independent(left), Self::Independent(right)) => left == right,
            (Self::Identical(pair), Self::Independent(bounds))
            | (Self::Independent(bounds), Self::Identical(pair)) => {
                bounds.len() == num_elements && bounds.iter().all(|bound| bound == pair)
            }
        }
    }

    fn validate(&self) -> Result<()>
    where
        V: DType + Debug + PartialOrd,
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
                for (i, (low, high)) in bounds.iter().enumerate() {
                    if low > high || has_nan_float_bound(low, high) {
                        return Err(GymnasiumError::SpaceError(format!(
                            "Box space must have valid bounds \
                                ({low:?} [low] > {high:?} [high] or NaN @ index {i})",
                        )));
                    }
                }
            }
        }

        Ok(())
    }
}

#[derive(Clone)]
enum BoxDistribution<V>
where
    V: DType + SampleUniform,
    <V as SampleUniform>::Sampler: Clone,
{
    Identical(BoundSampler<V>),
    Independent(Vec<BoundSampler<V>>),
}

/// How one validated bound pair samples; see [`BoxSpace::new`] for the policy.
#[derive(Clone)]
enum BoundSampler<V>
where
    V: DType + SampleUniform,
    <V as SampleUniform>::Sampler: Clone,
{
    /// `low == high`: the single member value, returned without consuming the RNG.
    Singleton(V),
    /// `low < high`: primitive integers draw over `[low, high]`; floats and
    /// external `SampleUniform` dtypes preserve the legacy `[low, high)` stream.
    Uniform(Uniform<V>),
    /// Valid for membership but not uniformly sampleable (e.g. infinite float
    /// bounds); sampling reports this reason as a typed error.
    Unsampleable(String),
}

impl<V> Debug for BoxSpace<V>
where
    V: DType + SampleUniform + PartialOrd + ConstZero + Debug,
    <V as SampleUniform>::Sampler: Clone,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BoxSpace {{ shape: {:?}, bounds: {:?} dtype: {} }}",
            self.shape,
            self.bounds,
            any::type_name::<V>(),
        )
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use ndarray::{Array, IxDyn};

    use super::*;
    use crate::space::SpaceCompatibility;

    type F32Tensor = Array<f32, IxDyn>;
    type UsizeTensor = Array<usize, IxDyn>;

    #[test]
    fn compatibility_compares_bound_values_not_their_representation() {
        let compatible = |left: &BoxSpace<f32>, right: &BoxSpace<f32>| {
            matches!(
                Space::<f32, F32Tensor>::compatibility(left, right),
                SpaceCompatibility::Compatible
            ) && matches!(
                Space::<f32, F32Tensor>::compatibility(right, left),
                SpaceCompatibility::Compatible
            )
        };
        let identical = BoxSpace::<f32>::new_identical_bounds(vec![2], -1.0, 1.0).unwrap();
        let repeated =
            BoxSpace::<f32>::new_independent_bounds(vec![2], vec![(-1.0, 1.0); 2]).unwrap();
        assert!(compatible(&identical, &repeated));

        let differing =
            BoxSpace::<f32>::new_independent_bounds(vec![2], vec![(-1.0, 1.0), (-1.0, 2.0)])
                .unwrap();
        assert!(!compatible(&identical, &differing));
        let wider = BoxSpace::<f32>::new_identical_bounds(vec![2], -1.0, 2.0).unwrap();
        assert!(!compatible(&identical, &wider));
        let other_shape = BoxSpace::<f32>::new_identical_bounds(vec![1, 2], -1.0, 1.0).unwrap();
        assert!(!compatible(&identical, &other_shape));

        let empty_identical = BoxSpace::<f32>::new_identical_bounds(vec![0], -1.0, 1.0).unwrap();
        let empty_independent = BoxSpace::<f32>::new_independent_bounds(vec![0], vec![]).unwrap();
        assert!(compatible(&empty_identical, &empty_independent));
    }

    #[test]
    fn unbounded_like_relaxes_float_bounds_but_keeps_the_shape() {
        let bounded =
            BoxSpace::<f32>::new_independent_bounds(vec![2], vec![(-1.0, 1.0), (0.0, 2.0)])
                .expect("valid bounded box");

        let unbounded = Space::<f32, F32Tensor>::unbounded_like(&bounded)
            .expect("float boxes have an unbounded counterpart");

        assert_eq!(Space::<f32, F32Tensor>::shape(&unbounded), &[2]);
        assert_eq!(
            unbounded.bounds(),
            &BoxBounds::Identical((f32::NEG_INFINITY, f32::INFINITY))
        );
        let out_of_original_bounds =
            F32Tensor::from_shape_vec(IxDyn(&[2]), vec![-1_000.0, 1_000.0]).expect("valid tensor");
        assert!(
            !bounded.contains(&out_of_original_bounds),
            "fixture value must violate the original bounds"
        );
        assert!(
            unbounded.contains(&out_of_original_bounds),
            "the unbounded counterpart accepts any finite value"
        );
        // Infinite bounds are valid for membership but unsampleable, per `BoxSpace::new`.
        let err = SpaceSampleUniform::<f32, F32Tensor>::sample_seeded(&unbounded, 0)
            .expect_err("an unbounded box must reject uniform sampling");
        assert!(
            err.to_string().contains("not finite"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_finite_span_beyond_the_dtype_range_is_a_typed_sampling_error() {
        let wide = BoxSpace::<f32>::new_identical_bounds(vec![2], -f32::MAX, f32::MAX)
            .expect("finite bounds are valid for construction");
        let value =
            F32Tensor::from_shape_vec(IxDyn(&[2]), vec![-1e38, 1e38]).expect("valid tensor");
        assert!(wide.contains(&value), "membership still holds");
        drop(
            SpaceSampleUniform::<f32, F32Tensor>::sample_seeded(&wide, 0)
                .expect_err("a span that overflows f32 cannot be sampled uniformly"),
        );
    }

    #[test]
    fn unbounded_like_is_absent_for_non_float_dtypes() {
        let integer_box =
            BoxSpace::<usize>::new_identical_bounds(vec![1], 0, 10).expect("valid integer box");
        assert!(
            Space::<usize, UsizeTensor>::unbounded_like(&integer_box).is_none(),
            "integer dtypes have no infinities and therefore no unbounded counterpart"
        );
    }
}
