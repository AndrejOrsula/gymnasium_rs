//! Tensor products of integer discrete spaces.

use crate::backend::{DType, TensorLike};
use crate::space::{Space, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform, SpaceSemantics};
use crate::{GymnasiumError, Result, space};
use num_traits::PrimInt;
use rand::distr::uniform::SampleUniform;
use rand::distr::{Distribution, Uniform};
use rand::rngs::StdRng;
use std::any;
use std::fmt::{self, Debug, Formatter};

/// Cartesian product of discrete spaces.
///
/// Each element `i` admits integer values in `start[i]..start[i] + nvec[i]`.
#[derive(Clone)]
pub struct MultiDiscreteSpace<V>
where
    V: DType + SampleUniform,
    <V as SampleUniform>::Sampler: Clone,
{
    shape: Vec<usize>,
    nvec: Vec<V>,
    start: Vec<V>,
    end: Vec<V>,
    dist: Vec<Uniform<V>>,
}

impl<T, V> Space<V, T> for MultiDiscreteSpace<V>
where
    T: TensorLike<V>,
    V: DType + SampleUniform + PrimInt + Debug,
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
            SpaceSemantics::Box { .. }
            | SpaceSemantics::Discrete { .. }
            | SpaceSemantics::MultiBinary { .. }
            | SpaceSemantics::Text { .. }
            | SpaceSemantics::Tuple { .. }
            | SpaceSemantics::Dict { .. }
            | SpaceSemantics::Batch { .. } => false,
        }
    }
}

impl<T, V> SpaceSampleUniform<V, T> for MultiDiscreteSpace<V>
where
    T: TensorLike<V>,
    V: DType + SampleUniform + PrimInt + Debug,
    <V as SampleUniform>::Sampler: Clone,
{
    fn sample(&self, rng: &mut StdRng) -> Result<T> {
        let mut data = space::try_reserve_space(self.dist.len(), "a MultiDiscrete space sample")?;
        data.extend(self.dist.iter().map(|dist| Distribution::sample(dist, rng)));
        T::from_shape_vec(self.shape.as_slice(), data)
    }
}

impl<V> MultiDiscreteSpace<V>
where
    V: DType + SampleUniform + PrimInt + Debug,
    <V as SampleUniform>::Sampler: Clone,
{
    /// Sample from per-component masks or probability vectors.
    ///
    /// Each input is a flat concatenation of component vectors, with lengths
    /// given by `nvec`; masks and probabilities are mutually exclusive. A
    /// component whose mask is entirely false returns its `start` value.
    /// Each component draws only when its mask enables multiple values or its
    /// probability vector has multiple positive entries.
    /// Probabilities must be finite, lie in `[0, 1]`, and sum to one within
    /// Python Gymnasium's `np.isclose` tolerance (`1e-8 + 1e-5`) in every
    /// component. Zero-probability entries are never selected. Every component
    /// is validated before the first draw, so an `Err` leaves `rng` untouched.
    /// With neither input, use [`SpaceSampleUniform::sample`] to retain its RNG stream.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if both `mask` and `probability` are
    /// given, the summed component counts overflow `usize`, an input's length is
    /// not that sum, a probability component is non-finite, outside `[0, 1]`, or
    /// does not sum to one within tolerance, or sample storage cannot be
    /// allocated. Returns [`GymnasiumError::SpaceError`] if a component count does
    /// not fit `usize`. Propagates tensor errors from
    /// [`TensorLike::from_shape_vec`], which runs after the draws.
    pub fn sample_with_mask<T>(
        &self,
        rng: &mut StdRng,
        mask: Option<&[bool]>,
        probability: Option<&[f64]>,
    ) -> Result<T>
    where
        T: TensorLike<V>,
    {
        if mask.is_some() && probability.is_some() {
            return Err(GymnasiumError::ValueError(
                "mask and probability are mutually exclusive".into(),
            ));
        }
        let count_at = |index: usize, count: V| {
            count.to_usize().ok_or_else(|| {
                GymnasiumError::SpaceError(format!("invalid MultiDiscrete count at index {index}"))
            })
        };
        let mut expected = 0usize;
        for (index, &n) in self.nvec.iter().enumerate() {
            let count = count_at(index, n)?;
            expected = expected.checked_add(count).ok_or_else(|| {
                GymnasiumError::ValueError("MultiDiscrete mask length overflows usize".into())
            })?;
        }
        for len in [mask.map(<[bool]>::len), probability.map(<[f64]>::len)]
            .into_iter()
            .flatten()
        {
            if len != expected {
                return Err(GymnasiumError::ValueError(format!(
                    "MultiDiscrete mask/probability length must be {expected}, got {len}"
                )));
            }
        }
        // Validate every component before drawing so a malformed later component cannot
        // advance the RNG and then fail.
        if let Some(probability) = probability {
            let mut cursor = 0;
            for (index, &count) in self.nvec.iter().enumerate() {
                let count = count_at(index, count)?;
                space::validate_probability(&probability[cursor..cursor + count], count).map_err(
                    |error| {
                        GymnasiumError::ValueError(format!(
                            "MultiDiscrete probability component {index}: {error}"
                        ))
                    },
                )?;
                cursor += count;
            }
        }
        let mut data = space::try_reserve_space(self.nvec.len(), "a MultiDiscrete space sample")?;
        let mut cursor = 0;
        for (index, (&count, &start)) in self.nvec.iter().zip(&self.start).enumerate() {
            let count = count_at(index, count)?;
            let offset = if let Some(mask) = mask {
                Some(space::sample_mask(&mask[cursor..cursor + count], rng))
            } else {
                probability.map(|probability| {
                    space::draw_probability(&probability[cursor..cursor + count], rng)
                })
            };
            let sampled = match offset {
                Some(offset) => {
                    start
                        + V::from(offset).ok_or_else(|| {
                            GymnasiumError::ValueError("sample offset does not fit dtype".into())
                        })?
                }
                None => Distribution::sample(&self.dist[index], rng),
            };
            data.push(sampled);
            cursor += count;
        }
        T::from_shape_vec(self.shape.as_slice(), data)
    }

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
            .zip(self.start.iter().zip(&self.end))
            .position(|(value, (start, end))| value < start || end <= value)
            .map_or(SpaceCheck::Valid, |index| {
                SpaceCheck::Invalid(SpaceCheckIssue::OutOfBounds { index })
            })
    }

    /// Creates a rank-one space whose element `i` admits `0..nvec[i]`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::new_at_with_shape`] with zero starts.
    pub fn new(nvec: Vec<V>) -> Result<Self> {
        let mut start = space::try_reserve_space(nvec.len(), "MultiDiscrete start values")?;
        start.resize(nvec.len(), V::zero());
        Self::new_at(nvec, start)
    }

    /// Creates a space of the given shape whose element `i` (row-major) admits
    /// `0..nvec[i]`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::new_at_with_shape`] with zero starts.
    pub fn new_with_shape(shape: Vec<usize>, nvec: Vec<V>) -> Result<Self> {
        let mut start = space::try_reserve_space(nvec.len(), "MultiDiscrete start values")?;
        start.resize(nvec.len(), V::zero());
        Self::new_at_with_shape(shape, nvec, start)
    }

    /// Creates a rank-one space whose element `i` admits
    /// `start[i]..start[i] + nvec[i]`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::new_at_with_shape`] with shape `[nvec.len()]`, so an empty
    /// `nvec` is rejected.
    pub fn new_at(nvec: Vec<V>, start: Vec<V>) -> Result<Self> {
        Self::new_at_with_shape(vec![nvec.len()], nvec, start)
    }

    /// Creates a space of the given shape whose element `i` (row-major) admits
    /// `start[i]..start[i] + nvec[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] if the shape's element count is zero
    /// or overflows `usize`, `nvec` does not have one entry per element, `start`
    /// and `nvec` differ in length, any `nvec` entry is not positive, or any
    /// `start[i] + nvec[i]` overflows `V`. Returns [`GymnasiumError::ValueError`]
    /// if bound or sampler storage cannot be allocated.
    ///
    /// # Panics
    ///
    /// Does not panic in practice: the `expect` on `start[i] + nvec[i]` is
    /// guarded by the overflow check above.
    pub fn new_at_with_shape(shape: Vec<usize>, nvec: Vec<V>, start: Vec<V>) -> Result<Self> {
        validate_space(&shape, &nvec, &start)?;

        let mut end = space::try_reserve_space(start.len(), "MultiDiscrete end bounds")?;
        for (start, n) in start.iter().zip(&nvec) {
            end.push(
                start
                    .checked_add(n)
                    .expect("validated MultiDiscrete bounds"),
            );
        }
        let mut dist =
            space::try_reserve_space(start.len(), "MultiDiscrete sampling distributions")?;
        for (&start, &end) in start.iter().zip(&end) {
            dist.push(Uniform::new(start, end).map_err(|err| {
                GymnasiumError::SpaceError(format!(
                    "MultiDiscrete space cannot create sampling distribution: {err}"
                ))
            })?);
        }

        Ok(Self {
            shape,
            nvec,
            start,
            end,
            dist,
        })
    }

    /// Tensor dimensions of the product space.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of values in each component's discrete range.
    #[must_use]
    pub fn nvec(&self) -> &[V] {
        &self.nvec
    }

    /// Inclusive starting value for each component's discrete range.
    #[must_use]
    pub fn start(&self) -> &[V] {
        &self.start
    }

    /// Exclusive ending value for each component's discrete range.
    #[must_use]
    pub fn end(&self) -> &[V] {
        &self.end
    }
}

fn validate_space<V>(shape: &[usize], nvec: &[V], start: &[V]) -> Result<()>
where
    V: PrimInt + Debug,
{
    let num_elements = super::num_elements("MultiDiscrete", shape)?;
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

impl<V> Debug for MultiDiscreteSpace<V>
where
    V: DType + SampleUniform + PrimInt + Debug,
    <V as SampleUniform>::Sampler: Clone,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MultiDiscreteSpace {{ shape: {:?}, nvec: {:?}, start: {:?}, dtype: {} }}",
            self.shape,
            self.nvec,
            self.start,
            any::type_name::<V>(),
        )
    }
}
