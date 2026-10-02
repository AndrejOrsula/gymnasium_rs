use crate::space::{
    Space, SpaceCheck, SpaceCheckIssue, SpaceSampleUniform, SpaceSemantics, checked_tensor_values,
};
use crate::{GymnasiumError, Result, backend::TensorLike};

#[derive(Clone)]
pub struct DiscreteSpace {
    range: std::ops::Range<usize>,
    dist: rand::distr::Uniform<usize>,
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

        match checked_tensor_values(value) {
            Ok(values) => self.check_values(&values),
            Err(check) => check,
        }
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
            _ => false,
        }
    }
}

impl<T> SpaceSampleUniform<usize, T> for DiscreteSpace
where
    T: TensorLike<usize>,
{
    fn sample(&self, rng: &mut rand::rngs::StdRng) -> Result<T> {
        let value = rand::distr::Distribution::sample(&self.dist, rng);
        T::from_vec(vec![value])
    }
}

impl DiscreteSpace {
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

    pub fn new(n: usize) -> Result<Self> {
        Self::new_at(0, n)
    }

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
            range: std::ops::Range { start, end },
            dist: make_uniform(start, end)?,
        })
    }

    pub fn from_bounds(start: usize, end: usize) -> Result<Self> {
        Self::from_range(std::ops::Range { start, end })
    }

    pub fn from_range(range: std::ops::Range<usize>) -> Result<Self> {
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

    pub const fn start(&self) -> usize {
        self.range.start
    }

    pub const fn end(&self) -> usize {
        self.range.end
    }

    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &[1]
    }
}

fn make_uniform(start: usize, end: usize) -> Result<rand::distr::Uniform<usize>> {
    rand::distr::Uniform::new(start, end).map_err(|err| {
        GymnasiumError::SpaceError(format!(
            "Discrete space cannot create sampling distribution: {err}"
        ))
    })
}

impl TryFrom<std::ops::Range<usize>> for DiscreteSpace {
    type Error = GymnasiumError;
    fn try_from(range: std::ops::Range<usize>) -> Result<Self> {
        Self::from_range(range)
    }
}

impl std::fmt::Debug for DiscreteSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "DiscreteSpace {{ start: {:?}, end: {:?}, dtype: {} }}",
            self.range.start,
            self.range.end,
            std::any::type_name::<usize>(),
        )
    }
}
