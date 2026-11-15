//! [`BatchSpace`]: one space repeated across the leading vector dimension.

use rand::rngs::StdRng;

use super::batching;
use crate::backend::{DType, TensorLike};
use crate::space;
use crate::space::{SpaceCheck, SpaceCheckIssue, SpaceSampleUniform, SpaceSemantics};
use crate::{GymnasiumError, Result, Space};

/// A single space repeated across a leading vector dimension.
#[derive(Clone, Debug)]
pub struct BatchSpace<S> {
    single: S,
    num_envs: usize,
    shape: Vec<usize>,
}

impl<S> BatchSpace<S> {
    /// Repeat `single` across a leading dimension of `num_envs`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] when `num_envs` is zero,
    /// [`GymnasiumError::SpaceError`] when `single` has no fixed tensor shape, and
    /// [`GymnasiumError::ValueError`] when the batched shape's rank overflows or its storage
    /// cannot be reserved.
    pub fn new<A, T>(single: S, num_envs: usize) -> Result<Self>
    where
        A: DType,
        T: TensorLike<A>,
        S: Space<A, T>,
    {
        if num_envs == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "Vector environments must contain at least one worker".to_string(),
            ));
        }

        let single_shape = single.fixed_tensor_shape().map_err(|issue| {
            GymnasiumError::SpaceError(format!(
                "BatchSpace::new cannot batch a space without a fixed tensor shape: {issue}"
            ))
        })?;
        let shape_capacity = single_shape.len().checked_add(1).ok_or_else(|| {
            GymnasiumError::ValueError(
                "Cannot represent a batched shape with this tensor rank".to_string(),
            )
        })?;
        let mut shape = space::try_reserve_space(shape_capacity, "a BatchSpace shape")?;
        shape.push(num_envs);
        shape.extend_from_slice(single_shape);
        Ok(Self {
            single,
            num_envs,
            shape,
        })
    }

    /// Number of sub-environments the batch spans.
    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Space of one sub-environment.
    #[must_use]
    pub const fn single_space(&self) -> &S {
        &self.single
    }
}

impl<A, T, S> Space<A, T> for BatchSpace<S>
where
    A: DType,
    T: TensorLike<A>,
    S: Space<A, T>,
{
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn semantics(&self) -> SpaceSemantics<A> {
        SpaceSemantics::Batch {
            shape: self.shape.clone(),
            single: Box::new(self.single.semantics()),
        }
    }

    fn matches_semantics(&self, other: &SpaceSemantics<A>) -> bool {
        match other {
            SpaceSemantics::Shape { .. } => true,
            SpaceSemantics::Batch { shape, single } => {
                self.shape == *shape
                    && single.matches_tensor_shape(self.single.shape())
                    && self.single.matches_semantics(single)
            }
            SpaceSemantics::Box { .. }
            | SpaceSemantics::Discrete { .. }
            | SpaceSemantics::MultiBinary { .. }
            | SpaceSemantics::MultiDiscrete { .. }
            | SpaceSemantics::Text { .. }
            | SpaceSemantics::Tuple { .. }
            | SpaceSemantics::Dict { .. } => false,
        }
    }

    fn contains(&self, value: &T) -> bool {
        self.check(value).is_valid()
    }

    fn check(&self, value: &T) -> SpaceCheck {
        if value.shape().as_ref() != self.shape.as_slice() {
            return SpaceCheck::Invalid(SpaceCheckIssue::WrongShape {
                expected: self.shape.clone(),
                actual: value.shape().into_owned(),
            });
        }

        // Fast path: validate each worker over a borrowed run of the batch. The
        // previous route split the batch into `num_envs` owned tensors purely so
        // the single space could be asked about each one, copying the whole batch
        // on every check. A detected read failure or storage mismatch is final for this
        // check; only an unavailable borrowed path may fall through to the owned route.
        let single_shape = &self.shape[1..];
        // `split_batched_tensor` rejects a non-contiguous batch outright, so the
        // borrowed route must refuse one too rather than validating elements in
        // memory order.
        if value.is_contiguous()
            && let Ok(single_len) = batching::num_elements(single_shape)
            && single_len != 0
        {
            let expected_total = self.num_envs.checked_mul(single_len);
            let borrowed = value.with_host_read(|values| {
                if Some(values.len()) != expected_total {
                    return None;
                }
                Some(
                    values
                        .chunks(single_len)
                        .enumerate()
                        .find_map(|(worker_index, chunk)| {
                            self.single.check_batched_values(chunk).issue().map(|_| {
                                SpaceCheck::Invalid(SpaceCheckIssue::InvalidValue {
                                    index: worker_index,
                                })
                            })
                        })
                        .unwrap_or(SpaceCheck::Valid),
                )
            });
            match borrowed {
                Ok(Some(Some(check))) => return check,
                Ok(Some(None)) | Err(_) => {
                    return SpaceCheck::Invalid(SpaceCheckIssue::Rejected);
                }
                Ok(None) => {}
            }
        }

        let Ok(worker_values) =
            batching::split_batched_tensor::<A, T>(value, self.num_envs, single_shape)
        else {
            return SpaceCheck::Invalid(SpaceCheckIssue::Rejected);
        };

        worker_values
            .iter()
            .enumerate()
            .find_map(|(worker_index, value)| {
                self.single.check(value).issue().map(|_| {
                    SpaceCheck::Invalid(SpaceCheckIssue::InvalidValue {
                        index: worker_index,
                    })
                })
            })
            .unwrap_or(SpaceCheck::Valid)
    }

    /// A batch is unbounded exactly when its single space is: delegate and re-batch, preserving
    /// `num_envs` and the leading vector dimension.
    fn unbounded_like(&self) -> Option<Self> {
        let single = self.single.unbounded_like()?;
        Self::new::<A, T>(single, self.num_envs).ok()
    }
}

impl<A, T, S> SpaceSampleUniform<A, T> for BatchSpace<S>
where
    A: DType,
    T: TensorLike<A>,
    S: SpaceSampleUniform<A, T>,
{
    fn sample(&self, rng: &mut StdRng) -> Result<T> {
        let mut worker_values =
            space::try_reserve_space(self.num_envs, "BatchSpace worker samples")?;
        for _ in 0..self.num_envs {
            worker_values.push(self.single.sample(rng)?);
        }
        batching::batch_tensors::<A, T>(worker_values.iter())
    }
}
