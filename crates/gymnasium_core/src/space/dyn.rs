use crate::backend::{DType, TensorLike};
use crate::space::{SpaceBatchabilityIssue, SpaceCheck, SpaceSampleUniform, SpaceSemantics};
use crate::{Result, Space};
use rand::rngs::StdRng;
use std::fmt::{self, Debug, Formatter};
use std::result;
use std::sync::Arc;

/// Object-safe extension used to retain [`Space::unbounded_like`] through type erasure.
///
/// The public method is deliberately `Self: Sized` so existing space implementations remain
/// source-compatible and `Space` stays usable as a trait object. This private supertrait gives
/// [`DynSpaceSampleUniform`] a second, object-safe dispatch path for concrete values that are
/// stored behind its `Arc`.
trait ErasedSpaceSampleUniform<A: DType, T: TensorLike<A>>: SpaceSampleUniform<A, T> {
    fn unbounded_like_dyn(&self) -> Option<DynSpaceSampleUniform<A, T>>;
}

impl<A, T, S> ErasedSpaceSampleUniform<A, T> for S
where
    A: DType,
    T: TensorLike<A>,
    S: SpaceSampleUniform<A, T> + 'static,
{
    fn unbounded_like_dyn(&self) -> Option<DynSpaceSampleUniform<A, T>> {
        <S as Space<A, T>>::unbounded_like(self).map(DynSpaceSampleUniform::new)
    }
}

/// Cloneable type erasure for uniformly sampleable spaces.
///
/// Clones share immutable space metadata through an [`Arc`]; sampling receives
/// caller-owned RNG state, so sharing does not couple random streams.
pub struct DynSpaceSampleUniform<A: DType, T: TensorLike<A>>(
    Arc<dyn ErasedSpaceSampleUniform<A, T>>,
);

impl<A: DType, T: TensorLike<A>> Debug for DynSpaceSampleUniform<A, T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_tuple("DynSpaceSampleUniform")
            .finish_non_exhaustive()
    }
}

impl<A: DType, T: TensorLike<A>> Clone for DynSpaceSampleUniform<A, T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<A: DType, T: TensorLike<A>> DynSpaceSampleUniform<A, T> {
    /// Erases a uniformly sampleable space behind a cloneable shared handle.
    #[must_use]
    pub fn new(space: impl SpaceSampleUniform<A, T> + 'static) -> Self {
        Self(Arc::new(space))
    }
}

impl<A: DType, T: TensorLike<A>> Space<A, T> for DynSpaceSampleUniform<A, T> {
    fn shape(&self) -> &[usize] {
        self.0.shape()
    }

    fn contains(&self, value: &T) -> bool {
        self.0.contains(value)
    }

    fn check(&self, value: &T) -> SpaceCheck {
        self.0.check(value)
    }

    /// Forwarded so an erased space keeps whatever borrowed batched check its
    /// concrete implementation provides instead of falling back to the copying
    /// default.
    fn check_batched_values(&self, values: &[A]) -> SpaceCheck {
        self.0.check_batched_values(values)
    }

    fn semantics(&self) -> SpaceSemantics<A> {
        self.0.semantics()
    }

    fn matches_semantics(&self, other: &SpaceSemantics<A>) -> bool {
        self.0.matches_semantics(other)
    }

    fn fixed_tensor_shape(&self) -> result::Result<&[usize], SpaceBatchabilityIssue> {
        self.0.fixed_tensor_shape()
    }

    /// Preserve an erased space's unbounded counterpart, when its concrete implementation has
    /// one, by rebuilding the result as another erased space.
    fn unbounded_like(&self) -> Option<Self> {
        self.0.unbounded_like_dyn()
    }
}

impl<A: DType, T: TensorLike<A>> SpaceSampleUniform<A, T> for DynSpaceSampleUniform<A, T> {
    fn sample(&self, rng: &mut StdRng) -> Result<T> {
        self.0.sample(rng)
    }
}
