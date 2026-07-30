use crate::{
    backend::{DType, TensorLike},
    space::{SpaceCheck, SpaceSampleUniform},
    Result, Space,
};
use std::sync::Arc;

/// Cloneable type erasure for uniformly sampleable spaces.
///
/// Clones share immutable space metadata through an [`Arc`]; sampling receives
/// caller-owned RNG state, so sharing does not couple random streams.
pub struct DynSpaceSampleUniform<A: DType, T: TensorLike<A>>(Arc<dyn SpaceSampleUniform<A, T>>);

impl<A: DType, T: TensorLike<A>> Clone for DynSpaceSampleUniform<A, T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<A: DType, T: TensorLike<A>> DynSpaceSampleUniform<A, T> {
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
}

impl<A: DType, T: TensorLike<A>> SpaceSampleUniform<A, T> for DynSpaceSampleUniform<A, T> {
    fn sample(&self, rng: &mut rand::rngs::StdRng) -> Result<T> {
        self.0.sample(rng)
    }
}
