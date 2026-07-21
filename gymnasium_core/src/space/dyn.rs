use crate::{
    backend::{DType, TensorLike},
    space::{SpaceCheck, SpaceSampleUniform},
    Result, Space,
};

pub struct DynSpaceSampleUniform<A: DType, T: TensorLike<A>>(pub Box<dyn SpaceSampleUniform<A, T>>);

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
