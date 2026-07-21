use super::{DType, Device, TensorLike};
#[cfg(any(feature = "burn", feature = "python"))]
use crate::{GymnasiumError, Result};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BackendKind {
    Std,
    Ndarray,
    NumPy,
    Burn,
    PythonObject,
    Unknown,
    Other(&'static str),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeviceKind {
    Cpu,
    Cuda { ordinal: usize },
    Metal { ordinal: usize },
    Unknown,
    Other(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorMetadata {
    pub backend: BackendKind,
    pub device: DeviceKind,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub is_contiguous: bool,
}

impl TensorMetadata {
    pub fn from_tensor<A, T>(tensor: &T) -> Self
    where
        A: DType,
        T: TensorLike<A>,
    {
        Self {
            backend: tensor.backend(),
            device: tensor.device(),
            dtype: std::any::type_name::<A>(),
            shape: tensor.shape().into_owned(),
            is_contiguous: tensor.is_contiguous(),
        }
    }
}

/// Dummy CPU device.
pub type DummyDevice = ();

impl Device for DummyDevice {}

/// Computes the element count implied by `shape`, erroring on `usize` overflow.
#[cfg(any(feature = "burn", feature = "python"))]
pub(crate) fn num_elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim).ok_or_else(|| {
            GymnasiumError::ValueError(format!("shape {shape:?} overflows usize element count"))
        })
    })
}
