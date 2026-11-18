//! Shared backend and device metadata.

use std::any;

use super::{DType, TensorLike};
#[cfg(any(
    feature = "burn",
    feature = "python",
    feature = "cubecl-cpu",
    feature = "cubecl-wgpu"
))]
use crate::space;
#[cfg(any(
    feature = "burn",
    feature = "python",
    feature = "cubecl-cpu",
    feature = "cubecl-wgpu"
))]
use crate::{GymnasiumError, Result};

/// Storage backend reported in [`TensorMetadata`].
///
/// `Std` and `Other` are reserved for third-party tensor implementations; no bundled backend
/// reports them.
/// Identifies the storage backend used by a tensor.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BackendKind {
    /// Standard host-owned storage.
    Std,
    /// An `ndarray` tensor.
    Ndarray,
    /// A NumPy array.
    NumPy,
    /// Host-resident Burn `TensorData` interchange.
    BurnData,
    /// Ranked Burn tensor whose device is reported separately.
    Burn,
    /// An arbitrary Python tensor object.
    PythonObject,
    /// Device-resident CubeCL/WGPU transport lease (see `CubeClWgpuBuffer`, feature
    /// `cubecl-wgpu`).
    CubeClWgpu,
    /// CubeCL CPU runtime transport lease (see `CubeClCpuBuffer`, feature `cubecl-cpu`).
    CubeClCpu,
    /// A backend whose identity is unavailable.
    Unknown,
    /// A third-party backend identified by its name.
    Other(&'static str),
}

/// Device reported in [`TensorMetadata`].
///
/// `Cuda`, `Metal` and `Other` are reserved for third-party tensor implementations; bundled
/// backends report `Cpu`, `Provider` or `Unknown`.
/// Identifies the device holding a tensor.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DeviceKind {
    /// Host CPU memory or execution.
    Cpu,
    /// A CUDA device.
    Cuda {
        /// Device ordinal reported by the provider.
        ordinal: usize,
    },
    /// A Metal device.
    Metal {
        /// Device ordinal reported by the provider.
        ordinal: usize,
    },
    /// Backend-specific device identity when no provider-neutral classification is available.
    Provider {
        /// Provider or backend type name that reported the device.
        backend: &'static str,
        /// Device description as the provider formats it.
        device: String,
    },
    /// A device whose identity is unavailable.
    Unknown,
    /// A third-party device identified by its provider string.
    Other(String),
}

/// Describes a tensor backend, device, element type, shape, and layout.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorMetadata {
    /// Storage backend used by the tensor.
    pub backend: BackendKind,
    /// Device reported by the tensor implementation.
    pub device: DeviceKind,
    /// Rust element type name.
    pub dtype: &'static str,
    /// Logical tensor dimensions, in elements.
    pub shape: Vec<usize>,
    /// Whether elements occupy contiguous storage.
    pub is_contiguous: bool,
}

impl TensorMetadata {
    /// Collects metadata from a tensor implementation.
    #[must_use]
    pub fn from_tensor<A, T>(tensor: &T) -> Self
    where
        A: DType,
        T: TensorLike<A>,
    {
        Self {
            backend: tensor.backend(),
            device: tensor.device(),
            dtype: any::type_name::<A>(),
            shape: tensor.shape().into_owned(),
            is_contiguous: tensor.is_contiguous(),
        }
    }
}

/// Computes the element count implied by `shape`, erroring on `usize` overflow.
#[cfg(any(
    feature = "burn",
    feature = "python",
    feature = "cubecl-cpu",
    feature = "cubecl-wgpu"
))]
pub(crate) fn num_elements(shape: &[usize]) -> Result<usize> {
    space::checked_element_count(shape).ok_or_else(|| {
        GymnasiumError::ValueError(format!("shape {shape:?} overflows usize element count"))
    })
}
