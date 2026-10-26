use super::{DType, TensorLike};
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
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BackendKind {
    Std,
    Ndarray,
    NumPy,
    /// Host-resident Burn `TensorData` interchange.
    BurnData,
    /// Ranked Burn tensor whose device is reported separately.
    Burn,
    PythonObject,
    /// Device-resident CubeCL/WGPU transport lease (see `CubeClWgpuBuffer`, feature
    /// `cubecl-wgpu`).
    CubeClWgpu,
    /// CubeCL CPU runtime transport lease (see `CubeClCpuBuffer`, feature `cubecl-cpu`).
    CubeClCpu,
    Unknown,
    Other(&'static str),
}

/// Device reported in [`TensorMetadata`].
///
/// `Cuda`, `Metal` and `Other` are reserved for third-party tensor implementations; bundled
/// backends report `Cpu`, `Provider` or `Unknown`.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DeviceKind {
    Cpu,
    Cuda {
        ordinal: usize,
    },
    Metal {
        ordinal: usize,
    },
    /// Backend-specific device identity when no provider-neutral classification is available.
    Provider {
        backend: &'static str,
        device: String,
    },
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
    #[must_use]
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

/// Computes the element count implied by `shape`, erroring on `usize` overflow.
#[cfg(any(
    feature = "burn",
    feature = "python",
    feature = "cubecl-cpu",
    feature = "cubecl-wgpu"
))]
pub(crate) fn num_elements(shape: &[usize]) -> Result<usize> {
    crate::space::checked_element_count(shape).ok_or_else(|| {
        GymnasiumError::ValueError(format!("shape {shape:?} overflows usize element count"))
    })
}
