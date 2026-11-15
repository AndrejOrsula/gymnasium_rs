//! Tensor backend integrations and their shared metadata.

/// Shared backend and device metadata.
pub mod common;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
mod cubecl_buffer;
/// Private sealing trait for supported CubeCL runtimes.
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
mod cubecl_sealed;

/// Burn tensor interoperability.
#[cfg(feature = "burn")]
pub mod burn;
/// `ndarray` tensor interoperability.
#[cfg(feature = "ndarray")]
pub mod ndarray;
/// NumPy tensor interoperability.
#[cfg(feature = "numpy")]
pub mod numpy;
/// Python tensor interoperability.
#[cfg(feature = "python")]
pub mod python;

pub use common::{BackendKind, DeviceKind, TensorMetadata};
#[cfg(feature = "cubecl-cpu")]
pub use cubecl_buffer::CubeClCpuBuffer;
#[cfg(feature = "cubecl-wgpu")]
pub use cubecl_buffer::CubeClWgpuBuffer;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use cubecl_buffer::{CubeClBackend, CubeClBuffer, DeviceDType};

/// Shared tensor element and access traits.
mod traits;
pub use traits::{DType, TensorLike};
