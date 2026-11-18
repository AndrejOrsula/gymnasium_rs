//! Tensor backend integrations and their shared metadata.

pub mod common;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
mod cubecl_buffer;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
mod cubecl_sealed;

#[cfg(feature = "burn")]
pub mod burn;
#[cfg(feature = "ndarray")]
pub mod ndarray;
#[cfg(feature = "numpy")]
pub mod numpy;
#[cfg(feature = "python")]
pub mod python;

pub use common::{BackendKind, DeviceKind, TensorMetadata};
#[cfg(feature = "cubecl-cpu")]
pub use cubecl_buffer::CubeClCpuBuffer;
#[cfg(feature = "cubecl-wgpu")]
pub use cubecl_buffer::CubeClWgpuBuffer;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use cubecl_buffer::{CubeClBackend, CubeClBuffer, DeviceDType};

mod traits;
pub use traits::{DType, TensorLike};
