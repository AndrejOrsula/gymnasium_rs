// Seam map: one integration-test binary (`--test backend_tensor`), split per owned contract:
// - owned_tensor_contract: owned TensorLike/device-buffer contract (ndarray, Burn, CubeCL-wgpu) + cross-backend conversion.
// - numpy_tensor_contract: NumPy-specific safety gates (C-contiguity, alignment, dtype, zero-length).
// - numpy_env_adapter: Python env adapters over the NumPy backend, positive behavior.
// - numpy_env_diagnostics: NumPy-backend adapter rejection/diagnostic contexts.
// - object_tensor_contract: PyTensor object-backend integrity (shape-metadata drift).
// - object_env_adapter: object-backend Python env adapters, positive behavior.
// - object_env_diagnostics: object-backend adapter rejection/diagnostic contexts.
// - host_views: borrowed host-view tri-state per backend.
// - copy_semantics: copy-spy adoption of borrowed views in hot paths.
// Shared tensor aliases live below and are reached from modules via `use crate::...`.

mod copy_semantics;
mod host_views;
mod numpy_env_adapter;
mod numpy_env_diagnostics;
mod numpy_tensor_contract;
mod object_env_adapter;
mod object_env_diagnostics;
mod object_tensor_contract;
mod owned_tensor_contract;

#[cfg(feature = "ndarray")]
type ArrayF32 = ndarray::Array<f32, ndarray::IxDyn>;
#[cfg(feature = "ndarray")]
type ArrayI32 = ndarray::Array<i32, ndarray::IxDyn>;
