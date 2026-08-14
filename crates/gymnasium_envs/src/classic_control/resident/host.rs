//! PRIVATE host-summary owner for the resident area: the one checked device→host readback door.
//! Every host-side summary of resident device values — rollout observation/signal readbacks
//! (e.g. `WgpuResidentCartPole::step_k`'s `ResidentRollout`) and the lease validators'
//! validity-flag reads — routes through [`read_device_values`], which contains provider panics
//! and rejects byte-extent mismatches instead of reinterpreting short reads.

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::WgpuRuntime;
use gymnasium_core::{GymnasiumError, GymnasiumResult};

use super::runtime::catch_provider_panic;

/// Read `expected_len` typed values from a resident device handle back to the host, as a typed
/// provider error on failure. The read is length-checked against the expectation BEFORE the bytes
/// are reinterpreted, so a short or oversized provider read cannot masquerade as data.
pub(crate) fn read_device_values<T: CubeElement>(
    client: &ComputeClient<WgpuRuntime>,
    handle: Handle,
    expected_len: usize,
    label: &str,
) -> GymnasiumResult<Vec<T>> {
    catch_provider_panic(label, || {
        let bytes = client.read_one(handle).map_err(|error| {
            GymnasiumError::DependencyError(format!("CubeCL/WGPU {label} read failed: {error}"))
        })?;
        let expected_bytes = expected_len
            .checked_mul(core::mem::size_of::<T>())
            .ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "resident {label} read length {expected_len} overflows byte count"
                ))
            })?;
        if bytes.len() != expected_bytes {
            return Err(GymnasiumError::DependencyError(format!(
                "CubeCL/WGPU {label} read returned {} bytes, expected {expected_bytes}",
                bytes.len()
            )));
        }
        Ok(T::from_bytes(&bytes).to_vec())
    })
}
