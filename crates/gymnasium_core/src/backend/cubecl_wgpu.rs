//! Typed ownership lease for the provider-specific CubeCL/WGPU transport seam.
//!
//! This is intentionally concrete, not a universal accelerator abstraction. It records the
//! information a consumer needs to bridge a resident environment buffer safely while retaining an
//! explicit escape hatch to CubeCL. A second real provider should prove any future common trait.

use cubecl::{server::Handle, wgpu::WgpuDevice};

use super::{BackendKind, DeviceKind, TensorMetadata, common::num_elements};
use crate::{GymnasiumError, Result};

/// Element representation of a resident device buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DeviceDType {
    F32,
    U32,
}

impl DeviceDType {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::U32 => "u32",
        }
    }

    #[must_use]
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F32 => core::mem::size_of::<f32>(),
            Self::U32 => core::mem::size_of::<u32>(),
        }
    }
}

/// A gymnasium-owned typed lease over one contiguous CubeCL/WGPU allocation.
///
/// Cloning this value shares the underlying allocation. Shape, dtype, and device metadata are
/// copied with the lease. The buffer remains device-resident; construction and access perform no
/// synchronization or host transfer. The raw [`Handle`] records the CubeCL stream it was
/// allocated on, but CubeCL does not keep it reserved for tasks still queued on other streams:
/// work that reads a lease from another thread's stream must be submitted before the lease is
/// dropped.
///
/// [`CubeClWgpuBuffer::try_from_handle`] validates the byte extent against shape and dtype. CubeCL
/// does not encode the originating [`WgpuDevice`] in a public `Handle`, so importing a raw handle
/// is explicitly unsafe. Buffers produced by gymnasium resident environments record the
/// [`WgpuDevice`] selector used by those environments and expose safe typed leases.
#[derive(Clone, Debug)]
pub struct CubeClWgpuBuffer {
    handle: Handle,
    shape: Vec<usize>,
    dtype: DeviceDType,
    device: WgpuDevice,
}

impl CubeClWgpuBuffer {
    /// Import a contiguous CubeCL/WGPU handle with explicit metadata.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when shape arithmetic overflows, handle offsets are
    /// invalid, or the handle's used byte extent differs from `shape × dtype`.
    ///
    /// # Safety
    ///
    /// `handle` must originate from the CubeCL WGPU runtime client for `device`. CubeCL's raw
    /// [`Handle`] contains no runtime or device identity, so this invariant cannot be verified
    /// here. Mislabeling a handle can make a later provider kernel bind foreign memory.
    pub unsafe fn try_from_handle(
        handle: Handle,
        shape: impl Into<Vec<usize>>,
        dtype: DeviceDType,
        device: WgpuDevice,
    ) -> Result<Self> {
        let shape = shape.into();
        let elements = num_elements(&shape)?;
        let expected_bytes = elements.checked_mul(dtype.size_bytes()).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "CubeCL/WGPU buffer shape {shape:?} and dtype {} overflow byte count",
                dtype.as_str()
            ))
        })?;
        let expected_bytes = u64::try_from(expected_bytes).map_err(|_| {
            GymnasiumError::ValueError(format!(
                "CubeCL/WGPU buffer shape {shape:?} and dtype {} exceed u64 byte count",
                dtype.as_str()
            ))
        })?;
        let offsets = handle
            .offset_start
            .unwrap_or(0)
            .checked_add(handle.offset_end.unwrap_or(0))
            .ok_or_else(|| {
                GymnasiumError::ValueError(
                    "CubeCL/WGPU buffer offsets overflow the byte count".to_string(),
                )
            })?;
        let actual_bytes = handle.size().checked_sub(offsets).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "CubeCL/WGPU buffer offsets ({offsets} bytes) exceed its {}-byte allocation",
                handle.size()
            ))
        })?;
        if actual_bytes != expected_bytes {
            return Err(GymnasiumError::ValueError(format!(
                "CubeCL/WGPU buffer shape {shape:?} with dtype {} requires {expected_bytes} \
                 bytes, got {actual_bytes} bytes",
                dtype.as_str()
            )));
        }
        Ok(Self {
            handle,
            shape,
            dtype,
            device,
        })
    }

    /// Logical row-major shape.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Element representation.
    #[must_use]
    pub const fn dtype(&self) -> DeviceDType {
        self.dtype
    }

    /// CubeCL/WGPU device selector whose runtime client owns this allocation.
    #[must_use]
    pub const fn device(&self) -> &WgpuDevice {
        &self.device
    }

    /// Used byte extent, accounting for CubeCL handle offsets.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        self.handle.size_in_used()
    }

    /// Backend-neutral metadata for inspection and logging.
    #[must_use]
    pub fn metadata(&self) -> TensorMetadata {
        TensorMetadata {
            backend: BackendKind::CubeClWgpu,
            device: DeviceKind::Provider {
                backend: "cubecl-wgpu",
                device: format!("{:?}", self.device),
            },
            dtype: self.dtype.as_str(),
            shape: self.shape.clone(),
            is_contiguous: true,
        }
    }

    /// Explicit provider adapter for consumers that already speak CubeCL.
    #[must_use]
    pub const fn as_handle(&self) -> &Handle {
        &self.handle
    }

    /// Clone the provider handle while retaining this typed lease.
    #[must_use]
    pub fn clone_handle(&self) -> Handle {
        self.handle.clone()
    }

    /// Consume the typed lease and return the provider handle.
    #[must_use]
    pub fn into_handle(self) -> Handle {
        self.handle
    }

    /// Errors unless `shape`, `dtype`, and `device` all match this lease. The consumer-side twin
    /// of the producer-side `validate_action_buffer` used by resident environments.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] naming whichever of shape, dtype, or device
    /// mismatches first (shape, then dtype, then device).
    pub fn expect(&self, shape: &[usize], dtype: DeviceDType, device: &WgpuDevice) -> Result<()> {
        if self.shape != shape {
            return Err(GymnasiumError::ValueError(format!(
                "CubeCL/WGPU buffer shape must be {shape:?}, got {:?}",
                self.shape
            )));
        }
        if self.dtype != dtype {
            return Err(GymnasiumError::ValueError(format!(
                "CubeCL/WGPU buffer dtype must be {}, got {}",
                dtype.as_str(),
                self.dtype.as_str()
            )));
        }
        if &self.device != device {
            return Err(GymnasiumError::ValueError(format!(
                "CubeCL/WGPU buffer device must be {device:?}, got {:?}",
                self.device
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use cubecl::prelude::*;
    use cubecl::wgpu::WgpuRuntime;

    use super::*;

    /// Allocates a real CubeCL/WGPU handle of the requested shape/dtype and wraps it.
    fn buffer(shape: Vec<usize>, dtype: DeviceDType, device: WgpuDevice) -> CubeClWgpuBuffer {
        let client = WgpuRuntime::client(&device);
        let elements = shape.iter().product::<usize>();
        let bytes = vec![0u8; elements * dtype.size_bytes()];
        let handle = client.create_from_slice(&bytes);
        // SAFETY: `handle` was allocated above by the client for `device`.
        unsafe { CubeClWgpuBuffer::try_from_handle(handle, shape, dtype, device) }
            .expect("byte extent matches shape/dtype by construction")
    }

    #[test]
    fn metadata_reports_backend_kind_cubecl_wgpu_and_provider_device() {
        let device = WgpuDevice::default();
        let buf = buffer(vec![2, 3], DeviceDType::F32, device.clone());

        let metadata = buf.metadata();

        assert_eq!(metadata.backend, BackendKind::CubeClWgpu);
        assert_eq!(
            metadata.device,
            DeviceKind::Provider {
                backend: "cubecl-wgpu",
                device: format!("{device:?}"),
            }
        );
        assert_eq!(metadata.dtype, "f32");
        assert_eq!(metadata.shape, vec![2, 3]);
        assert!(metadata.is_contiguous);
    }

    #[test]
    fn expect_passes_on_matching_lease() {
        let device = WgpuDevice::default();
        let buf = buffer(vec![4], DeviceDType::U32, device.clone());

        buf.expect(&[4], DeviceDType::U32, &device)
            .expect("matching shape, dtype, and device must pass");
    }

    #[test]
    fn expect_reports_shape_mismatch() {
        let device = WgpuDevice::default();
        let buf = buffer(vec![4], DeviceDType::U32, device.clone());

        let error = buf
            .expect(&[2, 2], DeviceDType::U32, &device)
            .expect_err("mismatched shape must be rejected");

        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert!(
            error.to_string().contains("shape"),
            "error must name the shape mismatch: {error}"
        );
    }

    #[test]
    fn expect_reports_dtype_mismatch() {
        let device = WgpuDevice::default();
        let buf = buffer(vec![4], DeviceDType::U32, device.clone());

        let error = buf
            .expect(&[4], DeviceDType::F32, &device)
            .expect_err("mismatched dtype must be rejected");

        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert!(
            error.to_string().contains("dtype"),
            "error must name the dtype mismatch: {error}"
        );
    }

    #[test]
    fn expect_reports_device_mismatch() {
        let device = WgpuDevice::default();
        let buf = buffer(vec![4], DeviceDType::U32, device);

        let other_device = WgpuDevice::Cpu;
        let error = buf
            .expect(&[4], DeviceDType::U32, &other_device)
            .expect_err("mismatched device must be rejected");

        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert!(
            error.to_string().contains("device"),
            "error must name the device mismatch: {error}"
        );
    }
}
