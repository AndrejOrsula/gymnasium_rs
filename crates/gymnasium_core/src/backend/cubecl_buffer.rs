//! Typed ownership lease for the provider-specific CubeCL transport seam.
//!
//! This is intentionally concrete per runtime, not a universal accelerator abstraction. It records
//! the information a consumer needs to bridge a resident environment buffer safely while retaining
//! an explicit escape hatch to CubeCL. [`CubeClBackend`] names the CubeCL runtimes gymnasium
//! supports (WGPU with feature `cubecl-wgpu`, CubeCL CPU with feature `cubecl-cpu`);
//! `CubeClWgpuBuffer` and `CubeClCpuBuffer` are the lease for each.

use core::fmt::{self, Debug, Formatter};
#[cfg(feature = "cubecl-cpu")]
use cubecl::cpu::CpuRuntime;
use cubecl::server::Handle;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::WgpuRuntime;
#[cfg(all(test, feature = "cubecl-wgpu"))]
use cubecl::wgpu::{AutoCompiler, WgpuDeviceKind};
use cubecl_runtime::runtime::Runtime;

use super::{BackendKind, DeviceKind, TensorMetadata, common};
use crate::{GymnasiumError, Result};

/// A CubeCL runtime whose buffers gymnasium leases and whose resident environments it builds.
///
/// Sealed: gymnasium implements it for each runtime it supports, so its constants are the
/// provider vocabulary leases and errors report. Generic resident consumers bound on it.
pub trait CubeClBackend: Runtime<Device: PartialEq> + super::cubecl_sealed::Sealed {
    /// Provider label in lease error messages, e.g. `CubeCL/WGPU`.
    const LABEL: &'static str;
    /// Provider name reported by [`DeviceKind::Provider`], e.g. `cubecl-wgpu`.
    const PROVIDER: &'static str;
    /// Backend reported in [`TensorMetadata`].
    const BACKEND: BackendKind;
}

#[cfg(feature = "cubecl-wgpu")]
impl super::cubecl_sealed::Sealed for WgpuRuntime {}

/// CubeCL's WGPU runtime (feature `cubecl-wgpu`): WebGPU, Vulkan, Metal or DirectX adapters.
#[cfg(feature = "cubecl-wgpu")]
impl CubeClBackend for WgpuRuntime {
    const LABEL: &'static str = "CubeCL/WGPU";
    const PROVIDER: &'static str = "cubecl-wgpu";
    const BACKEND: BackendKind = BackendKind::CubeClWgpu;
}

#[cfg(feature = "cubecl-cpu")]
impl super::cubecl_sealed::Sealed for CpuRuntime {}

/// CubeCL's CPU runtime (feature `cubecl-cpu`): kernels JIT-compiled through MLIR/LLVM and run on
/// host threads. Native targets only.
#[cfg(feature = "cubecl-cpu")]
impl CubeClBackend for CpuRuntime {
    const LABEL: &'static str = "CubeCL/CPU";
    const PROVIDER: &'static str = "cubecl-cpu";
    const BACKEND: BackendKind = BackendKind::CubeClCpu;
}

/// Element representation of a resident device buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DeviceDType {
    /// 32-bit floating-point elements.
    F32,
    /// 32-bit unsigned integer elements.
    U32,
}

impl DeviceDType {
    /// Returns the canonical Rust-style element name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::U32 => "u32",
        }
    }

    /// Returns the storage size of one element in bytes.
    #[must_use]
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F32 => size_of::<f32>(),
            Self::U32 => size_of::<u32>(),
        }
    }
}

/// A gymnasium-owned typed lease over one contiguous allocation of the CubeCL runtime `R`.
///
/// Cloning this value shares the underlying allocation. Shape, dtype, and device metadata are
/// copied with the lease. The buffer remains device-resident; construction and access perform no
/// synchronization or host transfer. The raw [`Handle`] records the CubeCL stream it was
/// allocated on, but CubeCL does not keep it reserved for tasks still queued on other streams:
/// work that reads a lease from another thread's stream must be submitted before the lease is
/// dropped.
///
/// [`CubeClBuffer::try_from_handle`] validates the byte extent against shape and dtype. The lease
/// trusts the caller to pair the handle with its device selector, so importing a raw handle is
/// explicitly unsafe. Buffers produced by gymnasium resident environments record the device
/// selector used by those environments and expose safe typed leases. Error messages name the
/// provider through [`CubeClBackend::LABEL`].
pub struct CubeClBuffer<R: CubeClBackend> {
    handle: Handle,
    shape: Vec<usize>,
    dtype: DeviceDType,
    device: R::Device,
}

/// Typed lease over one CubeCL/WGPU allocation (feature `cubecl-wgpu`).
#[cfg(feature = "cubecl-wgpu")]
pub type CubeClWgpuBuffer = CubeClBuffer<WgpuRuntime>;

/// Typed lease over one CubeCL CPU allocation (feature `cubecl-cpu`).
#[cfg(feature = "cubecl-cpu")]
pub type CubeClCpuBuffer = CubeClBuffer<CpuRuntime>;

// Manual impls: a derive would bound `R` itself rather than its device.
impl<R: CubeClBackend> Clone for CubeClBuffer<R> {
    fn clone(&self) -> Self {
        Self {
            handle: self.handle.clone(),
            shape: self.shape.clone(),
            dtype: self.dtype,
            device: self.device.clone(),
        }
    }
}

impl<R: CubeClBackend> Debug for CubeClBuffer<R> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("CubeClBuffer")
            .field("handle", &self.handle)
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .field("device", &self.device)
            .finish()
    }
}

impl<R: CubeClBackend> CubeClBuffer<R> {
    /// Import a contiguous CubeCL handle of runtime `R` with explicit metadata.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when shape arithmetic overflows, handle offsets are
    /// invalid, or the handle's used byte extent differs from `shape × dtype`.
    ///
    /// # Safety
    ///
    /// `handle` must originate from the CubeCL runtime `R`'s client for `device`. CubeCL's raw
    /// [`Handle`] contains no runtime or device identity, so this invariant cannot be verified
    /// here. Mislabeling a handle can make a later provider kernel bind foreign memory.
    pub unsafe fn try_from_handle(
        handle: Handle,
        shape: impl Into<Vec<usize>>,
        dtype: DeviceDType,
        device: R::Device,
    ) -> Result<Self> {
        let shape = shape.into();
        let elements = common::num_elements(&shape)?;
        let expected_bytes = elements.checked_mul(dtype.size_bytes()).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "{} buffer shape {shape:?} and dtype {} overflow byte count",
                R::LABEL,
                dtype.as_str()
            ))
        })?;
        let expected_bytes = u64::try_from(expected_bytes).map_err(|_| {
            GymnasiumError::ValueError(format!(
                "{} buffer shape {shape:?} and dtype {} exceed u64 byte count",
                R::LABEL,
                dtype.as_str()
            ))
        })?;
        let offsets = handle
            .offset_start
            .unwrap_or(0)
            .checked_add(handle.offset_end.unwrap_or(0))
            .ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "{} buffer offsets overflow the byte count",
                    R::LABEL
                ))
            })?;
        let actual_bytes = handle.size().checked_sub(offsets).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "{} buffer offsets ({offsets} bytes) exceed its {}-byte allocation",
                R::LABEL,
                handle.size()
            ))
        })?;
        if actual_bytes != expected_bytes {
            return Err(GymnasiumError::ValueError(format!(
                "{} buffer shape {shape:?} with dtype {} requires {expected_bytes} bytes, got \
                 {actual_bytes} bytes",
                R::LABEL,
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
    /// Returns the logical row-major dimensions.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Element representation.
    /// Returns the element representation.
    #[must_use]
    pub const fn dtype(&self) -> DeviceDType {
        self.dtype
    }

    /// CubeCL device selector whose runtime client owns this allocation.
    #[must_use]
    pub const fn device(&self) -> &R::Device {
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
            backend: R::BACKEND,
            device: DeviceKind::Provider {
                backend: R::PROVIDER,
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
    pub fn expect(&self, shape: &[usize], dtype: DeviceDType, device: &R::Device) -> Result<()> {
        if self.shape != shape {
            return Err(GymnasiumError::ValueError(format!(
                "{} buffer shape must be {shape:?}, got {:?}",
                R::LABEL,
                self.shape
            )));
        }
        if self.dtype != dtype {
            return Err(GymnasiumError::ValueError(format!(
                "{} buffer dtype must be {}, got {}",
                R::LABEL,
                dtype.as_str(),
                self.dtype.as_str()
            )));
        }
        if &self.device != device {
            return Err(GymnasiumError::ValueError(format!(
                "{} buffer device must be {device:?}, got {:?}",
                R::LABEL,
                self.device
            )));
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "cubecl-wgpu"))]
mod tests {
    use cubecl::wgpu::WgpuDevice;

    use super::*;

    /// Allocates a real CubeCL/WGPU handle of the requested shape/dtype and wraps it.
    fn buffer(shape: Vec<usize>, dtype: DeviceDType, device: WgpuDevice) -> CubeClWgpuBuffer {
        let client = WgpuRuntime::<AutoCompiler>::client(&device);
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

        let other_device = WgpuDevice::new(WgpuDeviceKind::Cpu);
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

#[cfg(all(test, feature = "cubecl-cpu"))]
mod cpu_tests {
    use cubecl::cpu::CpuDevice;

    use super::*;

    #[test]
    fn cpu_lease_reports_its_provider_and_names_it_in_errors() {
        let device = CpuDevice;
        let handle = CpuRuntime::client(&device).create_from_slice(&[0u8; 24]);
        // SAFETY: `handle` was allocated above by the CubeCL CPU client for `device`.
        let buf =
            unsafe { CubeClCpuBuffer::try_from_handle(handle, [2, 3], DeviceDType::F32, device) }
                .expect("byte extent matches shape/dtype by construction");

        let metadata = buf.metadata();
        assert_eq!(metadata.backend, BackendKind::CubeClCpu);
        assert_eq!(
            metadata.device,
            DeviceKind::Provider {
                backend: "cubecl-cpu",
                device: format!("{CpuDevice:?}"),
            }
        );
        buf.expect(&[2, 3], DeviceDType::F32, &CpuDevice)
            .expect("matching shape, dtype, and device must pass");
        let error = buf
            .expect(&[6], DeviceDType::F32, &CpuDevice)
            .expect_err("mismatched shape must be rejected");
        assert_eq!(
            error.to_string(),
            "Value error: CubeCL/CPU buffer shape must be [6], got [2, 3]"
        );
    }
}
