use crate::Result;
use ::std::borrow::Cow;

pub mod common;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
mod cubecl_lease;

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
pub use cubecl_lease::CubeClCpuBuffer;
#[cfg(feature = "cubecl-wgpu")]
pub use cubecl_lease::CubeClWgpuBuffer;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use cubecl_lease::{CubeClBackend, CubeClBuffer, DeviceDType};

pub trait TensorLike<T>
where
    T: DType,
{
    fn backend(&self) -> BackendKind {
        BackendKind::Unknown
    }

    fn device(&self) -> DeviceKind {
        DeviceKind::Unknown
    }

    fn metadata(&self) -> TensorMetadata
    where
        Self: Sized,
    {
        TensorMetadata::from_tensor::<T, Self>(self)
    }

    fn shape(&self) -> Cow<'_, [usize]>;

    fn from_shape_vec(shape: &[usize], data: Vec<T>) -> Result<Self>
    where
        Self: Sized;

    fn from_vec(data: Vec<T>) -> Result<Self>
    where
        Self: Sized,
    {
        Self::from_shape_vec(&[data.len()], data)
    }

    /// Converts another tensor backend with the same dtype into this backend.
    ///
    /// The source tensor is consumed so non-contiguous backends can repack
    /// themselves before exporting owned values.
    fn from_tensor<U>(mut tensor: U) -> Result<Self>
    where
        Self: Sized,
        U: TensorLike<T>,
    {
        tensor.ensure_contiguous()?;
        let shape = tensor.shape().into_owned();
        let values = tensor.to_vec()?;
        Self::from_shape_vec(&shape, values)
    }

    fn is_contiguous(&self) -> bool;

    fn ensure_contiguous(&mut self) -> Result<()>;

    /// Exports tensor values as an owned vector in logical shape order.
    ///
    /// Implementations must perform any backend-specific synchronization,
    /// copying, or repacking required to export storage safely.
    fn to_vec(&self) -> Result<Vec<T>>;

    /// Runs `f` over a borrowed host view of the logical (C-order) element
    /// sequence, holding any provider guard for the closure's full duration.
    ///
    /// The borrowed slice never escapes the closure, so backends that need a
    /// guard (a NumPy borrow flag, a device lease) can keep it alive for
    /// exactly as long as the view is observable.
    ///
    /// Returns `Ok(None)` when the provider has no sound borrowed path — a
    /// non-contiguous layout, device-resident or object storage — in which case
    /// the caller must fall back to [`TensorLike::to_vec`]. Returns `Err` when
    /// the provider *detected* a real conflict (for example NumPy's borrow
    /// checker reporting an existing mutable borrow); callers must propagate
    /// such an error and never swallow it into a silent copy.
    ///
    /// `f` must not re-enter the same tensor: calling another `TensorLike`
    /// method on it (for example [`TensorLike::to_vec`]) from inside the
    /// closure can panic or fail on providers with borrow tracking, because the
    /// view's guard is still held.
    ///
    /// # Errors
    ///
    /// Returns an error when the backend detects an aliasing/borrow conflict or
    /// cannot interpret its storage as the requested element type.
    fn with_host_read<R>(&self, f: impl FnOnce(&[T]) -> R) -> Result<Option<R>>
    where
        Self: Sized,
    {
        let _ = &f;
        Ok(None)
    }

    /// Runs `f` over a mutable borrowed host view of the logical (C-order)
    /// element sequence, holding any provider guard for the closure's full
    /// duration.
    ///
    /// Mutations are applied in place: storage identity is preserved, unlike
    /// [`TensorLike::replace_from_vec`], which may rebind the tensor to fresh
    /// storage. `Ok(None)` and `Err` carry the same contract as
    /// [`TensorLike::with_host_read`], and the same re-entrancy rule applies:
    /// `f` must not call another `TensorLike` method on the same tensor while
    /// the view's guard is held.
    ///
    /// # Errors
    ///
    /// Returns an error when the backend detects an aliasing/borrow conflict or
    /// cannot interpret its storage as the requested element type.
    fn with_host_write<R>(&mut self, f: impl FnOnce(&mut [T]) -> R) -> Result<Option<R>>
    where
        Self: Sized,
    {
        let _ = &f;
        Ok(None)
    }

    /// Replaces tensor values in logical shape order.
    ///
    /// The default implementation builds a fresh tensor with the current shape,
    /// avoiding any aliasing assumptions about backend-owned storage. Backends
    /// may override this to preserve device placement or storage identity.
    fn replace_from_vec(&mut self, data: Vec<T>) -> Result<()>
    where
        Self: Sized,
    {
        let shape = self.shape().into_owned();
        *self = Self::from_shape_vec(&shape, data)?;
        Ok(())
    }
}

pub trait DType: Clone + 'static {}

impl<T> DType for T where T: Clone + 'static {}
