//! Shared tensor element and access traits.

use super::{BackendKind, DeviceKind, TensorMetadata};
use crate::Result;
use std::borrow::Cow;

/// Tensor storage and conversion operations for one backend and element type.
///
/// Shape and value order are logical C-order, independent of the backend's
/// physical layout. The default [`backend`](TensorLike::backend) and
/// [`device`](TensorLike::device) methods report [`Unknown`](BackendKind::Unknown)
/// when an implementation has no more specific metadata. The default host
/// read/write methods report that no borrowed host path is available.
pub trait TensorLike<T>
where
    T: DType,
{
    /// Backend that owns this tensor, or `Unknown` when unspecified.
    fn backend(&self) -> BackendKind {
        BackendKind::Unknown
    }

    /// Device holding this tensor, or `Unknown` when unspecified.
    fn device(&self) -> DeviceKind {
        DeviceKind::Unknown
    }

    /// Describes the backend, device, shape, and element type of this tensor.
    #[must_use]
    fn metadata(&self) -> TensorMetadata
    where
        Self: Sized,
    {
        TensorMetadata::from_tensor::<T, Self>(self)
    }

    /// Logical dimensions in order, independent of physical strides.
    fn shape(&self) -> Cow<'_, [usize]>;

    /// Builds a tensor from `data` laid out in logical (C-order) `shape` order.
    ///
    /// # Errors
    ///
    /// Implementations return an error when `data.len()` does not equal the
    /// product of `shape`, the shape is invalid for the backend (for example an
    /// element count that overflows or exceeds a conversion budget), or the
    /// backend's own construction call fails (for example a NumPy reshape).
    fn from_shape_vec(shape: &[usize], data: Vec<T>) -> Result<Self>
    where
        Self: Sized;

    /// Builds a rank-1 tensor whose single dimension is `data.len()`.
    ///
    /// # Errors
    ///
    /// The default implementation propagates errors from
    /// [`TensorLike::from_shape_vec`].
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
    ///
    /// # Errors
    ///
    /// Propagates errors from the source's [`TensorLike::ensure_contiguous`]
    /// and [`TensorLike::to_vec`], and from this backend's
    /// [`TensorLike::from_shape_vec`].
    fn from_tensor<U>(mut tensor: U) -> Result<Self>
    where
        Self: Sized,
        U: TensorLike<T>,
    {
        tensor.ensure_contiguous()?;
        let shape = tensor.shape();
        let values = tensor.to_vec()?;
        Self::from_shape_vec(&shape, values)
    }

    /// Whether values are stored contiguously in logical C-order.
    fn is_contiguous(&self) -> bool;

    /// Repacks the tensor into contiguous logical-order storage when it is not
    /// already contiguous.
    ///
    /// # Errors
    ///
    /// Implementations return an error when the backend cannot read or repack
    /// its storage (for example a failed Python or device call).
    fn ensure_contiguous(&mut self) -> Result<()>;

    /// Exports tensor values as an owned vector in logical shape order.
    ///
    /// Implementations must perform any backend-specific synchronization,
    /// copying, or repacking required to export storage safely.
    ///
    /// # Errors
    ///
    /// Implementations return an error when the storage cannot be read as `T`
    /// (for example a dtype mismatch, a borrow conflict, or a failed Python or
    /// device read).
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
    ///
    /// # Errors
    ///
    /// The default implementation propagates errors from
    /// [`TensorLike::from_shape_vec`], including a `data` length that does not
    /// match the current shape; on error `self` is left unchanged.
    fn replace_from_vec(&mut self, data: Vec<T>) -> Result<()>
    where
        Self: Sized,
    {
        let shape = self.shape().into_owned();
        *self = Self::from_shape_vec(&shape, data)?;
        Ok(())
    }
}

/// Marker for element types supported by tensor backends.
///
/// The blanket implementation covers every `Clone + 'static` type; backend
/// implementations add their own narrower element bounds where required.
pub trait DType: Clone + 'static {}

impl<T> DType for T where T: Clone + 'static {}
