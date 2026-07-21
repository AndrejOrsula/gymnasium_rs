use crate::{GymnasiumError, Result};
use ::std::borrow::Cow;

pub mod common;
pub mod std;

#[cfg(feature = "burn")]
pub mod burn;
#[cfg(feature = "ndarray")]
pub mod ndarray;
#[cfg(feature = "numpy")]
pub mod numpy;
#[cfg(feature = "python")]
pub mod python;

pub use common::{BackendKind, DeviceKind, DummyDevice, TensorMetadata};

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

    /// Returns a borrowed contiguous view when this backend can expose one.
    ///
    /// This is an optional fast path. Callers that need owned values should use
    /// `to_vec`, because backends may need to copy or repack non-contiguous
    /// layouts before exporting values.
    ///
    /// # Safety
    ///
    /// Callers must ensure no other handle to the same underlying buffer
    /// (e.g. another clone of a reference-counted backend handle) is alive for
    /// the lifetime of the returned slice, and that the underlying storage is
    /// not concurrently modified by other native or foreign-language code.
    unsafe fn as_slice(&self) -> Option<&[T]>;

    /// Returns a borrowed mutable contiguous view when this backend can expose one.
    ///
    /// # Safety
    ///
    /// Callers must ensure no other handle to the same underlying buffer
    /// (e.g. another clone of a reference-counted backend handle) is alive for
    /// the lifetime of the returned slice, and that the underlying storage is
    /// not concurrently accessed by other native or foreign-language code.
    unsafe fn as_slice_mut(&mut self) -> Option<&mut [T]>;

    /// Exports tensor values as an owned vector in logical shape order.
    ///
    /// Implementations may copy or repack backend storage. The default
    /// implementation only works for backends that expose `as_slice`.
    fn to_vec(&self) -> Result<Vec<T>> {
        // SAFETY: this default impl only reads through the caller-supplied `&self`
        // borrow and drops the slice before returning, adding no aliasing beyond what
        // holding `&self` already implies for `to_vec`'s own contract.
        unsafe { self.as_slice() }
            .map(ToOwned::to_owned)
            .ok_or_else(|| {
                GymnasiumError::TypeError(format!(
                    "{} tensor cannot expose values as a contiguous owned Vec",
                    ::std::any::type_name::<Self>()
                ))
            })
    }
}

pub trait DType: Clone + 'static {}

impl<T> DType for T where T: Clone + 'static {}

pub trait Device {}
