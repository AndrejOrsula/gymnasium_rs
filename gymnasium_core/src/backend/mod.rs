use crate::Result;
use ::std::borrow::Cow;

pub mod common;
#[cfg(feature = "cubecl-wgpu")]
mod cubecl_wgpu;
pub mod std;

#[cfg(feature = "burn")]
pub mod burn;
#[cfg(feature = "ndarray")]
pub mod ndarray;
#[cfg(feature = "numpy")]
pub mod numpy;
#[cfg(feature = "python")]
pub mod python;

pub use common::{BackendKind, DeviceKind, TensorMetadata};
#[cfg(feature = "cubecl-wgpu")]
pub use cubecl_wgpu::{CubeClWgpuBuffer, DeviceDType};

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
