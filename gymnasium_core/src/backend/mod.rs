use crate::{GymnasiumError, Result};
use ::std::borrow::Cow;

pub mod common;
pub mod std;

#[cfg(feature = "candle")]
pub mod candle;
#[cfg(feature = "ndarray")]
pub mod ndarray;
// #[cfg(feature = "dfdx")]
// pub mod dfdx;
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

    fn as_slice(&self) -> Option<&[T]>;

    fn as_slice_mut(&mut self) -> Option<&mut [T]>;

    fn to_vec(&self) -> Result<Vec<T>> {
        self.as_slice().map(ToOwned::to_owned).ok_or_else(|| {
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

pub trait Shape {}

pub trait Rng: rand::Rng {}
impl<R: rand::Rng> Rng for R {}

pub trait Distribution<T>: rand::distributions::Distribution<T> {}
impl<T, D: rand::distributions::Distribution<T>> Distribution<T> for D {}
