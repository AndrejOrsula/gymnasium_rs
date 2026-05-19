use super::{BackendKind, DType, DeviceKind, Result, TensorLike};
use ::std::borrow::Cow;

impl<T> TensorLike<T> for candle_core::Tensor
where
    T: DType + candle_core::WithDType,
{
    fn backend(&self) -> BackendKind {
        BackendKind::Candle
    }

    fn device(&self) -> DeviceKind {
        match candle_core::Tensor::device(self).location() {
            candle_core::DeviceLocation::Cpu => DeviceKind::Cpu,
            candle_core::DeviceLocation::Cuda { gpu_id } => DeviceKind::Cuda { ordinal: gpu_id },
            candle_core::DeviceLocation::Metal { gpu_id } => DeviceKind::Metal { ordinal: gpu_id },
        }
    }

    fn shape(&self) -> Cow<'_, [usize]> {
        Cow::Borrowed(self.shape().dims())
    }

    fn from_shape_vec(shape: &[usize], data: Vec<T>) -> Result<Self>
    where
        Self: Sized,
    {
        Ok(candle_core::Tensor::from_vec(
            data,
            shape,
            &candle_core::Device::Cpu,
        )?)
    }

    fn is_contiguous(&self) -> bool {
        candle_core::Tensor::is_contiguous(self)
    }

    fn ensure_contiguous(&mut self) -> Result<()> {
        if !candle_core::Tensor::is_contiguous(self) {
            *self = candle_core::Tensor::contiguous(self)?;
        }
        Ok(())
    }

    fn as_slice(&self) -> Option<&[T]> {
        None
    }

    fn as_slice_mut(&mut self) -> Option<&mut [T]> {
        None
    }

    fn to_vec(&self) -> Result<Vec<T>> {
        let tensor = if candle_core::Tensor::is_contiguous(self) {
            self.clone()
        } else {
            candle_core::Tensor::contiguous(self)?
        };
        Ok(tensor.flatten_all()?.to_vec1::<T>()?)
    }
}
