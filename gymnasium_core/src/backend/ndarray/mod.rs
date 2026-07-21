use super::{BackendKind, DType, DeviceKind, Result, TensorLike};
use ::std::borrow::Cow;

impl<T> TensorLike<T> for ndarray::Array<T, ndarray::IxDyn>
where
    T: DType + Clone,
{
    fn backend(&self) -> BackendKind {
        BackendKind::Ndarray
    }

    fn device(&self) -> DeviceKind {
        DeviceKind::Cpu
    }

    fn shape(&self) -> Cow<'_, [usize]> {
        Cow::Borrowed(self.shape())
    }

    fn from_shape_vec(shape: &[usize], data: Vec<T>) -> Result<Self>
    where
        Self: Sized,
    {
        Ok(ndarray::Array::from_shape_vec(shape, data)?)
    }

    fn from_vec(data: Vec<T>) -> Result<Self>
    where
        Self: Sized,
    {
        Ok(ndarray::Array::from_vec(data).into_dyn())
    }

    fn is_contiguous(&self) -> bool {
        ndarray::Array::is_standard_layout(self)
    }

    fn ensure_contiguous(&mut self) -> Result<()> {
        let standard_layout = self.as_standard_layout();
        if standard_layout.is_owned() {
            *self = standard_layout.into_owned();
        }
        Ok(())
    }

    unsafe fn as_slice(&self) -> Option<&[T]> {
        self.as_slice_memory_order()
    }

    unsafe fn as_slice_mut(&mut self) -> Option<&mut [T]> {
        self.as_slice_memory_order_mut()
    }

    fn to_vec(&self) -> Result<Vec<T>> {
        if ndarray::Array::is_standard_layout(self) {
            let values = self
                .as_slice_memory_order()
                .expect("standard-layout ndarray tensor must expose a memory-order slice");
            Ok(values.to_vec())
        } else {
            Ok(self.iter().cloned().collect())
        }
    }
}
