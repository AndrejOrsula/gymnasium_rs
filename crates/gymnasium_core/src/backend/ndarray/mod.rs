use super::{BackendKind, DType, DeviceKind, TensorLike};
use crate::Result;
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

    /// Borrows the backing storage when the logical (row-major) order matches
    /// the memory order; any other layout returns `Ok(None)`.
    fn with_host_read<R>(&self, f: impl FnOnce(&[T]) -> R) -> Result<Option<R>> {
        if !ndarray::Array::is_standard_layout(self) {
            return Ok(None);
        }
        Ok(self.as_slice().map(f))
    }

    /// Mutably borrows the backing storage when the logical (row-major) order
    /// matches the memory order; any other layout returns `Ok(None)`.
    fn with_host_write<R>(&mut self, f: impl FnOnce(&mut [T]) -> R) -> Result<Option<R>> {
        if !ndarray::Array::is_standard_layout(self) {
            return Ok(None);
        }
        Ok(self.as_slice_mut().map(f))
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
