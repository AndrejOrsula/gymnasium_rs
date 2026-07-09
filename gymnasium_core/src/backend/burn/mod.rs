use super::{BackendKind, DType, DeviceKind, Result, TensorLike};
use crate::GymnasiumError;
use ::burn::tensor::backend::Backend;
use ::std::borrow::Cow;
use ::std::marker::PhantomData;

#[derive(Clone, Debug)]
pub struct BurnTensor<T>
where
    T: DType + ::burn::tensor::Element,
{
    data: ::burn::tensor::TensorData,
    _dtype: PhantomData<T>,
}

impl<T> BurnTensor<T>
where
    T: DType + ::burn::tensor::Element,
{
    #[must_use]
    pub fn as_data(&self) -> &::burn::tensor::TensorData {
        &self.data
    }

    #[must_use]
    pub fn into_data(self) -> ::burn::tensor::TensorData {
        self.data
    }

    /// Absorb a ranked Burn tensor on ANY backend `B` into the dynamic-rank host
    /// [`BurnTensor`] (`into_data` reads the tensor to host `TensorData`; a no-op move on
    /// CPU/NdArray, a device→host read on a GPU backend).
    pub fn from_ranked<B: Backend, const D: usize>(tensor: ::burn::tensor::Tensor<B, D>) -> Self {
        Self {
            data: tensor.into_data(),
            _dtype: PhantomData,
        }
    }

    /// Materialise the stored data as a ranked Burn tensor on ANY backend `B` (constructed on
    /// `B`'s default device). Errors if the dynamic rank does not match `D`.
    pub fn into_ranked<B: Backend, const D: usize>(self) -> Result<::burn::tensor::Tensor<B, D>>
    where
        B::Device: Default,
    {
        if self.data.shape.len() != D {
            return Err(GymnasiumError::ValueError(format!(
                "Burn Tensor rank {D} cannot represent dynamic shape {:?}",
                self.data.shape
            )));
        }

        Ok(::burn::tensor::Tensor::from_data(
            self.data,
            &B::Device::default(),
        ))
    }
}

impl<T> TensorLike<T> for BurnTensor<T>
where
    T: DType + ::burn::tensor::Element,
{
    fn backend(&self) -> BackendKind {
        BackendKind::Burn
    }

    fn device(&self) -> DeviceKind {
        DeviceKind::Cpu
    }

    fn shape(&self) -> Cow<'_, [usize]> {
        Cow::Borrowed(&self.data.shape)
    }

    fn from_shape_vec(shape: &[usize], data: Vec<T>) -> Result<Self>
    where
        Self: Sized,
    {
        validate_shape_data_len(shape, data.len())?;
        Ok(Self {
            data: ::burn::tensor::TensorData::new(data, shape.to_vec()),
            _dtype: PhantomData,
        })
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    fn ensure_contiguous(&mut self) -> Result<()> {
        Ok(())
    }

    fn as_slice(&self) -> Option<&[T]> {
        None
    }

    fn as_slice_mut(&mut self) -> Option<&mut [T]> {
        None
    }

    fn to_vec(&self) -> Result<Vec<T>> {
        self.data.to_vec::<T>().map_err(|err| {
            GymnasiumError::TypeError(format!("failed to export Burn tensor values: {err:?}"))
        })
    }
}

impl<T, B, const D: usize> TensorLike<T> for ::burn::tensor::Tensor<B, D>
where
    T: DType + ::burn::tensor::Element,
    B: Backend,
    B::Device: Default,
{
    fn backend(&self) -> BackendKind {
        BackendKind::Burn
    }

    // Reported as CPU: the only Burn backend gymnasium constructs tensors on today is the
    // NdArray (CPU) default. A device-kind-accurate report for GPU backends (e.g. a
    // `DeviceKind::Wgpu`) is a follow-up alongside a wgpu `TensorLike` producer.
    fn device(&self) -> DeviceKind {
        DeviceKind::Cpu
    }

    fn shape(&self) -> Cow<'_, [usize]> {
        Cow::Owned(::burn::tensor::Tensor::shape(self).dims::<D>().to_vec())
    }

    fn from_shape_vec(shape: &[usize], data: Vec<T>) -> Result<Self>
    where
        Self: Sized,
    {
        if shape.len() != D {
            return Err(GymnasiumError::ValueError(format!(
                "Burn Tensor rank {D} cannot represent dynamic shape {shape:?}"
            )));
        }

        validate_shape_data_len(shape, data.len())?;
        let data = ::burn::tensor::TensorData::new(data, shape.to_vec());
        Ok(Self::from_data(data, &B::Device::default()))
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    fn ensure_contiguous(&mut self) -> Result<()> {
        Ok(())
    }

    fn as_slice(&self) -> Option<&[T]> {
        None
    }

    fn as_slice_mut(&mut self) -> Option<&mut [T]> {
        None
    }

    fn to_vec(&self) -> Result<Vec<T>> {
        self.to_data().to_vec::<T>().map_err(|err| {
            GymnasiumError::TypeError(format!("failed to export Burn tensor values: {err:?}"))
        })
    }
}

fn validate_shape_data_len(shape: &[usize], data_len: usize) -> Result<()> {
    let expected = num_elements(shape)?;
    if expected != data_len {
        return Err(GymnasiumError::ValueError(format!(
            "shape {shape:?} expects {expected} value(s), got {data_len}"
        )));
    }
    Ok(())
}

fn num_elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim).ok_or_else(|| {
            GymnasiumError::ValueError(format!("shape {shape:?} overflows usize element count"))
        })
    })
}
