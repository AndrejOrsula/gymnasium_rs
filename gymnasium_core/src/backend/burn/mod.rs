use super::{BackendKind, DType, DeviceKind, Result, TensorLike};
use crate::GymnasiumError;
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
    T: DType + ::burn::tensor::Element + ::burn_ndarray::FloatNdArrayElement,
    ::burn_ndarray::NdArrayTensor: From<::burn_ndarray::SharedArray<T>>,
{
    #[must_use]
    pub fn as_data(&self) -> &::burn::tensor::TensorData {
        &self.data
    }

    #[must_use]
    pub fn into_data(self) -> ::burn::tensor::TensorData {
        self.data
    }

    pub fn from_ranked<const D: usize>(
        tensor: ::burn::tensor::Tensor<::burn_ndarray::NdArray<T>, D>,
    ) -> Self {
        Self {
            data: tensor.into_data(),
            _dtype: PhantomData,
        }
    }

    pub fn into_ranked<const D: usize>(
        self,
    ) -> Result<::burn::tensor::Tensor<::burn_ndarray::NdArray<T>, D>> {
        if self.data.shape.len() != D {
            return Err(GymnasiumError::ValueError(format!(
                "Burn Tensor rank {D} cannot represent dynamic shape {:?}",
                self.data.shape
            )));
        }

        Ok(::burn::tensor::Tensor::from_data(
            self.data,
            &::burn_ndarray::NdArrayDevice::Cpu,
        ))
    }
}

impl<T> TensorLike<T> for BurnTensor<T>
where
    T: DType + ::burn::tensor::Element + ::burn_ndarray::FloatNdArrayElement,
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

impl<T, const D: usize> TensorLike<T> for ::burn::tensor::Tensor<::burn_ndarray::NdArray<T>, D>
where
    T: DType + ::burn::tensor::Element + ::burn_ndarray::FloatNdArrayElement,
    ::burn_ndarray::NdArrayTensor: From<::burn_ndarray::SharedArray<T>>,
{
    fn backend(&self) -> BackendKind {
        BackendKind::Burn
    }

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
        Ok(Self::from_data(data, &::burn_ndarray::NdArrayDevice::Cpu))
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
