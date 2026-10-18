use super::{BackendKind, DType, DeviceKind, Result, TensorLike, common::num_elements};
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

    /// Absorb a ranked Burn tensor into dynamic-rank host storage without
    /// validating its dtype against `T`.
    ///
    /// This compatibility constructor reads device data to the host. A mismatched
    /// dtype is rejected by later typed reads or ranked export. Prefer
    /// [`Self::try_from_ranked`] to validate the imported data immediately.
    pub fn from_ranked<B: Backend, const D: usize>(tensor: ::burn::tensor::Tensor<B, D>) -> Self {
        Self {
            data: tensor.into_data(),
            _dtype: PhantomData,
        }
    }

    /// Read a ranked Burn tensor into validated dynamic-rank host storage.
    ///
    /// # Errors
    ///
    /// Returns an error if the host data cannot be interpreted as `T`, its shape
    /// overflows, or its storage length does not match its shape.
    pub fn try_from_ranked<B: Backend, const D: usize>(
        tensor: ::burn::tensor::Tensor<B, D>,
    ) -> Result<Self> {
        let tensor = Self::from_ranked(tensor);
        tensor.validate_data()?;
        Ok(tensor)
    }

    /// Materialise the stored data as a ranked Burn tensor on backend `B`'s default device.
    ///
    /// Prefer [`Self::into_ranked_on`] when device placement matters.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::into_ranked_on`].
    pub fn into_ranked<B: Backend, const D: usize>(self) -> Result<::burn::tensor::Tensor<B, D>>
    where
        B::Device: Default,
    {
        self.into_ranked_on(&B::Device::default())
    }

    /// Materialise the stored host data as a ranked Burn tensor on `device`.
    ///
    /// # Errors
    ///
    /// Returns an error when `D` is zero, the stored rank does not match `D`,
    /// `T` is not a floating element type, or the stored dtype/shape is invalid.
    pub fn into_ranked_on<B: Backend, const D: usize>(
        self,
        device: &B::Device,
    ) -> Result<::burn::tensor::Tensor<B, D>> {
        validate_ranked_shape::<D>(&self.data.shape)?;
        let dtype = ranked_float_dtype::<T>()?;
        self.validate_data()?;
        Ok(::burn::tensor::Tensor::from_data(
            self.data,
            (device, dtype),
        ))
    }

    fn validate_data(&self) -> Result<()> {
        let values = self.data.as_slice::<T>().map_err(|err| {
            GymnasiumError::TypeError(format!("failed to read Burn tensor values: {err:?}"))
        })?;
        validate_shape_data_len(&self.data.shape, values.len())
    }
}

impl<T> TensorLike<T> for BurnTensor<T>
where
    T: DType + ::burn::tensor::Element,
{
    fn backend(&self) -> BackendKind {
        BackendKind::BurnData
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

    /// Borrows the host `TensorData` bytes as a typed slice.
    ///
    /// Burn 0.21 stores host data contiguously in logical order, so the borrow
    /// always succeeds for a matching element type; a dtype/alignment mismatch
    /// is a real error (`to_vec` fails identically, since it is built on the
    /// same `as_slice`), not a `None` fallback.
    fn with_host_read<R>(&self, f: impl FnOnce(&[T]) -> R) -> Result<Option<R>> {
        let values = self.data.as_slice::<T>().map_err(|err| {
            GymnasiumError::TypeError(format!("failed to borrow Burn tensor values: {err:?}"))
        })?;
        Ok(Some(f(values)))
    }

    /// Mutably borrows the host `TensorData` bytes as a typed slice, mutating
    /// the stored data in place.
    fn with_host_write<R>(&mut self, f: impl FnOnce(&mut [T]) -> R) -> Result<Option<R>> {
        let values = self.data.as_mut_slice::<T>().map_err(|err| {
            GymnasiumError::TypeError(format!(
                "failed to mutably borrow Burn tensor values: {err:?}"
            ))
        })?;
        Ok(Some(f(values)))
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

    fn device(&self) -> DeviceKind {
        let device = Self::device(self);
        DeviceKind::Provider {
            backend: ::std::any::type_name::<B>(),
            device: format!("{device:?}"),
        }
    }

    fn shape(&self) -> Cow<'_, [usize]> {
        Cow::Owned(Self::shape(self).dims::<D>().to_vec())
    }

    fn from_shape_vec(shape: &[usize], data: Vec<T>) -> Result<Self>
    where
        Self: Sized,
    {
        burn_tensor_from_shape_vec_on(shape, data, &B::Device::default())
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    fn ensure_contiguous(&mut self) -> Result<()> {
        Ok(())
    }

    fn to_vec(&self) -> Result<Vec<T>> {
        self.to_data().to_vec::<T>().map_err(|err| {
            GymnasiumError::TypeError(format!("failed to export Burn tensor values: {err:?}"))
        })
    }

    fn replace_from_vec(&mut self, data: Vec<T>) -> Result<()> {
        let dtype = ranked_float_dtype::<T>()?;
        if self.dtype() != dtype {
            return Err(GymnasiumError::TypeError(format!(
                "Burn tensor dtype {:?} does not match replacement dtype {dtype:?}",
                self.dtype()
            )));
        }
        let shape = Self::shape(self).dims::<D>().to_vec();
        validate_shape_data_len(&shape, data.len())?;
        let device = Self::device(self);
        let data = ::burn::tensor::TensorData::new(data, shape);
        *self = Self::from_data(data, (&device, dtype));
        Ok(())
    }
}

/// Construct a ranked Burn tensor on an explicit device.
///
/// Unlike [`TensorLike::from_shape_vec`], this function never selects
/// [`Default::default`] device placement implicitly.
///
/// # Errors
///
/// Returns an error when `D` is zero, `shape` has the wrong rank, its element
/// count overflows, it does not match `data.len()`, or `T` is not a floating
/// element type. The tensor uses `T`'s dtype rather than the device default.
pub fn burn_tensor_from_shape_vec_on<T, B, const D: usize>(
    shape: &[usize],
    data: Vec<T>,
    device: &B::Device,
) -> Result<::burn::tensor::Tensor<B, D>>
where
    T: DType + ::burn::tensor::Element,
    B: Backend,
{
    validate_ranked_shape::<D>(shape)?;
    let dtype = ranked_float_dtype::<T>()?;
    validate_shape_data_len(shape, data.len())?;
    let data = ::burn::tensor::TensorData::new(data, shape.to_vec());
    Ok(::burn::tensor::Tensor::from_data(data, (device, dtype)))
}

fn validate_ranked_shape<const D: usize>(shape: &[usize]) -> Result<()> {
    if D == 0 {
        return Err(GymnasiumError::ValueError(
            "Burn ranked tensors require at least one dimension".to_owned(),
        ));
    }
    if shape.len() != D {
        return Err(GymnasiumError::ValueError(format!(
            "Burn Tensor rank {D} cannot represent dynamic shape {shape:?}"
        )));
    }

    Ok(())
}

fn ranked_float_dtype<T: ::burn::tensor::Element>() -> Result<::burn::tensor::DType> {
    let dtype = T::dtype();
    if !dtype.is_float() {
        return Err(GymnasiumError::TypeError(format!(
            "Burn floating tensor cannot store element dtype {dtype:?}"
        )));
    }
    Ok(dtype)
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
