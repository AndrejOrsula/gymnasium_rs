use crate::{BackendKind, DType, DeviceKind, GymnasiumError, Result, TensorLike};
use ::std::borrow::Cow;
use numpy::{PyArrayMethods, PyUntypedArrayMethods};
use pyo3::types::PyAnyMethods;

impl<T> TensorLike<T> for pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>
where
    T: DType + numpy::Element,
{
    fn backend(&self) -> BackendKind {
        BackendKind::NumPy
    }

    fn device(&self) -> DeviceKind {
        DeviceKind::Cpu
    }

    fn shape(&self) -> Cow<'_, [usize]> {
        pyo3::Python::attach(|py| {
            Cow::Owned(PyUntypedArrayMethods::shape(self.bind(py)).to_owned())
        })
    }

    fn from_shape_vec(shape: &[usize], data: Vec<T>) -> Result<Self>
    where
        Self: Sized,
        T: Clone,
    {
        pyo3::Python::attach(|py| {
            let array = numpy::PyArray::from_vec(py, data);
            let array = PyArrayMethods::reshape(&array, shape)?;
            Ok(array.to_dyn().to_owned().unbind())
        })
    }

    fn from_vec(data: Vec<T>) -> Result<Self>
    where
        Self: Sized,
    {
        Ok(pyo3::Python::attach(|py| {
            let array = numpy::PyArray::from_vec(py, data);
            let array = PyArrayMethods::to_dyn(&array).to_owned();
            array.unbind()
        }))
    }

    fn is_contiguous(&self) -> bool {
        pyo3::Python::attach(|py| PyUntypedArrayMethods::is_c_contiguous(self.bind(py)))
    }

    fn ensure_contiguous(&mut self) -> Result<()> {
        pyo3::Python::attach(|py| {
            let slf = self.bind(py);
            if !PyUntypedArrayMethods::is_c_contiguous(slf) {
                let contiguous_slf: pyo3::Bound<numpy::PyArray<T, numpy::IxDyn>> =
                    numpy::get_array_module(py)?
                        .call_method1("ascontiguousarray", (slf,))?
                        .cast_into()
                        .map_err(|err| {
                            GymnasiumError::TypeError(format!(
                                "NumPy ascontiguousarray returned an incompatible array: {err}"
                            ))
                        })?;
                *self = contiguous_slf.unbind();
            }
            Ok(())
        })
    }

    fn to_vec(&self) -> Result<Vec<T>> {
        pyo3::Python::attach(|py| {
            let slf = self.bind(py);
            let array = if PyUntypedArrayMethods::is_c_contiguous(slf) {
                slf.clone()
            } else {
                numpy::get_array_module(py)?
                    .call_method1("ascontiguousarray", (slf,))?
                    .cast_into()
                    .map_err(|err| {
                        GymnasiumError::TypeError(format!(
                            "NumPy ascontiguousarray returned an incompatible array: {err}"
                        ))
                    })?
            };
            let readonly = array.readonly();
            let values = readonly.as_slice().map_err(|err| {
                GymnasiumError::TypeError(format!(
                    "NumPy array values could not be exported as an owned Vec: {err}"
                ))
            })?;
            Ok(values.to_vec())
        })
    }
}
