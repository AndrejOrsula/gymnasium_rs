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

    /// Returns an immutable view of the internal data as a slice.
    ///
    /// # Safety
    ///
    /// Calling this method is undefined behaviour if the underlying array
    /// is aliased mutably by other instances of `PyArray`
    /// or concurrently modified by Python or other native code.
    ///
    /// Please consider the safe alternative `numpy::PyReadonlyArray::as_slice`.
    unsafe fn as_slice(&self) -> Option<&[T]> {
        pyo3::Python::attach(|py| {
            let slf = self.bind(py);
            if PyUntypedArrayMethods::is_c_contiguous(slf) {
                Some(unsafe {
                    std::slice::from_raw_parts(
                        PyArrayMethods::data(slf),
                        PyUntypedArrayMethods::len(slf),
                    )
                })
            } else {
                None
            }
        })
    }

    /// Returns a mutable view of the internal data as a slice.
    ///
    /// # Safety
    ///
    /// Calling this method is undefined behaviour if the underlying array
    /// is aliased immutably or mutably by other instances of `numpy::PyArray`
    /// or concurrently modified by Python or other native code.
    ///
    /// Please consider the safe alternative `numpy::PyReadwriteArray::as_slice_mut`.
    unsafe fn as_slice_mut(&mut self) -> Option<&mut [T]> {
        pyo3::Python::attach(|py| {
            let slf = self.bind(py);
            if PyUntypedArrayMethods::is_c_contiguous(slf) {
                Some(unsafe {
                    std::slice::from_raw_parts_mut(
                        PyArrayMethods::data(slf),
                        PyUntypedArrayMethods::len(slf),
                    )
                })
            } else {
                None
            }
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
