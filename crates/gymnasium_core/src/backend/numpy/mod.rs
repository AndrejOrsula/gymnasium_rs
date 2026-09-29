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
                // The Python copy must obey outstanding Rust borrows of its source too.
                let source_guard = PyArrayMethods::try_readonly(slf).map_err(|err| {
                    GymnasiumError::ValueError(format!(
                        "NumPy array cannot be borrowed for reading: {err}"
                    ))
                })?;
                let contiguous_slf: pyo3::Bound<numpy::PyArray<T, numpy::IxDyn>> =
                    numpy::get_array_module(py)?
                        .call_method1("ascontiguousarray", (slf,))?
                        .cast_into()
                        .map_err(|err| {
                            GymnasiumError::TypeError(format!(
                                "NumPy ascontiguousarray returned an incompatible array: {err}"
                            ))
                        })?;
                drop(source_guard);
                *self = contiguous_slf.unbind();
            }
            Ok(())
        })
    }

    /// Borrows the array through a NumPy read guard held for the whole closure
    /// call.
    ///
    /// Non-C-contiguous arrays return `Ok(None)` (the caller falls back to the
    /// repacking `to_vec`). A borrow conflict detected by NumPy's borrow
    /// checker is reported as an error, never silently copied around.
    ///
    /// Zero-length arrays short-circuit to `f(&[])` without acquiring a guard
    /// or reading the data pointer, so the tri-state is NOT a reliable
    /// capability probe on an empty tensor: borrow conflicts and writeability
    /// are never probed there.
    fn with_host_read<R>(&self, f: impl FnOnce(&[T]) -> R) -> Result<Option<R>> {
        pyo3::Python::attach(|py| {
            let slf = self.bind(py);
            if !PyUntypedArrayMethods::is_c_contiguous(slf) {
                return Ok(None);
            }
            if PyUntypedArrayMethods::len(slf) == 0 {
                // An empty array has no elements to borrow; never touch its
                // (possibly dangling) data pointer.
                return Ok(Some(f(&[])));
            }
            let guard = PyArrayMethods::try_readonly(slf).map_err(|err| {
                GymnasiumError::ValueError(format!(
                    "NumPy array cannot be borrowed for reading: {err}"
                ))
            })?;
            Ok(guard.as_slice().ok().map(f))
        })
    }

    /// Mutably borrows the array through a NumPy write guard held for the whole
    /// closure call, mutating the existing array in place.
    ///
    /// Non-C-contiguous arrays return `Ok(None)`. NumPy's two borrow-checker
    /// outcomes are split three ways:
    ///
    /// - [`numpy::BorrowError::AlreadyBorrowed`] is a DETECTED aliasing
    ///   conflict — an outstanding borrow on this array — and is reported as
    ///   [`GymnasiumError::ValueError`]; it must never degrade into a copy.
    /// - [`numpy::BorrowError::NotWriteable`] is a permanent capability
    ///   absence — a read-only array has no sound borrowed write path at all —
    ///   and returns `Ok(None)`, so the caller falls back to the owned,
    ///   rebinding [`TensorLike::replace_from_vec`] path.
    ///
    /// As in [`TensorLike::with_host_read`], zero-length arrays short-circuit
    /// to `f(&mut [])` without acquiring a guard, so neither writeability nor
    /// an outstanding borrow is probed on an empty tensor.
    fn with_host_write<R>(&mut self, f: impl FnOnce(&mut [T]) -> R) -> Result<Option<R>> {
        pyo3::Python::attach(|py| {
            let slf = self.bind(py);
            if !PyUntypedArrayMethods::is_c_contiguous(slf) {
                return Ok(None);
            }
            if PyUntypedArrayMethods::len(slf) == 0 {
                return Ok(Some(f(&mut [])));
            }
            let mut guard = match PyArrayMethods::try_readwrite(slf) {
                Ok(guard) => guard,
                // A read-only array has no borrowed write path at all.
                Err(numpy::BorrowError::NotWriteable) => return Ok(None),
                Err(err) => {
                    return Err(GymnasiumError::ValueError(format!(
                        "NumPy array cannot be borrowed for writing: {err}"
                    )));
                }
            };
            Ok(guard.as_slice_mut().ok().map(f))
        })
    }

    fn to_vec(&self) -> Result<Vec<T>> {
        pyo3::Python::attach(|py| {
            let slf = self.bind(py);
            // Retain admission on the original storage through both direct export and
            // Python repacking. Acquiring only the copy's guard bypasses source conflicts.
            let _source_guard = PyArrayMethods::try_readonly(slf).map_err(|err| {
                GymnasiumError::ValueError(format!(
                    "NumPy array cannot be borrowed for reading: {err}"
                ))
            })?;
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
            let readonly = array.try_readonly().map_err(|err| {
                GymnasiumError::ValueError(format!(
                    "NumPy array cannot be borrowed for reading: {err}"
                ))
            })?;
            let values = readonly.as_slice().map_err(|err| {
                GymnasiumError::TypeError(format!(
                    "NumPy array values could not be exported as an owned Vec: {err}"
                ))
            })?;
            Ok(values.to_vec())
        })
    }
}
