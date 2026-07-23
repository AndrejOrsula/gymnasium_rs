use crate::{BackendKind, DType, DeviceKind, GymnasiumError, Result, TensorLike};
use ::std::borrow::Cow;
use numpy::{PyArrayMethods, PyUntypedArrayMethods};
use pyo3::types::PyAnyMethods;

// TODO: `as_slice`/`as_slice_mut` hand out raw slices into NumPy-owned storage guarded
// only by `unsafe` preconditions. The long-term fix is to replace them with GIL-tied guard
// views (`numpy::PyReadonlyArray`/`PyReadwriteArray`), which enforce the borrow and
// no-concurrent-mutation invariants at runtime. That is a `TensorLike` trait-level redesign
// spanning every backend, so it is deferred rather than done here.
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
    /// Returns `None` when the array cannot be exposed as a sound `&[T]`: when it is
    /// not C-contiguous, when its (non-empty) data pointer is not aligned for `T`
    /// (NumPy can produce unaligned views, e.g. `np.frombuffer` at a byte offset), or
    /// when that pointer is null. A zero-length array yields `Some(&[])` (its pointer
    /// may be null/dangling but is never dereferenced).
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
            if !PyUntypedArrayMethods::is_c_contiguous(slf) {
                return None;
            }
            // `len` is the element count (product of the shape), not a byte count, so it is
            // the correct length for a `[T]` view over `data` (a `*mut T`).
            let len = PyUntypedArrayMethods::len(slf);
            if len == 0 {
                // A zero-length NumPy array may carry a null or dangling data pointer;
                // `from_raw_parts` forbids that even for length 0, so short-circuit to an
                // empty slice without dereferencing the pointer.
                return Some(&[] as &[T]);
            }
            let data = PyArrayMethods::data(slf);
            // `from_raw_parts` also requires a non-null pointer aligned for `T`.
            if data.is_null() || !(data as usize).is_multiple_of(core::mem::align_of::<T>()) {
                return None;
            }
            Some(unsafe { std::slice::from_raw_parts(data, len) })
        })
    }

    /// Returns a mutable view of the internal data as a slice.
    ///
    /// Returns `None` when the array cannot be exposed as a sound `&mut [T]`: when it is
    /// not C-contiguous, when its (non-empty) data pointer is not aligned for `T`
    /// (NumPy can produce unaligned views, e.g. `np.frombuffer` at a byte offset), or
    /// when that pointer is null. A zero-length array yields `Some(&mut [])` (its pointer
    /// may be null/dangling but is never dereferenced).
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
            if !PyUntypedArrayMethods::is_c_contiguous(slf) {
                return None;
            }
            // `len` is the element count (product of the shape), not a byte count, so it is
            // the correct length for a `[T]` view over `data` (a `*mut T`).
            let len = PyUntypedArrayMethods::len(slf);
            if len == 0 {
                // A zero-length NumPy array may carry a null or dangling data pointer;
                // `from_raw_parts_mut` forbids that even for length 0, so short-circuit to
                // an empty slice without dereferencing the pointer.
                return Some(&mut [] as &mut [T]);
            }
            let data = PyArrayMethods::data(slf);
            // `from_raw_parts_mut` also requires a non-null pointer aligned for `T`.
            if data.is_null() || !(data as usize).is_multiple_of(core::mem::align_of::<T>()) {
                return None;
            }
            Some(unsafe { std::slice::from_raw_parts_mut(data, len) })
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
