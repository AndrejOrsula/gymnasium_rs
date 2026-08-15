//! Private NumPy array construction owner (see the seam map in [`super`]):
//! typed NumPy array assembly — dtype selection plus reshape — shared by the
//! other conversion owners and re-exported through the crate root for the
//! `transition`/`info` owners' `crate::` paths.

use pyo3::prelude::*;
use pyo3::types::{PyAny, PyAnyMethods, PyDict, PyDictMethods, PyList, PyModule, PyTuple};

#[cfg(feature = "envs")]
pub(crate) fn numpy_array_f32(
    py: Python<'_>,
    shape: &[usize],
    data: Vec<f32>,
) -> PyResult<Py<PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("float32")?)?;
    let list = PyList::new(py, data)?;
    let array = numpy.getattr("array")?.call((list,), Some(&kwargs))?;
    let shape = PyTuple::new(py, shape.iter().copied())?;
    Ok(array.call_method1("reshape", (shape,))?.unbind())
}

#[cfg(feature = "envs")]
pub(crate) fn numpy_array_bool(
    py: Python<'_>,
    shape: &[usize],
    data: Vec<bool>,
) -> PyResult<Py<PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("bool_")?)?;
    let list = PyList::new(py, data)?;
    let array = numpy.getattr("array")?.call((list,), Some(&kwargs))?;
    let shape = PyTuple::new(py, shape.iter().copied())?;
    Ok(array.call_method1("reshape", (shape,))?.unbind())
}

#[cfg(feature = "envs")]
pub(super) fn numpy_array_u8(
    py: Python<'_>,
    shape: &[usize],
    data: Vec<u8>,
) -> PyResult<Py<PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("uint8")?)?;
    let list = PyList::new(py, data)?;
    let array = numpy.getattr("array")?.call((list,), Some(&kwargs))?;
    let shape = PyTuple::new(py, shape.iter().copied())?;
    Ok(array.call_method1("reshape", (shape,))?.unbind())
}

#[cfg(feature = "envs")]
pub(crate) fn numpy_array_object(py: Python<'_>, values: Vec<Py<PyAny>>) -> PyResult<Py<PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("object_")?)?;
    let list = PyList::new(py, values)?;
    Ok(numpy
        .getattr("array")?
        .call((list,), Some(&kwargs))?
        .unbind())
}
