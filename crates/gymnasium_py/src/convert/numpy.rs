//! Private NumPy array construction owner (see the seam map in [`super`]):
//! typed NumPy array assembly — dtype selection plus reshape — shared by the
//! other conversion owners and re-exported through the crate root for the
//! `transition`/`info` owners' `crate::` paths.

#[cfg(feature = "envs")]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyAnyMethods, PyDict, PyDictMethods, PyList, PyModule, PyTuple};

use super::limits::PythonConversionBudget;

/// The NumPy entry points this module calls, resolved once per interpreter.
///
/// Every array construction previously re-imported `numpy` and re-read `array`
/// plus its dtype attribute. These are stable module attributes, so they are
/// resolved on first use and reused afterwards; the same objects are passed to
/// the same calls, so array construction and dtype identity are unchanged.
#[cfg(feature = "envs")]
struct NumpyApi {
    array: Py<PyAny>,
    empty: Py<PyAny>,
    float32: Py<PyAny>,
    bool_: Py<PyAny>,
    uint8: Py<PyAny>,
    object_: Py<PyAny>,
}

#[cfg(feature = "envs")]
static NUMPY_API: pyo3::sync::PyOnceLock<NumpyApi> = pyo3::sync::PyOnceLock::new();

#[cfg(feature = "envs")]
fn numpy_api(py: Python<'_>) -> PyResult<&'static NumpyApi> {
    NUMPY_API.get_or_try_init(py, || {
        let numpy = PyModule::import(py, "numpy")?;
        Ok(NumpyApi {
            array: numpy.getattr("array")?.unbind(),
            empty: numpy.getattr("empty")?.unbind(),
            float32: numpy.getattr("float32")?.unbind(),
            bool_: numpy.getattr("bool_")?.unbind(),
            uint8: numpy.getattr("uint8")?.unbind(),
            object_: numpy.getattr("object_")?.unbind(),
        })
    })
}

#[cfg(feature = "envs")]
pub(crate) fn numpy_array_f32(
    py: Python<'_>,
    shape: &[usize],
    data: Vec<f32>,
) -> PyResult<Py<PyAny>> {
    let expected = PythonConversionBudget::default().validate_shape(shape, "NumPy array")?;
    if data.len() != expected {
        return Err(PyValueError::new_err(format!(
            "NumPy array shape {shape:?} requires {expected} values but got {}",
            data.len()
        )));
    }
    let numpy = numpy_api(py)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.float32.bind(py))?;
    let list = PyList::new(py, data)?;
    let array = numpy.array.bind(py).call((list,), Some(&kwargs))?;
    let shape = PyTuple::new(py, shape.iter().copied())?;
    Ok(array.call_method1("reshape", (shape,))?.unbind())
}

#[cfg(feature = "envs")]
pub(crate) fn numpy_array_bool(
    py: Python<'_>,
    shape: &[usize],
    data: Vec<bool>,
) -> PyResult<Py<PyAny>> {
    let expected = PythonConversionBudget::default().validate_shape(shape, "NumPy array")?;
    if data.len() != expected {
        return Err(PyValueError::new_err(format!(
            "NumPy array shape {shape:?} requires {expected} values but got {}",
            data.len()
        )));
    }
    let numpy = numpy_api(py)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.bool_.bind(py))?;
    let list = PyList::new(py, data)?;
    let array = numpy.array.bind(py).call((list,), Some(&kwargs))?;
    let shape = PyTuple::new(py, shape.iter().copied())?;
    Ok(array.call_method1("reshape", (shape,))?.unbind())
}

#[cfg(feature = "envs")]
pub(super) fn numpy_array_u8(
    py: Python<'_>,
    shape: &[usize],
    data: Vec<u8>,
) -> PyResult<Py<PyAny>> {
    let expected = PythonConversionBudget::default().validate_shape(shape, "NumPy array")?;
    if data.len() != expected {
        return Err(PyValueError::new_err(format!(
            "NumPy array shape {shape:?} requires {expected} values but got {}",
            data.len()
        )));
    }
    let numpy = numpy_api(py)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.uint8.bind(py))?;
    let list = PyList::new(py, data)?;
    let array = numpy.array.bind(py).call((list,), Some(&kwargs))?;
    let shape = PyTuple::new(py, shape.iter().copied())?;
    Ok(array.call_method1("reshape", (shape,))?.unbind())
}

#[cfg(feature = "envs")]
pub(crate) fn numpy_array_object(py: Python<'_>, values: Vec<Py<PyAny>>) -> PyResult<Py<PyAny>> {
    PythonConversionBudget::default().charge_elements(values.len(), "NumPy object array")?;
    let numpy = numpy_api(py)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.object_.bind(py))?;
    // Shape inference recursively expands equally shaped arrays/lists even with
    // dtype=object. Each worker value must occupy one opaque object slot instead.
    let array = numpy.empty.bind(py).call((values.len(),), Some(&kwargs))?;
    for (index, value) in values.into_iter().enumerate() {
        array.set_item(index, value)?;
    }
    Ok(array.unbind())
}

#[cfg(all(test, feature = "envs"))]
mod tests {
    use super::*;

    #[test]
    fn object_numpy_outputs_keep_each_worker_value_opaque() {
        Python::initialize();
        Python::attach(|py| {
            let observation = numpy_array_f32(py, &[2], vec![1.0, 2.0]).unwrap();
            let nested = PyList::new(py, [1.0, 2.0]).unwrap().into_any().unbind();
            for values in [
                vec![],
                vec![observation.clone_ref(py)],
                vec![observation.clone_ref(py), observation.clone_ref(py)],
                vec![nested.clone_ref(py), nested.clone_ref(py)],
                vec![observation.clone_ref(py), py.None()],
            ] {
                let expected = values
                    .iter()
                    .map(|value| value.clone_ref(py))
                    .collect::<Vec<_>>();
                let output = numpy_array_object(py, values).unwrap();
                let output = output.bind(py);
                assert_eq!(
                    output
                        .getattr("shape")
                        .unwrap()
                        .extract::<Vec<usize>>()
                        .unwrap(),
                    vec![expected.len()]
                );
                assert_eq!(
                    output
                        .getattr("dtype")
                        .unwrap()
                        .getattr("kind")
                        .unwrap()
                        .extract::<String>()
                        .unwrap(),
                    "O"
                );
                for (index, value) in expected.iter().enumerate() {
                    assert!(output.get_item(index).unwrap().is(value.bind(py)));
                }
            }
        });
    }

    #[test]
    fn typed_numpy_outputs_reject_wrong_data_lengths_before_list_creation() {
        Python::initialize();
        Python::attach(|py| {
            let error = match numpy_array_f32(py, &[2], vec![1.0]) {
                Ok(_) => panic!("f32 output with a short payload must be rejected"),
                Err(error) => error,
            };
            assert!(
                error.to_string().contains("requires 2 values but got 1"),
                "{error}"
            );

            let error = match numpy_array_bool(py, &[2], vec![true]) {
                Ok(_) => panic!("bool output with a short payload must be rejected"),
                Err(error) => error,
            };
            assert!(
                error.to_string().contains("requires 2 values but got 1"),
                "{error}"
            );

            let error = match numpy_array_u8(py, &[2], vec![1]) {
                Ok(_) => panic!("u8 output with a short payload must be rejected"),
                Err(error) => error,
            };
            assert!(
                error.to_string().contains("requires 2 values but got 1"),
                "{error}"
            );
        });
    }
}
