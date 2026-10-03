//! Private NumPy array construction owner (see the seam map in [`super`]):
//! typed NumPy array assembly — dtype selection plus reshape — shared by the
//! other conversion owners and re-exported through the crate root for the
//! `transition`/`info` owners' `crate::` paths.

#[cfg(feature = "envs")]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyAnyMethods, PyByteArray, PyDict, PyDictMethods, PyModule, PyTuple};

use super::limits::PythonConversionBudget;

/// The NumPy entry points this module calls, resolved once per interpreter.
///
/// Every array construction previously re-imported `numpy` and re-read its
/// constructor plus its dtype attribute. These are stable module attributes, so
/// they are resolved on first use and reused afterwards; the same objects are
/// passed to the same calls, so array construction and dtype identity are
/// unchanged.
#[cfg(feature = "envs")]
struct NumpyApi {
    ndarray: Py<PyAny>,
    frombuffer: Py<PyAny>,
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
            ndarray: numpy.getattr("ndarray")?.unbind(),
            frombuffer: numpy.getattr("frombuffer")?.unbind(),
            empty: numpy.getattr("empty")?.unbind(),
            float32: numpy.getattr("float32")?.unbind(),
            bool_: numpy.getattr("bool_")?.unbind(),
            uint8: numpy.getattr("uint8")?.unbind(),
            object_: numpy.getattr("object_")?.unbind(),
        })
    })
}

/// Whether `object`'s type is exactly `numpy.ndarray`.
///
/// Subclasses may override `tolist`/`shape`, which the generic action
/// conversion calls, so only the exact type qualifies for a direct buffer
/// read. An unimportable `numpy` simply reports `false`.
#[cfg(feature = "envs")]
pub(super) fn is_exact_numpy_array(object: &Bound<'_, PyAny>) -> bool {
    numpy_api(object.py()).is_ok_and(|numpy| object.get_type().is(numpy.ndarray.bind(object.py())))
}

/// Rejects a typed payload whose length differs from its shape's element count.
#[cfg(feature = "envs")]
fn validate_typed_payload(shape: &[usize], len: usize) -> PyResult<()> {
    let expected = PythonConversionBudget::default().validate_shape(shape, "NumPy array")?;
    if len != expected {
        return Err(PyValueError::new_err(format!(
            "NumPy array shape {shape:?} requires {expected} values but got {len}"
        )));
    }
    Ok(())
}

/// Views `buffer`'s native-endian bytes as a `dtype` array of `shape`.
///
/// Typed payloads are copied once into a fresh `bytearray` rather than turned
/// into one Python object per element for `numpy.array`. The bytearray is
/// mutable, so the C-contiguous result stays writeable, and it is the array's
/// only backing store, so writes never alias Rust-held data.
#[cfg(feature = "envs")]
fn typed_numpy_array(
    py: Python<'_>,
    shape: &[usize],
    dtype: &Py<PyAny>,
    buffer: &Bound<'_, PyByteArray>,
) -> PyResult<Py<PyAny>> {
    let numpy = numpy_api(py)?;
    let array = numpy.frombuffer.bind(py).call1((buffer, dtype.bind(py)))?;
    let shape = PyTuple::new(py, shape.iter().copied())?;
    Ok(array.call_method1("reshape", (shape,))?.unbind())
}

#[cfg(feature = "envs")]
pub(crate) fn numpy_array_f32(
    py: Python<'_>,
    shape: &[usize],
    data: Vec<f32>,
) -> PyResult<Py<PyAny>> {
    numpy_array_f32_from_slice(py, shape, &data)
}

/// Builds a `float32` array of `shape` from borrowed C-order values.
///
/// The values are copied exactly once, into the array's own `bytearray`, so a
/// caller holding contiguous data need not first copy it into a `Vec`.
#[cfg(feature = "envs")]
pub(super) fn numpy_array_f32_from_slice(
    py: Python<'_>,
    shape: &[usize],
    data: &[f32],
) -> PyResult<Py<PyAny>> {
    validate_typed_payload(shape, data.len())?;
    let numpy = numpy_api(py)?;
    let len = std::mem::size_of_val(data);
    let buffer = PyByteArray::new_with(py, len, |bytes| {
        for (chunk, value) in bytes.chunks_exact_mut(size_of::<f32>()).zip(data) {
            chunk.copy_from_slice(&value.to_ne_bytes());
        }
        Ok(())
    })?;
    typed_numpy_array(py, shape, &numpy.float32, &buffer)
}

#[cfg(feature = "envs")]
pub(crate) fn numpy_array_bool(
    py: Python<'_>,
    shape: &[usize],
    data: Vec<bool>,
) -> PyResult<Py<PyAny>> {
    validate_typed_payload(shape, data.len())?;
    let numpy = numpy_api(py)?;
    // NumPy's `bool_` is one byte whose only valid values are 0 and 1.
    let buffer = PyByteArray::new_with(py, data.len(), |bytes| {
        for (byte, &value) in bytes.iter_mut().zip(&data) {
            *byte = u8::from(value);
        }
        Ok(())
    })?;
    typed_numpy_array(py, shape, &numpy.bool_, &buffer)
}

#[cfg(feature = "envs")]
pub(super) fn numpy_array_u8(
    py: Python<'_>,
    shape: &[usize],
    data: Vec<u8>,
) -> PyResult<Py<PyAny>> {
    validate_typed_payload(shape, data.len())?;
    let numpy = numpy_api(py)?;
    let buffer = PyByteArray::new(py, &data);
    typed_numpy_array(py, shape, &numpy.uint8, &buffer)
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
    use pyo3::types::PyList;

    /// Compares typed outputs with the former `numpy.array(list, dtype)` path
    /// and proves each output is a writeable, independent copy.
    ///
    /// `first` and `second` are built from the same payload; writing through
    /// `first` must leave `second` (and so any shared backing store) intact.
    fn assert_typed_outputs_match_list_construction(
        py: Python<'_>,
        first: &Py<PyAny>,
        second: &Py<PyAny>,
        values: Bound<'_, PyList>,
        dtype: &str,
        shape: &[usize],
    ) {
        let locals = PyDict::new(py);
        locals.set_item("first", first.bind(py)).unwrap();
        locals.set_item("second", second.bind(py)).unwrap();
        locals.set_item("values", values).unwrap();
        locals.set_item("dtype", dtype).unwrap();
        locals
            .set_item("shape", PyTuple::new(py, shape.iter().copied()).unwrap())
            .unwrap();
        py.run(
            cr#"
import numpy as np
expected = np.array(values, dtype=dtype).reshape(shape)
for output in (first, second):
    assert type(output) is np.ndarray, type(output)
    assert output.dtype == np.dtype(dtype), output.dtype
    assert output.shape == tuple(shape), output.shape
    assert np.array_equal(output, expected), (output, expected)
    assert output.flags.c_contiguous
    assert output.flags.aligned
    assert output.flags.writeable
if expected.size:
    first[...] = np.logical_not(expected) if dtype == "bool" else expected + 1
    assert np.array_equal(second, expected), (second, expected)
    assert not np.array_equal(first, expected), first
    assert not np.shares_memory(first, second)
"#,
            None,
            Some(&locals),
        )
        .unwrap();
    }

    #[test]
    fn typed_numpy_outputs_are_writeable_independent_c_contiguous_copies() {
        Python::initialize();
        Python::attach(|py| {
            for (shape, data) in [
                (vec![0], vec![]),
                (vec![2, 0, 3], vec![]),
                (vec![3], vec![1.5, -0.0, f32::MAX]),
                (
                    vec![2, 3],
                    vec![0.0, 1.0, -2.5, 3.25, f32::MIN_POSITIVE, -7.0],
                ),
            ] {
                let values = PyList::new(py, data.iter().copied()).unwrap();
                let first = numpy_array_f32(py, &shape, data.clone()).unwrap();
                let second = numpy_array_f32(py, &shape, data).unwrap();
                assert_typed_outputs_match_list_construction(
                    py, &first, &second, values, "float32", &shape,
                );
            }

            for (shape, data) in [
                (vec![0], vec![]),
                (vec![0, 4], vec![]),
                (vec![3], vec![true, false, true]),
                (vec![2, 2], vec![false, true, true, false]),
            ] {
                let values = PyList::new(py, data.iter().copied()).unwrap();
                let first = numpy_array_bool(py, &shape, data.clone()).unwrap();
                let second = numpy_array_bool(py, &shape, data).unwrap();
                assert_typed_outputs_match_list_construction(
                    py, &first, &second, values, "bool", &shape,
                );
            }

            for (shape, data) in [
                (vec![0, 0, 3], vec![]),
                (vec![4], vec![0, 1, 127, 254]),
                (
                    vec![2, 2, 3],
                    (0..12).map(|value| value * 20).collect::<Vec<u8>>(),
                ),
            ] {
                let values = PyList::new(py, data.iter().copied()).unwrap();
                let first = numpy_array_u8(py, &shape, data.clone()).unwrap();
                let second = numpy_array_u8(py, &shape, data).unwrap();
                assert_typed_outputs_match_list_construction(
                    py, &first, &second, values, "uint8", &shape,
                );
            }
        });
    }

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
    fn typed_numpy_outputs_reject_wrong_data_lengths_before_buffer_creation() {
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
