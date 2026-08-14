//! Private info-conversion owner of the Python backend (see the seam map in
//! [`super`]): Rust [`InfoValue`] trees to Python dictionaries for reset
//! options, and the provider info-dict extraction shared by the reset and
//! step owners.

use crate::{GymnasiumError, InfoValue, Result};
use pyo3::{
    types::{PyAnyMethods, PyDict, PyDictMethods, PyList, PyTuple},
    Bound, IntoPyObject, Py, PyAny, Python,
};
use std::collections::BTreeMap;
use std::convert::Infallible;

pub(super) fn reset_info_to_py<'py>(
    py: Python<'py>,
    info: &BTreeMap<String, InfoValue>,
) -> Result<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (key, value) in info {
        dict.set_item(key, info_value_to_py(py, value)?)?;
    }
    Ok(dict)
}

fn info_value_to_py<'py>(py: Python<'py>, value: &InfoValue) -> Result<Py<PyAny>> {
    match value {
        InfoValue::Null => Ok(py.None()),
        InfoValue::Bool(value) => Ok(infallible((*value).into_pyobject(py))
            .to_owned()
            .into_any()
            .unbind()),
        InfoValue::I64(value) => Ok(infallible((*value).into_pyobject(py)).into_any().unbind()),
        InfoValue::U64(value) => Ok(infallible((*value).into_pyobject(py)).into_any().unbind()),
        InfoValue::F64(value) => Ok(infallible((*value).into_pyobject(py)).into_any().unbind()),
        InfoValue::String(value) => Ok(infallible(value.clone().into_pyobject(py))
            .into_any()
            .unbind()),
        InfoValue::List(values) => {
            let values = values
                .iter()
                .map(|value| info_value_to_py(py, value))
                .collect::<Result<Vec<_>>>()?;
            Ok(PyList::new(py, values)?.into_any().unbind())
        }
        InfoValue::Map(values) => {
            let dict = PyDict::new(py);
            for (key, value) in values {
                dict.set_item(key, info_value_to_py(py, value)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

fn infallible<T>(result: std::result::Result<T, Infallible>) -> T {
    match result {
        Ok(value) => value,
        Err(never) => match never {},
    }
}

pub(super) fn extract_info(
    output: &Bound<'_, PyTuple>,
    index: usize,
    method: &str,
) -> Result<Py<PyDict>> {
    let info: Bound<PyDict> = output.get_item(index)?.cast_into().map_err(|err| {
        GymnasiumError::TypeError(format!(
            "Python Gymnasium {method} info is not a dict: {err}"
        ))
    })?;

    Ok(info.unbind())
}
