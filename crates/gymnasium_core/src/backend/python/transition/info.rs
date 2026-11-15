//! Private info-conversion owner of the Python backend (see the seam map in
//! [`super`]): Rust [`InfoValue`] trees to Python dictionaries for reset
//! options, and the provider info-dict extraction shared by the reset and
//! step owners.

use crate::{GymnasiumError, InfoValue, IntoInfo, Result};
use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods, PyList, PyTuple};
use pyo3::{Bound, IntoPyObject, Py, PyAny, Python};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::result;

use super::super::limits::PythonConversionBudget;

pub(super) fn reset_info_to_py<'py>(
    py: Python<'py>,
    info: &BTreeMap<String, InfoValue>,
) -> Result<Bound<'py, PyDict>> {
    let mut budget = PythonConversionBudget::default();
    budget.with_depth("reset options", |budget| {
        budget.charge_elements(info.len(), "reset options")?;
        let dict = PyDict::new(py);
        for (key, value) in info {
            budget.charge_string_bytes(key.len(), "reset options")?;
            dict.set_item(key, info_value_to_py(py, value, budget)?)?;
        }
        Ok(dict)
    })
}

fn info_value_to_py(
    py: Python<'_>,
    value: &InfoValue,
    budget: &mut PythonConversionBudget,
) -> Result<Py<PyAny>> {
    match value {
        InfoValue::Null => {
            budget.charge_elements(1, "reset options")?;
            Ok(py.None())
        }
        InfoValue::Bool(value) => {
            budget.charge_elements(1, "reset options")?;
            Ok(infallible((*value).into_pyobject(py))
                .to_owned()
                .into_any()
                .unbind())
        }
        InfoValue::I64(value) => {
            budget.charge_elements(1, "reset options")?;
            Ok(infallible((*value).into_pyobject(py)).into_any().unbind())
        }
        InfoValue::U64(value) => {
            budget.charge_elements(1, "reset options")?;
            Ok(infallible((*value).into_pyobject(py)).into_any().unbind())
        }
        InfoValue::F64(value) => {
            budget.charge_elements(1, "reset options")?;
            Ok(infallible((*value).into_pyobject(py)).into_any().unbind())
        }
        InfoValue::String(value) => {
            budget.charge_elements(1, "reset options")?;
            budget.charge_string_bytes(value.len(), "reset options")?;
            Ok(infallible(value.as_str().into_pyobject(py))
                .into_any()
                .unbind())
        }
        InfoValue::List(values) => budget.with_depth("reset options", |budget| {
            budget.charge_elements(values.len(), "reset options")?;
            let values = values
                .iter()
                .map(|value| info_value_to_py(py, value, budget))
                .collect::<Result<Vec<_>>>()?;
            Ok(PyList::new(py, values)?.into_any().unbind())
        }),
        InfoValue::Map(values) => budget.with_depth("reset options", |budget| {
            budget.charge_elements(values.len(), "reset options")?;
            let dict = PyDict::new(py);
            for (key, value) in values {
                budget.charge_string_bytes(key.len(), "reset options")?;
                dict.set_item(key, info_value_to_py(py, value, budget)?)?;
            }
            Ok(dict.into_any().unbind())
        }),
    }
}

fn infallible<T>(result: result::Result<T, Infallible>) -> T {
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
    let info: Bound<'_, PyDict> = output.get_item(index)?.cast_into().map_err(|err| {
        GymnasiumError::TypeError(format!(
            "Python Gymnasium {method} info is not a dict: {err}"
        ))
    })?;

    // Validate the complete provider tree at the protocol boundary.  The
    // typed `IntoInfo` conversion owns the shared depth/identity/element/
    // string budget, so malformed info cannot remain latent until a later
    // dynamic-erasure call (or recurse without a bound).
    info.clone().unbind().into_info().map_err(|err| match err {
        GymnasiumError::TypeError(message) => GymnasiumError::TypeError(format!(
            "Python Gymnasium {method} info conversion rejected the value: {message}"
        )),
        GymnasiumError::ValueError(message) => GymnasiumError::ValueError(format!(
            "Python Gymnasium {method} info conversion rejected the value: {message}"
        )),
        err => GymnasiumError::TypeError(format!(
            "Python Gymnasium {method} info conversion rejected the value: {err}"
        )),
    })?;

    Ok(info.unbind())
}
