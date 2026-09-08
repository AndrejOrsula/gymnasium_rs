//! Private parameter-conversion owner for the Python extension: the one place
//! that turns a Python mapping into the environment's `name -> InfoValue`
//! parameter map, turns a map back into a Python dict, and presents a published
//! [`gymnasium::ParamSchema`] to Python.
//!
//! The conversion is deliberately narrow. A parameter value is a number or a
//! bool, never a nested structure, so this owner enforces that shape here
//! rather than letting a nested object reach the schema and be rejected with a
//! less useful message. Element and string-byte budgets match the rest of the
//! extension's conversion policy, so a hostile mapping is bounded before any
//! allocation proportional to its contents.

#![cfg(feature = "envs")]

use std::collections::BTreeMap;

use gymnasium::{InfoValue, ParamSchema};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyDict, PyDictMethods, PyFloat, PyInt, PyString};

use gymnasium::backend::python::{
    PYTHON_CONVERSION_MAX_ELEMENTS, PYTHON_CONVERSION_MAX_STRING_BYTES,
};

/// Convert a Python mapping of parameter values into the map codec's input.
///
/// Accepted values are `bool`, `int`, and `float`; `bool` is checked first
/// because it is an `int` subclass in Python and a bool field would otherwise
/// arrive as `1` and lose the caller's intent. Every other type is refused
/// here, naming the offending key.
pub(crate) fn params_from_py(mapping: &Bound<'_, PyAny>) -> PyResult<BTreeMap<String, InfoValue>> {
    let dict = mapping.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err("environment parameters must be a dict of name -> number")
    })?;
    let len = dict.len();
    if len > PYTHON_CONVERSION_MAX_ELEMENTS {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Python parameter map element budget exceeded: observed {len}, limit \
             {PYTHON_CONVERSION_MAX_ELEMENTS}"
        )));
    }

    let mut map = BTreeMap::new();
    let mut string_bytes = 0usize;
    for (key, value) in dict {
        let name = key
            .cast::<PyString>()
            .map_err(|_| PyTypeError::new_err("parameter names must be strings"))?
            .to_str()?
            .to_string();
        string_bytes = string_bytes.saturating_add(name.len());
        if string_bytes > PYTHON_CONVERSION_MAX_STRING_BYTES {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Python parameter map string byte budget exceeded: observed {string_bytes}, \
                 limit {PYTHON_CONVERSION_MAX_STRING_BYTES}"
            )));
        }
        let decoded = if value.is_instance_of::<PyBool>() {
            InfoValue::Bool(value.extract::<bool>()?)
        } else if value.is_instance_of::<PyInt>() {
            InfoValue::I64(value.extract::<i64>()?)
        } else if value.is_instance_of::<PyFloat>() {
            InfoValue::F64(value.extract::<f64>()?)
        } else {
            return Err(PyTypeError::new_err(format!(
                "parameter '{name}' must be a bool, int, or float"
            )));
        };
        map.insert(name, decoded);
    }
    Ok(map)
}

/// Convert a parameter map into a Python dict of plain numbers and bools.
pub(crate) fn params_to_py(
    py: Python<'_>,
    map: &BTreeMap<String, InfoValue>,
) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    for (name, value) in map {
        match value {
            InfoValue::Bool(v) => dict.set_item(name, *v)?,
            InfoValue::I64(v) => dict.set_item(name, *v)?,
            InfoValue::U64(v) => dict.set_item(name, *v)?,
            InfoValue::F64(v) => dict.set_item(name, *v)?,
            other => {
                return Err(PyTypeError::new_err(format!(
                    "parameter '{name}' carries a value this extension cannot present: {other:?}"
                )))
            }
        }
    }
    Ok(dict.into_any().unbind())
}

/// Present a published schema to Python as a list of per-field dicts.
///
/// The list is in schema order, which is the canonical order of every codec and
/// of the search space's axes, so a consumer can zip it against a sampled
/// vector without re-deriving the order.
pub(crate) fn schema_to_py(py: Python<'_>, schema: &ParamSchema) -> PyResult<Py<PyAny>> {
    let fields = pyo3::types::PyList::empty(py);
    for field in schema.fields() {
        let entry = PyDict::new(py);
        entry.set_item("name", field.name)?;
        entry.set_item("aliases", field.aliases.to_vec())?;
        entry.set_item("kind", field.kind.as_str())?;
        entry.set_item("mutability", field.mutability.as_str())?;
        entry.set_item("scale", field.scale.as_str())?;
        entry.set_item("default", field.default)?;
        entry.set_item("domain", (field.domain.0, field.domain.1))?;
        entry.set_item(
            "default_range",
            (field.default_range.0, field.default_range.1),
        )?;
        entry.set_item("doc", field.doc)?;
        fields.append(entry)?;
    }
    Ok(fields.into_any().unbind())
}
