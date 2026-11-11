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

use std::collections::BTreeMap;

use gymnasium::{InfoValue, ParamSchema};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};

use crate::convert::limits::{ListOrTuple, PythonConversionBudget};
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
    params_from_py_bounded(mapping, &mut PythonConversionBudget::default())
}

/// Decode one map while sharing admission with any other maps in this conversion.
pub(crate) fn params_from_py_bounded(
    mapping: &Bound<'_, PyAny>,
    budget: &mut PythonConversionBudget,
) -> PyResult<BTreeMap<String, InfoValue>> {
    let dict = mapping.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err("environment parameters must be a dict of name -> number")
    })?;
    let len = dict.len();
    // A mapping entry contributes its key and scalar value to the shared
    // conversion budget, matching the Rust-owned InfoValue map accounting.
    budget.charge_elements(len.saturating_mul(2), "parameter map")?;

    let mut map = BTreeMap::new();
    for (key, value) in dict {
        let name = parameter_name_from_py(&key, budget)?;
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

/// Convert a Python mapping of row options (`name -> value`, both strings) into the catalog's
/// option map, under the same element and string-byte budgets as a parameter map.
///
/// Legality is the catalog's decision: an unknown option, value, or combination is refused at
/// construction with a `ValueError` that names the legal values.
pub(crate) fn options_from_py(mapping: &Bound<'_, PyAny>) -> PyResult<BTreeMap<String, String>> {
    let budget = &mut PythonConversionBudget::default();
    let dict = mapping.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err("environment options must be a dict of name -> string")
    })?;
    budget.charge_elements(dict.len().saturating_mul(2), "option map")?;
    let mut map = BTreeMap::new();
    for (key, value) in dict {
        if !key.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err("option names must be strings"));
        }
        let name = parameter_name_from_py(&key, budget)?;
        if !value.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(format!(
                "option '{name}' must be a string"
            )));
        }
        let value = parameter_name_from_py(&value, budget)?;
        map.insert(name, value);
    }
    Ok(map)
}

/// Convert one direct parameter key after bounded UTF-8 admission.
///
/// `to_str()` can ask CPython to cache a UTF-8 representation, while copying
/// that borrowed representation into `String` allocates again.  A Unicode
/// code point needs at least one byte, so reject a key that cannot fit in the
/// remaining budget before requesting the cache.  For admitted candidates,
/// the cached UTF-8 representation is bounded by four times that remaining
/// code-point bound; charge its exact cumulative length before taking Rust
/// ownership.
fn parameter_name_from_py(
    value: &Bound<'_, PyAny>,
    budget: &mut PythonConversionBudget,
) -> PyResult<String> {
    let value = value
        .cast::<PyString>()
        .map_err(|_| PyTypeError::new_err("parameter names must be strings"))?;
    let code_points = unicode_code_points(value)?;
    let remaining = budget.remaining_string_bytes();
    let limit = budget.limits().max_string_bytes();
    if code_points > remaining {
        let observed = (limit - remaining).saturating_add(code_points);
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Python parameter map string byte budget exceeded: observed at least {observed}, \
             limit {limit}"
        )));
    }

    let value = value.to_str()?;
    budget.charge_string_bytes(value.len(), "parameter map")?;
    Ok(value.to_owned())
}

/// Convert a scalar reset `initial_state` sequence into the native info value.
///
/// Lists and tuples are the supported Python sequence forms. The bounded
/// admission happens before any values are copied, and booleans stay excluded
/// from the numeric state contract even though Python treats them as integers.
pub(crate) fn initial_state_from_py(value: &Bound<'_, PyAny>) -> PyResult<Vec<InfoValue>> {
    if let Some(sequence) = ListOrTuple::cast(value) {
        return decode_initial_state(sequence.len(), |index| sequence.get_item(index));
    }
    Err(PyTypeError::new_err(
        "reset option `initial_state` must be a list or tuple of numbers",
    ))
}

/// Convert a direct-extension reset tag after bounded UTF-8 admission.
///
/// The code-point check rejects oversized resident strings before `to_str()` can
/// ask CPython for a cached UTF-8 representation. The exact byte check then
/// runs before copying the borrowed text into Rust ownership.
pub(crate) fn tag_from_py(value: &Bound<'_, PyAny>) -> PyResult<String> {
    let tag = value.cast::<PyString>()?;
    let code_points = unicode_code_points(tag)?;
    if code_points > PYTHON_CONVERSION_MAX_STRING_BYTES {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Python reset tag string byte budget exceeded: observed at least {code_points}, \
             limit {PYTHON_CONVERSION_MAX_STRING_BYTES}"
        )));
    }
    let tag = tag.to_str()?;
    let byte_count = tag.len();
    if byte_count > PYTHON_CONVERSION_MAX_STRING_BYTES {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Python reset tag string byte budget exceeded: observed {byte_count}, limit \
             {PYTHON_CONVERSION_MAX_STRING_BYTES}"
        )));
    }
    Ok(tag.to_owned())
}

/// Count the code points of `value` without running Python code.
///
/// `PyAnyMethods::len()` dispatches the Python `__len__` hook, so use the
/// CPython Unicode length primitive for a string-subclass-safe bound. A
/// negative result means CPython raised; that exception is returned.
fn unicode_code_points(value: &Bound<'_, PyString>) -> PyResult<usize> {
    // SAFETY: `PyString` establishes a live Unicode object under the attached
    // interpreter, and the checked C API prepares legacy strings itself.
    let code_points = unsafe { pyo3::ffi::PyUnicode_GetLength(value.as_ptr()) };
    usize::try_from(code_points).map_err(|_| PyErr::fetch(value.py()))
}

fn decode_initial_state<'py>(
    len: usize,
    mut get_item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Vec<InfoValue>> {
    if len > PYTHON_CONVERSION_MAX_ELEMENTS {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Python reset initial_state element budget exceeded: observed {len}, limit \
             {PYTHON_CONVERSION_MAX_ELEMENTS}"
        )));
    }

    (0..len)
        .map(|index| {
            let item = get_item(index)?;
            if item.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(
                    "reset option `initial_state` must contain only numbers",
                ));
            }
            if item.is_instance_of::<PyInt>() {
                return Ok(InfoValue::I64(item.extract::<i64>()?));
            }
            if item.is_instance_of::<PyFloat>() {
                return Ok(InfoValue::F64(item.extract::<f64>()?));
            }
            Err(PyTypeError::new_err(
                "reset option `initial_state` must contain only numbers",
            ))
        })
        .collect()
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
                )));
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
    let fields = PyList::empty(py);
    for field in schema.fields() {
        let entry = PyDict::new(py);
        entry.set_item("name", field.name)?;
        entry.set_item("aliases", field.aliases)?;
        entry.set_item("kind", field.kind.as_str())?;
        entry.set_item("mutability", field.mutability.as_str())?;
        entry.set_item("scale", field.scale.as_str())?;
        entry.set_item("default", field.default)?;
        entry.set_item("domain", field.domain)?;
        entry.set_item("default_range", field.default_range)?;
        entry.set_item("doc", field.doc)?;
        fields.append(entry)?;
    }
    Ok(fields.into_any().unbind())
}
