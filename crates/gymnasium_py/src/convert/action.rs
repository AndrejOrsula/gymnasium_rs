//! Private action-conversion owner (see the seam map in [`super`]): Python
//! discrete/continuous actions to Rust values — scalar extraction with
//! sequence/`tolist`/`item` coercion, vector action-sequence validation, and
//! batched action tensor assembly.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyAnyMethods, PyBool, PyList, PyListMethods, PyTuple, PyTupleMethods};

use super::error::gymnasium_error_to_py;

#[cfg(feature = "envs")]
pub(crate) fn discrete_action_from_py(action: &Bound<'_, PyAny>) -> PyResult<usize> {
    if action.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "Discrete actions must be integer values, not booleans",
        ));
    }

    if let Ok(action) = action.extract::<usize>() {
        return Ok(action);
    }

    if let Ok(list) = action.cast::<PyList>() {
        return single_usize_from_sequence(list.len(), |index| list.get_item(index));
    }

    if let Ok(tuple) = action.cast::<PyTuple>() {
        return single_usize_from_sequence(tuple.len(), |index| tuple.get_item(index));
    }

    if action.hasattr("tolist")? {
        let value = action.call_method0("tolist")?;
        return discrete_action_from_py(&value);
    }

    if action.hasattr("item")? {
        let value = action.call_method0("item")?;
        return discrete_action_from_py(&value);
    }

    Err(PyTypeError::new_err(format!(
        "Discrete action must be an integer scalar or single-element array, got {}",
        action.get_type().name()?
    )))
}

#[cfg(feature = "envs")]
pub(crate) fn batched_discrete_actions(
    actions: Vec<usize>,
    num_envs: usize,
) -> PyResult<gymnasium::envs::classic_control::DiscreteAction> {
    gymnasium::TensorLike::from_shape_vec(&[num_envs, 1], actions).map_err(gymnasium_error_to_py)
}

#[cfg(feature = "envs")]
pub(crate) fn discrete_actions_from_py(
    actions: &Bound<'_, PyAny>,
    num_envs: usize,
) -> PyResult<Vec<usize>> {
    if num_envs == 1 {
        if let Ok(action) = discrete_action_from_py(actions) {
            return Ok(vec![action]);
        }
    }

    if let Ok(list) = actions.cast::<PyList>() {
        return discrete_actions_from_sequence(list.len(), num_envs, |index| list.get_item(index));
    }

    if let Ok(tuple) = actions.cast::<PyTuple>() {
        return discrete_actions_from_sequence(tuple.len(), num_envs, |index| {
            tuple.get_item(index)
        });
    }

    if actions.hasattr("tolist")? {
        let value = actions.call_method0("tolist")?;
        return discrete_actions_from_py(&value, num_envs);
    }

    Err(PyValueError::new_err(format!(
        "Vector discrete actions must be a sequence with length {num_envs}, got {}",
        actions.get_type().name()?
    )))
}

#[cfg(feature = "envs")]
fn discrete_actions_from_sequence<'py>(
    len: usize,
    num_envs: usize,
    mut get_item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Vec<usize>> {
    if len != num_envs {
        return Err(PyValueError::new_err(format!(
            "Vector discrete actions must contain exactly {num_envs} actions, got {len}",
        )));
    }
    (0..num_envs)
        .map(|index| {
            let item = get_item(index)?;
            discrete_action_from_py(&item).map_err(|err| {
                PyValueError::new_err(format!("Invalid vector action at index {index}: {err}"))
            })
        })
        .collect()
}

#[cfg(feature = "envs")]
fn single_usize_from_sequence<'py>(
    len: usize,
    get_item: impl FnOnce(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<usize> {
    if len != 1 {
        return Err(PyValueError::new_err(format!(
            "Discrete action sequence must contain exactly one element, got {len}",
        )));
    }
    let item = get_item(0)?;
    discrete_action_from_py(&item)
}

#[cfg(feature = "envs")]
pub(crate) fn continuous_action_from_py(action: &Bound<'_, PyAny>) -> PyResult<f32> {
    if action.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "Continuous actions must be numeric values, not booleans",
        ));
    }

    if let Ok(list) = action.cast::<PyList>() {
        return single_f32_from_sequence(list.len(), |index| list.get_item(index));
    }

    if let Ok(tuple) = action.cast::<PyTuple>() {
        return single_f32_from_sequence(tuple.len(), |index| tuple.get_item(index));
    }

    if action.hasattr("tolist")? {
        let value = action.call_method0("tolist")?;
        return continuous_action_from_py(&value);
    }

    // Array-like objects own their shape through `tolist`; use that path before
    // scalar extraction. NumPy currently permits converting a one-dimensional,
    // one-element array directly to a scalar but emits a deprecation warning and
    // will reject it in a future release.
    if let Ok(action) = action.extract::<f32>() {
        return Ok(action);
    }

    if action.hasattr("item")? {
        let value = action.call_method0("item")?;
        return continuous_action_from_py(&value);
    }

    Err(PyTypeError::new_err(format!(
        "Continuous action must be a numeric scalar or single-element array, got {}",
        action.get_type().name()?
    )))
}

#[cfg(feature = "envs")]
pub(crate) fn batched_continuous_actions(
    actions: Vec<f32>,
    num_envs: usize,
) -> PyResult<gymnasium::envs::classic_control::ContinuousAction> {
    gymnasium::TensorLike::from_shape_vec(&[num_envs, 1], actions).map_err(gymnasium_error_to_py)
}

#[cfg(feature = "envs")]
pub(crate) fn continuous_actions_from_py(
    actions: &Bound<'_, PyAny>,
    num_envs: usize,
) -> PyResult<Vec<f32>> {
    if num_envs == 1 {
        if let Ok(action) = continuous_action_from_py(actions) {
            return Ok(vec![action]);
        }
    }

    if let Ok(list) = actions.cast::<PyList>() {
        return continuous_actions_from_sequence(list.len(), num_envs, |index| {
            list.get_item(index)
        });
    }

    if let Ok(tuple) = actions.cast::<PyTuple>() {
        return continuous_actions_from_sequence(tuple.len(), num_envs, |index| {
            tuple.get_item(index)
        });
    }

    if actions.hasattr("tolist")? {
        let value = actions.call_method0("tolist")?;
        return continuous_actions_from_py(&value, num_envs);
    }

    Err(PyValueError::new_err(format!(
        "Vector continuous actions must be a sequence with length {num_envs}, got {}",
        actions.get_type().name()?
    )))
}

#[cfg(feature = "envs")]
fn continuous_actions_from_sequence<'py>(
    len: usize,
    num_envs: usize,
    mut get_item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Vec<f32>> {
    if len != num_envs {
        return Err(PyValueError::new_err(format!(
            "Vector continuous actions must contain exactly {num_envs} actions, got {len}",
        )));
    }
    (0..num_envs)
        .map(|index| {
            let item = get_item(index)?;
            continuous_action_from_py(&item).map_err(|err| {
                PyValueError::new_err(format!(
                    "Invalid vector continuous action at index {index}: {err}"
                ))
            })
        })
        .collect()
}

#[cfg(feature = "envs")]
fn single_f32_from_sequence<'py>(
    len: usize,
    get_item: impl FnOnce(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<f32> {
    if len != 1 {
        return Err(PyValueError::new_err(format!(
            "Continuous action sequence must contain exactly one element, got {len}",
        )));
    }
    let item = get_item(0)?;
    continuous_action_from_py(&item)
}
