//! Private action-conversion owner (see the seam map in [`super`]): Python
//! discrete/continuous actions to Rust values — scalar extraction with
//! sequence/`tolist`/`item` coercion, vector action-sequence validation, and
//! batched action tensor assembly.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyAny, PyAnyMethods, PyBool, PyInt, PyList, PyListMethods, PyTuple, PyTupleMethods,
};

use super::{
    error::gymnasium_error_to_py,
    limits::{PythonConversionBudget, optional_shape},
};

#[cfg(feature = "envs")]
pub(crate) fn discrete_action_from_py(action: &Bound<'_, PyAny>) -> PyResult<usize> {
    let mut budget = PythonConversionBudget::default();
    discrete_action_from_py_with_budget(action, &mut budget)
}

#[cfg(feature = "envs")]
fn discrete_action_from_py_with_budget(
    action: &Bound<'_, PyAny>,
    budget: &mut PythonConversionBudget,
) -> PyResult<usize> {
    if action.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "Discrete actions must be integer values, not booleans",
        ));
    }

    if let Ok(action) = action.extract::<usize>() {
        budget.charge_elements(1, "discrete action")?;
        return Ok(action);
    }

    // A negative or oversized integer is a value outside every discrete
    // space, not a value of the wrong type.
    if action.is_instance_of::<PyInt>() {
        return Err(PyValueError::new_err(format!(
            "Discrete action {} is outside the action space",
            action.repr()?
        )));
    }

    if let Ok(list) = action.cast::<PyList>() {
        return budget.with_object(action, "discrete action", |budget| {
            single_usize_from_sequence(list.len(), |index| list.get_item(index), budget)
        });
    }

    if let Ok(tuple) = action.cast::<PyTuple>() {
        return budget.with_object(action, "discrete action", |budget| {
            single_usize_from_sequence(tuple.len(), |index| tuple.get_item(index), budget)
        });
    }

    if action.hasattr("tolist")? {
        let shape = optional_shape(action, "discrete action", budget)?;
        return budget.with_object(action, "discrete action", |budget| {
            let value = action.call_method0("tolist")?;
            if let Some(shape) = shape {
                budget.validate_shape(&shape, "discrete action")?;
            }
            discrete_action_from_py_with_budget(&value, budget)
        });
    }

    if action.hasattr("item")? {
        return budget.with_object(action, "discrete action", |budget| {
            let value = action.call_method0("item")?;
            discrete_action_from_py_with_budget(&value, budget)
        });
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
    let budget = PythonConversionBudget::default();
    budget.validate_shape(&[num_envs, 1], "vector discrete action")?;
    gymnasium::TensorLike::from_shape_vec(&[num_envs, 1], actions).map_err(gymnasium_error_to_py)
}

#[cfg(feature = "envs")]
pub(crate) fn discrete_actions_from_py(
    actions: &Bound<'_, PyAny>,
    num_envs: usize,
) -> PyResult<Vec<usize>> {
    let mut budget = PythonConversionBudget::default();
    if num_envs == 1 {
        if let Ok(action) = discrete_action_from_py_with_budget(actions, &mut budget) {
            return Ok(vec![action]);
        }
        // The scalar convenience attempt may have consumed part of the
        // accounting state before rejecting a shape. Start the exact vector
        // parse with a fresh operation budget.
        budget = PythonConversionBudget::default();
    }

    if let Ok(list) = actions.cast::<PyList>() {
        return budget.with_object(actions, "vector discrete action", |budget| {
            discrete_actions_from_sequence(
                list.len(),
                num_envs,
                |index| list.get_item(index),
                budget,
            )
        });
    }

    if let Ok(tuple) = actions.cast::<PyTuple>() {
        return budget.with_object(actions, "vector discrete action", |budget| {
            discrete_actions_from_sequence(
                tuple.len(),
                num_envs,
                |index| tuple.get_item(index),
                budget,
            )
        });
    }

    if actions.hasattr("tolist")? {
        let shape = optional_shape(actions, "vector discrete action", &budget)?;
        return budget.with_object(actions, "vector discrete action", |budget| {
            let value = actions.call_method0("tolist")?;
            if let Some(shape) = shape {
                budget.validate_shape(&shape, "vector discrete action")?;
            }
            if let Ok(list) = value.cast::<PyList>() {
                return discrete_actions_from_sequence(
                    list.len(),
                    num_envs,
                    |index| list.get_item(index),
                    budget,
                );
            }
            if let Ok(tuple) = value.cast::<PyTuple>() {
                return discrete_actions_from_sequence(
                    tuple.len(),
                    num_envs,
                    |index| tuple.get_item(index),
                    budget,
                );
            }
            Err(PyValueError::new_err(format!(
                "Vector discrete actions must be a sequence with length {num_envs}, got {}",
                value.get_type().name()?
            )))
        });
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
    budget: &mut PythonConversionBudget,
) -> PyResult<Vec<usize>> {
    if len != num_envs {
        return Err(PyValueError::new_err(format!(
            "Vector discrete actions must contain exactly {num_envs} actions, got {len}",
        )));
    }
    budget.charge_elements(len, "vector discrete action")?;
    (0..num_envs)
        .map(|index| {
            let item = get_item(index)?;
            discrete_action_from_py_with_budget(&item, budget).map_err(|err| {
                PyValueError::new_err(format!("Invalid vector action at index {index}: {err}"))
            })
        })
        .collect()
}

#[cfg(feature = "envs")]
fn single_usize_from_sequence<'py>(
    len: usize,
    get_item: impl FnOnce(usize) -> PyResult<Bound<'py, PyAny>>,
    budget: &mut PythonConversionBudget,
) -> PyResult<usize> {
    if len != 1 {
        return Err(PyValueError::new_err(format!(
            "Discrete action sequence must contain exactly one element, got {len}",
        )));
    }
    budget.charge_elements(1, "discrete action")?;
    let item = get_item(0)?;
    discrete_action_from_py_with_budget(&item, budget)
}

#[cfg(feature = "envs")]
pub(crate) fn continuous_action_from_py(
    action: &Bound<'_, PyAny>,
    action_shape: &[usize],
) -> PyResult<Vec<f32>> {
    let mut budget = PythonConversionBudget::default();
    // `validate_shape` reports the element count and compares only against the
    // static limits, so the count is reused rather than revalidated below.
    let expected_elements = budget.validate_shape(action_shape, "continuous action")?;
    let (actual_shape, values) = flatten_continuous_action(action, &mut budget)?;
    if actual_shape == action_shape || (actual_shape.is_empty() && expected_elements == 1) {
        return Ok(values);
    }

    Err(PyValueError::new_err(format!(
        "Continuous action has shape {actual_shape:?}, expected shape {action_shape:?}",
    )))
}

#[cfg(feature = "envs")]
pub(crate) fn batched_continuous_actions(
    actions: Vec<f32>,
    num_envs: usize,
    action_shape: &[usize],
) -> PyResult<gymnasium::envs::classic_control::ContinuousAction> {
    let shape = batched_action_shape(num_envs, action_shape);
    PythonConversionBudget::default().validate_shape(&shape, "vector continuous action")?;
    gymnasium::TensorLike::from_shape_vec(&shape, actions).map_err(gymnasium_error_to_py)
}

#[cfg(feature = "envs")]
pub(crate) fn continuous_actions_from_py(
    actions: &Bound<'_, PyAny>,
    num_envs: usize,
    action_shape: &[usize],
) -> PyResult<Vec<f32>> {
    let mut budget = PythonConversionBudget::default();
    // Reused below instead of recomputing the same product.
    let action_elements = budget.validate_shape(action_shape, "vector continuous action")?;
    if num_envs > budget.limits().max_elements() {
        return Err(PyValueError::new_err(format!(
            "Python vector continuous action element budget exceeded: observed {num_envs}, limit {}",
            budget.limits().max_elements()
        )));
    }
    let (actual_shape, values) = flatten_continuous_action(actions, &mut budget)
        .map_err(|err| PyValueError::new_err(format!("Invalid vector continuous action: {err}")))?;
    let expected_shape = batched_action_shape(num_envs, action_shape);

    // A vector of one-dimensional actions has always accepted one scalar per
    // worker. Keep that convenience, but never flatten a genuinely multi-
    // dimensional action into a worker sequence.
    let scalar_worker_shape = [num_envs];
    let scalar_convenience = action_elements == 1
        && (actual_shape == scalar_worker_shape
            || (num_envs == 1 && (actual_shape.is_empty() || actual_shape == action_shape)));
    if actual_shape == expected_shape || scalar_convenience {
        return Ok(values);
    }

    Err(PyValueError::new_err(format!(
        "Vector continuous actions must contain exactly {num_envs} actions with per-action shape {action_shape:?}; got shape {actual_shape:?}, expected shape {expected_shape:?}",
    )))
}

#[cfg(feature = "envs")]
fn batched_action_shape(num_envs: usize, action_shape: &[usize]) -> Vec<usize> {
    let mut shape = Vec::with_capacity(action_shape.len().saturating_add(1));
    shape.push(num_envs);
    shape.extend_from_slice(action_shape);
    shape
}

#[cfg(feature = "envs")]
fn flatten_continuous_action(
    action: &Bound<'_, PyAny>,
    budget: &mut PythonConversionBudget,
) -> PyResult<(Vec<usize>, Vec<f32>)> {
    if action.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "Continuous actions must be numeric values, not booleans",
        ));
    }

    if let Ok(list) = action.cast::<PyList>() {
        return budget.with_object(action, "continuous action", |budget| {
            flatten_continuous_sequence(list.len(), |index| list.get_item(index), budget)
        });
    }

    if let Ok(tuple) = action.cast::<PyTuple>() {
        return budget.with_object(action, "continuous action", |budget| {
            flatten_continuous_sequence(tuple.len(), |index| tuple.get_item(index), budget)
        });
    }

    // Array-like objects own their shape through `tolist`; use that path before
    // scalar extraction. NumPy currently permits converting a one-dimensional,
    // one-element array directly to a scalar but emits a deprecation warning and
    // will reject it in a future release.
    if action.hasattr("tolist")? {
        let shape = optional_shape(action, "continuous action", budget)?;
        return budget.with_object(action, "continuous action", |budget| {
            let value = action.call_method0("tolist")?;
            if let Some(shape) = shape {
                budget.validate_shape(&shape, "continuous action")?;
            }
            flatten_continuous_action(&value, budget)
        });
    }

    if let Ok(value) = action.extract::<f32>() {
        budget.charge_elements(1, "continuous action")?;
        return Ok((Vec::new(), vec![value]));
    }

    if action.hasattr("item")? {
        return budget.with_object(action, "continuous action", |budget| {
            let value = action.call_method0("item")?;
            flatten_continuous_action(&value, budget)
        });
    }

    Err(PyTypeError::new_err(format!(
        "Continuous action must contain numeric values, got {}",
        action.get_type().name()?
    )))
}

#[cfg(feature = "envs")]
fn flatten_continuous_sequence<'py>(
    len: usize,
    mut get_item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
    budget: &mut PythonConversionBudget,
) -> PyResult<(Vec<usize>, Vec<f32>)> {
    budget.charge_elements(len, "continuous action")?;
    if len == 0 {
        return Ok((vec![0], Vec::new()));
    }

    let first = get_item(0)?;
    let (child_shape, mut values) = flatten_continuous_action(&first, budget)?;
    for index in 1..len {
        let item = get_item(index)?;
        let (actual_shape, child_values) = flatten_continuous_action(&item, budget)?;
        if actual_shape != child_shape {
            return Err(PyValueError::new_err(format!(
                "Continuous action at index {index} has shape {actual_shape:?}, expected shape {child_shape:?}"
            )));
        }
        values.extend(child_values);
    }

    let mut shape = Vec::with_capacity(child_shape.len().saturating_add(1));
    shape.push(len);
    shape.extend(child_shape);
    budget.validate_shape(&shape, "continuous action")?;
    Ok((shape, values))
}

#[cfg(all(test, feature = "envs"))]
mod tests {
    use super::*;
    use pyo3::types::{PyList, PyListMethods};

    #[test]
    fn recursive_actions_reject_cycles_and_excessive_depth() {
        Python::initialize();
        Python::attach(|py| {
            let self_cycle = PyList::empty(py);
            self_cycle.append(self_cycle.as_any()).unwrap();
            let error = continuous_action_from_py(self_cycle.as_any(), &[1])
                .expect_err("self-cycle action must be rejected");
            assert!(error.to_string().contains("cyclic"), "{error}");

            use pyo3::ffi::c_str;
            let nested = py
                .eval(
                    c_str!(
                        "__import__('functools').reduce(lambda value, _: [value], range(70), 0.0)"
                    ),
                    None,
                    None,
                )
                .unwrap();
            let error = continuous_action_from_py(&nested, &[1])
                .expect_err("excessive action depth must be rejected");
            assert!(error.to_string().contains("depth"), "{error}");
        });
    }

    #[test]
    fn recursive_actions_preflight_declared_shape_and_accept_shared_values() {
        Python::initialize();
        Python::attach(|py| {
            use pyo3::ffi::c_str;
            let object = py
                .eval(
                    c_str!(
                        "type('HugeShape', (), {\
                            'shape': (1_000_001,),\
                            'calls': 0,\
                            'tolist': lambda self: setattr(self, 'calls', self.calls + 1)\
                        })()"
                    ),
                    None,
                    None,
                )
                .unwrap();
            let error = continuous_action_from_py(&object, &[1])
                .expect_err("huge declared action shape must be rejected");
            assert!(error.to_string().contains("budget"), "{error}");
            assert_eq!(
                object.getattr("calls").unwrap().extract::<usize>().unwrap(),
                0
            );

            let child = PyList::new(py, [0.5_f32]).unwrap();
            let outer = PyList::empty(py);
            outer.append(child.as_any()).unwrap();
            outer.append(child.as_any()).unwrap();
            let values = continuous_actions_from_py(outer.as_any(), 2, &[1])
                .expect("shared action subobjects are valid");
            assert_eq!(values, vec![0.5, 0.5]);
        });
    }
}
