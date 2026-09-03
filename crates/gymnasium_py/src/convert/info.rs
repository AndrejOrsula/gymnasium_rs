//! Private info-conversion owner (see the seam map in [`super`]):
//! `Info`/`InfoValue` trees to Python values, the vector dict-of-arrays
//! layout with generated `_key` presence masks, the reserved terminal-key
//! namespace rule, and same-step `final_obs`/`final_info` assembly.

use gymnasium::{
    Info, InfoValue, VectorEnv as RustVectorEnv, VectorInfo, VectorStepReturn, VectorWorkerStepKind,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyDictMethods, PyList};

use super::limits::PythonConversionBudget;
use super::transition::{observation_to_py, split_batched_observations};
use crate::{gymnasium_error_to_py, numpy_array_bool, numpy_array_object, ClassicObservation};

pub(super) fn info_to_py(py: Python<'_>, info: Info) -> PyResult<Py<PyAny>> {
    let mut budget = PythonConversionBudget::default();
    budget.with_depth("info", |budget| {
        let dict = PyDict::new(py);
        budget.charge_elements(info.len(), "info")?;
        for (key, value) in info {
            budget.charge_string_bytes(key.len(), "info")?;
            dict.set_item(key, info_value_to_py(py, value, budget)?)?;
        }
        Ok(dict.into_any().unbind())
    })
}

pub(super) fn vector_info_to_py(py: Python<'_>, infos: &VectorInfo) -> PyResult<Py<PyAny>> {
    let mut budget = PythonConversionBudget::default();
    Ok(
        vector_info_dict(py, infos, "vector reset info", false, &mut budget)?
            .into_any()
            .unbind(),
    )
}

fn vector_info_dict<'py>(
    py: Python<'py>,
    infos: &VectorInfo,
    context: &str,
    reserve_terminal_keys: bool,
    budget: &mut PythonConversionBudget,
) -> PyResult<Bound<'py, PyDict>> {
    budget.with_depth(context, |budget| {
        // Charge the complete key vocabulary before namespace validation can
        // format generated mask names. This keeps oversized provider-facing
        // strings from being materialized before the limit is checked.
        for key in infos.values().keys() {
            budget.charge_string_bytes(key.len(), context)?;
            budget.charge_string_bytes(1, context)?; // generated `_key`
        }
        validate_vector_info_namespace(infos, context, reserve_terminal_keys)?;
        let dict = PyDict::new(py);
        for (key, values) in infos.values() {
            budget.charge_elements(values.len(), context)?;
            let mut column = Vec::with_capacity(infos.num_envs());
            let mut mask = Vec::with_capacity(infos.num_envs());
            for value in values {
                if let Some(value) = value.clone() {
                    column.push(info_value_to_py(py, value, budget)?);
                    mask.push(true);
                } else {
                    column.push(py.None());
                    mask.push(false);
                }
            }
            dict.set_item(key, numpy_array_object(py, column)?)?;
            dict.set_item(
                format!("_{key}"),
                numpy_array_bool(py, &[infos.num_envs()], mask)?,
            )?;
        }
        Ok(dict)
    })
}

fn validate_vector_info_namespace(
    infos: &VectorInfo,
    context: &str,
    reserve_terminal_keys: bool,
) -> PyResult<()> {
    const TERMINAL_KEYS: [&str; 4] = ["final_obs", "_final_obs", "final_info", "_final_info"];

    if reserve_terminal_keys {
        for key in TERMINAL_KEYS {
            if infos.values().contains_key(key) {
                return Err(PyValueError::new_err(format!(
                    "{context} key '{key}' is reserved for generated vector terminal info"
                )));
            }
        }
    }

    // One reusable buffer instead of a fresh `String` per key.
    let mut mask_key = String::new();
    for key in infos.values().keys() {
        mask_key.clear();
        mask_key.push('_');
        mask_key.push_str(key);
        if infos.values().contains_key(mask_key.as_str()) {
            return Err(PyValueError::new_err(format!(
                "{context} key '{mask_key}' collides with the generated presence mask for '{key}'"
            )));
        }
    }

    Ok(())
}

pub(super) fn vector_step_info_to_py<V>(
    py: Python<'_>,
    step: &VectorStepReturn<V>,
    expected_num_envs: usize,
) -> PyResult<Py<PyAny>>
where
    V: RustVectorEnv<DType = f32, BatchedTensorLike = ClassicObservation>,
{
    let worker_steps = step
        .worker_steps(expected_num_envs)
        .map_err(gymnasium_error_to_py)?;

    let mut budget = PythonConversionBudget::default();
    let dict = vector_info_dict(py, &step.infos, "vector step info", true, &mut budget)?;
    let mut same_step_final_mask = Vec::with_capacity(expected_num_envs);
    for worker_step in worker_steps {
        same_step_final_mask.push(worker_step.kind() == VectorWorkerStepKind::SameStepAutoReset);
    }

    if same_step_final_mask.iter().any(|value| *value) {
        let final_observations = step.final_observations.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "same-step autoreset produced final observations mask without final observations",
            )
        })?;
        let worker_observations = split_batched_observations(final_observations)?;
        // The mask and the split observations must describe the same workers.
        // Producers guarantee this, but the pairing below moves each observation
        // out, so prove the widths agree rather than letting a short split
        // silently shorten `final_obs` against its own presence mask.
        if worker_observations.len() != same_step_final_mask.len() {
            return Err(PyValueError::new_err(format!(
                "same-step autoreset produced {} final observation(s) for {} worker(s)",
                worker_observations.len(),
                same_step_final_mask.len()
            )));
        }
        let mut values = Vec::with_capacity(expected_num_envs);
        // The split observations are owned here, so each one moves rather than
        // being cloned out of the vector.
        for (observation, is_final) in worker_observations
            .into_iter()
            .zip(same_step_final_mask.iter().copied())
        {
            if is_final {
                values.push(observation_to_py(py, observation)?);
            } else {
                values.push(py.None());
            }
        }
        dict.set_item("final_obs", numpy_array_object(py, values)?)?;
        dict.set_item(
            "_final_obs",
            numpy_array_bool(py, &[expected_num_envs], same_step_final_mask.clone())?,
        )?;

        let final_worker_infos = (0..expected_num_envs)
            .map(|worker_index| {
                same_step_final_mask[worker_index]
                    .then(|| step.final_infos.worker_info(worker_index))
                    .transpose()
            })
            .collect::<gymnasium::GymnasiumResult<Vec<_>>>()
            .map_err(gymnasium_error_to_py)?;
        let final_infos = VectorInfo::from_optional_infos(expected_num_envs, final_worker_infos)
            .map_err(gymnasium_error_to_py)?;
        dict.set_item(
            "final_info",
            vector_info_dict(py, &final_infos, "vector final info", false, &mut budget)?,
        )?;
        dict.set_item(
            "_final_info",
            numpy_array_bool(py, &[expected_num_envs], same_step_final_mask)?,
        )?;
    }

    Ok(dict.into_any().unbind())
}

fn info_value_to_py(
    py: Python<'_>,
    value: InfoValue,
    budget: &mut PythonConversionBudget,
) -> PyResult<Py<PyAny>> {
    match value {
        InfoValue::Null => {
            budget.charge_elements(1, "info")?;
            Ok(py.None())
        }
        InfoValue::Bool(value) => {
            budget.charge_elements(1, "info")?;
            Ok(value.into_pyobject(py)?.to_owned().into_any().unbind())
        }
        InfoValue::I64(value) => {
            budget.charge_elements(1, "info")?;
            Ok(value.into_pyobject(py)?.into_any().unbind())
        }
        InfoValue::U64(value) => {
            budget.charge_elements(1, "info")?;
            Ok(value.into_pyobject(py)?.into_any().unbind())
        }
        InfoValue::F64(value) => {
            budget.charge_elements(1, "info")?;
            Ok(value.into_pyobject(py)?.into_any().unbind())
        }
        InfoValue::String(value) => {
            budget.charge_elements(1, "info")?;
            budget.charge_string_bytes(value.len(), "info")?;
            Ok(value.into_pyobject(py)?.into_any().unbind())
        }
        InfoValue::List(values) => budget.with_depth("info", |budget| {
            budget.charge_elements(values.len(), "info")?;
            let values = values
                .into_iter()
                .map(|value| info_value_to_py(py, value, budget))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, values)?.into_any().unbind())
        }),
        InfoValue::Map(values) => budget.with_depth("info", |budget| {
            budget.charge_elements(values.len(), "info")?;
            let dict = PyDict::new(py);
            for (key, value) in values {
                budget.charge_string_bytes(key.len(), "info")?;
                dict.set_item(key, info_value_to_py(py, value, budget)?)?;
            }
            Ok(dict.into_any().unbind())
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector_info_with_keys(keys: &[&str]) -> VectorInfo {
        let mut infos = VectorInfo::new(1);
        for key in keys {
            infos
                .insert_column((*key).to_owned(), vec![Some(InfoValue::U64(1))])
                .unwrap();
        }
        infos
    }

    #[test]
    fn generated_vector_info_namespace_rejects_mask_and_terminal_collisions() {
        Python::initialize();
        let mask_collision = vector_info_with_keys(&["score", "_score"]);
        let error =
            validate_vector_info_namespace(&mask_collision, "vector step info", true).unwrap_err();
        assert!(error.to_string().contains("generated presence mask"));
        assert!(error.to_string().contains("_score"));

        for reserved in ["final_obs", "_final_obs", "final_info", "_final_info"] {
            let infos = vector_info_with_keys(&[reserved]);
            let error =
                validate_vector_info_namespace(&infos, "vector step info", true).unwrap_err();
            assert!(error.to_string().contains(reserved));
            assert!(error.to_string().contains("reserved"));
        }

        let final_collision = vector_info_with_keys(&["nested", "_nested"]);
        let error = validate_vector_info_namespace(&final_collision, "vector final info", false)
            .unwrap_err();
        assert!(error.to_string().contains("vector final info"));
    }

    #[test]
    fn generated_vector_info_namespace_accepts_nested_values_without_key_rewriting() {
        Python::initialize();
        let mut infos = VectorInfo::new(1);
        infos
            .insert_column(
                "details",
                vec![Some(InfoValue::Map(std::collections::BTreeMap::from([(
                    "final_info".to_owned(),
                    InfoValue::List(vec![InfoValue::String("kept".to_owned())]),
                )])))],
            )
            .unwrap();

        validate_vector_info_namespace(&infos, "vector step info", true).unwrap();
        assert!(matches!(
            infos.get("details").unwrap()[0],
            Some(InfoValue::Map(_))
        ));
    }

    #[test]
    fn info_conversion_rejects_excessive_depth_and_string_bytes() {
        Python::initialize();

        let mut nested = InfoValue::Null;
        for _ in 0..70 {
            nested = InfoValue::List(vec![nested]);
        }
        let mut deep = Info::new();
        deep.insert("nested", nested);
        Python::attach(|py| {
            let error = info_to_py(py, deep).expect_err("excessive info depth must be rejected");
            assert!(error.to_string().contains("depth"), "{error}");

            let mut oversized = Info::new();
            oversized.insert("value", InfoValue::String("x".repeat(1024 * 1024 + 1)));
            let error =
                info_to_py(py, oversized).expect_err("oversized info string must be rejected");
            assert!(error.to_string().contains("string byte"), "{error}");
        });
    }
}
