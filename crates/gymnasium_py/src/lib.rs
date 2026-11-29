//! Native Gymnasium bindings for Python. Use `available_env_ids` to list
//! environments and `HAS_ENVS` to check whether native environments are enabled.
//! `NativeEnv` and `NativeVectorEnv` expose scalar and batched operations.
//! The module exports the `PYTHON_CONVERSION_MAX_ELEMENTS` and
//! `PYTHON_CONVERSION_MAX_STRING_BYTES` limits for values crossing the boundary.
//! A synchronous vector call releases the GIL when the previous call of that kind
//! on the same vector ran natively for at least the interpreter's switch interval.
#![cfg(feature = "python")]

#[cfg(feature = "envs")]
use std::collections::BTreeMap;

use gymnasium::backend::python::{
    PYTHON_CONVERSION_MAX_ELEMENTS, PYTHON_CONVERSION_MAX_STRING_BYTES,
};
use pyo3::prelude::*;

#[cfg(feature = "envs")]
mod convert;
#[cfg(feature = "envs")]
mod gil;
mod modes;
#[cfg(feature = "envs")]
mod params;
mod scalar;
#[cfg(not(feature = "envs"))]
mod unavailable;
mod vector;

#[cfg(feature = "envs")]
use convert::{gymnasium_error_to_py, numpy_array_bool, numpy_array_f32, numpy_array_object};
#[cfg(feature = "envs")]
use gymnasium::envs::NativeEnvCatalog;
#[cfg(feature = "envs")]
use gymnasium::envs::classic_control::Observation;
use scalar::PyNativeEnv;
use vector::PyNativeVectorEnv;

#[cfg(feature = "envs")]
type ClassicObservation = Observation;

#[pyfunction]
#[cfg_attr(
    not(feature = "envs"),
    allow(
        clippy::unnecessary_wraps,
        reason = "the native catalog lookup is fallible when `envs` is enabled"
    )
)]
fn available_env_ids() -> PyResult<Vec<String>> {
    #[cfg(feature = "envs")]
    {
        let catalog = NativeEnvCatalog::new().map_err(gymnasium_error_to_py)?;
        Ok(catalog.ids().into_iter().map(str::to_string).collect())
    }

    #[cfg(not(feature = "envs"))]
    Ok(Vec::new())
}

/// The names of the options a public native row declares, in declaration
/// order; empty for a row without options. The Python wrappers route a keyword argument with one
/// of these names to `options` rather than `params`.
#[pyfunction]
#[pyo3(name = "_option_names")]
#[cfg_attr(
    not(feature = "envs"),
    allow(
        clippy::unnecessary_wraps,
        reason = "the native catalog lookup is fallible when `envs` is enabled"
    )
)]
fn option_names(env_id: &str) -> PyResult<Vec<String>> {
    #[cfg(feature = "envs")]
    {
        let catalog = NativeEnvCatalog::new().map_err(gymnasium_error_to_py)?;
        let options = catalog.options(env_id).map_err(gymnasium_error_to_py)?;
        Ok(options
            .iter()
            .map(|option| option.name().to_owned())
            .collect())
    }

    #[cfg(not(feature = "envs"))]
    {
        let _ = env_id;
        Ok(Vec::new())
    }
}

/// Read one field of the registered spec of `env_id` under the Python `options` mapping (the
/// row's defaults when `None`).
#[cfg(feature = "envs")]
fn native_spec_field<T>(
    env_id: &str,
    options: Option<&Bound<'_, PyAny>>,
    field: impl FnOnce(&gymnasium::EnvSpec) -> T,
) -> PyResult<T> {
    let options = match options {
        Some(options) => params::options_from_py(options)?,
        None => BTreeMap::new(),
    };
    let catalog = NativeEnvCatalog::new().map_err(gymnasium_error_to_py)?;
    let spec = catalog
        .spec_with_options(env_id, &options)
        .map_err(gymnasium_error_to_py)?;
    Ok(field(spec))
}

/// The registered `max_episode_steps` of a native environment, which the Gymnasium registration
/// publishes as its spec's limit; `options` selects a combination of the row's options.
#[pyfunction]
#[pyo3(name = "_max_episode_steps", signature = (env_id, options=None))]
#[cfg_attr(
    not(feature = "envs"),
    allow(
        clippy::unnecessary_wraps,
        reason = "the native catalog lookup is fallible when `envs` is enabled"
    )
)]
fn max_episode_steps(env_id: &str, options: Option<&Bound<'_, PyAny>>) -> PyResult<Option<u64>> {
    #[cfg(feature = "envs")]
    {
        native_spec_field(env_id, options, gymnasium::EnvSpec::max_episode_steps)
    }

    #[cfg(not(feature = "envs"))]
    {
        let _ = (env_id, options);
        Ok(None)
    }
}

/// The registered `reward_threshold` of a native environment, which the Gymnasium registration
/// publishes as its spec's threshold; `options` selects a combination of the row's options.
#[pyfunction]
#[pyo3(name = "_reward_threshold", signature = (env_id, options=None))]
#[cfg_attr(
    not(feature = "envs"),
    allow(
        clippy::unnecessary_wraps,
        reason = "the native catalog lookup is fallible when `envs` is enabled"
    )
)]
fn reward_threshold(env_id: &str, options: Option<&Bound<'_, PyAny>>) -> PyResult<Option<f64>> {
    #[cfg(feature = "envs")]
    {
        native_spec_field(env_id, options, gymnasium::EnvSpec::reward_threshold)
    }

    #[cfg(not(feature = "envs"))]
    {
        let _ = (env_id, options);
        Ok(None)
    }
}

#[pyfunction]
fn has_envs() -> bool {
    cfg!(feature = "envs")
}

#[pymodule]
fn gymnasium_rs(_py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNativeEnv>()?;
    module.add_class::<PyNativeVectorEnv>()?;
    module.add_function(wrap_pyfunction!(available_env_ids, module)?)?;
    module.add_function(wrap_pyfunction!(has_envs, module)?)?;
    module.add_function(wrap_pyfunction!(max_episode_steps, module)?)?;
    module.add_function(wrap_pyfunction!(option_names, module)?)?;
    module.add_function(wrap_pyfunction!(reward_threshold, module)?)?;
    module.add("HAS_ENVS", cfg!(feature = "envs"))?;
    module.add(
        "PYTHON_CONVERSION_MAX_ELEMENTS",
        PYTHON_CONVERSION_MAX_ELEMENTS,
    )?;
    module.add(
        "PYTHON_CONVERSION_MAX_STRING_BYTES",
        PYTHON_CONVERSION_MAX_STRING_BYTES,
    )?;
    module.add(
        "__all__",
        [
            "NativeEnv",
            "NativeVectorEnv",
            "available_env_ids",
            "has_envs",
            "HAS_ENVS",
            "PYTHON_CONVERSION_MAX_ELEMENTS",
            "PYTHON_CONVERSION_MAX_STRING_BYTES",
        ],
    )?;
    Ok(())
}

#[cfg(all(test, feature = "envs"))]
mod tests {
    use super::*;
    use gymnasium::{RenderMode, VectorAutoResetMode};
    use pyo3::exceptions::PyValueError;

    #[test]
    fn unknown_render_modes_fail_before_construction_as_python_value_errors() {
        Python::initialize();
        Python::attach(|py| {
            let Err(error) = scalar::make_native_env(
                "rs/classic_control/cart_pole",
                &BTreeMap::new(),
                None,
                RenderMode::Other("holographic".to_owned()),
                BTreeMap::new(),
                true,
            ) else {
                panic!("undeclared render mode must fail before construction");
            };
            assert!(error.is_instance_of::<PyValueError>(py));
            let message = error.to_string();
            assert!(
                message.contains("does not support render mode 'holographic'"),
                "{message}"
            );
            assert!(
                message.contains("no environment was constructed"),
                "{message}"
            );

            let Err(error) = vector::make_native_vector_env(
                "rs/classic_control/pendulum",
                BTreeMap::new(),
                2,
                None,
                RenderMode::Other("holographic".to_owned()),
                VectorAutoResetMode::NextStep,
                BTreeMap::new(),
                "sync",
            ) else {
                panic!("undeclared vector render mode must fail before construction");
            };
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(
                error.to_string().contains("'holographic'"),
                "{}",
                error.to_string()
            );
        });
    }
}
