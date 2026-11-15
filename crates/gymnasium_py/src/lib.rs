//! Python extension for exposing Rust `gymnasium_rs` environments.
//!
//! # Private seam map
//!
//! The crate root owns only the `#[pymodule]` registration surface
//! (`gymnasium_rs`: the `NativeEnv`/`NativeVectorEnv` classes, `available_env_ids`,
//! `has_envs`, `HAS_ENVS`, the private `_max_episode_steps`/`_reward_threshold`/`_option_names`
//! registration helpers and the `PYTHON_CONVERSION_*` limits); every other
//! extension invariant has ONE private owner:
//!
//! - `scalar` — the scalar native-env adapter state machine: the `NativeEnv`
//!   wrapper around the catalog's family-erased handle behind the Python
//!   `NativeEnv` class, plus its `make_native_env` construction seam.
//! - `vector` — the vector native-env adapter state machine: the
//!   `NativeVecEnv` wrapper around the family-erased vector behind the Python
//!   `NativeVectorEnv` class, its `make_native_vector_env` construction seam,
//!   and the vector reset-argument parsing policy (per-worker seed lists and
//!   reset masks).
//! - `unavailable` (non-`envs` only) — `envs_unavailable_error`, the one
//!   non-`envs` fallback error, and the stub wrappers that stand in for the
//!   two family handles so both classes keep one cfg-free method surface.
//! - `modes` — the Python-facing mode/metadata presentation policy:
//!   render-mode and vector auto-reset-mode string parsing/formatting plus
//!   spec-metadata dict assembly, compiled with and without `envs`.
//! - `gil` (`envs`-only) — when a native call releases the GIL: synchronous
//!   steps and resets release only after a call of the same kind on the same
//!   owner ran natively for at least the interpreter's switch interval.
//! - `convert` (`envs`-only) — the Rust-to-Python conversion owners; see its
//!   own seam map for `transition`, `info`, `space`, `render`, `action`,
//!   `numpy`, and `error`.
//!
//! Deliberately kept in the crate root: the `ClassicObservation` alias and the
//! `convert` re-exports that `convert`'s `transition`/`info` owners reach
//! through `crate::` paths. The root test
//! module keeps the one construction test that spans both adapter seams.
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
    use crate::scalar::make_native_env;
    use crate::vector::make_native_vector_env;
    use gymnasium::{RenderMode, VectorAutoResetMode};
    use pyo3::exceptions::PyValueError;

    #[test]
    fn unknown_render_modes_fail_before_construction_as_python_value_errors() {
        Python::initialize();
        Python::attach(|py| {
            let Err(error) = make_native_env(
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

            let Err(error) = make_native_vector_env(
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
