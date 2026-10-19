//! Private non-`envs` stand-in owner: the one fallback error plus the stub
//! handles both extension classes hold when `gymnasium_rs` is built without
//! the `envs` feature.
//!
//! The stubs mirror the method names of the `envs` family-handle wrappers in
//! `scalar` and `vector`, so the `#[pymethods]` blocks compile unchanged in
//! both builds and keep the same Python surface. Constructors always fail
//! first, so these handles exist only in unit tests; every operation answers
//! with [`envs_unavailable_error`] without inspecting its Python arguments.

// The stubs keep the wrappers' exact signatures, receivers and `PyResult`s
// included, so neither build needs a per-call-site gate.
#![expect(
    clippy::unused_self,
    clippy::unnecessary_wraps,
    reason = "the stubs keep the real wrappers' receivers and `PyResult` signatures"
)]

use std::collections::BTreeMap;

use gymnasium::{EnvSpec, InfoValue, RenderMode};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

pub(crate) fn envs_unavailable_error() -> PyErr {
    PyRuntimeError::new_err(
        "Rust-native environments are unavailable because gymnasium_rs was built without the 'envs' feature",
    )
}

/// Stand-in for the scalar family handle; only unit tests build one.
#[allow(dead_code, reason = "only unit tests construct the stand-in")]
pub(crate) enum NativeEnv {
    Unavailable,
}

/// Stand-in for the parsed reset arguments: nothing is parsed, because every
/// reset path still ends in [`envs_unavailable_error`].
pub(crate) struct ResetRequest;

impl NativeEnv {
    pub(crate) fn reset_request(
        params: Option<&Bound<'_, PyAny>>,
        initial_state: Option<&Bound<'_, PyAny>>,
        tag: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<ResetRequest> {
        let _ = (params, initial_state, tag);
        Ok(ResetRequest)
    }

    pub(crate) fn action_space_py(&self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn observation_space_py(&self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn params_map_raw(&self) -> BTreeMap<String, InfoValue> {
        BTreeMap::new()
    }

    pub(crate) fn params_py(&self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn params_schema_py(&self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn set_params_py(&mut self, _params: &Bound<'_, PyAny>) -> PyResult<()> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn reset_py_with(
        &mut self,
        _py: Python<'_>,
        _request: &ResetRequest,
    ) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn reset_unseeded_py(
        &mut self,
        _py: Python<'_>,
        _request: &ResetRequest,
    ) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn step_py(
        &mut self,
        _py: Python<'_>,
        _action: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn render_py(&mut self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) const fn render_fps(&self) -> Option<u32> {
        None
    }

    pub(crate) fn close_py(&mut self) -> PyResult<()> {
        Err(envs_unavailable_error())
    }
}

pub(crate) fn make_native_env(
    _env_id: &str,
    _seed: Option<u64>,
    _render_mode: RenderMode,
    _params: &BTreeMap<String, InfoValue>,
    _time_limit: bool,
) -> PyResult<(NativeEnv, EnvSpec)> {
    Err(envs_unavailable_error())
}

/// Stand-in for the vector family handle; only unit tests build one.
#[allow(dead_code, reason = "only unit tests construct the stand-in")]
pub(crate) enum NativeVecEnv {
    Unavailable,
}

impl NativeVecEnv {
    pub(crate) fn single_action_space_py(&self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn single_observation_space_py(&self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn action_space_py(&self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn observation_space_py(&self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn params_py(&self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn params_schema_py(&self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn set_params_py(
        &mut self,
        _params: &Bound<'_, PyAny>,
        _index: Option<usize>,
    ) -> PyResult<()> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn reset_py(
        &mut self,
        _py: Python<'_>,
        _seed: Option<&Bound<'_, PyAny>>,
        _reset_mask: Option<&Bound<'_, PyAny>>,
        _params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn step_py(
        &mut self,
        _py: Python<'_>,
        _actions: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) fn render_py(&mut self, _py: Python<'_>) -> PyResult<Py<PyAny>> {
        Err(envs_unavailable_error())
    }

    pub(crate) const fn render_fps(&self) -> Option<u32> {
        None
    }

    pub(crate) fn close_py(&mut self) -> PyResult<()> {
        Err(envs_unavailable_error())
    }
}
