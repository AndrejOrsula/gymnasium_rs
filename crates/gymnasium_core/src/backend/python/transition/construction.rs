//! Construction and version checks for Python Gymnasium providers.

use crate::{GymnasiumError, RenderMode, Result};
use pyo3::types::{IntoPyDict, PyAnyMethods};
use pyo3::{Bound, Py, PyAny, Python};

use gymnasium_sys::registration;

use super::lifecycle;

pub(crate) fn make_env<'py>(
    py: Python<'py>,
    env_id: &str,
    render_mode: &RenderMode,
) -> Result<Bound<'py, PyAny>> {
    let span = tracing::debug_span!(
        "gymnasium.python.construct",
        render_mode = python_render_mode_label(render_mode),
    );
    let _entered = span.enter();
    check_gymnasium_version(py)?;
    let kwargs = if *render_mode == RenderMode::None {
        None
    } else {
        Some([("render_mode", render_mode.to_string_py())].into_py_dict(py)?)
    };
    Ok(registration::make(py, env_id, None, None, kwargs)?)
}

fn python_render_mode_label(render_mode: &RenderMode) -> &'static str {
    match render_mode {
        RenderMode::None => "none",
        RenderMode::Human => "human",
        RenderMode::Image => "rgb_array",
        RenderMode::Text => "ansi",
        RenderMode::Scene => "scene",
        RenderMode::Other(_) => "other",
    }
}

pub(crate) fn from_py_env<C, E, F>(cfg: C, env: Py<PyAny>, build_env: F) -> Result<E>
where
    F: for<'py> FnOnce(C, &'py Bound<'py, PyAny>) -> Result<E>,
{
    Python::attach(|py| {
        let bound = env.bind(py);
        let result = check_gymnasium_version(py).and_then(|()| build_env(cfg, bound));
        lifecycle::close_on_build_error(bound, result)
    })
}

/// Guards the shared construction path of all four Python adapters
/// (`PythonEnv`/`PythonDiscreteActionEnv`/`PythonMultiDiscreteActionEnv`/
/// `PythonMultiBinaryActionEnv`, via [`make_env`] and [`from_py_env`]) against
/// a `gymnasium` install that has drifted from the one `gymnasium_sys` was
/// generated against. A major-version drift fails fast with a clear error
/// instead of an opaque `AttributeError` deep inside the generated bindings;
/// a minor/patch drift is tolerated since Gymnasium keeps that surface
/// backward compatible.
pub(crate) fn check_gymnasium_version(py: Python<'_>) -> Result<()> {
    let installed_version: String = py.import("gymnasium")?.getattr("__version__")?.extract()?;
    let pinned_version = gymnasium_sys::GYMNASIUM_PACKAGE_VERSION;

    if gymnasium_major_version_mismatch(&installed_version, pinned_version) {
        let message = format!(
            "installed Python Gymnasium package version '{installed_version}' has a different \
             major version than the '{pinned_version}' the gymnasium_sys bindings were \
             generated against; install a matching `gymnasium` release or regenerate \
gymnasium_sys (see crates/gymnasium_sys/README.md)"
        );
        tracing::warn!(
            "Python Gymnasium major version is incompatible with generated bindings: {message}"
        );
        return Err(GymnasiumError::VersionMismatchError(message));
    }

    tracing::debug!(
        "validated installed Python Gymnasium package version '{installed_version}' against \
         generated bindings version '{pinned_version}'"
    );

    Ok(())
}

pub(crate) fn gymnasium_major_version_mismatch(installed: &str, pinned: &str) -> bool {
    leading_version_component(installed) != leading_version_component(pinned)
}

fn leading_version_component(version: &str) -> &str {
    version.split('.').next().unwrap_or(version)
}
