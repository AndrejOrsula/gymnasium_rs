//! Shared provider-protocol layer of the Python backend: constructing,
//! version-gating, closing, and rendering a Python Gymnasium environment, and
//! converting its reset/step transitions into typed Rust values.
//!
//! # Private seam map
//!
//! The reset/step/info conversion each have ONE private owner:
//!
//! - `reset` — the reset call protocol: kwargs assembly (seed/options), the
//!   2-tuple output-shape rule, and reset-info extraction.
//! - `step` — the step output protocol: the 5-tuple output-shape rule and
//!   reward/terminated/truncated/info metadata extraction.
//! - `info` — info-dict conversion in both directions: Rust
//!   [`InfoValue`](crate::InfoValue) trees to Python dictionaries and
//!   provider info-dict extraction shared by the reset and step owners.
//!
//! This module keeps the session-level concerns every adapter shares:
//! construction ([`make_env`]/[`from_py_env`]) with its major-version gate,
//! build-failure cleanup, close, render dispatch, render-fps metadata, and
//! action validation.

use crate::{
    DType, EnvironmentOperation, GymnasiumError, MutationDisposition, RenderMode, RenderOutput,
    Result, Space, backend::TensorLike,
};
use pyo3::{
    Bound, Py, PyAny, Python,
    types::{IntoPyDict, PyAnyMethods},
};

mod info;
mod reset;
mod step;

pub(crate) use reset::{call_reset, extract_reset_info};
pub(crate) use step::{expect_step_output, extract_step_metadata};

fn operation_error(
    operation: EnvironmentOperation,
    disposition: MutationDisposition,
    source: GymnasiumError,
) -> GymnasiumError {
    GymnasiumError::EnvironmentOperationError {
        operation,
        disposition,
        source: Box::new(source),
    }
}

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
    if *render_mode == RenderMode::None {
        Ok(gymnasium_sys::registration::make(
            py, env_id, None, None, None,
        )?)
    } else {
        let kwargs = [("render_mode", render_mode.to_string_py())].into_py_dict(py)?;
        Ok(gymnasium_sys::registration::make(
            py,
            env_id,
            None,
            None,
            Some(kwargs),
        )?)
    }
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
        close_on_build_error(bound, result)
    })
}

/// Close a Python provider that was constructed or supplied successfully but could not be bound
/// to a typed adapter. This is the fallback path's ownership boundary: a failed close is attempted
/// once and preserved alongside the adapter-construction failure.
pub(crate) fn close_on_build_error<T>(env: &Bound<'_, PyAny>, result: Result<T>) -> Result<T> {
    let Err(primary) = result else {
        return result;
    };

    match env.call_method0("close") {
        Ok(_) => Err(primary),
        Err(cleanup) => Err(GymnasiumError::PrimaryAndCleanupError {
            primary: Box::new(primary),
            cleanup: Box::new(operation_error(
                EnvironmentOperation::Close,
                MutationDisposition::ProviderUnknown,
                cleanup.into(),
            )),
        }),
    }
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

pub(crate) fn close_env(env: &Py<PyAny>) -> Result<()> {
    tracing::debug!("closing Python Gymnasium environment");
    Python::attach(|py| {
        let env = env.bind(py);
        let _ = env
            .call_method0("close")
            .map_err(GymnasiumError::from)
            .map_err(|err| {
                operation_error(
                    EnvironmentOperation::Close,
                    MutationDisposition::ProviderUnknown,
                    err,
                )
            })?;
        Ok(())
    })
}

/// Read `env.metadata["render_fps"]`, mirroring Python Gymnasium's own render-pacing knob
/// instead of reinventing one. `None` if the env exposes no `metadata` attribute, no
/// `render_fps` key, or a value that doesn't extract as a non-negative integer.
pub(crate) fn python_render_fps(env: &Py<PyAny>) -> Option<u32> {
    Python::attach(|py| {
        let env = env.bind(py);
        let metadata = env.getattr("metadata").ok()?;
        let fps = metadata.get_item("render_fps").ok()?;
        fps.extract::<u32>().ok()
    })
}

pub(crate) fn render_env_output<F>(
    env: &Py<PyAny>,
    render_mode: &RenderMode,
    image_output: F,
) -> Result<RenderOutput>
where
    F: for<'py> FnOnce(Bound<'py, PyAny>) -> Result<RenderOutput>,
{
    match render_mode {
        RenderMode::Image => Python::attach(|py| {
            let env = env.bind(py);
            let render_output = env
                .call_method0("render")
                .map_err(GymnasiumError::from)
                .map_err(|err| {
                    operation_error(
                        EnvironmentOperation::Render,
                        MutationDisposition::ProviderUnknown,
                        err,
                    )
                })?;
            image_output(render_output).map_err(|err| {
                operation_error(
                    EnvironmentOperation::Render,
                    MutationDisposition::ProviderUnknown,
                    err,
                )
            })
        }),
        RenderMode::Text => Python::attach(|py| {
            let env = env.bind(py);
            let render_output = env
                .call_method0("render")
                .map_err(GymnasiumError::from)
                .map_err(|err| {
                    operation_error(
                        EnvironmentOperation::Render,
                        MutationDisposition::ProviderUnknown,
                        err,
                    )
                })?;
            let render_output: String = render_output
                .extract()
                .map_err(GymnasiumError::from)
                .map_err(|err| {
                    operation_error(
                        EnvironmentOperation::Render,
                        MutationDisposition::ProviderUnknown,
                        err,
                    )
                })?;

            Ok(RenderOutput::text(render_output))
        }),
        RenderMode::Scene => Python::attach(|py| {
            let env = env.bind(py);
            let render_output = env
                .call_method0("render")
                .map_err(GymnasiumError::from)
                .map_err(|err| {
                    operation_error(
                        EnvironmentOperation::Render,
                        MutationDisposition::ProviderUnknown,
                        err,
                    )
                })?;
            Ok(RenderOutput::opaque(render_output.unbind()))
        }),
        // A custom mode (for example Gymnasium's `rgb_array_list`) returns whatever the
        // provider produced; only human rendering discards it.
        RenderMode::Other(_) => Python::attach(|py| {
            let env = env.bind(py);
            let render_output = env
                .call_method0("render")
                .map_err(GymnasiumError::from)
                .map_err(|err| {
                    operation_error(
                        EnvironmentOperation::Render,
                        MutationDisposition::ProviderUnknown,
                        err,
                    )
                })?;
            Ok(RenderOutput::opaque(render_output.unbind()))
        }),
        RenderMode::Human => Python::attach(|py| {
            let env = env.bind(py);
            let _render_output = env
                .call_method0("render")
                .map_err(GymnasiumError::from)
                .map_err(|err| {
                    operation_error(
                        EnvironmentOperation::Render,
                        MutationDisposition::ProviderUnknown,
                        err,
                    )
                })?;

            Ok(RenderOutput::None)
        }),
        RenderMode::None => Ok(RenderOutput::None),
    }
}

pub(crate) fn validate_python_action<A, T, S>(
    action_space: &S,
    action: &T,
    adapter_name: &str,
) -> Result<()>
where
    A: DType,
    T: TensorLike<A>,
    S: Space<A, T>,
{
    let action_check = action_space.check(action);
    if let Some(issue) = action_check.issue() {
        return Err(GymnasiumError::ValueError(format!(
            "Action rejected by {adapter_name} action space: {issue}"
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_versions_do_not_mismatch() {
        assert!(!gymnasium_major_version_mismatch("1.3.0", "1.3.0"));
    }

    #[test]
    fn minor_and_patch_drift_are_not_a_major_mismatch() {
        assert!(!gymnasium_major_version_mismatch("1.4.2", "1.3.0"));
        assert!(!gymnasium_major_version_mismatch("1.3.0", "1.4.2"));
    }

    #[test]
    fn major_drift_is_a_mismatch_in_either_direction() {
        assert!(gymnasium_major_version_mismatch("2.0.0", "1.3.0"));
        assert!(gymnasium_major_version_mismatch("0.29.1", "1.3.0"));
    }

    #[test]
    fn malformed_versions_compare_as_whole_strings() {
        assert!(!gymnasium_major_version_mismatch("dev", "dev"));
        assert!(gymnasium_major_version_mismatch("dev", "1.3.0"));
    }
}
