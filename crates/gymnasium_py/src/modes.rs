//! Private mode-and-metadata presentation owner: parsing Python render-mode
//! and vector auto-reset-mode strings into their Rust enums, formatting
//! render modes back into Python strings, and assembling the Python
//! `metadata` dict from an [`EnvSpec`]. Lives beside the extension classes in
//! the crate root (not under `convert`) because both extension classes
//! present modes and metadata in every build, with and without the `envs`
//! feature that gates `convert`.

#[cfg(feature = "envs")]
use gymnasium::VectorAutoResetMode;
use gymnasium::{EnvSpec, RenderMode};
#[cfg(feature = "envs")]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
#[cfg(feature = "envs")]
pub(crate) fn parse_render_mode(render_mode: Option<&str>) -> PyResult<RenderMode> {
    use std::str::FromStr;

    render_mode
        .map_or(Ok(RenderMode::None), RenderMode::from_str)
        .map_err(|()| PyValueError::new_err("Invalid render mode"))
}

#[cfg(feature = "envs")]
pub(crate) fn parse_auto_reset_mode(mode: &str) -> PyResult<VectorAutoResetMode> {
    match mode {
        "next_step" | "next-step" | "NextStep" | "NEXT_STEP" => Ok(VectorAutoResetMode::NextStep),
        "same_step" | "same-step" | "SameStep" | "SAME_STEP" => Ok(VectorAutoResetMode::SameStep),
        "disabled" | "Disabled" | "DISABLED" => Ok(VectorAutoResetMode::Disabled),
        other => Err(PyValueError::new_err(format!(
            "Invalid vector auto_reset_mode '{other}'; expected next_step, same_step, or disabled"
        ))),
    }
}

pub(crate) fn render_mode_to_python(render_mode: &RenderMode) -> Option<&str> {
    match render_mode {
        RenderMode::None => None,
        RenderMode::Human => Some("human"),
        RenderMode::Image => Some("rgb_array"),
        RenderMode::Text => Some("ansi"),
        RenderMode::Scene => Some("scene"),
        RenderMode::Other(mode) => Some(mode),
    }
}

/// `render_fps` is the environment's natural cadence, published as Gymnasium's
/// `metadata["render_fps"]` when the environment declares one.
pub(crate) fn metadata_to_py(
    py: Python<'_>,
    spec: &EnvSpec,
    render_fps: Option<u32>,
) -> PyResult<Py<PyAny>> {
    let metadata = PyDict::new(py);
    let render_modes = spec
        .render_modes()
        .iter()
        .filter_map(render_mode_to_python)
        .collect::<Vec<_>>();
    metadata.set_item("render_modes", render_modes)?;
    if let Some(render_fps) = render_fps {
        metadata.set_item("render_fps", render_fps)?;
    }
    metadata.set_item("gymnasium_rs_id", spec.id())?;
    let options = PyDict::new(py);
    for (name, value) in spec.options() {
        options.set_item(name, value)?;
    }
    metadata.set_item("gymnasium_rs_options", options)?;
    metadata.set_item("entry_point", spec.entry_point())?;
    if let Some(provider) = spec.provider() {
        metadata.set_item("provider", provider)?;
    }
    Ok(metadata.into_any().unbind())
}
