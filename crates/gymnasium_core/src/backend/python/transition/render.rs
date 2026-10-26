//! Render metadata and dispatch for Python Gymnasium providers.

use crate::{
    EnvironmentOperation, GymnasiumError, MutationDisposition, RenderMode, RenderOutput, Result,
};
use pyo3::types::PyAnyMethods;
use pyo3::{Bound, Py, PyAny, Python};

use crate::utils::error;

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
    if *render_mode == RenderMode::None {
        return Ok(RenderOutput::None);
    }

    Python::attach(|py| {
        let env = env.bind(py);
        let render_output = env
            .call_method0("render")
            .map_err(GymnasiumError::from)
            .map_err(|err| {
                error::environment_operation_error(
                    EnvironmentOperation::Render,
                    MutationDisposition::ProviderUnknown,
                    err,
                )
            })?;

        match render_mode {
            RenderMode::Image => image_output(render_output).map_err(|err| {
                error::environment_operation_error(
                    EnvironmentOperation::Render,
                    MutationDisposition::ProviderUnknown,
                    err,
                )
            }),
            RenderMode::Text => {
                let render_output: String = render_output
                    .extract()
                    .map_err(GymnasiumError::from)
                    .map_err(|err| {
                    error::environment_operation_error(
                        EnvironmentOperation::Render,
                        MutationDisposition::ProviderUnknown,
                        err,
                    )
                })?;

                Ok(RenderOutput::text(render_output))
            }
            // A custom mode (for example Gymnasium's `rgb_array_list`) returns whatever the
            // provider produced; only human rendering discards it.
            RenderMode::Scene | RenderMode::Other(_) => {
                Ok(RenderOutput::opaque(render_output.unbind()))
            }
            RenderMode::Human => {
                let _render_output = render_output;
                Ok(RenderOutput::None)
            }
            RenderMode::None => Ok(RenderOutput::None),
        }
    })
}
