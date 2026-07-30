use crate::{backend::TensorLike, DType, GymnasiumError, RenderMode, RenderOutput, Result, Space};
use pyo3::{
    types::{IntoPyDict, PyAnyMethods, PyDict, PyTuple},
    Bound, Py, PyAny, Python,
};

pub(crate) fn make_env<'py>(
    py: Python<'py>,
    env_id: &str,
    render_mode: &RenderMode,
) -> Result<Bound<'py, PyAny>> {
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

pub(crate) fn from_py_env<C, E, F>(cfg: C, env: Py<PyAny>, build_env: F) -> Result<E>
where
    F: for<'py> FnOnce(C, &'py Bound<'py, PyAny>) -> Result<E>,
{
    Python::attach(|py| {
        check_gymnasium_version(py)?;
        build_env(cfg, env.bind(py))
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
        return Err(GymnasiumError::VersionMismatchError(format!(
            "installed Python Gymnasium package version '{installed_version}' has a different \
             major version than the '{pinned_version}' the gymnasium_sys bindings were \
             generated against; install a matching `gymnasium` release or regenerate \
             gymnasium_sys (see gymnasium_sys/generated/README.md)"
        )));
    }

    Ok(())
}

pub(crate) fn gymnasium_major_version_mismatch(installed: &str, pinned: &str) -> bool {
    leading_version_component(installed) != leading_version_component(pinned)
}

fn leading_version_component(version: &str) -> &str {
    version.split('.').next().unwrap_or(version)
}

pub(crate) fn call_reset<'py>(
    env: &Bound<'py, PyAny>,
    seed: Option<u64>,
) -> Result<Bound<'py, PyTuple>> {
    let output = if let Some(seed) = seed {
        let py = env.py();
        let kwargs = [("seed", seed)].into_py_dict(py)?;
        env.call_method("reset", (), Some(&kwargs))
    } else {
        env.call_method0("reset")
    }?;

    expect_reset_output(output)
}

pub(crate) fn close_env(env: &Py<PyAny>) -> Result<()> {
    Python::attach(|py| {
        let env = env.bind(py);
        let _ = env.call_method0("close")?;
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
            let render_output = env.call_method0("render")?;
            image_output(render_output)
        }),
        RenderMode::Text => Python::attach(|py| {
            let env = env.bind(py);
            let render_output = env.call_method0("render")?;
            let render_output: String = render_output.extract()?;

            Ok(RenderOutput::text(render_output))
        }),
        RenderMode::Scene => Python::attach(|py| {
            let env = env.bind(py);
            let render_output = env.call_method0("render")?;
            Ok(RenderOutput::opaque(render_output.unbind()))
        }),
        RenderMode::Human | RenderMode::Other(_) => Python::attach(|py| {
            let env = env.bind(py);
            let _render_output = env.call_method0("render")?;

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

pub(crate) fn expect_step_output(output: Bound<'_, PyAny>) -> Result<Bound<'_, PyTuple>> {
    let output = output.cast_into::<PyTuple>().map_err(|err| {
        GymnasiumError::TypeError(format!(
            "Python Gymnasium env.step did not return a tuple: {err}"
        ))
    })?;

    let output_len = output.len()?;
    if output_len != 5 {
        return Err(GymnasiumError::ValueError(format!(
            "Python Gymnasium env.step must return 5 values, got {}",
            output_len
        )));
    }

    Ok(output)
}

pub(crate) fn expect_reset_output(output: Bound<'_, PyAny>) -> Result<Bound<'_, PyTuple>> {
    let output = output.cast_into::<PyTuple>().map_err(|err| {
        GymnasiumError::TypeError(format!(
            "Python Gymnasium env.reset did not return a tuple: {err}"
        ))
    })?;

    let output_len = output.len()?;
    if output_len != 2 {
        return Err(GymnasiumError::ValueError(format!(
            "Python Gymnasium env.reset must return 2 values, got {}",
            output_len
        )));
    }

    Ok(output)
}

pub(crate) fn extract_step_metadata(
    output: &Bound<'_, PyTuple>,
) -> Result<(f32, bool, bool, Py<PyDict>)> {
    let reward = output.get_item(1)?.extract()?;
    let terminated = output.get_item(2)?.extract()?;
    let truncated = output.get_item(3)?.extract()?;
    let info = extract_info(output, 4, "step")?;

    Ok((reward, terminated, truncated, info))
}

pub(crate) fn extract_reset_info(output: &Bound<'_, PyTuple>) -> Result<Py<PyDict>> {
    extract_info(output, 1, "reset")
}

fn extract_info(output: &Bound<'_, PyTuple>, index: usize, method: &str) -> Result<Py<PyDict>> {
    let info: Bound<PyDict> = output.get_item(index)?.cast_into().map_err(|err| {
        GymnasiumError::TypeError(format!(
            "Python Gymnasium {method} info is not a dict: {err}"
        ))
    })?;

    Ok(info.unbind())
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
