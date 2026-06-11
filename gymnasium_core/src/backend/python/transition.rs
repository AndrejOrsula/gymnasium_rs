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
    Python::attach(|py| build_env(cfg, env.bind(py)))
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

pub(crate) fn render_env_output<F>(
    env: &Py<PyAny>,
    render_mode: &RenderMode,
    image_output: F,
) -> Result<Box<dyn RenderOutput>>
where
    F: for<'py> FnOnce(Bound<'py, PyAny>) -> Result<Box<dyn RenderOutput>>,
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

            Ok(Box::new(render_output) as Box<dyn RenderOutput>)
        }),
        RenderMode::Human | RenderMode::Other(_) => Python::attach(|py| {
            let env = env.bind(py);
            let _render_output = env.call_method0("render")?;

            Ok(Box::new(()) as Box<dyn RenderOutput>)
        }),
        RenderMode::None => Ok(Box::new(())),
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
