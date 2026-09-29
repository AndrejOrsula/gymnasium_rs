//! Private step-conversion owner of the Python backend (see the seam map in
//! [`super`]): the step output protocol shared by every adapter — the 5-tuple
//! output-shape rule and reward/terminated/truncated/info metadata extraction.

use crate::{GymnasiumError, Result};
use pyo3::{
    Bound, Py, PyAny,
    types::{PyAnyMethods, PyDict, PyTuple},
};

use super::info::extract_info;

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

pub(crate) fn extract_step_metadata(
    output: &Bound<'_, PyTuple>,
) -> Result<(f32, bool, bool, Py<PyDict>)> {
    let reward = output.get_item(1)?.extract()?;
    let terminated = output.get_item(2)?.extract()?;
    let truncated = output.get_item(3)?.extract()?;
    let info = extract_info(output, 4, "step")?;

    Ok((reward, terminated, truncated, info))
}
