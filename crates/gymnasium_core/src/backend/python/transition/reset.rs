//! Private reset-conversion owner of the Python backend (see the seam map in
//! [`super`]): the reset call protocol shared by every adapter — seed/options
//! kwargs assembly, the 2-tuple output-shape rule, and reset-info extraction.

use crate::{EnvironmentOperation, GymnasiumError, InfoValue, MutationDisposition, Result};
use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods, PyTuple};
use pyo3::{Bound, Py, PyAny};
use std::collections::BTreeMap;

use super::info;
use crate::utils::error;

pub(crate) fn call_reset<'py>(
    env: &Bound<'py, PyAny>,
    seed: Option<u64>,
    info: Option<&BTreeMap<String, InfoValue>>,
) -> Result<Bound<'py, PyTuple>> {
    tracing::trace!(
        seeded = seed.is_some(),
        options = info.is_some(),
        "calling Python Gymnasium reset"
    );

    // Convert the complete Rust-side options tree before calling the provider. This keeps
    // conversion failures out of the provider call and gives every adapter the same kwargs.
    let options = info
        .map(|info| info::reset_info_to_py(env.py(), info))
        .transpose()
        .map_err(|err| {
            error::environment_operation_error(
                EnvironmentOperation::Reset,
                MutationDisposition::Unchanged,
                err,
            )
        })?;
    let output = if seed.is_none() && options.is_none() {
        env.call_method0("reset")
    } else {
        let py = env.py();
        let kwargs = PyDict::new(py);
        if let Some(seed) = seed {
            kwargs
                .set_item("seed", seed)
                .map_err(GymnasiumError::from)
                .map_err(|err| {
                    error::environment_operation_error(
                        EnvironmentOperation::Reset,
                        MutationDisposition::Unchanged,
                        err,
                    )
                })?;
        }
        if let Some(options) = options {
            kwargs
                .set_item("options", options)
                .map_err(GymnasiumError::from)
                .map_err(|err| {
                    error::environment_operation_error(
                        EnvironmentOperation::Reset,
                        MutationDisposition::Unchanged,
                        err,
                    )
                })?;
        }
        env.call_method("reset", (), Some(&kwargs))
    }
    .map_err(GymnasiumError::from)
    .map_err(|err| {
        error::environment_operation_error(
            EnvironmentOperation::Reset,
            MutationDisposition::ProviderUnknown,
            err,
        )
    })?;

    expect_reset_output(output).map_err(|err| {
        error::environment_operation_error(
            EnvironmentOperation::Reset,
            MutationDisposition::ProviderUnknown,
            err,
        )
    })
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
            "Python Gymnasium env.reset must return 2 values, got {output_len}"
        )));
    }

    Ok(output)
}

pub(crate) fn extract_reset_info(output: &Bound<'_, PyTuple>) -> Result<Py<PyDict>> {
    info::extract_info(output, 1, "reset")
}
