//! Cleanup and close operations for Python Gymnasium providers.

use crate::{EnvironmentOperation, GymnasiumError, MutationDisposition, Result};
use pyo3::types::PyAnyMethods;
use pyo3::{Bound, Py, PyAny, Python};

use crate::utils::error;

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
            cleanup: Box::new(error::environment_operation_error(
                EnvironmentOperation::Close,
                MutationDisposition::ProviderUnknown,
                cleanup.into(),
            )),
        }),
    }
}

pub(crate) fn close_env(env: &Py<PyAny>) -> Result<()> {
    tracing::debug!("closing Python Gymnasium environment");
    Python::attach(|py| {
        let env = env.bind(py);
        let _ = env
            .call_method0("close")
            .map_err(GymnasiumError::from)
            .map_err(|err| {
                error::environment_operation_error(
                    EnvironmentOperation::Close,
                    MutationDisposition::ProviderUnknown,
                    err,
                )
            })?;
        Ok(())
    })
}
