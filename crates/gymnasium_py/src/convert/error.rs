//! `GymnasiumError` to Python exceptions: per-variant classes, and structured
//! operation errors unwrapped to preserve the source error's Python class.

use gymnasium::GymnasiumError;
use pyo3::exceptions::{PyImportError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

#[cfg(feature = "envs")]
#[derive(Clone, Copy)]
enum PythonExceptionKind {
    Type,
    Value,
    Import,
    Runtime,
}

#[cfg(feature = "envs")]
fn python_exception_kind(error: &GymnasiumError) -> PythonExceptionKind {
    match error {
        GymnasiumError::TypeError(_) => PythonExceptionKind::Type,
        GymnasiumError::ValueError(_)
        | GymnasiumError::SpaceError(_)
        | GymnasiumError::InvalidConfigError(_)
        | GymnasiumError::RegistrationError(_)
        | GymnasiumError::UnsupportedResetOptions { .. }
        | GymnasiumError::UnsupportedPythonSpace { .. }
        | GymnasiumError::UnsupportedEnvironmentCapability { .. } => PythonExceptionKind::Value,
        GymnasiumError::VectorWorkerError { source, .. }
        | GymnasiumError::VectorOperationError { source, .. }
        | GymnasiumError::EnvironmentOperationError { source, .. } => python_exception_kind(source),
        GymnasiumError::DependencyError(_) => PythonExceptionKind::Import,
        #[cfg(feature = "ndarray")]
        GymnasiumError::NdarrayShapeError(_) => PythonExceptionKind::Value,
        GymnasiumError::AlreadyPendingCall(_)
        | GymnasiumError::NoAsyncCall(_)
        | GymnasiumError::AsyncTimeout(_)
        | GymnasiumError::IoError(_)
        | GymnasiumError::EnvLifecycleError(_)
        | GymnasiumError::EnvCheckError(_)
        | GymnasiumError::PrimaryAndCleanupError { .. }
        | GymnasiumError::RegistryLockPoisoned { .. }
        | GymnasiumError::VersionMismatchError(_) => PythonExceptionKind::Runtime,
        #[cfg(feature = "python")]
        GymnasiumError::PyError(_) => PythonExceptionKind::Runtime,
        _ => PythonExceptionKind::Runtime,
    }
}

#[cfg(feature = "envs")]
impl PythonExceptionKind {
    fn new_err(self, message: String) -> PyErr {
        match self {
            Self::Type => PyTypeError::new_err(message),
            Self::Value => PyValueError::new_err(message),
            Self::Import => PyImportError::new_err(message),
            Self::Runtime => PyRuntimeError::new_err(message),
        }
    }
}

/// Raise `err` as the Python class [`python_exception_kind`] selects.
///
/// Plain-message variants carry their bare message; every other variant,
/// including structured operation errors (classed by their source), carries
/// its full display text. A wrapped Python exception is returned unchanged.
#[cfg(feature = "envs")]
pub(crate) fn gymnasium_error_to_py(err: GymnasiumError) -> PyErr {
    let special = match &err {
        GymnasiumError::AlreadyPendingCall(call) => {
            Some(("gymnasium.error", "AlreadyPendingCallError", Some(*call)))
        }
        GymnasiumError::NoAsyncCall(call) => {
            Some(("gymnasium.error", "NoAsyncCallError", Some(*call)))
        }
        GymnasiumError::AsyncTimeout(_) => Some(("multiprocessing", "TimeoutError", None)),
        _ => None,
    };
    if let Some((module, class, call)) = special {
        return Python::attach(|py| {
            let result = (|| {
                let class = py.import(module)?.getattr(class)?;
                let value = match call {
                    Some(call) => class.call1((err.to_string(), call))?,
                    None => class.call1((err.to_string(),))?,
                };
                Ok::<_, PyErr>(PyErr::from_value(value))
            })();
            result.unwrap_or_else(|error| error)
        });
    }
    let kind = python_exception_kind(&err);
    let message = match err {
        GymnasiumError::TypeError(message)
        | GymnasiumError::ValueError(message)
        | GymnasiumError::SpaceError(message)
        | GymnasiumError::InvalidConfigError(message)
        | GymnasiumError::RegistrationError(message)
        | GymnasiumError::DependencyError(message)
        | GymnasiumError::EnvLifecycleError(message)
        | GymnasiumError::EnvCheckError(message)
        | GymnasiumError::VersionMismatchError(message) => message,
        #[cfg(feature = "python")]
        GymnasiumError::PyError(err) => return err,
        error @ (GymnasiumError::AlreadyPendingCall(_)
        | GymnasiumError::NoAsyncCall(_)
        | GymnasiumError::AsyncTimeout(_)
        | GymnasiumError::IoError(_)
        | GymnasiumError::UnsupportedResetOptions { .. }
        | GymnasiumError::UnsupportedPythonSpace { .. }
        | GymnasiumError::UnsupportedEnvironmentCapability { .. }
        | GymnasiumError::VectorWorkerError { .. }
        | GymnasiumError::VectorOperationError { .. }
        | GymnasiumError::EnvironmentOperationError { .. }
        | GymnasiumError::PrimaryAndCleanupError { .. }
        | GymnasiumError::RegistryLockPoisoned { .. }) => error.to_string(),
        #[cfg(feature = "ndarray")]
        error @ GymnasiumError::NdarrayShapeError(_) => error.to_string(),
        error => error.to_string(),
    };
    kind.new_err(message)
}

#[cfg(all(test, feature = "envs"))]
mod tests {
    use std::io;

    use gymnasium::{EnvironmentOperation, MutationDisposition, PythonSpaceKind, VectorOperation};

    use super::*;

    #[test]
    fn version_mismatch_maps_to_python_runtime_error() {
        Python::initialize();
        Python::attach(|py| {
            let error = gymnasium_error_to_py(GymnasiumError::VersionMismatchError(
                "generated bindings are stale".to_owned(),
            ));
            assert!(error.is_instance_of::<PyRuntimeError>(py));
            assert!(error.to_string().contains("generated bindings are stale"));
        });
    }

    #[test]
    fn async_timeout_uses_multiprocessing_timeout_error() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            let expected = py.import("multiprocessing")?.getattr("TimeoutError")?;
            let error = gymnasium_error_to_py(GymnasiumError::AsyncTimeout("step"));
            assert!(error.value(py).get_type().is(&expected));
            Ok(())
        })
    }

    #[test]
    fn plain_and_io_errors_keep_their_class_and_bare_message() {
        Python::initialize();
        Python::attach(|py| {
            let error = gymnasium_error_to_py(GymnasiumError::TypeError("bad".to_owned()));
            assert!(error.is_instance_of::<PyTypeError>(py));
            assert_eq!(error.value(py).to_string(), "bad");

            let io = io::Error::other("disk gone");
            let error = gymnasium_error_to_py(GymnasiumError::IoError(io));
            assert!(error.is_instance_of::<PyRuntimeError>(py));
            assert_eq!(error.value(py).to_string(), "disk gone");
        });
    }

    #[test]
    fn unsupported_reset_options_map_to_python_value_error() {
        Python::initialize();
        Python::attach(|py| {
            let error = gymnasium_error_to_py(GymnasiumError::UnsupportedResetOptions {
                seed_requested: true,
                info_keys: vec!["difficulty".to_owned()],
            });
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("difficulty"));
        });
    }

    #[test]
    fn unsupported_python_space_maps_to_python_value_error() {
        Python::initialize();
        Python::attach(|py| {
            let error = gymnasium_error_to_py(GymnasiumError::UnsupportedPythonSpace {
                space_label: "action_space".to_owned(),
                space_kind: PythonSpaceKind::Discrete,
                adapter: "PythonEnv<T>",
            });
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("Discrete Python spaces"));
        });
    }

    #[test]
    fn structured_capability_and_worker_validation_map_to_python_value_errors() {
        Python::initialize();
        Python::attach(|py| {
            let capability =
                gymnasium_error_to_py(GymnasiumError::UnsupportedEnvironmentCapability {
                    environment_id: "rs/classic_control/pendulum".to_owned(),
                    capability: "discrete-action trajectory recording",
                });
            assert!(capability.is_instance_of::<PyValueError>(py));
            assert!(capability.to_string().contains("pendulum"));

            let worker = gymnasium_error_to_py(GymnasiumError::VectorWorkerError {
                operation: "reset option validation",
                worker_index: 1,
                source: Box::new(GymnasiumError::ValueError(
                    "inactive worker options".to_owned(),
                )),
            });
            assert!(worker.is_instance_of::<PyValueError>(py));
            assert!(worker.to_string().contains("Vector worker 1"));
        });
    }

    #[test]
    fn operation_state_wrappers_preserve_python_input_error_classes() {
        Python::initialize();
        Python::attach(|py| {
            let scalar = gymnasium_error_to_py(GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::ProviderUnknown,
                source: Box::new(GymnasiumError::ValueError("invalid action".to_owned())),
            });
            assert!(scalar.is_instance_of::<PyValueError>(py));
            assert!(scalar.to_string().contains("provider state unknown"));

            let vector = gymnasium_error_to_py(GymnasiumError::VectorOperationError {
                operation: VectorOperation::Reset,
                failed_worker: None,
                committed_workers: Vec::new(),
                disposition: MutationDisposition::Unchanged,
                source: Box::new(GymnasiumError::VectorWorkerError {
                    operation: "reset option validation",
                    worker_index: 1,
                    source: Box::new(GymnasiumError::ValueError(
                        "inactive worker options".to_owned(),
                    )),
                }),
            });
            assert!(vector.is_instance_of::<PyValueError>(py));
            assert!(vector.to_string().contains("Vector worker 1"));
        });
    }
}
