//! Private error-conversion owner (see the seam map in [`super`]):
//! `GymnasiumError` to Python exception mapping — the per-variant exception
//! classes and the structured operation-error unwrapping that preserves the
//! source error's Python class.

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
        _ => PythonExceptionKind::Runtime,
    }
}

#[cfg(feature = "envs")]
fn structured_gymnasium_error_to_py(error: &GymnasiumError, source: &GymnasiumError) -> PyErr {
    let message = error.to_string();
    match python_exception_kind(source) {
        PythonExceptionKind::Type => PyTypeError::new_err(message),
        PythonExceptionKind::Value => PyValueError::new_err(message),
        PythonExceptionKind::Import => PyImportError::new_err(message),
        PythonExceptionKind::Runtime => PyRuntimeError::new_err(message),
    }
}

#[cfg(feature = "envs")]
pub(crate) fn gymnasium_error_to_py(err: GymnasiumError) -> PyErr {
    match err {
        GymnasiumError::TypeError(message) => PyTypeError::new_err(message),
        GymnasiumError::ValueError(message)
        | GymnasiumError::SpaceError(message)
        | GymnasiumError::InvalidConfigError(message)
        | GymnasiumError::RegistrationError(message) => PyValueError::new_err(message),
        error @ GymnasiumError::UnsupportedResetOptions { .. } => {
            PyValueError::new_err(error.to_string())
        }
        error @ GymnasiumError::UnsupportedPythonSpace { .. } => {
            PyValueError::new_err(error.to_string())
        }
        error @ GymnasiumError::UnsupportedEnvironmentCapability { .. } => {
            PyValueError::new_err(error.to_string())
        }
        ref error @ GymnasiumError::VectorWorkerError { ref source, .. }
        | ref error @ GymnasiumError::VectorOperationError { ref source, .. }
        | ref error @ GymnasiumError::EnvironmentOperationError { ref source, .. } => {
            structured_gymnasium_error_to_py(error, source)
        }
        GymnasiumError::DependencyError(message) => PyImportError::new_err(message),
        GymnasiumError::EnvLifecycleError(message)
        | GymnasiumError::EnvCheckError(message)
        | GymnasiumError::VersionMismatchError(message) => PyRuntimeError::new_err(message),
        GymnasiumError::IoError(err) => PyRuntimeError::new_err(err.to_string()),
        #[cfg(feature = "python")]
        GymnasiumError::PyError(err) => err,
        #[cfg(feature = "ndarray")]
        GymnasiumError::NdarrayShapeError(err) => PyValueError::new_err(err.to_string()),
        error => PyRuntimeError::new_err(error.to_string()),
    }
}

#[cfg(all(test, feature = "envs"))]
mod tests {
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
                space_kind: gymnasium::PythonSpaceKind::Discrete,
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
                operation: gymnasium::EnvironmentOperation::Step,
                disposition: gymnasium::MutationDisposition::ProviderUnknown,
                source: Box::new(GymnasiumError::ValueError("invalid action".to_owned())),
            });
            assert!(scalar.is_instance_of::<PyValueError>(py));
            assert!(scalar.to_string().contains("provider state unknown"));

            let vector = gymnasium_error_to_py(GymnasiumError::VectorOperationError {
                operation: gymnasium::VectorOperation::Reset,
                failed_worker: None,
                committed_workers: Vec::new(),
                disposition: gymnasium::MutationDisposition::Unchanged,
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
