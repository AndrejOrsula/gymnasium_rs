use thiserror::Error;

/// Error type for `gymnasium` operations.
#[derive(Error, Debug)]
pub enum GymnasiumError {
    #[error(transparent)]
    IoError(#[from] std::io::Error),

    #[cfg(feature = "python")]
    #[error(transparent)]
    PyError(#[from] pyo3::PyErr),

    #[cfg(feature = "ndarray")]
    #[error(transparent)]
    NdarrayShapeError(#[from] ndarray::ShapeError),

    #[error("Dependency error: {0}")]
    DependencyError(String),
    #[error("Invalid space: {0}")]
    SpaceError(String),
    #[error("Type error: {0}")]
    TypeError(String),
    #[error("Value error: {0}")]
    ValueError(String),
    #[error("Environment lifecycle error: {0}")]
    EnvLifecycleError(String),
    #[error("Environment check failed: {0}")]
    EnvCheckError(String),
    #[error("Invalid environment configuration: {0}")]
    InvalidConfigError(String),
    #[error("Failed to register environment: {0}")]
    RegistrationError(String),
    #[error("Gymnasium package version mismatch: {0}")]
    VersionMismatchError(String),
}
