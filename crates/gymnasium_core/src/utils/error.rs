use thiserror::Error;

/// Python Gymnasium space families recognized by the Rust adapters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum PythonSpaceKind {
    Box,
    Discrete,
    MultiBinary,
    MultiDiscrete,
}

impl PythonSpaceKind {
    /// Return Gymnasium's canonical class name for this space family.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Box => "Box",
            Self::Discrete => "Discrete",
            Self::MultiBinary => "MultiBinary",
            Self::MultiDiscrete => "MultiDiscrete",
        }
    }
}

impl std::fmt::Display for PythonSpaceKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Error type for `gymnasium` operations.
#[derive(Error, Debug)]
#[non_exhaustive]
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
    #[error(
        "Environment does not support reset options (seed requested: {seed_requested}, info keys: {info_keys:?})"
    )]
    UnsupportedResetOptions {
        seed_requested: bool,
        info_keys: Vec<String>,
    },
    #[error(
        "{space_label}: {space_kind} Python spaces need typed integer action support before they can be represented by {adapter}"
    )]
    UnsupportedPythonSpace {
        space_label: String,
        space_kind: PythonSpaceKind,
        adapter: &'static str,
    },
    #[error("Environment '{environment_id}' does not support {capability}")]
    UnsupportedEnvironmentCapability {
        environment_id: String,
        capability: &'static str,
    },
    #[error("Vector worker {worker_index} {operation} failed: {source}")]
    VectorWorkerError {
        operation: &'static str,
        worker_index: usize,
        #[source]
        source: Box<GymnasiumError>,
    },
    #[error("Environment registry {operation} lock is poisoned")]
    RegistryLockPoisoned { operation: &'static str },
    #[error("Failed to register environment: {0}")]
    RegistrationError(String),
    #[error("Gymnasium package version mismatch: {0}")]
    VersionMismatchError(String),
}
