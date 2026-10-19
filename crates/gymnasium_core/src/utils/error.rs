#[cfg(feature = "dataset")]
use std::path::PathBuf;
use thiserror::Error;

/// Run one synchronous provider call while converting a recoverable Rust unwind into a typed
/// source error. This intentionally does not claim to contain process aborts, foreign faults, or
/// asynchronous failures.
pub(crate) fn catch_provider_call<T, F>(
    operation: EnvironmentOperation,
    call: F,
) -> Result<T, GymnasiumError>
where
    F: FnOnce() -> Result<T, GymnasiumError>,
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
        Ok(result) => result,
        Err(payload) => Err(GymnasiumError::ValueError(format!(
            "{operation} provider panicked: {}",
            panic_message(payload.as_ref())
        ))),
    }
}

/// Crate-local spelling of [`GymnasiumError::environment_operation`].
pub(crate) fn environment_operation_error(
    operation: EnvironmentOperation,
    disposition: MutationDisposition,
    source: GymnasiumError,
) -> GymnasiumError {
    GymnasiumError::environment_operation(operation, disposition, source)
}

/// Crate-local spelling of [`GymnasiumError::provider_unknown`].
pub(crate) fn provider_unknown(
    operation: EnvironmentOperation,
    source: GymnasiumError,
) -> GymnasiumError {
    GymnasiumError::provider_unknown(operation, source)
}

/// Whether `error` is a typed refusal reporting that nothing changed.
///
/// A wrapper that receives one from the environment it wraps passes it through and stays usable:
/// relabelling it as `ProviderUnknown` would discard the guarantee the inner environment made and
/// force a needless full reset.
pub(crate) const fn reports_unchanged(error: &GymnasiumError) -> bool {
    matches!(
        error,
        GymnasiumError::EnvironmentOperationError {
            disposition: MutationDisposition::Unchanged,
            ..
        } | GymnasiumError::VectorOperationError {
            disposition: MutationDisposition::Unchanged,
            ..
        } | GymnasiumError::UnsupportedResetOptions { .. }
    )
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    if let Some(message) = payload.downcast_ref::<&'static str>() {
        message
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.as_str()
    } else {
        "non-string panic payload"
    }
}

/// Observable mutation disposition after a failed operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum MutationDisposition {
    Unchanged,
    PartiallyCommitted,
    Poisoned,
    Closed,
    ProviderUnknown,
}

/// Operation classified by an opaque scalar environment boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum EnvironmentOperation {
    SetParams,
    Reset,
    Step,
    Render,
    Close,
    /// Fallible mutable-access request on a lifecycle-aware owner.
    InnerMut,
}

impl std::fmt::Display for EnvironmentOperation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::SetParams => "set_params",
            Self::Reset => "reset",
            Self::Step => "step",
            Self::Render => "render",
            Self::Close => "close",
            Self::InnerMut => "inner_mut",
        })
    }
}

impl std::fmt::Display for MutationDisposition {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Unchanged => "unchanged",
            Self::PartiallyCommitted => "partially committed",
            Self::Poisoned => "poisoned",
            Self::Closed => "closed",
            Self::ProviderUnknown => "provider state unknown",
        })
    }
}

/// Mutating operation performed by a synchronous vector environment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum VectorOperation {
    SetParams,
    Reset,
    Step,
    Render,
    Close,
}

impl std::fmt::Display for VectorOperation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::SetParams => "set_params",
            Self::Reset => "reset",
            Self::Step => "step",
            Self::Render => "render",
            Self::Close => "close",
        })
    }
}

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

/// Dataset resource budget that rejected an input.
#[cfg(feature = "dataset")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DatasetLimit {
    RecordBytes,
    TotalBytes,
    Records,
    Batches,
    Rows,
    Episodes,
    TransitionsPerEpisode,
    JsonDepth,
    JsonElements,
    TensorElements,
    StringBytes,
}

/// Resource bound for one recorder-owned active episode.
#[cfg(feature = "dataset")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ActiveEpisodeLimit {
    Transitions,
    Bytes,
}

#[cfg(feature = "dataset")]
impl std::fmt::Display for ActiveEpisodeLimit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Transitions => "transitions",
            Self::Bytes => "logical retained bytes",
        })
    }
}

/// Optional physical location attached to a dataset limit error.
#[cfg(feature = "dataset")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DatasetLimitLocation {
    line_number: Option<usize>,
    batch_index: Option<usize>,
    row_index: Option<usize>,
}

#[cfg(feature = "dataset")]
impl DatasetLimitLocation {
    #[must_use]
    pub const fn new(line_number: Option<usize>) -> Self {
        Self {
            line_number,
            batch_index: None,
            row_index: None,
        }
    }

    /// Returns a location in an Arrow record batch.
    #[must_use]
    pub const fn arrow(batch_index: usize, row_index: Option<usize>) -> Self {
        Self {
            line_number: None,
            batch_index: Some(batch_index),
            row_index,
        }
    }

    #[must_use]
    pub const fn line_number(self) -> Option<usize> {
        self.line_number
    }

    #[must_use]
    pub const fn batch_index(self) -> Option<usize> {
        self.batch_index
    }

    #[must_use]
    pub const fn row_index(self) -> Option<usize> {
        self.row_index
    }
}

#[cfg(feature = "dataset")]
impl std::fmt::Display for DatasetLimitLocation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.batch_index, self.row_index, self.line_number) {
            (Some(batch_index), Some(row_index), _) => {
                write!(formatter, "Arrow batch {batch_index} row {row_index}")
            }
            (Some(batch_index), None, _) => write!(formatter, "Arrow batch {batch_index}"),
            (None, _, Some(line_number)) => write!(formatter, "physical line {line_number}"),
            (None, _, None) => formatter.write_str("the supplied record"),
        }
    }
}

#[cfg(feature = "dataset")]
impl std::fmt::Display for DatasetLimit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::RecordBytes => "record bytes",
            Self::TotalBytes => "total bytes",
            Self::Records => "record count",
            Self::Batches => "record-batch count",
            Self::Rows => "row count",
            Self::Episodes => "episode count",
            Self::TransitionsPerEpisode => "transitions per episode",
            Self::JsonDepth => "JSON depth",
            Self::JsonElements => "JSON element count",
            Self::TensorElements => "tensor element count",
            Self::StringBytes => "string bytes",
        })
    }
}

/// Error type for `gymnasium` operations.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum GymnasiumError {
    #[error("Already pending vector call: {0}")]
    AlreadyPendingCall(&'static str),
    #[error("No pending vector call: {0}")]
    NoAsyncCall(&'static str),
    #[error("Vector call timed out: {0}")]
    AsyncTimeout(&'static str),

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
    #[cfg(feature = "dataset")]
    #[error("Dataset {resource} limit exceeded: observed {observed}, limit {limit} at {location}")]
    DatasetLimitExceeded {
        resource: DatasetLimit,
        limit: u64,
        observed: u64,
        location: DatasetLimitLocation,
    },
    #[cfg(feature = "dataset")]
    #[error(
        "Active episode for worker index {worker_index:?} exceeded its {resource} limit: observed {observed}, limit {limit}"
    )]
    ActiveEpisodeLimitExceeded {
        worker_index: Option<usize>,
        resource: ActiveEpisodeLimit,
        limit: u64,
        observed: u64,
    },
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
        source: Box<Self>,
    },
    #[error(
        "Vector {operation} failed at worker {failed_worker:?} after committed workers {committed_workers:?}; mutation disposition: {disposition}: {source}"
    )]
    VectorOperationError {
        operation: VectorOperation,
        failed_worker: Option<usize>,
        committed_workers: Vec<usize>,
        disposition: MutationDisposition,
        #[source]
        source: Box<Self>,
    },
    #[error("Environment {operation} failed; mutation disposition: {disposition}: {source}")]
    EnvironmentOperationError {
        operation: EnvironmentOperation,
        disposition: MutationDisposition,
        #[source]
        source: Box<Self>,
    },
    #[error("Operation failed: {primary}; cleanup also failed: {cleanup}")]
    PrimaryAndCleanupError {
        #[source]
        primary: Box<Self>,
        cleanup: Box<Self>,
    },
    #[cfg(feature = "dataset")]
    #[error(
        "Dataset publication failed at {failed_path:?}; published paths: {published_paths:?}: {source}"
    )]
    DatasetPublicationError {
        published_paths: Vec<PathBuf>,
        failed_path: Option<PathBuf>,
        #[source]
        source: Box<Self>,
    },
    #[cfg(feature = "dataset")]
    /// The destination replacement completed, but parent-directory durability could not be confirmed.
    #[error(
        "Dataset output `{path}` was published, but parent-directory durability is unknown: {source}"
    )]
    DatasetPublicationDurabilityUnknown {
        path: PathBuf,
        #[source]
        source: Box<Self>,
    },
    #[cfg(feature = "dataset")]
    #[error(
        "Streamed rollout failed after {chunks_written} successfully completed chunk write(s); writer finalization was not attempted; destination publication is writer-defined/unknown: {source}"
    )]
    StreamedRolloutError {
        chunks_written: usize,
        #[source]
        source: Box<Self>,
    },
    #[error("Environment registry {operation} lock is poisoned")]
    RegistryLockPoisoned { operation: &'static str },
    #[error("Failed to register environment: {0}")]
    RegistrationError(String),
    #[error("Gymnasium package version mismatch: {0}")]
    VersionMismatchError(String),
}

impl GymnasiumError {
    /// Wrap `source` as a failed scalar environment `operation` that left the provider in
    /// `disposition`.
    ///
    /// This builds [`GymnasiumError::EnvironmentOperationError`]; every crate that classifies a
    /// scalar operation failure uses it so the boxing of `source` has one owner.
    #[must_use]
    pub fn environment_operation(
        operation: EnvironmentOperation,
        disposition: MutationDisposition,
        source: Self,
    ) -> Self {
        Self::EnvironmentOperationError {
            operation,
            disposition,
            source: Box::new(source),
        }
    }

    /// Wrap `source` as a failed scalar environment `operation` after which nothing is known
    /// about the provider's state: [`Self::environment_operation`] with
    /// [`MutationDisposition::ProviderUnknown`].
    #[must_use]
    pub fn provider_unknown(operation: EnvironmentOperation, source: Self) -> Self {
        Self::environment_operation(operation, MutationDisposition::ProviderUnknown, source)
    }
}
