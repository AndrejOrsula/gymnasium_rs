//! Structured errors shared by utility operations.

use std::any::Any;
use std::panic::AssertUnwindSafe;
#[cfg(feature = "dataset")]
use std::path::PathBuf;
use std::{fmt, io, panic};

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
    match panic::catch_unwind(AssertUnwindSafe(call)) {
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

fn panic_message(payload: &(dyn Any + Send)) -> &str {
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
    /// The failed operation left the environment unchanged.
    Unchanged,
    /// The operation changed some state before failing.
    PartiallyCommitted,
    /// The environment cannot safely continue because its state is poisoned.
    Poisoned,
    /// The environment has been closed.
    Closed,
    /// The provider's state after failure cannot be determined.
    ProviderUnknown,
}

/// Operation classified by an opaque scalar environment boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum EnvironmentOperation {
    /// Change environment parameters.
    SetParams,
    /// Reset the environment.
    Reset,
    /// Advance the environment by one action.
    Step,
    /// Render the current environment state.
    Render,
    /// Close the environment.
    Close,
    /// Fallible mutable-access request on a lifecycle-aware owner.
    InnerMut,
}

impl fmt::Display for EnvironmentOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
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

impl fmt::Display for MutationDisposition {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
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
    /// Change parameters for vector workers.
    SetParams,
    /// Reset vector workers.
    Reset,
    /// Advance vector workers by one action batch.
    Step,
    /// Render vector workers.
    Render,
    /// Close vector workers.
    Close,
}

impl fmt::Display for VectorOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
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
    /// Continuous or bounded array space.
    Box,
    /// Scalar integer space.
    Discrete,
    /// Fixed-shape binary array space.
    MultiBinary,
    /// Multi-axis integer space.
    MultiDiscrete,
}

impl PythonSpaceKind {
    /// Return Gymnasium's canonical class name for this space family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Box => "Box",
            Self::Discrete => "Discrete",
            Self::MultiBinary => "MultiBinary",
            Self::MultiDiscrete => "MultiDiscrete",
        }
    }
}

impl fmt::Display for PythonSpaceKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Dataset resource budget that rejected an input.
#[cfg(feature = "dataset")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DatasetLimit {
    /// Maximum encoded size of one record.
    RecordBytes,
    /// Maximum encoded size of the complete dataset.
    TotalBytes,
    /// Maximum number of records.
    Records,
    /// Maximum number of Arrow record batches.
    Batches,
    /// Maximum number of rows.
    Rows,
    /// Maximum number of episodes.
    Episodes,
    /// Maximum transitions allowed within one episode.
    TransitionsPerEpisode,
    /// Maximum nesting depth of JSON values.
    JsonDepth,
    /// Maximum number of JSON elements.
    JsonElements,
    /// Maximum number of tensor elements.
    TensorElements,
    /// Maximum encoded size of one string.
    StringBytes,
}

/// Resource bound for one recorder-owned active episode.
#[cfg(feature = "dataset")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ActiveEpisodeLimit {
    /// Maximum transitions retained for an active episode.
    Transitions,
    /// Maximum logical bytes retained for an active episode.
    Bytes,
}

#[cfg(feature = "dataset")]
impl fmt::Display for ActiveEpisodeLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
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
    /// One-based physical JSONL line, when the record came from JSONL.
    line_number: Option<usize>,
    /// Zero-based Arrow record batch index, when the record came from Arrow.
    batch_index: Option<usize>,
    /// Zero-based row index within the Arrow batch, when known.
    row_index: Option<usize>,
}

#[cfg(feature = "dataset")]
impl DatasetLimitLocation {
    /// Creates a location for a JSONL physical line, if known.
    #[must_use]
    pub const fn new(line_number: Option<usize>) -> Self {
        Self {
            line_number,
            batch_index: None,
            row_index: None,
        }
    }

    /// Creates a location for an Arrow IPC record batch and, if known, a row inside it.
    #[must_use]
    pub const fn arrow(batch_index: usize, row_index: Option<usize>) -> Self {
        Self {
            line_number: None,
            batch_index: Some(batch_index),
            row_index,
        }
    }

    /// Returns the JSONL physical line, if this location has one.
    #[must_use]
    pub const fn line_number(self) -> Option<usize> {
        self.line_number
    }

    /// Returns the Arrow batch index, if this location has one.
    #[must_use]
    pub const fn batch_index(self) -> Option<usize> {
        self.batch_index
    }

    /// Returns the Arrow row index, if this location has one.
    #[must_use]
    pub const fn row_index(self) -> Option<usize> {
        self.row_index
    }
}

#[cfg(feature = "dataset")]
impl fmt::Display for DatasetLimitLocation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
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
impl fmt::Display for DatasetLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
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
#[must_use]
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum GymnasiumError {
    /// A vector call is already pending for the named operation.
    #[error("Already pending vector call: {0}")]
    AlreadyPendingCall(&'static str),
    /// No vector call is pending for the named operation.
    #[error("No pending vector call: {0}")]
    NoAsyncCall(&'static str),
    /// A vector call exceeded its allowed wait time.
    #[error("Vector call timed out: {0}")]
    AsyncTimeout(&'static str),

    /// An I/O operation failed.
    #[error(transparent)]
    IoError(#[from] io::Error),

    /// A Python operation failed.
    #[cfg(feature = "python")]
    #[error(transparent)]
    PyError(#[from] pyo3::PyErr),

    /// An ndarray shape operation failed.
    #[cfg(feature = "ndarray")]
    #[error(transparent)]
    NdarrayShapeError(#[from] ndarray::ShapeError),

    /// A required dependency failed.
    #[error("Dependency error: {0}")]
    DependencyError(String),
    /// A space definition or value is invalid.
    #[error("Invalid space: {0}")]
    SpaceError(String),
    /// A value has an unsupported type.
    #[error("Type error: {0}")]
    TypeError(String),
    /// A value is outside the supported domain.
    #[error("Value error: {0}")]
    ValueError(String),
    /// A dataset input exceeded a configured resource limit.
    #[cfg(feature = "dataset")]
    #[error("Dataset {resource} limit exceeded: observed {observed}, limit {limit} at {location}")]
    DatasetLimitExceeded {
        /// Resource bound that was exceeded.
        resource: DatasetLimit,
        /// Configured maximum resource value.
        limit: u64,
        /// Measured resource value.
        observed: u64,
        /// Location where the limit was exceeded.
        location: DatasetLimitLocation,
    },
    /// An active recorded episode exceeded its retention bound.
    #[cfg(feature = "dataset")]
    #[error(
        "Active episode for worker index {worker_index:?} exceeded its {resource} limit: observed {observed}, limit {limit}"
    )]
    ActiveEpisodeLimitExceeded {
        /// Vector worker that produced the episode, if known.
        worker_index: Option<usize>,
        /// Resource bound that was exceeded.
        resource: ActiveEpisodeLimit,
        /// Configured maximum resource value.
        limit: u64,
        /// Measured resource value.
        observed: u64,
    },
    /// An environment operation violated its lifecycle requirements.
    #[error("Environment lifecycle error: {0}")]
    EnvLifecycleError(String),
    /// An environment failed a consistency check.
    #[error("Environment check failed: {0}")]
    EnvCheckError(String),
    /// An environment configuration is invalid.
    #[error("Invalid environment configuration: {0}")]
    InvalidConfigError(String),
    /// A reset requested options that the environment does not support.
    #[error(
        "Environment does not support reset options (seed requested: {seed_requested}, info keys: {info_keys:?})"
    )]
    UnsupportedResetOptions {
        /// Whether the reset request supplied a seed.
        seed_requested: bool,
        /// Info keys supplied in the reset request.
        info_keys: Vec<String>,
    },
    /// A Python space cannot be represented by the selected adapter.
    #[error(
        "{space_label}: {space_kind} Python spaces need typed integer action support before they can be represented by {adapter}"
    )]
    UnsupportedPythonSpace {
        /// Label used to identify the space.
        space_label: String,
        /// Python Gymnasium space family.
        space_kind: PythonSpaceKind,
        /// Adapter that could not represent the space.
        adapter: &'static str,
    },
    /// An environment does not provide a requested capability.
    #[error("Environment '{environment_id}' does not support {capability}")]
    UnsupportedEnvironmentCapability {
        /// Registered environment identifier.
        environment_id: String,
        /// Capability that is unavailable.
        capability: &'static str,
    },
    /// A vector worker failed while executing an operation.
    #[error("Vector worker {worker_index} {operation} failed: {source}")]
    VectorWorkerError {
        /// Name of the failed operation.
        operation: &'static str,
        /// Index of the worker that failed.
        worker_index: usize,
        /// Underlying worker error.
        #[source]
        source: Box<Self>,
    },
    /// A vector operation failed, possibly after changing some workers.
    #[error(
        "Vector {operation} failed at worker {failed_worker:?} after committed workers {committed_workers:?}; mutation disposition: {disposition}: {source}"
    )]
    VectorOperationError {
        /// Vector operation that failed.
        operation: VectorOperation,
        /// Worker index that failed, if one is identified.
        failed_worker: Option<usize>,
        /// Worker indices whose changes were committed before failure.
        committed_workers: Vec<usize>,
        /// Known mutation state after the failure.
        disposition: MutationDisposition,
        /// Underlying operation error.
        #[source]
        source: Box<Self>,
    },
    /// A scalar environment operation failed with the reported mutation state.
    #[error("Environment {operation} failed; mutation disposition: {disposition}: {source}")]
    EnvironmentOperationError {
        /// Environment operation that failed.
        operation: EnvironmentOperation,
        /// Known mutation state after the failure.
        disposition: MutationDisposition,
        /// Underlying operation error.
        #[source]
        source: Box<Self>,
    },
    /// The primary operation and its cleanup both failed.
    #[error("Operation failed: {primary}; cleanup also failed: {cleanup}")]
    PrimaryAndCleanupError {
        /// Error from the primary operation.
        #[source]
        primary: Box<Self>,
        /// Error from cleanup.
        cleanup: Box<Self>,
    },
    /// Dataset publication failed after possibly publishing some paths.
    #[cfg(feature = "dataset")]
    #[error(
        "Dataset publication failed at {failed_path:?}; published paths: {published_paths:?}: {source}"
    )]
    DatasetPublicationError {
        /// Paths successfully published before failure.
        published_paths: Vec<PathBuf>,
        /// Path whose publication failed, if known.
        failed_path: Option<PathBuf>,
        /// Underlying publication error.
        #[source]
        source: Box<Self>,
    },
    /// The destination replacement completed, but parent-directory durability could not be confirmed.
    #[cfg(feature = "dataset")]
    #[error(
        "Dataset output `{path}` was published, but parent-directory durability is unknown: {source}"
    )]
    DatasetPublicationDurabilityUnknown {
        /// Path whose parent-directory durability could not be confirmed.
        path: PathBuf,
        /// Underlying durability error.
        #[source]
        source: Box<Self>,
    },
    /// Streamed rollout failed after writing some chunks.
    #[cfg(feature = "dataset")]
    #[error(
        "Streamed rollout failed after {chunks_written} successfully completed chunk write(s); writer finalization was not attempted; destination publication is writer-defined/unknown: {source}"
    )]
    StreamedRolloutError {
        /// Number of chunk writes that completed successfully.
        chunks_written: usize,
        /// Underlying rollout or writer error.
        #[source]
        source: Box<Self>,
    },
    /// The environment registry lock was poisoned during an operation.
    #[error("Environment registry {operation} lock is poisoned")]
    RegistryLockPoisoned {
        /// Lock access that found the poison: `"read"` or `"write"`.
        operation: &'static str,
    },
    /// An environment could not be registered.
    #[error("Failed to register environment: {0}")]
    RegistrationError(String),
    /// The installed Gymnasium package version does not match the expected version.
    #[error("Gymnasium package version mismatch: {0}")]
    VersionMismatchError(String),
}

impl GymnasiumError {
    /// Wrap `source` as a failed scalar environment `operation` that left the provider in
    /// `disposition`.
    ///
    /// This builds [`GymnasiumError::EnvironmentOperationError`]; every crate that classifies a
    /// scalar operation failure uses it so the boxing of `source` has one owner.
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
    pub fn provider_unknown(operation: EnvironmentOperation, source: Self) -> Self {
        Self::environment_operation(operation, MutationDisposition::ProviderUnknown, source)
    }
}
