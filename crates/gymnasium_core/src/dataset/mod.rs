//! Experimental trajectory recording and interchange utilities.
//!
//! This module is intentionally a data boundary, not a replay buffer or trainer. It records
//! reset observations and transitions into owned episode batches so downstream crates can decide
//! how to sample, prioritize, shard, or train on them.
//!
//! # Private seam map
//!
//! The dataset domain's cross-cutting concerns each have ONE private owner:
//!
//! - `validation` — the single structural-ingress rule set (tensor element
//!   counts, the final-observation pairing rule, cross-transition
//!   `validation::EpisodeContinuity`) consumed by serde deserialization via
//!   the wire-type `TryFrom` conversions in `records`, the JSONL reader, the Arrow row
//!   scan, and recorder staging.
//! - `recorder` — the scalar/vector recorder facades and the per-worker
//!   stage-then-commit episode state machine; staging funds every check
//!   through `validation` before episode state mutates.
//! - `writer` — atomic file publication shared by the JSONL and Arrow writers.
//! - `threaded` — the opt-in writer adapter that moves another writer's
//!   serialization onto a worker thread behind a byte-budgeted queue.
//! - `finite_json` — single-pass admission of finite floats for both formats' JSON payloads.
//! - `jsonl`/`arrow` — the two interchange formats over the same validated
//!   domain records.
//!
//! Private metadata and record leaves own the public domain types and serde wire types.
//!
//! JSONL and Arrow JSON payloads reject non-finite floating-point values during serialization
//! instead of silently writing null. Arrow's native reward column preserves IEEE values.
//! Recorders retain the environment's original values; format admission belongs to writers.

use crate::GymnasiumResult;
use std::path::{Path, PathBuf};

#[cfg(feature = "arrow")]
mod arrow;
mod finite_json;
mod jsonl;
mod limits;
mod metadata;
#[cfg(feature = "arrow")]
mod publish;
mod recorder;
mod records;
mod threaded;
mod validation;
mod writer;

pub use crate::utils::error::{ActiveEpisodeLimit, DatasetLimit, DatasetLimitLocation};
#[cfg(feature = "arrow")]
pub use arrow::{
    ArrowColumnSummary, ArrowIpcSummary, ArrowIpcTrajectoryWriter, summarize_arrow_ipc,
    summarize_arrow_ipc_with_limits,
};
pub use jsonl::{
    JsonlRecordLocation, JsonlTrajectoryReader, JsonlTrajectoryRecord, JsonlTrajectoryWriter,
};
pub use limits::DatasetLimits;
pub use metadata::*;
pub use recorder::{ScalarTrajectoryRecorder, VectorTrajectoryRecorder};
pub use records::*;
pub use threaded::ThreadedTrajectoryWriter;
pub(crate) use validation::validate_tensor_element_count;
#[cfg(feature = "arrow")]
pub(crate) use validation::{EpisodeContinuity, validate_final_observation_rule};
pub use writer::TrajectoryWriter;

/// Validates a set of dataset output paths before any writer opens them.
///
/// Every destination parent must already be a trusted, stable, real directory;
/// missing parents, symlink/reparse ancestors, and ambiguous path aliases are
/// rejected. Existing targets are compared by filesystem identity (including
/// Windows short-name aliases), while
/// missing targets are compared by physical parent identity and a
/// platform-specific final-name policy. Unix accepts only ASCII missing names
/// and compares them case-insensitively; Windows rejects unresolved non-ASCII
/// names and known namespace/device/stream/short-name aliases. Windows
/// conservatively rejects every literal `~` path component. Filesystems with aliases
/// beyond these policies, such as some network mounts, are outside this
/// contract. Relative paths are resolved together from one current-directory
/// snapshot. Callers must keep validated parents stable until all outputs finish;
/// concurrent hostile directory changes remain outside this contract.
///
/// # Errors
///
/// Returns [`crate::GymnasiumError::ValueError`] if a path contains `..`, a symlink or
/// reparse-point ancestor or final target, a parent that is missing or not a
/// directory, a missing final name the platform policy cannot compare, a
/// Windows alias form, an identity that cannot be inspected, or if two paths
/// resolve to the same target. Returns [`crate::GymnasiumError::IoError`] if a
/// relative path is given and the current directory cannot be read.
pub fn preflight_output_paths(paths: &[&Path]) -> GymnasiumResult<()> {
    writer::preflight_output_paths(paths)
}

/// Pins output paths against one current-working-directory snapshot.
///
/// Relative paths are returned as absolute paths in the same order. This is
/// useful for operations that validate or open multiple outputs across later
/// stages: call [`preflight_output_paths`] with the returned paths before
/// opening any writer. No filesystem identity checks are performed here.
///
/// # Errors
///
/// Returns [`crate::GymnasiumError::IoError`] if any path is relative and the current
/// directory cannot be read. On Windows, also returns
/// [`crate::GymnasiumError::ValueError`] for a path using a namespace, device, stream,
/// short-name, or `~` alias form.
pub fn pin_output_paths(paths: &[&Path]) -> GymnasiumResult<Vec<PathBuf>> {
    writer::pin_output_paths(paths)
}
