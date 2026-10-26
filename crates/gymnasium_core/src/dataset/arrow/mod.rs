//! Experimental Arrow IPC interchange for trajectory batches.
//!
//! # Opaque-interchange contract (intentional limit)
//!
//! This is an **opaque interchange format**, not an analytical Arrow schema:
//! tensor payloads (`*_shape`/`*_values` column pairs) and info payloads
//! (`reset_info`/`info`) are stored as **JSON text in UTF-8 (`Utf8`) columns**,
//! and composite (Tuple/Dict) values arrive already flattened into homogeneous
//! tensors by the owning space. Arrow-side consumers get framing, row
//! lifecycle validation, and metadata; they do not get typed columnar access
//! into tensor elements. The schema marker
//! `gymnasium_rs.arrow_schema = "experimental"` names this contract; readers
//! reject any other marker value (and its absence) explicitly instead of
//! guessing. Migrating shapes/values/infos to typed Arrow columns is a
//! deliberate future decision requiring a concrete consumer, a schema-version
//! transition, and migration tests — not an incremental change here.
//!
//! The exact column names, physical types, and nullability are owned by
//! [`schema::COLUMNS`] and pinned by the
//! `arrow_schema_pins_exact_column_names_types_nullability_and_metadata_keys`
//! schema test; the metadata key vocabulary is owned by [`schema::arrow_metadata`].

mod decode;
mod encode;
mod ipc_preflight;
mod json_scan;
mod reader;
mod schema;
mod summary;
mod writer;

use super::{DatasetLimits, TrajectoryBatch};
use crate::{DatasetLimit, DatasetLimitLocation};
use reader::{arrow_limit_error, arrow_limit_location};
pub use reader::{summarize_arrow_ipc, summarize_arrow_ipc_with_limits};
pub use summary::{ArrowColumnSummary, ArrowIpcSummary};
pub use writer::ArrowIpcTrajectoryWriter;
