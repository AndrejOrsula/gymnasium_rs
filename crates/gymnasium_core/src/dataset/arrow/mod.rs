//! Experimental Arrow IPC interchange for trajectory batches.
//!
//! # Opaque interchange format
//!
//! Tensor payloads (`*_shape`/`*_values` column pairs) and info payloads
//! (`reset_info`/`info`) are JSON text in UTF-8 (`Utf8`) columns. Owning spaces
//! flatten composite (Tuple/Dict) values into homogeneous tensors before
//! recording them. Arrow consumers can validate framing and row lifecycle and
//! read metadata. Tensor elements remain opaque JSON payloads, without typed
//! columnar access. The schema marker `gymnasium_rs.arrow_schema =
//! "experimental"` identifies this format. Readers reject a missing or
//! different marker. Moving shapes, values, or info into typed Arrow columns
//! requires a consumer, a schema-version transition, and migration tests.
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
