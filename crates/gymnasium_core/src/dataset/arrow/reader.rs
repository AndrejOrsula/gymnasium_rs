//! Bounded validation and summaries for Arrow IPC files.

use super::decode;
use super::ipc_preflight;
use super::schema;
use super::summary::ArrowIpcSummary;
use super::{DatasetLimit, DatasetLimitLocation, DatasetLimits};
use crate::dataset::limits;
use crate::{GymnasiumError, GymnasiumResult};
use arrow_ipc::reader::FileReader;
use std::collections::HashMap;
use std::fs::File;
use std::io::Cursor;
use std::path::Path;

/// Summarizes an Arrow IPC file under [`DatasetLimits::default`].
///
/// # Errors
///
/// Same as [`summarize_arrow_ipc_with_limits`].
pub fn summarize_arrow_ipc(path: impl AsRef<Path>) -> GymnasiumResult<ArrowIpcSummary> {
    summarize_arrow_ipc_with_limits(path, DatasetLimits::default())
}

/// Summarizes an Arrow IPC file after applying the supplied resource budget.
///
/// The file is read once into a fallibly reserved immutable snapshot whose size
/// is bounded by `max_total_bytes`. Footer, schema, record-batch descriptors,
/// and row counts are checked before Arrow decodes any physical arrays. Row
/// payloads are then scanned for JSON depth, element, string, and tensor
/// budgets before typed domain values are materialized. Arrow's decoder still
/// allocates its encoded block buffer and physical arrays before this row-level
/// scan. Those immutable-snapshot and admitted-decoder temporaries are an
/// intentional part of this contract: structural checks own admission, while
/// the dependency consumes only validated file/body spans. This does not claim
/// a fixed peak magnitude or eliminate dependency-owned allocation.
///
/// # Errors
///
/// Returns [`GymnasiumError::IoError`] if the file cannot be opened or read,
/// [`GymnasiumError::DatasetLimitExceeded`] if the file or any checked payload
/// exceeds `limits`, and [`GymnasiumError::ValueError`] if the file is
/// malformed or not a gymnasium_rs trajectory file (bad trailer, footer,
/// schema, metadata, or rows), the snapshot cannot be allocated, the file
/// changes while being read, or the Arrow dependency fails or panics.
pub fn summarize_arrow_ipc_with_limits(
    path: impl AsRef<Path>,
    limits: impl Into<DatasetLimits>,
) -> GymnasiumResult<ArrowIpcSummary> {
    let limits = limits.into();
    let path = path.as_ref();
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    ipc_preflight::check_arrow_total_bytes(file_len, &limits)?;
    let snapshot = ipc_preflight::read_arrow_snapshot(file, file_len)?;
    let preflight =
        ipc_preflight::catch_arrow_dependency("preflighting the Arrow IPC file", || {
            ipc_preflight::preflight_arrow_file(&snapshot, &limits)
        })??;
    let mut reader =
        ipc_preflight::catch_arrow_dependency("constructing the Arrow file reader", || {
            FileReader::try_new(Cursor::new(snapshot), None)
        })?
        .map_err(|err| {
            ipc_preflight::arrow_dependency_error("constructing the Arrow file reader", err)
        })?;
    if reader.num_batches() != preflight.headers.len() {
        return Err(GymnasiumError::ValueError(format!(
            "Arrow IPC footer changed while opening `{}`: preflight found {} record batches but reader found {}",
            path.display(),
            preflight.headers.len(),
            reader.num_batches()
        )));
    }
    let schema =
        ipc_preflight::catch_arrow_dependency("accessing the Arrow schema", || reader.schema())?;
    schema::validate_arrow_schema(schema.as_ref(), None)?;
    schema::validate_arrow_metadata_consistency(schema.as_ref(), &limits, None)?;

    let mut summary = ArrowIpcSummary {
        metadata: HashMap::from(schema.metadata()),
        columns: schema::arrow_columns(schema.as_ref()),
        num_batches: 0,
        num_rows: 0,
        num_reset_rows: 0,
        num_transition_rows: 0,
    };

    let mut batch_index = 0_usize;
    loop {
        let next = ipc_preflight::catch_arrow_dependency(
            &format!("iterating Arrow batch {batch_index}"),
            || reader.next(),
        )?;
        let Some(batch) = next else {
            break;
        };
        let expected_rows = preflight
            .headers
            .get(batch_index)
            .ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "Arrow iterator produced unexpected batch {batch_index}"
                ))
            })?
            .row_count;
        let batch = batch.map_err(|err| {
            ipc_preflight::arrow_dependency_error(
                &format!("reading Arrow batch {batch_index}"),
                err,
            )
        })?;
        schema::validate_arrow_schema(batch.schema().as_ref(), Some(batch_index))?;
        if batch.num_rows() != expected_rows {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow batch {batch_index} decoded {} rows, expected {expected_rows}",
                batch.num_rows()
            )));
        }
        let episode_count = ipc_preflight::catch_arrow_dependency(
            &format!("validating Arrow batch {batch_index}"),
            || decode::count_rows(&batch, &mut summary, &limits, batch_index),
        )??;
        tracing::debug!(
            format = "arrow",
            episode_count,
            "trajectory batch read completed"
        );
        batch_index = batch_index.checked_add(1).ok_or_else(|| {
            GymnasiumError::ValueError("Arrow batch index overflows usize".to_string())
        })?;
    }
    if batch_index != preflight.headers.len() {
        return Err(GymnasiumError::ValueError(format!(
            "Arrow iterator ended after {batch_index} batches, expected {}",
            preflight.headers.len()
        )));
    }

    Ok(summary)
}

pub(super) fn arrow_limit_error(
    resource: DatasetLimit,
    limit: u64,
    observed: u64,
    batch_index: Option<usize>,
    row_index: Option<usize>,
) -> GymnasiumError {
    limits::exceeded(
        resource,
        limit,
        observed,
        arrow_limit_location(batch_index, row_index),
    )
}

pub(super) fn arrow_limit_location(
    batch_index: Option<usize>,
    row_index: Option<usize>,
) -> DatasetLimitLocation {
    batch_index.map_or_else(
        || DatasetLimitLocation::new(None),
        |batch_index| DatasetLimitLocation::arrow(batch_index, row_index),
    )
}
