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
mod schema;

use super::writer::{AtomicFilePublisher, TrajectoryWriter, Transaction};
use super::{DatasetLimits, TrajectoryBatch, limits::exceeded};
use crate::backend::DType;
use crate::{DatasetLimit, DatasetLimitLocation, GymnasiumError, GymnasiumResult};
use arrow_array::RecordBatch;
use arrow_ipc::reader::FileReader;
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Schema};
use decode::count_rows;
use ipc_preflight::{
    arrow_dependency_error, catch_arrow_dependency, check_arrow_total_bytes, preflight_arrow_file,
    read_arrow_snapshot,
};
use schema::{
    arrow_columns, arrow_metadata, arrow_schema, validate_arrow_metadata_consistency,
    validate_arrow_schema,
};
use std::{
    collections::HashMap,
    fs::File,
    io::{Cursor, Write},
    path::Path,
    sync::Arc,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrowIpcSummary {
    metadata: HashMap<String, String>,
    columns: Vec<ArrowColumnSummary>,
    num_batches: usize,
    num_rows: usize,
    num_reset_rows: usize,
    num_transition_rows: usize,
}

impl ArrowIpcSummary {
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    pub fn columns(&self) -> &[ArrowColumnSummary] {
        &self.columns
    }

    pub fn num_batches(&self) -> usize {
        self.num_batches
    }

    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub fn num_reset_rows(&self) -> usize {
        self.num_reset_rows
    }

    pub fn num_transition_rows(&self) -> usize {
        self.num_transition_rows
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrowColumnSummary {
    name: String,
    data_type: DataType,
    nullable: bool,
}

impl ArrowColumnSummary {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn data_type(&self) -> &DataType {
        &self.data_type
    }

    pub fn nullable(&self) -> bool {
        self.nullable
    }
}

/// Streams trajectory batches to an Arrow IPC file writer.
pub struct ArrowIpcTrajectoryWriter<W: Write> {
    transaction: Transaction<FileWriter<W>>,
    schema: Arc<Schema>,
}

impl<W: Write> std::fmt::Debug for ArrowIpcTrajectoryWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArrowIpcTrajectoryWriter")
            .field("schema", &self.schema)
            .finish_non_exhaustive()
    }
}

impl<W> ArrowIpcTrajectoryWriter<W>
where
    W: Write,
{
    /// Creates an Arrow IPC writer using the representative batch's schema.
    ///
    /// The representative batch establishes the physical schema written to
    /// the output header. Batches passed to [`TrajectoryWriter::write_batch`]
    /// must remain compatible with that schema.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the representative batch's dataset
    /// schema version is unsupported, its metadata cannot be serialized, or Arrow
    /// cannot write the file header to `writer`.
    pub fn new<O, A, R>(
        writer: W,
        representative_batch: &TrajectoryBatch<O, A, R>,
    ) -> GymnasiumResult<Self> {
        Self::from_schema(writer, Arc::new(arrow_schema(representative_batch)?))
    }

    fn from_schema(writer: W, schema: Arc<Schema>) -> GymnasiumResult<Self> {
        let writer = FileWriter::try_new(writer, schema.as_ref()).map_err(|err| {
            GymnasiumError::ValueError(format!("Failed to create Arrow writer: {err}"))
        })?;
        Ok(Self {
            transaction: Transaction::new(writer, None),
            schema,
        })
    }

    fn from_schema_with_publisher(
        writer: W,
        schema: Arc<Schema>,
        publisher: AtomicFilePublisher,
    ) -> GymnasiumResult<Self> {
        let writer = match FileWriter::try_new(writer, schema.as_ref()) {
            Ok(writer) => writer,
            Err(error) => {
                publisher.abort();
                return Err(GymnasiumError::ValueError(format!(
                    "Failed to create Arrow writer; destination was not published: {error}"
                )));
            }
        };
        Ok(Self {
            transaction: Transaction::new(writer, Some(publisher)),
            schema,
        })
    }

    fn write_record_batch(
        &mut self,
        batch: &RecordBatch,
        episode_count: usize,
    ) -> GymnasiumResult<()> {
        if batch.schema().as_ref() != self.schema.as_ref() {
            return Err(GymnasiumError::ValueError(
                "Arrow trajectory batch schema or metadata does not match the writer header"
                    .to_string(),
            ));
        }
        let writer = self.transaction.writer_mut().ok_or_else(|| {
            GymnasiumError::ValueError(
                "Cannot write an Arrow batch after the writer finished".to_string(),
            )
        })?;
        if let Err(err) = writer.write(batch) {
            // The output may now end inside a record batch, and the footer would
            // not index it. Close the writer so later batches and `finish` fail
            // instead of completing a file the reader would reject.
            drop(self.transaction.take_writer());
            return Err(GymnasiumError::ValueError(format!(
                "Failed to write Arrow batch: {err}; the writer is closed"
            )));
        }
        tracing::debug!(
            format = "arrow",
            episode_count,
            "trajectory batch write completed"
        );
        Ok(())
    }

    /// Finishes the Arrow IPC footer and flushes the output writer.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the writer was already finished
    /// or closed by a failed write, or Arrow cannot write the footer (the staged
    /// output is then discarded). For a writer from [`Self::create`], also
    /// returns the publication errors of the atomic file replacement:
    /// [`GymnasiumError::ValueError`] when the destination was not published, or
    /// [`GymnasiumError::DatasetPublicationDurabilityUnknown`] when it was
    /// published but parent-directory durability is unknown.
    pub fn finish(&mut self) -> GymnasiumResult<()> {
        self.transaction.finish(
            "Arrow writer was already finished; destination publication was unchanged",
            FileWriter::finish,
            |err, transactional| {
                let error =
                    GymnasiumError::ValueError(format!("Failed to finish Arrow file: {err}"));
                if transactional {
                    GymnasiumError::ValueError(format!("{error}; destination was not published"))
                } else {
                    error
                }
            },
        )
    }
}

impl ArrowIpcTrajectoryWriter<File> {
    /// Creates an Arrow IPC writer that stages output and publishes to `path`
    /// only after all serialized bytes are written and file synchronization
    /// succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the representative batch's schema
    /// cannot be built (as in [`Self::new`]), the output path fails
    /// [`preflight_output_paths`](crate::dataset::preflight_output_paths), the
    /// temporary output cannot be created, or Arrow cannot write the header.
    /// Returns [`GymnasiumError::IoError`] if a relative path is given and the
    /// current directory cannot be read.
    pub fn create<O, A, R>(
        path: impl AsRef<Path>,
        representative_batch: &TrajectoryBatch<O, A, R>,
    ) -> GymnasiumResult<Self>
    where
        O: DType + serde::Serialize,
        A: DType + serde::Serialize,
        R: Copy + Into<f64>,
    {
        let schema = Arc::new(arrow_schema(representative_batch)?);
        let (file, publisher) = AtomicFilePublisher::create(path)?;
        Self::from_schema_with_publisher(file, schema, publisher)
    }
}

impl<W, O, A, R> TrajectoryWriter<O, A, R> for ArrowIpcTrajectoryWriter<W>
where
    W: Write,
    O: DType + serde::Serialize,
    A: DType + serde::Serialize,
    R: Copy + Into<f64>,
{
    fn write_batch(&mut self, batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<()> {
        let result = (|| {
            let metadata = arrow_metadata(batch)?;
            if self.schema.metadata() != &metadata {
                return Err(GymnasiumError::ValueError(
                    "Arrow trajectory batch schema or metadata does not match the writer header"
                        .to_string(),
                ));
            }
            let record_batch = batch.to_arrow_record_batch_with_schema(Arc::clone(&self.schema))?;
            self.write_record_batch(&record_batch, batch.len())
        })();
        result.map_err(|error| self.transaction.fail(error))
    }

    fn finish(&mut self) -> GymnasiumResult<()> {
        Self::finish(self)
    }
}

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
    check_arrow_total_bytes(file_len, &limits)?;
    let snapshot = read_arrow_snapshot(file, file_len)?;
    let preflight = catch_arrow_dependency("preflighting the Arrow IPC file", || {
        preflight_arrow_file(&snapshot, &limits)
    })??;
    let mut reader = catch_arrow_dependency("constructing the Arrow file reader", || {
        FileReader::try_new(Cursor::new(snapshot), None)
    })?
    .map_err(|err| arrow_dependency_error("constructing the Arrow file reader", err))?;
    if reader.num_batches() != preflight.headers.len() {
        return Err(GymnasiumError::ValueError(format!(
            "Arrow IPC footer changed while opening `{}`: preflight found {} record batches but reader found {}",
            path.display(),
            preflight.headers.len(),
            reader.num_batches()
        )));
    }
    let schema = catch_arrow_dependency("accessing the Arrow schema", || reader.schema())?;
    validate_arrow_schema(schema.as_ref(), None)?;
    validate_arrow_metadata_consistency(schema.as_ref(), &limits, None)?;

    let mut summary = ArrowIpcSummary {
        metadata: HashMap::from(schema.metadata()),
        columns: arrow_columns(schema.as_ref()),
        num_batches: 0,
        num_rows: 0,
        num_reset_rows: 0,
        num_transition_rows: 0,
    };

    let mut batch_index = 0_usize;
    loop {
        let next = catch_arrow_dependency(&format!("iterating Arrow batch {batch_index}"), || {
            reader.next()
        })?;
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
            arrow_dependency_error(&format!("reading Arrow batch {batch_index}"), err)
        })?;
        validate_arrow_schema(batch.schema().as_ref(), Some(batch_index))?;
        if batch.num_rows() != expected_rows {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow batch {batch_index} decoded {} rows, expected {expected_rows}",
                batch.num_rows()
            )));
        }
        let episode_count =
            catch_arrow_dependency(&format!("validating Arrow batch {batch_index}"), || {
                count_rows(&batch, &mut summary, &limits, batch_index)
            })??;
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

fn arrow_limit_error(
    resource: DatasetLimit,
    limit: u64,
    observed: u64,
    batch_index: Option<usize>,
    row_index: Option<usize>,
) -> GymnasiumError {
    exceeded(
        resource,
        limit,
        observed,
        arrow_limit_location(batch_index, row_index),
    )
}

fn arrow_limit_location(
    batch_index: Option<usize>,
    row_index: Option<usize>,
) -> DatasetLimitLocation {
    batch_index.map_or_else(
        || DatasetLimitLocation::new(None),
        |batch_index| DatasetLimitLocation::arrow(batch_index, row_index),
    )
}

impl<O, A, R> TrajectoryBatch<O, A, R>
where
    O: DType + serde::Serialize,
    A: DType + serde::Serialize,
    R: Copy + Into<f64>,
{
    /// Writes this batch as a complete Arrow IPC file published atomically at
    /// `path`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`ArrowIpcTrajectoryWriter::create`],
    /// [`TrajectoryWriter::write_batch`], and [`ArrowIpcTrajectoryWriter::finish`].
    pub fn write_arrow_ipc(&self, path: impl AsRef<Path>) -> GymnasiumResult<()> {
        let mut writer = ArrowIpcTrajectoryWriter::create(path, self)?;
        TrajectoryWriter::write_batch(&mut writer, self)?;
        writer.finish()
    }
}
