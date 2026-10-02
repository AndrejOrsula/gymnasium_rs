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
//! [`required_arrow_fields`] and pinned by the
//! `arrow_schema_pins_exact_column_names_types_nullability_and_metadata_keys`
//! schema test; the metadata key vocabulary is owned by [`arrow_metadata`].

use super::writer::{AtomicFilePublisher, TrajectoryWriter, preflight_output_paths};
use super::{
    AutoResetMode, DATASET_SCHEMA_VERSION, DatasetLimits, DatasetMetadata, EpisodeContinuity,
    TrajectoryBatch, validate_dataset_metadata_version, validate_final_observation_rule,
    validate_tensor_element_count,
};
use crate::backend::DType;
use crate::{DatasetLimit, DatasetLimitLocation, GymnasiumError, GymnasiumResult, Info};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, RecordBatch, StringArray, UInt64Array,
    builder::StringBuilder,
};
use arrow_ipc::reader::{FileReader, read_footer_length};
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};
use std::{
    collections::HashMap,
    fs::File,
    io::{Cursor, Read, Write},
    path::{Path, PathBuf},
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
    writer: Option<FileWriter<W>>,
    schema: Arc<Schema>,
    publisher: Option<AtomicFilePublisher>,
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
            writer: Some(writer),
            schema,
            publisher: None,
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
            writer: Some(writer),
            schema,
            publisher: Some(publisher),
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
        let writer = self.writer.as_mut().ok_or_else(|| {
            GymnasiumError::ValueError(
                "Cannot write an Arrow batch after the writer finished".to_string(),
            )
        })?;
        if let Err(err) = writer.write(batch) {
            // The output may now end inside a record batch, and the footer would
            // not index it. Close the writer so later batches and `finish` fail
            // instead of completing a file the reader would reject.
            self.writer = None;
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
    pub fn finish(&mut self) -> GymnasiumResult<()> {
        let transactional = self.publisher.is_some();
        let Some(mut writer) = self.writer.take() else {
            return Err(GymnasiumError::ValueError(
                "Arrow writer was already finished; destination publication was unchanged"
                    .to_string(),
            ));
        };

        let result = writer.finish().map_err(|err| {
            GymnasiumError::ValueError(format!("Failed to finish Arrow file: {err}"))
        });
        drop(writer);

        if let Err(error) = result {
            if let Some(publisher) = self.publisher.take() {
                publisher.abort();
            }
            return Err(if transactional {
                GymnasiumError::ValueError(format!("{error}; destination was not published"))
            } else {
                error
            });
        }

        if let Some(publisher) = self.publisher.take() {
            publisher.publish()?;
        }
        Ok(())
    }
}

impl ArrowIpcTrajectoryWriter<File> {
    /// Creates an Arrow IPC writer that stages output and publishes to `path`
    /// only after all serialized bytes are written and file synchronization
    /// succeeds.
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
        match result {
            Ok(()) => Ok(()),
            Err(error) => {
                if self.publisher.is_some() {
                    drop(self.writer.take());
                    if let Some(publisher) = self.publisher.take() {
                        publisher.abort();
                    }
                    Err(GymnasiumError::ValueError(format!(
                        "{error}; destination was not published"
                    )))
                } else {
                    Err(error)
                }
            }
        }
    }

    fn finish(&mut self) -> GymnasiumResult<()> {
        ArrowIpcTrajectoryWriter::finish(self)
    }
}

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
        metadata: schema.metadata().clone(),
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

#[derive(Debug)]
struct ArrowPreflight {
    headers: Vec<ArrowBatchHeader>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ArrowBatchHeader {
    row_count: usize,
}

fn read_arrow_snapshot(file: File, file_len: u64) -> GymnasiumResult<Vec<u8>> {
    let expected_len = usize::try_from(file_len).map_err(|_| {
        GymnasiumError::ValueError(
            "Arrow IPC file is too large for this target's address space".to_string(),
        )
    })?;
    let mut snapshot = Vec::new();
    snapshot.try_reserve_exact(expected_len).map_err(|error| {
        GymnasiumError::ValueError(format!(
            "Failed to reserve the {expected_len}-byte Arrow IPC snapshot: {error}"
        ))
    })?;
    file.take(file_len).read_to_end(&mut snapshot)?;
    if snapshot.len() != expected_len {
        return Err(GymnasiumError::ValueError(format!(
            "Arrow IPC file changed while reading: expected {expected_len} bytes, read {}",
            snapshot.len()
        )));
    }
    Ok(snapshot)
}

fn catch_arrow_dependency<T, F>(operation: &str, call: F) -> GymnasiumResult<T>
where
    F: FnOnce() -> T,
{
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).map_err(|payload| {
        GymnasiumError::ValueError(format!(
            "Arrow dependency panicked while {operation}: {}",
            arrow_panic_message(payload.as_ref())
        ))
    })
}

fn arrow_panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&'static str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

fn arrow_dependency_error(operation: &str, error: impl std::fmt::Display) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Arrow dependency failed while {operation}: {error}"
    ))
}

fn check_arrow_total_bytes(file_len: u64, limits: &DatasetLimits) -> GymnasiumResult<()> {
    if file_len > limits.max_total_bytes() {
        return Err(arrow_limit_error(
            DatasetLimit::TotalBytes,
            limits.max_total_bytes(),
            file_len,
            None,
            None,
        ));
    }
    Ok(())
}

/// Read and validate the Arrow footer, schema, record-batch message headers,
/// and physical descriptor layout before [`FileReader`] sees the snapshot.
fn preflight_arrow_file(data: &[u8], limits: &DatasetLimits) -> GymnasiumResult<ArrowPreflight> {
    let file_len = u64::try_from(data.len()).unwrap_or(u64::MAX);
    if data.len() < 10 {
        return Err(GymnasiumError::ValueError(
            "Arrow IPC file is shorter than its 10-byte trailer".to_string(),
        ));
    }
    if data.get(..6) != Some(b"ARROW1") {
        return Err(GymnasiumError::ValueError(
            "Arrow IPC file is missing its leading ARROW1 magic".to_string(),
        ));
    }

    let trailer_start = data.len() - 10;
    let trailer: [u8; 10] = data[trailer_start..]
        .try_into()
        .map_err(|_| GymnasiumError::ValueError("Invalid Arrow IPC trailer".to_string()))?;
    let footer_len = read_footer_length(trailer).map_err(|err| {
        GymnasiumError::ValueError(format!("Failed to read Arrow IPC footer length: {err}"))
    })?;
    let footer_len_u64 = u64::try_from(footer_len).unwrap_or(u64::MAX);
    let footer_span = footer_len_u64.checked_add(10).ok_or_else(|| {
        GymnasiumError::ValueError("Arrow IPC footer length overflows the file span".to_string())
    })?;
    if footer_span > file_len {
        return Err(GymnasiumError::ValueError(format!(
            "Arrow IPC footer length {footer_len} exceeds the file span"
        )));
    }
    if footer_span > limits.max_total_bytes() {
        return Err(arrow_limit_error(
            DatasetLimit::TotalBytes,
            limits.max_total_bytes(),
            footer_span,
            None,
            None,
        ));
    }
    let footer_span_usize = usize::try_from(footer_span).map_err(|_| {
        GymnasiumError::ValueError("Arrow IPC footer span is too large for this target".to_string())
    })?;
    let footer_start = data.len() - footer_span_usize;
    let footer_data = &data[footer_start..trailer_start];
    let footer = catch_arrow_dependency("parsing the Arrow footer", || {
        arrow_ipc::root_as_footer(footer_data)
    })?
    .map_err(|err| arrow_dependency_error("parsing the Arrow footer", err))?;

    let schema = footer.schema().ok_or_else(|| {
        GymnasiumError::ValueError("Arrow IPC footer is missing its schema".to_string())
    })?;
    let footer_version = footer.version();
    if footer_version.variant_name().is_none() {
        return Err(GymnasiumError::ValueError(format!(
            "Arrow IPC footer uses unsupported metadata version {footer_version:?}"
        )));
    }
    catch_arrow_dependency("validating the Arrow footer schema", || {
        validate_ipc_schema(&schema, limits)
    })??;
    validate_ipc_metadata_entries(footer.custom_metadata(), "footer", limits, false, None)?;
    if footer
        .dictionaries()
        .is_some_and(|dictionaries| !dictionaries.is_empty())
    {
        return Err(GymnasiumError::ValueError(
            "Arrow IPC dictionary blocks are unsupported by the experimental trajectory schema"
                .to_string(),
        ));
    }
    let blocks = footer.recordBatches().ok_or_else(|| {
        GymnasiumError::ValueError("Arrow IPC footer has no record-batch blocks".to_string())
    })?;
    if blocks.len() > limits.max_batches() {
        return Err(arrow_limit_error(
            DatasetLimit::Batches,
            u64::try_from(limits.max_batches()).unwrap_or(u64::MAX),
            u64::try_from(blocks.len()).unwrap_or(u64::MAX),
            Some(limits.max_batches()),
            None,
        ));
    }
    let last_block_end = blocks.iter().enumerate().try_fold(
        None,
        |last_end: Option<usize>, (batch_index, block)| -> GymnasiumResult<Option<usize>> {
            let span = validate_block_span(block, data.len(), footer_start, batch_index)?;
            Ok(Some(last_end.map_or(span.end, |end| end.max(span.end))))
        },
    )?;
    let data_end = validate_arrow_eos(data, footer_start, footer_version, last_block_end)?;

    let mut headers = Vec::new();
    headers.try_reserve_exact(blocks.len()).map_err(|error| {
        GymnasiumError::ValueError(format!(
            "Failed to reserve Arrow batch headers for {} batches: {error}",
            blocks.len()
        ))
    })?;
    let mut previous_end = None;
    let mut previous_offset = None;
    let mut consumed_bytes = 0_u64;
    let mut total_rows = 0_usize;
    for (batch_index, block) in blocks.iter().enumerate() {
        let span = validate_block_span(block, data.len(), data_end, batch_index)?;
        if previous_offset == Some(span.offset) {
            return Err(arrow_block_error(
                batch_index,
                "record-batch block duplicates a previous block offset",
            ));
        }
        if let Some(previous_end) = previous_end
            && span.offset < previous_end
        {
            return Err(arrow_block_error(
                batch_index,
                "record-batch span overlaps or is out of order with a previous block",
            ));
        }
        previous_offset = Some(span.offset);
        previous_end = Some(span.end);
        consumed_bytes = consumed_bytes.checked_add(span.total_len).ok_or_else(|| {
            arrow_limit_error(
                DatasetLimit::TotalBytes,
                limits.max_total_bytes(),
                u64::MAX,
                Some(batch_index),
                None,
            )
        })?;
        if consumed_bytes > limits.max_total_bytes() {
            return Err(arrow_limit_error(
                DatasetLimit::TotalBytes,
                limits.max_total_bytes(),
                consumed_bytes,
                Some(batch_index),
                None,
            ));
        }

        let metadata_end = span
            .offset
            .checked_add(span.metadata_len)
            .ok_or_else(|| arrow_block_error(batch_index, "metadata span overflows"))?;
        let metadata = data
            .get(span.offset..metadata_end)
            .ok_or_else(|| arrow_block_error(batch_index, "metadata span is outside the file"))?;
        let message = parse_arrow_message(metadata, batch_index)?;
        if footer_version != arrow_ipc::MetadataVersion::V1 && message.version() != footer_version {
            return Err(arrow_block_error(
                batch_index,
                format!(
                    "record-batch metadata version {:?} does not match footer version {:?}",
                    message.version(),
                    footer_version
                ),
            ));
        }
        validate_ipc_metadata_entries(
            message.custom_metadata(),
            &format!("batch {batch_index} message"),
            limits,
            false,
            Some(batch_index),
        )?;
        let record_batch = message.header_as_record_batch().ok_or_else(|| {
            arrow_block_error(
                batch_index,
                "record-batch block does not contain a record batch",
            )
        })?;
        let row_count = usize::try_from(record_batch.length()).map_err(|_| {
            arrow_block_error(
                batch_index,
                "record-batch row count is negative or too large",
            )
        })?;
        let next_total_rows = total_rows.checked_add(row_count).ok_or_else(|| {
            arrow_limit_error(
                DatasetLimit::Rows,
                u64::try_from(limits.max_rows()).unwrap_or(u64::MAX),
                u64::MAX,
                Some(batch_index),
                None,
            )
        })?;
        if next_total_rows > limits.max_rows() {
            return Err(arrow_limit_error(
                DatasetLimit::Rows,
                u64::try_from(limits.max_rows()).unwrap_or(u64::MAX),
                u64::try_from(next_total_rows).unwrap_or(u64::MAX),
                Some(batch_index),
                None,
            ));
        }
        let encoded_body_len = u64::try_from(message.bodyLength())
            .map_err(|_| arrow_block_error(batch_index, "record-batch body length is negative"))?;
        let span_body_len = u64::try_from(span.body_len)
            .map_err(|_| arrow_block_error(batch_index, "record-batch body length is too large"))?;
        if encoded_body_len != span_body_len {
            return Err(arrow_block_error(
                batch_index,
                "record-batch body length does not match its footer block",
            ));
        }
        catch_arrow_dependency(
            &format!("validating Arrow batch {batch_index} descriptors"),
            || validate_record_batch_descriptors(data, &span, record_batch, row_count, batch_index),
        )??;
        total_rows = next_total_rows;
        headers.push(ArrowBatchHeader { row_count });
    }
    Ok(ArrowPreflight { headers })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ArrowBlockSpan {
    offset: usize,
    metadata_len: usize,
    body_len: usize,
    end: usize,
    total_len: u64,
}

/// Returns the first byte of the footer's preceding end-of-stream marker.
///
/// File IPC uses an eight-byte continuation marker for V5 and modern V4
/// files. Legacy V4 files use the four-byte zero-length message marker. The
/// record-batch spans must end at or before this marker; otherwise a footer
/// block can make the decoder read the EOS/footer as record-batch data.
fn validate_arrow_eos(
    data: &[u8],
    footer_start: usize,
    version: arrow_ipc::MetadataVersion,
    last_block_end: Option<usize>,
) -> GymnasiumResult<usize> {
    let modern_end = if matches!(
        version,
        arrow_ipc::MetadataVersion::V4 | arrow_ipc::MetadataVersion::V5
    ) && footer_start >= 8
        && data
            .get(footer_start - 8..footer_start)
            .is_some_and(|eos| eos[..4] == [0xff; 4] && eos[4..] == [0; 4])
    {
        Some(footer_start - 8)
    } else {
        None
    };
    let legacy_end = if version == arrow_ipc::MetadataVersion::V4
        && footer_start >= 4
        && data
            .get(footer_start - 4..footer_start)
            .is_some_and(|eos| eos == [0_u8; 4].as_slice())
    {
        Some(footer_start - 4)
    } else {
        None
    };

    // V4's modern continuation marker ends in the same four zero bytes as
    // its legacy marker. The final record-batch boundary disambiguates a
    // legacy body that happens to end in `ff ff ff ff` from a modern marker.
    if let Some(last_block_end) = last_block_end {
        if modern_end == Some(last_block_end) {
            return Ok(last_block_end);
        }
        if legacy_end == Some(last_block_end) {
            return Ok(last_block_end);
        }
    }

    if let Some(modern_end) = modern_end {
        return Ok(modern_end);
    }
    if let Some(legacy_end) = legacy_end {
        return Ok(legacy_end);
    }
    Err(GymnasiumError::ValueError(format!(
        "Arrow IPC {version:?} footer is missing its valid end-of-stream marker"
    )))
}

fn validate_block_span(
    block: &arrow_ipc::Block,
    file_len: usize,
    data_end: usize,
    batch_index: usize,
) -> GymnasiumResult<ArrowBlockSpan> {
    let metadata_len = usize::try_from(block.metaDataLength()).map_err(|_| {
        arrow_block_error(
            batch_index,
            "record-batch metadata length is negative or too large",
        )
    })?;
    let body_len = u64::try_from(block.bodyLength())
        .map_err(|_| arrow_block_error(batch_index, "record-batch body length is negative"))?;
    let body_len_usize = usize::try_from(body_len).map_err(|_| {
        arrow_block_error(
            batch_index,
            "record-batch body length is too large for this target",
        )
    })?;
    let offset = u64::try_from(block.offset())
        .map_err(|_| arrow_block_error(batch_index, "record-batch offset is negative"))?;
    let offset = usize::try_from(offset).map_err(|_| {
        arrow_block_error(
            batch_index,
            "record-batch offset is too large for this target",
        )
    })?;
    if offset < 8 {
        return Err(arrow_block_error(
            batch_index,
            "record-batch span intersects the leading Arrow magic or header padding",
        ));
    }
    let block_len = metadata_len
        .checked_add(body_len_usize)
        .ok_or_else(|| arrow_block_error(batch_index, "record-batch span overflows"))?;
    let total_len = u64::try_from(block_len)
        .map_err(|_| arrow_block_error(batch_index, "record-batch span is too large"))?;
    let end = offset
        .checked_add(block_len)
        .ok_or_else(|| arrow_block_error(batch_index, "record-batch span overflows"))?;
    if end > file_len {
        return Err(arrow_block_error(
            batch_index,
            "record-batch span extends beyond the file",
        ));
    }
    if end > data_end {
        return Err(arrow_block_error(
            batch_index,
            "record-batch span intersects the Arrow end-of-stream marker, footer, or trailer",
        ));
    }
    Ok(ArrowBlockSpan {
        offset,
        metadata_len,
        body_len: body_len_usize,
        end,
        total_len,
    })
}

fn parse_arrow_message<'a>(
    metadata: &'a [u8],
    batch_index: usize,
) -> GymnasiumResult<arrow_ipc::Message<'a>> {
    let prefix_len = if metadata.len() >= 4 && metadata[..4] == [0xff; 4] {
        8
    } else {
        4
    };
    if metadata.len() < prefix_len {
        return Err(arrow_block_error(
            batch_index,
            "record-batch metadata is shorter than its IPC message prefix",
        ));
    }
    let declared_len_bytes = &metadata[if prefix_len == 8 { 4 } else { 0 }..prefix_len];
    let declared_len = i32::from_le_bytes(
        declared_len_bytes
            .try_into()
            .map_err(|_| arrow_block_error(batch_index, "invalid IPC message length prefix"))?,
    );
    let declared_len = usize::try_from(declared_len)
        .map_err(|_| arrow_block_error(batch_index, "IPC message length prefix is negative"))?;
    let expected_metadata_len = prefix_len
        .checked_add(declared_len)
        .ok_or_else(|| arrow_block_error(batch_index, "IPC message length overflows"))?;
    if expected_metadata_len != metadata.len() {
        return Err(arrow_block_error(
            batch_index,
            "IPC message length prefix does not match the padded metadata block",
        ));
    }
    catch_arrow_dependency(
        &format!("parsing Arrow batch {batch_index} metadata"),
        || arrow_ipc::root_as_message(&metadata[prefix_len..]),
    )?
    .map_err(|err| {
        arrow_dependency_error(&format!("parsing Arrow batch {batch_index} metadata"), err)
    })
}

fn validate_record_batch_descriptors(
    data: &[u8],
    span: &ArrowBlockSpan,
    batch: arrow_ipc::RecordBatch<'_>,
    row_count: usize,
    batch_index: usize,
) -> GymnasiumResult<()> {
    if batch.compression().is_some() {
        return Err(arrow_block_error(
            batch_index,
            "record-batch body compression is unsupported",
        ));
    }
    if batch
        .variadicBufferCounts()
        .is_some_and(|counts| !counts.is_empty())
    {
        return Err(arrow_block_error(
            batch_index,
            "record-batch variadic buffer counts are unsupported",
        ));
    }
    let nodes = batch.nodes().ok_or_else(|| {
        arrow_block_error(
            batch_index,
            "record-batch is missing field-node descriptors",
        )
    })?;
    let buffers = batch.buffers().ok_or_else(|| {
        arrow_block_error(batch_index, "record-batch is missing buffer descriptors")
    })?;
    let expected_fields = required_arrow_fields();
    if nodes.len() != expected_fields.len() {
        return Err(arrow_block_error(
            batch_index,
            format!(
                "record-batch has {} field nodes, expected {}",
                nodes.len(),
                expected_fields.len()
            ),
        ));
    }
    let expected_buffer_count =
        expected_fields
            .iter()
            .try_fold(0_usize, |count, (_, data_type, _)| {
                let additional = match data_type {
                    DataType::Utf8 => 3,
                    DataType::UInt64 | DataType::Float64 | DataType::Boolean => 2,
                    other => {
                        return Err(arrow_block_error(
                            batch_index,
                            format!("unsupported canonical buffer type {other:?}"),
                        ));
                    }
                };
                count.checked_add(additional).ok_or_else(|| {
                    arrow_block_error(batch_index, "buffer descriptor count overflows")
                })
            })?;
    if buffers.len() != expected_buffer_count {
        return Err(arrow_block_error(
            batch_index,
            format!(
                "record-batch has {} buffer descriptors, expected {}",
                buffers.len(),
                expected_buffer_count
            ),
        ));
    }

    let body_start = span
        .offset
        .checked_add(span.metadata_len)
        .ok_or_else(|| arrow_block_error(batch_index, "record-batch body start overflows"))?;
    let body_end = body_start
        .checked_add(span.body_len)
        .ok_or_else(|| arrow_block_error(batch_index, "record-batch body end overflows"))?;
    let body = data.get(body_start..body_end).ok_or_else(|| {
        arrow_block_error(batch_index, "record-batch body span is outside the file")
    })?;
    let validity_len = row_count
        .checked_add(7)
        .ok_or_else(|| arrow_block_error(batch_index, "validity bitmap length overflows"))?
        / 8;
    let mut previous_buffer_end = None;
    let mut buffer_index = 0_usize;
    for (field_index, (field_name, data_type, nullable)) in expected_fields.iter().enumerate() {
        let node = nodes.get(field_index);
        let node_length = usize::try_from(node.length()).map_err(|_| {
            arrow_block_error(
                batch_index,
                format!("field `{field_name}` node length is negative or too large"),
            )
        })?;
        if node_length != row_count {
            return Err(arrow_block_error(
                batch_index,
                format!(
                    "field `{field_name}` node length {node_length} does not match batch length {row_count}"
                ),
            ));
        }
        let null_count = usize::try_from(node.null_count()).map_err(|_| {
            arrow_block_error(
                batch_index,
                format!("field `{field_name}` null count is negative or too large"),
            )
        })?;
        if null_count > row_count {
            return Err(arrow_block_error(
                batch_index,
                format!(
                    "field `{field_name}` null count {null_count} exceeds batch length {row_count}"
                ),
            ));
        }
        if !nullable && null_count != 0 {
            return Err(arrow_block_error(
                batch_index,
                format!("non-nullable field `{field_name}` has null values"),
            ));
        }

        let validity = buffers.get(buffer_index);
        buffer_index = buffer_index
            .checked_add(1)
            .ok_or_else(|| arrow_block_error(batch_index, "buffer index overflows"))?;
        let (_, validity_bytes) = validate_buffer_descriptor(
            validity,
            body.len(),
            batch_index,
            field_name,
            "validity",
            &mut previous_buffer_end,
        )?;
        if null_count != 0 && validity_bytes < validity_len {
            return Err(arrow_block_error(
                batch_index,
                format!(
                    "field `{field_name}` validity buffer has {validity_bytes} bytes, needs at least {validity_len}"
                ),
            ));
        }

        match data_type {
            DataType::UInt64 => {
                let values = buffers.get(buffer_index);
                buffer_index = buffer_index
                    .checked_add(1)
                    .ok_or_else(|| arrow_block_error(batch_index, "buffer index overflows"))?;
                let (_, value_bytes) = validate_buffer_descriptor(
                    values,
                    body.len(),
                    batch_index,
                    field_name,
                    "values",
                    &mut previous_buffer_end,
                )?;
                let required_bytes = row_count
                    .checked_mul(std::mem::size_of::<u64>())
                    .ok_or_else(|| {
                        arrow_block_error(batch_index, "UInt64 buffer length overflows")
                    })?;
                if value_bytes < required_bytes {
                    return Err(arrow_block_error(
                        batch_index,
                        format!(
                            "field `{field_name}` values buffer has {value_bytes} bytes, needs at least {required_bytes}"
                        ),
                    ));
                }
            }
            DataType::Float64 => {
                let values = buffers.get(buffer_index);
                buffer_index = buffer_index
                    .checked_add(1)
                    .ok_or_else(|| arrow_block_error(batch_index, "buffer index overflows"))?;
                let (_, value_bytes) = validate_buffer_descriptor(
                    values,
                    body.len(),
                    batch_index,
                    field_name,
                    "values",
                    &mut previous_buffer_end,
                )?;
                let required_bytes = row_count
                    .checked_mul(std::mem::size_of::<f64>())
                    .ok_or_else(|| {
                        arrow_block_error(batch_index, "Float64 buffer length overflows")
                    })?;
                if value_bytes < required_bytes {
                    return Err(arrow_block_error(
                        batch_index,
                        format!(
                            "field `{field_name}` values buffer has {value_bytes} bytes, needs at least {required_bytes}"
                        ),
                    ));
                }
            }
            DataType::Boolean => {
                let values = buffers.get(buffer_index);
                buffer_index = buffer_index
                    .checked_add(1)
                    .ok_or_else(|| arrow_block_error(batch_index, "buffer index overflows"))?;
                let (_, value_bytes) = validate_buffer_descriptor(
                    values,
                    body.len(),
                    batch_index,
                    field_name,
                    "values",
                    &mut previous_buffer_end,
                )?;
                if value_bytes < validity_len {
                    return Err(arrow_block_error(
                        batch_index,
                        format!(
                            "field `{field_name}` boolean values buffer has {value_bytes} bytes, needs at least {validity_len}"
                        ),
                    ));
                }
            }
            DataType::Utf8 => {
                let offsets = buffers.get(buffer_index);
                buffer_index = buffer_index
                    .checked_add(1)
                    .ok_or_else(|| arrow_block_error(batch_index, "buffer index overflows"))?;
                let (offset, offset_bytes) = validate_buffer_descriptor(
                    offsets,
                    body.len(),
                    batch_index,
                    field_name,
                    "offsets",
                    &mut previous_buffer_end,
                )?;
                let values = buffers.get(buffer_index);
                buffer_index = buffer_index
                    .checked_add(1)
                    .ok_or_else(|| arrow_block_error(batch_index, "buffer index overflows"))?;
                let (_, value_bytes) = validate_buffer_descriptor(
                    values,
                    body.len(),
                    batch_index,
                    field_name,
                    "values",
                    &mut previous_buffer_end,
                )?;
                let offset_count = row_count
                    .checked_add(1)
                    .ok_or_else(|| arrow_block_error(batch_index, "Utf8 offset count overflows"))?;
                let required_offset_bytes = offset_count
                    .checked_mul(std::mem::size_of::<i32>())
                    .ok_or_else(|| {
                        arrow_block_error(batch_index, "Utf8 offset buffer length overflows")
                    })?;
                if offset_bytes < required_offset_bytes {
                    return Err(arrow_block_error(
                        batch_index,
                        format!(
                            "field `{field_name}` offset buffer has {offset_bytes} bytes, needs at least {required_offset_bytes}"
                        ),
                    ));
                }
                validate_utf8_offsets(
                    body,
                    offset,
                    value_bytes,
                    row_count,
                    batch_index,
                    field_name,
                )?;
            }
            other => {
                return Err(arrow_block_error(
                    batch_index,
                    format!("unsupported canonical type {other:?}"),
                ));
            }
        }
    }
    if buffer_index != buffers.len() {
        return Err(arrow_block_error(
            batch_index,
            "record-batch buffer descriptors have an unexpected layout",
        ));
    }
    Ok(())
}

fn validate_buffer_descriptor(
    buffer: &arrow_ipc::Buffer,
    body_len: usize,
    batch_index: usize,
    field_name: &str,
    buffer_kind: &str,
    previous_end: &mut Option<usize>,
) -> GymnasiumResult<(usize, usize)> {
    let offset = usize::try_from(buffer.offset()).map_err(|_| {
        arrow_block_error(
            batch_index,
            format!("field `{field_name}` {buffer_kind} buffer offset is negative or too large"),
        )
    })?;
    let length = usize::try_from(buffer.length()).map_err(|_| {
        arrow_block_error(
            batch_index,
            format!("field `{field_name}` {buffer_kind} buffer length is negative or too large"),
        )
    })?;
    let end = offset.checked_add(length).ok_or_else(|| {
        arrow_block_error(
            batch_index,
            format!("field `{field_name}` {buffer_kind} buffer span overflows"),
        )
    })?;
    if end > body_len {
        return Err(arrow_block_error(
            batch_index,
            format!(
                "field `{field_name}` {buffer_kind} buffer span {offset}..{end} exceeds body length {body_len}"
            ),
        ));
    }
    if let Some(previous_end) = *previous_end
        && offset < previous_end
    {
        return Err(arrow_block_error(
            batch_index,
            format!("field `{field_name}` {buffer_kind} buffer overlaps or is out of order"),
        ));
    }
    *previous_end = Some(end);
    Ok((offset, length))
}

fn validate_utf8_offsets(
    body: &[u8],
    offset: usize,
    value_bytes: usize,
    row_count: usize,
    batch_index: usize,
    field_name: &str,
) -> GymnasiumResult<()> {
    let mut previous = 0_usize;
    for offset_index in 0..=row_count {
        let byte_offset = offset
            .checked_add(
                offset_index
                    .checked_mul(std::mem::size_of::<i32>())
                    .ok_or_else(|| {
                        arrow_block_error(batch_index, "Utf8 offset position overflows")
                    })?,
            )
            .ok_or_else(|| arrow_block_error(batch_index, "Utf8 offset position overflows"))?;
        let byte_end = byte_offset
            .checked_add(std::mem::size_of::<i32>())
            .ok_or_else(|| arrow_block_error(batch_index, "Utf8 offset position overflows"))?;
        let bytes = body.get(byte_offset..byte_end).ok_or_else(|| {
            arrow_block_error(
                batch_index,
                format!("field `{field_name}` Utf8 offset is outside its buffer"),
            )
        })?;
        let offset_value = i32::from_le_bytes(bytes.try_into().map_err(|_| {
            arrow_block_error(batch_index, "Utf8 offset has an invalid byte width")
        })?);
        let offset_value = usize::try_from(offset_value).map_err(|_| {
            arrow_block_error(
                batch_index,
                format!("field `{field_name}` Utf8 offset is negative"),
            )
        })?;
        if offset_value < previous || offset_value > value_bytes {
            return Err(arrow_block_error(
                batch_index,
                format!("field `{field_name}` Utf8 offsets are not monotone or exceed values"),
            ));
        }
        previous = offset_value;
    }
    Ok(())
}

fn arrow_block_error(batch_index: usize, message: impl std::fmt::Display) -> GymnasiumError {
    GymnasiumError::ValueError(format!("Arrow batch {batch_index}: {message}"))
}

fn arrow_limit_error(
    resource: DatasetLimit,
    limit: u64,
    observed: u64,
    batch_index: Option<usize>,
    row_index: Option<usize>,
) -> GymnasiumError {
    let location = batch_index.map_or_else(
        || DatasetLimitLocation::new(None),
        |batch_index| DatasetLimitLocation::arrow(batch_index, row_index),
    );
    GymnasiumError::DatasetLimitExceeded {
        resource,
        limit,
        observed,
        location,
    }
}

/// Arrow's `Utf8` type addresses one column's bytes with `i32` offsets.
const ARROW_UTF8_MAX_COLUMN_BYTES: usize = i32::MAX as usize;

/// Builds a `Utf8` column, refusing one whose bytes overflow the offset range,
/// where `StringArray`'s constructors would panic instead.
fn string_column<S: AsRef<str>>(
    name: &str,
    values: impl IntoIterator<Item = Option<S>>,
    max_bytes: usize,
) -> GymnasiumResult<ArrayRef> {
    let values = values.into_iter().collect::<Vec<_>>();
    let mut bytes = 0_usize;
    for value in values.iter().flatten() {
        bytes = bytes
            .checked_add(value.as_ref().len())
            .filter(|&total| total <= max_bytes)
            .ok_or_else(|| utf8_column_overflow(name, max_bytes))?;
    }
    Ok(Arc::new(values.into_iter().collect::<StringArray>()))
}

fn utf8_column_overflow(name: &str, max_bytes: usize) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Arrow `{name}` column exceeds the {max_bytes}-byte Utf8 offset range; \
         write the episodes in smaller batches"
    ))
}

/// A `Utf8` column of JSON payloads, each serialized through one reused buffer
/// straight into the column rather than into a `String` per cell that the
/// array then copies.
///
/// The text, the null cells and [`string_column`]'s offset-range refusal are
/// unchanged. A column that overflows stops taking values but keeps
/// serializing, and reports the overflow only from [`Self::finish`], so a
/// serialization failure in any row still comes first and overflows are
/// reported in column order.
struct JsonColumn {
    name: &'static str,
    builder: StringBuilder,
    bytes: usize,
    max_bytes: usize,
    overflowed: bool,
}

impl JsonColumn {
    fn new(name: &'static str, rows: usize, max_bytes: usize) -> Self {
        Self {
            name,
            builder: StringBuilder::with_capacity(rows, 0),
            bytes: 0,
            max_bytes,
            overflowed: false,
        }
    }

    fn push_null(&mut self) {
        if !self.overflowed {
            self.builder.append_null();
        }
    }

    fn push_json<T: serde::Serialize>(
        &mut self,
        value: T,
        scratch: &mut Vec<u8>,
    ) -> GymnasiumResult<()> {
        scratch.clear();
        serde_json::to_writer(&mut *scratch, &super::finite_json::Finite(&value)).map_err(
            |err| GymnasiumError::ValueError(format!("Failed to serialize Arrow field: {err}")),
        )?;
        let json = std::str::from_utf8(scratch).map_err(|err| {
            GymnasiumError::ValueError(format!("Serialized Arrow field is not UTF-8: {err}"))
        })?;
        match self
            .bytes
            .checked_add(json.len())
            .filter(|&total| total <= self.max_bytes)
        {
            Some(total) if !self.overflowed => {
                self.bytes = total;
                self.builder.append_value(json);
            }
            _ => self.overflowed = true,
        }
        Ok(())
    }

    fn finish(mut self) -> GymnasiumResult<ArrayRef> {
        if self.overflowed {
            return Err(utf8_column_overflow(self.name, self.max_bytes));
        }
        Ok(Arc::new(self.builder.finish()))
    }
}

fn reserve_arrow_column<T>(capacity: usize, name: &str) -> GymnasiumResult<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(|error| {
        GymnasiumError::ValueError(format!(
            "Failed to reserve Arrow `{name}` column for {capacity} rows: {error}"
        ))
    })?;
    Ok(values)
}

impl<O, A, R> TrajectoryBatch<O, A, R>
where
    O: DType + serde::Serialize,
    A: DType + serde::Serialize,
    R: Copy + Into<f64>,
{
    pub fn to_arrow_record_batch(&self) -> GymnasiumResult<RecordBatch> {
        self.to_arrow_record_batch_with_schema(Arc::new(arrow_schema(self)?))
    }

    fn to_arrow_record_batch_with_schema(
        &self,
        schema: Arc<Schema>,
    ) -> GymnasiumResult<RecordBatch> {
        let row_count = self
            .episodes()
            .iter()
            .try_fold(0_usize, |count, episode| {
                count.checked_add(episode.len().checked_add(1)?)
            })
            .ok_or_else(|| {
                GymnasiumError::ValueError("Arrow trajectory row count overflows usize".to_string())
            })?;
        let json_column = |name| JsonColumn::new(name, row_count, ARROW_UTF8_MAX_COLUMN_BYTES);
        let mut scratch = Vec::new();
        let mut episode_indices = reserve_arrow_column(row_count, "episode_index")?;
        let mut step_indices = reserve_arrow_column(row_count, "step_index")?;
        let mut row_types = reserve_arrow_column(row_count, "row_type")?;
        let mut worker_indices = reserve_arrow_column(row_count, "worker_index")?;
        let mut auto_reset_modes = reserve_arrow_column(row_count, "auto_reset_mode")?;
        let mut reset_observation_shapes = json_column("reset_observation_shape");
        let mut reset_observation_values = json_column("reset_observation_values");
        let mut reset_infos = json_column("reset_info");
        let mut rewards = reserve_arrow_column(row_count, "reward")?;
        let mut terminated = reserve_arrow_column(row_count, "terminated")?;
        let mut truncated = reserve_arrow_column(row_count, "truncated")?;
        let mut observation_shapes = json_column("observation_shape");
        let mut observation_values = json_column("observation_values");
        let mut action_shapes = json_column("action_shape");
        let mut action_values = json_column("action_values");
        let mut final_observation_shapes = json_column("final_observation_shape");
        let mut final_observation_values = json_column("final_observation_values");
        let mut infos = json_column("info");

        for (episode_index, episode) in self.episodes().iter().enumerate() {
            let episode_index = u64::try_from(episode_index).map_err(|_| {
                GymnasiumError::ValueError(
                    "Arrow trajectory episode index does not fit in u64".to_string(),
                )
            })?;
            let worker_index = episode
                .worker_index()
                .map(u64::try_from)
                .transpose()
                .map_err(|_| {
                    GymnasiumError::ValueError(
                        "Arrow trajectory worker index does not fit in u64".to_string(),
                    )
                })?;
            episode_indices.push(episode_index);
            step_indices.push(None);
            row_types.push("reset");
            worker_indices.push(worker_index);
            auto_reset_modes.push(auto_reset_mode_name(episode.auto_reset_mode()));
            reset_observation_shapes
                .push_json(episode.reset().observation().shape(), &mut scratch)?;
            reset_observation_values
                .push_json(episode.reset().observation().values(), &mut scratch)?;
            reset_infos.push_json(episode.reset().info(), &mut scratch)?;
            rewards.push(None);
            terminated.push(None);
            truncated.push(None);
            observation_shapes.push_null();
            observation_values.push_null();
            action_shapes.push_null();
            action_values.push_null();
            final_observation_shapes.push_null();
            final_observation_values.push_null();
            infos.push_null();

            for (step_index, transition) in episode.transitions().iter().enumerate() {
                let step_index = u64::try_from(step_index).map_err(|_| {
                    GymnasiumError::ValueError(
                        "Arrow trajectory step index does not fit in u64".to_string(),
                    )
                })?;
                episode_indices.push(episode_index);
                step_indices.push(Some(step_index));
                row_types.push("transition");
                worker_indices.push(worker_index);
                auto_reset_modes.push(auto_reset_mode_name(episode.auto_reset_mode()));
                reset_observation_shapes.push_null();
                reset_observation_values.push_null();
                reset_infos.push_null();
                rewards.push(Some((*transition.reward()).into()));
                terminated.push(Some(transition.terminated()));
                truncated.push(Some(transition.truncated()));
                observation_shapes.push_json(transition.observation().shape(), &mut scratch)?;
                observation_values.push_json(transition.observation().values(), &mut scratch)?;
                action_shapes.push_json(transition.action().shape(), &mut scratch)?;
                action_values.push_json(transition.action().values(), &mut scratch)?;

                if let Some(final_observation) = transition.final_observation() {
                    final_observation_shapes.push_json(final_observation.shape(), &mut scratch)?;
                    final_observation_values.push_json(final_observation.values(), &mut scratch)?;
                } else {
                    final_observation_shapes.push_null();
                    final_observation_values.push_null();
                }

                infos.push_json(transition.info(), &mut scratch)?;
            }
        }

        let arrays: Vec<ArrayRef> = vec![
            Arc::new(UInt64Array::from(episode_indices)),
            Arc::new(UInt64Array::from(step_indices)),
            string_column(
                "row_type",
                row_types.into_iter().map(Some),
                ARROW_UTF8_MAX_COLUMN_BYTES,
            )?,
            Arc::new(UInt64Array::from(worker_indices)),
            string_column(
                "auto_reset_mode",
                auto_reset_modes.into_iter().map(Some),
                ARROW_UTF8_MAX_COLUMN_BYTES,
            )?,
            reset_observation_shapes.finish()?,
            reset_observation_values.finish()?,
            reset_infos.finish()?,
            Arc::new(Float64Array::from(rewards)),
            Arc::new(BooleanArray::from(terminated)),
            Arc::new(BooleanArray::from(truncated)),
            observation_shapes.finish()?,
            observation_values.finish()?,
            action_shapes.finish()?,
            action_values.finish()?,
            final_observation_shapes.finish()?,
            final_observation_values.finish()?,
            infos.finish()?,
        ];

        RecordBatch::try_new(schema, arrays)
            .map_err(|err| GymnasiumError::ValueError(format!("Invalid Arrow batch: {err}")))
    }

    pub fn write_arrow_ipc(&self, path: impl AsRef<Path>) -> GymnasiumResult<()> {
        let mut writer = ArrowIpcTrajectoryWriter::create(path, self)?;
        TrajectoryWriter::write_batch(&mut writer, self)?;
        writer.finish()
    }

    /// Publish requested JSONL and Arrow outputs independently and report exactly which earlier
    /// destinations were published if a later format fails. Aliases covered by the declared
    /// supported path policy are rejected before any output is opened; additional aliases on
    /// unsupported filesystems remain outside the contract. Each individual destination is
    /// replaced only after its complete writer has written and synchronized successfully; Unix
    /// parent-directory durability can still be reported as unknown after replacement through a
    /// typed error.
    pub fn write_jsonl_and_arrow(
        &self,
        jsonl_path: Option<&Path>,
        arrow_path: Option<&Path>,
    ) -> GymnasiumResult<Vec<PathBuf>>
    where
        R: serde::Serialize,
    {
        validate_dataset_metadata_version(self.metadata(), None)?;
        let requested_paths = jsonl_path.into_iter().chain(arrow_path).collect::<Vec<_>>();
        let pinned_paths = super::pin_output_paths(&requested_paths)
            .map_err(|source| aggregate_dataset_publication_error(Vec::new(), None, source))?;
        let pinned_path_refs = pinned_paths
            .iter()
            .map(PathBuf::as_path)
            .collect::<Vec<_>>();
        preflight_output_paths(&pinned_path_refs)
            .map_err(|source| aggregate_dataset_publication_error(Vec::new(), None, source))?;
        let mut pinned_paths = pinned_paths.into_iter();
        let pinned_jsonl_path = if jsonl_path.is_some() {
            Some(pinned_paths.next().ok_or_else(|| {
                GymnasiumError::ValueError(
                    "Pinned dataset output paths did not preserve the JSONL destination"
                        .to_string(),
                )
            })?)
        } else {
            None
        };
        let pinned_arrow_path = if arrow_path.is_some() {
            Some(pinned_paths.next().ok_or_else(|| {
                GymnasiumError::ValueError(
                    "Pinned dataset output paths did not preserve the Arrow destination"
                        .to_string(),
                )
            })?)
        } else {
            None
        };

        let mut published_paths = Vec::with_capacity(requested_paths.len());
        if let Some(path) = pinned_jsonl_path.as_deref() {
            let result = (|| {
                let mut writer = super::JsonlTrajectoryWriter::create(path)?;
                TrajectoryWriter::write_batch(&mut writer, self)?;
                writer.finish()
            })();
            if let Err(source) = result {
                return Err(aggregate_dataset_publication_error(
                    published_paths,
                    Some(path.to_path_buf()),
                    source,
                ));
            }
            published_paths.push(path.to_path_buf());
        }

        if let Some(path) = pinned_arrow_path.as_deref() {
            if let Err(source) = self.write_arrow_ipc(path) {
                return Err(aggregate_dataset_publication_error(
                    published_paths,
                    Some(path.to_path_buf()),
                    source,
                ));
            }
            published_paths.push(path.to_path_buf());
        }

        Ok(published_paths)
    }
}

fn aggregate_dataset_publication_error(
    mut published_paths: Vec<PathBuf>,
    failed_path: Option<PathBuf>,
    source: GymnasiumError,
) -> GymnasiumError {
    let failed_path = match &source {
        GymnasiumError::DatasetPublicationDurabilityUnknown { path, .. } => {
            let published_path = failed_path.as_ref().unwrap_or(path);
            if !published_paths
                .iter()
                .any(|published| published == published_path)
            {
                published_paths.push(published_path.clone());
            }
            None
        }
        _ => failed_path,
    };

    GymnasiumError::DatasetPublicationError {
        published_paths,
        failed_path,
        source: Box::new(source),
    }
}

fn arrow_schema<O, A, R>(batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<Schema> {
    validate_dataset_metadata_version(batch.metadata(), None)?;
    Ok(Schema::new_with_metadata(
        required_arrow_fields()
            .into_iter()
            .map(|(name, data_type, nullable)| Field::new(name, data_type, nullable))
            .collect::<Vec<_>>(),
        arrow_metadata(batch)?,
    ))
}

const ARROW_METADATA_KEYS: [&str; 6] = [
    "gymnasium_rs.arrow_schema",
    "gymnasium_rs.created_unix_seconds",
    "gymnasium_rs.dataset_metadata",
    "gymnasium_rs.dataset_name",
    "gymnasium_rs.env_id",
    "gymnasium_rs.schema_version",
];

fn arrow_schema_error(
    batch_index: Option<usize>,
    message: impl std::fmt::Display,
) -> GymnasiumError {
    match batch_index {
        Some(batch_index) => {
            GymnasiumError::ValueError(format!("Arrow batch {batch_index} schema: {message}"))
        }
        None => GymnasiumError::ValueError(format!("Arrow schema: {message}")),
    }
}

fn validate_arrow_metadata_map(
    metadata: &HashMap<String, String>,
    batch_index: Option<usize>,
) -> GymnasiumResult<()> {
    for key in metadata.keys() {
        if !ARROW_METADATA_KEYS.contains(&key.as_str()) {
            return Err(arrow_schema_error(
                batch_index,
                format!("unknown metadata key `{key}`"),
            ));
        }
    }
    for key in ARROW_METADATA_KEYS {
        if !metadata.contains_key(key) {
            return Err(arrow_schema_error(
                batch_index,
                format!("missing metadata key `{key}`"),
            ));
        }
    }
    Ok(())
}

fn validate_arrow_schema(schema: &Schema, batch_index: Option<usize>) -> GymnasiumResult<()> {
    match schema.metadata().get("gymnasium_rs.arrow_schema") {
        Some(version) if version == "experimental" => {}
        Some(version) => {
            return Err(arrow_schema_error(
                batch_index,
                format!("Unsupported gymnasium_rs.arrow_schema metadata: {version}"),
            ));
        }
        None => {
            return Err(arrow_schema_error(
                batch_index,
                "Missing gymnasium_rs.arrow_schema metadata",
            ));
        }
    }

    let schema_version = schema
        .metadata()
        .get("gymnasium_rs.schema_version")
        .ok_or_else(|| {
            arrow_schema_error(batch_index, "Missing gymnasium_rs.schema_version metadata")
        })?;
    let schema_version = schema_version.parse::<u32>().map_err(|_| {
        arrow_schema_error(
            batch_index,
            format!("Invalid gymnasium_rs.schema_version metadata: {schema_version}"),
        )
    })?;
    if schema_version != DATASET_SCHEMA_VERSION {
        return Err(arrow_schema_error(
            batch_index,
            format!(
                "Unsupported dataset schema version {schema_version}; expected {DATASET_SCHEMA_VERSION}"
            ),
        ));
    }

    validate_arrow_metadata_map(schema.metadata(), batch_index)?;

    let expected_fields = required_arrow_fields();
    if schema.fields().len() != expected_fields.len() {
        return Err(arrow_schema_error(
            batch_index,
            format!(
                "expected exactly {} canonical fields, found {}",
                expected_fields.len(),
                schema.fields().len()
            ),
        ));
    }
    for (index, (name, expected_data_type, expected_nullable)) in
        expected_fields.into_iter().enumerate()
    {
        let field = schema.field(index);
        if field.name() != name {
            let detail = if schema.field_with_name(name).is_err() {
                format!("Missing Arrow column `{name}` at canonical position {index}")
            } else {
                format!(
                    "expected column `{name}` at canonical position {index}, found `{}`",
                    field.name()
                )
            };
            return Err(arrow_schema_error(batch_index, detail));
        }
        if field.data_type() != &expected_data_type {
            return Err(arrow_schema_error(
                batch_index,
                format!(
                    "Arrow column `{name}` has type {:?}, expected {:?}",
                    field.data_type(),
                    expected_data_type
                ),
            ));
        }
        if field.is_nullable() != expected_nullable {
            return Err(arrow_schema_error(
                batch_index,
                format!(
                    "Arrow column `{name}` nullable={}, expected {}",
                    field.is_nullable(),
                    expected_nullable
                ),
            ));
        }
        if !field.metadata().is_empty() {
            return Err(arrow_schema_error(
                batch_index,
                format!("Arrow column `{name}` has unsupported field metadata"),
            ));
        }
    }

    Ok(())
}

fn validate_ipc_schema(
    schema: &arrow_ipc::Schema<'_>,
    limits: &DatasetLimits,
) -> GymnasiumResult<()> {
    if schema.endianness() != arrow_ipc::Endianness::Little {
        return Err(GymnasiumError::ValueError(
            "Arrow IPC schema has unsupported endianness".to_string(),
        ));
    }
    if schema
        .features()
        .is_some_and(|features| !features.is_empty())
    {
        return Err(GymnasiumError::ValueError(
            "Arrow IPC schema uses unsupported features".to_string(),
        ));
    }
    validate_ipc_metadata_entries(schema.custom_metadata(), "schema", limits, true, None)?;
    let fields = schema.fields().ok_or_else(|| {
        GymnasiumError::ValueError("Arrow IPC footer schema is missing fields".to_string())
    })?;
    let expected_fields = required_arrow_fields();
    if fields.len() != expected_fields.len() {
        return Err(GymnasiumError::ValueError(format!(
            "Arrow IPC footer schema has {} fields; expected exactly {} canonical fields",
            fields.len(),
            expected_fields.len()
        )));
    }
    for (index, (expected_name, expected_type, expected_nullable)) in
        expected_fields.into_iter().enumerate()
    {
        let field = fields.get(index);
        let name = field.name().ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field {index} is missing its name"
            ))
        })?;
        if name != expected_name {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field {index} is `{name}`, expected `{expected_name}`"
            )));
        }
        if field.nullable() != expected_nullable {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field `{name}` nullable={}, expected {}",
                field.nullable(),
                expected_nullable
            )));
        }
        if field.dictionary().is_some() {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field `{name}` uses dictionary encoding"
            )));
        }
        if field
            .children()
            .is_some_and(|children| !children.is_empty())
        {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field `{name}` has unsupported children"
            )));
        }
        let field_metadata = field.custom_metadata();
        let has_field_metadata = field_metadata
            .as_ref()
            .is_some_and(|metadata| !metadata.is_empty());
        validate_ipc_metadata_entries(
            field_metadata,
            &format!("schema field `{name}`"),
            limits,
            false,
            None,
        )?;
        if has_field_metadata {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field `{name}` has unsupported custom metadata"
            )));
        }

        let type_error = || {
            GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field `{name}` has unsupported type {:?}",
                field.type_type()
            ))
        };
        match expected_type {
            DataType::UInt64 => {
                let Some(int) = field.type_as_int() else {
                    return Err(type_error());
                };
                if field.type_type() != arrow_ipc::Type::Int
                    || int.bitWidth() != 64
                    || int.is_signed()
                {
                    return Err(type_error());
                }
            }
            DataType::Utf8 => {
                if field.type_type() != arrow_ipc::Type::Utf8 || field.type_as_utf_8().is_none() {
                    return Err(type_error());
                }
            }
            DataType::Float64 => {
                let Some(float) = field.type_as_floating_point() else {
                    return Err(type_error());
                };
                if field.type_type() != arrow_ipc::Type::FloatingPoint
                    || float.precision() != arrow_ipc::Precision::DOUBLE
                {
                    return Err(type_error());
                }
            }
            DataType::Boolean => {
                if field.type_type() != arrow_ipc::Type::Bool || field.type_as_bool().is_none() {
                    return Err(type_error());
                }
            }
            other => {
                return Err(GymnasiumError::ValueError(format!(
                    "Arrow IPC canonical field `{name}` has unsupported local type {other:?}"
                )));
            }
        }
    }
    Ok(())
}

fn validate_ipc_metadata_entries<'a, I>(
    entries: Option<I>,
    scope: &str,
    limits: &DatasetLimits,
    require_exact: bool,
    batch_index: Option<usize>,
) -> GymnasiumResult<()>
where
    I: IntoIterator<Item = arrow_ipc::KeyValue<'a>>,
{
    let Some(entries) = entries else {
        if require_exact {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata is missing required canonical keys including `gymnasium_rs.arrow_schema`"
            )));
        }
        return Ok(());
    };
    let mut seen = 0_u8;
    for (index, entry) in entries.into_iter().enumerate() {
        let entry_count = index.checked_add(1).ok_or_else(|| {
            arrow_limit_error(
                DatasetLimit::JsonElements,
                u64::try_from(limits.max_json_elements()).unwrap_or(u64::MAX),
                u64::MAX,
                batch_index,
                None,
            )
        })?;
        if entry_count > limits.max_json_elements() {
            return Err(arrow_limit_error(
                DatasetLimit::JsonElements,
                u64::try_from(limits.max_json_elements()).unwrap_or(u64::MAX),
                u64::try_from(entry_count).unwrap_or(u64::MAX),
                batch_index,
                None,
            ));
        }
        let key = entry.key().ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata entry {index} is missing its key"
            ))
        })?;
        let key_bytes = key.len();
        if key_bytes > limits.max_string_bytes() {
            return Err(arrow_limit_error(
                DatasetLimit::StringBytes,
                u64::try_from(limits.max_string_bytes()).unwrap_or(u64::MAX),
                u64::try_from(key_bytes).unwrap_or(u64::MAX),
                batch_index,
                None,
            ));
        }
        let value = entry.value().ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata entry `{key}` is missing its value"
            ))
        })?;
        let Some(key_index) = ARROW_METADATA_KEYS
            .iter()
            .position(|candidate| *candidate == key)
        else {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata has unknown key `{key}`"
            )));
        };
        let value_bytes = value.len();
        if key == "gymnasium_rs.dataset_metadata" {
            let mut json_budget = JsonBudget::default();
            scan_json_payload(
                value,
                limits,
                batch_index,
                None,
                "dataset_metadata",
                false,
                &mut json_budget,
            )?;
        } else if value_bytes > limits.max_string_bytes() {
            return Err(arrow_limit_error(
                DatasetLimit::StringBytes,
                u64::try_from(limits.max_string_bytes()).unwrap_or(u64::MAX),
                u64::try_from(value_bytes).unwrap_or(u64::MAX),
                batch_index,
                None,
            ));
        }
        let bit = 1_u8 << key_index;
        if seen & bit != 0 {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata repeats key `{key}`"
            )));
        }
        seen |= bit;
    }
    if require_exact {
        let expected = (1_u8 << ARROW_METADATA_KEYS.len()) - 1;
        if seen != expected {
            let missing = ARROW_METADATA_KEYS
                .iter()
                .enumerate()
                .find_map(|(index, key)| (seen & (1_u8 << index) == 0).then_some(*key))
                .unwrap_or("unknown");
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata is missing key `{missing}`"
            )));
        }
    }
    Ok(())
}

fn arrow_columns(schema: &Schema) -> Vec<ArrowColumnSummary> {
    schema
        .fields()
        .iter()
        .map(|field| ArrowColumnSummary {
            name: field.name().clone(),
            data_type: field.data_type().clone(),
            nullable: field.is_nullable(),
        })
        .collect()
}

/// Rejects Arrow schema metadata whose flattened keys disagree with the
/// complete serialized [`DatasetMetadata`] record.
fn validate_arrow_metadata_consistency(
    schema: &Schema,
    limits: &DatasetLimits,
    batch_index: Option<usize>,
) -> GymnasiumResult<()> {
    let metadata = schema.metadata();
    let complete = metadata
        .get("gymnasium_rs.dataset_metadata")
        .ok_or_else(|| {
            arrow_schema_error(
                batch_index,
                "Missing gymnasium_rs.dataset_metadata metadata",
            )
        })?;
    let mut json_budget = JsonBudget::default();
    scan_json_payload(
        complete,
        limits,
        batch_index,
        None,
        "dataset_metadata",
        false,
        &mut json_budget,
    )?;
    let complete: DatasetMetadata = serde_json::from_str(complete).map_err(|err| {
        arrow_schema_error(
            batch_index,
            format!("Invalid gymnasium_rs.dataset_metadata metadata: {err}"),
        )
    })?;

    for (key, expected) in [
        ("gymnasium_rs.dataset_name", complete.name().to_string()),
        ("gymnasium_rs.env_id", complete.env_id().to_string()),
        (
            "gymnasium_rs.schema_version",
            complete.schema_version().to_string(),
        ),
        (
            "gymnasium_rs.created_unix_seconds",
            complete.created_unix_seconds().to_string(),
        ),
    ] {
        let actual = metadata
            .get(key)
            .ok_or_else(|| arrow_schema_error(batch_index, format!("Missing {key} metadata")))?;
        if actual != &expected {
            return Err(arrow_schema_error(
                batch_index,
                format!(
                    "Arrow metadata `{key}` value `{actual}` does not match `{expected}` from the complete gymnasium_rs.dataset_metadata record"
                ),
            ));
        }
    }
    Ok(())
}

/// Typed access to a schema-validated column.
fn arrow_column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> GymnasiumResult<&'a T> {
    batch
        .column_by_name(name)
        .and_then(|column| column.as_any().downcast_ref::<T>())
        .ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Arrow column `{name}` has an unexpected physical type"
            ))
        })
}

fn require_null(
    column: &dyn Array,
    name: &str,
    batch_index: usize,
    row_index: usize,
    row_type: &str,
) -> GymnasiumResult<()> {
    if column.is_null(row_index) {
        Ok(())
    } else {
        Err(GymnasiumError::ValueError(format!(
            "Arrow batch {batch_index} {row_type} row {row_index}: column `{name}` must be null"
        )))
    }
}

fn require_utf8<'a>(
    column: &'a StringArray,
    name: &str,
    batch_index: usize,
    row_index: usize,
    row_type: &str,
) -> GymnasiumResult<&'a str> {
    if column.is_null(row_index) {
        return Err(GymnasiumError::ValueError(format!(
            "Arrow batch {batch_index} {row_type} row {row_index}: column `{name}` must not be null"
        )));
    }
    Ok(column.value(row_index))
}

fn parse_json_column<T>(
    payload: &str,
    name: &str,
    batch_index: Option<usize>,
    row_index: Option<usize>,
    limits: &DatasetLimits,
    tensor_values: bool,
    json_budget: &mut JsonBudget,
) -> GymnasiumResult<T>
where
    T: serde::de::DeserializeOwned,
{
    scan_json_payload(
        payload,
        limits,
        batch_index,
        row_index,
        name,
        tensor_values,
        json_budget,
    )?;
    serde_json::from_str(payload).map_err(|err| {
        let location = match (batch_index, row_index) {
            (Some(batch_index), Some(row_index)) => {
                format!("Arrow batch {batch_index} row {row_index}")
            }
            (Some(batch_index), None) => format!("Arrow batch {batch_index}"),
            _ => "Arrow".to_string(),
        };
        GymnasiumError::ValueError(format!("{location} column `{name}`: {err}"))
    })
}

/// Parses and count-validates one shape/values column pair through the
/// dataset-domain tensor rule.
#[derive(Clone, Copy)]
struct ArrowRowContext<'a> {
    batch_index: usize,
    row_index: usize,
    row_type: &'a str,
    limits: &'a DatasetLimits,
}

fn parse_tensor_columns(
    shapes: &StringArray,
    values: &StringArray,
    shape_name: &str,
    values_name: &str,
    context: ArrowRowContext<'_>,
    json_budget: &mut JsonBudget,
) -> GymnasiumResult<Vec<usize>> {
    let shape: Vec<usize> = parse_json_column(
        require_utf8(
            shapes,
            shape_name,
            context.batch_index,
            context.row_index,
            context.row_type,
        )?,
        shape_name,
        Some(context.batch_index),
        Some(context.row_index),
        context.limits,
        false,
        json_budget,
    )?;
    let values: JsonArrayLen = parse_json_column(
        require_utf8(
            values,
            values_name,
            context.batch_index,
            context.row_index,
            context.row_type,
        )?,
        values_name,
        Some(context.batch_index),
        Some(context.row_index),
        context.limits,
        true,
        json_budget,
    )?;
    validate_tensor_element_count(&shape, values.0).map_err(|error| {
        GymnasiumError::ValueError(format!(
            "Arrow {} row {}: {error}",
            context.row_type, context.row_index
        ))
    })?;
    Ok(shape)
}

/// The length of a JSON array whose elements are each deserialized as a [`serde_json::Value`]
/// and dropped, so it admits and refuses an element (`1e999`, say) exactly as
/// `Vec<serde_json::Value>` does without holding the elements.
struct JsonArrayLen(usize);

impl<'de> serde::Deserialize<'de> for JsonArrayLen {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct LenVisitor;

        impl<'de> serde::de::Visitor<'de> for LenVisitor {
            type Value = JsonArrayLen;

            // `Vec`'s own expectation, so a payload that is not an array gets the same refusal.
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a sequence")
            }

            fn visit_seq<S>(self, mut seq: S) -> Result<JsonArrayLen, S::Error>
            where
                S: serde::de::SeqAccess<'de>,
            {
                let mut len = 0_usize;
                while seq.next_element::<serde_json::Value>()?.is_some() {
                    len += 1;
                }
                Ok(JsonArrayLen(len))
            }
        }

        deserializer.deserialize_seq(LenVisitor)
    }
}

fn validate_auto_reset_mode(
    mode: &str,
    batch_index: usize,
    row_index: usize,
) -> GymnasiumResult<()> {
    match mode {
        "none" | "next_step" | "same_step" => Ok(()),
        other => Err(GymnasiumError::ValueError(format!(
            "Arrow batch {batch_index} row {row_index} has unsupported auto_reset_mode `{other}`"
        ))),
    }
}

fn check_arrow_string_columns<const N: usize>(
    batch: &RecordBatch,
    columns: [(&StringArray, &str); N],
    limits: &DatasetLimits,
    batch_index: usize,
) -> GymnasiumResult<()> {
    for row_index in 0..batch.num_rows() {
        let mut row_bytes = 0_usize;
        for (column, name) in columns.iter().copied() {
            if column.is_null(row_index) {
                continue;
            }
            let value = column.value(row_index);
            let string_bytes = value.len();
            if matches!(name, "row_type" | "auto_reset_mode")
                && string_bytes > limits.max_string_bytes()
            {
                return Err(arrow_limit_error(
                    DatasetLimit::StringBytes,
                    u64::try_from(limits.max_string_bytes()).unwrap_or(u64::MAX),
                    u64::try_from(string_bytes).unwrap_or(u64::MAX),
                    Some(batch_index),
                    Some(row_index),
                ));
            }
            row_bytes = row_bytes.checked_add(string_bytes).ok_or_else(|| {
                arrow_limit_error(
                    DatasetLimit::RecordBytes,
                    u64::try_from(limits.max_record_bytes()).unwrap_or(u64::MAX),
                    u64::MAX,
                    Some(batch_index),
                    Some(row_index),
                )
            })?;
        }
        if row_bytes > limits.max_record_bytes() {
            return Err(arrow_limit_error(
                DatasetLimit::RecordBytes,
                u64::try_from(limits.max_record_bytes()).unwrap_or(u64::MAX),
                u64::try_from(row_bytes).unwrap_or(u64::MAX),
                Some(batch_index),
                Some(row_index),
            ));
        }
    }
    Ok(())
}

/// Per-episode scan state for the Arrow row validator.
struct EpisodeRowScan {
    episode_index: u64,
    worker_index: Option<u64>,
    auto_reset_mode: String,
    continuity: EpisodeContinuity,
    next_step_index: u64,
}

/// Validates one record batch row-by-row through the dataset-domain owner and
/// counts reset/transition rows.
fn count_rows(
    batch: &RecordBatch,
    summary: &mut ArrowIpcSummary,
    limits: &DatasetLimits,
    batch_index: usize,
) -> GymnasiumResult<usize> {
    let row_types = arrow_column::<StringArray>(batch, "row_type")?;
    let episode_indices = arrow_column::<UInt64Array>(batch, "episode_index")?;
    let step_indices = arrow_column::<UInt64Array>(batch, "step_index")?;
    let worker_indices = arrow_column::<UInt64Array>(batch, "worker_index")?;
    let auto_reset_modes = arrow_column::<StringArray>(batch, "auto_reset_mode")?;
    let reset_observation_shapes = arrow_column::<StringArray>(batch, "reset_observation_shape")?;
    let reset_observation_values = arrow_column::<StringArray>(batch, "reset_observation_values")?;
    let reset_infos = arrow_column::<StringArray>(batch, "reset_info")?;
    let rewards = arrow_column::<Float64Array>(batch, "reward")?;
    let terminations = arrow_column::<BooleanArray>(batch, "terminated")?;
    let truncations = arrow_column::<BooleanArray>(batch, "truncated")?;
    let observation_shapes = arrow_column::<StringArray>(batch, "observation_shape")?;
    let observation_values = arrow_column::<StringArray>(batch, "observation_values")?;
    let action_shapes = arrow_column::<StringArray>(batch, "action_shape")?;
    let action_values = arrow_column::<StringArray>(batch, "action_values")?;
    let final_observation_shapes = arrow_column::<StringArray>(batch, "final_observation_shape")?;
    let final_observation_values = arrow_column::<StringArray>(batch, "final_observation_values")?;
    let infos = arrow_column::<StringArray>(batch, "info")?;

    check_arrow_string_columns(
        batch,
        [
            (row_types, "row_type"),
            (auto_reset_modes, "auto_reset_mode"),
            (reset_observation_shapes, "reset_observation_shape"),
            (reset_observation_values, "reset_observation_values"),
            (reset_infos, "reset_info"),
            (observation_shapes, "observation_shape"),
            (observation_values, "observation_values"),
            (action_shapes, "action_shape"),
            (action_values, "action_values"),
            (final_observation_shapes, "final_observation_shape"),
            (final_observation_values, "final_observation_values"),
            (infos, "info"),
        ],
        limits,
        batch_index,
    )?;
    summary.num_batches = summary.num_batches.checked_add(1).ok_or_else(|| {
        arrow_limit_error(
            DatasetLimit::Batches,
            u64::try_from(limits.max_batches()).unwrap_or(u64::MAX),
            u64::MAX,
            Some(batch_index),
            None,
        )
    })?;
    summary.num_rows = summary
        .num_rows
        .checked_add(batch.num_rows())
        .ok_or_else(|| {
            arrow_limit_error(
                DatasetLimit::Rows,
                u64::try_from(limits.max_rows()).unwrap_or(u64::MAX),
                u64::MAX,
                Some(batch_index),
                None,
            )
        })?;
    let mut episode_count: u64 = 0;
    let mut current: Option<EpisodeRowScan> = None;

    for row_index in 0..batch.num_rows() {
        let mut json_budget = JsonBudget::default();
        if row_types.is_null(row_index) {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow batch {batch_index} row {row_index}: column `row_type` must not be null"
            )));
        }
        if episode_indices.is_null(row_index) {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow batch {batch_index} row {row_index}: column `episode_index` must not be null"
            )));
        }
        let episode_index = episode_indices.value(row_index);
        usize::try_from(episode_index).map_err(|_| {
            GymnasiumError::ValueError(format!(
                "Arrow batch {batch_index} row {row_index} episode_index {episode_index} does not fit in usize"
            ))
        })?;
        let worker_index =
            (!worker_indices.is_null(row_index)).then(|| worker_indices.value(row_index));
        if let Some(worker_index) = worker_index {
            usize::try_from(worker_index).map_err(|_| {
                GymnasiumError::ValueError(format!(
                    "Arrow batch {batch_index} row {row_index} worker_index {worker_index} does not fit in usize"
                ))
            })?;
        }
        let auto_reset_mode = require_utf8(
            auto_reset_modes,
            "auto_reset_mode",
            batch_index,
            row_index,
            "data",
        )?;
        validate_auto_reset_mode(auto_reset_mode, batch_index, row_index)?;

        match row_types.value(row_index) {
            "reset" => {
                if episode_index != episode_count {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow reset row {row_index} has episode_index {episode_index}, expected {episode_count}"
                    )));
                }
                if summary.num_reset_rows >= limits.max_episodes() {
                    return Err(arrow_limit_error(
                        DatasetLimit::Episodes,
                        u64::try_from(limits.max_episodes()).unwrap_or(u64::MAX),
                        u64::try_from(summary.num_reset_rows)
                            .unwrap_or(u64::MAX)
                            .saturating_add(1),
                        Some(batch_index),
                        Some(row_index),
                    ));
                }
                require_null(step_indices, "step_index", batch_index, row_index, "reset")?;
                for (column, name) in [
                    (rewards as &dyn Array, "reward"),
                    (terminations, "terminated"),
                    (truncations, "truncated"),
                    (observation_shapes, "observation_shape"),
                    (observation_values, "observation_values"),
                    (action_shapes, "action_shape"),
                    (action_values, "action_values"),
                    (final_observation_shapes, "final_observation_shape"),
                    (final_observation_values, "final_observation_values"),
                    (infos, "info"),
                ] {
                    require_null(column, name, batch_index, row_index, "reset")?;
                }
                let reset_shape = parse_tensor_columns(
                    reset_observation_shapes,
                    reset_observation_values,
                    "reset_observation_shape",
                    "reset_observation_values",
                    ArrowRowContext {
                        batch_index,
                        row_index,
                        row_type: "reset",
                        limits,
                    },
                    &mut json_budget,
                )?;
                parse_json_column::<Info>(
                    require_utf8(reset_infos, "reset_info", batch_index, row_index, "reset")?,
                    "reset_info",
                    Some(batch_index),
                    Some(row_index),
                    limits,
                    false,
                    &mut json_budget,
                )?;

                current = Some(EpisodeRowScan {
                    episode_index,
                    worker_index,
                    auto_reset_mode: auto_reset_mode.to_string(),
                    continuity: EpisodeContinuity::new(&reset_shape),
                    next_step_index: 0,
                });
                episode_count = episode_count.checked_add(1).ok_or_else(|| {
                    GymnasiumError::ValueError(format!(
                        "Arrow batch {batch_index} reset row {row_index} episode index overflow"
                    ))
                })?;
                summary.num_reset_rows =
                    summary.num_reset_rows.checked_add(1).ok_or_else(|| {
                        arrow_limit_error(
                            DatasetLimit::Episodes,
                            u64::try_from(limits.max_episodes()).unwrap_or(u64::MAX),
                            u64::MAX,
                            Some(batch_index),
                            Some(row_index),
                        )
                    })?;
            }
            "transition" => {
                let Some(scan) = current.as_mut() else {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} appears without a preceding reset row"
                    )));
                };
                if episode_index != scan.episode_index {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} has episode_index {episode_index}, expected {}",
                        scan.episode_index
                    )));
                }
                if worker_index != scan.worker_index {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} worker_index {worker_index:?} does not match the episode's reset worker_index {:?}",
                        scan.worker_index
                    )));
                }
                if auto_reset_mode != scan.auto_reset_mode {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} auto_reset_mode `{auto_reset_mode}` does not match the episode's reset auto_reset_mode `{}`",
                        scan.auto_reset_mode
                    )));
                }
                if step_indices.is_null(row_index) {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow batch {batch_index} transition row {row_index}: column `step_index` must not be null"
                    )));
                }
                let step_index = step_indices.value(row_index);
                let step_index_usize = usize::try_from(step_index).map_err(|_| {
                    GymnasiumError::ValueError(format!(
                        "Arrow batch {batch_index} row {row_index} step_index {step_index} does not fit in usize"
                    ))
                })?;
                if step_index != scan.next_step_index {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} has step_index {step_index}, expected {}",
                        scan.next_step_index
                    )));
                }
                if step_index_usize >= limits.max_transitions_per_episode() {
                    return Err(arrow_limit_error(
                        DatasetLimit::TransitionsPerEpisode,
                        u64::try_from(limits.max_transitions_per_episode()).unwrap_or(u64::MAX),
                        u64::try_from(step_index_usize)
                            .unwrap_or(u64::MAX)
                            .saturating_add(1),
                        Some(batch_index),
                        Some(row_index),
                    ));
                }
                for (column, name) in [
                    (
                        reset_observation_shapes as &dyn Array,
                        "reset_observation_shape",
                    ),
                    (reset_observation_values, "reset_observation_values"),
                    (reset_infos, "reset_info"),
                ] {
                    require_null(column, name, batch_index, row_index, "transition")?;
                }
                for (column, name) in [
                    (rewards as &dyn Array, "reward"),
                    (terminations, "terminated"),
                    (truncations, "truncated"),
                ] {
                    if column.is_null(row_index) {
                        return Err(GymnasiumError::ValueError(format!(
                            "Arrow batch {batch_index} transition row {row_index}: column `{name}` must not be null"
                        )));
                    }
                }
                let terminated = terminations.value(row_index);
                let truncated = truncations.value(row_index);
                let observation_shape = parse_tensor_columns(
                    observation_shapes,
                    observation_values,
                    "observation_shape",
                    "observation_values",
                    ArrowRowContext {
                        batch_index,
                        row_index,
                        row_type: "transition",
                        limits,
                    },
                    &mut json_budget,
                )?;
                let action_shape = parse_tensor_columns(
                    action_shapes,
                    action_values,
                    "action_shape",
                    "action_values",
                    ArrowRowContext {
                        batch_index,
                        row_index,
                        row_type: "transition",
                        limits,
                    },
                    &mut json_budget,
                )?;
                let final_observation_shape = match (
                    final_observation_shapes.is_null(row_index),
                    final_observation_values.is_null(row_index),
                ) {
                    (true, true) => None,
                    (false, false) => Some(parse_tensor_columns(
                        final_observation_shapes,
                        final_observation_values,
                        "final_observation_shape",
                        "final_observation_values",
                        ArrowRowContext {
                            batch_index,
                            row_index,
                            row_type: "transition",
                            limits,
                        },
                        &mut json_budget,
                    )?),
                    _ => {
                        return Err(GymnasiumError::ValueError(format!(
                            "Arrow transition row {row_index}: final_observation_shape and final_observation_values must be null or non-null together"
                        )));
                    }
                };
                validate_final_observation_rule(
                    terminated,
                    truncated,
                    &observation_shape,
                    final_observation_shape.as_deref(),
                )
                .map_err(|error| {
                    GymnasiumError::ValueError(format!("Arrow transition row {row_index}: {error}"))
                })?;
                scan.continuity
                    .admit_transition(
                        step_index_usize,
                        &observation_shape,
                        &action_shape,
                        terminated,
                        truncated,
                    )
                    .map_err(|error| {
                        GymnasiumError::ValueError(format!(
                            "Arrow transition row {row_index}: {error}"
                        ))
                    })?;
                parse_json_column::<Info>(
                    require_utf8(infos, "info", batch_index, row_index, "transition")?,
                    "info",
                    Some(batch_index),
                    Some(row_index),
                    limits,
                    false,
                    &mut json_budget,
                )?;
                scan.next_step_index = scan.next_step_index.checked_add(1).ok_or_else(|| {
                    GymnasiumError::ValueError(format!(
                        "Arrow batch {batch_index} row {row_index} step index overflow"
                    ))
                })?;
                summary.num_transition_rows =
                    summary.num_transition_rows.checked_add(1).ok_or_else(|| {
                        arrow_limit_error(
                            DatasetLimit::Rows,
                            u64::try_from(limits.max_rows()).unwrap_or(u64::MAX),
                            u64::MAX,
                            Some(batch_index),
                            Some(row_index),
                        )
                    })?;
            }
            other => {
                return Err(GymnasiumError::ValueError(format!(
                    "Unsupported Arrow row_type `{other}` at row {row_index}"
                )));
            }
        }
    }

    Ok(usize::try_from(episode_count).unwrap_or(usize::MAX))
}

fn required_arrow_fields() -> Vec<(&'static str, DataType, bool)> {
    vec![
        ("episode_index", DataType::UInt64, false),
        ("step_index", DataType::UInt64, true),
        ("row_type", DataType::Utf8, false),
        ("worker_index", DataType::UInt64, true),
        ("auto_reset_mode", DataType::Utf8, false),
        ("reset_observation_shape", DataType::Utf8, true),
        ("reset_observation_values", DataType::Utf8, true),
        ("reset_info", DataType::Utf8, true),
        ("reward", DataType::Float64, true),
        ("terminated", DataType::Boolean, true),
        ("truncated", DataType::Boolean, true),
        ("observation_shape", DataType::Utf8, true),
        ("observation_values", DataType::Utf8, true),
        ("action_shape", DataType::Utf8, true),
        ("action_values", DataType::Utf8, true),
        ("final_observation_shape", DataType::Utf8, true),
        ("final_observation_values", DataType::Utf8, true),
        ("info", DataType::Utf8, true),
    ]
}

fn arrow_metadata<O, A, R>(
    batch: &TrajectoryBatch<O, A, R>,
) -> GymnasiumResult<HashMap<String, String>> {
    validate_dataset_metadata_version(batch.metadata(), None)?;
    let complete_metadata = serde_json::to_string(batch.metadata()).map_err(|err| {
        GymnasiumError::ValueError(format!("Failed to serialize Arrow metadata: {err}"))
    })?;
    Ok(HashMap::from([
        (
            "gymnasium_rs.schema_version".to_string(),
            batch.metadata().schema_version().to_string(),
        ),
        (
            "gymnasium_rs.dataset_name".to_string(),
            batch.metadata().name().to_string(),
        ),
        (
            "gymnasium_rs.env_id".to_string(),
            batch.metadata().env_id().to_string(),
        ),
        (
            "gymnasium_rs.created_unix_seconds".to_string(),
            batch.metadata().created_unix_seconds().to_string(),
        ),
        (
            "gymnasium_rs.arrow_schema".to_string(),
            "experimental".to_string(),
        ),
        (
            "gymnasium_rs.dataset_metadata".to_string(),
            complete_metadata,
        ),
    ]))
}

fn auto_reset_mode_name(mode: AutoResetMode) -> &'static str {
    match mode {
        AutoResetMode::None => "none",
        AutoResetMode::NextStep => "next_step",
        AutoResetMode::SameStep => "same_step",
    }
}

/// Shared JSON budget for one Arrow row. Each payload is scanned separately so
/// no combined JSON value is materialized, while element admission covers the
/// complete row payload set.
#[derive(Default)]
struct JsonBudget {
    elements: usize,
}

/// Performs a non-materializing JSON syntax and budget scan for one Arrow
/// string payload. The subsequent serde conversion is intentionally retained
/// for the existing opaque wire schema, but only after this scan admits the
/// payload.
fn scan_json_payload(
    payload: &str,
    limits: &DatasetLimits,
    batch_index: Option<usize>,
    row_index: Option<usize>,
    column: &str,
    tensor_values: bool,
    json_budget: &mut JsonBudget,
) -> GymnasiumResult<()> {
    let mut scanner = JsonScanner {
        bytes: payload.as_bytes(),
        position: 0,
        limits,
        batch_index,
        row_index,
        column,
        elements: json_budget.elements,
    };
    scanner.skip_whitespace();
    let root_array_elements = scanner.parse_value(0, tensor_values)?;
    scanner.skip_whitespace();
    if scanner.position != scanner.bytes.len() {
        return Err(scanner.syntax_error("trailing characters after the JSON value"));
    }
    if tensor_values
        && let Some(element_count) = root_array_elements
        && element_count > limits.max_tensor_elements()
    {
        return Err(arrow_limit_error(
            DatasetLimit::TensorElements,
            u64::try_from(limits.max_tensor_elements()).unwrap_or(u64::MAX),
            u64::try_from(element_count).unwrap_or(u64::MAX),
            batch_index,
            row_index,
        ));
    }
    json_budget.elements = scanner.elements;
    Ok(())
}

struct JsonScanner<'a> {
    bytes: &'a [u8],
    position: usize,
    limits: &'a DatasetLimits,
    batch_index: Option<usize>,
    row_index: Option<usize>,
    column: &'a str,
    elements: usize,
}

impl JsonScanner<'_> {
    fn parse_value(&mut self, depth: usize, tensor_values: bool) -> GymnasiumResult<Option<usize>> {
        self.skip_whitespace();
        let Some(byte) = self.bytes.get(self.position).copied() else {
            return Err(self.syntax_error("expected a JSON value"));
        };
        match byte {
            b'{' => {
                self.parse_object(depth)?;
                Ok(None)
            }
            b'[' => self.parse_array(depth, tensor_values),
            b'"' => {
                self.parse_string()?;
                Ok(None)
            }
            b'-' | b'0'..=b'9' => {
                self.parse_number()?;
                Ok(None)
            }
            b't' => {
                self.parse_literal(b"true")?;
                Ok(None)
            }
            b'f' => {
                self.parse_literal(b"false")?;
                Ok(None)
            }
            b'n' => {
                self.parse_literal(b"null")?;
                Ok(None)
            }
            _ => Err(self.syntax_error("unexpected byte while parsing a JSON value")),
        }
    }

    fn parse_object(&mut self, parent_depth: usize) -> GymnasiumResult<()> {
        let depth = parent_depth
            .checked_add(1)
            .ok_or_else(|| self.limit_error(DatasetLimit::JsonDepth, u64::MAX, u64::MAX))?;
        self.check_limit(DatasetLimit::JsonDepth, depth, self.limits.max_json_depth())?;
        self.advance(1)?;
        self.skip_whitespace();
        if self.take_if(b'}') {
            return Ok(());
        }
        loop {
            self.bump_element()?;
            self.parse_string()?;
            self.skip_whitespace();
            self.expect_byte(b':')?;
            self.parse_value(depth, false)?;
            self.skip_whitespace();
            if self.take_if(b'}') {
                return Ok(());
            }
            self.expect_byte(b',')?;
            self.skip_whitespace();
            if self.bytes.get(self.position) == Some(&b'}') {
                return Err(self.syntax_error("trailing comma in a JSON object"));
            }
        }
    }

    fn parse_array(
        &mut self,
        parent_depth: usize,
        tensor_values: bool,
    ) -> GymnasiumResult<Option<usize>> {
        let depth = parent_depth
            .checked_add(1)
            .ok_or_else(|| self.limit_error(DatasetLimit::JsonDepth, u64::MAX, u64::MAX))?;
        self.check_limit(DatasetLimit::JsonDepth, depth, self.limits.max_json_depth())?;
        self.advance(1)?;
        self.skip_whitespace();
        let mut length = 0_usize;
        if self.take_if(b']') {
            return Ok(tensor_values.then_some(0));
        }
        loop {
            length = length.checked_add(1).ok_or_else(|| {
                self.limit_error(
                    if tensor_values {
                        DatasetLimit::TensorElements
                    } else {
                        DatasetLimit::JsonElements
                    },
                    u64::try_from(if tensor_values {
                        self.limits.max_tensor_elements()
                    } else {
                        self.limits.max_json_elements()
                    })
                    .unwrap_or(u64::MAX),
                    u64::MAX,
                )
            })?;
            if tensor_values && length > self.limits.max_tensor_elements() {
                return Err(self.limit_error(
                    DatasetLimit::TensorElements,
                    u64::try_from(self.limits.max_tensor_elements()).unwrap_or(u64::MAX),
                    u64::try_from(length).unwrap_or(u64::MAX),
                ));
            }
            self.bump_element()?;
            self.parse_value(depth, false)?;
            self.skip_whitespace();
            if self.take_if(b']') {
                return Ok(tensor_values.then_some(length));
            }
            self.expect_byte(b',')?;
            self.skip_whitespace();
            if self.bytes.get(self.position) == Some(&b']') {
                return Err(self.syntax_error("trailing comma in a JSON array"));
            }
        }
    }

    fn parse_string(&mut self) -> GymnasiumResult<()> {
        self.expect_byte(b'"')?;
        let mut decoded_bytes = 0_usize;
        loop {
            let Some(byte) = self.bytes.get(self.position).copied() else {
                return Err(self.syntax_error("unterminated JSON string"));
            };
            match byte {
                b'"' => {
                    self.advance(1)?;
                    return Ok(());
                }
                b'\\' => {
                    let escape_position = self
                        .position
                        .checked_add(1)
                        .ok_or_else(|| self.syntax_error("JSON escape position overflows"))?;
                    let Some(escape) = self.bytes.get(escape_position).copied() else {
                        return Err(self.syntax_error("unterminated JSON escape"));
                    };
                    match escape {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.advance(2)?;
                            decoded_bytes = decoded_bytes.checked_add(1).ok_or_else(|| {
                                self.limit_error(DatasetLimit::StringBytes, u64::MAX, u64::MAX)
                            })?;
                        }
                        b'u' => {
                            let first = self.parse_unicode_escape()?;
                            let decoded = match first {
                                0xd800..=0xdbff => {
                                    let pair_end =
                                        self.position.checked_add(2).ok_or_else(|| {
                                            self.syntax_error("Unicode escape position overflows")
                                        })?;
                                    if self.bytes.get(self.position..pair_end) != Some(b"\\u") {
                                        return Err(
                                            self.syntax_error("unpaired leading Unicode surrogate")
                                        );
                                    }
                                    let second = self.parse_unicode_escape()?;
                                    if !(0xdc00..=0xdfff).contains(&second) {
                                        return Err(
                                            self.syntax_error("invalid Unicode surrogate pair")
                                        );
                                    }
                                    4
                                }
                                0xdc00..=0xdfff => {
                                    return Err(
                                        self.syntax_error("unpaired trailing Unicode surrogate")
                                    );
                                }
                                scalar => {
                                    let character =
                                        char::from_u32(u32::from(scalar)).ok_or_else(|| {
                                            self.syntax_error("invalid Unicode escape")
                                        })?;
                                    character.len_utf8()
                                }
                            };
                            decoded_bytes =
                                decoded_bytes.checked_add(decoded).ok_or_else(|| {
                                    self.limit_error(DatasetLimit::StringBytes, u64::MAX, u64::MAX)
                                })?;
                        }
                        _ => return Err(self.syntax_error("unsupported JSON escape")),
                    }
                }
                byte if byte < 0x20 => {
                    return Err(self.syntax_error("control byte in JSON string"));
                }
                _ => {
                    let character_len = self.utf8_character_len()?;
                    self.advance(character_len)?;
                    decoded_bytes = decoded_bytes.checked_add(character_len).ok_or_else(|| {
                        self.limit_error(DatasetLimit::StringBytes, u64::MAX, u64::MAX)
                    })?;
                }
            }
            if decoded_bytes > self.limits.max_string_bytes() {
                return Err(self.limit_error(
                    DatasetLimit::StringBytes,
                    u64::try_from(self.limits.max_string_bytes()).unwrap_or(u64::MAX),
                    u64::try_from(decoded_bytes).unwrap_or(u64::MAX),
                ));
            }
        }
    }

    fn utf8_character_len(&self) -> GymnasiumResult<usize> {
        let Some(first) = self.bytes.get(self.position).copied() else {
            return Err(self.syntax_error("invalid UTF-8 in JSON string"));
        };
        let length = match first {
            0x00..=0x7f => 1,
            0xc2..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf4 => 4,
            _ => return Err(self.syntax_error("invalid UTF-8 in JSON string")),
        };
        let end = self
            .position
            .checked_add(length)
            .ok_or_else(|| self.syntax_error("UTF-8 character position overflows"))?;
        let character = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| self.syntax_error("incomplete UTF-8 character in JSON string"))?;
        if std::str::from_utf8(character).is_err() {
            return Err(self.syntax_error("invalid UTF-8 in JSON string"));
        }
        Ok(length)
    }

    fn parse_unicode_escape(&mut self) -> GymnasiumResult<u16> {
        self.expect_byte(b'\\')?;
        self.expect_byte(b'u')?;
        let start = self.position;
        let end = start
            .checked_add(4)
            .ok_or_else(|| self.syntax_error("Unicode escape overflows"))?;
        let digits = self
            .bytes
            .get(start..end)
            .ok_or_else(|| self.syntax_error("incomplete Unicode escape"))?;
        let mut value = 0_u16;
        for digit in digits {
            value = value
                .checked_mul(16)
                .and_then(|value| value.checked_add(hex_value(*digit)?))
                .ok_or_else(|| self.syntax_error("invalid Unicode escape"))?;
        }
        self.position = end;
        Ok(value)
    }

    fn parse_number(&mut self) -> GymnasiumResult<()> {
        self.take_if(b'-');
        if self.take_if(b'0') {
            if matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
                return Err(self.syntax_error("leading zero in JSON number"));
            }
        } else {
            self.take_digits()?;
        }
        if self.take_if(b'.') {
            self.take_digits()?;
        }
        if matches!(self.bytes.get(self.position), Some(b'e' | b'E')) {
            self.advance(1)?;
            if matches!(self.bytes.get(self.position), Some(b'+' | b'-')) {
                self.advance(1)?;
            }
            self.take_digits()?;
        }
        Ok(())
    }

    fn take_digits(&mut self) -> GymnasiumResult<()> {
        let start = self.position;
        while matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
            self.advance(1)?;
        }
        if start == self.position {
            return Err(self.syntax_error("expected digits in JSON number"));
        }
        Ok(())
    }

    fn parse_literal(&mut self, literal: &[u8]) -> GymnasiumResult<()> {
        let end = self
            .position
            .checked_add(literal.len())
            .ok_or_else(|| self.syntax_error("JSON literal overflows"))?;
        if self.bytes.get(self.position..end) != Some(literal) {
            return Err(self.syntax_error("invalid JSON literal"));
        }
        self.position = end;
        Ok(())
    }

    fn bump_element(&mut self) -> GymnasiumResult<()> {
        let next = self.elements.checked_add(1).ok_or_else(|| {
            self.limit_error(
                DatasetLimit::JsonElements,
                u64::try_from(self.limits.max_json_elements()).unwrap_or(u64::MAX),
                u64::MAX,
            )
        })?;
        if next > self.limits.max_json_elements() {
            return Err(self.limit_error(
                DatasetLimit::JsonElements,
                u64::try_from(self.limits.max_json_elements()).unwrap_or(u64::MAX),
                u64::try_from(next).unwrap_or(u64::MAX),
            ));
        }
        self.elements = next;
        Ok(())
    }

    fn check_limit(
        &self,
        resource: DatasetLimit,
        observed: usize,
        limit: usize,
    ) -> GymnasiumResult<()> {
        if observed > limit {
            return Err(self.limit_error(
                resource,
                u64::try_from(limit).unwrap_or(u64::MAX),
                u64::try_from(observed).unwrap_or(u64::MAX),
            ));
        }
        Ok(())
    }

    fn limit_error(&self, resource: DatasetLimit, limit: u64, observed: u64) -> GymnasiumError {
        arrow_limit_error(resource, limit, observed, self.batch_index, self.row_index)
    }

    fn syntax_error(&self, message: &str) -> GymnasiumError {
        let location = match (self.batch_index, self.row_index) {
            (Some(batch_index), Some(row_index)) => {
                format!("Arrow batch {batch_index} row {row_index}")
            }
            (Some(batch_index), None) => format!("Arrow batch {batch_index}"),
            _ => "Arrow".to_string(),
        };
        GymnasiumError::ValueError(format!(
            "{location} column `{}`: invalid JSON at byte {}: {message}",
            self.column, self.position
        ))
    }

    fn expect_byte(&mut self, expected: u8) -> GymnasiumResult<()> {
        if self.take_if(expected) {
            Ok(())
        } else {
            Err(self.syntax_error("unexpected byte"))
        }
    }

    fn skip_whitespace(&mut self) {
        while matches!(
            self.bytes.get(self.position),
            Some(b' ' | b'\n' | b'\r' | b'\t')
        ) {
            self.position = self.position.saturating_add(1);
        }
    }

    fn take_if(&mut self, expected: u8) -> bool {
        if self.bytes.get(self.position) == Some(&expected) {
            self.position = self.position.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn advance(&mut self, amount: usize) -> GymnasiumResult<()> {
        self.position = self
            .position
            .checked_add(amount)
            .ok_or_else(|| self.syntax_error("JSON position overflows"))?;
        Ok(())
    }
}

fn hex_value(digit: u8) -> Option<u16> {
    match digit {
        b'0'..=b'9' => Some(u16::from(digit - b'0')),
        b'a'..=b'f' => Some(u16::from(digit - b'a' + 10)),
        b'A'..=b'F' => Some(u16::from(digit - b'A' + 10)),
        _ => None,
    }
}

#[cfg(test)]
mod publication_tests {
    use super::*;

    fn durability_unknown(path: &Path) -> GymnasiumError {
        GymnasiumError::DatasetPublicationDurabilityUnknown {
            path: path.to_path_buf(),
            source: Box::new(GymnasiumError::IoError(std::io::Error::other(
                "injected parent-directory sync failure",
            ))),
        }
    }

    /// Counting tensor values keeps `Vec<serde_json::Value>`'s verdict and error text for every
    /// payload, including a number the scanner admits but `serde_json` refuses.
    #[test]
    fn json_array_length_matches_deserializing_the_values() {
        for payload in [
            "[]",
            "[1, -2.5, true, null]",
            r#"["a", [1, [2]], {"k": 3}]"#,
            "[1e999]",
            "[1, 1e999]",
            "{}",
            "1",
            "[1,]",
            "[1] [2]",
        ] {
            let counted = serde_json::from_str::<JsonArrayLen>(payload)
                .map(|len| len.0)
                .map_err(|error| error.to_string());
            let values = serde_json::from_str::<Vec<serde_json::Value>>(payload)
                .map(|values| values.len())
                .map_err(|error| error.to_string());
            assert_eq!(counted, values, "{payload}");
        }
    }

    /// A JSON column holds exactly the text and nulls of `StringArray` built from one
    /// `serde_json::to_string` per cell, and keeps `string_column`'s byte accounting.
    #[test]
    fn a_json_column_matches_a_string_array_of_serialized_cells() {
        let cells = [
            Some(vec![1.5_f64, -0.0]),
            None,
            Some(Vec::new()),
            Some(vec![1e300]),
        ];
        let mut column = JsonColumn::new("info", cells.len(), ARROW_UTF8_MAX_COLUMN_BYTES);
        let mut scratch = Vec::new();
        for cell in &cells {
            match cell {
                Some(values) => column.push_json(values, &mut scratch).unwrap(),
                None => column.push_null(),
            }
        }
        let expected = cells
            .iter()
            .map(|cell| {
                cell.as_ref()
                    .map(|values| serde_json::to_string(values).unwrap())
            })
            .collect::<StringArray>();
        assert_eq!(column.finish().unwrap().to_data(), expected.to_data());

        // `"abc"` and `"de"` total 9 bytes: a 9-byte limit holds them and 8 refuses the column,
        // but only at `finish`, after every cell has serialized.
        for (max_bytes, fits) in [(9, true), (8, false)] {
            let mut column = JsonColumn::new("info", 2, max_bytes);
            column.push_json("abc", &mut scratch).unwrap();
            column.push_json("de", &mut scratch).unwrap();
            let error = column
                .push_json(f64::NAN, &mut scratch)
                .unwrap_err()
                .to_string();
            assert!(error.contains("Failed to serialize Arrow field"), "{error}");
            match column.finish() {
                Ok(array) => assert!(fits && array.len() == 2),
                Err(error) => {
                    assert!(!fits);
                    assert!(
                        error.to_string().contains("`info` column exceeds"),
                        "{error}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_string_column_past_the_offset_range_is_an_error_not_a_panic() {
        let values = [Some("abc".to_string()), None, Some("de".to_string())];
        assert_eq!(string_column("info", values.clone(), 5).unwrap().len(), 3);
        let error = string_column("info", values, 4).unwrap_err();
        assert!(
            error.to_string().contains("`info` column exceeds"),
            "{error}"
        );
    }

    #[test]
    fn first_durability_unknown_output_is_reported_as_published() {
        let path = PathBuf::from("first.jsonl");
        let error = aggregate_dataset_publication_error(
            Vec::new(),
            Some(path.clone()),
            durability_unknown(&path),
        );

        match error {
            GymnasiumError::DatasetPublicationError {
                published_paths,
                failed_path,
                source,
            } => {
                assert_eq!(published_paths, vec![path.clone()]);
                assert!(failed_path.is_none());
                match *source {
                    GymnasiumError::DatasetPublicationDurabilityUnknown {
                        path: source_path,
                        ..
                    } => assert_eq!(source_path, path),
                    other => panic!("expected durability-unknown source, got {other:?}"),
                }
            }
            other => panic!("expected structured publication error, got {other:?}"),
        }
    }

    #[test]
    fn later_durability_unknown_output_preserves_prior_and_current_paths() {
        let first = PathBuf::from("first.jsonl");
        let later = PathBuf::from("later.arrow");
        let error = aggregate_dataset_publication_error(
            vec![first.clone()],
            Some(later.clone()),
            durability_unknown(&later),
        );

        match error {
            GymnasiumError::DatasetPublicationError {
                published_paths,
                failed_path,
                source,
            } => {
                assert_eq!(published_paths, vec![first, later.clone()]);
                assert!(failed_path.is_none());
                match *source {
                    GymnasiumError::DatasetPublicationDurabilityUnknown {
                        path: source_path,
                        ..
                    } => assert_eq!(source_path, later),
                    other => panic!("expected durability-unknown source, got {other:?}"),
                }
            }
            other => panic!("expected structured publication error, got {other:?}"),
        }
    }

    #[test]
    fn ordinary_failure_keeps_failed_path_out_of_published_paths() {
        let first = PathBuf::from("first.jsonl");
        let later = PathBuf::from("later.arrow");
        let error = aggregate_dataset_publication_error(
            vec![first.clone()],
            Some(later.clone()),
            GymnasiumError::ValueError("injected Arrow failure".to_string()),
        );

        match error {
            GymnasiumError::DatasetPublicationError {
                published_paths,
                failed_path,
                source,
            } => {
                assert_eq!(published_paths, vec![first]);
                assert_eq!(failed_path, Some(later));
                assert!(matches!(*source, GymnasiumError::ValueError(_)));
            }
            other => panic!("expected structured publication error, got {other:?}"),
        }
    }
}
