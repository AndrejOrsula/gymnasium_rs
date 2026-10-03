//! Pre-decode Arrow IPC framing checks: footer, schema, block spans, and
//! record-batch descriptors are validated before Arrow decodes any array.

use super::arrow_limit_error;
use super::schema::{COLUMNS, ColumnType, validate_ipc_metadata_entries, validate_ipc_schema};
use crate::dataset::{DatasetLimits, limits::to_u64_saturating};
use crate::{DatasetLimit, GymnasiumError, GymnasiumResult};
use arrow_ipc::reader::read_footer_length;
use std::{fs::File, io::Read};

#[derive(Debug)]
pub(super) struct ArrowPreflight {
    pub(super) headers: Vec<ArrowBatchHeader>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ArrowBatchHeader {
    pub(super) row_count: usize,
}

pub(super) fn read_arrow_snapshot(file: File, file_len: u64) -> GymnasiumResult<Vec<u8>> {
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

pub(super) fn catch_arrow_dependency<T, F>(operation: &str, call: F) -> GymnasiumResult<T>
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

pub(super) fn arrow_dependency_error(
    operation: &str,
    error: impl std::fmt::Display,
) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Arrow dependency failed while {operation}: {error}"
    ))
}

pub(super) fn check_arrow_total_bytes(
    file_len: u64,
    limits: &DatasetLimits,
) -> GymnasiumResult<()> {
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
/// and physical descriptor layout before [`FileReader`](arrow_ipc::reader::FileReader) sees the snapshot.
pub(super) fn preflight_arrow_file(
    data: &[u8],
    limits: &DatasetLimits,
) -> GymnasiumResult<ArrowPreflight> {
    let file_len = to_u64_saturating(data.len());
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
    let footer_len_u64 = to_u64_saturating(footer_len);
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
            to_u64_saturating(limits.max_batches()),
            to_u64_saturating(blocks.len()),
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
                to_u64_saturating(limits.max_rows()),
                u64::MAX,
                Some(batch_index),
                None,
            )
        })?;
        if next_total_rows > limits.max_rows() {
            return Err(arrow_limit_error(
                DatasetLimit::Rows,
                to_u64_saturating(limits.max_rows()),
                to_u64_saturating(next_total_rows),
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
    if nodes.len() != COLUMNS.len() {
        return Err(arrow_block_error(
            batch_index,
            format!(
                "record-batch has {} field nodes, expected {}",
                nodes.len(),
                COLUMNS.len()
            ),
        ));
    }
    let expected_buffer_count: usize = COLUMNS.iter().map(|column| column.ty.buffer_count()).sum();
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
    for (field_index, column) in COLUMNS.iter().enumerate() {
        let field_name = column.name;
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
        if !column.nullable && null_count != 0 {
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

        match column.ty {
            ColumnType::UInt64 => {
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
            ColumnType::Float64 => {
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
            ColumnType::Boolean => {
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
            ColumnType::Utf8 => {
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
