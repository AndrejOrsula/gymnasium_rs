use super::writer::{
    AtomicFilePublisher, TrajectoryWriter, fail_transactional_writer, finish_buffered_writer,
    validate_direct_output_path,
};
use super::{
    DatasetLimits, DatasetMetadata, Episode, TrajectoryBatch, finite_json::Finite,
    validate_dataset_metadata_version,
};
use crate::{DatasetLimit, DatasetLimitLocation, GymnasiumError, GymnasiumResult};
use std::{
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

pub struct JsonlTrajectoryWriter<W: Write> {
    writer: Option<BufWriter<W>>,
    needs_separator: bool,
    publisher: Option<AtomicFilePublisher>,
    limits: DatasetLimits,
    /// Most serialized bytes of one batch kept from its check for its write; see
    /// [`STAGED_BATCH_BYTES`].
    staged_batch_bytes: usize,
}

/// A batch whose serialized records fit in this many bytes is written from the lines its
/// pre-write check produced, so it is serialized once. A larger batch is serialized again,
/// record by record, while it is written, so memory stays near one record rather than growing
/// with the batch.
const STAGED_BATCH_BYTES: usize = 64 * 1024 * 1024;

/// Streaming reader for batches written by [`JsonlTrajectoryWriter`].
///
/// Appended files are returned one batch at a time. Physical blank lines are
/// ignored but still count toward line-numbered diagnostics. Any error returned
/// by [`Self::next_record`] or [`Self::next_batch`] terminally invalidates this
/// reader. Later reads fail without consuming more input or buffered lookahead;
/// a rejected header or record cannot admit subsequent episodes under an invalid
/// batch context. The first error retains its original details and location.
/// Use [`Self::into_inner`] for inspection or explicit reader reconstruction.
pub struct JsonlTrajectoryReader<B: BufRead> {
    reader: B,
    line: Vec<u8>,
    line_number: usize,
    byte_offset: u64,
    record_count: usize,
    episode_count: usize,
    limits: DatasetLimits,
    saw_metadata: bool,
    read_failure: Option<JsonlReadFailure>,
    pending_metadata: Option<(DatasetMetadata, JsonlRecordLocation)>,
}

enum JsonlReadFailure {
    Physical,
    Record,
}

/// Physical location of one record inside a trajectory JSONL stream.
///
/// Locations let lazily-indexing consumers re-read a single record later via
/// [`JsonlTrajectoryRecord::parse_line`] without keeping the decoded payload
/// in memory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JsonlRecordLocation {
    line_number: usize,
    byte_offset: u64,
    byte_len: usize,
}

impl JsonlRecordLocation {
    /// One-based physical line number of the record.
    #[must_use]
    pub const fn line_number(&self) -> usize {
        self.line_number
    }

    /// Byte offset of the record's line start within the stream.
    #[must_use]
    pub const fn byte_offset(&self) -> u64 {
        self.byte_offset
    }

    /// Length in bytes of the record's physical line, including its newline.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }
}

/// One decoded record returned by [`JsonlTrajectoryReader::next_record`].
#[derive(Clone, Debug, PartialEq)]
pub enum JsonlTrajectoryRecord<O, A, R> {
    Metadata(DatasetMetadata),
    Episode(Episode<O, A, R>),
}

/// A decoded record paired with its physical location.
type LocatedJsonlRecord<O, A, R> = (JsonlRecordLocation, JsonlTrajectoryRecord<O, A, R>);

/// A raw wire record paired with its physical location.
type LocatedRawRecord<O, A, R> = (
    JsonlRecordLocation,
    JsonlRecord<DatasetMetadata, Episode<O, A, R>>,
);

impl<O, A, R> JsonlTrajectoryRecord<O, A, R>
where
    O: serde::de::DeserializeOwned,
    A: serde::de::DeserializeOwned,
    R: serde::de::DeserializeOwned,
{
    /// Parses one physical record line previously located by
    /// [`JsonlTrajectoryReader::next_record`].
    ///
    /// This is the re-read seam for lazily-indexed consumers; it validates the
    /// record payload (including metadata schema versions) but cannot enforce
    /// stream-order rules for a single line.
    pub fn parse_line(line: &str) -> GymnasiumResult<Self> {
        Self::parse_line_with_limits(line, DatasetLimits::default())
    }

    /// Parses one record after applying the supplied resource budget.
    ///
    /// A non-materializing lexical preflight runs before `serde_json` so line,
    /// nesting, aggregate-element, tensor-element, and string budgets reject
    /// hostile input before typed vectors or strings are allocated. The record
    /// and episode budgets apply to this one record as well as to streams. The
    /// final typed deserializer still allocates the accepted payload, bounded
    /// by the configured record and structural budgets; custom `O`, `A`, or
    /// `R` deserializers may impose additional allocations outside this
    /// contract.
    pub fn parse_line_with_limits(
        line: &str,
        limits: impl Into<DatasetLimits>,
    ) -> GymnasiumResult<Self> {
        let limits = limits.into();
        let preflight = preflight_json(line, &limits, None)?;
        check_single_record_limits(preflight.kind, &limits)?;
        let record = serde_json::from_str::<JsonlRecord<DatasetMetadata, Episode<O, A, R>>>(line)
            .map_err(|err| {
            GymnasiumError::ValueError(format!("Failed to deserialize trajectory record: {err}"))
        })?;
        Ok(match record {
            JsonlRecord::Metadata(metadata) => {
                validate_dataset_metadata_version(&metadata, None)?;
                Self::Metadata(metadata)
            }
            JsonlRecord::Episode(episode) => Self::Episode(episode),
        })
    }
}

impl JsonlTrajectoryWriter<File> {
    pub fn create(path: impl AsRef<Path>) -> GymnasiumResult<Self> {
        let (writer, publisher) = AtomicFilePublisher::create(path)?;
        Ok(Self {
            writer: Some(BufWriter::new(writer)),
            needs_separator: false,
            publisher: Some(publisher),
            limits: DatasetLimits::default(),
            staged_batch_bytes: STAGED_BATCH_BYTES,
        })
    }

    /// Opens a direct append stream.
    ///
    /// Append mode is intentionally non-transactional: bytes become visible
    /// as they are flushed, and this writer makes no atomic-publication or
    /// crash-durability guarantee. The destination parent must already be a
    /// trusted, stable, pre-existing real directory, and final symlink/reparse
    /// targets (including symlink ancestors) are rejected before opening it.
    /// The same platform-specific missing-name alias policy as transactional
    /// writers applies.
    pub fn append(path: impl AsRef<Path>) -> GymnasiumResult<Self> {
        let path = validate_direct_output_path(path.as_ref())?;
        let writer = OpenOptions::new().create(true).append(true).open(&path)?;
        let needs_separator = writer.metadata()?.len() > 0;
        Ok(Self {
            writer: Some(BufWriter::new(writer)),
            needs_separator,
            publisher: None,
            limits: DatasetLimits::default(),
            staged_batch_bytes: STAGED_BATCH_BYTES,
        })
    }
}

impl<W> JsonlTrajectoryWriter<W>
where
    W: Write,
{
    #[must_use]
    pub fn new(writer: W) -> Self {
        Self {
            writer: Some(BufWriter::new(writer)),
            needs_separator: false,
            publisher: None,
            limits: DatasetLimits::default(),
            staged_batch_bytes: STAGED_BATCH_BYTES,
        }
    }

    /// Sets the per-record budget every written record must satisfy.
    ///
    /// The writer refuses, before writing any byte of the batch, a record that
    /// a reader with these limits would refuse, so a successful write never
    /// publishes a record the matching reader cannot read. The default is
    /// [`DatasetLimits::default`], the default reader budget; a caller writing
    /// larger records widens both sides together. Stream-wide budgets (total
    /// bytes, record and episode counts) depend on the whole file and remain
    /// the reader's to enforce.
    #[must_use]
    pub fn with_limits(mut self, limits: impl Into<DatasetLimits>) -> Self {
        self.limits = limits.into();
        self
    }

    pub fn write_batch<O, A, R>(&mut self, batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<()>
    where
        O: serde::Serialize,
        A: serde::Serialize,
        R: serde::Serialize,
    {
        let mut wrote_bytes = false;
        let result = (|| {
            validate_dataset_metadata_version(batch.metadata(), None)?;
            let writer = self.writer.as_mut().ok_or_else(|| {
                GymnasiumError::ValueError(
                    "Cannot write a trajectory batch after the writer finished".to_string(),
                )
            })?;

            let records = std::iter::once((
                JsonlRecord::<&DatasetMetadata, &Episode<O, A, R>>::Metadata(batch.metadata()),
                "metadata",
            ))
            .chain(
                batch
                    .episodes()
                    .iter()
                    .map(|episode| (JsonlRecord::Episode(episode), "episode")),
            )
            .collect::<Vec<_>>();

            // Serialize every record into a bounded buffer and run the
            // reader's preflight on it. A refused value, such as a non-finite
            // float, or a record the reader's budget would refuse, then fails
            // the batch before any byte reaches the output, so a direct stream
            // never holds a partial line. The checked lines are kept for the
            // write while the batch stays within `staged_batch_bytes`.
            let mut staged = Some(Vec::with_capacity(records.len()));
            let mut staged_bytes = 0_usize;
            for (record, what) in &records {
                let line = serialize_checked_record(record, &self.limits, what)?;
                staged_bytes = staged_bytes.saturating_add(line.len());
                if staged_bytes > self.staged_batch_bytes {
                    staged = None;
                }
                if let Some(lines) = staged.as_mut() {
                    lines.push(line);
                }
            }

            wrote_bytes = true;
            if self.needs_separator {
                // Blank lines are format-valid and ignored by the reader. Writing
                // one unconditional separator preserves append-only permissions
                // while preventing two JSON records from sharing a physical line.
                writer.write_all(b"\n")?;
                self.needs_separator = false;
            }
            if let Some(lines) = staged {
                for line in lines {
                    writer.write_all(&line)?;
                }
            } else {
                // The same serializer as the check, so the bytes are the ones it accepted.
                let mut line = Vec::new();
                for (record, what) in &records {
                    line.clear();
                    serde_json::to_writer(&mut line, &Finite(record)).map_err(|err| {
                        GymnasiumError::ValueError(format!("Failed to serialize {what}: {err}"))
                    })?;
                    line.push(b'\n');
                    writer.write_all(&line)?;
                }
            }

            writer.flush()?;
            Ok(())
        })();

        match result {
            Ok(()) => {
                tracing::debug!(
                    format = "jsonl",
                    episode_count = batch.len(),
                    "trajectory batch write completed"
                );
                Ok(())
            }
            Err(error) if wrote_bytes && self.publisher.is_none() => {
                // A direct stream may now end inside a record. Discard the
                // unflushed tail and refuse later batches rather than append
                // records the reader could never reach.
                if let Some(writer) = self.writer.take() {
                    drop(writer.into_parts());
                }
                let note = "the output may end in a partial record and the writer is closed";
                Err(match error {
                    // An I/O failure keeps its type, so callers can still match on it.
                    GymnasiumError::IoError(io) => GymnasiumError::IoError(std::io::Error::new(
                        io.kind(),
                        format!("{io}; {note}"),
                    )),
                    other => GymnasiumError::ValueError(format!("{other}; {note}")),
                })
            }
            Err(error) => Err(fail_transactional_writer(
                &mut self.writer,
                &mut self.publisher,
                error,
            )),
        }
    }
}

impl<W> JsonlTrajectoryWriter<W>
where
    W: Write,
{
    pub fn finish(&mut self) -> GymnasiumResult<()> {
        finish_buffered_writer(&mut self.writer, &mut self.publisher)
    }
}

impl<W, O, A, R> TrajectoryWriter<O, A, R> for JsonlTrajectoryWriter<W>
where
    W: Write,
    O: serde::Serialize,
    A: serde::Serialize,
    R: serde::Serialize,
{
    fn write_batch(&mut self, batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<()> {
        JsonlTrajectoryWriter::write_batch(self, batch)
    }

    fn finish(&mut self) -> GymnasiumResult<()> {
        JsonlTrajectoryWriter::finish(self)
    }
}

impl JsonlTrajectoryReader<BufReader<File>> {
    /// Opens a trajectory JSONL file for buffered streaming reads.
    pub fn open(path: impl AsRef<Path>) -> GymnasiumResult<Self> {
        Self::open_with_limits(path, DatasetLimits::default())
    }

    /// Opens a trajectory JSONL file with an explicit resource budget.
    pub fn open_with_limits(
        path: impl AsRef<Path>,
        limits: impl Into<DatasetLimits>,
    ) -> GymnasiumResult<Self> {
        Ok(Self::new_with_limits(
            BufReader::new(File::open(path)?),
            limits,
        ))
    }
}

impl<B> JsonlTrajectoryReader<B>
where
    B: BufRead,
{
    /// Wraps an existing buffered reader at physical line one.
    #[must_use]
    pub fn new(reader: B) -> Self {
        Self::new_with_limits(reader, DatasetLimits::default())
    }

    /// Wraps an existing buffered reader with an explicit resource budget.
    ///
    /// Physical lines are copied in bounded chunks using [`BufRead::fill_buf`]
    /// and [`BufRead::consume`], so a line over the configured record limit is
    /// rejected before the rest of that line is materialized.
    #[must_use]
    pub fn new_with_limits(reader: B, limits: impl Into<DatasetLimits>) -> Self {
        Self {
            reader,
            line: Vec::new(),
            line_number: 0,
            byte_offset: 0,
            record_count: 0,
            episode_count: 0,
            limits: limits.into(),
            saw_metadata: false,
            read_failure: None,
            pending_metadata: None,
        }
    }

    /// Replaces this reader's resource budget without clearing a previous read failure.
    #[must_use]
    pub fn with_limits(mut self, limits: impl Into<DatasetLimits>) -> Self {
        self.limits = limits.into();
        self
    }

    /// Returns the budget used by this reader.
    #[must_use]
    pub const fn limits(&self) -> &DatasetLimits {
        &self.limits
    }

    /// Returns the underlying reader, discarding any buffered lookahead
    /// record.
    #[must_use]
    pub fn into_inner(self) -> B {
        self.reader
    }

    /// Reads the next non-blank record together with its physical location.
    fn read_raw_record<O, A, R>(&mut self) -> GymnasiumResult<Option<LocatedRawRecord<O, A, R>>>
    where
        O: serde::de::DeserializeOwned,
        A: serde::de::DeserializeOwned,
        R: serde::de::DeserializeOwned,
    {
        loop {
            let physical_line = self.read_physical_line().inspect_err(|_| {
                self.read_failure = Some(JsonlReadFailure::Physical);
            })?;
            let Some((byte_offset, byte_len)) = physical_line else {
                return Ok(None);
            };
            let line_number = self.line_number;
            let line = std::str::from_utf8(&self.line).map_err(|err| {
                GymnasiumError::ValueError(format!(
                    "Failed to decode trajectory record at line {line_number} as UTF-8: {err}"
                ))
            })?;
            if line.trim().is_empty() {
                continue;
            }

            check_count(
                DatasetLimit::Records,
                self.record_count,
                self.limits.max_records(),
                line_number,
            )?;
            self.record_count = self.record_count.checked_add(1).ok_or_else(|| {
                limit_error(DatasetLimit::Records, u64::MAX, u64::MAX, Some(line_number))
            })?;

            let preflight = preflight_json(line, &self.limits, Some(line_number))?;
            if preflight.kind == JsonlRecordKind::Episode {
                check_count(
                    DatasetLimit::Episodes,
                    self.episode_count,
                    self.limits.max_episodes(),
                    line_number,
                )?;
                self.episode_count = self.episode_count.checked_add(1).ok_or_else(|| {
                    limit_error(
                        DatasetLimit::Episodes,
                        u64::MAX,
                        u64::MAX,
                        Some(line_number),
                    )
                })?;
            }

            let record =
                serde_json::from_str::<JsonlRecord<DatasetMetadata, Episode<O, A, R>>>(line)
                    .map_err(|err| {
                        GymnasiumError::ValueError(format!(
                            "Failed to deserialize trajectory record at line {}: {err}",
                            self.line_number
                        ))
                    })?;
            if matches!(record, JsonlRecord::Metadata(_)) {
                self.saw_metadata = true;
            }
            return Ok(Some((
                JsonlRecordLocation {
                    line_number: self.line_number,
                    byte_offset,
                    byte_len,
                },
                record,
            )));
        }
    }

    /// Reads the next appended trajectory batch.
    ///
    /// A metadata record starts a batch and the next metadata record starts the
    /// following batch. EOF returns the active final batch once, then `None`.
    /// A returned error prevents all further record or batch reads on this reader.
    pub fn next_batch<O, A, R>(&mut self) -> GymnasiumResult<Option<TrajectoryBatch<O, A, R>>>
    where
        O: serde::de::DeserializeOwned,
        A: serde::de::DeserializeOwned,
        R: serde::de::DeserializeOwned,
    {
        self.read_admitted(Self::next_batch_inner)
    }

    fn next_batch_inner<O, A, R>(&mut self) -> GymnasiumResult<Option<TrajectoryBatch<O, A, R>>>
    where
        O: serde::de::DeserializeOwned,
        A: serde::de::DeserializeOwned,
        R: serde::de::DeserializeOwned,
    {
        let mut metadata = match self.pending_metadata.take() {
            Some((metadata, location)) => {
                validate_jsonl_metadata(&metadata, location.line_number())?;
                Some(metadata)
            }
            None => None,
        };
        let mut episodes = Vec::new();

        loop {
            let Some((location, record)) = self.read_raw_record::<O, A, R>()? else {
                let batch = metadata.map(|metadata| TrajectoryBatch::new(metadata, episodes));
                if let Some(batch) = batch.as_ref() {
                    log_batch_read(batch);
                }
                return Ok(batch);
            };

            match record {
                JsonlRecord::Metadata(next_metadata) => {
                    if let Some(current_metadata) = metadata.take() {
                        self.pending_metadata = Some((next_metadata, location));
                        let batch = TrajectoryBatch::new(current_metadata, episodes);
                        log_batch_read(&batch);
                        return Ok(Some(batch));
                    }
                    validate_jsonl_metadata(&next_metadata, location.line_number())?;
                    metadata = Some(next_metadata);
                }
                JsonlRecord::Episode(episode) => {
                    if metadata.is_none() {
                        return Err(GymnasiumError::ValueError(format!(
                            "Trajectory episode at line {} appeared before metadata",
                            location.line_number()
                        )));
                    }
                    episodes.push(episode);
                }
            }
        }
    }

    /// Streams one validated record at a time together with its physical
    /// location.
    ///
    /// Episodes must follow a metadata record and metadata schema versions are
    /// validated when the record is returned. Lazily-indexing consumers keep
    /// the locations and later re-read individual records through
    /// [`JsonlTrajectoryRecord::parse_line`].
    /// A returned error prevents all further record or batch reads on this reader.
    pub fn next_record<O, A, R>(&mut self) -> GymnasiumResult<Option<LocatedJsonlRecord<O, A, R>>>
    where
        O: serde::de::DeserializeOwned,
        A: serde::de::DeserializeOwned,
        R: serde::de::DeserializeOwned,
    {
        self.read_admitted(Self::next_record_inner)
    }

    fn next_record_inner<O, A, R>(&mut self) -> GymnasiumResult<Option<LocatedJsonlRecord<O, A, R>>>
    where
        O: serde::de::DeserializeOwned,
        A: serde::de::DeserializeOwned,
        R: serde::de::DeserializeOwned,
    {
        if let Some((metadata, location)) = self.pending_metadata.take() {
            validate_jsonl_metadata(&metadata, location.line_number())?;
            return Ok(Some((location, JsonlTrajectoryRecord::Metadata(metadata))));
        }

        match self.read_raw_record()? {
            None => Ok(None),
            Some((location, JsonlRecord::Metadata(metadata))) => {
                validate_jsonl_metadata(&metadata, location.line_number())?;
                Ok(Some((location, JsonlTrajectoryRecord::Metadata(metadata))))
            }
            Some((location, JsonlRecord::Episode(episode))) => {
                if !self.saw_metadata {
                    return Err(GymnasiumError::ValueError(format!(
                        "Trajectory episode at line {} appeared before metadata",
                        location.line_number()
                    )));
                }
                Ok(Some((location, JsonlTrajectoryRecord::Episode(episode))))
            }
        }
    }

    /// Both public read doors share terminal admission, including pending metadata validation.
    fn read_admitted<T>(
        &mut self,
        read: impl FnOnce(&mut Self) -> GymnasiumResult<T>,
    ) -> GymnasiumResult<T> {
        let message = match self.read_failure {
            Some(JsonlReadFailure::Physical) => {
                "JSONL reader cannot continue after a physical input error"
            }
            Some(JsonlReadFailure::Record) => {
                "JSONL reader cannot continue after a record input error"
            }
            None => {
                return read(self).inspect_err(|_| {
                    self.read_failure.get_or_insert(JsonlReadFailure::Record);
                });
            }
        };
        Err(GymnasiumError::ValueError(message.to_owned()))
    }

    fn read_physical_line(&mut self) -> GymnasiumResult<Option<(u64, usize)>> {
        self.line.clear();
        let byte_offset = self.byte_offset;
        loop {
            let (take, has_newline, next_line_number, next_offset) = {
                let buffer = self.reader.fill_buf()?;
                if buffer.is_empty() {
                    if self.line.is_empty() {
                        return Ok(None);
                    }
                    self.line_number = self
                        .line_number
                        .checked_add(1)
                        .ok_or_else(line_number_overflow)?;
                    return Ok(Some((byte_offset, self.line.len())));
                }
                let next_line_number = self
                    .line_number
                    .checked_add(1)
                    .ok_or_else(line_number_overflow)?;
                let newline = buffer.iter().position(|byte| *byte == b'\n');
                let take = newline.map_or(Ok(buffer.len()), |index| {
                    index.checked_add(1).ok_or_else(line_number_overflow)
                })?;

                let remaining_record = self
                    .limits
                    .max_record_bytes()
                    .saturating_sub(self.line.len());
                if take > remaining_record {
                    return Err(limit_error(
                        DatasetLimit::RecordBytes,
                        u64::try_from(self.limits.max_record_bytes()).unwrap_or(u64::MAX),
                        u64::try_from(self.limits.max_record_bytes())
                            .unwrap_or(u64::MAX)
                            .saturating_add(1),
                        Some(next_line_number),
                    ));
                }

                let take_u64 = u64::try_from(take).unwrap_or(u64::MAX);
                let next_offset = self.byte_offset.checked_add(take_u64).ok_or_else(|| {
                    limit_error(
                        DatasetLimit::TotalBytes,
                        self.limits.max_total_bytes(),
                        u64::MAX,
                        Some(next_line_number),
                    )
                })?;
                if next_offset > self.limits.max_total_bytes() {
                    return Err(limit_error(
                        DatasetLimit::TotalBytes,
                        self.limits.max_total_bytes(),
                        next_offset,
                        Some(next_line_number),
                    ));
                }

                self.line.extend_from_slice(&buffer[..take]);
                (take, newline.is_some(), next_line_number, next_offset)
            };

            self.reader.consume(take);
            self.byte_offset = next_offset;
            if has_newline {
                self.line_number = next_line_number;
                return Ok(Some((byte_offset, self.line.len())));
            }
        }
    }
}

fn limit_error(
    resource: DatasetLimit,
    limit: u64,
    observed: u64,
    line_number: Option<usize>,
) -> GymnasiumError {
    GymnasiumError::DatasetLimitExceeded {
        resource,
        limit,
        observed,
        location: DatasetLimitLocation::new(line_number),
    }
}

/// A buffer that stops accepting bytes once a record exceeds the byte budget.
struct BoundedRecord {
    bytes: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl Write for BoundedRecord {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.bytes.len().saturating_add(buf.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::other("dataset record byte budget exceeded"));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Serializes one record as a newline-terminated JSONL line and refuses it if
/// a reader with `limits` would, before any byte reaches the output.
fn serialize_checked_record<T: serde::Serialize>(
    record: &T,
    limits: &DatasetLimits,
    what: &str,
) -> GymnasiumResult<Vec<u8>> {
    let mut buffer = BoundedRecord {
        bytes: Vec::new(),
        limit: limits.max_record_bytes(),
        exceeded: false,
    };
    let serialized = serde_json::to_writer(&mut buffer, &Finite(record))
        .and_then(|()| buffer.write_all(b"\n").map_err(serde_json::Error::io));
    if buffer.exceeded {
        let limit = u64::try_from(limits.max_record_bytes()).unwrap_or(u64::MAX);
        return Err(limit_error(
            DatasetLimit::RecordBytes,
            limit,
            limit.saturating_add(1),
            None,
        ));
    }
    serialized
        .map_err(|err| GymnasiumError::ValueError(format!("Failed to serialize {what}: {err}")))?;
    let line = std::str::from_utf8(&buffer.bytes).map_err(|err| {
        GymnasiumError::ValueError(format!("Serialized {what} is not UTF-8: {err}"))
    })?;
    preflight_json(line, limits, None)?;
    Ok(buffer.bytes)
}

fn line_number_overflow() -> GymnasiumError {
    GymnasiumError::ValueError("JSONL physical line number overflow".to_string())
}

fn check_record_bytes(
    byte_len: usize,
    limits: &DatasetLimits,
    line_number: Option<usize>,
) -> GymnasiumResult<()> {
    let observed = u64::try_from(byte_len).unwrap_or(u64::MAX);
    let limit = u64::try_from(limits.max_record_bytes()).unwrap_or(u64::MAX);
    if byte_len > limits.max_record_bytes() {
        return Err(limit_error(
            DatasetLimit::RecordBytes,
            limit,
            observed,
            line_number,
        ));
    }
    if observed > limits.max_total_bytes() {
        return Err(limit_error(
            DatasetLimit::TotalBytes,
            limits.max_total_bytes(),
            observed,
            line_number,
        ));
    }
    Ok(())
}

fn check_count(
    resource: DatasetLimit,
    count: usize,
    limit: usize,
    line_number: usize,
) -> GymnasiumResult<()> {
    if count >= limit {
        let observed = count
            .checked_add(1)
            .map_or(u64::MAX, |value| u64::try_from(value).unwrap_or(u64::MAX));
        return Err(limit_error(
            resource,
            u64::try_from(limit).unwrap_or(u64::MAX),
            observed,
            Some(line_number),
        ));
    }
    Ok(())
}

fn check_single_record_limits(
    kind: JsonlRecordKind,
    limits: &DatasetLimits,
) -> GymnasiumResult<()> {
    if limits.max_records() == 0 {
        return Err(limit_error(DatasetLimit::Records, 0, 1, None));
    }
    if kind == JsonlRecordKind::Episode && limits.max_episodes() == 0 {
        return Err(limit_error(DatasetLimit::Episodes, 0, 1, None));
    }
    Ok(())
}

fn log_batch_read<O, A, R>(batch: &TrajectoryBatch<O, A, R>) {
    tracing::debug!(
        format = "jsonl",
        episode_count = batch.len(),
        "trajectory batch read completed"
    );
}

fn validate_jsonl_metadata(metadata: &DatasetMetadata, line_number: usize) -> GymnasiumResult<()> {
    validate_dataset_metadata_version(metadata, Some(line_number))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum JsonlRecordKind {
    Unknown,
    Metadata,
    Episode,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct JsonPreflight {
    kind: JsonlRecordKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum JsonContext {
    Record,
    Type,
    Payload,
    Reset,
    Transition,
    TransitionsArray,
    Tensor,
    TensorValues,
    Info,
    InfoValues,
    InfoDynamic,
    Other,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum JsonStringKind {
    Other,
    Type,
    Payload,
    Reset,
    Observation,
    Info,
    Action,
    FinalObservation,
    Values,
    Transitions,
    Metadata,
    Episode,
}

#[derive(Clone, Copy, Debug)]
struct JsonValueSummary {
    string_kind: JsonStringKind,
}

struct JsonPreflightScanner<'a> {
    bytes: &'a [u8],
    position: usize,
    limits: &'a DatasetLimits,
    line_number: Option<usize>,
    json_elements: usize,
    transition_elements: usize,
    record_kind: JsonlRecordKind,
    enforce_episode_paths: bool,
}

fn preflight_json(
    line: &str,
    limits: &DatasetLimits,
    line_number: Option<usize>,
) -> GymnasiumResult<JsonPreflight> {
    check_record_bytes(line.len(), limits, line_number)?;
    let first_pass = JsonPreflightScanner::new(line, limits, line_number, false).scan()?;
    // Identify the tagged wire record before applying tensor/transition path
    // budgets. Metadata and unknown payload objects may contain custom keys
    // with those names, so they stay governed by generic JSON limits.
    if first_pass.kind == JsonlRecordKind::Episode {
        JsonPreflightScanner::new(line, limits, line_number, true).scan()?;
    }
    Ok(JsonPreflight {
        kind: first_pass.kind,
    })
}

impl<'a> JsonPreflightScanner<'a> {
    fn new(
        line: &'a str,
        limits: &'a DatasetLimits,
        line_number: Option<usize>,
        enforce_episode_paths: bool,
    ) -> Self {
        Self {
            bytes: line.as_bytes(),
            position: 0,
            limits,
            line_number,
            json_elements: 0,
            transition_elements: 0,
            record_kind: JsonlRecordKind::Unknown,
            enforce_episode_paths,
        }
    }

    fn scan(mut self) -> GymnasiumResult<JsonPreflight> {
        self.skip_whitespace();
        self.parse_value(JsonContext::Record, 0)?;
        self.skip_whitespace();
        if self.position != self.bytes.len() {
            return self.syntax_error("trailing characters after the JSON value");
        }
        Ok(JsonPreflight {
            kind: self.record_kind,
        })
    }

    fn parse_value(
        &mut self,
        context: JsonContext,
        depth: usize,
    ) -> GymnasiumResult<JsonValueSummary> {
        self.skip_whitespace();
        let Some(byte) = self.bytes.get(self.position).copied() else {
            return self.syntax_error("expected a JSON value");
        };
        match byte {
            b'{' => self.parse_object(context, depth),
            b'[' => self.parse_array(context, depth),
            b'"' => {
                let string = self.parse_string()?;
                Ok(JsonValueSummary {
                    string_kind: string.kind,
                })
            }
            b'-' | b'0'..=b'9' => {
                self.parse_number()?;
                Ok(JsonValueSummary {
                    string_kind: JsonStringKind::Other,
                })
            }
            b't' => {
                self.parse_literal(b"true")?;
                Ok(JsonValueSummary {
                    string_kind: JsonStringKind::Other,
                })
            }
            b'f' => {
                self.parse_literal(b"false")?;
                Ok(JsonValueSummary {
                    string_kind: JsonStringKind::Other,
                })
            }
            b'n' => {
                self.parse_literal(b"null")?;
                Ok(JsonValueSummary {
                    string_kind: JsonStringKind::Other,
                })
            }
            _ => self.syntax_error("unexpected byte while parsing a JSON value"),
        }
    }

    fn parse_object(
        &mut self,
        context: JsonContext,
        parent_depth: usize,
    ) -> GymnasiumResult<JsonValueSummary> {
        let depth = parent_depth.checked_add(1).ok_or_else(|| {
            limit_error(
                DatasetLimit::JsonDepth,
                u64::try_from(self.limits.max_json_depth()).unwrap_or(u64::MAX),
                u64::MAX,
                self.line_number,
            )
        })?;
        self.check_limit(DatasetLimit::JsonDepth, depth, self.limits.max_json_depth())?;
        self.position += 1;
        self.skip_whitespace();
        if self.take_if(b'}') {
            return Ok(JsonValueSummary {
                string_kind: JsonStringKind::Other,
            });
        }

        loop {
            self.bump_json_elements()?;
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.expect_byte(b':')?;
            let child_context = if self.enforce_episode_paths {
                match (context, key.kind) {
                    (JsonContext::Record, JsonStringKind::Type) => JsonContext::Type,
                    (JsonContext::Record, JsonStringKind::Payload) => JsonContext::Payload,
                    (JsonContext::Payload, JsonStringKind::Reset) => JsonContext::Reset,
                    (JsonContext::Payload, JsonStringKind::Transitions) => {
                        JsonContext::TransitionsArray
                    }
                    (JsonContext::Reset, JsonStringKind::Observation) => JsonContext::Tensor,
                    (JsonContext::Reset, JsonStringKind::Info) => JsonContext::Info,
                    (JsonContext::Transition, JsonStringKind::Action)
                    | (JsonContext::Transition, JsonStringKind::Observation)
                    | (JsonContext::Transition, JsonStringKind::FinalObservation) => {
                        JsonContext::Tensor
                    }
                    (JsonContext::Transition, JsonStringKind::Info) => JsonContext::Info,
                    (JsonContext::Tensor, JsonStringKind::Values) => JsonContext::TensorValues,
                    (JsonContext::Info, JsonStringKind::Values) => JsonContext::InfoValues,
                    (JsonContext::InfoValues, _) => JsonContext::InfoDynamic,
                    (JsonContext::InfoDynamic, _) => JsonContext::InfoDynamic,
                    _ => JsonContext::Other,
                }
            } else if context == JsonContext::Record && key.kind == JsonStringKind::Type {
                JsonContext::Type
            } else {
                JsonContext::Other
            };
            let value = self.parse_value(child_context, depth)?;
            if context == JsonContext::Record && key.kind == JsonStringKind::Type {
                self.record_kind = match (self.record_kind, value.string_kind) {
                    (_, JsonStringKind::Episode) | (JsonlRecordKind::Episode, _) => {
                        JsonlRecordKind::Episode
                    }
                    (_, JsonStringKind::Metadata) => JsonlRecordKind::Metadata,
                    (kind, _) => kind,
                };
            }
            self.skip_whitespace();
            if self.take_if(b'}') {
                break;
            }
            self.expect_byte(b',')?;
            self.skip_whitespace();
            if self.bytes.get(self.position) == Some(&b'}') {
                return self.syntax_error("trailing comma in a JSON object");
            }
        }

        Ok(JsonValueSummary {
            string_kind: JsonStringKind::Other,
        })
    }

    fn parse_array(
        &mut self,
        context: JsonContext,
        parent_depth: usize,
    ) -> GymnasiumResult<JsonValueSummary> {
        let depth = parent_depth.checked_add(1).ok_or_else(|| {
            limit_error(
                DatasetLimit::JsonDepth,
                u64::try_from(self.limits.max_json_depth()).unwrap_or(u64::MAX),
                u64::MAX,
                self.line_number,
            )
        })?;
        self.check_limit(DatasetLimit::JsonDepth, depth, self.limits.max_json_depth())?;
        // serde also accepts a struct written as a positional array. The path
        // budgets above follow object keys only, so an episode's structs must be
        // objects or their transition and tensor limits would go unchecked.
        if self.enforce_episode_paths
            && matches!(
                context,
                JsonContext::Record
                    | JsonContext::Payload
                    | JsonContext::Reset
                    | JsonContext::Transition
                    | JsonContext::Tensor
                    | JsonContext::Info
            )
        {
            return self
                .syntax_error("expected a JSON object in an episode record, found an array");
        }
        self.position += 1;
        self.skip_whitespace();
        let mut length = 0_usize;
        if self.take_if(b']') {
            return Ok(JsonValueSummary {
                string_kind: JsonStringKind::Other,
            });
        }

        loop {
            let next_length = length.checked_add(1).ok_or_else(|| {
                limit_error(
                    DatasetLimit::JsonElements,
                    u64::try_from(self.limits.max_json_elements()).unwrap_or(u64::MAX),
                    u64::MAX,
                    self.line_number,
                )
            })?;
            self.bump_json_elements()?;
            match context {
                JsonContext::TensorValues => self.check_limit(
                    DatasetLimit::TensorElements,
                    next_length,
                    self.limits.max_tensor_elements(),
                )?,
                JsonContext::TransitionsArray => {
                    let transition_elements = self.bump_transition_elements()?;
                    self.check_limit(
                        DatasetLimit::TransitionsPerEpisode,
                        transition_elements,
                        self.limits.max_transitions_per_episode(),
                    )?;
                }
                _ => {}
            }
            let element_context = match context {
                JsonContext::TransitionsArray => JsonContext::Transition,
                _ => JsonContext::Other,
            };
            self.parse_value(element_context, depth)?;
            length = next_length;
            self.skip_whitespace();
            if self.take_if(b']') {
                break;
            }
            self.expect_byte(b',')?;
            self.skip_whitespace();
            if self.bytes.get(self.position) == Some(&b']') {
                return self.syntax_error("trailing comma in a JSON array");
            }
        }

        Ok(JsonValueSummary {
            string_kind: JsonStringKind::Other,
        })
    }

    fn parse_string(&mut self) -> GymnasiumResult<JsonString> {
        self.expect_byte(b'"')?;
        let mut segment_start = self.position;
        let mut decoded_bytes = 0_usize;
        let mut keyword = KeywordBuffer::new();
        loop {
            let Some(byte) = self.bytes.get(self.position).copied() else {
                return self.syntax_error("unterminated JSON string");
            };
            match byte {
                b'"' => {
                    self.add_string_segment(
                        &mut decoded_bytes,
                        &mut keyword,
                        segment_start,
                        self.position,
                    )?;
                    self.position += 1;
                    return Ok(JsonString {
                        kind: keyword.kind(),
                    });
                }
                b'\\' => {
                    self.add_string_segment(
                        &mut decoded_bytes,
                        &mut keyword,
                        segment_start,
                        self.position,
                    )?;
                    self.position += 1;
                    self.parse_escape(&mut decoded_bytes, &mut keyword)?;
                    segment_start = self.position;
                }
                0..=0x1f => return self.syntax_error("control byte in a JSON string"),
                _ => self.position += 1,
            }
        }
    }

    fn parse_escape(
        &mut self,
        decoded_bytes: &mut usize,
        keyword: &mut KeywordBuffer,
    ) -> GymnasiumResult<()> {
        let Some(escape) = self.bytes.get(self.position).copied() else {
            return self.syntax_error("unterminated JSON escape");
        };
        self.position += 1;
        match escape {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                keyword.push(match escape {
                    b'b' => 8,
                    b'f' => 12,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    value => value,
                });
                self.add_string_bytes(decoded_bytes, 1)
            }
            b'u' => {
                let first = self.parse_hex_quad()?;
                let code_point = if (0xD800..=0xDBFF).contains(&first) {
                    let marker_end = self
                        .position
                        .checked_add(2)
                        .ok_or_else(|| self.syntax_error_value("truncated Unicode escape"))?;
                    if self.bytes.get(self.position..marker_end) != Some(b"\\u") {
                        return self
                            .syntax_error("high surrogate is not followed by a low surrogate");
                    }
                    self.position = marker_end;
                    let second = self.parse_hex_quad()?;
                    if !(0xDC00..=0xDFFF).contains(&second) {
                        return self.syntax_error("invalid low surrogate in a JSON string");
                    }
                    0x1_0000 + ((u32::from(first) - 0xD800) << 10) + u32::from(second) - 0xDC00
                } else if (0xDC00..=0xDFFF).contains(&first) {
                    return self.syntax_error("unpaired low surrogate in a JSON string");
                } else {
                    u32::from(first)
                };
                let width = char::from_u32(code_point)
                    .ok_or_else(|| self.syntax_error_value("invalid Unicode scalar value"))?
                    .len_utf8();
                if code_point <= 0x7f {
                    keyword.push(u8::try_from(code_point).unwrap_or_default());
                } else {
                    keyword.invalidate();
                }
                self.add_string_bytes(decoded_bytes, width)
            }
            _ => self.syntax_error("invalid escape in a JSON string"),
        }
    }

    fn parse_hex_quad(&mut self) -> GymnasiumResult<u16> {
        let end = self
            .position
            .checked_add(4)
            .ok_or_else(|| self.syntax_error_value("truncated Unicode escape"))?;
        let Some(digits) = self.bytes.get(self.position..end) else {
            return self.syntax_error("truncated Unicode escape");
        };
        let mut value = 0_u16;
        for digit in digits {
            let nibble = match digit {
                b'0'..=b'9' => digit - b'0',
                b'a'..=b'f' => digit - b'a' + 10,
                b'A'..=b'F' => digit - b'A' + 10,
                _ => return self.syntax_error("invalid hexadecimal Unicode escape"),
            };
            value = (value << 4) | u16::from(nibble);
        }
        self.position = end;
        Ok(value)
    }

    fn add_string_segment(
        &self,
        decoded_bytes: &mut usize,
        keyword: &mut KeywordBuffer,
        start: usize,
        end: usize,
    ) -> GymnasiumResult<()> {
        let segment = std::str::from_utf8(&self.bytes[start..end]).map_err(|err| {
            GymnasiumError::ValueError(format!(
                "Invalid UTF-8 in JSON string at byte {}: {err}",
                start
            ))
        })?;
        for byte in segment.bytes() {
            keyword.push(byte);
        }
        self.add_string_bytes(decoded_bytes, segment.len())
    }

    fn add_string_bytes(&self, decoded_bytes: &mut usize, amount: usize) -> GymnasiumResult<()> {
        let next = decoded_bytes.checked_add(amount).ok_or_else(|| {
            limit_error(
                DatasetLimit::StringBytes,
                u64::try_from(self.limits.max_string_bytes()).unwrap_or(u64::MAX),
                u64::MAX,
                self.line_number,
            )
        })?;
        if next > self.limits.max_string_bytes() {
            return Err(limit_error(
                DatasetLimit::StringBytes,
                u64::try_from(self.limits.max_string_bytes()).unwrap_or(u64::MAX),
                u64::try_from(next).unwrap_or(u64::MAX),
                self.line_number,
            ));
        }
        *decoded_bytes = next;
        Ok(())
    }

    fn parse_number(&mut self) -> GymnasiumResult<()> {
        if self.take_if(b'-') && self.bytes.get(self.position).is_none() {
            return self.syntax_error("truncated JSON number");
        }
        match self.bytes.get(self.position).copied() {
            Some(b'0') => self.position += 1,
            Some(b'1'..=b'9') => {
                self.position += 1;
                while matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
                    self.position += 1;
                }
            }
            _ => return self.syntax_error("invalid JSON number"),
        }
        if self.take_if(b'.') {
            let start = self.position;
            while matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
                self.position += 1;
            }
            if start == self.position {
                return self.syntax_error("JSON number fraction has no digits");
            }
        }
        if self.take_if(b'e') || self.take_if(b'E') {
            let _ = self.take_if(b'+') || self.take_if(b'-');
            let start = self.position;
            while matches!(self.bytes.get(self.position), Some(b'0'..=b'9')) {
                self.position += 1;
            }
            if start == self.position {
                return self.syntax_error("JSON number exponent has no digits");
            }
        }
        Ok(())
    }

    fn parse_literal(&mut self, literal: &[u8]) -> GymnasiumResult<()> {
        let end = self
            .position
            .checked_add(literal.len())
            .ok_or_else(|| self.syntax_error_value("truncated JSON literal"))?;
        if self.bytes.get(self.position..end) != Some(literal) {
            return self.syntax_error("invalid JSON literal");
        }
        self.position = end;
        Ok(())
    }

    fn bump_json_elements(&mut self) -> GymnasiumResult<()> {
        let next = self.json_elements.checked_add(1).ok_or_else(|| {
            limit_error(
                DatasetLimit::JsonElements,
                u64::try_from(self.limits.max_json_elements()).unwrap_or(u64::MAX),
                u64::MAX,
                self.line_number,
            )
        })?;
        if next > self.limits.max_json_elements() {
            return Err(limit_error(
                DatasetLimit::JsonElements,
                u64::try_from(self.limits.max_json_elements()).unwrap_or(u64::MAX),
                u64::try_from(next).unwrap_or(u64::MAX),
                self.line_number,
            ));
        }
        self.json_elements = next;
        Ok(())
    }

    fn bump_transition_elements(&mut self) -> GymnasiumResult<usize> {
        let next = self.transition_elements.checked_add(1).ok_or_else(|| {
            limit_error(
                DatasetLimit::TransitionsPerEpisode,
                u64::try_from(self.limits.max_transitions_per_episode()).unwrap_or(u64::MAX),
                u64::MAX,
                self.line_number,
            )
        })?;
        self.transition_elements = next;
        Ok(next)
    }

    fn check_limit(
        &self,
        resource: DatasetLimit,
        observed: usize,
        limit: usize,
    ) -> GymnasiumResult<()> {
        if observed > limit {
            return Err(limit_error(
                resource,
                u64::try_from(limit).unwrap_or(u64::MAX),
                u64::try_from(observed).unwrap_or(u64::MAX),
                self.line_number,
            ));
        }
        Ok(())
    }

    fn skip_whitespace(&mut self) {
        while matches!(
            self.bytes.get(self.position),
            Some(b' ' | b'\n' | b'\r' | b'\t')
        ) {
            self.position += 1;
        }
    }

    fn take_if(&mut self, expected: u8) -> bool {
        if self.bytes.get(self.position) == Some(&expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn expect_byte(&mut self, expected: u8) -> GymnasiumResult<()> {
        if self.take_if(expected) {
            Ok(())
        } else {
            self.syntax_error("unexpected byte in JSON structure")
        }
    }

    fn syntax_error<T>(&self, message: &str) -> GymnasiumResult<T> {
        Err(GymnasiumError::ValueError(format!(
            "Failed to preflight JSON trajectory record at byte {}{}: {message}",
            self.position,
            self.line_number
                .map_or(String::new(), |line| format!(" on line {line}")),
        )))
    }

    fn syntax_error_value(&self, message: &str) -> GymnasiumError {
        GymnasiumError::ValueError(format!(
            "Failed to preflight JSON trajectory record at byte {}{}: {message}",
            self.position,
            self.line_number
                .map_or(String::new(), |line| format!(" on line {line}")),
        ))
    }
}

#[derive(Clone, Copy, Debug)]
struct JsonString {
    kind: JsonStringKind,
}

struct KeywordBuffer {
    bytes: [u8; 24],
    length: usize,
    valid: bool,
}

impl KeywordBuffer {
    fn new() -> Self {
        Self {
            bytes: [0; 24],
            length: 0,
            valid: true,
        }
    }

    fn push(&mut self, byte: u8) {
        if !self.valid {
            return;
        }
        if let Some(slot) = self.bytes.get_mut(self.length) {
            *slot = byte;
            self.length += 1;
        } else {
            self.valid = false;
        }
    }

    fn invalidate(&mut self) {
        self.valid = false;
    }

    fn kind(&self) -> JsonStringKind {
        if !self.valid {
            return JsonStringKind::Other;
        }
        match &self.bytes[..self.length] {
            b"type" => JsonStringKind::Type,
            b"payload" => JsonStringKind::Payload,
            b"reset" => JsonStringKind::Reset,
            b"observation" => JsonStringKind::Observation,
            b"info" => JsonStringKind::Info,
            b"action" => JsonStringKind::Action,
            b"final_observation" => JsonStringKind::FinalObservation,
            b"values" => JsonStringKind::Values,
            b"transitions" => JsonStringKind::Transitions,
            b"metadata" => JsonStringKind::Metadata,
            b"episode" => JsonStringKind::Episode,
            _ => JsonStringKind::Other,
        }
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
enum JsonlRecord<M, E> {
    Metadata(M),
    Episode(E),
}

#[cfg(test)]
mod jsonl_reader_tests {
    use super::super::{
        AutoResetMode, DATASET_SCHEMA_VERSION, DatasetMetadata, Episode, Info, ResetRecord,
        TensorRecord, TrajectoryBatch, Transition,
    };
    use super::{DatasetLimits, JsonlRecord, JsonlTrajectoryReader, JsonlTrajectoryWriter};
    use crate::GymnasiumError;
    use std::time::{SystemTime, UNIX_EPOCH};
    use std::{
        fs,
        io::{self, BufRead, Cursor, Read},
    };

    type TestBatch = TrajectoryBatch<i64, i64, f64>;

    fn episode(reset_value: i64, reward: f64) -> Episode<i64, i64, f64> {
        Episode {
            worker_index: None,
            auto_reset_mode: AutoResetMode::None,
            reset: ResetRecord {
                observation: TensorRecord {
                    shape: vec![1],
                    values: vec![reset_value],
                },
                info: Info::new(),
            },
            transitions: vec![Transition {
                action: TensorRecord {
                    shape: vec![1],
                    values: vec![0],
                },
                observation: TensorRecord {
                    shape: vec![1],
                    values: vec![reset_value + 1],
                },
                reward,
                terminated: true,
                truncated: false,
                final_observation: None,
                info: Info::new(),
            }],
        }
    }

    fn batch(name: &str, reset_value: i64, reward: f64) -> TestBatch {
        TrajectoryBatch::new(
            DatasetMetadata::new(name, "rs/classic_control/cart_pole"),
            vec![episode(reset_value, reward)],
        )
    }

    fn write_batches(batches: &[&TestBatch]) -> Vec<u8> {
        let mut bytes = Vec::new();
        {
            let mut writer = JsonlTrajectoryWriter::new(&mut bytes);
            for batch in batches {
                writer.write_batch(*batch).unwrap();
            }
        }
        bytes
    }

    /// A batch past the staging budget is serialized again while it is written; the bytes must
    /// be the ones a staged write produces, separator and appended batches included.
    #[test]
    fn a_batch_too_large_to_stage_writes_the_same_bytes() {
        let first = batch("first", 3, 0.1);
        let second = TrajectoryBatch::new(
            DatasetMetadata::new("second", "rs/classic_control/cart_pole"),
            vec![episode(5, -2.5), episode(8, 1e-7)],
        );
        let staged = write_batches(&[&first, &second]);
        let mut unstaged = Vec::new();
        {
            let mut writer = JsonlTrajectoryWriter::new(&mut unstaged);
            writer.staged_batch_bytes = 0;
            writer.needs_separator = true;
            writer.write_batch(&first).unwrap();
            writer.write_batch(&second).unwrap();
        }
        assert_eq!(unstaged.first(), Some(&b'\n'));
        assert_eq!(&unstaged[1..], staged.as_slice());
    }

    /// A successful write never publishes a record the matching reader refuses: the writer
    /// applies the reader's per-record budget before any byte of the batch is written.
    /// A sink that accepts `capacity` bytes and then fails, as a full disk would.
    struct FailingSink {
        capacity: usize,
    }

    impl io::Write for FailingSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.capacity == 0 {
                return Err(io::Error::new(io::ErrorKind::StorageFull, "sink full"));
            }
            let accepted = buf.len().min(self.capacity);
            self.capacity -= accepted;
            Ok(accepted)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn an_io_failure_after_a_partial_direct_write_keeps_its_type() {
        let mut writer = JsonlTrajectoryWriter::new(FailingSink { capacity: 16 });
        let error = writer.write_batch(&batch("io", 1, 1.0)).unwrap_err();
        match &error {
            GymnasiumError::IoError(io) => {
                assert_eq!(io.kind(), io::ErrorKind::StorageFull);
                assert!(io.to_string().contains("partial record"), "{io}");
            }
            other => panic!("expected a typed I/O error, got {other:?}"),
        }
        assert!(writer.write_batch(&batch("after", 2, 1.0)).is_err());
    }

    #[test]
    fn the_writer_refuses_a_record_its_reader_budget_would_refuse() {
        let mut wide = episode(1, 1.0);
        wide.reset.info.insert(
            "wide",
            crate::InfoValue::List(vec![crate::InfoValue::I64(7); 64]),
        );
        let wide = TrajectoryBatch::new(
            DatasetMetadata::new("wide", "rs/classic_control/cart_pole"),
            vec![wide],
        );
        let lines = write_batches(&[&wide]);
        let lines = std::str::from_utf8(&lines).unwrap().split_inclusive('\n');
        let lengths = lines.map(str::len).collect::<Vec<_>>();
        assert!(lengths[0] < lengths[1], "{lengths:?}");

        for limits in [
            DatasetLimits::new().with_max_json_elements(32),
            DatasetLimits::new().with_max_record_bytes(lengths[1] - 1),
        ] {
            let mut bytes = Vec::new();
            let error = JsonlTrajectoryWriter::new(&mut bytes)
                .with_limits(limits)
                .write_batch(&wide)
                .unwrap_err();
            assert!(error.to_string().contains("limit exceeded"), "{error}");
            assert!(bytes.is_empty(), "a refused batch wrote bytes");
            assert!(
                JsonlTrajectoryReader::new_with_limits(
                    Cursor::new(write_batches(&[&wide])),
                    limits
                )
                .next_batch::<i64, i64, f64>()
                .is_err(),
                "the reader with the same budget refuses the record"
            );
        }

        let mut bytes = Vec::new();
        let limits = DatasetLimits::new().with_max_record_bytes(lengths[1]);
        JsonlTrajectoryWriter::new(&mut bytes)
            .with_limits(limits)
            .write_batch(&wide)
            .unwrap();
        let read = JsonlTrajectoryReader::new_with_limits(Cursor::new(bytes), limits)
            .next_batch::<i64, i64, f64>()
            .unwrap()
            .unwrap();
        assert_eq!(read, wide);
    }

    struct ShrinkingChunkReader {
        bytes: Vec<u8>,
        position: usize,
        fill_calls: usize,
        last_len: usize,
    }

    impl ShrinkingChunkReader {
        fn new(bytes: Vec<u8>) -> Self {
            Self {
                bytes,
                position: 0,
                fill_calls: 0,
                last_len: 0,
            }
        }
    }

    impl Read for ShrinkingChunkReader {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            let available = self.fill_buf()?;
            let count = available.len().min(output.len());
            output[..count].copy_from_slice(&available[..count]);
            self.consume(count);
            Ok(count)
        }
    }

    impl BufRead for ShrinkingChunkReader {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            let remaining = &self.bytes[self.position..];
            let chunk_len = if self.fill_calls.is_multiple_of(2) {
                remaining.len().min(16)
            } else {
                remaining.len().min(1)
            };
            self.fill_calls += 1;
            self.last_len = chunk_len;
            Ok(&remaining[..chunk_len])
        }

        fn consume(&mut self, amount: usize) {
            assert!(amount <= self.last_len);
            self.position += amount;
            self.fill_calls = 0;
            self.last_len = 0;
        }
    }

    #[test]
    fn jsonl_reader_round_trips_one_batch_and_finishes_with_none() {
        let expected = batch("single", 1, 2.5);
        let bytes = write_batches(&[&expected]);
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes));

        assert_eq!(
            reader.next_batch::<i64, i64, f64>().unwrap(),
            Some(expected)
        );
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), None);
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), None);
    }

    #[test]
    fn jsonl_reader_uses_each_bufread_chunk_before_refilling() {
        let expected = batch("changing-buffer", 1, 2.5);
        let bytes = write_batches(&[&expected]);
        let mut reader = JsonlTrajectoryReader::new(ShrinkingChunkReader::new(bytes));

        assert_eq!(
            reader.next_batch::<i64, i64, f64>().unwrap(),
            Some(expected)
        );
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), None);
    }

    #[test]
    fn jsonl_reader_is_terminal_after_a_chunked_physical_limit_error() {
        let expected = batch("must-not-resynchronize", 1, 2.5);
        let mut bytes = vec![b' '; 16];
        bytes.extend(write_batches(&[&expected]));
        let limits = DatasetLimits::default().with_max_record_bytes(16);
        let mut reader =
            JsonlTrajectoryReader::new_with_limits(ShrinkingChunkReader::new(bytes), limits);

        let first = reader
            .next_record::<i64, i64, f64>()
            .expect_err("the physical line must exceed the record limit");
        assert!(matches!(first, GymnasiumError::DatasetLimitExceeded { .. }));

        let retry = reader
            .next_record::<i64, i64, f64>()
            .expect_err("a partial physical line must never be reinterpreted as a new record");
        assert!(
            retry
                .to_string()
                .contains("cannot continue after a physical input error")
        );
    }

    #[test]
    fn jsonl_reader_rejects_an_oversized_record_before_deserialization() {
        let limits = DatasetLimits::default().with_max_record_bytes(8);
        let mut reader = JsonlTrajectoryReader::new_with_limits(
            Cursor::new(b"{\"type\":\"metadata\"}\n".to_vec()),
            limits,
        );

        let error = reader
            .next_record::<i64, i64, f64>()
            .expect_err("the physical record exceeds the configured bound");
        assert!(matches!(error, GymnasiumError::DatasetLimitExceeded { .. }));
        assert!(error.to_string().contains("record bytes"), "{error}");
        assert!(error.to_string().contains("physical line 1"), "{error}");
        assert_eq!(reader.into_inner().position(), 0);
    }

    #[test]
    fn jsonl_reader_enforces_total_bytes_before_the_next_record() {
        let bytes = write_batches(&[&batch("bounded", 1, 1.0)]);
        let first_line_len = bytes.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let limits = DatasetLimits::default().with_max_total_bytes(first_line_len as u64);
        let mut reader = JsonlTrajectoryReader::new_with_limits(Cursor::new(bytes), limits);

        assert!(reader.next_record::<i64, i64, f64>().unwrap().is_some());
        let error = reader
            .next_record::<i64, i64, f64>()
            .expect_err("the second physical record exceeds the stream byte budget");
        assert!(matches!(error, GymnasiumError::DatasetLimitExceeded { .. }));
        assert!(error.to_string().contains("total bytes"), "{error}");
    }

    #[test]
    fn jsonl_reader_enforces_record_and_episode_counts_before_deserialization() {
        let bytes = write_batches(&[&batch("counts", 1, 1.0)]);

        let mut record_reader = JsonlTrajectoryReader::new_with_limits(
            Cursor::new(bytes.clone()),
            DatasetLimits::default().with_max_records(1),
        );
        record_reader
            .next_record::<i64, i64, f64>()
            .unwrap()
            .unwrap();
        let error = record_reader
            .next_record::<i64, i64, f64>()
            .expect_err("the episode is the second record");
        assert!(matches!(error, GymnasiumError::DatasetLimitExceeded { .. }));
        assert!(error.to_string().contains("record count"), "{error}");

        let mut episode_reader = JsonlTrajectoryReader::new_with_limits(
            Cursor::new(bytes),
            DatasetLimits::default().with_max_episodes(0),
        );
        episode_reader
            .next_record::<i64, i64, f64>()
            .unwrap()
            .unwrap();
        let error = episode_reader
            .next_record::<i64, i64, f64>()
            .expect_err("the episode exceeds the episode budget");
        assert!(matches!(error, GymnasiumError::DatasetLimitExceeded { .. }));
        assert!(error.to_string().contains("episode count"), "{error}");

        let duplicate_transitions =
            r#"{"type":"episode","payload":{"transitions":[0],"transitions":[1]}}"#;
        let error = super::JsonlTrajectoryRecord::<i64, i64, f64>::parse_line_with_limits(
            duplicate_transitions,
            DatasetLimits::default().with_max_transitions_per_episode(1),
        )
        .expect_err("duplicate transitions arrays must share the episode budget");
        assert!(matches!(error, GymnasiumError::DatasetLimitExceeded { .. }));
        assert!(
            error.to_string().contains("transitions per episode"),
            "{error}"
        );
    }

    #[test]
    fn jsonl_parser_enforces_json_depth_elements_tensor_and_string_limits() {
        let cases = [
            (
                r#"{"outer":{}}"#,
                DatasetLimits::default().with_max_json_depth(1),
                "JSON depth",
            ),
            (
                r#"{"first":1,"second":2}"#,
                DatasetLimits::default().with_max_json_elements(1),
                "JSON element count",
            ),
            (
                r#"{"type":"episode","payload":{"reset":{"observation":{"shape":[1],"values":[0,1]}}}}"#,
                DatasetLimits::default().with_max_tensor_elements(1),
                "tensor element count",
            ),
            (
                r#"{"type":"episode","payload":{"transitions":[0,1]}}"#,
                DatasetLimits::default().with_max_transitions_per_episode(1),
                "transitions per episode",
            ),
            (
                r#"{"text":"abcdef"}"#,
                DatasetLimits::default().with_max_string_bytes(5),
                "string bytes",
            ),
        ];

        for (line, limits, resource) in cases {
            let error =
                super::JsonlTrajectoryRecord::<i64, i64, f64>::parse_line_with_limits(line, limits)
                    .expect_err("the preflight budget must reject the input");
            assert!(
                matches!(error, GymnasiumError::DatasetLimitExceeded { .. }),
                "{error}"
            );
            assert!(error.to_string().contains(resource), "{error}");
        }
    }

    #[test]
    fn jsonl_preflight_counts_escaped_structural_names_and_values() {
        let cases = [
            (
                r#"{"type":"episode","payload":{"transiti\u006fns":[0]}}"#,
                DatasetLimits::default().with_max_transitions_per_episode(0),
                "transitions per episode",
            ),
            (
                r#"{"type":"episode","payload":{"reset":{"observation":{"shape":[1],"val\u0075es":[0]}}}}"#,
                DatasetLimits::default().with_max_tensor_elements(0),
                "tensor element count",
            ),
            (
                r#"{"t\u0079pe":"epis\u006fde"}"#,
                DatasetLimits::default().with_max_episodes(0),
                "episode count",
            ),
        ];

        for (line, limits, resource) in cases {
            let mut reader = JsonlTrajectoryReader::new_with_limits(Cursor::new(line), limits);
            let error = reader
                .next_record::<i64, i64, f64>()
                .expect_err("escaped structural strings still select the budget");
            assert!(
                matches!(error, GymnasiumError::DatasetLimitExceeded { .. }),
                "{error}"
            );
            assert!(error.to_string().contains(resource), "{error}");
        }

        let error = super::JsonlTrajectoryRecord::<i64, i64, f64>::parse_line_with_limits(
            r#"{"t\u0079pe":"epis\u006fde"}"#,
            DatasetLimits::default().with_max_episodes(0),
        )
        .expect_err("single-record parsing must enforce its episode budget");
        assert!(matches!(error, GymnasiumError::DatasetLimitExceeded { .. }));
        assert!(error.to_string().contains("episode count"), "{error}");
    }

    #[test]
    fn jsonl_preflight_limits_only_dataset_tensor_and_transition_paths() {
        use super::super::InfoValue;
        use std::collections::BTreeMap;

        let mut nested = BTreeMap::new();
        nested.insert(
            "values".to_string(),
            InfoValue::List(vec![InfoValue::I64(1), InfoValue::I64(2)]),
        );
        nested.insert(
            "transitions".to_string(),
            InfoValue::List(vec![InfoValue::I64(1), InfoValue::I64(2)]),
        );
        let mut info = Info::new();
        info.insert("custom", InfoValue::Map(nested));

        let mut episode = episode(1, 1.0);
        episode.reset.info = info.clone();
        episode.transitions[0].info = info;
        let batch = TrajectoryBatch::new(
            DatasetMetadata::new("nested-info", "rs/test"),
            vec![episode],
        );
        let bytes = write_batches(&[&batch]);
        let limits = DatasetLimits::default()
            .with_max_tensor_elements(1)
            .with_max_transitions_per_episode(1);
        let mut reader = JsonlTrajectoryReader::new_with_limits(Cursor::new(bytes), limits);

        assert!(
            reader
                .next_batch::<i64, i64, f64>()
                .expect("nested custom info should not consume dataset budgets")
                .is_some()
        );

        let metadata = r#"{"type":"metadata","payload":{"name":"custom","env_id":"rs/test","gymnasium_rs_version":"0.1.0","package_version":null,"created_unix_seconds":0,"schema_version":1,"tags":{"values":"custom","transitions":"custom"}}}"#;
        let parsed = super::JsonlTrajectoryRecord::<i64, i64, f64>::parse_line_with_limits(
            metadata,
            DatasetLimits::default()
                .with_max_tensor_elements(0)
                .with_max_transitions_per_episode(0),
        )
        .expect("metadata custom keys should not consume episode budgets");
        assert!(matches!(parsed, super::JsonlTrajectoryRecord::Metadata(_)));
    }

    #[test]
    fn jsonl_preflight_checks_duplicate_structural_keys_before_deserialization() {
        let line = r#"{"type":"episode","payload":{"reset":{"observation":{"shape":[1],"values":[0],"val\u0075es":[0,1]}}}}"#;
        let limits = DatasetLimits::default().with_max_tensor_elements(1);
        let error =
            super::JsonlTrajectoryRecord::<i64, i64, f64>::parse_line_with_limits(line, limits)
                .expect_err("duplicate structural keys must not bypass tensor limits");
        assert!(matches!(error, GymnasiumError::DatasetLimitExceeded { .. }));
        assert!(
            error.to_string().contains("tensor element count"),
            "{error}"
        );

        let duplicate_type = r#"{"t\u0079pe":"episode","type":"metadata","payload":{}}"#;
        let error = super::JsonlTrajectoryRecord::<i64, i64, f64>::parse_line_with_limits(
            duplicate_type,
            DatasetLimits::default().with_max_episodes(0),
        )
        .expect_err("an escaped duplicate episode tag must not bypass the episode limit");
        assert!(matches!(error, GymnasiumError::DatasetLimitExceeded { .. }));
        assert!(error.to_string().contains("episode count"), "{error}");
    }

    #[test]
    fn jsonl_reader_preserves_appended_and_empty_batches() {
        let first = batch("first", 1, 1.0);
        let empty = TrajectoryBatch::new(
            DatasetMetadata::new("empty", "rs/classic_control/cart_pole"),
            Vec::<Episode<i64, i64, f64>>::new(),
        );
        let third = batch("third", 3, 3.0);
        let bytes = write_batches(&[&first, &empty, &third]);
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes));

        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(first));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(empty));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(third));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), None);
    }

    #[test]
    fn jsonl_reader_open_reads_a_writer_created_file() {
        let expected = batch("file", 7, 4.0);
        let path = std::env::temp_dir().join(format!(
            "gymnasium-jsonl-reader-{}-{}.jsonl",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let mut writer = JsonlTrajectoryWriter::create(&path).unwrap();
            writer.write_batch(&expected).unwrap();
            writer.finish().unwrap();
        }

        let mut reader = JsonlTrajectoryReader::open(&path).unwrap();
        assert_eq!(
            reader.next_batch::<i64, i64, f64>().unwrap(),
            Some(expected)
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn jsonl_append_separates_an_existing_final_record_without_newline() {
        let first = batch("first", 1, 1.0);
        let second = batch("second", 2, 2.0);
        let path = std::env::temp_dir().join(format!(
            "gymnasium-jsonl-append-{}-{}.jsonl",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut initial = write_batches(&[&first]);
        assert_eq!(initial.pop(), Some(b'\n'));
        fs::write(&path, &initial).unwrap();
        drop(JsonlTrajectoryWriter::append(&path).unwrap());
        assert_eq!(fs::read(&path).unwrap(), initial);
        {
            let mut writer = JsonlTrajectoryWriter::append(&path).unwrap();
            writer.write_batch(&second).unwrap();
        }

        let mut reader = JsonlTrajectoryReader::open(&path).unwrap();
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(first));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(second));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), None);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn jsonl_reader_reports_episode_before_metadata_at_physical_line() {
        let record: JsonlRecord<DatasetMetadata, Episode<i64, i64, f64>> =
            JsonlRecord::Episode(episode(1, 1.0));
        let input = format!("\n \n{}\n", serde_json::to_string(&record).unwrap());
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(input));

        let error = reader.next_batch::<i64, i64, f64>().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Trajectory episode at line 3 appeared before metadata"),
            "{error}"
        );
    }

    #[test]
    fn jsonl_reader_reports_malformed_truncated_and_unknown_records_at_physical_line() {
        for (input, expected) in [
            ("\n{\"type\":\"metadata\",\"payload\":not-json}\n", "line 2"),
            ("\n\n{\"type\":\"metadata\",\"payload\":", "line 3"),
            ("\n\n\n{\"type\":\"unknown\",\"payload\":{}}\n", "line 4"),
        ] {
            let mut reader = JsonlTrajectoryReader::new(Cursor::new(input));
            let error = reader.next_batch::<i64, i64, f64>().unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "expected {expected} in {error}"
            );
        }
    }

    #[test]
    fn jsonl_reader_defers_lookahead_schema_error_until_the_next_batch() {
        let valid = batch("valid", 1, 1.0);
        let mut invalid_metadata = DatasetMetadata::new("future", "rs/test");
        invalid_metadata.schema_version = DATASET_SCHEMA_VERSION + 1;
        let invalid: JsonlRecord<DatasetMetadata, Episode<i64, i64, f64>> =
            JsonlRecord::Metadata(invalid_metadata);
        let mut bytes = write_batches(&[&valid]);
        bytes.extend_from_slice(serde_json::to_string(&invalid).unwrap().as_bytes());
        bytes.push(b'\n');
        let invalid_line = bytes.iter().filter(|byte| **byte == b'\n').count();
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes));

        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(valid));
        let error = reader.next_batch::<i64, i64, f64>().unwrap_err();
        assert!(
            error.to_string().contains(&format!(
                "Unsupported dataset schema version {} at line {invalid_line}",
                DATASET_SCHEMA_VERSION + 1
            )),
            "{error}"
        );
    }

    fn assert_record_failure_is_terminal(mut reader: JsonlTrajectoryReader<Cursor<Vec<u8>>>) {
        let position = reader.reader.position();
        for error in [
            reader.next_record::<i64, i64, f64>().unwrap_err(),
            reader.next_batch::<i64, i64, f64>().unwrap_err(),
            reader.next_record::<i64, i64, f64>().unwrap_err(),
        ] {
            assert!(
                error
                    .to_string()
                    .contains("cannot continue after a record input error"),
                "{error}"
            );
            assert_eq!(reader.reader.position(), position);
        }
        assert_eq!(reader.into_inner().position(), position);
    }

    #[test]
    fn jsonl_failed_schema_cannot_admit_following_episodes_on_retry() {
        for prefix in [false, true] {
            for read_batch in [false, true] {
                let valid = batch("valid", 1, 1.0);
                let mut invalid_metadata = DatasetMetadata::new("future", "rs/test");
                invalid_metadata.schema_version = DATASET_SCHEMA_VERSION + 1;
                let invalid: JsonlRecord<DatasetMetadata, Episode<i64, i64, f64>> =
                    JsonlRecord::Metadata(invalid_metadata);
                let invalid_episode: JsonlRecord<DatasetMetadata, Episode<i64, i64, f64>> =
                    JsonlRecord::Episode(episode(9, 9.0));
                let mut bytes = if prefix {
                    write_batches(&[&valid])
                } else {
                    Vec::new()
                };
                bytes.extend_from_slice(serde_json::to_string(&invalid).unwrap().as_bytes());
                bytes.push(b'\n');
                bytes
                    .extend_from_slice(serde_json::to_string(&invalid_episode).unwrap().as_bytes());
                bytes.push(b'\n');
                bytes.extend_from_slice(&write_batches(&[&valid]));
                let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes));
                if prefix {
                    // A complete preceding batch returns before the lookahead error.
                    assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(valid));
                }
                let error = if read_batch {
                    reader.next_batch::<i64, i64, f64>().unwrap_err()
                } else {
                    reader.next_record::<i64, i64, f64>().unwrap_err()
                };
                let line = if prefix { 3 } else { 1 };
                assert!(matches!(error, GymnasiumError::ValueError(_)));
                assert!(
                    error.to_string().contains(&format!(
                        "Unsupported dataset schema version {} at line {line}",
                        DATASET_SCHEMA_VERSION + 1
                    )),
                    "{error}"
                );
                assert_record_failure_is_terminal(reader);
            }
        }
    }

    #[test]
    fn jsonl_failed_record_cannot_resume_with_another_read_method() {
        let valid = batch("valid", 1, 1.0);
        let valid_bytes = write_batches(&[&valid]);
        let header_end = valid_bytes.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let mut invalid_episode =
            serde_json::to_value(JsonlRecord::<DatasetMetadata, _>::Episode(episode(1, 1.0)))
                .unwrap();
        invalid_episode["payload"]["reset"]["observation"]["shape"] = serde_json::json!([2]);
        let structural_error = serde_json::to_vec(&invalid_episode).unwrap();

        for (record, message) in [
            (b"{invalid}".to_vec(), "JSON"),
            (
                b"{\"type\":\"unknown\",\"payload\":{}}".to_vec(),
                "unknown variant",
            ),
            (vec![0xff], "UTF-8"),
            (structural_error, "shape"),
        ] {
            for read_batch in [false, true] {
                let mut bytes = valid_bytes[..header_end].to_vec();
                bytes.extend_from_slice(&record);
                bytes.push(b'\n');
                bytes.extend_from_slice(&valid_bytes[header_end..]);
                bytes.extend_from_slice(&valid_bytes);
                let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes));
                let error = if read_batch {
                    reader.next_batch::<i64, i64, f64>().unwrap_err()
                } else {
                    reader.next_record::<i64, i64, f64>().unwrap().unwrap();
                    reader.next_record::<i64, i64, f64>().unwrap_err()
                };
                assert!(error.to_string().contains("line 2"), "{error}");
                assert!(error.to_string().contains(message), "{error}");
                assert_record_failure_is_terminal(reader);
            }
        }
    }

    #[test]
    fn jsonl_failed_order_or_budget_cannot_resume_after_limits_change() {
        let valid = batch("valid", 1, 1.0);
        let valid_bytes = write_batches(&[&valid]);
        let header_end = valid_bytes.iter().position(|byte| *byte == b'\n').unwrap() + 1;
        let mut unordered = valid_bytes[header_end..].to_vec();
        unordered.extend_from_slice(&valid_bytes);
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(unordered));
        let error = reader.next_record::<i64, i64, f64>().unwrap_err();
        assert!(error.to_string().contains("before metadata"), "{error}");
        assert_record_failure_is_terminal(reader);

        for limits in [
            DatasetLimits::default().with_max_records(1),
            DatasetLimits::default().with_max_episodes(0),
            DatasetLimits::default().with_max_transitions_per_episode(0),
        ] {
            let mut bytes = valid_bytes.clone();
            bytes.extend_from_slice(&valid_bytes);
            let mut reader = JsonlTrajectoryReader::new_with_limits(Cursor::new(bytes), limits);
            reader.next_record::<i64, i64, f64>().unwrap().unwrap();
            let error = reader.next_record::<i64, i64, f64>().unwrap_err();
            assert!(
                matches!(error, GymnasiumError::DatasetLimitExceeded { .. }),
                "{error}"
            );
            assert!(error.to_string().contains("physical line 2"), "{error}");
            assert_record_failure_is_terminal(reader.with_limits(DatasetLimits::default()));
        }
    }

    #[test]
    fn jsonl_successful_record_batch_switches_preserve_lookahead_and_locations() {
        use super::JsonlTrajectoryRecord;

        let first = batch("first", 1, 1.0);
        let second = batch("second", 2, 2.0);
        let third = batch("third", 3, 3.0);
        let bytes = write_batches(&[&first, &second, &third]);
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(first));
        let (location, record) = reader.next_record::<i64, i64, f64>().unwrap().unwrap();
        assert_eq!(location.line_number(), 3);
        assert_eq!(
            record,
            JsonlTrajectoryRecord::Metadata(second.metadata().clone())
        );
        let (location, record) = reader.next_record::<i64, i64, f64>().unwrap().unwrap();
        assert_eq!(location.line_number(), 4);
        assert_eq!(
            record,
            JsonlTrajectoryRecord::Episode(second.episodes()[0].clone())
        );
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), Some(third));
        assert!(reader.next_record::<i64, i64, f64>().unwrap().is_none());
        assert!(reader.next_batch::<i64, i64, f64>().unwrap().is_none());
    }

    #[test]
    fn jsonl_reader_accepts_blank_only_input_as_empty() {
        let mut reader = JsonlTrajectoryReader::new(Cursor::new("\n \n\t\n"));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), None);
    }

    #[test]
    fn jsonl_next_record_reports_reparseable_physical_locations() {
        use super::{JsonlRecordLocation, JsonlTrajectoryRecord};

        let first = batch("first", 1, 1.0);
        let second = batch("second", 2, 2.0);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"\n \n");
        bytes.extend_from_slice(&write_batches(&[&first]));
        bytes.extend_from_slice(b"\n");
        bytes.extend_from_slice(&write_batches(&[&second]));

        let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes.clone()));
        let mut records = Vec::new();
        while let Some(record) = reader.next_record::<i64, i64, f64>().unwrap() {
            records.push(record);
        }

        assert_eq!(records.len(), 4);
        assert!(matches!(records[0].1, JsonlTrajectoryRecord::Metadata(_)));
        assert!(matches!(records[1].1, JsonlTrajectoryRecord::Episode(_)));
        assert!(matches!(records[2].1, JsonlTrajectoryRecord::Metadata(_)));
        assert!(matches!(records[3].1, JsonlTrajectoryRecord::Episode(_)));
        assert_eq!(records[0].0.line_number(), 3);
        assert_eq!(records[1].0.line_number(), 4);
        assert_eq!(records[2].0.line_number(), 6);
        assert_eq!(records[3].0.line_number(), 7);

        for (location, record) in &records {
            let offset = usize::try_from(location.byte_offset()).unwrap();
            let line = std::str::from_utf8(&bytes[offset..offset + location.byte_len()]).unwrap();
            let reparsed = JsonlTrajectoryRecord::<i64, i64, f64>::parse_line(line).unwrap();
            assert_eq!(&reparsed, record);
        }

        let locations = records
            .iter()
            .map(|(location, _)| *location)
            .collect::<Vec<JsonlRecordLocation>>();
        assert!(
            locations
                .windows(2)
                .all(|pair| pair[0].byte_offset() < pair[1].byte_offset())
        );
    }

    #[test]
    fn jsonl_next_record_enforces_order_and_schema_rules_at_the_record_seam() {
        use super::JsonlTrajectoryRecord;

        let record: JsonlRecord<DatasetMetadata, Episode<i64, i64, f64>> =
            JsonlRecord::Episode(episode(1, 1.0));
        let input = format!("\n{}\n", serde_json::to_string(&record).unwrap());
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(input));
        let error = reader.next_record::<i64, i64, f64>().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Trajectory episode at line 2 appeared before metadata"),
            "{error}"
        );

        let mut invalid_metadata = DatasetMetadata::new("future", "rs/test");
        invalid_metadata.schema_version = DATASET_SCHEMA_VERSION + 1;
        let invalid: JsonlRecord<DatasetMetadata, Episode<i64, i64, f64>> =
            JsonlRecord::Metadata(invalid_metadata.clone());
        let line = serde_json::to_string(&invalid).unwrap();
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(format!("{line}\n")));
        let error = reader.next_record::<i64, i64, f64>().unwrap_err();
        assert!(
            error.to_string().contains(&format!(
                "Unsupported dataset schema version {}",
                DATASET_SCHEMA_VERSION + 1
            )),
            "{error}"
        );

        let error = JsonlTrajectoryRecord::<i64, i64, f64>::parse_line(&line).unwrap_err();
        assert!(
            error.to_string().contains(&format!(
                "Unsupported dataset schema version {}",
                DATASET_SCHEMA_VERSION + 1
            )),
            "{error}"
        );
    }

    #[test]
    fn jsonl_into_inner_returns_the_underlying_reader() {
        let bytes = write_batches(&[&batch("inner", 1, 1.0)]);
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes.clone()));
        reader.next_record::<i64, i64, f64>().unwrap().unwrap();
        let cursor = reader.into_inner();
        assert!(cursor.position() > 0);
    }
}

#[cfg(test)]
mod publication_failure_tests {
    use super::{super::writer::AtomicFilePublisher, DatasetMetadata, JsonlTrajectoryWriter};
    use std::{
        fs,
        fs::File,
        io::{self, BufWriter, Write},
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    struct FailingFile {
        file: File,
        fail_writes: bool,
        fail_flush_after: Option<usize>,
        flushes: usize,
    }

    impl Write for FailingFile {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.fail_writes {
                return Err(io::Error::other("injected write failure"));
            }
            self.file.write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            if self
                .fail_flush_after
                .is_some_and(|failure| self.flushes >= failure)
            {
                return Err(io::Error::other("injected finish failure"));
            }
            self.flushes += 1;
            self.file.flush()
        }
    }

    fn destination() -> PathBuf {
        static NEXT_PATH: AtomicU64 = AtomicU64::new(0);
        let sequence = NEXT_PATH.fetch_add(1, Ordering::Relaxed);
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gymnasium-rs-jsonl-failure-{}-{timestamp}-{sequence}.jsonl",
            std::process::id()
        ))
    }

    fn temporary_outputs(destination: &Path) -> Vec<PathBuf> {
        let parent = destination.parent().unwrap_or_else(|| Path::new("."));
        let file_name = destination.file_name().unwrap().to_string_lossy();
        let prefix = format!(".{file_name}.gymnasium-rs-");
        fs::read_dir(parent)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with(&prefix))
            })
            .collect()
    }

    fn empty_batch() -> super::super::TrajectoryBatch<i64, i64, f64> {
        super::super::TrajectoryBatch::new(DatasetMetadata::new("failure", "rs/test"), vec![])
    }

    fn reset_only_batch(observations: &[f64]) -> super::super::TrajectoryBatch<f64, i64, f64> {
        use super::super::{AutoResetMode, Episode, ResetRecord, TensorRecord};

        let episodes = observations
            .iter()
            .map(|&value| Episode {
                worker_index: None,
                auto_reset_mode: AutoResetMode::None,
                reset: ResetRecord {
                    observation: TensorRecord::new(vec![1], vec![value]).unwrap(),
                    info: crate::Info::new(),
                },
                transitions: Vec::new(),
            })
            .collect();
        super::super::TrajectoryBatch::new(DatasetMetadata::new("refused", "rs/test"), episodes)
    }

    #[test]
    fn a_refused_direct_batch_writes_nothing_and_later_batches_stay_readable() {
        let mut output = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut output);
        // The second episode cannot be written, so none of the batch may be.
        writer
            .write_batch(&reset_only_batch(&[1.0, f64::NAN]))
            .unwrap_err();
        writer.write_batch(&reset_only_batch(&[2.0])).unwrap();
        writer.finish().unwrap();
        drop(writer);

        let mut reader = super::JsonlTrajectoryReader::new(output.as_slice());
        let batch = reader.next_batch::<f64, i64, f64>().unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.episodes()[0].reset().observation().values(), &[2.0]);
        assert!(reader.next_batch::<f64, i64, f64>().unwrap().is_none());
    }

    #[test]
    fn write_failure_preserves_destination_and_cleans_temp() {
        let path = destination();
        fs::write(&path, b"old destination").unwrap();
        let (file, publisher) = AtomicFilePublisher::create(&path).unwrap();
        let mut writer = JsonlTrajectoryWriter {
            writer: Some(BufWriter::new(FailingFile {
                file,
                fail_writes: true,
                fail_flush_after: None,
                flushes: 0,
            })),
            needs_separator: false,
            publisher: Some(publisher),
            limits: crate::DatasetLimits::default(),
            staged_batch_bytes: super::STAGED_BATCH_BYTES,
        };

        let error = writer.write_batch(&empty_batch()).unwrap_err();
        assert!(error.to_string().contains("injected write failure"));
        assert!(error.to_string().contains("destination was not published"));
        assert_eq!(fs::read(&path).unwrap(), b"old destination");
        assert_eq!(temporary_outputs(&path), [] as [PathBuf; 0]);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn finish_failure_preserves_destination_and_cleans_temp() {
        let path = destination();
        fs::write(&path, b"old destination").unwrap();
        let (file, publisher) = AtomicFilePublisher::create(&path).unwrap();
        let mut writer = JsonlTrajectoryWriter {
            writer: Some(BufWriter::new(FailingFile {
                file,
                fail_writes: false,
                fail_flush_after: Some(1),
                flushes: 0,
            })),
            needs_separator: false,
            publisher: Some(publisher),
            limits: crate::DatasetLimits::default(),
            staged_batch_bytes: super::STAGED_BATCH_BYTES,
        };

        writer.write_batch(&empty_batch()).unwrap();
        let error = writer.finish().unwrap_err();
        assert!(error.to_string().contains("injected finish failure"));
        assert!(error.to_string().contains("destination was not published"));
        assert_eq!(fs::read(&path).unwrap(), b"old destination");
        assert_eq!(temporary_outputs(&path), [] as [PathBuf; 0]);
        fs::remove_file(path).unwrap();
    }
}
