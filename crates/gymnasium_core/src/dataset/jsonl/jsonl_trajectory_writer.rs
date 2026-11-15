use super::super::finite_json::Finite;
use super::super::writer::{
    AtomicFilePublisher, TrajectoryWriter, Transaction, validate_direct_output_path,
};
use super::preflight;
use crate::dataset::{DatasetLimits, DatasetMetadata, Episode, TrajectoryBatch};
use crate::{DatasetLimit, GymnasiumError, GymnasiumResult};
use spool::Spool;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::iter;
use std::path::Path;
use std::str;

/// Writes trajectory batches as JSONL records, with transactional file creation and direct append modes.
pub struct JsonlTrajectoryWriter<W: Write> {
    transaction: Transaction<BufWriter<W>>,
    pub(super) needs_separator: bool,
    limits: DatasetLimits,
    /// Most checked bytes of one batch kept in memory between its check and its write;
    /// past it they are spooled. See [`STAGED_BATCH_BYTES`].
    pub(super) staged_batch_bytes: usize,
}

impl<W: Write> fmt::Debug for JsonlTrajectoryWriter<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JsonlTrajectoryWriter")
            .field("needs_separator", &self.needs_separator)
            .field("limits", &self.limits)
            .field("staged_batch_bytes", &self.staged_batch_bytes)
            .finish_non_exhaustive()
    }
}

/// The checked lines of a batch stay in memory while they fit in this many bytes. Past it, the
/// lines checked so far and every later one move to a [`Spool`]; on Unix and Windows that is a
/// temporary file, so memory stays near this budget plus one record rather than growing with the
/// batch, while other targets keep the spool in memory. Either way each record is serialized
/// exactly once, and the bytes written are the ones its check accepted.
const STAGED_BATCH_BYTES: usize = 64 * 1024 * 1024;

impl JsonlTrajectoryWriter<File> {
    /// Creates a transactional writer that stages output beside `path` and
    /// publishes it there only when [`Self::finish`] succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `path` fails
    /// [`preflight_output_paths`](crate::dataset::preflight_output_paths), has no
    /// file name, or the temporary output cannot be created. Returns
    /// [`GymnasiumError::IoError`] if `path` is relative and the current directory
    /// cannot be read.
    pub fn create(path: impl AsRef<Path>) -> GymnasiumResult<Self> {
        let (writer, publisher) = AtomicFilePublisher::create(path)?;
        Ok(Self {
            transaction: Transaction::new(BufWriter::new(writer), Some(publisher)),
            needs_separator: false,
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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `path` contains `..`, has a
    /// symlink or reparse-point ancestor or final target, its parent is not an
    /// existing real directory, or its identity cannot be proven under the
    /// platform name policy. Returns [`GymnasiumError::IoError`] if the current
    /// directory (for a relative path) cannot be read or the file cannot be opened
    /// or inspected.
    pub fn append(path: impl AsRef<Path>) -> GymnasiumResult<Self> {
        let path = validate_direct_output_path(path.as_ref())?;
        let writer = OpenOptions::new().create(true).append(true).open(&path)?;
        let needs_separator = writer.metadata()?.len() > 0;
        Ok(Self {
            transaction: Transaction::new(BufWriter::new(writer), None),
            needs_separator,
            limits: DatasetLimits::default(),
            staged_batch_bytes: STAGED_BATCH_BYTES,
        })
    }
}

impl<W> JsonlTrajectoryWriter<W>
where
    W: Write,
{
    /// Creates a writer over an output stream without transactional publication.
    #[must_use]
    pub fn new(writer: W) -> Self {
        Self {
            transaction: Transaction::new(BufWriter::new(writer), None),
            needs_separator: false,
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

    /// Serializes the batch's metadata record followed by one record per episode.
    ///
    /// Every record is serialized once and checked before any byte of the batch,
    /// an append separator included, is written; the checked bytes are the ones
    /// written. Checked records beyond 64 MiB per batch are staged in an unnamed
    /// temporary file in [`std::env::temp_dir`] (`TMPDIR` on Unix, owner-only
    /// there; `TMP` or `TEMP` on Windows, with that directory's access control)
    /// until the batch is written. Targets other than Unix and Windows,
    /// such as `wasm32-unknown-unknown`, have no temporary directory and keep
    /// them in memory.
    ///
    /// # Errors
    ///
    /// Before any byte is written, returns [`GymnasiumError::ValueError`] if the
    /// writer is finished or closed, the dataset schema version is unsupported, or
    /// a record cannot be serialized (for example a non-finite float),
    /// [`GymnasiumError::DatasetLimitExceeded`] if a record exceeds this writer's
    /// [`DatasetLimits`], and [`GymnasiumError::IoError`] if checked records
    /// cannot be staged in temporary storage. A failed output write or flush returns
    /// [`GymnasiumError::IoError`]. On a direct stream ([`Self::new`],
    /// [`Self::append`]) a failure after bytes were written also closes the
    /// writer, since the output may end in a partial record. On a transactional
    /// writer ([`Self::create`]) any failure discards the staged output, closes
    /// the writer, and is reported as [`GymnasiumError::ValueError`] noting that
    /// the destination was not published.
    pub fn write_batch<O, A, R>(&mut self, batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<()>
    where
        O: serde::Serialize,
        A: serde::Serialize,
        R: serde::Serialize,
    {
        let mut wrote_bytes = false;
        let result = (|| {
            super::super::validate_dataset_metadata_version(batch.metadata(), None)?;
            let writer = self.transaction.writer_mut().ok_or_else(|| {
                GymnasiumError::ValueError(
                    "Cannot write a trajectory batch after the writer finished".to_string(),
                )
            })?;

            let records = || {
                iter::once((
                    JsonlRecord::<&DatasetMetadata, &Episode<O, A, R>>::Metadata(batch.metadata()),
                    "metadata",
                ))
                .chain(
                    batch
                        .episodes()
                        .iter()
                        .map(|episode| (JsonlRecord::Episode(episode), "episode")),
                )
            };

            // Serialize every record once into a bounded buffer and run the
            // reader's preflight on it. A refused value, such as a non-finite
            // float, or a record the reader's budget would refuse, then fails
            // the batch before any byte reaches the output, so a direct stream
            // never holds a partial line and an append destination is unchanged.
            // The checked lines are the bytes written: they stay in memory up to
            // `staged_batch_bytes` and are spooled past it.
            let mut staging = CheckedStaging::new(self.staged_batch_bytes);
            let mut line = Vec::new();
            for (record, what) in records() {
                serialize_checked_record(&record, &self.limits, what, &mut line)?;
                staging.push(&line)?;
            }
            drop(line);
            staging.prepare()?;

            wrote_bytes = true;
            if self.needs_separator {
                // Blank lines are format-valid and ignored by the reader. Writing
                // one unconditional separator preserves append-only permissions
                // while preventing two JSON records from sharing a physical line.
                writer.write_all(b"\n")?;
                self.needs_separator = false;
            }
            staging.write_to(writer)?;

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
            Err(error) if wrote_bytes && !self.transaction.is_transactional() => {
                // A direct stream may now end inside a record. Discard the
                // unflushed tail and refuse later batches rather than append
                // records the reader could never reach.
                if let Some(writer) = self.transaction.take_writer() {
                    drop(writer.into_parts());
                }
                let note = "the output may end in a partial record and the writer is closed";
                Err(match error {
                    // An I/O failure keeps its type, so callers can still match on it.
                    GymnasiumError::IoError(io) => {
                        GymnasiumError::IoError(io::Error::new(io.kind(), format!("{io}; {note}")))
                    }
                    other => GymnasiumError::ValueError(format!("{other}; {note}")),
                })
            }
            Err(error) => Err(self.transaction.fail(error)),
        }
    }
}

impl<W> JsonlTrajectoryWriter<W>
where
    W: Write,
{
    /// Flushes the output and, for a writer from [`Self::create`], publishes it.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the writer was already finished
    /// or closed by a failed write. A flush failure returns
    /// [`GymnasiumError::IoError`] on a direct stream, or
    /// [`GymnasiumError::ValueError`] on a transactional writer, whose staged
    /// output is then discarded. Publication returns
    /// [`GymnasiumError::ValueError`] when the destination was not published, or
    /// [`GymnasiumError::DatasetPublicationDurabilityUnknown`] when it was
    /// published but parent-directory durability is unknown.
    pub fn finish(&mut self) -> GymnasiumResult<()> {
        self.transaction.finish_buffered()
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
        Self::write_batch(self, batch)
    }

    fn finish(&mut self) -> GymnasiumResult<()> {
        Self::finish(self)
    }
}

/// A buffer that stops accepting bytes once a record exceeds the byte budget.
struct BoundedRecord<'buffer> {
    bytes: &'buffer mut Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl Write for BoundedRecord<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.bytes.len().saturating_add(buf.len()) > self.limit {
            self.exceeded = true;
            return Err(io::Error::other("dataset record byte budget exceeded"));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Serializes one record into `line` as a newline-terminated JSONL line and
/// refuses it if a reader with `limits` would, before any byte reaches the
/// output. `line` is cleared first, so one buffer serves a whole batch.
fn serialize_checked_record<T: serde::Serialize>(
    record: &T,
    limits: &DatasetLimits,
    what: &str,
    line: &mut Vec<u8>,
) -> GymnasiumResult<()> {
    line.clear();
    let mut buffer = BoundedRecord {
        bytes: line,
        limit: limits.max_record_bytes(),
        exceeded: false,
    };
    let serialized = serde_json::to_writer(&mut buffer, &Finite(record))
        .and_then(|()| buffer.write_all(b"\n").map_err(serde_json::Error::io));
    if buffer.exceeded {
        let limit = super::super::limits::to_u64_saturating(limits.max_record_bytes());
        return Err(preflight::limit_error(
            DatasetLimit::RecordBytes,
            limit,
            limit.saturating_add(1),
            None,
        ));
    }
    serialized
        .map_err(|err| GymnasiumError::ValueError(format!("Failed to serialize {what}: {err}")))?;
    let line = str::from_utf8(buffer.bytes).map_err(|err| {
        GymnasiumError::ValueError(format!("Serialized {what} is not UTF-8: {err}"))
    })?;
    preflight::preflight_json(line, limits, None)?;
    Ok(())
}

/// The checked lines of one batch, held until every record has passed.
///
/// Lines stay in memory while they fit in the in-memory budget; the line that
/// would exceed it moves the batch to a [`Spool`], which then takes every later
/// line. Nothing here touches the output.
struct CheckedStaging {
    memory: Vec<u8>,
    memory_budget: usize,
    spool: Option<Spool>,
}

impl CheckedStaging {
    const fn new(memory_budget: usize) -> Self {
        Self {
            memory: Vec::new(),
            memory_budget,
            spool: None,
        }
    }

    fn push(&mut self, line: &[u8]) -> GymnasiumResult<()> {
        if self.spool.is_none() && self.memory.len().saturating_add(line.len()) > self.memory_budget
        {
            let mut spool = Spool::create().map_err(spool_error)?;
            spool.write_all(&self.memory).map_err(spool_error)?;
            self.memory = Vec::new();
            self.spool = Some(spool);
        }
        if let Some(spool) = self.spool.as_mut() {
            return spool.write_all(line).map_err(spool_error);
        }
        // Grow geometrically, but never past the budget, where the batch spills.
        let needed = self.memory.len() + line.len();
        if needed > self.memory.capacity() {
            let capacity = needed
                .max(self.memory.capacity().saturating_mul(2))
                .min(self.memory_budget);
            self.memory.reserve_exact(capacity - self.memory.len());
        }
        self.memory.extend_from_slice(line);
        Ok(())
    }

    /// Makes the staged bytes ready to copy, so that a spool failure still
    /// refuses the batch before any byte reaches the output.
    fn prepare(&mut self) -> GymnasiumResult<()> {
        self.spool
            .as_mut()
            .map_or(Ok(()), Spool::rewind)
            .map_err(spool_error)
    }

    /// Copies the staged bytes, in order, to `writer`.
    fn write_to(self, writer: &mut impl Write) -> io::Result<()> {
        match self.spool {
            Some(spool) => spool.write_to(writer),
            None => writer.write_all(&self.memory),
        }
    }
}

fn spool_error(error: io::Error) -> GymnasiumError {
    GymnasiumError::IoError(io::Error::new(
        error.kind(),
        format!("Failed to stage checked dataset records in temporary storage: {error}"),
    ))
}

/// Temporary storage for the checked lines of a batch past the in-memory
/// staging budget.
///
/// On Unix and Windows it is a file created exclusively in
/// [`std::env::temp_dir`] (mode `0600` on Unix; on Windows it inherits the
/// directory's access control, which for the default per-user `TEMP` is
/// private to the user) whose name is removed as soon as it is open, so a
/// process that dies afterwards leaves nothing behind. A name that cannot be
/// removed then is retried when the spool is dropped; if that also fails, or
/// the process dies first, the file stays in the temporary directory. Other targets, such as `wasm32-unknown-unknown` and WASI, have
/// no usable temporary directory (`temp_dir` panics there), so the spool keeps
/// the bytes in memory.
#[cfg(any(unix, windows))]
mod spool {
    use std::env;
    use std::fs::{self, File, OpenOptions};
    use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
    use std::path::PathBuf;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(test)]
    use std::cell::RefCell;
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;

    static SPOOL_COUNTER: AtomicU64 = AtomicU64::new(0);

    /// Write buffer of the spool file.
    const SPOOL_BUFFER_BYTES: usize = 256 * 1024;

    #[cfg(test)]
    thread_local! {
        /// Spool directory override for tests on this thread.
        pub(super) static DIRECTORY_OVERRIDE: RefCell<Option<PathBuf>> =
            const { RefCell::new(None) };
    }

    pub(super) struct Spool {
        // Dropped, and so closed, before `_name` removes a name that outlived creation.
        file: BufWriter<File>,
        _name: SpoolName,
        len: u64,
    }

    impl Spool {
        pub(super) fn create() -> io::Result<Self> {
            let directory = directory();
            let timestamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos());
            let process_id = process::id();
            for attempt in 0..128_u64 {
                let counter = SPOOL_COUNTER.fetch_add(1, Ordering::Relaxed);
                let path = directory.join(format!(
                    ".gymnasium-rs-jsonl-spool-{process_id}-{timestamp}-{counter}-{attempt}.tmp"
                ));
                let mut options = OpenOptions::new();
                options.read(true).write(true).create_new(true);
                #[cfg(unix)]
                options.mode(0o600);
                match options.open(&path) {
                    Ok(file) => {
                        // The open handle keeps the bytes; the name is not needed.
                        let name = fs::remove_file(&path).err().map(|_| path);
                        return Ok(Self {
                            file: BufWriter::with_capacity(SPOOL_BUFFER_BYTES, file),
                            _name: SpoolName(name),
                            len: 0,
                        });
                    }
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(error) => return Err(error),
                }
            }
            Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "failed to create a unique spool file in `{}`",
                    directory.display()
                ),
            ))
        }

        pub(super) fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
            self.file.write_all(bytes)?;
            self.len = self.len.saturating_add(bytes.len() as u64);
            Ok(())
        }

        pub(super) fn rewind(&mut self) -> io::Result<()> {
            self.file.flush()?;
            self.file.get_mut().seek(SeekFrom::Start(0)).map(|_| ())
        }

        pub(super) fn write_to(mut self, writer: &mut impl Write) -> io::Result<()> {
            let copied = io::copy(&mut self.file.get_mut().take(self.len), writer)?;
            if copied == self.len {
                Ok(())
            } else {
                Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "dataset staging spool ended after {copied} of {} bytes",
                        self.len
                    ),
                ))
            }
        }
    }

    fn directory() -> PathBuf {
        #[cfg(test)]
        if let Some(directory) = DIRECTORY_OVERRIDE.with(|directory| directory.borrow().clone()) {
            return directory;
        }
        env::temp_dir()
    }

    /// The spool's file name while it still exists.
    struct SpoolName(Option<PathBuf>);

    impl Drop for SpoolName {
        fn drop(&mut self) {
            if let Some(path) = self.0.take()
                && let Err(error) = fs::remove_file(&path)
                && error.kind() != io::ErrorKind::NotFound
            {
                tracing::debug!(path = ?path, ?error, "failed to clean up dataset staging spool");
            }
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod spool {
    use std::io::{self, Write};

    pub(super) struct Spool {
        bytes: Vec<u8>,
    }

    #[expect(
        clippy::unnecessary_wraps,
        clippy::unused_self,
        reason = "the in-memory spool keeps the file-backed spool's fallible interface"
    )]
    impl Spool {
        pub(super) const fn create() -> io::Result<Self> {
            Ok(Self { bytes: Vec::new() })
        }

        pub(super) fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
            self.bytes.extend_from_slice(bytes);
            Ok(())
        }

        pub(super) const fn rewind(&mut self) -> io::Result<()> {
            Ok(())
        }

        pub(super) fn write_to(self, writer: &mut impl Write) -> io::Result<()> {
            writer.write_all(&self.bytes)
        }
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
pub(super) enum JsonlRecord<M, E> {
    Metadata(M),
    Episode(E),
}

#[cfg(test)]
mod publication_failure_tests {
    use super::super::super::writer::AtomicFilePublisher;
    use super::JsonlTrajectoryWriter;
    use crate::dataset::{
        AutoResetMode, DatasetMetadata, Episode, JsonlTrajectoryReader, ResetRecord, TensorRecord,
        TrajectoryBatch,
    };
    use std::env;
    use std::fs;
    use std::fs::File;
    use std::io::{self, BufWriter, Write};
    use std::path::{Path, PathBuf};
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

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
        env::temp_dir().join(format!(
            "gymnasium-rs-jsonl-failure-{}-{timestamp}-{sequence}.jsonl",
            process::id()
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

    fn empty_batch() -> TrajectoryBatch<i64, i64, f64> {
        TrajectoryBatch::new(DatasetMetadata::new("failure", "rs/test"), vec![])
    }

    fn reset_only_batch(observations: &[f64]) -> TrajectoryBatch<f64, i64, f64> {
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
        TrajectoryBatch::new(DatasetMetadata::new("refused", "rs/test"), episodes)
    }

    #[test]
    fn a_refused_direct_batch_writes_nothing_and_later_batches_stay_readable() {
        let mut output = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut output);
        // The second episode cannot be written, so none of the batch may be.
        drop(
            writer
                .write_batch(&reset_only_batch(&[1.0, f64::NAN]))
                .unwrap_err(),
        );
        writer.write_batch(&reset_only_batch(&[2.0])).unwrap();
        writer.finish().unwrap();
        drop(writer);

        let mut reader = JsonlTrajectoryReader::new(output.as_slice());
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
            transaction: super::Transaction::new(
                BufWriter::new(FailingFile {
                    file,
                    fail_writes: true,
                    fail_flush_after: None,
                    flushes: 0,
                }),
                Some(publisher),
            ),
            needs_separator: false,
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
            transaction: super::Transaction::new(
                BufWriter::new(FailingFile {
                    file,
                    fail_writes: false,
                    fail_flush_after: Some(1),
                    flushes: 0,
                }),
                Some(publisher),
            ),
            needs_separator: false,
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

#[cfg(test)]
mod staging_tests {
    use super::JsonlTrajectoryWriter;
    use crate::dataset::{
        AutoResetMode, DatasetLimits, DatasetMetadata, Episode, JsonlTrajectoryReader, ResetRecord,
        TensorRecord, TrajectoryBatch,
    };
    use crate::{DatasetLimit, GymnasiumError};
    use std::cell::Cell;
    use std::env;
    use std::fs;
    use std::io;
    use std::path::PathBuf;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    /// The per-record budget of these tests.
    const RECORD_BYTES: usize = 1024;

    /// An observation whose serialized text grows on every pass, as a `Serialize`
    /// implementation reading shared mutable state would. Only its first pass fits
    /// [`RECORD_BYTES`].
    struct Growing {
        passes: Cell<usize>,
    }

    impl serde::Serialize for Growing {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let pass = self.passes.get();
            self.passes.set(pass + 1);
            let width = if pass == 0 { 8 } else { 4 * RECORD_BYTES };
            serializer.serialize_str(&"x".repeat(width))
        }
    }

    fn limits() -> DatasetLimits {
        DatasetLimits::new().with_max_record_bytes(RECORD_BYTES)
    }

    fn batch<O>(name: &str, values: Vec<O>) -> TrajectoryBatch<O, i64, f64> {
        let episodes = values
            .into_iter()
            .map(|value| Episode {
                worker_index: None,
                auto_reset_mode: AutoResetMode::None,
                reset: ResetRecord {
                    observation: TensorRecord::new(vec![1], vec![value]).unwrap(),
                    info: crate::Info::new(),
                },
                transitions: Vec::new(),
            })
            .collect();
        TrajectoryBatch::new(DatasetMetadata::new(name, "rs/test"), episodes)
    }

    fn growing_batch(episodes: usize) -> TrajectoryBatch<Growing, i64, f64> {
        batch(
            "growing",
            (0..episodes)
                .map(|_| Growing {
                    passes: Cell::new(0),
                })
                .collect(),
        )
    }

    fn passes(batch: &TrajectoryBatch<Growing, i64, f64>) -> Vec<usize> {
        batch
            .episodes()
            .iter()
            .map(|episode| episode.reset().observation().values()[0].passes.get())
            .collect()
    }

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(ToString::to_string).collect()
    }

    /// Reads `bytes` back under [`limits`], refusing any record the writer should
    /// not have written, and returns each batch's observation strings.
    fn read_back(bytes: &[u8]) -> Vec<Vec<String>> {
        assert!(
            bytes
                .split_inclusive(|byte| *byte == b'\n')
                .all(|line| line.len() <= RECORD_BYTES),
            "a written line exceeds the per-record budget"
        );
        let mut reader = JsonlTrajectoryReader::new_with_limits(bytes, limits());
        let mut batches = Vec::new();
        while let Some(batch) = reader.next_batch::<String, i64, f64>().unwrap() {
            batches.push(
                batch
                    .episodes()
                    .iter()
                    .map(|episode| episode.reset().observation().values()[0].clone())
                    .collect(),
            );
        }
        batches
    }

    fn destination(name: &str) -> PathBuf {
        static NEXT_PATH: AtomicU64 = AtomicU64::new(0);
        let sequence = NEXT_PATH.fetch_add(1, Ordering::Relaxed);
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        env::temp_dir().join(format!(
            "gymnasium-rs-jsonl-staging-{name}-{}-{timestamp}-{sequence}.jsonl",
            process::id()
        ))
    }

    fn existing_destination(name: &str) -> (PathBuf, Vec<u8>) {
        let path = destination(name);
        let mut writer = JsonlTrajectoryWriter::create(&path).unwrap();
        writer
            .write_batch(&batch("existing", strings(&["a"])))
            .unwrap();
        writer.finish().unwrap();
        drop(writer);
        let existing = fs::read(&path).unwrap();
        (path, existing)
    }

    fn assert_record_bytes_refusal(error: &GymnasiumError) {
        assert!(
            matches!(
                error,
                GymnasiumError::DatasetLimitExceeded {
                    resource: DatasetLimit::RecordBytes,
                    ..
                }
            ),
            "{error:?}"
        );
    }

    #[test]
    fn a_spooled_batch_is_serialized_once_and_writes_its_checked_bytes() {
        let batch = growing_batch(3);
        let mut output = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut output).with_limits(limits());
        // Past the in-memory staging budget from the first record on.
        writer.staged_batch_bytes = 0;
        writer.write_batch(&batch).unwrap();
        writer.finish().unwrap();
        drop(writer);

        assert_eq!(read_back(&output), [strings(&["xxxxxxxx"; 3])]);
        assert_eq!(passes(&batch), [1, 1, 1]);
    }

    #[test]
    fn an_appended_spooled_batch_is_serialized_once_and_writes_its_checked_bytes() {
        let (path, existing) = existing_destination("append-growing");
        let batch = growing_batch(2);
        let mut writer = JsonlTrajectoryWriter::append(&path)
            .unwrap()
            .with_limits(limits());
        writer.staged_batch_bytes = 0;
        writer.write_batch(&batch).unwrap();
        writer.finish().unwrap();
        drop(writer);

        assert_eq!(passes(&batch), [1, 1]);
        let output = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert_eq!(output[..existing.len()], existing);
        assert_eq!(output[existing.len()], b'\n');
        assert_eq!(
            read_back(&output),
            [strings(&["a"]), strings(&["xxxxxxxx"; 2])]
        );
    }

    #[test]
    fn a_batch_spilled_after_its_first_record_writes_the_staged_bytes() {
        let values = || vec![1.5, -2.0, 1e-7];
        let mut staged = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut staged);
        writer.write_batch(&batch("spill", values())).unwrap();
        drop(writer);
        let metadata_line = staged.iter().position(|byte| *byte == b'\n').unwrap() + 1;

        let mut spilled = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut spilled);
        // The metadata record fits in memory; the first episode moves it to the spool.
        writer.staged_batch_bytes = metadata_line;
        writer.write_batch(&batch("spill", values())).unwrap();
        drop(writer);
        assert_eq!(spilled, staged);
    }

    #[test]
    fn a_refused_spooled_batch_writes_no_byte_to_a_direct_stream() {
        let mut expected = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut expected);
        writer.needs_separator = true;
        writer
            .write_batch(&batch("after", strings(&["y"])))
            .unwrap();
        drop(writer);

        let mut output = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut output).with_limits(limits());
        writer.staged_batch_bytes = 0;
        // As on an appended stream, a separator is pending; a refusal must not write it.
        writer.needs_separator = true;
        // The last record serializes but exceeds the per-record budget.
        let oversized = "x".repeat(4 * RECORD_BYTES);
        let error = writer
            .write_batch(&batch("refused", strings(&["x", "x", &oversized])))
            .unwrap_err();
        assert_record_bytes_refusal(&error);
        // The last record cannot be serialized at all.
        let error = writer
            .write_batch(&batch("unserializable", vec![1.0, f64::NAN]))
            .unwrap_err();
        assert!(matches!(error, GymnasiumError::ValueError(_)), "{error:?}");
        // Neither refusal closed the stream or wrote a byte, separator included.
        writer
            .write_batch(&batch("after", strings(&["y"])))
            .unwrap();
        writer.finish().unwrap();
        drop(writer);
        assert_eq!(output, expected);
    }

    #[test]
    fn a_refused_spooled_batch_leaves_an_append_destination_unchanged() {
        let (path, existing) = existing_destination("append-refused");
        let mut writer = JsonlTrajectoryWriter::append(&path)
            .unwrap()
            .with_limits(limits());
        writer.staged_batch_bytes = 0;
        let oversized = "x".repeat(4 * RECORD_BYTES);
        let error = writer
            .write_batch(&batch("refused", strings(&["x", &oversized])))
            .unwrap_err();
        assert_record_bytes_refusal(&error);
        let error = writer
            .write_batch(&batch("unserializable", vec![1.0, f64::NAN]))
            .unwrap_err();
        assert!(matches!(error, GymnasiumError::ValueError(_)), "{error:?}");
        writer.finish().unwrap();
        drop(writer);

        let output = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert_eq!(output, existing);
    }

    /// Points this thread's spools at `directory` until the guard drops.
    #[cfg(any(unix, windows))]
    struct SpoolDirectory;

    #[cfg(any(unix, windows))]
    impl SpoolDirectory {
        fn set(directory: PathBuf) -> Self {
            super::spool::DIRECTORY_OVERRIDE
                .with(|current| *current.borrow_mut() = Some(directory));
            Self
        }
    }

    #[cfg(any(unix, windows))]
    impl Drop for SpoolDirectory {
        fn drop(&mut self) {
            super::spool::DIRECTORY_OVERRIDE.with(|current| current.borrow_mut().take());
        }
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn a_spool_that_cannot_be_created_refuses_before_any_direct_output() {
        let _spool = SpoolDirectory::set(destination("missing-spool-directory"));
        let mut expected = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut expected);
        writer.needs_separator = true;
        writer
            .write_batch(&batch("after", strings(&["y"])))
            .unwrap();
        drop(writer);

        let mut output = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut output);
        writer.needs_separator = true;
        writer.staged_batch_bytes = 0;
        let error = writer
            .write_batch(&batch("spooled", strings(&["x"])))
            .unwrap_err();
        match &error {
            GymnasiumError::IoError(io_error) => {
                assert_eq!(io_error.kind(), io::ErrorKind::NotFound, "{io_error}");
                assert!(
                    io_error.to_string().contains("temporary storage"),
                    "{io_error}"
                );
                assert!(
                    !io_error.to_string().contains("partial record"),
                    "{io_error}"
                );
            }
            other => panic!("expected a typed I/O error, got {other:?}"),
        }
        // The refusal wrote nothing and left the stream open.
        writer.staged_batch_bytes = super::STAGED_BATCH_BYTES;
        writer
            .write_batch(&batch("after", strings(&["y"])))
            .unwrap();
        writer.finish().unwrap();
        drop(writer);
        assert_eq!(output, expected);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn a_spool_failure_discards_a_transaction_and_keeps_its_destination() {
        let _spool = SpoolDirectory::set(destination("missing-spool-directory"));
        let path = destination("transaction");
        fs::write(&path, b"old destination").unwrap();
        let mut writer = JsonlTrajectoryWriter::create(&path).unwrap();
        writer.staged_batch_bytes = 0;
        let error = writer
            .write_batch(&batch("spooled", strings(&["x"])))
            .unwrap_err();
        assert!(matches!(error, GymnasiumError::ValueError(_)), "{error:?}");
        assert!(error.to_string().contains("temporary storage"), "{error}");
        assert!(
            error.to_string().contains("destination was not published"),
            "{error}"
        );
        assert!(writer.finish().is_err());
        drop(writer);

        let parent = path.parent().unwrap();
        let prefix = format!(".{}.gymnasium-rs-", path.file_name().unwrap().display());
        let leftovers = fs::read_dir(parent)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().starts_with(&prefix))
            .count();
        let output = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert_eq!(output, b"old destination");
        assert_eq!(leftovers, 0);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn spools_leave_no_file_behind() {
        let directory = destination("spool-directory");
        fs::create_dir(&directory).unwrap();
        let spool = SpoolDirectory::set(directory.clone());
        let entries = || fs::read_dir(&directory).unwrap().count();

        let mut output = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut output).with_limits(limits());
        writer.staged_batch_bytes = 0;
        writer
            .write_batch(&batch("written", strings(&["x"; 3])))
            .unwrap();
        assert_eq!(entries(), 0);
        let oversized = "x".repeat(4 * RECORD_BYTES);
        let error = writer
            .write_batch(&batch("refused", strings(&["x", &oversized])))
            .unwrap_err();
        assert_record_bytes_refusal(&error);
        assert_eq!(entries(), 0);
        writer.finish().unwrap();
        drop(writer);
        drop(spool);
        fs::remove_dir(&directory).unwrap();
        assert_eq!(read_back(&output), [strings(&["x"; 3])]);
    }
}
