use super::writer::{
    AtomicFilePublisher, TrajectoryWriter, Transaction, validate_direct_output_path,
};
use super::{
    DatasetLimits, DatasetMetadata, Episode, TrajectoryBatch, finite_json::Finite,
    limits::to_u64_saturating, validate_dataset_metadata_version,
};
use crate::{DatasetLimit, GymnasiumError, GymnasiumResult};
use preflight::{limit_error, preflight_json};
use std::{
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    path::Path,
};

mod preflight;
mod reader;

pub use reader::{JsonlRecordLocation, JsonlTrajectoryReader, JsonlTrajectoryRecord};

pub struct JsonlTrajectoryWriter<W: Write> {
    transaction: Transaction<BufWriter<W>>,
    needs_separator: bool,
    limits: DatasetLimits,
    /// Most serialized bytes of one batch kept from its check for its write; see
    /// [`STAGED_BATCH_BYTES`].
    staged_batch_bytes: usize,
}

impl<W: Write> std::fmt::Debug for JsonlTrajectoryWriter<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JsonlTrajectoryWriter")
            .field("needs_separator", &self.needs_separator)
            .field("limits", &self.limits)
            .field("staged_batch_bytes", &self.staged_batch_bytes)
            .finish_non_exhaustive()
    }
}

/// A batch whose serialized records fit in this many bytes is written from the lines its
/// pre-write check produced, so it is serialized once. A larger batch is serialized again,
/// record by record, while it is written, so memory stays near one record rather than growing
/// with the batch.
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
    /// # Errors
    ///
    /// Before any byte is written, returns [`GymnasiumError::ValueError`] if the
    /// writer is finished or closed, the dataset schema version is unsupported, or
    /// a record cannot be serialized (for example a non-finite float), and
    /// [`GymnasiumError::DatasetLimitExceeded`] if a record exceeds this writer's
    /// [`DatasetLimits`]. A failed output write or flush returns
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
            validate_dataset_metadata_version(batch.metadata(), None)?;
            let writer = self.transaction.writer_mut().ok_or_else(|| {
                GymnasiumError::ValueError(
                    "Cannot write a trajectory batch after the writer finished".to_string(),
                )
            })?;

            let records = || {
                std::iter::once((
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

            // Serialize every record into a bounded buffer and run the
            // reader's preflight on it. A refused value, such as a non-finite
            // float, or a record the reader's budget would refuse, then fails
            // the batch before any byte reaches the output, so a direct stream
            // never holds a partial line. The checked lines are kept for the
            // write while the batch stays within `staged_batch_bytes`.
            let mut staged = Some(Vec::new());
            let mut staged_bytes = 0_usize;
            for (record, what) in records() {
                let line = serialize_checked_record(&record, &self.limits, what)?;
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
                // Re-run serialization record by record for batches over the staging budget.
                let mut line = Vec::new();
                for (record, what) in records() {
                    line.clear();
                    serde_json::to_writer(&mut line, &Finite(&record)).map_err(|err| {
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
                    GymnasiumError::IoError(io) => GymnasiumError::IoError(std::io::Error::new(
                        io.kind(),
                        format!("{io}; {note}"),
                    )),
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
        let limit = to_u64_saturating(limits.max_record_bytes());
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

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(tag = "type", content = "payload", rename_all = "snake_case")]
enum JsonlRecord<M, E> {
    Metadata(M),
    Episode(E),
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
