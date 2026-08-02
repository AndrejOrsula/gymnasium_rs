use super::writer::{
    fail_transactional_writer, finish_buffered_writer, AtomicFilePublisher, TrajectoryWriter,
};
use super::{DatasetMetadata, Episode, TrajectoryBatch, DATASET_SCHEMA_VERSION};
use crate::{GymnasiumError, GymnasiumResult};
use std::{
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

pub struct JsonlTrajectoryWriter<W: Write> {
    writer: Option<BufWriter<W>>,
    needs_separator: bool,
    publisher: Option<AtomicFilePublisher>,
}

/// Streaming reader for batches written by [`JsonlTrajectoryWriter`].
///
/// Appended files are returned one batch at a time. Physical blank lines are
/// ignored but still count toward line-numbered diagnostics.
pub struct JsonlTrajectoryReader<B: BufRead> {
    reader: B,
    line: String,
    line_number: usize,
    pending_metadata: Option<(DatasetMetadata, usize)>,
}

impl JsonlTrajectoryWriter<File> {
    pub fn create(path: impl AsRef<Path>) -> GymnasiumResult<Self> {
        let (writer, publisher) = AtomicFilePublisher::create(path)?;
        Ok(Self {
            writer: Some(BufWriter::new(writer)),
            needs_separator: false,
            publisher: Some(publisher),
        })
    }

    pub fn append(path: impl AsRef<Path>) -> GymnasiumResult<Self> {
        let writer = OpenOptions::new().create(true).append(true).open(path)?;
        let needs_separator = writer.metadata()?.len() > 0;
        Ok(Self {
            writer: Some(BufWriter::new(writer)),
            needs_separator,
            publisher: None,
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
        }
    }

    pub fn write_batch<O, A, R>(&mut self, batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<()>
    where
        O: serde::Serialize,
        A: serde::Serialize,
        R: serde::Serialize,
    {
        let result = (|| {
            let writer = self.writer.as_mut().ok_or_else(|| {
                GymnasiumError::ValueError(
                    "Cannot write a trajectory batch after the writer finished".to_string(),
                )
            })?;

            if self.needs_separator {
                // Blank lines are format-valid and ignored by the reader. Writing
                // one unconditional separator preserves append-only permissions
                // while preventing two JSON records from sharing a physical line.
                writer.write_all(b"\n")?;
                self.needs_separator = false;
            }

            let metadata_record: JsonlRecord<&DatasetMetadata, &Episode<O, A, R>> =
                JsonlRecord::Metadata(batch.metadata());
            serde_json::to_writer(&mut *writer, &metadata_record).map_err(|err| {
                GymnasiumError::ValueError(format!("Failed to serialize metadata: {err}"))
            })?;
            writer.write_all(b"\n")?;

            for episode in batch.episodes() {
                let episode_record: JsonlRecord<&DatasetMetadata, &Episode<O, A, R>> =
                    JsonlRecord::Episode(episode);
                serde_json::to_writer(&mut *writer, &episode_record).map_err(|err| {
                    GymnasiumError::ValueError(format!("Failed to serialize episode: {err}"))
                })?;
                writer.write_all(b"\n")?;
            }

            writer.flush()?;
            Ok(())
        })();

        match result {
            Ok(()) => {
                tracing::debug!(
                    format = "jsonl",
                    env_id = %batch.metadata().env_id(),
                    episode_count = batch.len(),
                    "trajectory batch write completed"
                );
                Ok(())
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
        Ok(Self::new(BufReader::new(File::open(path)?)))
    }
}

impl<B> JsonlTrajectoryReader<B>
where
    B: BufRead,
{
    /// Wraps an existing buffered reader at physical line one.
    #[must_use]
    pub fn new(reader: B) -> Self {
        Self {
            reader,
            line: String::new(),
            line_number: 0,
            pending_metadata: None,
        }
    }

    /// Reads the next appended trajectory batch.
    ///
    /// A metadata record starts a batch and the next metadata record starts the
    /// following batch. EOF returns the active final batch once, then `None`.
    pub fn next_batch<O, A, R>(&mut self) -> GymnasiumResult<Option<TrajectoryBatch<O, A, R>>>
    where
        O: serde::de::DeserializeOwned,
        A: serde::de::DeserializeOwned,
        R: serde::de::DeserializeOwned,
    {
        let mut metadata = match self.pending_metadata.take() {
            Some((metadata, line_number)) => {
                validate_jsonl_metadata(&metadata, line_number)?;
                Some(metadata)
            }
            None => None,
        };
        let mut episodes = Vec::new();

        loop {
            self.line.clear();
            if self.reader.read_line(&mut self.line)? == 0 {
                let batch = metadata.map(|metadata| TrajectoryBatch::new(metadata, episodes));
                if let Some(batch) = batch.as_ref() {
                    log_batch_read(batch);
                }
                return Ok(batch);
            }
            self.line_number = self.line_number.saturating_add(1);
            if self.line.trim().is_empty() {
                continue;
            }

            let record =
                serde_json::from_str::<JsonlRecord<DatasetMetadata, Episode<O, A, R>>>(&self.line)
                    .map_err(|err| {
                        GymnasiumError::ValueError(format!(
                            "Failed to deserialize trajectory record at line {}: {err}",
                            self.line_number
                        ))
                    })?;

            match record {
                JsonlRecord::Metadata(next_metadata) => {
                    if let Some(current_metadata) = metadata.take() {
                        self.pending_metadata = Some((next_metadata, self.line_number));
                        let batch = TrajectoryBatch::new(current_metadata, episodes);
                        log_batch_read(&batch);
                        return Ok(Some(batch));
                    }
                    validate_jsonl_metadata(&next_metadata, self.line_number)?;
                    metadata = Some(next_metadata);
                }
                JsonlRecord::Episode(episode) => {
                    if metadata.is_none() {
                        return Err(GymnasiumError::ValueError(format!(
                            "Trajectory episode at line {} appeared before metadata",
                            self.line_number
                        )));
                    }
                    episodes.push(episode);
                }
            }
        }
    }
}

fn log_batch_read<O, A, R>(batch: &TrajectoryBatch<O, A, R>) {
    tracing::debug!(
        format = "jsonl",
        env_id = %batch.metadata().env_id(),
        episode_count = batch.len(),
        "trajectory batch read completed"
    );
}

fn validate_jsonl_metadata(metadata: &DatasetMetadata, line_number: usize) -> GymnasiumResult<()> {
    if metadata.schema_version() != DATASET_SCHEMA_VERSION {
        return Err(GymnasiumError::ValueError(format!(
            "Unsupported dataset schema version {} at line {line_number}; expected {}",
            metadata.schema_version(),
            DATASET_SCHEMA_VERSION
        )));
    }
    Ok(())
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
        AutoResetMode, DatasetMetadata, Episode, Info, ResetRecord, TensorRecord, TrajectoryBatch,
        Transition, DATASET_SCHEMA_VERSION,
    };
    use super::{JsonlRecord, JsonlTrajectoryReader, JsonlTrajectoryWriter};
    use std::time::{SystemTime, UNIX_EPOCH};
    use std::{fs, io::Cursor};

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

    #[test]
    fn jsonl_reader_accepts_blank_only_input_as_empty() {
        let mut reader = JsonlTrajectoryReader::new(Cursor::new("\n \n\t\n"));
        assert_eq!(reader.next_batch::<i64, i64, f64>().unwrap(), None);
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
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gymnasium-rs-jsonl-failure-{}-{timestamp}.jsonl",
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
        };

        let error = writer.write_batch(&empty_batch()).unwrap_err();
        assert!(error.to_string().contains("injected write failure"));
        assert!(error.to_string().contains("destination was not published"));
        assert_eq!(fs::read(&path).unwrap(), b"old destination");
        assert!(temporary_outputs(&path).is_empty());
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
        };

        writer.write_batch(&empty_batch()).unwrap();
        let error = writer.finish().unwrap_err();
        assert!(error.to_string().contains("injected finish failure"));
        assert!(error.to_string().contains("destination was not published"));
        assert_eq!(fs::read(&path).unwrap(), b"old destination");
        assert!(temporary_outputs(&path).is_empty());
        fs::remove_file(path).unwrap();
    }
}
