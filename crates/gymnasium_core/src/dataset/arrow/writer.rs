//! Arrow IPC trajectory writer and complete-file convenience method.

use super::super::writer::{AtomicFilePublisher, TrajectoryWriter, Transaction};
use super::TrajectoryBatch;
use super::schema;
use crate::backend::DType;
use crate::{GymnasiumError, GymnasiumResult};
use arrow_array::RecordBatch;
use arrow_ipc::writer::FileWriter;
use arrow_schema::Schema;
use serde::Serialize;
use std::fmt::{Debug, Formatter};
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

/// Streams trajectory batches to an Arrow IPC file writer.
pub struct ArrowIpcTrajectoryWriter<W: Write> {
    transaction: Transaction<FileWriter<W>>,
    schema: Arc<Schema>,
}

impl<W: Write> Debug for ArrowIpcTrajectoryWriter<W> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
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
        Self::from_schema(
            writer,
            Arc::new(schema::arrow_schema(representative_batch)?),
        )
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
        O: DType + Serialize,
        A: DType + Serialize,
        R: Copy + Into<f64>,
    {
        let schema = Arc::new(schema::arrow_schema(representative_batch)?);
        let (file, publisher) = AtomicFilePublisher::create(path)?;
        Self::from_schema_with_publisher(file, schema, publisher)
    }
}

impl<W, O, A, R> TrajectoryWriter<O, A, R> for ArrowIpcTrajectoryWriter<W>
where
    W: Write,
    O: DType + Serialize,
    A: DType + Serialize,
    R: Copy + Into<f64>,
{
    fn write_batch(&mut self, batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<()> {
        let result = (|| {
            let metadata = schema::arrow_metadata(batch)?;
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

impl<O, A, R> TrajectoryBatch<O, A, R>
where
    O: DType + Serialize,
    A: DType + Serialize,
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
