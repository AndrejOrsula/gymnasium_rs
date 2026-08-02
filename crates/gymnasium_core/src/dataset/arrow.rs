use super::writer::{preflight_output_paths, AtomicFilePublisher, TrajectoryWriter};
use super::{AutoResetMode, TrajectoryBatch, DATASET_SCHEMA_VERSION};
use crate::backend::DType;
use crate::{GymnasiumError, GymnasiumResult};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, RecordBatch, StringArray, UInt64Array,
};
use arrow_ipc::reader::FileReader;
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};
use std::{
    collections::HashMap,
    fs::File,
    io::Write,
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
        env_id: &str,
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
        writer.write(batch).map_err(|err| {
            GymnasiumError::ValueError(format!("Failed to write Arrow batch: {err}"))
        })?;
        tracing::debug!(
            format = "arrow",
            env_id = %env_id,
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
    /// Creates an Arrow IPC writer that publishes to `path` only after a
    /// successful write and finish.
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
            let record_batch = batch.to_arrow_record_batch()?;
            self.write_record_batch(&record_batch, batch.metadata().env_id(), batch.len())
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
    let file = File::open(path)?;
    let reader = FileReader::try_new(file, None).map_err(|err| {
        GymnasiumError::ValueError(format!("Failed to read Arrow IPC file: {err}"))
    })?;
    let schema = reader.schema();
    validate_arrow_schema(schema.as_ref())?;

    let mut summary = ArrowIpcSummary {
        metadata: schema.metadata().clone(),
        columns: arrow_columns(schema.as_ref()),
        num_batches: 0,
        num_rows: 0,
        num_reset_rows: 0,
        num_transition_rows: 0,
    };

    for batch in reader {
        let batch = batch.map_err(|err| {
            GymnasiumError::ValueError(format!("Failed to read Arrow IPC batch: {err}"))
        })?;
        validate_arrow_schema(batch.schema().as_ref())?;
        let episode_count = count_rows(&batch, &mut summary)?;
        let env_id = schema
            .metadata()
            .get("gymnasium_rs.env_id")
            .map(String::as_str)
            .unwrap_or("");
        tracing::debug!(
            format = "arrow",
            env_id = %env_id,
            episode_count,
            "trajectory batch read completed"
        );
    }

    Ok(summary)
}

impl<O, A, R> TrajectoryBatch<O, A, R>
where
    O: DType + serde::Serialize,
    A: DType + serde::Serialize,
    R: Copy + Into<f64>,
{
    pub fn to_arrow_record_batch(&self) -> GymnasiumResult<RecordBatch> {
        let mut episode_indices = Vec::new();
        let mut step_indices = Vec::new();
        let mut row_types = Vec::new();
        let mut worker_indices = Vec::new();
        let mut auto_reset_modes = Vec::new();
        let mut reset_observation_shapes = Vec::new();
        let mut reset_observation_values = Vec::new();
        let mut reset_infos = Vec::new();
        let mut rewards = Vec::new();
        let mut terminated = Vec::new();
        let mut truncated = Vec::new();
        let mut observation_shapes = Vec::new();
        let mut observation_values = Vec::new();
        let mut action_shapes = Vec::new();
        let mut action_values = Vec::new();
        let mut final_observation_shapes = Vec::new();
        let mut final_observation_values = Vec::new();
        let mut infos = Vec::new();

        for (episode_index, episode) in self.episodes().iter().enumerate() {
            episode_indices.push(episode_index as u64);
            step_indices.push(None);
            row_types.push("reset");
            worker_indices.push(episode.worker_index().map(|index| index as u64));
            auto_reset_modes.push(auto_reset_mode_name(episode.auto_reset_mode()));
            reset_observation_shapes.push(Some(to_json(episode.reset().observation().shape())?));
            reset_observation_values.push(Some(to_json(episode.reset().observation().values())?));
            reset_infos.push(Some(to_json(episode.reset().info())?));
            rewards.push(None);
            terminated.push(None);
            truncated.push(None);
            observation_shapes.push(None);
            observation_values.push(None);
            action_shapes.push(None);
            action_values.push(None);
            final_observation_shapes.push(None);
            final_observation_values.push(None);
            infos.push(None);

            for (step_index, transition) in episode.transitions().iter().enumerate() {
                episode_indices.push(episode_index as u64);
                step_indices.push(Some(step_index as u64));
                row_types.push("transition");
                worker_indices.push(episode.worker_index().map(|index| index as u64));
                auto_reset_modes.push(auto_reset_mode_name(episode.auto_reset_mode()));
                reset_observation_shapes.push(None);
                reset_observation_values.push(None);
                reset_infos.push(None);
                rewards.push(Some((*transition.reward()).into()));
                terminated.push(Some(transition.terminated()));
                truncated.push(Some(transition.truncated()));
                observation_shapes.push(Some(to_json(transition.observation().shape())?));
                observation_values.push(Some(to_json(transition.observation().values())?));
                action_shapes.push(Some(to_json(transition.action().shape())?));
                action_values.push(Some(to_json(transition.action().values())?));

                if let Some(final_observation) = transition.final_observation() {
                    final_observation_shapes.push(Some(to_json(final_observation.shape())?));
                    final_observation_values.push(Some(to_json(final_observation.values())?));
                } else {
                    final_observation_shapes.push(None);
                    final_observation_values.push(None);
                }

                infos.push(Some(to_json(transition.info())?));
            }
        }

        let arrays: Vec<ArrayRef> = vec![
            Arc::new(UInt64Array::from(episode_indices)),
            Arc::new(UInt64Array::from(step_indices)),
            Arc::new(StringArray::from(row_types)),
            Arc::new(UInt64Array::from(worker_indices)),
            Arc::new(StringArray::from(auto_reset_modes)),
            Arc::new(StringArray::from(reset_observation_shapes)),
            Arc::new(StringArray::from(reset_observation_values)),
            Arc::new(StringArray::from(reset_infos)),
            Arc::new(Float64Array::from(rewards)),
            Arc::new(BooleanArray::from(terminated)),
            Arc::new(BooleanArray::from(truncated)),
            Arc::new(StringArray::from(observation_shapes)),
            Arc::new(StringArray::from(observation_values)),
            Arc::new(StringArray::from(action_shapes)),
            Arc::new(StringArray::from(action_values)),
            Arc::new(StringArray::from(final_observation_shapes)),
            Arc::new(StringArray::from(final_observation_values)),
            Arc::new(StringArray::from(infos)),
        ];

        RecordBatch::try_new(Arc::new(arrow_schema(self)?), arrays)
            .map_err(|err| GymnasiumError::ValueError(format!("Invalid Arrow batch: {err}")))
    }

    pub fn write_arrow_ipc(&self, path: impl AsRef<Path>) -> GymnasiumResult<()> {
        let mut writer = ArrowIpcTrajectoryWriter::create(path, self)?;
        TrajectoryWriter::write_batch(&mut writer, self)?;
        writer.finish()
    }

    /// Publish requested JSONL and Arrow outputs independently and report exactly which earlier
    /// destinations were published if a later format fails. All aliases are rejected before any
    /// output is opened. Each individual destination is replaced only after its complete writer
    /// finishes successfully.
    pub fn write_jsonl_and_arrow(
        &self,
        jsonl_path: Option<&Path>,
        arrow_path: Option<&Path>,
    ) -> GymnasiumResult<Vec<PathBuf>>
    where
        R: serde::Serialize,
    {
        let requested_paths = jsonl_path.into_iter().chain(arrow_path).collect::<Vec<_>>();
        preflight_output_paths(&requested_paths).map_err(|source| {
            GymnasiumError::DatasetPublicationError {
                published_paths: Vec::new(),
                failed_path: None,
                source: Box::new(source),
            }
        })?;

        let mut published_paths = Vec::with_capacity(requested_paths.len());
        if let Some(path) = jsonl_path {
            let result = (|| {
                let mut writer = super::JsonlTrajectoryWriter::create(path)?;
                TrajectoryWriter::write_batch(&mut writer, self)?;
                writer.finish()
            })();
            if let Err(source) = result {
                return Err(GymnasiumError::DatasetPublicationError {
                    published_paths,
                    failed_path: Some(path.to_path_buf()),
                    source: Box::new(source),
                });
            }
            published_paths.push(path.to_path_buf());
        }

        if let Some(path) = arrow_path {
            if let Err(source) = self.write_arrow_ipc(path) {
                return Err(GymnasiumError::DatasetPublicationError {
                    published_paths,
                    failed_path: Some(path.to_path_buf()),
                    source: Box::new(source),
                });
            }
            published_paths.push(path.to_path_buf());
        }

        Ok(published_paths)
    }
}

fn arrow_schema<O, A, R>(batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<Schema> {
    Ok(Schema::new_with_metadata(
        required_arrow_fields()
            .into_iter()
            .map(|(name, data_type, nullable)| Field::new(name, data_type, nullable))
            .collect::<Vec<_>>(),
        arrow_metadata(batch)?,
    ))
}

fn validate_arrow_schema(schema: &Schema) -> GymnasiumResult<()> {
    match schema.metadata().get("gymnasium_rs.arrow_schema") {
        Some(version) if version == "experimental" => {}
        Some(version) => {
            return Err(GymnasiumError::ValueError(format!(
                "Unsupported gymnasium_rs.arrow_schema metadata: {version}"
            )));
        }
        None => {
            return Err(GymnasiumError::ValueError(
                "Missing gymnasium_rs.arrow_schema metadata".to_string(),
            ));
        }
    }

    let schema_version = schema
        .metadata()
        .get("gymnasium_rs.schema_version")
        .ok_or_else(|| {
            GymnasiumError::ValueError("Missing gymnasium_rs.schema_version metadata".to_string())
        })?;
    let schema_version = schema_version.parse::<u32>().map_err(|_| {
        GymnasiumError::ValueError(format!(
            "Invalid gymnasium_rs.schema_version metadata: {schema_version}"
        ))
    })?;
    if schema_version != DATASET_SCHEMA_VERSION {
        return Err(GymnasiumError::ValueError(format!(
            "Unsupported dataset schema version {schema_version}; expected {DATASET_SCHEMA_VERSION}"
        )));
    }

    for (name, expected_data_type, expected_nullable) in required_arrow_fields() {
        let field = schema
            .field_with_name(name)
            .map_err(|_| GymnasiumError::ValueError(format!("Missing Arrow column `{name}`")))?;
        if field.data_type() != &expected_data_type {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow column `{name}` has type {:?}, expected {:?}",
                field.data_type(),
                expected_data_type
            )));
        }
        if field.is_nullable() != expected_nullable {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow column `{name}` nullable={}, expected {}",
                field.is_nullable(),
                expected_nullable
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

fn count_rows(batch: &RecordBatch, summary: &mut ArrowIpcSummary) -> GymnasiumResult<usize> {
    let row_type = batch
        .column_by_name("row_type")
        .and_then(|column| column.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| {
            GymnasiumError::ValueError("Arrow column `row_type` is not Utf8".to_string())
        })?;

    summary.num_batches += 1;
    summary.num_rows += batch.num_rows();
    let mut episode_count = 0;

    for row_index in 0..row_type.len() {
        if row_type.is_null(row_index) {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow row_type is null at row {row_index}"
            )));
        }

        match row_type.value(row_index) {
            "reset" => {
                summary.num_reset_rows += 1;
                episode_count += 1;
            }
            "transition" => summary.num_transition_rows += 1,
            other => {
                return Err(GymnasiumError::ValueError(format!(
                    "Unsupported Arrow row_type `{other}` at row {row_index}"
                )));
            }
        }
    }

    Ok(episode_count)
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

fn to_json<T>(value: T) -> GymnasiumResult<String>
where
    T: serde::Serialize,
{
    serde_json::to_string(&value).map_err(|err| {
        GymnasiumError::ValueError(format!("Failed to serialize Arrow field: {err}"))
    })
}
