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

use super::writer::{preflight_output_paths, AtomicFilePublisher, TrajectoryWriter};
use super::{
    validate_final_observation_rule, validate_tensor_element_count, AutoResetMode, DatasetMetadata,
    EpisodeContinuity, TrajectoryBatch, DATASET_SCHEMA_VERSION,
};
use crate::backend::DType;
use crate::{GymnasiumError, GymnasiumResult, Info};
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
    validate_arrow_metadata_consistency(schema.as_ref())?;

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

/// Rejects Arrow schema metadata whose flattened keys disagree with the
/// complete serialized [`DatasetMetadata`] record.
fn validate_arrow_metadata_consistency(schema: &Schema) -> GymnasiumResult<()> {
    let metadata = schema.metadata();
    let complete = metadata
        .get("gymnasium_rs.dataset_metadata")
        .ok_or_else(|| {
            GymnasiumError::ValueError("Missing gymnasium_rs.dataset_metadata metadata".to_string())
        })?;
    let complete: DatasetMetadata = serde_json::from_str(complete).map_err(|err| {
        GymnasiumError::ValueError(format!(
            "Invalid gymnasium_rs.dataset_metadata metadata: {err}"
        ))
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
            .ok_or_else(|| GymnasiumError::ValueError(format!("Missing {key} metadata")))?;
        if actual != &expected {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow metadata `{key}` value `{actual}` does not match `{expected}` from the complete gymnasium_rs.dataset_metadata record"
            )));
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
    row_index: usize,
    row_type: &str,
) -> GymnasiumResult<()> {
    if column.is_null(row_index) {
        Ok(())
    } else {
        Err(GymnasiumError::ValueError(format!(
            "Arrow {row_type} row {row_index}: column `{name}` must be null"
        )))
    }
}

fn require_utf8<'a>(
    column: &'a StringArray,
    name: &str,
    row_index: usize,
    row_type: &str,
) -> GymnasiumResult<&'a str> {
    if column.is_null(row_index) {
        return Err(GymnasiumError::ValueError(format!(
            "Arrow {row_type} row {row_index}: column `{name}` must not be null"
        )));
    }
    Ok(column.value(row_index))
}

fn parse_json_column<T>(payload: &str, name: &str, row_index: usize) -> GymnasiumResult<T>
where
    T: serde::de::DeserializeOwned,
{
    serde_json::from_str(payload).map_err(|err| {
        GymnasiumError::ValueError(format!("Arrow row {row_index} column `{name}`: {err}"))
    })
}

/// Parses and count-validates one shape/values column pair through the
/// dataset-domain tensor rule.
fn parse_tensor_columns(
    shapes: &StringArray,
    values: &StringArray,
    shape_name: &str,
    values_name: &str,
    row_index: usize,
    row_type: &str,
) -> GymnasiumResult<Vec<usize>> {
    let shape: Vec<usize> = parse_json_column(
        require_utf8(shapes, shape_name, row_index, row_type)?,
        shape_name,
        row_index,
    )?;
    let values: Vec<serde_json::Value> = parse_json_column(
        require_utf8(values, values_name, row_index, row_type)?,
        values_name,
        row_index,
    )?;
    validate_tensor_element_count(&shape, values.len()).map_err(|error| {
        GymnasiumError::ValueError(format!("Arrow {row_type} row {row_index}: {error}"))
    })?;
    Ok(shape)
}

fn validate_auto_reset_mode(mode: &str, row_index: usize) -> GymnasiumResult<()> {
    match mode {
        "none" | "next_step" | "same_step" => Ok(()),
        other => Err(GymnasiumError::ValueError(format!(
            "Arrow row {row_index} has unsupported auto_reset_mode `{other}`"
        ))),
    }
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
fn count_rows(batch: &RecordBatch, summary: &mut ArrowIpcSummary) -> GymnasiumResult<usize> {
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

    summary.num_batches += 1;
    summary.num_rows += batch.num_rows();
    let mut episode_count: u64 = 0;
    let mut current: Option<EpisodeRowScan> = None;

    for row_index in 0..batch.num_rows() {
        if row_types.is_null(row_index) {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow row_type is null at row {row_index}"
            )));
        }
        if episode_indices.is_null(row_index) {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow episode_index is null at row {row_index}"
            )));
        }
        let episode_index = episode_indices.value(row_index);
        let worker_index =
            (!worker_indices.is_null(row_index)).then(|| worker_indices.value(row_index));
        let auto_reset_mode = require_utf8(auto_reset_modes, "auto_reset_mode", row_index, "data")?;
        validate_auto_reset_mode(auto_reset_mode, row_index)?;

        match row_types.value(row_index) {
            "reset" => {
                if episode_index != episode_count {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow reset row {row_index} has episode_index {episode_index}, expected {episode_count}"
                    )));
                }
                require_null(step_indices, "step_index", row_index, "reset")?;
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
                    require_null(column, name, row_index, "reset")?;
                }
                let reset_shape = parse_tensor_columns(
                    reset_observation_shapes,
                    reset_observation_values,
                    "reset_observation_shape",
                    "reset_observation_values",
                    row_index,
                    "reset",
                )?;
                parse_json_column::<Info>(
                    require_utf8(reset_infos, "reset_info", row_index, "reset")?,
                    "reset_info",
                    row_index,
                )?;

                current = Some(EpisodeRowScan {
                    episode_index,
                    worker_index,
                    auto_reset_mode: auto_reset_mode.to_string(),
                    continuity: EpisodeContinuity::new(&reset_shape),
                    next_step_index: 0,
                });
                episode_count += 1;
                summary.num_reset_rows += 1;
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
                        "Arrow transition row {row_index}: column `step_index` must not be null"
                    )));
                }
                let step_index = step_indices.value(row_index);
                if step_index != scan.next_step_index {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} has step_index {step_index}, expected {}",
                        scan.next_step_index
                    )));
                }
                for (column, name) in [
                    (
                        reset_observation_shapes as &dyn Array,
                        "reset_observation_shape",
                    ),
                    (reset_observation_values, "reset_observation_values"),
                    (reset_infos, "reset_info"),
                ] {
                    require_null(column, name, row_index, "transition")?;
                }
                for (column, name) in [
                    (rewards as &dyn Array, "reward"),
                    (terminations, "terminated"),
                    (truncations, "truncated"),
                ] {
                    if column.is_null(row_index) {
                        return Err(GymnasiumError::ValueError(format!(
                            "Arrow transition row {row_index}: column `{name}` must not be null"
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
                    row_index,
                    "transition",
                )?;
                let action_shape = parse_tensor_columns(
                    action_shapes,
                    action_values,
                    "action_shape",
                    "action_values",
                    row_index,
                    "transition",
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
                        row_index,
                        "transition",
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
                let step_index = usize::try_from(step_index).map_err(|_| {
                    GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} step_index {step_index} does not fit in usize"
                    ))
                })?;
                scan.continuity
                    .admit_transition(
                        step_index,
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
                    require_utf8(infos, "info", row_index, "transition")?,
                    "info",
                    row_index,
                )?;
                scan.next_step_index += 1;
                summary.num_transition_rows += 1;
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
