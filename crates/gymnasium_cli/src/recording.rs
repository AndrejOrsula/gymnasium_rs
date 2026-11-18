#[cfg(all(feature = "envs", feature = "dataset"))]
use std::collections::BTreeMap;
#[cfg(all(feature = "envs", feature = "dataset"))]
use std::fmt::Debug;
#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
use std::fs::File;
use std::path::Path;
#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
use std::path::PathBuf;

#[cfg(all(feature = "envs", feature = "dataset"))]
use gymnasium::GymnasiumError;
#[cfg(all(feature = "envs", feature = "dataset"))]
use gymnasium::InfoValue;
#[cfg(all(feature = "envs", feature = "dataset"))]
use gymnasium::TrajectoryWriter;
#[cfg(all(feature = "envs", feature = "dataset"))]
use gymnasium::envs::NativeRolloutChunking;
#[cfg(all(feature = "envs", feature = "dataset"))]
use gymnasium::envs::{
    NativeActionKind, NativeEnvCatalog, NativeEnvVariant, NativeRecordedStep,
    NativeRecordedVectorStep, NativeRolloutConfig, NativeVectorEnvConfig,
    NativeVectorRolloutConfig,
};
use gymnasium::{RenderMode, VectorAutoResetMode};

use crate::args::ParamArgs;
#[cfg(all(feature = "envs", feature = "dataset"))]
use crate::formatting;
use crate::{CliError, CliResult};
#[cfg(all(feature = "envs", feature = "dataset"))]
use crate::{native_env, params};

#[derive(Clone, Debug)]
#[cfg_attr(
    not(all(feature = "envs", feature = "dataset")),
    allow(dead_code, reason = "only native recording uses this request")
)]
pub(super) struct RecordRolloutRequest<'request> {
    pub(super) env_id: &'request str,
    pub(super) steps: u64,
    pub(super) seed: u64,
    pub(super) render_mode: RenderMode,
    pub(super) num_envs: usize,
    pub(super) auto_reset_mode: VectorAutoResetMode,
    pub(super) chunk_episodes: usize,
    pub(super) max_active_episode_transitions: usize,
    pub(super) max_active_episode_bytes: usize,
    pub(super) record_path: Option<&'request Path>,
    pub(super) arrow_path: Option<&'request Path>,
    /// Construction-time parameter overrides and row options, unresolved: the schema that gives
    /// them meaning belongs to the environment this request and its options select.
    pub(super) params: &'request ParamArgs,
}

#[cfg(all(feature = "envs", feature = "dataset"))]
pub(super) fn record_rollout(request: RecordRolloutRequest<'_>) -> CliResult<()> {
    #[cfg(not(feature = "arrow"))]
    if request.arrow_path.is_some() {
        return Err(arrow_unavailable(request.env_id, request.arrow_path));
    }

    if request.num_envs == 0 {
        return Err(CliError::unsupported(
            "record --num-envs must be greater than zero",
        ));
    }

    let requested_output_paths = [request.record_path, request.arrow_path]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    let pinned_output_paths =
        gymnasium::pin_output_paths(&requested_output_paths).map_err(|source| {
            GymnasiumError::DatasetPublicationError {
                published_paths: Vec::new(),
                failed_path: None,
                source: Box::new(source),
            }
        })?;
    let mut pinned_output_paths = pinned_output_paths.into_iter();
    let pinned_record_path = if request.record_path.is_some() {
        Some(pinned_output_paths.next().ok_or_else(|| {
            GymnasiumError::ValueError(
                "Pinned dataset output paths did not preserve the JSONL destination".to_string(),
            )
        })?)
    } else {
        None
    };
    let pinned_arrow_path = if request.arrow_path.is_some() {
        Some(pinned_output_paths.next().ok_or_else(|| {
            GymnasiumError::ValueError(
                "Pinned dataset output paths did not preserve the Arrow destination".to_string(),
            )
        })?)
    } else {
        None
    };
    let pinned_output_refs = [pinned_record_path.as_deref(), pinned_arrow_path.as_deref()]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    preflight_recording_output_paths(&pinned_output_refs)?;

    let catalog = native_env::catalog()?;
    let variant = native_env::resolve_env(&catalog, request.env_id, &request.params.option)?;
    let descriptor = native_env::variant_descriptor(&catalog, &variant)?;
    let canonical_id = variant.row_id();
    let param_overrides = native_env::resolve_overrides(&descriptor, &request.params.param)?;
    preflight_streaming_recording(&catalog, &request, &variant, &param_overrides)?;
    // Keep the printed summary aligned with the schema. The native recorder owns the
    // corresponding env_params metadata tag for CLI and direct Rust callers alike.
    let param_tag = params::summarize_overrides(&descriptor.params_schema(), &param_overrides);

    let chunking = NativeRolloutChunking::new(request.chunk_episodes)
        .and_then(|chunking| {
            chunking.with_max_active_episode_transitions(request.max_active_episode_transitions)
        })
        .and_then(|chunking| {
            chunking.with_max_active_episode_bytes(request.max_active_episode_bytes)
        })?;
    let metadata = if request.num_envs > 1 {
        gymnasium::DatasetMetadata::new("gymnasium_cli_vector_rollout", canonical_id)
            .with_tag("schema", "experimental")
            .with_tag("env_source", "rust")
            .with_tag("source", "gymnasium_cli")
            .with_tag("num_envs", request.num_envs.to_string())
            .with_tag("auto_reset_mode", request.auto_reset_mode.as_str())
    } else {
        gymnasium::DatasetMetadata::new("gymnasium_cli_rollout", canonical_id)
            .with_tag("schema", "experimental")
            .with_tag("env_source", "rust")
            .with_tag("source", "gymnasium_cli")
    };
    let metadata = metadata.with_identity(variant.identity().clone());
    let recorder = gymnasium::envs::NativeRolloutRecorder::new(&catalog);
    let continuous = descriptor.action_kind() == NativeActionKind::Continuous;

    outln!("env_id: {}", formatting::escape_terminal_text(canonical_id));
    outln!(
        "options: {}",
        formatting::escape_terminal_text(&formatting::option_text(variant.options()))
    );
    if !param_tag.is_empty() {
        outln!("params: {}", formatting::escape_terminal_text(&param_tag));
    }
    if request.num_envs > 1 {
        outln!("num_envs: {}", request.num_envs);
        outln!("auto_reset_mode: {}", request.auto_reset_mode.as_str());
    }

    // The action dtype is part of the writer's type, so the two families take separate branches
    // that differ only in that type and in which recorder entry point they call. Everything the
    // operator sees is produced by the shared printers above, so the two families print alike.
    // Each execution builds only its own rollout config, so the overrides move into it.
    let writer_limits = recording_writer_limits(request.max_active_episode_transitions);
    let report = if request.num_envs > 1 {
        let cfg = NativeVectorRolloutConfig::new(variant.row_id(), request.num_envs, request.steps)
            .with_options(variant.options().clone())
            .with_seed(request.seed)
            .with_render_mode(request.render_mode)
            .with_auto_reset_mode(request.auto_reset_mode)
            .with_metadata_name("gymnasium_cli_vector_rollout")
            .with_tag("source", "gymnasium_cli")
            .with_params_map(param_overrides);
        if continuous {
            let mut writer = streaming_writer::<f32>(
                pinned_record_path.as_deref(),
                pinned_arrow_path.as_deref(),
                metadata,
                writer_limits,
            )?;
            let report = recorder.record_continuous_vector_rollout_to_with_observer(
                cfg,
                chunking,
                &mut writer,
                print_vector_reset,
                print_vector_step,
            )?;
            writer.finish()?;
            report
        } else {
            let mut writer = streaming_writer::<usize>(
                pinned_record_path.as_deref(),
                pinned_arrow_path.as_deref(),
                metadata,
                writer_limits,
            )?;
            let report = recorder.record_vector_rollout_to_with_observer(
                cfg,
                chunking,
                &mut writer,
                print_vector_reset,
                print_vector_step,
            )?;
            writer.finish()?;
            report
        }
    } else {
        let cfg = NativeRolloutConfig::new(variant.row_id(), request.steps)
            .with_options(variant.options().clone())
            .with_seed(request.seed)
            .with_render_mode(request.render_mode)
            .with_metadata_name("gymnasium_cli_rollout")
            .with_tag("source", "gymnasium_cli")
            .with_params_map(param_overrides);
        if continuous {
            let mut writer = streaming_writer::<f32>(
                pinned_record_path.as_deref(),
                pinned_arrow_path.as_deref(),
                metadata,
                writer_limits,
            )?;
            let report = recorder.record_continuous_rollout_to_with_observer(
                cfg,
                chunking,
                &mut writer,
                print_scalar_reset,
                print_scalar_step,
            )?;
            writer.finish()?;
            report
        } else {
            let mut writer = streaming_writer::<usize>(
                pinned_record_path.as_deref(),
                pinned_arrow_path.as_deref(),
                metadata,
                writer_limits,
            )?;
            let report = recorder.record_rollout_to_with_observer(
                cfg,
                chunking,
                &mut writer,
                print_scalar_reset,
                print_scalar_step,
            )?;
            writer.finish()?;
            report
        }
    };

    print_published_outputs(pinned_record_path.as_deref(), pinned_arrow_path.as_deref());
    tracing::info!(
        recorded_steps = report.recorded_steps(),
        episodes_written = report.episodes_written(),
        chunks_written = report.chunks_written(),
        execution = if request.num_envs > 1 {
            "vector"
        } else {
            "scalar"
        },
        "CLI streamed recording published"
    );

    Ok(())
}

#[cfg(all(feature = "envs", feature = "dataset"))]
fn preflight_recording_output_paths(output_paths: &[&Path]) -> CliResult<()> {
    for path in output_paths {
        gymnasium::preflight_output_paths(&[*path]).map_err(|source| {
            GymnasiumError::DatasetPublicationError {
                published_paths: Vec::new(),
                failed_path: Some((*path).to_path_buf()),
                source: Box::new(source),
            }
        })?;
    }
    if output_paths.len() > 1 {
        gymnasium::preflight_output_paths(output_paths).map_err(|source| {
            GymnasiumError::DatasetPublicationError {
                published_paths: Vec::new(),
                failed_path: None,
                source: Box::new(source),
            }
        })?;
    }
    Ok(())
}

/// Print one scalar step exactly as the command always has, for either action family.
#[cfg(all(feature = "envs", feature = "dataset"))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "the recorder's observer signature returns `Result`"
)]
fn print_scalar_step<A>(step: &NativeRecordedStep<A>) -> gymnasium::GymnasiumResult<()>
where
    A: gymnasium::DType,
{
    outln!(
        "step={} reward={} terminated={} truncated={} observation={}",
        step.step_index(),
        step.reward(),
        step.terminated(),
        step.truncated(),
        summarize_tensor_record(step.observation())
    );
    if !step.render_text().is_empty() {
        outln!(
            "{}",
            formatting::escape_terminal_text_preserving_newlines(step.render_text())
        );
    }
    Ok(())
}

/// Print one vector step exactly as the command always has, for either action family.
#[cfg(all(feature = "envs", feature = "dataset"))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "the recorder's observer signature returns `Result`"
)]
fn print_vector_step<A>(step: &NativeRecordedVectorStep<A>) -> gymnasium::GymnasiumResult<()>
where
    A: gymnasium::DType,
{
    outln!(
        "step={} rewards={:?} terminations={:?} truncations={:?} worker_steps={} observations={}",
        step.step_index(),
        step.rewards(),
        step.terminations(),
        step.truncations(),
        summarize_vector_worker_steps(step.worker_steps()),
        summarize_tensor_record(step.observations())
    );
    for text in step.render_texts() {
        if !text.is_empty() {
            outln!(
                "{}",
                formatting::escape_terminal_text_preserving_newlines(text)
            );
        }
    }
    Ok(())
}

#[cfg(all(feature = "envs", feature = "dataset"))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "the recorder's observer signature returns `Result`"
)]
fn print_scalar_reset(
    reset_observation: &gymnasium::TensorRecord<f32>,
    reset_render_text: &str,
) -> gymnasium::GymnasiumResult<()> {
    outln!("reset: {}", summarize_tensor_record(reset_observation));
    if !reset_render_text.is_empty() {
        outln!(
            "{}",
            formatting::escape_terminal_text_preserving_newlines(reset_render_text)
        );
    }
    Ok(())
}

#[cfg(all(feature = "envs", feature = "dataset"))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "the recorder's observer signature returns `Result`"
)]
fn print_vector_reset(
    reset_observations: &gymnasium::TensorRecord<f32>,
    reset_render_texts: &[String],
) -> gymnasium::GymnasiumResult<()> {
    outln!("reset: {}", summarize_tensor_record(reset_observations));
    for text in reset_render_texts {
        if !text.is_empty() {
            outln!(
                "{}",
                formatting::escape_terminal_text_preserving_newlines(text)
            );
        }
    }
    Ok(())
}

/// The per-record budget the JSONL writer enforces for one `record` run.
///
/// The library writer refuses a record its reader budget would refuse. For `record` the
/// recorder's `--max-episode-transitions` and `--max-episode-bytes` caps are the admission
/// policy instead: they bound each episode before it is written, and a writer refusal at a later
/// chunk would discard the whole run. The logical-byte cap is not a serialized-size bound (an
/// `f32` costs 4 logical bytes and up to about 15 JSON bytes), so the writer applies no byte,
/// element or string budget of its own, keeps the transition budget at the recorder's cap, and
/// keeps the reader's nesting-depth bound. Reading a large file back needs matching `watch`
/// limits.
#[cfg(all(feature = "envs", feature = "dataset"))]
fn recording_writer_limits(max_episode_transitions: usize) -> gymnasium::DatasetLimits {
    gymnasium::DatasetLimits::default()
        .with_max_transitions_per_episode(
            max_episode_transitions
                .max(gymnasium::DatasetLimits::DEFAULT_MAX_TRANSITIONS_PER_EPISODE),
        )
        .with_max_record_bytes(usize::MAX)
        .with_max_total_bytes(u64::MAX)
        .with_max_json_elements(usize::MAX)
        .with_max_tensor_elements(usize::MAX)
        .with_max_string_bytes(usize::MAX)
}

#[cfg(all(feature = "envs", feature = "dataset"))]
fn preflight_streaming_recording(
    catalog: &NativeEnvCatalog,
    request: &RecordRolloutRequest<'_>,
    variant: &NativeEnvVariant,
    param_overrides: &BTreeMap<String, InfoValue>,
) -> gymnasium::GymnasiumResult<()> {
    let descriptor = catalog.descriptor_with_options(variant.row_id(), variant.options())?;
    let capability = if request.num_envs > 1 {
        descriptor.capabilities().streaming_recording_vector()
    } else {
        descriptor.capabilities().streaming_recording_scalar()
    };
    if !capability.is_supported() {
        return Err(GymnasiumError::UnsupportedEnvironmentCapability {
            environment_id: descriptor.id().to_string(),
            capability: if request.num_envs > 1 {
                "vector trajectory recording"
            } else {
                "trajectory recording"
            },
        });
    }
    let continuous = descriptor.action_kind() == NativeActionKind::Continuous;

    if request.num_envs > 1 {
        let worker_offset = u64::try_from(request.num_envs - 1).map_err(|_| {
            GymnasiumError::InvalidConfigError(
                "Native vector env worker count does not fit in u64 seed arithmetic".to_string(),
            )
        })?;
        request.seed.checked_add(worker_offset).ok_or_else(|| {
            GymnasiumError::InvalidConfigError(format!(
                "Native vector env seed overflows u64 at worker {}",
                request.num_envs - 1
            ))
        })?;
        let cfg = NativeVectorEnvConfig::new(variant.row_id(), request.num_envs)
            .with_options(variant.options().clone())
            .with_seed(request.seed)
            .with_render_mode(request.render_mode.clone())
            .with_auto_reset_mode(request.auto_reset_mode)
            .with_params_map(param_overrides.clone());
        if continuous {
            let mut env = catalog.make_continuous_vector(cfg)?;
            gymnasium::VectorEnv::close(&mut env)?;
        } else {
            let mut env = catalog.make_discrete_vector(cfg)?;
            gymnasium::VectorEnv::close(&mut env)?;
        }
    } else {
        let cfg = native_env::env_config(variant)
            .with_seed(request.seed)
            .with_render_mode(request.render_mode.clone())
            .with_params_map(param_overrides.clone());
        if continuous {
            let mut env = catalog.make_continuous(cfg)?;
            gymnasium::Env::close(&mut env)?;
        } else {
            let mut env = catalog.make_discrete(cfg)?;
            gymnasium::Env::close(&mut env)?;
        }
    }

    Ok(())
}

#[cfg(not(all(feature = "envs", feature = "dataset")))]
pub(super) fn record_rollout(request: RecordRolloutRequest<'_>) -> CliResult<()> {
    if let Some(path) = request.record_path {
        Err(recording_unavailable(request.env_id, Some(path)))
    } else {
        Err(arrow_unavailable(request.env_id, request.arrow_path))
    }
}

#[cfg(not(all(feature = "envs", feature = "dataset")))]
fn recording_unavailable(env_id: &str, path: Option<&Path>) -> CliError {
    let suffix = path.map_or_else(String::new, |path| format!(" at '{}'", path.display()));
    CliError::unsupported(format!(
        "trajectory recording for '{env_id}'{suffix} requires rebuilding the CLI with the dataset feature"
    ))
}

#[cfg(any(
    not(all(feature = "envs", feature = "dataset")),
    all(feature = "envs", feature = "dataset", not(feature = "arrow"))
))]
fn arrow_unavailable(env_id: &str, path: Option<&Path>) -> CliError {
    let suffix = path.map_or_else(String::new, |path| format!(" at '{}'", path.display()));
    CliError::unsupported(format!(
        "Arrow export for '{env_id}'{suffix} requires rebuilding the CLI with the arrow feature"
    ))
}

#[cfg(all(feature = "envs", feature = "dataset"))]
fn summarize_vector_worker_steps(worker_steps: &[gymnasium::VectorWorkerStep]) -> String {
    use std::fmt::Write as _;

    let mut summary = String::from("[");
    for (index, worker) in worker_steps.iter().enumerate() {
        if index != 0 {
            summary.push_str(", ");
        }
        let _ = write!(
            summary,
            "{}:{}",
            worker.worker_index(),
            worker.kind().as_str()
        );
    }
    summary.push(']');
    summary
}

#[cfg(all(feature = "envs", feature = "dataset"))]
fn print_published_outputs(record_path: Option<&Path>, arrow_path: Option<&Path>) {
    if let Some(path) = record_path {
        outln!(
            "recorded: {}",
            formatting::escape_terminal_text(&path.to_string_lossy())
        );
    }
    if let Some(path) = arrow_path {
        outln!(
            "arrow: {}",
            formatting::escape_terminal_text(&path.to_string_lossy())
        );
    }
}

#[cfg(all(feature = "envs", feature = "dataset"))]
fn summarize_tensor_record<T>(record: &gymnasium::TensorRecord<T>) -> String
where
    T: gymnasium::DType + Debug,
{
    // One buffer for the whole preview: the previous form allocated a `String`
    // per value plus a `Vec` plus the joined result.
    use std::fmt::Write as _;
    let mut values = String::from("[");
    for (index, value) in record.values().iter().take(6).enumerate() {
        if index != 0 {
            values.push_str(", ");
        }
        let _ = write!(values, "{value:?}");
    }
    if record.values().len() > 6 {
        values.push_str(", ...");
    }
    values.push(']');

    format!("shape={:?} values={values}", record.shape())
}

#[cfg(all(feature = "envs", feature = "dataset"))]
struct DynTrajectoryWriter<A = usize>(Box<dyn TrajectoryWriter<f32, A, f32>>);

#[cfg(all(feature = "envs", feature = "dataset"))]
impl<A> TrajectoryWriter<f32, A, f32> for DynTrajectoryWriter<A> {
    fn write_batch(
        &mut self,
        batch: &gymnasium::TrajectoryBatch<f32, A, f32>,
    ) -> gymnasium::GymnasiumResult<()> {
        self.0.write_batch(batch)
    }

    fn finish(&mut self) -> gymnasium::GymnasiumResult<()> {
        self.0.finish()
    }
}

#[cfg(all(feature = "envs", feature = "dataset", not(feature = "arrow")))]
fn streaming_writer<A>(
    record_path: Option<&Path>,
    _arrow_path: Option<&Path>,
    _metadata: gymnasium::DatasetMetadata,
    limits: gymnasium::DatasetLimits,
) -> CliResult<DynTrajectoryWriter<A>>
where
    A: gymnasium::DType + serde::Serialize + 'static,
{
    let path = record_path.ok_or_else(|| {
        CliError::unsupported("a JSONL output path is required when the arrow feature is disabled")
    })?;
    Ok(DynTrajectoryWriter(Box::new(
        gymnasium::JsonlTrajectoryWriter::create(path)?.with_limits(limits),
    )))
}

#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
struct DelayedArrowWriter {
    path: PathBuf,
    metadata: gymnasium::DatasetMetadata,
    writer: Option<gymnasium::ArrowIpcTrajectoryWriter<File>>,
}

#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
impl DelayedArrowWriter {
    fn new(path: &Path, metadata: gymnasium::DatasetMetadata) -> Self {
        Self {
            path: path.to_path_buf(),
            metadata,
            writer: None,
        }
    }

    fn ensure_writer<A>(
        &mut self,
        batch: &gymnasium::TrajectoryBatch<f32, A, f32>,
    ) -> gymnasium::GymnasiumResult<&mut gymnasium::ArrowIpcTrajectoryWriter<File>>
    where
        A: gymnasium::DType + serde::Serialize,
    {
        match &mut self.writer {
            Some(writer) => Ok(writer),
            slot @ None => Ok(slot.insert(gymnasium::ArrowIpcTrajectoryWriter::create(
                &self.path, batch,
            )?)),
        }
    }
}

#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
impl<A> TrajectoryWriter<f32, A, f32> for DelayedArrowWriter
where
    A: gymnasium::DType + serde::Serialize,
{
    fn write_batch(
        &mut self,
        batch: &gymnasium::TrajectoryBatch<f32, A, f32>,
    ) -> gymnasium::GymnasiumResult<()> {
        self.ensure_writer(batch)?.write_batch(batch)
    }

    fn finish(&mut self) -> gymnasium::GymnasiumResult<()> {
        let writer = match &mut self.writer {
            Some(writer) => writer,
            slot @ None => {
                let batch = gymnasium::TrajectoryBatch::<f32, A, f32>::new(
                    self.metadata.clone(),
                    Vec::new(),
                );
                slot.insert(gymnasium::ArrowIpcTrajectoryWriter::create(
                    &self.path, &batch,
                )?)
            }
        };
        writer.finish()
    }
}

#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
#[expect(
    clippy::large_enum_variant,
    reason = "a stream owns exactly one writer for its whole life"
)]
enum StreamingOutputWriter {
    Jsonl(gymnasium::JsonlTrajectoryWriter<File>),
    Arrow(DelayedArrowWriter),
    Both {
        jsonl_path: PathBuf,
        arrow_path: PathBuf,
        jsonl: gymnasium::JsonlTrajectoryWriter<File>,
        arrow: DelayedArrowWriter,
    },
}

#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
impl<A> TrajectoryWriter<f32, A, f32> for StreamingOutputWriter
where
    A: gymnasium::DType + serde::Serialize,
{
    fn write_batch(
        &mut self,
        batch: &gymnasium::TrajectoryBatch<f32, A, f32>,
    ) -> gymnasium::GymnasiumResult<()> {
        match self {
            Self::Jsonl(writer) => writer.write_batch(batch),
            Self::Arrow(writer) => writer.write_batch(batch),
            Self::Both {
                jsonl_path,
                arrow_path,
                jsonl,
                arrow,
            } => {
                if let Err(source) = jsonl.write_batch(batch) {
                    return Err(aggregate_publication_error(
                        Vec::new(),
                        Some(jsonl_path.clone()),
                        source,
                    ));
                }
                if let Err(source) = arrow.write_batch(batch) {
                    return Err(aggregate_publication_error(
                        Vec::new(),
                        Some(arrow_path.clone()),
                        source,
                    ));
                }
                Ok(())
            }
        }
    }

    fn finish(&mut self) -> gymnasium::GymnasiumResult<()> {
        match self {
            Self::Jsonl(writer) => writer.finish(),
            Self::Arrow(writer) => TrajectoryWriter::<f32, A, f32>::finish(writer),
            Self::Both {
                jsonl_path,
                arrow_path,
                jsonl,
                arrow,
            } => {
                if let Err(source) = jsonl.finish() {
                    return Err(aggregate_publication_error(
                        Vec::new(),
                        Some(jsonl_path.clone()),
                        source,
                    ));
                }
                if let Err(source) = TrajectoryWriter::<f32, A, f32>::finish(arrow) {
                    return Err(aggregate_publication_error(
                        vec![jsonl_path.clone()],
                        Some(arrow_path.clone()),
                        source,
                    ));
                }
                Ok(())
            }
        }
    }
}

#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
fn aggregate_publication_error(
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

#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
fn streaming_writer<A>(
    record_path: Option<&Path>,
    arrow_path: Option<&Path>,
    metadata: gymnasium::DatasetMetadata,
    limits: gymnasium::DatasetLimits,
) -> CliResult<DynTrajectoryWriter<A>>
where
    A: gymnasium::DType + serde::Serialize + 'static,
{
    let writer = match (record_path, arrow_path) {
        (Some(record_path), Some(arrow_path)) => {
            let jsonl = gymnasium::JsonlTrajectoryWriter::create(record_path)
                .map_err(|source| {
                    aggregate_publication_error(Vec::new(), Some(record_path.to_path_buf()), source)
                })?
                .with_limits(limits);
            StreamingOutputWriter::Both {
                jsonl_path: record_path.to_path_buf(),
                arrow_path: arrow_path.to_path_buf(),
                jsonl,
                arrow: DelayedArrowWriter::new(arrow_path, metadata),
            }
        }
        (Some(record_path), None) => StreamingOutputWriter::Jsonl(
            gymnasium::JsonlTrajectoryWriter::create(record_path)?.with_limits(limits),
        ),
        (None, Some(arrow_path)) => {
            StreamingOutputWriter::Arrow(DelayedArrowWriter::new(arrow_path, metadata))
        }
        (None, None) => {
            return Err(CliError::unsupported(
                "streamed recording requires a JSONL or Arrow output path",
            ));
        }
    };
    Ok(DynTrajectoryWriter(Box::new(writer)))
}

#[cfg(all(test, feature = "envs", feature = "dataset", feature = "arrow"))]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};
    use std::{env, fs, process};

    use gymnasium::{Episode, JsonlTrajectoryReader};

    use super::*;

    fn test_path(label: &str) -> PathBuf {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock must be after the Unix epoch")
            .as_nanos();
        env::temp_dir().join(format!(
            "gymnasium-cli-recording-{label}-{}-{timestamp}",
            process::id()
        ))
    }

    fn temporary_outputs(destination: &Path) -> Vec<PathBuf> {
        let parent = destination.parent().unwrap_or_else(|| Path::new("."));
        let file_name = destination
            .file_name()
            .expect("test output path must have a file name")
            .to_string_lossy();
        let prefix = format!(".{file_name}.gymnasium-rs-");
        fs::read_dir(parent)
            .expect("test output directory must be readable")
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with(&prefix))
            })
            .collect()
    }

    #[test]
    fn both_writer_reports_jsonl_published_when_arrow_finish_fails() {
        let jsonl_path = test_path("partial-jsonl");
        let arrow_path = test_path("partial-arrow");
        let metadata = gymnasium::DatasetMetadata::new("test", "rs/test");
        let batch = gymnasium::TrajectoryBatch::<f32, usize, f32>::new(metadata, Vec::new());
        let mut writer = StreamingOutputWriter::Both {
            jsonl_path: jsonl_path.clone(),
            arrow_path: arrow_path.clone(),
            jsonl: gymnasium::JsonlTrajectoryWriter::create(&jsonl_path)
                .expect("JSONL writer must create the test output"),
            arrow: DelayedArrowWriter::new(
                &arrow_path,
                gymnasium::DatasetMetadata::new("test", "rs/test"),
            ),
        };

        writer
            .write_batch(&batch)
            .expect("test batch must be written before Arrow finish fails");
        fs::write(&arrow_path, b"replacement").expect("replacement Arrow file must be written");
        let error = TrajectoryWriter::<f32, usize, f32>::finish(&mut writer).unwrap_err();

        match &error {
            GymnasiumError::DatasetPublicationError {
                published_paths,
                failed_path,
                ..
            } => {
                assert_eq!(published_paths, &vec![jsonl_path.clone()]);
                assert_eq!(failed_path, &Some(arrow_path.clone()));
            }
            other => panic!("expected structured publication error, got {other:?}"),
        }
        assert!(jsonl_path.exists());
        assert_eq!(
            fs::read(&arrow_path).expect("replacement Arrow file must be readable"),
            b"replacement"
        );
        assert!(!error.to_string().contains("published paths: []"));

        fs::remove_file(jsonl_path).expect("published JSONL test file must be removable");
        fs::remove_file(arrow_path).expect("replacement Arrow test file must be removable");
    }

    #[test]
    fn both_writer_reports_no_publication_when_arrow_batch_write_fails() {
        let jsonl_path = test_path("write-jsonl");
        let missing_parent = test_path("write-missing-parent");
        let arrow_path = missing_parent.join("trajectory.arrow");
        let metadata = gymnasium::DatasetMetadata::new("test", "rs/test");
        let batch = gymnasium::TrajectoryBatch::<f32, usize, f32>::new(metadata, Vec::new());
        let mut writer = StreamingOutputWriter::Both {
            jsonl_path: jsonl_path.clone(),
            arrow_path: arrow_path.clone(),
            jsonl: gymnasium::JsonlTrajectoryWriter::create(&jsonl_path)
                .expect("JSONL writer must create the test output"),
            arrow: DelayedArrowWriter::new(
                &arrow_path,
                gymnasium::DatasetMetadata::new("test", "rs/test"),
            ),
        };

        let error = writer.write_batch(&batch).unwrap_err();
        drop(writer);

        match error {
            GymnasiumError::DatasetPublicationError {
                published_paths,
                failed_path,
                ..
            } => {
                assert_eq!(published_paths, [] as [PathBuf; 0]);
                assert_eq!(failed_path, Some(arrow_path));
            }
            other => panic!("expected structured publication error, got {other:?}"),
        }
        assert!(!jsonl_path.exists());
        assert_eq!(temporary_outputs(&jsonl_path), [] as [PathBuf; 0]);
    }

    #[test]
    fn recording_preflight_reports_first_invalid_path() {
        let jsonl_path = PathBuf::from("\0jsonl");
        let error = preflight_recording_output_paths(&[jsonl_path.as_path()]).unwrap_err();

        match error {
            CliError::Gymnasium(GymnasiumError::DatasetPublicationError {
                published_paths,
                failed_path,
                ..
            }) => {
                assert_eq!(published_paths, [] as [PathBuf; 0]);
                assert_eq!(failed_path, Some(jsonl_path));
            }
            other => panic!("expected structured publication error, got {other:?}"),
        }
    }

    fn long_episode(transitions: usize) -> Episode<f32, usize, f32> {
        let transitions: Vec<_> = (0..transitions)
            .map(|step| {
                serde_json::json!({
                    "action": {"shape": [], "values": [0]},
                    "observation": {"shape": [1], "values": [step]},
                    "reward": 1.0,
                    "terminated": step + 1 == transitions,
                    "truncated": false,
                    "final_observation": null,
                    "info": {"values": {}},
                })
            })
            .collect();
        serde_json::from_value(serde_json::json!({
            "worker_index": null,
            "auto_reset_mode": "none",
            "reset": {"observation": {"shape": [1], "values": [0.0]}, "info": {"values": {}}},
            "transitions": transitions,
        }))
        .expect("test episode fixture must deserialize")
    }

    #[test]
    fn a_raised_episode_budget_widens_the_jsonl_writer_to_match() {
        // No byte budget of the writer's own, including the stream budget a single record is
        // also checked against.
        let limits = recording_writer_limits(1);
        assert_eq!(limits.max_record_bytes(), usize::MAX);
        assert_eq!(limits.max_total_bytes(), u64::MAX);
        let transitions = gymnasium::DatasetLimits::DEFAULT_MAX_TRANSITIONS_PER_EPISODE + 1;
        let batch = gymnasium::TrajectoryBatch::<f32, usize, f32>::new(
            gymnasium::DatasetMetadata::new("test", "rs/test"),
            vec![long_episode(transitions)],
        );

        let default_path = test_path("default-budget");
        let mut writer = streaming_writer::<usize>(
            Some(&default_path),
            None,
            gymnasium::DatasetMetadata::new("test", "rs/test"),
            recording_writer_limits(gymnasium::DatasetLimits::DEFAULT_MAX_TRANSITIONS_PER_EPISODE),
        )
        .expect("default-budget JSONL writer must be created");
        let error = writer.write_batch(&batch).unwrap_err();
        assert!(
            error.to_string().contains("transitions"),
            "unexpected refusal: {error}"
        );
        drop(writer);
        assert!(!default_path.exists());

        let widened_path = test_path("widened-budget");
        let mut writer = streaming_writer::<usize>(
            Some(&widened_path),
            None,
            gymnasium::DatasetMetadata::new("test", "rs/test"),
            recording_writer_limits(transitions),
        )
        .expect("widened-budget JSONL writer must be created");
        writer
            .write_batch(&batch)
            .expect("widened-budget test batch must be written");
        writer.finish().expect("widened-budget writer must finish");
        let mut reader = JsonlTrajectoryReader::open_with_limits(
            &widened_path,
            gymnasium::DatasetLimits::default().with_max_transitions_per_episode(transitions),
        )
        .expect("widened-budget JSONL reader must open");
        let read = reader
            .next_batch::<f32, usize, f32>()
            .expect("widened-budget reader must read the first batch")
            .expect("widened-budget recording must contain the written batch");
        assert_eq!(read.len(), 1);
        assert!(
            reader
                .next_batch::<f32, usize, f32>()
                .expect("widened-budget reader must reach end of file")
                .is_none()
        );
        fs::remove_file(widened_path).expect("widened-budget test file must be removable");
    }

    #[test]
    fn both_writer_reports_jsonl_creation_failure_with_failed_path() {
        let jsonl_path = PathBuf::from("\0jsonl");
        let arrow_path = test_path("create-arrow");
        let metadata = gymnasium::DatasetMetadata::new("test", "rs/test");

        let Err(error) = streaming_writer::<usize>(
            Some(&jsonl_path),
            Some(&arrow_path),
            metadata,
            gymnasium::DatasetLimits::default(),
        ) else {
            panic!("a JSONL creation failure must be reported")
        };

        match error {
            CliError::Gymnasium(GymnasiumError::DatasetPublicationError {
                published_paths,
                failed_path,
                ..
            }) => {
                assert_eq!(published_paths, [] as [PathBuf; 0]);
                assert_eq!(failed_path, Some(jsonl_path));
            }
            other => panic!("expected structured publication error, got {other:?}"),
        }
        assert!(!arrow_path.exists());
    }

    #[test]
    fn both_writer_publishes_jsonl_and_arrow_after_finish() {
        let jsonl_path = test_path("success-jsonl");
        let arrow_path = test_path("success-arrow");
        let metadata = gymnasium::DatasetMetadata::new("test", "rs/test");
        let batch = gymnasium::TrajectoryBatch::<f32, usize, f32>::new(metadata, Vec::new());
        let mut writer = StreamingOutputWriter::Both {
            jsonl_path: jsonl_path.clone(),
            arrow_path: arrow_path.clone(),
            jsonl: gymnasium::JsonlTrajectoryWriter::create(&jsonl_path)
                .expect("JSONL writer must create the test output"),
            arrow: DelayedArrowWriter::new(
                &arrow_path,
                gymnasium::DatasetMetadata::new("test", "rs/test"),
            ),
        };

        writer
            .write_batch(&batch)
            .expect("test batch must be written before finish publishes outputs");
        assert!(!jsonl_path.exists());
        assert!(!arrow_path.exists());
        TrajectoryWriter::<f32, usize, f32>::finish(&mut writer)
            .expect("both test outputs must publish after finish");

        assert!(jsonl_path.is_file());
        assert!(arrow_path.is_file());
        fs::remove_file(jsonl_path).expect("published JSONL test file must be removable");
        fs::remove_file(arrow_path).expect("published Arrow test file must be removable");
    }

    #[test]
    fn publication_error_marks_durability_unknown_path_as_published() {
        let jsonl_path = test_path("durability-jsonl");
        let arrow_path = test_path("durability-arrow");
        let source = GymnasiumError::DatasetPublicationDurabilityUnknown {
            path: arrow_path.clone(),
            source: Box::new(GymnasiumError::ValueError("sync failed".to_string())),
        };

        let error =
            aggregate_publication_error(vec![jsonl_path.clone()], Some(arrow_path.clone()), source);
        match error {
            GymnasiumError::DatasetPublicationError {
                published_paths,
                failed_path,
                ..
            } => {
                assert_eq!(published_paths, vec![jsonl_path, arrow_path]);
                assert!(failed_path.is_none());
            }
            other => panic!("expected structured publication error, got {other:?}"),
        }
    }
}
