use std::path::PathBuf;

use gymnasium::{RenderMode, VectorAutoResetMode};

use crate::{CliError, CliResult};

#[derive(Clone, Debug)]
#[cfg_attr(not(all(feature = "envs", feature = "dataset")), allow(dead_code))]
pub(super) struct RecordRolloutRequest<'a> {
    pub(super) env_id: &'a str,
    pub(super) steps: u64,
    pub(super) seed: u64,
    pub(super) render_mode: RenderMode,
    pub(super) num_envs: usize,
    pub(super) auto_reset_mode: VectorAutoResetMode,
    pub(super) record_path: Option<&'a PathBuf>,
    pub(super) arrow_path: Option<&'a PathBuf>,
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

    let catalog = crate::native_env::catalog()?;
    crate::native_env::canonical_env_id(&catalog, request.env_id)?;
    if request.num_envs > 1 {
        let rollout = catalog.record_vector_rollout(
            gymnasium::envs::NativeVectorRolloutConfig::new(
                request.env_id,
                request.num_envs,
                request.steps,
            )
            .with_seed(request.seed)
            .with_render_mode(request.render_mode)
            .with_auto_reset_mode(request.auto_reset_mode)
            .with_metadata_name("gymnasium_cli_vector_rollout")
            .with_tag("source", "gymnasium_cli"),
        )?;

        println!("env_id: {}", rollout.spec().id());
        println!("num_envs: {}", rollout.num_envs());
        println!("auto_reset_mode: {}", rollout.auto_reset_mode().as_str());
        println!(
            "reset: {}",
            summarize_tensor_record(rollout.reset_observations())
        );
        for text in rollout.reset_render_texts() {
            if !text.is_empty() {
                println!("{text}");
            }
        }

        for step in rollout.steps() {
            println!(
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
                    println!("{text}");
                }
            }
        }

        let batch = rollout.trajectory_batch();
        publish_outputs(batch, request.record_path, request.arrow_path)?;

        return Ok(());
    }

    let rollout = catalog.record_rollout(
        gymnasium::envs::NativeRolloutConfig::new(request.env_id, request.steps)
            .with_seed(request.seed)
            .with_render_mode(request.render_mode)
            .with_metadata_name("gymnasium_cli_rollout")
            .with_tag("source", "gymnasium_cli"),
    )?;

    println!("env_id: {}", rollout.spec().id());
    println!(
        "reset: {}",
        summarize_tensor_record(rollout.reset_observation())
    );
    if !rollout.reset_render_text().is_empty() {
        println!("{}", rollout.reset_render_text());
    }

    for step in rollout.steps() {
        println!(
            "step={} reward={} terminated={} truncated={} observation={}",
            step.step_index(),
            step.reward(),
            step.terminated(),
            step.truncated(),
            summarize_tensor_record(step.observation())
        );
        if !step.render_text().is_empty() {
            println!("{}", step.render_text());
        }
    }

    let batch = rollout.trajectory_batch();
    publish_outputs(batch, request.record_path, request.arrow_path)?;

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
fn recording_unavailable(env_id: &str, path: Option<&PathBuf>) -> CliError {
    let suffix = path.map_or_else(String::new, |path| format!(" at '{}'", path.display()));
    CliError::unsupported(format!(
        "trajectory recording for '{env_id}'{suffix} requires rebuilding the CLI with the dataset feature"
    ))
}

#[cfg(any(
    not(all(feature = "envs", feature = "dataset")),
    all(feature = "envs", feature = "dataset", not(feature = "arrow"))
))]
fn arrow_unavailable(env_id: &str, path: Option<&PathBuf>) -> CliError {
    let suffix = path.map_or_else(String::new, |path| format!(" at '{}'", path.display()));
    CliError::unsupported(format!(
        "Arrow export for '{env_id}'{suffix} requires rebuilding the CLI with the arrow feature"
    ))
}

#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
fn publish_outputs<O, A, R>(
    batch: &gymnasium::TrajectoryBatch<O, A, R>,
    record_path: Option<&PathBuf>,
    arrow_path: Option<&PathBuf>,
) -> CliResult<()>
where
    O: gymnasium::DType + serde::Serialize,
    A: gymnasium::DType + serde::Serialize,
    R: Copy + Into<f64> + serde::Serialize,
{
    batch.write_jsonl_and_arrow(
        record_path.map(PathBuf::as_path),
        arrow_path.map(PathBuf::as_path),
    )?;
    if let Some(path) = record_path {
        println!("recorded: {}", path.display());
    }
    if let Some(path) = arrow_path {
        println!("arrow: {}", path.display());
    }
    Ok(())
}

#[cfg(all(feature = "envs", feature = "dataset", not(feature = "arrow")))]
fn publish_outputs<O, A, R>(
    batch: &gymnasium::TrajectoryBatch<O, A, R>,
    record_path: Option<&PathBuf>,
    _arrow_path: Option<&PathBuf>,
) -> CliResult<()>
where
    O: serde::Serialize,
    A: serde::Serialize,
    R: serde::Serialize,
{
    if let Some(path) = record_path {
        let mut writer = gymnasium::JsonlTrajectoryWriter::create(path)?;
        write_trajectory_batch(&mut writer, batch)?;
        println!("recorded: {}", path.display());
    }
    Ok(())
}

#[cfg(all(feature = "envs", feature = "dataset", not(feature = "arrow")))]
fn write_trajectory_batch<W, O, A, R>(
    writer: &mut W,
    batch: &gymnasium::TrajectoryBatch<O, A, R>,
) -> CliResult<()>
where
    W: gymnasium::TrajectoryWriter<O, A, R>,
{
    writer.write_batch(batch)?;
    writer.finish()?;
    Ok(())
}

#[cfg(all(feature = "envs", feature = "dataset"))]
fn summarize_tensor_record<T>(record: &gymnasium::TensorRecord<T>) -> String
where
    T: gymnasium::DType + std::fmt::Debug,
{
    let preview = record
        .values()
        .iter()
        .take(6)
        .map(|value| format!("{value:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    let values = if record.values().len() > 6 {
        format!("[{preview}, ...]")
    } else {
        format!("[{preview}]")
    };

    format!("shape={:?} values={values}", record.shape())
}

#[cfg(all(feature = "envs", feature = "dataset"))]
fn summarize_vector_worker_steps(worker_steps: &[gymnasium::VectorWorkerStep]) -> String {
    let entries = worker_steps
        .iter()
        .map(|worker| format!("{}:{}", worker.worker_index(), worker.kind().as_str()))
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{entries}]")
}
