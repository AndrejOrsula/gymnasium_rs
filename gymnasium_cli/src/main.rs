//! CLI tool for the Rust implementation of Gymnasium.

use std::{fmt::Display, path::PathBuf, process::ExitCode, str::FromStr};

use clap::{Parser, Subcommand};
#[cfg(feature = "envs")]
use gymnasium::{
    space::SpaceSampleUniform, Env, EnvCheckOptions, EnvExt, GymnasiumResult, TensorLike,
};
use gymnasium::{GymnasiumError, RenderMode, VectorAutoResetMode};
#[cfg(all(feature = "envs", feature = "ratatui"))]
use ratatui::{buffer::Buffer, layout::Rect, widgets::Widget};

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// List registered native environments.
    List {
        /// Include aliases next to canonical environment IDs.
        #[arg(long)]
        aliases: bool,
    },
    /// Run the Gymnasium environment checker for a native environment.
    Check {
        /// Environment ID or alias.
        env_id: String,
        /// Deterministic seed used by the checker and environment config.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Exit nonzero if the checker reports any issue.
        #[arg(long)]
        strict: bool,
    },
    /// Run a short random-action rollout for a native environment.
    Rollout {
        /// Environment ID or alias.
        env_id: String,
        /// Maximum number of steps to execute.
        #[arg(long, default_value_t = 5)]
        steps: u64,
        /// Deterministic seed used by the action sampler and environment config.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Render mode to request from the environment.
        #[arg(long, default_value = "none", value_parser = parse_render_mode)]
        render_mode: RenderMode,
        /// Write the rollout as a JSONL trajectory dataset when built with the dataset feature.
        #[arg(long, value_name = "PATH")]
        record: Option<PathBuf>,
        /// Write the rollout as an experimental Arrow IPC dataset when built with the arrow feature.
        #[arg(long, value_name = "PATH")]
        arrow: Option<PathBuf>,
    },
    /// Record a short random-action rollout for a native environment.
    Record {
        /// Environment ID or alias.
        env_id: String,
        /// Dataset output path.
        path: PathBuf,
        /// Maximum number of steps to execute.
        #[arg(long, default_value_t = 5)]
        steps: u64,
        /// Deterministic seed used by the action sampler and environment config.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Render mode to request from the environment.
        #[arg(long, default_value = "none", value_parser = parse_render_mode)]
        render_mode: RenderMode,
        /// Number of native vector workers to record.
        #[arg(long, default_value_t = 1)]
        num_envs: usize,
        /// Vector autoreset mode when recording more than one environment.
        #[arg(long = "auto-reset", default_value = "next_step", value_parser = parse_vector_auto_reset_mode)]
        auto_reset_mode: VectorAutoResetMode,
        /// Also write an experimental Arrow IPC dataset when built with the arrow feature.
        #[arg(long, value_name = "PATH")]
        arrow: Option<PathBuf>,
    },
    /// Inspect recorded trajectory datasets.
    Dataset {
        #[command(subcommand)]
        command: DatasetCommand,
    },
    /// Placeholder for the future interactive terminal viewer.
    View {
        /// Environment ID or alias.
        env_id: String,
        /// Number of environment tiles to show in the grid.
        #[arg(long, default_value_t = 4)]
        count: usize,
        /// Focused tile index.
        #[arg(long)]
        focus: Option<usize>,
        /// Terminal width used by the headless renderer.
        #[arg(long, default_value_t = 80)]
        width: u16,
        /// Terminal height used by the headless renderer.
        #[arg(long, default_value_t = 24)]
        height: u16,
        /// Deterministic seed used by the rendered environments.
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
}

#[derive(Subcommand, Debug)]
enum DatasetCommand {
    /// Validate and summarize an experimental Arrow IPC trajectory dataset.
    Inspect {
        /// Dataset path to inspect.
        path: PathBuf,
    },
}

#[derive(Debug)]
enum CliError {
    Gymnasium(GymnasiumError),
    Unsupported(String),
}

impl CliError {
    fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported(message.into())
    }
}

impl From<GymnasiumError> for CliError {
    fn from(value: GymnasiumError) -> Self {
        Self::Gymnasium(value)
    }
}

impl Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gymnasium(err) => write!(f, "{err}"),
            Self::Unsupported(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for CliError {}

type CliResult<T> = Result<T, CliError>;

#[derive(Clone, Debug)]
#[cfg_attr(not(all(feature = "envs", feature = "dataset")), allow(dead_code))]
struct RecordRolloutRequest<'a> {
    env_id: &'a str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    num_envs: usize,
    auto_reset_mode: VectorAutoResetMode,
    record_path: Option<&'a PathBuf>,
    arrow_path: Option<&'a PathBuf>,
}

fn run(args: Args) -> CliResult<()> {
    match args.command {
        Command::List { aliases } => list_envs(aliases),
        Command::Check {
            env_id,
            seed,
            strict,
        } => check_env(&env_id, seed, strict),
        Command::Rollout {
            env_id,
            steps,
            seed,
            render_mode,
            record,
            arrow,
        } => {
            if record.is_some() || arrow.is_some() {
                return record_rollout(RecordRolloutRequest {
                    env_id: &env_id,
                    steps,
                    seed,
                    render_mode,
                    num_envs: 1,
                    auto_reset_mode: VectorAutoResetMode::NextStep,
                    record_path: record.as_ref(),
                    arrow_path: arrow.as_ref(),
                });
            }
            rollout(&env_id, steps, seed, render_mode)
        }
        Command::Record {
            env_id,
            path,
            steps,
            seed,
            render_mode,
            num_envs,
            auto_reset_mode,
            arrow,
        } => record_rollout(RecordRolloutRequest {
            env_id: &env_id,
            steps,
            seed,
            render_mode,
            num_envs,
            auto_reset_mode,
            record_path: Some(&path),
            arrow_path: arrow.as_ref(),
        }),
        Command::Dataset { command } => match command {
            DatasetCommand::Inspect { path } => inspect_dataset(&path),
        },
        Command::View {
            env_id,
            count,
            focus,
            width,
            height,
            seed,
        } => view(&env_id, count, focus, width, height, seed),
    }
}

#[cfg(feature = "arrow")]
fn inspect_dataset(path: &PathBuf) -> CliResult<()> {
    let summary = gymnasium::summarize_arrow_ipc(path).map_err(|err| {
        CliError::unsupported(format!(
            "failed to inspect Arrow IPC dataset '{}': {err}; expected gymnasium_rs.arrow_schema=experimental",
            path.display()
        ))
    })?;
    let metadata = summary.metadata();
    let schema = metadata
        .get("gymnasium_rs.arrow_schema")
        .map_or("<missing>", String::as_str);
    let env_id = metadata
        .get("gymnasium_rs.env_id")
        .map_or("<missing>", String::as_str);
    let dataset_name = metadata
        .get("gymnasium_rs.dataset_name")
        .map_or("<missing>", String::as_str);

    println!("dataset: {}", path.display());
    println!("format: arrow_ipc");
    println!("schema: {schema}");
    println!("env_id: {env_id}");
    println!("dataset_name: {dataset_name}");
    println!("batches: {}", summary.num_batches());
    println!("rows: {}", summary.num_rows());
    println!("reset_rows: {}", summary.num_reset_rows());
    println!("transition_rows: {}", summary.num_transition_rows());
    println!("columns: {}", summary.columns().len());
    for column in summary.columns() {
        println!(
            "column: {} type={:?} nullable={}",
            column.name(),
            column.data_type(),
            column.nullable()
        );
    }

    Ok(())
}

#[cfg(not(feature = "arrow"))]
fn inspect_dataset(path: &PathBuf) -> CliResult<()> {
    Err(CliError::unsupported(format!(
        "dataset inspection for '{}' requires rebuilding the CLI with the arrow feature",
        path.display()
    )))
}

fn parse_render_mode(value: &str) -> Result<RenderMode, String> {
    RenderMode::from_str(value).map_err(|()| format!("invalid render mode '{value}'"))
}

fn parse_vector_auto_reset_mode(value: &str) -> Result<VectorAutoResetMode, String> {
    match value {
        "next_step" => Ok(VectorAutoResetMode::NextStep),
        "same_step" => Ok(VectorAutoResetMode::SameStep),
        "disabled" => Ok(VectorAutoResetMode::Disabled),
        _ => Err(format!(
            "invalid vector autoreset mode '{value}'; expected next_step, same_step, or disabled"
        )),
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

#[cfg(feature = "envs")]
fn native_catalog() -> CliResult<gymnasium::envs::NativeEnvCatalog> {
    Ok(gymnasium::envs::NativeEnvCatalog::new()?)
}

#[cfg(feature = "envs")]
fn list_envs(aliases: bool) -> CliResult<()> {
    let catalog = native_catalog()?;

    for id in catalog.ids() {
        println!("{id}");
    }

    if aliases {
        for (alias, id) in catalog.aliases() {
            println!("{alias} -> {id}");
        }
    }

    Ok(())
}

#[cfg(not(feature = "envs"))]
fn list_envs(_aliases: bool) -> CliResult<()> {
    Err(native_envs_unavailable())
}

#[cfg(feature = "envs")]
fn check_env(env_id: &str, seed: u64, strict: bool) -> CliResult<()> {
    let catalog = native_catalog()?;
    let canonical_id = canonical_env_id(&catalog, env_id)?;
    let spec = catalog.spec(&canonical_id)?;
    let mut env = catalog
        .make(gymnasium::envs::NativeEnvConfig::new(env_id).with_seed(seed))?
        .checked();
    let options = if strict {
        EnvCheckOptions::strict()
    } else {
        EnvCheckOptions::warning()
    }
    .with_seed(seed);
    let report = gymnasium::check_env(&mut env, options)?;

    println!("env_id: {}", spec.id());
    println!(
        "check: {}",
        if report.is_ok() { "ok" } else { "issues-found" }
    );
    println!("issues: {}", report.issues().len());
    for issue in report.issues() {
        println!("issue: {issue}");
    }
    Ok(())
}

#[cfg(not(feature = "envs"))]
fn check_env(_env_id: &str, _seed: u64, _strict: bool) -> CliResult<()> {
    Err(native_envs_unavailable())
}

#[cfg(feature = "envs")]
fn rollout(env_id: &str, steps: u64, seed: u64, render_mode: RenderMode) -> CliResult<()> {
    use rand::SeedableRng;

    let catalog = native_catalog()?;
    let canonical_id = canonical_env_id(&catalog, env_id)?;
    let spec = catalog.spec(&canonical_id)?;
    let mut env = catalog.make(
        gymnasium::envs::NativeEnvConfig::new(env_id)
            .with_seed(seed)
            .with_render_mode(render_mode),
    )?;
    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);

    let reset = env.reset()?;
    println!("env_id: {}", spec.id());
    println!(
        "reset: {}",
        summarize_tensor::<f32, gymnasium::envs::Observation>(&reset.observation)
    );
    render_any_text_if_available(&mut env)?;

    for step_index in 1..=steps {
        let action = env.action_space().sample(&mut rng)?;
        let step = env.step(action)?;
        println!(
            "step={step_index} reward={} terminated={} truncated={} observation={}",
            step.reward,
            step.terminated,
            step.truncated,
            summarize_tensor::<f32, gymnasium::envs::Observation>(&step.observation)
        );
        render_any_text_if_available(&mut env)?;

        if step.terminated || step.truncated {
            break;
        }
    }

    env.close()?;
    Ok(())
}

#[cfg(not(feature = "envs"))]
fn rollout(_env_id: &str, _steps: u64, _seed: u64, _render_mode: RenderMode) -> CliResult<()> {
    Err(native_envs_unavailable())
}

#[cfg(all(feature = "envs", feature = "dataset"))]
fn record_rollout(request: RecordRolloutRequest<'_>) -> CliResult<()> {
    #[cfg(not(feature = "arrow"))]
    if request.arrow_path.is_some() {
        return Err(arrow_unavailable(request.env_id, request.arrow_path));
    }

    if request.num_envs == 0 {
        return Err(CliError::unsupported(
            "record --num-envs must be greater than zero",
        ));
    }

    let catalog = native_catalog()?;
    let _canonical_id = canonical_env_id(&catalog, request.env_id)?;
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
        if let Some(path) = request.record_path {
            let mut writer = gymnasium::JsonlTrajectoryWriter::create(path)?;
            writer.write_batch(batch)?;
            println!("recorded: {}", path.display());
        }

        if let Some(path) = request.arrow_path {
            write_arrow_batch(batch, path)?;
            println!("arrow: {}", path.display());
        }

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
    if let Some(path) = request.record_path {
        let mut writer = gymnasium::JsonlTrajectoryWriter::create(path)?;
        writer.write_batch(batch)?;
        println!("recorded: {}", path.display());
    }

    if let Some(path) = request.arrow_path {
        write_arrow_batch(batch, path)?;
        println!("arrow: {}", path.display());
    }

    Ok(())
}

#[cfg(not(all(feature = "envs", feature = "dataset")))]
fn record_rollout(request: RecordRolloutRequest<'_>) -> CliResult<()> {
    if let Some(path) = request.record_path {
        Err(recording_unavailable(request.env_id, Some(path)))
    } else {
        Err(arrow_unavailable(request.env_id, request.arrow_path))
    }
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn view(
    env_id: &str,
    count: usize,
    focus: Option<usize>,
    width: u16,
    height: u16,
    seed: u64,
) -> CliResult<()> {
    if width == 0 || height == 0 {
        return Err(CliError::unsupported(
            "view --width and --height must both be greater than zero",
        ));
    }

    let catalog = native_catalog()?;
    let canonical_id = canonical_env_id(&catalog, env_id)?;
    let preview = gymnasium::envs::NativeTextPreview::render(
        &catalog,
        gymnasium::envs::NativeTextPreviewConfig::new(canonical_id)
            .with_count(count)
            .with_seed(seed)
            .with_focus(focus),
    )?;

    let area = Rect::new(0, 0, width, height);
    let mut buffer = Buffer::empty(area);
    gymnasium::envs::ratatui::EnvGrid::from_native_text_frames(preview.frames())
        .render(area, &mut buffer);
    print!("{}", buffer_to_string(&buffer));
    Ok(())
}

#[cfg(not(all(feature = "envs", feature = "ratatui")))]
fn view(
    env_id: &str,
    _count: usize,
    _focus: Option<usize>,
    _width: u16,
    _height: u16,
    _seed: u64,
) -> CliResult<()> {
    Err(CliError::unsupported(format!(
        "interactive terminal viewing for '{env_id}' requires the envs and ratatui features"
    )))
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn buffer_to_string(buffer: &Buffer) -> String {
    let area = *buffer.area();
    let mut lines = Vec::with_capacity(area.height as usize);

    for y in area.y..area.y + area.height {
        let mut line = String::new();
        for x in area.x..area.x + area.width {
            let symbol = buffer
                .cell((x, y))
                .map_or(" ", ratatui::buffer::Cell::symbol);
            line.push_str(symbol);
        }
        lines.push(line.trim_end().to_string());
    }

    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }

    lines.join("\n") + "\n"
}

#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
fn write_arrow_batch<O, A, R>(
    batch: &gymnasium::TrajectoryBatch<O, A, R>,
    path: &PathBuf,
) -> CliResult<()>
where
    O: gymnasium::DType + serde::Serialize,
    A: gymnasium::DType + serde::Serialize,
    R: Copy + Into<f64>,
{
    Ok(batch.write_arrow_ipc(path)?)
}

#[cfg(all(feature = "envs", feature = "dataset", not(feature = "arrow")))]
fn write_arrow_batch<O, A, R>(
    _batch: &gymnasium::TrajectoryBatch<O, A, R>,
    path: &PathBuf,
) -> CliResult<()>
where
    O: gymnasium::DType + serde::Serialize,
    A: gymnasium::DType + serde::Serialize,
    R: Copy + Into<f64>,
{
    Err(arrow_unavailable("<native>", Some(path)))
}

#[cfg(feature = "envs")]
fn canonical_env_id(
    catalog: &gymnasium::envs::NativeEnvCatalog,
    env_id: &str,
) -> CliResult<String> {
    match catalog.spec(env_id) {
        Ok(spec) => Ok(spec.id().to_string()),
        Err(_) if !env_id.starts_with("rs/") => Err(CliError::unsupported(format!(
            "Python/Gymnasium environment IDs like '{env_id}' are not supported by this CLI slice yet; use a native rs/... ID"
        ))),
        Err(err) => Err(err.into()),
    }
}

#[cfg(feature = "envs")]
fn summarize_tensor<T, A>(tensor: &A) -> String
where
    T: gymnasium::DType + std::fmt::Debug,
    A: TensorLike<T>,
{
    let shape = tensor.shape();
    let values = tensor
        .as_slice()
        .map(|values| {
            let preview = values
                .iter()
                .take(6)
                .map(|value| format!("{value:?}"))
                .collect::<Vec<_>>()
                .join(", ");
            if values.len() > 6 {
                format!("[{preview}, ...]")
            } else {
                format!("[{preview}]")
            }
        })
        .unwrap_or_else(|| "<non-contiguous>".to_string());

    format!("shape={:?} values={values}", shape.as_ref())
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

#[cfg(feature = "envs")]
fn render_any_text_if_available(env: &mut gymnasium::envs::AnyNativeEnv) -> GymnasiumResult<()> {
    let text = env.render_text()?;
    if !text.is_empty() {
        println!("{text}");
    }
    Ok(())
}

#[cfg(not(feature = "envs"))]
fn native_envs_unavailable() -> CliError {
    CliError::unsupported(
        "native environments are not available; rebuild the CLI with the envs feature",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_python_style_render_mode_aliases() {
        assert_eq!(
            parse_render_mode("rgb_array").unwrap().to_string(),
            "rgb_array"
        );
        assert_eq!(parse_render_mode("text").unwrap(), RenderMode::Text);
    }

    #[test]
    fn parses_vector_recording_flags() {
        let args = Args::try_parse_from([
            "gymnasium",
            "record",
            "rs/classic_control/cartpole",
            "rollout.jsonl",
            "--num-envs",
            "4",
            "--auto-reset",
            "same_step",
        ])
        .unwrap();

        match args.command {
            Command::Record {
                num_envs,
                auto_reset_mode,
                ..
            } => {
                assert_eq!(num_envs, 4);
                assert_eq!(auto_reset_mode, VectorAutoResetMode::SameStep);
            }
            other => panic!("expected record command, got {other:?}"),
        }
    }
}
