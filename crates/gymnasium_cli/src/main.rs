//! CLI tool for the Rust implementation of Gymnasium.

use std::{fmt::Display, io::Write, num::NonZeroU32, path::PathBuf, process::ExitCode};

use clap::{Args as ClapArgs, Parser, Subcommand, ValueEnum, error::ErrorKind};
mod availability;
#[cfg(any(feature = "envs", feature = "python"))]
mod cleanup;
mod dataset;
mod formatting;
#[cfg(feature = "envs")]
mod native_env;
use gymnasium::{GymnasiumError, RenderMode, VectorAutoResetMode};

const DEFAULT_RECORD_CHUNK_EPISODES: usize = 64;
const DEFAULT_RECORD_MAX_ACTIVE_EPISODE_TRANSITIONS: usize = 4096;
const DEFAULT_RECORD_MAX_ACTIVE_EPISODE_BYTES: usize = 64 * 1024 * 1024;

#[cfg(any(feature = "envs", feature = "python"))]
mod pacing;
mod params;
mod parsing;
#[cfg(feature = "python")]
mod python_env;
mod recording;
mod telemetry;
#[cfg(all(feature = "envs", feature = "ratatui"))]
mod view;
#[cfg(all(feature = "dataset", feature = "ratatui"))]
mod watch;

fn main() -> ExitCode {
    if let Err(error) = telemetry::init() {
        let _ = writeln!(std::io::stderr().lock(), "error: {error}");
        return ExitCode::FAILURE;
    }

    let args = match Args::try_parse() {
        Ok(args) => args,
        Err(error) => return report_parse_error(error),
    };
    let command = args.command.name();
    // Lifecycle span per the `gymnasium_core::telemetry` contract: one fresh
    // run ID correlates every event of this CLI invocation; the schema version
    // makes captured streams self-describing. Telemetry stays on stderr.
    let span = tracing::info_span!(
        "gymnasium.cli.command",
        command,
        run_id = %gymnasium::telemetry::RunId::generate(),
        telemetry_schema = gymnasium::telemetry::TELEMETRY_SCHEMA_VERSION,
    );
    let _entered = span.enter();
    tracing::debug!("dispatching command");

    match run(args) {
        Ok(()) => {
            tracing::info!("command completed");
            ExitCode::SUCCESS
        }
        Err(err) => {
            let _ = writeln!(std::io::stderr().lock(), "error: {err}");
            tracing::error!(error = %err, "command failed");
            ExitCode::FAILURE
        }
    }
}

fn report_parse_error(error: clap::Error) -> ExitCode {
    let exit_code = u8::try_from(error.exit_code()).unwrap_or(1);
    if matches!(
        error.kind(),
        ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
    ) {
        // Help and version are Clap-owned, static output. Keep Clap's normal
        // stream, styling, and exit behavior for these documented surfaces.
        let _ = error.print();
    } else {
        let rendered = sanitized_parse_error(&error);
        if error.use_stderr() {
            let _ = std::io::stderr().lock().write_all(rendered.as_bytes());
        } else {
            let _ = std::io::stdout().lock().write_all(rendered.as_bytes());
        }
    }
    ExitCode::from(exit_code)
}

fn sanitized_parse_error(error: &clap::Error) -> String {
    // Clap lays out errors and auto-shown help over several lines. Keep those
    // line breaks and escape every other control a hostile value could carry.
    formatting::escape_terminal_text_preserving_newlines(&error.render().to_string())
}

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// List registered native environments (discrete and continuous action families).
    List {
        /// Include aliases next to canonical environment IDs.
        #[arg(long)]
        aliases: bool,
        /// Print each environment's parameter schema as optimiser-DSL lines.
        #[arg(long = "params")]
        params: bool,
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
        /// Environment parameter override, repeatable: `--param NAME=VALUE`.
        ///
        /// Applied before the environment is constructed, which is the only point at which a
        /// `Static` field is writable. Names may be canonical or declared aliases; see
        /// `gymnasium_cli params <id>`.
        #[arg(long = "param", value_name = "NAME=VALUE", value_parser = params::parse_param_assignment)]
        param: Vec<params::ParamAssignment>,
    },
    /// Run a short random-action rollout. Recorded and unrecorded rollouts support both action families.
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
        #[arg(long, default_value = "none", value_parser = parsing::parse_render_mode)]
        render_mode: RenderMode,
        /// Write the rollout as a JSONL trajectory dataset when built with the dataset feature.
        #[arg(long, value_name = "PATH")]
        record: Option<PathBuf>,
        /// Write the rollout as an experimental Arrow IPC dataset when built with the arrow feature.
        #[arg(long, value_name = "PATH")]
        arrow: Option<PathBuf>,
        /// Completed episodes per streamed writer chunk. [default: 64] when recording.
        #[arg(long)]
        chunk_episodes: Option<usize>,
        /// Maximum transitions retained by one active episode while recording. [default: 4096] when recording.
        #[arg(
            long = "max-active-episode-transitions",
            alias = "max-episode-transitions"
        )]
        max_active_episode_transitions: Option<usize>,
        /// Maximum deterministic logical bytes retained by one active episode while recording. [default: 67108864] when recording.
        #[arg(long = "max-active-episode-bytes", alias = "max-episode-bytes")]
        max_active_episode_bytes: Option<usize>,
        /// Environment parameter override, repeatable: `--param NAME=VALUE`.
        ///
        /// Applied before the environment is constructed, which is the only point at which a
        /// `Static` field is writable. Names may be canonical or declared aliases; see
        /// `gymnasium_cli params <id>`.
        #[arg(long = "param", value_name = "NAME=VALUE", value_parser = params::parse_param_assignment)]
        param: Vec<params::ParamAssignment>,
    },
    /// Record a short random-action rollout for a native environment (both action families).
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
        #[arg(long, default_value = "none", value_parser = parsing::parse_render_mode)]
        render_mode: RenderMode,
        /// Number of native vector workers to record.
        #[arg(long, default_value_t = 1)]
        num_envs: usize,
        /// Vector autoreset mode when recording more than one environment.
        #[arg(long = "auto-reset", default_value = "next_step", value_parser = parsing::parse_vector_auto_reset_mode)]
        auto_reset_mode: VectorAutoResetMode,
        /// Also write an experimental Arrow IPC dataset when built with the arrow feature.
        #[arg(long, value_name = "PATH")]
        arrow: Option<PathBuf>,
        /// Completed episodes per streamed writer chunk.
        #[arg(long, default_value_t = 64)]
        chunk_episodes: usize,
        /// Maximum transitions retained by one active episode while recording.
        #[arg(
            long = "max-episode-transitions",
            alias = "max-active-episode-transitions",
            default_value_t = 4096
        )]
        max_active_episode_transitions: usize,
        /// Maximum deterministic logical bytes retained by one active episode while recording.
        #[arg(
            long = "max-episode-bytes",
            alias = "max-active-episode-bytes",
            default_value_t = 64 * 1024 * 1024
        )]
        max_active_episode_bytes: usize,
        /// Environment parameter override, repeatable: `--param NAME=VALUE`.
        ///
        /// Applied before the environment is constructed, which is the only point at which a
        /// `Static` field is writable. Names may be canonical or declared aliases; see
        /// `gymnasium_cli params <id>`.
        #[arg(long = "param", value_name = "NAME=VALUE", value_parser = params::parse_param_assignment)]
        param: Vec<params::ParamAssignment>,
    },
    /// Inspect recorded trajectory datasets.
    Dataset {
        #[command(subcommand)]
        command: DatasetCommand,
    },
    /// Browse a completed persisted trajectory, metrics file, or Arrow summary offline.
    Watch {
        /// Persisted artifact path.
        path: PathBuf,
        /// Override deterministic file-format detection.
        #[arg(long, value_enum)]
        format: Option<WatchFormat>,
        #[command(flatten)]
        limits: WatchLimitArgs,
    },
    /// Render a deterministic headless grid or run a live terminal viewer (both native action families).
    View {
        /// Environment ID or alias.
        env_id: String,
        /// Run an interactive terminal viewer instead of printing one headless frame.
        #[arg(long)]
        interactive: bool,
        /// Use one fixed-width native vector environment for interactive viewing.
        #[arg(long = "vec")]
        vector: bool,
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
        /// Frames per second used when an environment reports no native cadence.
        #[arg(long, default_value = "20")]
        fallback_fps: NonZeroU32,
        /// View the GPU-resident twin of the environment instead of the host one.
        ///
        /// Requires a build with the `cubecl-wgpu` feature and a working WGPU device. Each tile
        /// is one device lane: a rendered frame for the pixel row, a vector scene for the rest.
        #[arg(long)]
        resident: bool,
        /// Environment parameter override, repeatable: `--param NAME=VALUE`.
        ///
        /// Applied before the environment is constructed, which is the only point at which a
        /// `Static` field is writable. Names may be canonical or declared aliases; see
        /// `gymnasium_cli params <id>`.
        #[arg(long = "param", value_name = "NAME=VALUE", value_parser = params::parse_param_assignment)]
        param: Vec<params::ParamAssignment>,
    },
    /// Print an environment's parameter schema as optimiser-DSL `name=spec` lines.
    Params {
        /// Environment ID or alias.
        env_id: String,
        /// Include every field, not only the searchable ones.
        ///
        /// Non-searchable fields print as their fixed default literal, which is what they are:
        /// a `Static` field cannot be written after construction, and an `I64` or `Bool` field is
        /// not an axis of the continuous search space.
        #[arg(long)]
        all: bool,
    },
}

impl Command {
    const fn name(&self) -> &'static str {
        match self {
            Self::List { .. } => "list",
            Self::Check { .. } => "check",
            Self::Rollout { .. } => "rollout",
            Self::Record { .. } => "record",
            Self::Dataset { .. } => "dataset",
            Self::Watch { .. } => "watch",
            Self::View { .. } => "view",
            Self::Params { .. } => "params",
        }
    }
}

#[derive(Subcommand, Debug)]
enum DatasetCommand {
    /// Validate and summarize an experimental Arrow IPC trajectory dataset.
    Inspect {
        /// Dataset path to inspect.
        path: PathBuf,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum WatchFormat {
    Trajectory,
    Metrics,
    Arrow,
}

#[derive(Debug)]
enum CliError {
    Gymnasium(GymnasiumError),
    Io(std::io::Error),
    Unsupported(String),
    #[cfg(any(feature = "envs", feature = "python"))]
    PrimaryAndCleanup {
        primary: Box<CliError>,
        cleanup: Box<CliError>,
    },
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

impl From<std::io::Error> for CliError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gymnasium(err) => {
                write!(f, "{}", formatting::escape_terminal_text(&err.to_string()))
            }
            Self::Io(err) => write!(f, "{}", formatting::escape_terminal_text(&err.to_string())),
            Self::Unsupported(message) => {
                write!(f, "{}", formatting::escape_terminal_text(message))
            }
            #[cfg(any(feature = "envs", feature = "python"))]
            Self::PrimaryAndCleanup { primary, cleanup } => {
                let message =
                    format!("operation failed: {primary}; cleanup also failed: {cleanup}");
                write!(f, "{}", formatting::escape_terminal_text(&message))
            }
        }
    }
}

impl std::error::Error for CliError {}

type CliResult<T> = Result<T, CliError>;

#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(all(feature = "envs", feature = "ratatui")), allow(dead_code))]
struct ViewRequest<'a> {
    env_id: &'a str,
    /// Construction-time parameter overrides applied to every rendered tile.
    params: &'a [params::ParamAssignment],
    /// Whether to view the device-resident twin instead of the host environment.
    resident: bool,
    interactive: bool,
    vector: bool,
    count: usize,
    focus: Option<usize>,
    width: u16,
    height: u16,
    seed: u64,
    fallback_fps: NonZeroU32,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(all(feature = "dataset", feature = "ratatui")), allow(dead_code))]
struct WatchRequest<'a> {
    path: &'a std::path::Path,
    format: Option<WatchFormat>,
    limits: WatchLimitArgs,
}

/// Resource budgets for the offline watch reader.
///
/// These are deliberately command-line values rather than environment
/// variables, so a replay has an explicit, reproducible admission policy.
#[derive(Clone, Copy, Debug, ClapArgs)]
#[allow(clippy::struct_field_names)]
struct WatchLimitArgs {
    /// Maximum physical bytes in one JSONL row, including a trailing newline.
    #[arg(
        long = "max-record-bytes",
        visible_alias = "max-row-bytes",
        alias = "max-line-bytes",
        default_value_t = DEFAULT_WATCH_RECORD_BYTES
    )]
    max_record_bytes: usize,
    /// Maximum physical bytes consumed from a watch input.
    #[arg(long, default_value_t = DEFAULT_WATCH_TOTAL_BYTES)]
    max_total_bytes: u64,
    /// Maximum number of nonblank JSONL records indexed or plotted.
    #[arg(
        long,
        visible_alias = "max-indexed-records",
        default_value_t = DEFAULT_WATCH_RECORDS
    )]
    max_records: usize,
    /// Maximum number of trajectory episodes indexed.
    #[arg(
        long,
        visible_alias = "max-indexed-episodes",
        default_value_t = DEFAULT_WATCH_EPISODES
    )]
    max_episodes: usize,
    /// Maximum number of Arrow record batches accepted by watch.
    #[arg(long, default_value_t = DEFAULT_WATCH_BATCHES)]
    max_batches: usize,
    /// Maximum number of Arrow rows accepted by watch.
    #[arg(
        long,
        visible_alias = "max-indexed-rows",
        default_value_t = DEFAULT_WATCH_ROWS
    )]
    max_rows: usize,
    /// Maximum transitions materialized in one trajectory episode.
    #[arg(long, default_value_t = DEFAULT_WATCH_TRANSITIONS)]
    max_transitions_per_episode: usize,
    /// Maximum JSON nesting depth in one input record.
    #[arg(long, default_value_t = DEFAULT_WATCH_JSON_DEPTH)]
    max_json_depth: usize,
    /// Maximum aggregate JSON array elements and object members per record.
    #[arg(long, default_value_t = DEFAULT_WATCH_JSON_ELEMENTS)]
    max_json_elements: usize,
    /// Maximum tensor values in one trajectory tensor.
    #[arg(long, default_value_t = DEFAULT_WATCH_TENSOR_ELEMENTS)]
    max_tensor_elements: usize,
    /// Maximum decoded UTF-8 bytes in one JSON string.
    #[arg(long, default_value_t = DEFAULT_WATCH_STRING_BYTES)]
    max_string_bytes: usize,
    /// Maximum physical bytes admitted for one trajectory row and deterministic logical JSON bytes retained for one decoded episode. Temporary deserialization staging is bounded by the row limit; this is not a process-memory limit.
    #[arg(
        long,
        visible_alias = "max-active-bytes",
        default_value_t = DEFAULT_WATCH_CACHE_BYTES
    )]
    max_cache_bytes: usize,
    /// Maximum indexed trajectory frames (reset plus transitions).
    #[arg(
        long,
        visible_alias = "max-frames",
        default_value_t = DEFAULT_WATCH_INDEXED_FRAMES
    )]
    max_indexed_frames: usize,
    /// Maximum distinct metric series.
    #[arg(long, default_value_t = DEFAULT_WATCH_METRIC_SERIES)]
    max_series: usize,
    /// Maximum metric values in one row's `values` object.
    #[arg(long, default_value_t = DEFAULT_WATCH_METRIC_VALUES)]
    max_values_per_row: usize,
    /// Maximum accepted points in one metric series.
    #[arg(
        long,
        visible_alias = "max-series-points",
        default_value_t = DEFAULT_WATCH_METRIC_POINTS_PER_SERIES
    )]
    max_points_per_series: usize,
    /// Maximum accepted metric points across all series.
    #[arg(long, default_value_t = DEFAULT_WATCH_METRIC_TOTAL_POINTS)]
    max_total_points: usize,
}

const DEFAULT_WATCH_RECORD_BYTES: usize = 1024 * 1024;
const DEFAULT_WATCH_TOTAL_BYTES: u64 = 256 * 1024 * 1024;
const DEFAULT_WATCH_RECORDS: usize = 1_000_000;
const DEFAULT_WATCH_EPISODES: usize = 100_000;
const DEFAULT_WATCH_BATCHES: usize = 100_000;
const DEFAULT_WATCH_ROWS: usize = 10_000_000;
const DEFAULT_WATCH_TRANSITIONS: usize = 4_096;
const DEFAULT_WATCH_JSON_DEPTH: usize = 64;
const DEFAULT_WATCH_JSON_ELEMENTS: usize = 1_000_000;
const DEFAULT_WATCH_TENSOR_ELEMENTS: usize = 1_000_000;
const DEFAULT_WATCH_STRING_BYTES: usize = 1024 * 1024;
const DEFAULT_WATCH_CACHE_BYTES: usize = 8 * 1024 * 1024;
const DEFAULT_WATCH_INDEXED_FRAMES: usize = 10_000_000;
const DEFAULT_WATCH_METRIC_SERIES: usize = 256;
const DEFAULT_WATCH_METRIC_VALUES: usize = 256;
const DEFAULT_WATCH_METRIC_POINTS_PER_SERIES: usize = 100_000;
const DEFAULT_WATCH_METRIC_TOTAL_POINTS: usize = 1_000_000;

impl Default for WatchLimitArgs {
    fn default() -> Self {
        Self {
            max_record_bytes: DEFAULT_WATCH_RECORD_BYTES,
            max_total_bytes: DEFAULT_WATCH_TOTAL_BYTES,
            max_records: DEFAULT_WATCH_RECORDS,
            max_episodes: DEFAULT_WATCH_EPISODES,
            max_batches: DEFAULT_WATCH_BATCHES,
            max_rows: DEFAULT_WATCH_ROWS,
            max_transitions_per_episode: DEFAULT_WATCH_TRANSITIONS,
            max_json_depth: DEFAULT_WATCH_JSON_DEPTH,
            max_json_elements: DEFAULT_WATCH_JSON_ELEMENTS,
            max_tensor_elements: DEFAULT_WATCH_TENSOR_ELEMENTS,
            max_string_bytes: DEFAULT_WATCH_STRING_BYTES,
            max_cache_bytes: DEFAULT_WATCH_CACHE_BYTES,
            max_indexed_frames: DEFAULT_WATCH_INDEXED_FRAMES,
            max_series: DEFAULT_WATCH_METRIC_SERIES,
            max_values_per_row: DEFAULT_WATCH_METRIC_VALUES,
            max_points_per_series: DEFAULT_WATCH_METRIC_POINTS_PER_SERIES,
            max_total_points: DEFAULT_WATCH_METRIC_TOTAL_POINTS,
        }
    }
}

fn run(args: Args) -> CliResult<()> {
    match args.command {
        Command::List { aliases, params } => list_envs(aliases, params),
        Command::Check {
            env_id,
            seed,
            strict,
            param,
        } => check_env(&env_id, seed, strict, &param),
        Command::Params { env_id, all } => print_params(&env_id, all),
        Command::Rollout {
            env_id,
            steps,
            seed,
            render_mode,
            record,
            arrow,
            chunk_episodes,
            max_active_episode_transitions,
            max_active_episode_bytes,
            param,
        } => {
            let recording_requested = record.is_some() || arrow.is_some();
            let recording_option_given = chunk_episodes.is_some()
                || max_active_episode_transitions.is_some()
                || max_active_episode_bytes.is_some();
            if !recording_requested {
                if recording_option_given {
                    return Err(CliError::unsupported(
                        "rollout recording options require --record or --arrow",
                    ));
                }
                return rollout(&env_id, steps, seed, render_mode, &param);
            }

            recording::record_rollout(recording::RecordRolloutRequest {
                env_id: &env_id,
                steps,
                seed,
                render_mode,
                num_envs: 1,
                auto_reset_mode: VectorAutoResetMode::NextStep,
                chunk_episodes: chunk_episodes.unwrap_or(DEFAULT_RECORD_CHUNK_EPISODES),
                max_active_episode_transitions: max_active_episode_transitions
                    .unwrap_or(DEFAULT_RECORD_MAX_ACTIVE_EPISODE_TRANSITIONS),
                max_active_episode_bytes: max_active_episode_bytes
                    .unwrap_or(DEFAULT_RECORD_MAX_ACTIVE_EPISODE_BYTES),
                record_path: record.as_ref(),
                arrow_path: arrow.as_ref(),
                params: &param,
            })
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
            chunk_episodes,
            max_active_episode_transitions,
            max_active_episode_bytes,
            param,
        } => recording::record_rollout(recording::RecordRolloutRequest {
            env_id: &env_id,
            steps,
            seed,
            render_mode,
            num_envs,
            auto_reset_mode,
            chunk_episodes,
            max_active_episode_transitions,
            max_active_episode_bytes,
            record_path: Some(&path),
            arrow_path: arrow.as_ref(),
            params: &param,
        }),
        Command::Dataset { command } => match command {
            DatasetCommand::Inspect { path } => dataset::inspect_dataset(&path),
        },
        Command::Watch {
            path,
            format,
            limits,
        } => watch(WatchRequest {
            path: &path,
            format,
            limits,
        }),
        Command::View {
            env_id,
            interactive,
            vector,
            count,
            focus,
            width,
            height,
            seed,
            fallback_fps,
            param,
            resident,
        } => view(ViewRequest {
            env_id: &env_id,
            interactive,
            vector,
            count,
            focus,
            width,
            height,
            seed,
            fallback_fps,
            params: &param,
            resident,
        }),
    }
}

#[cfg(all(feature = "dataset", feature = "ratatui"))]
fn watch(request: WatchRequest<'_>) -> CliResult<()> {
    watch::watch(request)
}

#[cfg(not(all(feature = "dataset", feature = "ratatui")))]
fn watch(request: WatchRequest<'_>) -> CliResult<()> {
    let mut missing = Vec::new();
    #[cfg(not(feature = "dataset"))]
    missing.push("dataset");
    #[cfg(not(feature = "ratatui"))]
    missing.push("ratatui");
    Err(CliError::unsupported(format!(
        "offline watch for '{}' requires rebuilding the CLI with the missing {} feature(s)",
        request.path.display(),
        missing.join(" and ")
    )))
}

#[cfg(feature = "envs")]
fn list_envs(aliases: bool, schemas: bool) -> CliResult<()> {
    native_env::list_envs(aliases, schemas)
}

#[cfg(not(feature = "envs"))]
fn list_envs(_aliases: bool, _schemas: bool) -> CliResult<()> {
    Err(availability::native_envs_unavailable())
}

#[cfg(feature = "envs")]
fn print_params(env_id: &str, all: bool) -> CliResult<()> {
    native_env::print_params(env_id, all)
}

#[cfg(not(feature = "envs"))]
fn print_params(_env_id: &str, _all: bool) -> CliResult<()> {
    Err(availability::native_envs_unavailable())
}

fn check_env(
    env_id: &str,
    seed: u64,
    strict: bool,
    overrides: &[params::ParamAssignment],
) -> CliResult<()> {
    if routes_to_native(env_id)? {
        return check_native_env(env_id, seed, strict, overrides);
    }

    reject_python_params(env_id, overrides)?;
    check_python_env(env_id, seed, strict)
}

/// Refuse `--param` for a Python-hosted environment.
///
/// The parameter contract is the native schema's; a Python environment has no
/// published schema here, so silently ignoring the flag would be the worst
/// outcome: the run would look configured and would not be.
fn reject_python_params(env_id: &str, overrides: &[params::ParamAssignment]) -> CliResult<()> {
    if overrides.is_empty() {
        return Ok(());
    }
    Err(CliError::unsupported(format!(
        "--param is only supported for Rust-native environments; '{env_id}' is Python-hosted"
    )))
}

#[cfg(feature = "envs")]
fn check_native_env(
    env_id: &str,
    seed: u64,
    strict: bool,
    overrides: &[params::ParamAssignment],
) -> CliResult<()> {
    native_env::check_env(env_id, seed, strict, overrides)
}

#[cfg(not(feature = "envs"))]
fn check_native_env(
    _env_id: &str,
    _seed: u64,
    _strict: bool,
    _overrides: &[params::ParamAssignment],
) -> CliResult<()> {
    Err(availability::native_envs_unavailable())
}

#[cfg(feature = "python")]
fn check_python_env(env_id: &str, seed: u64, strict: bool) -> CliResult<()> {
    python_env::check_env(env_id, seed, strict)
}

#[cfg(not(feature = "python"))]
fn check_python_env(env_id: &str, _seed: u64, _strict: bool) -> CliResult<()> {
    Err(availability::python_envs_unavailable(env_id))
}

fn rollout(
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    overrides: &[params::ParamAssignment],
) -> CliResult<()> {
    if routes_to_native(env_id)? {
        return rollout_native(env_id, steps, seed, render_mode, overrides);
    }

    reject_python_params(env_id, overrides)?;
    rollout_python(env_id, steps, seed, render_mode)
}

#[cfg(feature = "envs")]
fn rollout_native(
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    overrides: &[params::ParamAssignment],
) -> CliResult<()> {
    native_env::rollout(env_id, steps, seed, render_mode, overrides)
}

#[cfg(not(feature = "envs"))]
fn rollout_native(
    _env_id: &str,
    _steps: u64,
    _seed: u64,
    _render_mode: RenderMode,
    _overrides: &[params::ParamAssignment],
) -> CliResult<()> {
    Err(availability::native_envs_unavailable())
}

#[cfg(feature = "python")]
fn rollout_python(env_id: &str, steps: u64, seed: u64, render_mode: RenderMode) -> CliResult<()> {
    python_env::rollout(env_id, steps, seed, render_mode)
}

#[cfg(not(feature = "python"))]
fn rollout_python(
    env_id: &str,
    _steps: u64,
    _seed: u64,
    _render_mode: RenderMode,
) -> CliResult<()> {
    Err(availability::python_envs_unavailable(env_id))
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn view(request: ViewRequest<'_>) -> CliResult<()> {
    view::view(request)
}

#[cfg(not(all(feature = "envs", feature = "ratatui")))]
fn view(request: ViewRequest<'_>) -> CliResult<()> {
    let ViewRequest {
        env_id,
        interactive,
        ..
    } = request;
    let mode = if interactive {
        "interactive terminal viewing"
    } else {
        "headless terminal rendering"
    };
    let mut missing = Vec::new();
    #[cfg(not(feature = "envs"))]
    missing.push("envs");
    #[cfg(not(feature = "ratatui"))]
    missing.push("ratatui");
    Err(CliError::unsupported(format!(
        "{mode} for '{env_id}' requires rebuilding the CLI with the missing {} feature(s)",
        missing.join(" and ")
    )))
}

/// Route an environment ID between the native catalog and the Python provider.
///
/// The native registration owner decides: an ID it resolves or that claims its
/// `rs/` namespace is native.
#[cfg(feature = "envs")]
fn routes_to_native(env_id: &str) -> CliResult<bool> {
    Ok(native_env::catalog()?.owns_env_id(env_id))
}

/// Without the `envs` feature the native registration owner is not compiled,
/// so only the CLI's feature policy remains: IDs in the native `rs/` namespace
/// (reserved by `EnvSpec::new_rs`) report the missing feature instead of being
/// routed to the Python provider.
#[cfg(not(feature = "envs"))]
#[allow(clippy::unnecessary_wraps)]
fn routes_to_native(env_id: &str) -> CliResult<bool> {
    Ok(env_id.starts_with("rs/"))
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn parses_active_episode_recording_bounds() {
        let args = Args::try_parse_from([
            "gymnasium",
            "record",
            "rs/classic_control/cartpole",
            "rollout.jsonl",
            "--chunk-episodes",
            "3",
            "--max-active-episode-transitions",
            "7",
            "--max-active-episode-bytes",
            "1024",
        ])
        .unwrap();

        match args.command {
            Command::Record {
                chunk_episodes,
                max_active_episode_transitions,
                max_active_episode_bytes,
                ..
            } => {
                assert_eq!(chunk_episodes, 3);
                assert_eq!(max_active_episode_transitions, 7);
                assert_eq!(max_active_episode_bytes, 1024);
            }
            other => panic!("expected record command, got {other:?}"),
        }
    }

    #[test]
    #[cfg(all(feature = "envs", feature = "ratatui"))]
    fn parses_view_interactive_flag() {
        let args = Args::try_parse_from([
            "gymnasium",
            "view",
            "rs/classic_control/cart_pole",
            "--interactive",
        ])
        .unwrap();

        match args.command {
            Command::View { interactive, .. } => assert!(interactive),
            other => panic!("expected view command, got {other:?}"),
        }
    }

    #[test]
    fn parses_vector_view_flag() {
        let args = Args::try_parse_from([
            "gymnasium",
            "view",
            "rs/classic_control/cart_pole",
            "--interactive",
            "--vec",
            "--count",
            "3",
        ])
        .unwrap();

        match args.command {
            Command::View {
                interactive,
                vector,
                count,
                ..
            } => {
                assert!(interactive);
                assert!(vector);
                assert_eq!(count, 3);
            }
            other => panic!("expected view command, got {other:?}"),
        }
    }

    #[test]
    fn parses_nonzero_view_fallback_fps_and_rejects_zero() {
        let defaults =
            Args::try_parse_from(["gymnasium", "view", "rs/classic_control/mountain_car"]).unwrap();
        match defaults.command {
            Command::View { fallback_fps, .. } => assert_eq!(fallback_fps.get(), 20),
            other => panic!("expected view command, got {other:?}"),
        }

        let configured = Args::try_parse_from([
            "gymnasium",
            "view",
            "rs/classic_control/mountain_car",
            "--fallback-fps",
            "37",
        ])
        .unwrap();
        match configured.command {
            Command::View { fallback_fps, .. } => assert_eq!(fallback_fps.get(), 37),
            other => panic!("expected view command, got {other:?}"),
        }

        assert!(
            Args::try_parse_from([
                "gymnasium",
                "view",
                "rs/classic_control/mountain_car",
                "--fallback-fps",
                "0",
            ])
            .is_err()
        );
    }

    #[test]
    fn clap_errors_escape_hostile_values() {
        let hostile = "bad\u{1b}[31m\r\n\u{85}";
        let error = Args::try_parse_from([
            "gymnasium",
            "record",
            "rs/classic_control/cart_pole",
            "out.jsonl",
            "--auto-reset",
            hostile,
        ])
        .expect_err("hostile autoreset mode must be rejected");
        let rendered = sanitized_parse_error(&error);

        assert!(
            rendered.contains(
                r"invalid vector autoreset mode 'bad\u{1b}[31m\r\n\u{85}'; expected next_step, same_step, or disabled"
            ),
            "rendered parser error lost the escaped value: {rendered:?}"
        );
        assert!(
            rendered
                .chars()
                .all(|character| character == '\n' || !character.is_control()),
            "parser error contains an unsafe terminal control: {rendered:?}"
        );
    }

    #[test]
    fn clap_errors_keep_their_line_layout() {
        let error = Args::try_parse_from(["gymnasium", "--frobnicate"])
            .expect_err("an unknown flag must be rejected");
        let rendered = sanitized_parse_error(&error);

        assert!(rendered.contains("\n\nUsage: "), "{rendered:?}");
        assert!(rendered.ends_with('\n'), "{rendered:?}");
        assert!(!rendered.contains("\\n"), "{rendered:?}");
    }
}
