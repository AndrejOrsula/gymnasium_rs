//! CLI tool for the Rust implementation of Gymnasium.

use std::{fmt::Display, io::Write, num::NonZeroU32, path::PathBuf, process::ExitCode};

use clap::{Parser, Subcommand, ValueEnum};
mod availability;
mod cleanup;
mod dataset;
mod formatting;
#[cfg(feature = "envs")]
mod native_env;
use gymnasium::{GymnasiumError, RenderMode, VectorAutoResetMode};

#[cfg(any(feature = "envs", feature = "python"))]
mod pacing;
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

    let args = Args::parse();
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
        #[arg(long, default_value = "none", value_parser = parsing::parse_render_mode)]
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
    },
    /// Inspect recorded trajectory datasets.
    Dataset {
        #[command(subcommand)]
        command: DatasetCommand,
    },
    /// Browse a persisted trajectory, metrics file, or Arrow summary.
    Watch {
        /// Persisted artifact path.
        path: PathBuf,
        /// Override deterministic file-format detection.
        #[arg(long, value_enum)]
        format: Option<WatchFormat>,
    },
    /// Render a deterministic headless grid or run a live terminal viewer.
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
            Self::Gymnasium(err) => write!(f, "{err}"),
            Self::Io(err) => write!(f, "{err}"),
            Self::Unsupported(message) => write!(f, "{message}"),
            Self::PrimaryAndCleanup { primary, cleanup } => {
                write!(
                    f,
                    "operation failed: {primary}; cleanup also failed: {cleanup}"
                )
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
                return recording::record_rollout(recording::RecordRolloutRequest {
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
        } => recording::record_rollout(recording::RecordRolloutRequest {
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
            DatasetCommand::Inspect { path } => dataset::inspect_dataset(&path),
        },
        Command::Watch { path, format } => watch(WatchRequest {
            path: &path,
            format,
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
fn list_envs(aliases: bool) -> CliResult<()> {
    native_env::list_envs(aliases)
}

#[cfg(not(feature = "envs"))]
fn list_envs(_aliases: bool) -> CliResult<()> {
    Err(availability::native_envs_unavailable())
}

fn check_env(env_id: &str, seed: u64, strict: bool) -> CliResult<()> {
    if routes_to_native(env_id)? {
        return check_native_env(env_id, seed, strict);
    }

    check_python_env(env_id, seed, strict)
}

#[cfg(feature = "envs")]
fn check_native_env(env_id: &str, seed: u64, strict: bool) -> CliResult<()> {
    native_env::check_env(env_id, seed, strict)
}

#[cfg(not(feature = "envs"))]
fn check_native_env(_env_id: &str, _seed: u64, _strict: bool) -> CliResult<()> {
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

fn rollout(env_id: &str, steps: u64, seed: u64, render_mode: RenderMode) -> CliResult<()> {
    if routes_to_native(env_id)? {
        return rollout_native(env_id, steps, seed, render_mode);
    }

    rollout_python(env_id, steps, seed, render_mode)
}

#[cfg(feature = "envs")]
fn rollout_native(env_id: &str, steps: u64, seed: u64, render_mode: RenderMode) -> CliResult<()> {
    native_env::rollout(env_id, steps, seed, render_mode)
}

#[cfg(not(feature = "envs"))]
fn rollout_native(
    _env_id: &str,
    _steps: u64,
    _seed: u64,
    _render_mode: RenderMode,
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

        assert!(Args::try_parse_from([
            "gymnasium",
            "view",
            "rs/classic_control/mountain_car",
            "--fallback-fps",
            "0",
        ])
        .is_err());
    }
}
