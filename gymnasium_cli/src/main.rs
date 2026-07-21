//! CLI tool for the Rust implementation of Gymnasium.

use std::{fmt::Display, path::PathBuf, process::ExitCode};

use clap::{Parser, Subcommand};
mod availability;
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
#[cfg(all(feature = "envs", feature = "ratatui"))]
mod view;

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
    /// Placeholder for the future interactive terminal viewer.
    View {
        /// Environment ID or alias.
        env_id: String,
        /// Run an interactive terminal viewer instead of printing one headless frame.
        #[arg(long)]
        interactive: bool,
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
    Io(std::io::Error),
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
        }
    }
}

impl std::error::Error for CliError {}

type CliResult<T> = Result<T, CliError>;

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
        Command::View {
            env_id,
            interactive,
            count,
            focus,
            width,
            height,
            seed,
        } => view(&env_id, interactive, count, focus, width, height, seed),
    }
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
    if is_native_env_id(env_id) {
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
    if is_native_env_id(env_id) {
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
fn view(
    env_id: &str,
    interactive: bool,
    count: usize,
    focus: Option<usize>,
    width: u16,
    height: u16,
    seed: u64,
) -> CliResult<()> {
    view::view(env_id, interactive, count, focus, width, height, seed)
}

#[cfg(not(all(feature = "envs", feature = "ratatui")))]
fn view(
    env_id: &str,
    _interactive: bool,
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

fn is_native_env_id(env_id: &str) -> bool {
    #[cfg(feature = "envs")]
    {
        native_env::is_native_env_id(env_id)
    }

    #[cfg(not(feature = "envs"))]
    {
        env_id.starts_with("rs/")
    }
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
}
