//! CLI tool for the Rust implementation of Gymnasium.

use std::fmt::Display;
use std::io::Write;
use std::num::NonZeroU32;
use std::process::ExitCode;

use clap::Parser;
use clap::error::ErrorKind;

/// `print!` for the stdout protocol; see [`formatting::write_stdout`].
#[allow(unused_macros, reason = "every caller is feature-gated")]
macro_rules! out {
    ($($arg:tt)*) => {
        $crate::formatting::write_stdout(format_args!($($arg)*))
    };
}

/// `println!` for the stdout protocol; see [`formatting::write_stdout`].
#[allow(unused_macros, reason = "every caller is feature-gated")]
macro_rules! outln {
    ($($arg:tt)*) => {
        $crate::formatting::write_stdout(format_args!("{}\n", format_args!($($arg)*)))
    };
}

mod args;
mod availability;
#[cfg(any(feature = "envs", feature = "python"))]
mod cleanup;
mod dataset;
mod formatting;
#[cfg(feature = "envs")]
mod native_env;
use args::{
    Args, Command, DEFAULT_RECORD_CHUNK_EPISODES, DEFAULT_RECORD_MAX_ACTIVE_EPISODE_BYTES,
    DEFAULT_RECORD_MAX_ACTIVE_EPISODE_TRANSITIONS, DatasetCommand, ParamArgs, PictureArgs,
    ViewColor, ViewPixels, ViewRender, ViewRuntime, WatchFormat, WatchLimitArgs,
};
use availability::{
    check_native_env, check_python_env, list_envs, print_params, rollout_native, rollout_python,
    view, watch,
};
use gymnasium::{GymnasiumError, RenderMode, VectorAutoResetMode};

#[cfg(any(feature = "envs", feature = "python"))]
mod pacing;
mod params;
mod parsing;
#[cfg(feature = "ratatui")]
mod picture;
#[cfg(feature = "python")]
mod python_env;
mod recording;
#[cfg(any(feature = "envs", feature = "python"))]
mod rollout;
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
        if let Err(print_error) = error.print()
            && print_error.kind() != std::io::ErrorKind::BrokenPipe
        {
            return ExitCode::FAILURE;
        }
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

#[derive(Debug)]
enum CliError {
    Gymnasium(GymnasiumError),
    Io(std::io::Error),
    Unsupported(String),
    /// An unsupported-operation message that already embeds the text of its cause, `source`.
    #[cfg(any(feature = "arrow", feature = "ratatui"))]
    Context {
        message: String,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[cfg(any(feature = "envs", feature = "python"))]
    PrimaryAndCleanup {
        primary: Box<Self>,
        cleanup: Box<Self>,
    },
}

impl CliError {
    fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported(message.into())
    }

    /// Wraps `source` behind `message`; `Display` shows only `message`, so it must embed `source`.
    #[cfg(any(feature = "arrow", feature = "ratatui"))]
    fn context(message: String, source: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::Context {
            message,
            source: Box::new(source),
        }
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
                f.write_str(&formatting::escape_terminal_text(&err.to_string()))
            }
            Self::Io(err) => f.write_str(&formatting::escape_terminal_text(&err.to_string())),
            Self::Unsupported(message) => f.write_str(&formatting::escape_terminal_text(message)),
            #[cfg(any(feature = "arrow", feature = "ratatui"))]
            Self::Context { message, .. } => {
                f.write_str(&formatting::escape_terminal_text(message))
            }
            #[cfg(any(feature = "envs", feature = "python"))]
            Self::PrimaryAndCleanup { primary, cleanup } => {
                let message =
                    format!("operation failed: {primary}; cleanup also failed: {cleanup}");
                f.write_str(&formatting::escape_terminal_text(&message))
            }
        }
    }
}

impl std::error::Error for CliError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gymnasium(err) => Some(err),
            Self::Io(err) => Some(err),
            Self::Unsupported(_) => None,
            #[cfg(any(feature = "arrow", feature = "ratatui"))]
            Self::Context { source, .. } => Some(source.as_ref()),
            #[cfg(any(feature = "envs", feature = "python"))]
            Self::PrimaryAndCleanup { primary, .. } => Some(primary.as_ref()),
        }
    }
}

type CliResult<T> = Result<T, CliError>;

/// Runs one interactive terminal app on stdout, reporting runner failures as unsupported.
///
/// Stdout is checked to be a terminal before `app` builds the app, so a caller that opens
/// resources in `app` opens none when the check fails.
#[cfg(feature = "ratatui")]
fn run_terminal_app<A: gymnasium_tui::runner::TerminalApp>(
    config: gymnasium_tui::runner::RunnerConfig,
    app: impl FnOnce() -> CliResult<A>,
) -> CliResult<()> {
    gymnasium_tui::runner::validate_stdout_terminal()
        .map_err(|error| CliError::context(error.to_string(), error))?;
    let mut app = app()?;
    gymnasium_tui::runner::run_stdout(&mut app, config)
        .map_err(|error| CliError::context(error.to_string(), error))
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(all(feature = "envs", feature = "ratatui")),
    allow(
        dead_code,
        reason = "only the native terminal viewer uses this request"
    )
)]
struct ViewRequest<'request> {
    env_id: &'request str,
    /// Construction-time parameter overrides and row options applied to every rendered tile.
    params: &'request ParamArgs,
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
    render: Option<ViewRender>,
    pixels: Option<ViewPixels>,
    color: Option<ViewColor>,
    runtime: ViewRuntime,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(all(feature = "dataset", feature = "ratatui")),
    allow(
        dead_code,
        reason = "only the terminal dataset watcher uses this request"
    )
)]
struct WatchRequest<'request> {
    path: &'request std::path::Path,
    format: Option<WatchFormat>,
    render: Option<ViewRender>,
    picture: PictureArgs,
    limits: WatchLimitArgs,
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
        Command::Params {
            env_id,
            all,
            option,
        } => print_params(&env_id, all, &option),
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
                record_path: record.as_deref(),
                arrow_path: arrow.as_deref(),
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
            record_path: Some(path.as_path()),
            arrow_path: arrow.as_deref(),
            params: &param,
        }),
        Command::Dataset { command } => match command {
            DatasetCommand::Inspect { path } => dataset::inspect_dataset(&path),
        },
        Command::Watch {
            path,
            format,
            render,
            picture,
            limits,
        } => watch(WatchRequest {
            path: &path,
            format,
            render,
            picture,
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
            render,
            picture: PictureArgs { pixels, color },
            runtime,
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
            render,
            pixels,
            color,
            runtime,
            params: &param,
            resident,
        }),
    }
}

fn check_env(env_id: &str, seed: u64, strict: bool, args: &ParamArgs) -> CliResult<()> {
    if routes_to_native(env_id)? {
        return check_native_env(env_id, seed, strict, args);
    }

    reject_python_params(env_id, args)?;
    check_python_env(env_id, seed, strict)
}

/// Refuse `--param` and `--option` for a Python-hosted environment.
///
/// The parameter and option contracts are the native catalog's; a Python
/// environment publishes neither here, so silently ignoring a flag would be the
/// worst outcome: the run would look configured and would not be.
fn reject_python_params(env_id: &str, args: &ParamArgs) -> CliResult<()> {
    let flag = if !args.param.is_empty() {
        "--param"
    } else if !args.option.option.is_empty() {
        "--option"
    } else {
        return Ok(());
    };
    Err(CliError::unsupported(format!(
        "{flag} is only supported for Rust-native environments; '{env_id}' is Python-hosted"
    )))
}

fn rollout(
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    args: &ParamArgs,
) -> CliResult<()> {
    if routes_to_native(env_id)? {
        return rollout_native(env_id, steps, seed, render_mode, args);
    }

    reject_python_params(env_id, args)?;
    rollout_python(env_id, steps, seed, render_mode)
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
#[expect(
    clippy::unnecessary_wraps,
    reason = "matches the fallible native router built with `envs`"
)]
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
        .expect("valid fixture arguments should parse");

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
        .expect("valid fixture arguments should parse");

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
        .expect("valid fixture arguments should parse");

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
        .expect("valid fixture arguments should parse");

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
            Args::try_parse_from(["gymnasium", "view", "rs/classic_control/mountain_car"])
                .expect("valid fixture arguments should parse");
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
        .expect("valid fixture arguments should parse");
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
