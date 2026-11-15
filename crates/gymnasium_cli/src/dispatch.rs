//! Command dispatch, process errors and terminal requests.

use std::error;
use std::fmt::{self, Display};
use std::io::{self, Write};
use std::num::NonZeroU32;
use std::path::Path;
use std::process::ExitCode;

use clap::Parser;
use clap::error::ErrorKind;

use gymnasium::telemetry::{RunId, TELEMETRY_SCHEMA_VERSION};
use gymnasium::{GymnasiumError, RenderMode, VectorAutoResetMode};
#[cfg(feature = "ratatui")]
use gymnasium_tui::runner;

use crate::availability::{
    check_native_env, check_python_env, list_envs, print_params, rollout_native, rollout_python,
    view, watch,
};
#[cfg(feature = "envs")]
use crate::native_env;
use crate::{
    Args, Command, DEFAULT_RECORD_CHUNK_EPISODES, DEFAULT_RECORD_MAX_ACTIVE_EPISODE_BYTES,
    DEFAULT_RECORD_MAX_ACTIVE_EPISODE_TRANSITIONS, DatasetCommand, ParamArgs, PictureArgs,
    ViewColor, ViewPixels, ViewRender, ViewRuntime, WatchFormat, WatchLimitArgs,
};
use crate::{dataset, formatting, recording, telemetry};

pub(crate) fn main() -> ExitCode {
    if let Err(error) = telemetry::init() {
        let _ = writeln!(io::stderr().lock(), "error: {error}");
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
        run_id = %RunId::generate(),
        telemetry_schema = TELEMETRY_SCHEMA_VERSION,
    );
    let _entered = span.enter();
    tracing::debug!("dispatching command");

    match run(args) {
        Ok(()) => {
            tracing::info!("command completed");
            ExitCode::SUCCESS
        }
        Err(err) => {
            let _ = writeln!(io::stderr().lock(), "error: {err}");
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
            && print_error.kind() != io::ErrorKind::BrokenPipe
        {
            return ExitCode::FAILURE;
        }
    } else {
        let rendered = sanitized_parse_error(&error);
        if error.use_stderr() {
            let _ = io::stderr().lock().write_all(rendered.as_bytes());
        } else {
            let _ = io::stdout().lock().write_all(rendered.as_bytes());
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
pub(crate) enum CliError {
    Gymnasium(GymnasiumError),
    Io(io::Error),
    Unsupported(String),
    /// An unsupported-operation message that already embeds the text of its cause, `source`.
    #[cfg(any(feature = "arrow", feature = "ratatui"))]
    Context {
        message: String,
        source: Box<dyn error::Error + Send + Sync>,
    },
    #[cfg(any(feature = "envs", feature = "python"))]
    PrimaryAndCleanup {
        primary: Box<Self>,
        cleanup: Box<Self>,
    },
}

impl CliError {
    pub(crate) fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported(message.into())
    }

    /// Wraps `source` behind `message`; `Display` shows only `message`, so it must embed `source`.
    #[cfg(any(feature = "arrow", feature = "ratatui"))]
    pub(crate) fn context(
        message: String,
        source: impl error::Error + Send + Sync + 'static,
    ) -> Self {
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

impl From<io::Error> for CliError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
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

impl error::Error for CliError {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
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

pub(crate) type CliResult<T> = Result<T, CliError>;

/// Runs one interactive terminal app on stdout, reporting runner failures as unsupported.
///
/// Stdout is checked to be a terminal before `app` builds the app, so a caller that opens
/// resources in `app` opens none when the check fails.
#[cfg(feature = "ratatui")]
pub(crate) fn run_terminal_app<A: runner::TerminalApp>(
    config: runner::RunnerConfig,
    app: impl FnOnce() -> CliResult<A>,
) -> CliResult<()> {
    runner::validate_stdout_terminal()
        .map_err(|error| CliError::context(error.to_string(), error))?;
    let mut app = app()?;
    runner::run_stdout(&mut app, config)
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
pub(crate) struct ViewRequest<'request> {
    pub(crate) env_id: &'request str,
    /// Construction-time parameter overrides and row options applied to every rendered tile.
    pub(crate) params: &'request ParamArgs,
    /// Whether to view the device-resident twin instead of the host environment.
    pub(crate) resident: bool,
    pub(crate) interactive: bool,
    pub(crate) vector: bool,
    pub(crate) count: usize,
    pub(crate) focus: Option<usize>,
    pub(crate) width: u16,
    pub(crate) height: u16,
    pub(crate) seed: u64,
    pub(crate) fallback_fps: NonZeroU32,
    pub(crate) render: Option<ViewRender>,
    pub(crate) pixels: Option<ViewPixels>,
    pub(crate) color: Option<ViewColor>,
    pub(crate) runtime: ViewRuntime,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(all(feature = "dataset", feature = "ratatui")),
    allow(
        dead_code,
        reason = "only the terminal dataset watcher uses this request"
    )
)]
pub(crate) struct WatchRequest<'request> {
    pub(crate) path: &'request Path,
    pub(crate) format: Option<WatchFormat>,
    pub(crate) render: Option<ViewRender>,
    pub(crate) picture: PictureArgs,
    pub(crate) limits: WatchLimitArgs,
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
