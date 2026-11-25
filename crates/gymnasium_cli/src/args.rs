//! Clap definitions for the `gymnasium` binary and its user-visible help text.

use std::num::NonZeroU32;
use std::path::PathBuf;

use clap::{Args as ClapArgs, Parser, Subcommand, ValueEnum};
use gymnasium::{RenderMode, VectorAutoResetMode};

use crate::params::{OptionAssignment, ParamAssignment};
use crate::{params, parsing};

pub(crate) const DEFAULT_RECORD_CHUNK_EPISODES: usize = 64;
pub(crate) const DEFAULT_RECORD_MAX_ACTIVE_EPISODE_TRANSITIONS: usize = 4096;
pub(crate) const DEFAULT_RECORD_MAX_ACTIVE_EPISODE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Parser, Debug)]
#[command(author, version, about)]
pub(crate) struct Args {
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Subcommand, Debug)]
pub(crate) enum Command {
    /// List registered native environments with discrete and continuous actions.
    List {
        /// Show aliases with canonical environment IDs.
        #[arg(long)]
        aliases: bool,
        /// Print parameter schemas as optimiser-DSL lines.
        #[arg(long = "params")]
        params: bool,
    },
    /// Check a native or Python-hosted environment (`python` feature).
    Check {
        /// Environment ID or alias.
        env_id: String,
        /// Deterministic seed for checking and environment configuration.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Exit nonzero if the checker reports an issue.
        #[arg(long)]
        strict: bool,
        #[command(flatten)]
        param: ParamArgs,
    },
    /// Run a short random-action rollout. Recorded and unrecorded rollouts support both action families.
    Rollout {
        /// Environment ID or alias.
        env_id: String,
        /// Maximum steps to execute.
        #[arg(long, default_value_t = 5)]
        steps: u64,
        /// Deterministic seed for action sampling and environment configuration.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Render mode to request from the environment.
        #[arg(long, default_value = "none", value_parser = parsing::parse_render_mode)]
        render_mode: RenderMode,
        /// Write a JSONL trajectory dataset (requires the `dataset` feature).
        #[arg(long, value_name = "PATH")]
        record: Option<PathBuf>,
        /// Write an experimental Arrow IPC dataset (requires the `arrow` feature).
        #[arg(long, value_name = "PATH")]
        arrow: Option<PathBuf>,
        /// Recording only. Completed episodes per output chunk. [default: 64]
        #[arg(long)]
        chunk_episodes: Option<usize>,
        /// Recording only. Maximum transitions per active episode. [default: 4096]
        #[arg(
            long = "max-active-episode-transitions",
            alias = "max-episode-transitions"
        )]
        max_active_episode_transitions: Option<usize>,
        /// Recording only. Maximum deterministic logical bytes per active episode. [default: 67108864]
        #[arg(long = "max-active-episode-bytes", alias = "max-episode-bytes")]
        max_active_episode_bytes: Option<usize>,
        #[command(flatten)]
        param: ParamArgs,
    },
    /// Record a short random-action rollout for native environments (both action families).
    Record {
        /// Environment ID or alias.
        env_id: String,
        /// Dataset output path.
        path: PathBuf,
        /// Maximum steps to execute.
        #[arg(long, default_value_t = 5)]
        steps: u64,
        /// Deterministic seed for action sampling and environment configuration.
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
        /// Also write an experimental Arrow IPC dataset (requires the `arrow` feature).
        #[arg(long, value_name = "PATH")]
        arrow: Option<PathBuf>,
        /// Completed episodes per output chunk.
        #[arg(long, default_value_t = 64)]
        chunk_episodes: usize,
        /// Transitions retained per active episode.
        #[arg(
            long = "max-episode-transitions",
            alias = "max-active-episode-transitions",
            default_value_t = 4096
        )]
        max_active_episode_transitions: usize,
        /// Deterministic logical bytes retained per active episode.
        #[arg(
            long = "max-episode-bytes",
            alias = "max-active-episode-bytes",
            default_value_t = 64 * 1024 * 1024
        )]
        max_active_episode_bytes: usize,
        #[command(flatten)]
        param: ParamArgs,
    },
    /// Inspect recorded trajectory datasets.
    Dataset {
        #[command(subcommand)]
        command: DatasetCommand,
    },
    /// Replay a saved trajectory or inspect metrics or an Arrow summary offline.
    Watch {
        /// Path to the saved artifact.
        path: PathBuf,
        /// Override file-format detection.
        #[arg(long, value_enum)]
        format: Option<WatchFormat>,
        /// Replay scenes (default) or rasterized RGB frames.
        #[arg(long, value_enum)]
        render: Option<ViewRender>,
        #[command(flatten)]
        picture: PictureArgs,
        #[command(flatten)]
        limits: WatchLimitArgs,
    },
    /// Render a deterministic headless grid or run a live terminal viewer (both native action families).
    View {
        /// Environment ID or alias.
        env_id: String,
        /// Run a live terminal viewer instead of printing one headless frame.
        #[arg(long)]
        interactive: bool,
        /// Use one fixed-width native vector environment in live mode.
        #[arg(long = "vec")]
        vector: bool,
        /// Number of environment tiles in the grid.
        #[arg(long, default_value_t = 4)]
        count: usize,
        /// Tile to focus.
        #[arg(long)]
        focus: Option<usize>,
        /// Headless renderer width.
        #[arg(long, default_value_t = 80)]
        width: u16,
        /// Headless renderer height.
        #[arg(long, default_value_t = 24)]
        height: u16,
        /// Deterministic seed for rendered environments.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Frames per second when an environment reports no native cadence.
        #[arg(long, default_value = "20")]
        fallback_fps: NonZeroU32,
        /// Run the environment's CubeCL-resident twin instead of its host version.
        ///
        /// Requires `cubecl-wgpu` or `cubecl-cpu`. `--runtime` selects the backend. Each tile
        /// shows one resident lane: Flappy uses pixels and other environments use scenes.
        #[arg(long)]
        resident: bool,
        /// Choose scene or RGB output.
        ///
        /// By default, host views show scenes and resident Flappy shows pixels. In headless host
        /// mode, omit `--render`, `--pixels` and `--color` for a text preview. Set any of them for
        /// picture tiles. Headless resident views always show pictures.
        #[arg(long, value_enum)]
        render: Option<ViewRender>,
        #[command(flatten)]
        picture: PictureArgs,
        /// Auto selects WGPU when available, otherwise CPU.
        #[arg(long, value_enum, default_value_t = ViewRuntime::Auto)]
        runtime: ViewRuntime,
        #[command(flatten)]
        param: ParamArgs,
    },
    /// Print an environment's parameter schema as optimiser-DSL `name=spec` lines.
    Params {
        /// Environment ID or alias.
        env_id: String,
        /// Include non-searchable fields too.
        ///
        /// These fields print their fixed defaults. `Static` fields cannot change after
        /// construction; `I64` and `Bool` fields cannot be searched continuously.
        #[arg(long)]
        all: bool,
        #[command(flatten)]
        option: OptionArgs,
    },
}

// Shared by every command that constructs a native environment.
#[derive(Clone, Debug, Default, ClapArgs)]
pub(crate) struct ParamArgs {
    /// Set an environment parameter. Repeat for multiple `NAME=VALUE` overrides.
    ///
    /// Overrides apply during construction, when `Static` fields can be set. Use a canonical
    /// name or declared alias from `gymnasium params <id>`.
    #[arg(long = "param", value_name = "NAME=VALUE", value_parser = params::parse_param_assignment)]
    pub(crate) param: Vec<ParamAssignment>,
    #[command(flatten)]
    pub(crate) option: OptionArgs,
}

// Shared by every command that names a native environment.
#[derive(Clone, Debug, Default, ClapArgs)]
pub(crate) struct OptionArgs {
    /// Select a row option, e.g. `--option action=discrete`. Repeat for multiple options.
    ///
    /// Omitted options use their defaults. Unsupported combinations fail. See
    /// `gymnasium params <id>` for valid names, values and combinations.
    #[arg(long = "option", value_name = "NAME=VALUE", value_parser = params::parse_option_assignment)]
    pub(crate) option: Vec<OptionAssignment>,
}

// Terminal picture switches shared by `view` and `watch`; `crate::picture` maps them onto the
// TUI's pixel and colour modes.
#[derive(Clone, Copy, Debug, Default, ClapArgs)]
pub(crate) struct PictureArgs {
    /// Pixel encoding for rendered pictures (default: auto).
    #[arg(long, value_enum)]
    pub(crate) pixels: Option<ViewPixels>,
    /// Terminal color mode (default: auto).
    #[arg(long, value_enum)]
    pub(crate) color: Option<ViewColor>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub(crate) enum ViewRender {
    #[default]
    Scene,
    Rgb,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub(crate) enum ViewPixels {
    #[default]
    Auto,
    HalfBlock,
    Braille,
    Ascii,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub(crate) enum ViewColor {
    #[default]
    Auto,
    Truecolor,
    Indexed,
    Ansi16,
    Mono,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub(crate) enum ViewRuntime {
    #[default]
    Auto,
    Wgpu,
    Cpu,
}

impl Command {
    pub(crate) const fn name(&self) -> &'static str {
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
pub(crate) enum DatasetCommand {
    /// Validate and summarize an experimental Arrow IPC trajectory dataset.
    Inspect {
        /// Dataset path to inspect.
        path: PathBuf,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum WatchFormat {
    Trajectory,
    Metrics,
    Arrow,
}

/// Resource budgets for the offline watch reader.
///
/// These are deliberately command-line values rather than environment
/// variables, so a replay has an explicit, reproducible admission policy.
#[derive(Clone, Copy, Debug, ClapArgs)]
#[expect(
    clippy::struct_field_names,
    reason = "every field is a `max_*` limit flag"
)]
pub(crate) struct WatchLimitArgs {
    /// Physical bytes allowed per JSONL row, including its trailing newline.
    #[arg(
        long = "max-record-bytes",
        visible_alias = "max-row-bytes",
        alias = "max-line-bytes",
        default_value_t = DEFAULT_WATCH_RECORD_BYTES
    )]
    pub(crate) max_record_bytes: usize,
    /// Total physical bytes allowed from the input.
    #[arg(long, default_value_t = DEFAULT_WATCH_TOTAL_BYTES)]
    pub(crate) max_total_bytes: u64,
    /// Nonblank JSONL records to index or plot.
    #[arg(
        long,
        visible_alias = "max-indexed-records",
        default_value_t = DEFAULT_WATCH_RECORDS
    )]
    pub(crate) max_records: usize,
    /// Trajectory episodes to index.
    #[arg(
        long,
        visible_alias = "max-indexed-episodes",
        default_value_t = DEFAULT_WATCH_EPISODES
    )]
    pub(crate) max_episodes: usize,
    /// Arrow record batches to accept.
    #[arg(long, default_value_t = DEFAULT_WATCH_BATCHES)]
    pub(crate) max_batches: usize,
    /// Arrow rows to accept.
    #[arg(
        long,
        visible_alias = "max-indexed-rows",
        default_value_t = DEFAULT_WATCH_ROWS
    )]
    pub(crate) max_rows: usize,
    /// Transitions to load per trajectory episode.
    #[arg(long, default_value_t = DEFAULT_WATCH_TRANSITIONS)]
    pub(crate) max_transitions_per_episode: usize,
    /// JSON nesting depth allowed per input record.
    #[arg(long, default_value_t = DEFAULT_WATCH_JSON_DEPTH)]
    pub(crate) max_json_depth: usize,
    /// Total array elements and object members allowed per JSON record.
    #[arg(long, default_value_t = DEFAULT_WATCH_JSON_ELEMENTS)]
    pub(crate) max_json_elements: usize,
    /// Values allowed per trajectory tensor.
    #[arg(long, default_value_t = DEFAULT_WATCH_TENSOR_ELEMENTS)]
    pub(crate) max_tensor_elements: usize,
    /// Decoded UTF-8 bytes allowed per JSON string.
    #[arg(long, default_value_t = DEFAULT_WATCH_STRING_BYTES)]
    pub(crate) max_string_bytes: usize,
    /// Physical bytes allowed per trajectory row and deterministic logical JSON bytes per decoded
    /// episode. Deserialization staging stays within the row limit. This is not a process-memory
    /// limit.
    #[arg(
        long,
        visible_alias = "max-active-bytes",
        default_value_t = DEFAULT_WATCH_CACHE_BYTES
    )]
    pub(crate) max_cache_bytes: usize,
    /// Trajectory frames to index, including resets and transitions.
    #[arg(
        long,
        visible_alias = "max-frames",
        default_value_t = DEFAULT_WATCH_INDEXED_FRAMES
    )]
    pub(crate) max_indexed_frames: usize,
    /// Distinct metric series to accept.
    #[arg(long, default_value_t = DEFAULT_WATCH_METRIC_SERIES)]
    pub(crate) max_series: usize,
    /// Metric values allowed in one row's `values` object.
    #[arg(long, default_value_t = DEFAULT_WATCH_METRIC_VALUES)]
    pub(crate) max_values_per_row: usize,
    /// Points allowed per metric series.
    #[arg(
        long,
        visible_alias = "max-series-points",
        default_value_t = DEFAULT_WATCH_METRIC_POINTS_PER_SERIES
    )]
    pub(crate) max_points_per_series: usize,
    /// Total metric points allowed across all series.
    #[arg(long, default_value_t = DEFAULT_WATCH_METRIC_TOTAL_POINTS)]
    pub(crate) max_total_points: usize,
}

pub(crate) const DEFAULT_WATCH_RECORD_BYTES: usize = 1024 * 1024;
pub(crate) const DEFAULT_WATCH_TOTAL_BYTES: u64 = 256 * 1024 * 1024;
pub(crate) const DEFAULT_WATCH_RECORDS: usize = 1_000_000;
pub(crate) const DEFAULT_WATCH_EPISODES: usize = 100_000;
pub(crate) const DEFAULT_WATCH_BATCHES: usize = 100_000;
pub(crate) const DEFAULT_WATCH_ROWS: usize = 10_000_000;
pub(crate) const DEFAULT_WATCH_TRANSITIONS: usize = 4_096;
pub(crate) const DEFAULT_WATCH_JSON_DEPTH: usize = 64;
pub(crate) const DEFAULT_WATCH_JSON_ELEMENTS: usize = 1_000_000;
pub(crate) const DEFAULT_WATCH_TENSOR_ELEMENTS: usize = 1_000_000;
pub(crate) const DEFAULT_WATCH_STRING_BYTES: usize = 1024 * 1024;
pub(crate) const DEFAULT_WATCH_CACHE_BYTES: usize = 8 * 1024 * 1024;
pub(crate) const DEFAULT_WATCH_INDEXED_FRAMES: usize = 10_000_000;
pub(crate) const DEFAULT_WATCH_METRIC_SERIES: usize = 256;
pub(crate) const DEFAULT_WATCH_METRIC_VALUES: usize = 256;
pub(crate) const DEFAULT_WATCH_METRIC_POINTS_PER_SERIES: usize = 100_000;
pub(crate) const DEFAULT_WATCH_METRIC_TOTAL_POINTS: usize = 1_000_000;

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

#[cfg(test)]
mod tests {
    use clap::error::ErrorKind;

    use super::*;

    fn parse_error(argv: &[&str]) -> clap::Error {
        Args::try_parse_from(argv).expect_err("fixture arguments must be rejected")
    }

    #[test]
    fn unknown_render_modes_parse_through_for_environment_validation() {
        // `RenderMode::from_str` is infallible, so the CLI parser cannot reject a mode; the
        // environment validates it at construction instead.
        let args =
            Args::try_parse_from(["gymnasium", "rollout", "id", "--render-mode", "hologram"])
                .expect("render modes are validated by the environment, not the parser");

        match args.command {
            Command::Rollout { render_mode, .. } => {
                assert_eq!(render_mode, RenderMode::Other("hologram".to_string()));
            }
            other => panic!("expected rollout command, got {other:?}"),
        }
    }

    #[test]
    fn rejects_malformed_param_assignments() {
        for (assignment, message) in [
            ("gravity", "expected NAME=VALUE"),
            ("=9.8", "with both sides non-empty"),
            ("gravity=", "with both sides non-empty"),
            (" = ", "with both sides non-empty"),
        ] {
            let error = parse_error(&["gymnasium", "check", "id", "--param", assignment]);

            assert_eq!(error.kind(), ErrorKind::ValueValidation, "{assignment:?}");
            assert!(
                error.to_string().contains(message),
                "{assignment:?}: {error}"
            );
        }
    }

    #[test]
    fn rejects_unknown_value_enum_choices() {
        for argv in [
            &["gymnasium", "watch", "run.jsonl", "--format", "csv"][..],
            &["gymnasium", "watch", "run.jsonl", "--render", "svg"],
            &["gymnasium", "watch", "run.jsonl", "--pixels", "sixel"],
            &["gymnasium", "view", "id", "--color", "cmyk"],
            &["gymnasium", "view", "id", "--runtime", "cuda"],
        ] {
            assert_eq!(
                parse_error(argv).kind(),
                ErrorKind::InvalidValue,
                "{argv:?}"
            );
        }
    }

    #[test]
    fn rejects_unparsable_and_out_of_range_numbers() {
        for argv in [
            &["gymnasium", "rollout", "id", "--steps", "five"][..],
            &["gymnasium", "check", "id", "--seed", "1.5"],
            &["gymnasium", "view", "id", "--width", "65536"],
            &["gymnasium", "view", "id", "--count", "lots"],
            &[
                "gymnasium",
                "record",
                "id",
                "out.jsonl",
                "--num-envs",
                "many",
            ],
            &[
                "gymnasium",
                "watch",
                "run.jsonl",
                "--max-total-bytes",
                "1e9",
            ],
        ] {
            assert_eq!(
                parse_error(argv).kind(),
                ErrorKind::ValueValidation,
                "{argv:?}"
            );
        }
    }

    #[test]
    fn rejects_missing_positionals_and_subcommands() {
        for argv in [
            &["gymnasium", "check"][..],
            &["gymnasium", "record", "id"],
            &["gymnasium", "watch"],
            &["gymnasium", "params"],
            &["gymnasium", "dataset", "inspect"],
        ] {
            assert_eq!(
                parse_error(argv).kind(),
                ErrorKind::MissingRequiredArgument,
                "{argv:?}"
            );
        }
        for argv in [&["gymnasium"][..], &["gymnasium", "dataset"]] {
            assert_eq!(
                parse_error(argv).kind(),
                ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand,
                "{argv:?}"
            );
        }
        assert_eq!(
            parse_error(&["gymnasium", "frobnicate"]).kind(),
            ErrorKind::InvalidSubcommand
        );
        assert_eq!(
            parse_error(&["gymnasium", "dataset", "summarize", "run.arrow"]).kind(),
            ErrorKind::InvalidSubcommand
        );
    }

    #[test]
    fn rejects_repeated_single_value_flags_and_foreign_flags() {
        assert_eq!(
            parse_error(&["gymnasium", "rollout", "id", "--steps", "1", "--steps", "2",]).kind(),
            ErrorKind::ArgumentConflict
        );
        // `--num-envs` belongs to `record`; `rollout` must not silently accept it.
        assert_eq!(
            parse_error(&["gymnasium", "rollout", "id", "--num-envs", "2",]).kind(),
            ErrorKind::UnknownArgument
        );
        assert_eq!(
            parse_error(&["gymnasium", "list", "extra"]).kind(),
            ErrorKind::UnknownArgument
        );
    }

    #[test]
    fn command_names_match_their_subcommands() {
        for argv in [
            &["gymnasium", "list"][..],
            &["gymnasium", "check", "id"],
            &["gymnasium", "rollout", "id"],
            &["gymnasium", "record", "id", "out.jsonl"],
            &["gymnasium", "dataset", "inspect", "run.arrow"],
            &["gymnasium", "watch", "run.jsonl"],
            &["gymnasium", "view", "id"],
            &["gymnasium", "params", "id"],
        ] {
            let args = Args::try_parse_from(argv).expect("fixture arguments should parse");
            assert_eq!(args.command.name(), argv[1]);
        }
    }

    #[test]
    fn rollout_recording_bounds_stay_unset_until_given_by_name_or_alias() {
        let unset = Args::try_parse_from(["gymnasium", "rollout", "id"])
            .expect("fixture arguments should parse");
        match unset.command {
            Command::Rollout {
                chunk_episodes,
                max_active_episode_transitions,
                max_active_episode_bytes,
                ..
            } => {
                assert_eq!(chunk_episodes, None);
                assert_eq!(max_active_episode_transitions, None);
                assert_eq!(max_active_episode_bytes, None);
            }
            other => panic!("expected rollout command, got {other:?}"),
        }

        let aliased = Args::try_parse_from([
            "gymnasium",
            "rollout",
            "id",
            "--max-episode-transitions",
            "9",
            "--max-episode-bytes",
            "512",
        ])
        .expect("fixture arguments should parse");
        match aliased.command {
            Command::Rollout {
                max_active_episode_transitions,
                max_active_episode_bytes,
                ..
            } => {
                assert_eq!(max_active_episode_transitions, Some(9));
                assert_eq!(max_active_episode_bytes, Some(512));
            }
            other => panic!("expected rollout command, got {other:?}"),
        }
    }

    #[test]
    fn record_defaults_match_the_published_constants() {
        let args = Args::try_parse_from(["gymnasium", "record", "id", "out.jsonl"])
            .expect("fixture arguments should parse");
        match args.command {
            Command::Record {
                chunk_episodes,
                max_active_episode_transitions,
                max_active_episode_bytes,
                num_envs,
                auto_reset_mode,
                ..
            } => {
                assert_eq!(chunk_episodes, DEFAULT_RECORD_CHUNK_EPISODES);
                assert_eq!(
                    max_active_episode_transitions,
                    DEFAULT_RECORD_MAX_ACTIVE_EPISODE_TRANSITIONS
                );
                assert_eq!(
                    max_active_episode_bytes,
                    DEFAULT_RECORD_MAX_ACTIVE_EPISODE_BYTES
                );
                assert_eq!(num_envs, 1);
                assert_eq!(auto_reset_mode, VectorAutoResetMode::NextStep);
            }
            other => panic!("expected record command, got {other:?}"),
        }
    }

    #[test]
    fn watch_limit_defaults_match_default_and_accept_aliases() {
        let args = Args::try_parse_from(["gymnasium", "watch", "run.jsonl"])
            .expect("fixture arguments should parse");
        let Command::Watch { limits, .. } = args.command else {
            panic!("expected watch command");
        };
        assert_eq!(
            format!("{limits:?}"),
            format!("{:?}", WatchLimitArgs::default())
        );

        for alias in ["--max-record-bytes", "--max-row-bytes", "--max-line-bytes"] {
            let args = Args::try_parse_from(["gymnasium", "watch", "run.jsonl", alias, "17"])
                .expect("fixture arguments should parse");
            let Command::Watch { limits, .. } = args.command else {
                panic!("expected watch command");
            };
            assert_eq!(limits.max_record_bytes, 17, "{alias}");
        }
    }
}
