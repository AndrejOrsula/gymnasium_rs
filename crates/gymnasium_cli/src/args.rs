//! Clap definitions for the `gymnasium` binary: the command tree, its flags, and their defaults.
//!
//! Doc comments on these items are the user-visible `--help` text, so editing them changes CLI
//! output.

use std::{num::NonZeroU32, path::PathBuf};

use clap::{Args as ClapArgs, Parser, Subcommand, ValueEnum};
use gymnasium::{RenderMode, VectorAutoResetMode};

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
    /// List registered native environments (discrete and continuous action families).
    List {
        /// Include aliases next to canonical environment IDs.
        #[arg(long)]
        aliases: bool,
        /// Print each environment's parameter schema as optimiser-DSL lines.
        #[arg(long = "params")]
        params: bool,
    },
    /// Run the Gymnasium environment checker for a native or (with the `python` feature)
    /// Python-hosted environment.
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
        /// `gymnasium params <id>`.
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
        /// `gymnasium params <id>`.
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
        /// `gymnasium params <id>`.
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
        /// View the CubeCL-resident twin of the environment instead of the host one.
        ///
        /// Requires `cubecl-wgpu` or `cubecl-cpu`; `--runtime` selects the backend. Each tile is
        /// one resident lane: Flappy's pixel frame, or a scene for the other environments.
        #[arg(long)]
        resident: bool,
        /// Render native environments as vector scenes or RGB frames.
        ///
        /// When unset, host views show scenes and resident Flappy shows its pixel frame. A headless
        /// host view without `--render`, `--pixels` or `--color` prints the environments' text
        /// preview; any of them renders picture tiles. Headless resident views always render
        /// pictures.
        #[arg(long, value_enum)]
        render: Option<ViewRender>,
        /// Pixel encoding for RGB frames and rasterized scenes; auto when unset.
        #[arg(long, value_enum)]
        pixels: Option<ViewPixels>,
        /// Terminal color representation for rendered views; auto when unset.
        #[arg(long, value_enum)]
        color: Option<ViewColor>,
        /// Resident execution runtime; auto prefers WGPU when compiled, else CPU.
        #[arg(long, value_enum, default_value_t = ViewRuntime::Auto)]
        runtime: ViewRuntime,
        /// Environment parameter override, repeatable: `--param NAME=VALUE`.
        ///
        /// Applied before the environment is constructed, which is the only point at which a
        /// `Static` field is writable. Names may be canonical or declared aliases; see
        /// `gymnasium params <id>`.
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
#[allow(clippy::struct_field_names)]
pub(crate) struct WatchLimitArgs {
    /// Maximum physical bytes in one JSONL row, including a trailing newline.
    #[arg(
        long = "max-record-bytes",
        visible_alias = "max-row-bytes",
        alias = "max-line-bytes",
        default_value_t = DEFAULT_WATCH_RECORD_BYTES
    )]
    pub(crate) max_record_bytes: usize,
    /// Maximum physical bytes consumed from a watch input.
    #[arg(long, default_value_t = DEFAULT_WATCH_TOTAL_BYTES)]
    pub(crate) max_total_bytes: u64,
    /// Maximum number of nonblank JSONL records indexed or plotted.
    #[arg(
        long,
        visible_alias = "max-indexed-records",
        default_value_t = DEFAULT_WATCH_RECORDS
    )]
    pub(crate) max_records: usize,
    /// Maximum number of trajectory episodes indexed.
    #[arg(
        long,
        visible_alias = "max-indexed-episodes",
        default_value_t = DEFAULT_WATCH_EPISODES
    )]
    pub(crate) max_episodes: usize,
    /// Maximum number of Arrow record batches accepted by watch.
    #[arg(long, default_value_t = DEFAULT_WATCH_BATCHES)]
    pub(crate) max_batches: usize,
    /// Maximum number of Arrow rows accepted by watch.
    #[arg(
        long,
        visible_alias = "max-indexed-rows",
        default_value_t = DEFAULT_WATCH_ROWS
    )]
    pub(crate) max_rows: usize,
    /// Maximum transitions materialized in one trajectory episode.
    #[arg(long, default_value_t = DEFAULT_WATCH_TRANSITIONS)]
    pub(crate) max_transitions_per_episode: usize,
    /// Maximum JSON nesting depth in one input record.
    #[arg(long, default_value_t = DEFAULT_WATCH_JSON_DEPTH)]
    pub(crate) max_json_depth: usize,
    /// Maximum aggregate JSON array elements and object members per record.
    #[arg(long, default_value_t = DEFAULT_WATCH_JSON_ELEMENTS)]
    pub(crate) max_json_elements: usize,
    /// Maximum tensor values in one trajectory tensor.
    #[arg(long, default_value_t = DEFAULT_WATCH_TENSOR_ELEMENTS)]
    pub(crate) max_tensor_elements: usize,
    /// Maximum decoded UTF-8 bytes in one JSON string.
    #[arg(long, default_value_t = DEFAULT_WATCH_STRING_BYTES)]
    pub(crate) max_string_bytes: usize,
    /// Maximum physical bytes admitted for one trajectory row and deterministic logical JSON bytes retained for one decoded episode. Temporary deserialization staging is bounded by the row limit; this is not a process-memory limit.
    #[arg(
        long,
        visible_alias = "max-active-bytes",
        default_value_t = DEFAULT_WATCH_CACHE_BYTES
    )]
    pub(crate) max_cache_bytes: usize,
    /// Maximum indexed trajectory frames (reset plus transitions).
    #[arg(
        long,
        visible_alias = "max-frames",
        default_value_t = DEFAULT_WATCH_INDEXED_FRAMES
    )]
    pub(crate) max_indexed_frames: usize,
    /// Maximum distinct metric series.
    #[arg(long, default_value_t = DEFAULT_WATCH_METRIC_SERIES)]
    pub(crate) max_series: usize,
    /// Maximum metric values in one row's `values` object.
    #[arg(long, default_value_t = DEFAULT_WATCH_METRIC_VALUES)]
    pub(crate) max_values_per_row: usize,
    /// Maximum accepted points in one metric series.
    #[arg(
        long,
        visible_alias = "max-series-points",
        default_value_t = DEFAULT_WATCH_METRIC_POINTS_PER_SERIES
    )]
    pub(crate) max_points_per_series: usize,
    /// Maximum accepted metric points across all series.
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
