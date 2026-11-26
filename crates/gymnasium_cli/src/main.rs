//! CLI tool for the Rust implementation of Gymnasium.

use std::process::ExitCode;

/// `print!` for the stdout protocol; see [`formatting::write_stdout`].
#[allow(unused_macros, reason = "used only by optional CLI features")]
macro_rules! out {
    ($($arg:tt)*) => {
        $crate::formatting::write_stdout(format_args!($($arg)*))
    };
}

/// `println!` for the stdout protocol; see [`formatting::write_stdout`].
#[allow(unused_macros, reason = "used only by optional CLI features")]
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
mod dispatch;
mod formatting;
#[cfg(feature = "envs")]
mod native_env;
use args::{
    Args, Command, DEFAULT_RECORD_CHUNK_EPISODES, DEFAULT_RECORD_MAX_ACTIVE_EPISODE_BYTES,
    DEFAULT_RECORD_MAX_ACTIVE_EPISODE_TRANSITIONS, DatasetCommand, ParamArgs, PictureArgs,
    ViewColor, ViewPixels, ViewRender, ViewRuntime, WatchFormat, WatchLimitArgs,
};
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

#[cfg(feature = "ratatui")]
use dispatch::run_terminal_app;
use dispatch::{CliError, CliResult, ViewRequest, WatchRequest};

fn main() -> ExitCode {
    dispatch::main()
}
