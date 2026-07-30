//! Ratatui widgets and terminal runners for `gymnasium_rs`.

pub mod chart;
pub mod episodes;
pub mod event;
pub mod frame;
#[cfg(feature = "graphics")]
mod graphics;
pub mod grid;
pub mod headless;
pub mod pacing;
pub mod progress;
#[cfg(feature = "runner")]
pub mod runner;
pub mod scene;
pub mod series;
pub mod tile;

/// Backend-independent Ratatui primitives used by terminal-runner app
/// implementations.
///
/// This intentional re-export lets downstream renderers implement the runner
/// contract without depending directly on Ratatui or relying on transitive
/// dependencies.
pub mod rendering {
    pub use ratatui_core::{buffer::Buffer, layout::Rect, widgets::Widget};
}

pub use chart::{TrendChart, TrendThreshold};
pub use episodes::{
    EpisodeLog, EpisodeLogError, EpisodeSummary, SparklineAppendOutcome, SparklineStrip,
    SparklineStripError,
};
pub use event::{
    viewer_channel, DrainReport, DrainState, EpisodeOutcome, FrameSlot, ProgressSlot,
    ProgressSnapshot, ProgressWindow, PublishOutcome, ViewerChannelError, ViewerEvent,
    ViewerReceiver, ViewerSink,
};
pub use frame::{FrameWidget, FrameWidgetError};
#[cfg(feature = "graphics")]
pub use graphics::{GraphicsContext, GraphicsError, GraphicsFrameState};
pub use grid::EnvGrid;
pub use headless::{buffer_to_string, render_env_grid, render_text_grid, HeadlessTextTile};
pub use pacing::Pacer;
pub use progress::{ProgressMode, ProgressPane, ProgressState, ProgressWarning};
#[cfg(feature = "runner")]
pub use runner::{
    action_for_event, action_for_key, apply_action, render_app, run_stderr, run_stdout,
    ActionEffect, RunnerAction, RunnerConfig, RunnerError, RunnerMode, RunnerState, TerminalApp,
};
pub use scene::{ColorMode, SceneMarker, SceneOptions, SceneWidget};
pub use series::{
    PushOutcome, ScalarPoint, ScalarSeries, ScalarSeriesError, SeriesKey, DEFAULT_HISTORY_CAPACITY,
    DEFAULT_RECENT_CAPACITY,
};
pub use tile::{EnvTile, TileContent, TileStatus};

/// Common imports for applications using terminal environment rendering.
pub mod prelude {
    pub use crate::{
        render_env_grid, ColorMode, EnvGrid, EnvTile, FrameWidget, FrameWidgetError, Pacer,
        SceneMarker, SceneOptions, SceneWidget, TileContent, TileStatus,
    };
    #[cfg(feature = "runner")]
    pub use crate::{
        run_stderr, run_stdout, RunnerConfig, RunnerError, RunnerMode, RunnerState, TerminalApp,
    };
    #[cfg(feature = "graphics")]
    pub use crate::{GraphicsContext, GraphicsError, GraphicsFrameState};
}
