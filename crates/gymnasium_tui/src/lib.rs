//! Ratatui widgets and terminal runners for `gymnasium_rs`.

pub mod chart;
pub mod episodes;
pub mod event;
pub mod frame;
#[cfg(feature = "graphics")]
mod graphics;
pub mod grid;
pub mod headless;
pub mod image;
pub mod live;
pub mod pacing;
pub mod progress;
pub mod rendering;
#[cfg(feature = "runner")]
pub mod runner;
pub mod scene;
pub mod series;
pub mod text;
pub mod tile;

pub use chart::{TrendChart, TrendThreshold};
pub use episodes::{
    EpisodeLog, EpisodeLogError, EpisodeSummary, SparklineAppendOutcome, SparklineStrip,
    SparklineStripError,
};
pub use event::{
    DrainReport, DrainState, EpisodeOutcome, FrameSlot, ProgressSlot, ProgressSnapshot,
    ProgressWindow, PublishOutcome, ViewerChannelError, ViewerEvent, ViewerReceiver, ViewerSink,
    viewer_channel,
};
pub use frame::{FrameWidget, FrameWidgetError};
#[cfg(feature = "graphics")]
pub use graphics::{GraphicsContext, GraphicsError, GraphicsFrameState};
pub use grid::EnvGrid;
pub use headless::{HeadlessTextTile, buffer_to_string, render_env_grid, render_text_grid};
pub use image::{Gray8Image, ImageView, ImageViewError, ImageWidget, PixelMode};
pub use live::{EpisodeProgress, TileVisual, TileVisualError};
pub use pacing::Pacer;
pub use progress::{ProgressMode, ProgressPane, ProgressState, ProgressWarning};
#[cfg(feature = "runner")]
pub use runner::{
    ActionEffect, RunnerAction, RunnerConfig, RunnerError, RunnerMode, RunnerState, TerminalApp,
    action_for_event, action_for_key, apply_action, render_app, run_stderr, run_stdout,
};
pub use scene::{ColorMode, SceneMarker, SceneOptions, SceneWidget};
pub use series::{
    DEFAULT_HISTORY_CAPACITY, DEFAULT_RECENT_CAPACITY, PushOutcome, ScalarPoint, ScalarSeries,
    ScalarSeriesError, SeriesKey,
};
pub use tile::{EnvTile, TileContent, TileStatus};

/// Common imports for applications using terminal environment rendering.
pub mod prelude {
    pub use crate::{
        ColorMode, EnvGrid, EnvTile, FrameWidget, FrameWidgetError, Gray8Image, ImageView,
        ImageViewError, ImageWidget, Pacer, PixelMode, SceneMarker, SceneOptions, SceneWidget,
        TileContent, TileStatus, render_env_grid,
    };
    #[cfg(feature = "graphics")]
    pub use crate::{GraphicsContext, GraphicsError, GraphicsFrameState};
    #[cfg(feature = "runner")]
    pub use crate::{
        RunnerConfig, RunnerError, RunnerMode, RunnerState, TerminalApp, run_stderr, run_stdout,
    };
}
