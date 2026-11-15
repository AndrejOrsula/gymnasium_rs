use std::error;
use std::fmt::{self, Display};
use std::time::Duration;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;

use super::{RunnerAction, RunnerMode, RunnerState};

#[cfg(feature = "graphics")]
use crate::GraphicsContext;

/// Application callbacks driven by the terminal runner.
///
/// Rendering receives Ratatui's backend-independent buffer, so the same path
/// works with a real Crossterm terminal and `TestBackend`.
pub trait TerminalApp {
    /// Error returned by application callbacks when the runner must stop.
    type Error: Display;

    /// Returns the session's scalar or vector interaction mode.
    fn mode(&self) -> RunnerMode;
    /// Returns the number of scalar tiles currently managed by the app.
    fn tile_count(&self) -> usize;
    /// Returns the interval between paced application steps.
    fn step_interval(&self) -> Duration;
    /// Draws the current application state into the supplied buffer area.
    fn render(&self, state: &RunnerState, area: Rect, buf: &mut Buffer);
    /// Services app-owned background work and returns whether to redraw.
    ///
    /// # Errors
    ///
    /// Implementations return their own error to abort the session. The runner
    /// stops the loop, restores the terminal, calls [`Self::close`], and
    /// reports a [`RunnerError`] whose primary message is
    /// `application service: {error}`. The default never fails.
    fn service(&mut self) -> Result<bool, Self::Error> {
        Ok(false)
    }
    /// Observes an action that does not request a step, tile-count mutation, or
    /// quit. The runner invokes at most one application callback per action.
    ///
    /// # Errors
    ///
    /// Implementations return their own error to abort the session; the
    /// runner reports it as the [`RunnerError`] primary message
    /// `application action: {error}` after restoring the terminal and calling
    /// [`Self::close`]. The default never fails.
    fn on_action(
        &mut self,
        _action: RunnerAction,
        _state: &RunnerState,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
    /// Reports whether this application wants stdout protocol negotiation.
    #[cfg(feature = "graphics")]
    fn wants_graphics(&self) -> bool {
        false
    }
    /// Installs or removes stdout-session graphics state.
    ///
    /// The default ignores the optional context and keeps rendering through
    /// portable widgets. Implementations that display protocol images may use
    /// the context to create one crate-owned state per frame tile.
    ///
    /// # Errors
    ///
    /// Implementations return their own error to reject the configuration.
    /// During setup the runner aborts the session with the [`RunnerError`]
    /// primary message `application graphics setup: {error}` (or
    /// `application graphics fallback: {error}` after protocol detection
    /// failed). The teardown call with `None` reports
    /// `application graphics cleanup: {error}`, joined to any loop error with
    /// `"; "` in the primary message. The default never fails.
    #[cfg(feature = "graphics")]
    fn configure_graphics(&mut self, context: Option<GraphicsContext>) -> Result<(), Self::Error> {
        let _ = context;
        Ok(())
    }
    /// Advances the application by one step, either on the pacing deadline or
    /// for a single-step request while paused.
    ///
    /// # Errors
    ///
    /// Implementations return their own error to abort the session. The runner
    /// restores the terminal, calls [`Self::close`], and reports a
    /// [`RunnerError`] whose primary message is `application step: {error}`
    /// for a paced step or `application action: {error}` for a single step.
    fn step(&mut self) -> Result<(), Self::Error>;
    /// Adds one scalar tile in response to [`RunnerAction::IncreaseCount`].
    ///
    /// # Errors
    ///
    /// Implementations return their own error to abort the session; the
    /// runner reports it as the [`RunnerError`] primary message
    /// `application action: {error}` after restoring the terminal and calling
    /// [`Self::close`].
    fn add_tile(&mut self) -> Result<(), Self::Error>;
    /// Removes one scalar tile in response to [`RunnerAction::DecreaseCount`];
    /// the runner never requests it when only one tile remains.
    ///
    /// # Errors
    ///
    /// Implementations return their own error to abort the session; the
    /// runner reports it as the [`RunnerError`] primary message
    /// `application action: {error}` after restoring the terminal and calling
    /// [`Self::close`].
    fn remove_tile(&mut self) -> Result<(), Self::Error>;
    /// Releases application resources once the terminal has been restored.
    ///
    /// The runner calls it exactly once per run entry, including when
    /// validation or session setup failed before the loop started. If the
    /// session panicked, it is still called before the original panic resumes,
    /// and its result is discarded.
    ///
    /// # Errors
    ///
    /// Implementations return their own error to report a failed cleanup. The
    /// runner never lets it replace an earlier failure: it is appended to
    /// [`RunnerError::cleanup_errors`] as `application close: {error}`, and if
    /// nothing else failed the primary message is `terminal cleanup failed`.
    fn close(&mut self) -> Result<(), Self::Error>;
}

/// Runtime tuning for one terminal session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RunnerConfig {
    /// Tile focused when the terminal session starts.
    pub focus: usize,
    /// Maximum time to wait for input before servicing the application.
    pub max_poll: Duration,
    /// Maximum queued input events processed in one loop iteration.
    pub max_immediate_events: usize,
}

impl RunnerConfig {
    #[must_use]
    pub(super) fn normalized(self) -> Self {
        Self {
            focus: self.focus,
            max_poll: if self.max_poll.is_zero() {
                Duration::from_millis(1)
            } else {
                self.max_poll
            },
            max_immediate_events: self.max_immediate_events.max(1),
        }
    }
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            focus: 0,
            max_poll: Duration::from_millis(100),
            max_immediate_events: 64,
        }
    }
}

/// Terminal-runner failure preserving primary and every cleanup error.
#[must_use]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RunnerError {
    pub(super) primary: String,
    pub(super) cleanup: Vec<String>,
}

impl RunnerError {
    pub(super) fn primary(error: String) -> Self {
        Self {
            primary: error,
            cleanup: Vec::new(),
        }
    }

    /// Returns the main session failure message.
    #[must_use]
    pub fn primary_message(&self) -> &str {
        &self.primary
    }

    /// Returns failures encountered while restoring or closing the session.
    #[must_use]
    pub fn cleanup_errors(&self) -> &[String] {
        &self.cleanup
    }
}

impl Display for RunnerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.primary)?;
        if !self.cleanup.is_empty() {
            write!(formatter, "; cleanup errors: {}", self.cleanup.join(" | "))?;
        }
        Ok(())
    }
}

impl error::Error for RunnerError {}
