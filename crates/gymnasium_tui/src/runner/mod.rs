//! Terminal-runner state, deterministic event engine, and staged adapters.
//!
//! This module keeps the backend-independent runner interface: the pure state
//! machine ([`RunnerMode`], [`RunnerAction`], [`ActionEffect`], [`RunnerState`]),
//! the [`TerminalApp`] callback contract, per-session tuning ([`RunnerConfig`]),
//! and the cleanup-preserving [`RunnerError`]. The staged terminal work behind
//! the public entry points lives in private per-invariant submodules whose
//! public functions are re-exported below, so every pre-split `runner::` path
//! still resolves here unchanged.
//!
//! # Private seam map
//!
//! The runner's cross-cutting concerns each have ONE private owner; consumers
//! reach them only through this module's re-exported functions and the public
//! types above (no submodule path is public):
//!
//! - `input` — the default keymap (key/event → [`RunnerAction`]) and the
//!   action-application policy: at most one application callback per action.
//! - `render` — frame composition: the shared footer/help overlay wrapped
//!   around the app's own rendering, and the loop's one terminal-draw door.
//! - `session` — the terminal session/restore state machine: raw-mode,
//!   alternate-screen, and cursor arming with at-most-once restore per stage,
//!   the process-wide active-session registry behind the chained panic hook,
//!   stdin/stdout/stderr TTY-contract validation, and staged failure
//!   injection.
//! - `drive` — the deterministic event/draw loop (bounded input drain,
//!   service, deadline pacing) plus the run entries and finishers that order
//!   setup → loop → restore → app close so the primary error always outranks
//!   cleanup errors.
//! - `dashboard` (`envs`) — the CartPole telemetry dashboard, the reference
//!   [`TerminalApp`] behind the `dashboard` example and its PTY test: a
//!   producer thread with panic containment, a bounded stop-and-join policy,
//!   and environment-close verification, feeding latest-wins slots and lossy
//!   telemetry that the app drains within a fixed budget.
//! - `test_support` (`cfg(test)`) — shared deterministic doubles (manual
//!   clock, scripted events, fake apps and terminal ops) for the submodules'
//!   unit tests.

#[cfg(feature = "envs")]
mod dashboard;
mod drive;
mod input;
mod render;
mod session;
#[cfg(test)]
mod test_support;

#[cfg(feature = "envs")]
pub use dashboard::{DashboardApp, DashboardError};
pub use drive::{run_stderr, run_stdout};
pub use input::{action_for_event, action_for_key, apply_action};
pub use render::render_app;
pub use session::{validate_stderr_terminal, validate_stdout_terminal};

use std::{
    fmt::{self, Display},
    time::Duration,
};

use ratatui::{buffer::Buffer, layout::Rect};

#[cfg(feature = "graphics")]
use crate::GraphicsContext;

/// Environment execution shape controlled by a terminal app.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunnerMode {
    /// Independently owned scalar environment tiles may be added and removed.
    Scalar,
    /// One vector environment has a fixed worker count for its lifetime.
    Vector,
}

impl RunnerMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Vector => "vector",
        }
    }
}

/// Backend-independent runner action.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunnerAction {
    Quit,
    TogglePause,
    StepOnce,
    FocusNext,
    FocusPrevious,
    FocusFirst,
    FocusLast,
    ToggleZoom,
    IncreaseCount,
    DecreaseCount,
    Faster,
    Slower,
    ToggleHelp,
    Resize,
}

/// Side effect requested by a pure [`RunnerState`] transition.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ActionEffect {
    command: AppCommand,
    redraw: bool,
    reschedule: bool,
}

impl ActionEffect {
    #[must_use]
    pub const fn should_redraw(self) -> bool {
        self.redraw
    }

    #[must_use]
    pub const fn should_reschedule(self) -> bool {
        self.reschedule
    }

    #[must_use]
    pub const fn should_quit(self) -> bool {
        matches!(self.command, AppCommand::Quit)
    }

    #[must_use]
    pub const fn should_step(self) -> bool {
        matches!(self.command, AppCommand::Step)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum AppCommand {
    #[default]
    None,
    Quit,
    Step,
    AddTile,
    RemoveTile,
}

/// Pure runner UI state shared by real and test backends.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RunnerState {
    paused: bool,
    focus: usize,
    zoomed: bool,
    speed_index: usize,
    help_visible: bool,
    diagnostic: Option<String>,
}

impl RunnerState {
    const SPEEDS: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];
    const DEFAULT_SPEED_INDEX: usize = 2;

    /// Creates state for an already validated tile count and focus.
    #[must_use]
    pub fn new(tile_count: usize, focus: usize) -> Self {
        Self {
            paused: false,
            focus: if tile_count == 0 {
                0
            } else {
                focus.min(tile_count - 1)
            },
            zoomed: false,
            speed_index: Self::DEFAULT_SPEED_INDEX,
            help_visible: false,
            diagnostic: None,
        }
    }

    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    #[must_use]
    pub const fn focus(&self) -> usize {
        self.focus
    }

    #[must_use]
    pub const fn is_zoomed(&self) -> bool {
        self.zoomed
    }

    #[must_use]
    pub const fn is_help_visible(&self) -> bool {
        self.help_visible
    }

    #[must_use]
    pub fn status(&self) -> Option<&str> {
        self.diagnostic.as_deref()
    }

    #[must_use]
    pub fn speed_multiplier(&self) -> f64 {
        Self::SPEEDS[self.speed_index]
    }

    /// Scales a base interval without panicking on zero or extreme durations.
    #[must_use]
    pub fn scaled_interval(&self, base: Duration) -> Duration {
        if base.is_zero() {
            return Duration::ZERO;
        }
        let seconds = base.as_secs_f64() / self.speed_multiplier();
        if !seconds.is_finite() {
            return Duration::MAX;
        }
        Duration::try_from_secs_f64(seconds)
            .unwrap_or(Duration::MAX)
            .max(Duration::from_nanos(1))
    }

    /// Reconciles focus after the app changed its scalar tile count.
    pub fn sync_tile_count(&mut self, tile_count: usize) {
        if tile_count == 0 {
            self.focus = 0;
            self.zoomed = false;
        } else {
            self.focus = self.focus.min(tile_count - 1);
        }
    }

    /// Sets an application diagnostic appended to the invariant footer state.
    pub fn set_status(&mut self, status: impl Into<String>) {
        self.diagnostic = Some(status.into());
    }

    /// Applies a backend-independent action.
    #[must_use]
    pub fn apply(
        &mut self,
        action: RunnerAction,
        mode: RunnerMode,
        tile_count: usize,
    ) -> ActionEffect {
        let mut effect = ActionEffect {
            redraw: true,
            ..ActionEffect::default()
        };
        // A diagnostic answers the key that raised it; the next key supersedes
        // it, so a footer warning never outlives its cause. A resize only
        // redraws the same state, so it keeps the warning on screen.
        if action != RunnerAction::Resize {
            self.diagnostic = None;
        }
        match action {
            RunnerAction::Quit => effect.command = AppCommand::Quit,
            RunnerAction::TogglePause => {
                self.paused = !self.paused;
                effect.reschedule = true;
            }
            RunnerAction::StepOnce => {
                if self.paused {
                    effect.command = AppCommand::Step;
                } else {
                    self.diagnostic = Some("pause before single-stepping".to_string());
                }
            }
            RunnerAction::FocusNext => {
                if tile_count != 0 {
                    self.focus = (self.focus + 1) % tile_count;
                }
            }
            RunnerAction::FocusPrevious => {
                if tile_count != 0 {
                    self.focus = if self.focus == 0 {
                        tile_count - 1
                    } else {
                        self.focus - 1
                    };
                }
            }
            RunnerAction::FocusFirst => self.focus = 0,
            RunnerAction::FocusLast => self.focus = tile_count.saturating_sub(1),
            RunnerAction::ToggleZoom => {
                if tile_count != 0 {
                    self.zoomed = !self.zoomed;
                }
            }
            RunnerAction::IncreaseCount => match mode {
                RunnerMode::Scalar => effect.command = AppCommand::AddTile,
                RunnerMode::Vector => {
                    self.diagnostic = Some(format!(
                        "vector width is fixed at {tile_count} for this session"
                    ));
                }
            },
            RunnerAction::DecreaseCount => match mode {
                RunnerMode::Scalar if tile_count > 1 => effect.command = AppCommand::RemoveTile,
                RunnerMode::Scalar => {
                    self.diagnostic = Some("at least one scalar tile is required".to_string());
                }
                RunnerMode::Vector => {
                    self.diagnostic = Some(format!(
                        "vector width is fixed at {tile_count} for this session"
                    ));
                }
            },
            RunnerAction::Faster => {
                let next_speed_index = self
                    .speed_index
                    .saturating_add(1)
                    .min(Self::SPEEDS.len() - 1);
                effect.reschedule = next_speed_index != self.speed_index;
                self.speed_index = next_speed_index;
            }
            RunnerAction::Slower => {
                let next_speed_index = self.speed_index.saturating_sub(1);
                effect.reschedule = next_speed_index != self.speed_index;
                self.speed_index = next_speed_index;
            }
            RunnerAction::ToggleHelp => self.help_visible = !self.help_visible,
            RunnerAction::Resize => {}
        }
        effect
    }
}

/// Application callbacks driven by the terminal runner.
///
/// Rendering receives Ratatui's backend-independent buffer, so the same path
/// works with a real Crossterm terminal and `TestBackend`.
pub trait TerminalApp {
    type Error: Display;

    fn mode(&self) -> RunnerMode;
    fn tile_count(&self) -> usize;
    fn step_interval(&self) -> Duration;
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
    pub focus: usize,
    pub max_poll: Duration,
    pub max_immediate_events: usize,
}

impl RunnerConfig {
    fn normalized(self) -> Self {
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
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RunnerError {
    primary: String,
    cleanup: Vec<String>,
}

impl RunnerError {
    fn primary(error: impl Into<String>) -> Self {
        Self {
            primary: error.into(),
            cleanup: Vec::new(),
        }
    }

    #[must_use]
    pub fn primary_message(&self) -> &str {
        &self.primary
    }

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

impl std::error::Error for RunnerError {}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Instant};

    use super::{
        test_support::{FakeTerminalOps, RestoreAwareApp},
        *,
    };
    use crate::Pacer;

    #[test]
    fn terminal_app_default_service_is_a_source_compatible_noop() {
        let ops = Arc::new(FakeTerminalOps::default());
        let mut app = RestoreAwareApp::new(ops);

        assert!(!app.service().unwrap());
    }

    #[test]
    fn a_footer_diagnostic_clears_on_the_next_action() {
        let mut state = RunnerState::new(1, 0);
        let _ = state.apply(RunnerAction::StepOnce, RunnerMode::Scalar, 1);
        assert_eq!(state.status(), Some("pause before single-stepping"));

        let _ = state.apply(RunnerAction::Resize, RunnerMode::Scalar, 1);
        assert_eq!(state.status(), Some("pause before single-stepping"));
        let _ = state.apply(RunnerAction::TogglePause, RunnerMode::Scalar, 1);
        assert_eq!(state.status(), None);
        let effect = state.apply(RunnerAction::StepOnce, RunnerMode::Scalar, 1);
        assert!(effect.should_step());
        assert_eq!(state.status(), None);
    }

    #[test]
    fn scaled_zero_and_max_intervals_disable_pacing_without_panicking() {
        let base = Instant::now();
        let mut state = RunnerState::new(1, 0);
        assert_eq!(state.scaled_interval(Duration::ZERO), Duration::ZERO);
        let zero = Pacer::with_start(Some(state.scaled_interval(Duration::ZERO)), base);
        assert_eq!(zero.interval(), None);

        let _ = state.apply(RunnerAction::Slower, RunnerMode::Scalar, 1);
        assert_eq!(state.scaled_interval(Duration::MAX), Duration::MAX);
        let maximum = Pacer::with_start(Some(state.scaled_interval(Duration::MAX)), base);
        assert_eq!(maximum.interval(), None);
    }

    #[test]
    fn scaled_nonzero_intervals_never_round_down_to_disabled_pacing() {
        let base = Instant::now();
        let mut state = RunnerState::new(1, 0);
        for _ in 0..2 {
            let _ = state.apply(RunnerAction::Slower, RunnerMode::Scalar, 1);
        }

        for expected in [4, 2, 1, 1, 1].map(Duration::from_nanos) {
            let scaled = state.scaled_interval(Duration::from_nanos(1));
            assert_eq!(scaled, expected);
            assert_eq!(
                Pacer::with_start(Some(scaled), base).interval(),
                Some(expected)
            );
            let _ = state.apply(RunnerAction::Faster, RunnerMode::Scalar, 1);
        }
    }
}
