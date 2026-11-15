use std::time::Duration;

/// Environment execution shape controlled by a terminal app.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunnerMode {
    /// Independently owned scalar environment tiles may be added and removed.
    Scalar,
    /// One vector environment has a fixed worker count for its lifetime.
    Vector,
}

impl RunnerMode {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Vector => "vector",
        }
    }
}

/// Backend-independent runner action.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunnerAction {
    /// Stops the runner and restores its terminal session.
    Quit,
    /// Pauses or resumes environment stepping.
    TogglePause,
    /// Advances one environment step while paused.
    StepOnce,
    /// Moves focus to the next tile.
    FocusNext,
    /// Moves focus to the previous tile.
    FocusPrevious,
    /// Moves focus to the first tile.
    FocusFirst,
    /// Moves focus to the last tile.
    FocusLast,
    /// Toggles the focused tile between normal and zoomed views.
    ToggleZoom,
    /// Requests one additional scalar environment tile.
    IncreaseCount,
    /// Requests removal of one scalar environment tile.
    DecreaseCount,
    /// Increases the environment stepping speed.
    Faster,
    /// Decreases the environment stepping speed.
    Slower,
    /// Toggles the runner help overlay.
    ToggleHelp,
    /// Redraws after the terminal dimensions change.
    Resize,
}

/// Side effect requested by a pure [`RunnerState`] transition.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ActionEffect {
    pub(super) command: AppCommand,
    pub(super) redraw: bool,
    pub(super) reschedule: bool,
}

impl ActionEffect {
    /// Reports whether the transition requires a terminal redraw.
    #[must_use]
    pub const fn should_redraw(self) -> bool {
        self.redraw
    }

    /// Reports whether the stepping timer must be recalculated.
    #[must_use]
    pub const fn should_reschedule(self) -> bool {
        self.reschedule
    }

    /// Reports whether the transition requests runner shutdown.
    #[must_use]
    pub const fn should_quit(self) -> bool {
        matches!(self.command, AppCommand::Quit)
    }

    /// Reports whether the transition requests one environment step.
    #[must_use]
    pub const fn should_step(self) -> bool {
        matches!(self.command, AppCommand::Step)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum AppCommand {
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
    pub(super) paused: bool,
    pub(super) focus: usize,
    pub(super) zoomed: bool,
    pub(super) speed_index: usize,
    pub(super) help_visible: bool,
    pub(super) diagnostic: Option<String>,
}

impl RunnerState {
    pub(super) const SPEEDS: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];
    pub(super) const DEFAULT_SPEED_INDEX: usize = 2;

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

    /// Reports whether automatic environment stepping is paused.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Returns the index of the focused tile.
    #[must_use]
    pub const fn focus(&self) -> usize {
        self.focus
    }

    /// Reports whether the focused tile is zoomed.
    #[must_use]
    pub const fn is_zoomed(&self) -> bool {
        self.zoomed
    }

    /// Reports whether the help overlay is visible.
    #[must_use]
    pub const fn is_help_visible(&self) -> bool {
        self.help_visible
    }

    /// Returns the current diagnostic shown in the runner footer.
    #[must_use]
    pub fn status(&self) -> Option<&str> {
        self.diagnostic.as_deref()
    }

    /// Returns the multiplier applied to the base stepping interval.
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
