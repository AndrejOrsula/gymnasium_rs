//! Terminal-runner state, deterministic event engine, and staged adapters.

use std::{
    fmt::{self, Display},
    io::{self, BufWriter, IsTerminal, Write},
    panic::{self, AssertUnwindSafe},
    sync::{
        atomic::{AtomicU8, Ordering},
        Arc, Mutex, MutexGuard, OnceLock,
    },
    thread::{self, ThreadId},
    time::{Duration, Instant},
};

use ratatui::{
    backend::{Backend, CrosstermBackend},
    buffer::Buffer,
    crossterm::{
        cursor::{Hide, Show},
        event::{self, Event, KeyCode, KeyEvent, KeyEventKind},
        terminal::{
            disable_raw_mode, enable_raw_mode, is_raw_mode_enabled, EnterAlternateScreen,
            LeaveAlternateScreen,
        },
        ExecutableCommand,
    },
    layout::Rect,
    style::{Color, Style},
    widgets::{Block, Borders, Clear, Paragraph, Widget},
    Terminal,
};
#[cfg(feature = "graphics")]
use ratatui_image::picker::Picker;

use crate::Pacer;
#[cfg(feature = "graphics")]
use crate::{graphics::GraphicsSession, GraphicsContext};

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
    NextPanel,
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
    panel: usize,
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
            panel: 0,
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
    pub const fn panel(&self) -> usize {
        self.panel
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
                        "vector width fixed at {tile_count}; restart with --count to change it"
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
                        "vector width fixed at {tile_count}; restart with --count to change it"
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
            RunnerAction::NextPanel => self.panel = self.panel.saturating_add(1),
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
    fn service(&mut self) -> Result<bool, Self::Error> {
        Ok(false)
    }
    /// Observes an action that does not request a step, tile-count mutation, or
    /// quit. The runner invokes at most one application callback per action.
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
    #[cfg(feature = "graphics")]
    fn configure_graphics(&mut self, context: Option<GraphicsContext>) -> Result<(), Self::Error> {
        let _ = context;
        Ok(())
    }
    fn step(&mut self) -> Result<(), Self::Error>;
    fn add_tile(&mut self) -> Result<(), Self::Error>;
    fn remove_tile(&mut self) -> Result<(), Self::Error>;
    fn close(&mut self) -> Result<(), Self::Error>;
}

/// Applies an action and executes only the bounded app callback it requests.
pub fn apply_action<A: TerminalApp>(
    app: &mut A,
    state: &mut RunnerState,
    action: RunnerAction,
) -> Result<ActionEffect, A::Error> {
    let effect = state.apply(action, app.mode(), app.tile_count());
    match effect.command {
        AppCommand::Step => app.step()?,
        AppCommand::AddTile => app.add_tile()?,
        AppCommand::RemoveTile => app.remove_tile()?,
        AppCommand::None => app.on_action(action, state)?,
        AppCommand::Quit => {}
    }
    state.sync_tile_count(app.tile_count());
    Ok(effect)
}

/// Maps a pressed key to the default runner keymap.
#[must_use]
pub fn action_for_key(key: KeyEvent) -> Option<RunnerAction> {
    if key.kind != KeyEventKind::Press {
        return None;
    }
    match key.code {
        KeyCode::Esc | KeyCode::Char('q') => Some(RunnerAction::Quit),
        KeyCode::Char(' ') => Some(RunnerAction::TogglePause),
        KeyCode::Char('.') => Some(RunnerAction::StepOnce),
        KeyCode::Right | KeyCode::Down | KeyCode::Tab | KeyCode::Char('j' | 'l' | 'n') => {
            Some(RunnerAction::FocusNext)
        }
        KeyCode::Left | KeyCode::Up | KeyCode::BackTab | KeyCode::Char('h' | 'k' | 'p') => {
            Some(RunnerAction::FocusPrevious)
        }
        KeyCode::Home => Some(RunnerAction::FocusFirst),
        KeyCode::End => Some(RunnerAction::FocusLast),
        KeyCode::Enter => Some(RunnerAction::ToggleZoom),
        KeyCode::Char('+' | '=') => Some(RunnerAction::IncreaseCount),
        KeyCode::Char('-') => Some(RunnerAction::DecreaseCount),
        KeyCode::Char('[') => Some(RunnerAction::Slower),
        KeyCode::Char(']') => Some(RunnerAction::Faster),
        KeyCode::Char('?') => Some(RunnerAction::ToggleHelp),
        KeyCode::Char('m') => Some(RunnerAction::NextPanel),
        _ => None,
    }
}

/// Maps a Crossterm event to a runner action. Resize never implies a step.
#[must_use]
pub fn action_for_event(event: Event) -> Option<RunnerAction> {
    match event {
        Event::Key(key) => action_for_key(key),
        Event::Resize(_, _) => Some(RunnerAction::Resize),
        Event::FocusGained | Event::FocusLost | Event::Mouse(_) | Event::Paste(_) => None,
    }
}

/// Renders an app plus the shared footer/help overlay into a pure buffer.
pub fn render_app<A: TerminalApp>(app: &A, state: &RunnerState, area: Rect, buf: &mut Buffer) {
    let area = area.intersection(*buf.area());
    if area.is_empty() {
        return;
    }
    Clear.render(area, buf);
    let content_height = area.height.saturating_sub(1);
    let content = Rect::new(area.x, area.y, area.width, content_height);
    app.render(state, content, buf);

    let footer = Rect::new(area.x, area.bottom().saturating_sub(1), area.width, 1);
    Clear.render(footer, buf);
    let diagnostic = state
        .status()
        .map(|message| format!("  diagnostic={message}"))
        .unwrap_or_default();
    let footer_text = format!(
        "{} mode={} tiles={} speed={:.2}x{}  [space] pause [.] step [+/-] envs [[/]] speed [q] quit",
        if state.is_paused() {
            "paused"
        } else {
            "running"
        },
        app.mode().as_str(),
        app.tile_count(),
        state.speed_multiplier(),
        diagnostic,
    );
    Paragraph::new(footer_text)
        .style(Style::default().fg(Color::DarkGray))
        .render(footer, buf);

    if state.is_help_visible() && !content.is_empty() {
        let width = content.width.min(64);
        let height = content.height.min(12);
        let help = Rect::new(
            content.x + content.width.saturating_sub(width) / 2,
            content.y + content.height.saturating_sub(height) / 2,
            width,
            height,
        );
        Clear.render(help, buf);
        Paragraph::new(
            "q/Esc quit\nSpace pause/resume\n. paused single-step\n\
             arrows/hjkl/Tab focus\nEnter zoom\n+/- scalar env count\n\
             [/] speed\nm next metric panel  ? close help",
        )
        .block(Block::default().title("keys").borders(Borders::ALL))
        .render(help, buf);
    }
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

trait Clock {
    fn now(&self) -> Instant;
}

trait EventSource {
    fn poll(&mut self, timeout: Duration) -> Result<bool, String>;
    fn read(&mut self) -> Result<Event, String>;
}

fn run_loop<B, A, E, C>(
    terminal: &mut Terminal<B>,
    app: &mut A,
    config: RunnerConfig,
    events: &mut E,
    clock: &C,
    #[cfg(feature = "graphics")] graphics: Option<&GraphicsSession>,
    failure: FailureInjection,
) -> Result<(), String>
where
    B: Backend,
    A: TerminalApp,
    E: EventSource,
    C: Clock,
{
    let config = config.normalized();
    let mut state = RunnerState::new(app.tile_count(), config.focus);
    draw_terminal(terminal, app, &state)?;
    failure.fail(FailureStage::AfterFirstDraw)?;
    failure.panic_if_requested(FailureStage::PanicAfterFirstDraw);

    let mut pacer = Pacer::with_start(
        Some(state.scaled_interval(app.step_interval())),
        clock.now(),
    );
    let mut pending_deadline = advance_pacer(&mut pacer, clock.now());

    loop {
        let timeout = poll_timeout(
            clock.now(),
            pending_deadline,
            state.is_paused(),
            config.max_poll,
        );
        let ready = events
            .poll(timeout)
            .map_err(|error| format!("terminal input poll: {error}"))?;
        let mut redraw = false;
        let mut quit_requested = false;

        if ready {
            let mut processed = 0;
            loop {
                let event = events
                    .read()
                    .map_err(|error| format!("terminal input read: {error}"))?;
                processed += 1;
                if !quit_requested {
                    if let Some(action) = action_for_event(event) {
                        let effect = apply_action(app, &mut state, action)
                            .map_err(|error| format!("application action: {error}"))?;
                        if effect.should_reschedule() {
                            reanchor_pacer(
                                &mut pacer,
                                &mut pending_deadline,
                                app,
                                &state,
                                clock.now(),
                            );
                        }
                        if effect.should_step() {
                            draw_terminal(terminal, app, &state)?;
                            redraw = false;
                        } else if effect.should_redraw() {
                            redraw = true;
                        }
                        if effect.should_quit() {
                            quit_requested = true;
                        }
                    }
                }

                if processed >= config.max_immediate_events {
                    break;
                }
                if !events
                    .poll(Duration::ZERO)
                    .map_err(|error| format!("terminal input poll: {error}"))?
                {
                    break;
                }
            }
        }

        redraw |= app
            .service()
            .map_err(|error| format!("application service: {error}"))?;
        #[cfg(feature = "graphics")]
        {
            redraw |= graphics.is_some_and(GraphicsSession::service);
        }

        if quit_requested {
            return Ok(());
        }

        let now = clock.now();
        if !state.is_paused() && pending_deadline.is_some_and(|deadline| now >= deadline) {
            app.step()
                .map_err(|error| format!("application step: {error}"))?;
            redraw = true;
            pending_deadline = advance_pacer(&mut pacer, clock.now());
        }

        if redraw {
            draw_terminal(terminal, app, &state)?;
        }
    }
}

fn poll_timeout(
    now: Instant,
    pending_deadline: Option<Instant>,
    paused: bool,
    max_poll: Duration,
) -> Duration {
    if paused {
        max_poll
    } else {
        pending_deadline
            .map(|deadline| deadline.saturating_duration_since(now))
            .unwrap_or(max_poll)
            .min(max_poll)
    }
}

fn reanchor_pacer<A: TerminalApp>(
    pacer: &mut Pacer,
    pending_deadline: &mut Option<Instant>,
    app: &A,
    state: &RunnerState,
    now: Instant,
) {
    if state.is_paused() {
        pacer.set_interval(None, now);
        *pending_deadline = None;
    } else {
        pacer.set_interval(Some(state.scaled_interval(app.step_interval())), now);
        *pending_deadline = advance_pacer(pacer, now);
    }
}

fn advance_pacer(pacer: &mut Pacer, now: Instant) -> Option<Instant> {
    pacer.schedule(now).or_else(|| pacer.next_deadline())
}

fn draw_terminal<B, A>(
    terminal: &mut Terminal<B>,
    app: &A,
    state: &RunnerState,
) -> Result<(), String>
where
    B: Backend,
    A: TerminalApp,
{
    terminal
        .draw(|frame| render_app(app, state, frame.area(), frame.buffer_mut()))
        .map(|_| ())
        .map_err(|error| format!("terminal draw: {error}"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FailureStage {
    AfterRaw,
    AfterAlternate,
    AfterTerminal,
    AfterFirstDraw,
    PanicAfterFirstDraw,
}

impl FailureStage {
    const fn as_str(self) -> &'static str {
        match self {
            Self::AfterRaw => "after_raw",
            Self::AfterAlternate => "after_alternate",
            Self::AfterTerminal => "after_terminal",
            Self::AfterFirstDraw => "after_first_draw",
            Self::PanicAfterFirstDraw => "panic_after_first_draw",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct FailureInjection(Option<FailureStage>);

impl FailureInjection {
    fn parse(value: Option<&str>) -> Result<Self, String> {
        let stage = match value {
            None | Some("") => None,
            Some("after_raw") => Some(FailureStage::AfterRaw),
            Some("after_alternate") => Some(FailureStage::AfterAlternate),
            Some("after_terminal") => Some(FailureStage::AfterTerminal),
            Some("after_first_draw") => Some(FailureStage::AfterFirstDraw),
            Some("panic_after_first_draw") => Some(FailureStage::PanicAfterFirstDraw),
            Some(value) => {
                return Err(format!(
                    "unknown GYMNASIUM_TUI_TEST_FAIL_AT value '{value}'"
                ));
            }
        };
        Ok(Self(stage))
    }

    fn fail(self, stage: FailureStage) -> Result<(), String> {
        if self.0 == Some(stage) && stage != FailureStage::PanicAfterFirstDraw {
            Err(format!("injected terminal failure at {}", stage.as_str()))
        } else {
            Ok(())
        }
    }

    fn panic_if_requested(self, stage: FailureStage) {
        if self.0 == Some(stage) {
            panic!("injected terminal panic at {}", stage.as_str());
        }
    }

    #[cfg(debug_assertions)]
    fn from_process_environment() -> Result<Self, String> {
        match std::env::var("GYMNASIUM_TUI_TEST_FAIL_AT") {
            Ok(value) => Self::parse(Some(&value)),
            Err(std::env::VarError::NotPresent) => Self::parse(None),
            Err(std::env::VarError::NotUnicode(_)) => {
                Err("GYMNASIUM_TUI_TEST_FAIL_AT must contain valid UTF-8".to_string())
            }
        }
    }

    #[cfg(not(debug_assertions))]
    fn from_process_environment() -> Result<Self, String> {
        Ok(Self::default())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OutputTarget {
    Stdout,
    Stderr,
}

impl OutputTarget {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Stdout => "stdout",
            Self::Stderr => "stderr",
        }
    }
}

#[cfg(feature = "graphics")]
trait GraphicsDetector {
    fn detect(&mut self) -> Result<Picker, String>;
}

#[cfg(feature = "graphics")]
#[derive(Clone, Copy, Debug, Default)]
struct StdioGraphicsDetector;

#[cfg(feature = "graphics")]
impl GraphicsDetector for StdioGraphicsDetector {
    fn detect(&mut self) -> Result<Picker, String> {
        Picker::from_query_stdio().map_err(|error| error.to_string())
    }
}

#[cfg(feature = "graphics")]
fn configure_graphics<A, D>(
    app: &mut A,
    target: OutputTarget,
    detector: &mut D,
) -> Result<Option<GraphicsSession>, String>
where
    A: TerminalApp,
    D: GraphicsDetector,
{
    if target != OutputTarget::Stdout || !app.wants_graphics() {
        app.configure_graphics(None)
            .map_err(|error| format!("application graphics setup: {error}"))?;
        return Ok(None);
    }

    let picker = match detector.detect() {
        Ok(picker) => picker,
        Err(error) => {
            tracing::warn!(
                error = %error,
                output = target.as_str(),
                "graphics protocol detection failed; using portable widgets"
            );
            app.configure_graphics(None)
                .map_err(|error| format!("application graphics fallback: {error}"))?;
            return Ok(None);
        }
    };
    let session = GraphicsSession::new(picker);
    app.configure_graphics(Some(session.context()))
        .map_err(|error| format!("application graphics setup: {error}"))?;
    Ok(Some(session))
}

#[cfg(feature = "graphics")]
fn finish_graphics(
    execution: Result<(), String>,
    cleanup: Result<(), String>,
) -> Result<(), String> {
    match (execution, cleanup) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(primary), Ok(())) => Err(primary),
        (Ok(()), Err(cleanup)) => Err(cleanup),
        (Err(primary), Err(cleanup)) => Err(format!("{primary}; {cleanup}")),
    }
}

trait TerminalOps: Send + Sync {
    fn raw_enabled(&self) -> Result<bool, String>;
    fn enable_raw(&self) -> Result<(), String>;
    fn enter_alternate(&self, target: OutputTarget) -> Result<(), String>;
    fn hide_cursor(&self, target: OutputTarget) -> Result<(), String>;
    fn flush(&self, target: OutputTarget) -> Result<(), String>;
    fn show_cursor(&self, target: OutputTarget) -> Result<(), String>;
    fn leave_alternate(&self, target: OutputTarget) -> Result<(), String>;
    fn disable_raw(&self) -> Result<(), String>;
}

#[derive(Default)]
struct RealTerminalOps;

impl TerminalOps for RealTerminalOps {
    fn raw_enabled(&self) -> Result<bool, String> {
        is_raw_mode_enabled().map_err(|error| error.to_string())
    }

    fn enable_raw(&self) -> Result<(), String> {
        enable_raw_mode().map_err(|error| error.to_string())
    }

    fn enter_alternate(&self, target: OutputTarget) -> Result<(), String> {
        execute_target(target, EnterAlternateScreen, false)
    }

    fn hide_cursor(&self, target: OutputTarget) -> Result<(), String> {
        execute_target(target, Hide, false)
    }

    fn flush(&self, target: OutputTarget) -> Result<(), String> {
        flush_target(target)
    }

    fn show_cursor(&self, target: OutputTarget) -> Result<(), String> {
        execute_target(target, Show, true)
    }

    fn leave_alternate(&self, target: OutputTarget) -> Result<(), String> {
        execute_target(target, LeaveAlternateScreen, true)
    }

    fn disable_raw(&self) -> Result<(), String> {
        disable_raw_mode().map_err(|error| error.to_string())
    }
}

fn execute_target<C>(target: OutputTarget, command: C, flush: bool) -> Result<(), String>
where
    C: ratatui::crossterm::Command,
{
    match target {
        OutputTarget::Stdout => execute_command(io::stdout(), command, flush),
        OutputTarget::Stderr => execute_command(io::stderr(), command, flush),
    }
    .map_err(|error| error.to_string())
}

fn execute_command<W, C>(mut writer: W, command: C, flush: bool) -> io::Result<()>
where
    W: Write,
    C: ratatui::crossterm::Command,
{
    writer.execute(command)?;
    if flush {
        writer.flush()?;
    }
    Ok(())
}

fn flush_target(target: OutputTarget) -> Result<(), String> {
    match target {
        OutputTarget::Stdout => io::stdout().flush(),
        OutputTarget::Stderr => io::stderr().flush(),
    }
    .map_err(|error| error.to_string())
}

const RAW_RESTORE_NEEDED: u8 = 1 << 0;
const ALTERNATE_RESTORE_NEEDED: u8 = 1 << 1;
const CURSOR_RESTORE_NEEDED: u8 = 1 << 2;

struct RestoreSession {
    target: OutputTarget,
    owner_thread: ThreadId,
    stages: AtomicU8,
    ops: Arc<dyn TerminalOps>,
    cleanup_errors: Mutex<Vec<String>>,
}

impl RestoreSession {
    fn new(target: OutputTarget, ops: Arc<dyn TerminalOps>) -> Self {
        Self {
            target,
            owner_thread: thread::current().id(),
            stages: AtomicU8::new(0),
            ops,
            cleanup_errors: Mutex::new(Vec::new()),
        }
    }

    fn arm(&self, stage: u8) {
        self.stages.fetch_or(stage, Ordering::SeqCst);
    }

    fn owns_current_thread(&self) -> bool {
        self.owner_thread == thread::current().id()
    }

    #[cfg(test)]
    fn pending(&self) -> u8 {
        self.stages.load(Ordering::SeqCst)
    }

    fn claim(&self, stage: u8) -> bool {
        let mut current = self.stages.load(Ordering::SeqCst);
        loop {
            if current & stage == 0 {
                return false;
            }
            match self.stages.compare_exchange_weak(
                current,
                current & !stage,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    fn restore(&self) -> Vec<String> {
        let mut errors = Vec::new();
        self.restore_stage(
            CURSOR_RESTORE_NEEDED,
            "show cursor",
            || self.ops.show_cursor(self.target),
            &mut errors,
        );
        self.restore_stage(
            ALTERNATE_RESTORE_NEEDED,
            "leave alternate screen",
            || self.ops.leave_alternate(self.target),
            &mut errors,
        );
        self.restore_stage(
            RAW_RESTORE_NEEDED,
            "disable raw mode",
            || self.ops.disable_raw(),
            &mut errors,
        );
        lock_recover(&self.cleanup_errors).extend(errors.iter().cloned());
        errors
    }

    fn take_cleanup_errors(&self) -> Vec<String> {
        std::mem::take(&mut *lock_recover(&self.cleanup_errors))
    }

    fn restore_stage(
        &self,
        stage: u8,
        label: &str,
        restore: impl FnOnce() -> Result<(), String>,
        errors: &mut Vec<String>,
    ) {
        if !self.claim(stage) {
            return;
        }
        if let Err(error) = restore() {
            tracing::warn!(
                cleanup_stage = label,
                error = %error,
                "terminal cleanup stage failed"
            );
            self.arm(stage);
            errors.push(format!("{label}: {error}"));
        }
    }
}

type ActiveRegistry = Mutex<Option<Arc<RestoreSession>>>;

static SESSION_LOCK: Mutex<()> = Mutex::new(());
static ACTIVE_SESSION: ActiveRegistry = Mutex::new(None);
static HOOK_INSTALLED: OnceLock<()> = OnceLock::new();

struct TerminalSession {
    state: Arc<RestoreSession>,
    registry: &'static ActiveRegistry,
}

impl TerminalSession {
    fn activate(target: OutputTarget, ops: Arc<dyn TerminalOps>) -> Result<Self, String> {
        let state = Arc::new(RestoreSession::new(target, ops));
        let mut active = lock_recover(&ACTIVE_SESSION);
        if active.is_some() {
            return Err("another terminal restore session is already active".to_string());
        }
        *active = Some(Arc::clone(&state));
        Ok(Self {
            state,
            registry: &ACTIVE_SESSION,
        })
    }

    fn restore(&self) -> Vec<String> {
        self.state.restore()
    }
}

impl Drop for TerminalSession {
    fn drop(&mut self) {
        let _ = self.state.restore();
        unregister_session(self.registry, &self.state);
    }
}

fn unregister_session(registry: &ActiveRegistry, state: &Arc<RestoreSession>) {
    let mut active = lock_recover(registry);
    if active
        .as_ref()
        .is_some_and(|current| Arc::ptr_eq(current, state))
    {
        *active = None;
    }
}

fn install_once(cell: &OnceLock<()>, install: impl FnOnce()) {
    cell.get_or_init(|| {
        install();
    });
}

fn install_panic_hook() {
    install_once(&HOOK_INSTALLED, || {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            restore_registered_on_owner_thread_then(&ACTIVE_SESSION, || previous(info));
        }));
    });
}

fn restore_registered_on_owner_thread_then(registry: &ActiveRegistry, continuation: impl FnOnce()) {
    let active = lock_recover(registry).clone();
    if let Some(active) = active.filter(|active| active.owns_current_thread()) {
        let _ = active.restore();
    }
    continuation();
}

#[cfg(test)]
fn restore_registered_then(registry: &ActiveRegistry, continuation: impl FnOnce()) {
    let active = lock_recover(registry).clone();
    if let Some(active) = active {
        let _ = active.restore();
    }
    continuation();
}

fn lock_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn perform_setup(state: &RestoreSession, failure: FailureInjection) -> Result<(), String> {
    let raw_was_enabled = state
        .ops
        .raw_enabled()
        .map_err(|error| format!("query raw mode: {error}"))?;
    if !raw_was_enabled {
        state.arm(RAW_RESTORE_NEEDED);
        state
            .ops
            .enable_raw()
            .map_err(|error| format!("enable raw mode: {error}"))?;
    }
    failure.fail(FailureStage::AfterRaw)?;

    state.arm(ALTERNATE_RESTORE_NEEDED);
    state
        .ops
        .enter_alternate(state.target)
        .map_err(|error| format!("enter alternate screen: {error}"))?;
    state.arm(CURSOR_RESTORE_NEEDED);
    state
        .ops
        .hide_cursor(state.target)
        .map_err(|error| format!("hide cursor: {error}"))?;
    state
        .ops
        .flush(state.target)
        .map_err(|error| format!("flush terminal setup: {error}"))?;
    failure.fail(FailureStage::AfterAlternate)
}

fn finish_terminal_new<T, E>(terminal: Result<T, E>) -> Result<T, String>
where
    E: Display,
{
    terminal.map_err(|error| format!("create terminal: {error}"))
}

fn setup_terminal<W>(
    writer: BufWriter<W>,
    state: &RestoreSession,
    failure: FailureInjection,
) -> Result<Terminal<CrosstermBackend<BufWriter<W>>>, String>
where
    W: Write,
{
    perform_setup(state, failure)?;
    let terminal = finish_terminal_new(Terminal::new(CrosstermBackend::new(writer)))?;
    failure.fail(FailureStage::AfterTerminal)?;
    Ok(terminal)
}

#[derive(Clone, Copy, Debug, Default)]
struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct CrosstermEvents;

impl EventSource for CrosstermEvents {
    fn poll(&mut self, timeout: Duration) -> Result<bool, String> {
        event::poll(timeout).map_err(|error| error.to_string())
    }

    fn read(&mut self) -> Result<Event, String> {
        event::read().map_err(|error| error.to_string())
    }
}

/// Validates the stdin/stdout TTY contract without mutating terminal state.
pub fn validate_stdout_terminal() -> Result<(), RunnerError> {
    validate_terminal_matrix(
        io::stdin().is_terminal(),
        io::stdout().is_terminal(),
        "stdout",
    )
}

/// Validates the stdin/stderr TTY contract without consulting stdout.
pub fn validate_stderr_terminal() -> Result<(), RunnerError> {
    validate_terminal_matrix(
        io::stdin().is_terminal(),
        io::stderr().is_terminal(),
        "stderr",
    )
}

fn validate_terminal_matrix(
    stdin_is_terminal: bool,
    output_is_terminal: bool,
    output_name: &str,
) -> Result<(), RunnerError> {
    if stdin_is_terminal && output_is_terminal {
        Ok(())
    } else {
        Err(RunnerError::primary(format!(
            "interactive terminal viewing requires stdin and {output_name} to be terminals"
        )))
    }
}

/// Runs a terminal app on stdout.
pub fn run_stdout<A: TerminalApp>(app: &mut A, config: RunnerConfig) -> Result<(), RunnerError> {
    run_entry(
        app,
        config,
        OutputTarget::Stdout,
        io::stdin().is_terminal(),
        io::stdout().is_terminal(),
        BufWriter::new(io::stdout()),
    )
}

/// Runs a terminal app on stderr while permitting redirected stdout.
pub fn run_stderr<A: TerminalApp>(app: &mut A, config: RunnerConfig) -> Result<(), RunnerError> {
    run_entry(
        app,
        config,
        OutputTarget::Stderr,
        io::stdin().is_terminal(),
        io::stderr().is_terminal(),
        BufWriter::new(io::stderr()),
    )
}

fn run_entry<A, W>(
    app: &mut A,
    config: RunnerConfig,
    target: OutputTarget,
    stdin_is_terminal: bool,
    output_is_terminal: bool,
    writer: BufWriter<W>,
) -> Result<(), RunnerError>
where
    A: TerminalApp,
    W: Write,
{
    // Lifecycle span per the `gymnasium_core::telemetry` contract: one fresh
    // run ID correlates every event of this terminal session.
    let span = tracing::info_span!(
        "gymnasium.tui.session",
        output = target.as_str(),
        mode = app.mode().as_str(),
        tile_count = app.tile_count(),
        run_id = %gymnasium::telemetry::RunId::generate(),
        telemetry_schema = gymnasium::telemetry::TELEMETRY_SCHEMA_VERSION,
    );
    let _entered = span.enter();
    tracing::debug!("starting terminal session");

    let failure = match FailureInjection::from_process_environment() {
        Ok(failure) => failure,
        Err(primary) => {
            tracing::warn!(error = %primary, "invalid terminal failure-injection configuration");
            return finish_before_session(app, primary);
        }
    };
    if let Err(error) =
        validate_terminal_matrix(stdin_is_terminal, output_is_terminal, target.as_str())
    {
        tracing::warn!(error = %error, "terminal contract validation failed");
        return finish_before_session(app, error.primary);
    }

    let _session_guard = lock_recover(&SESSION_LOCK);
    install_panic_hook();
    let ops: Arc<dyn TerminalOps> = Arc::new(RealTerminalOps);
    let session = match TerminalSession::activate(target, ops) {
        Ok(session) => session,
        Err(primary) => {
            tracing::warn!(error = %primary, "terminal session activation failed");
            return finish_before_session(app, primary);
        }
    };
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        let mut terminal = setup_terminal(writer, &session.state, failure)?;
        // ratatui-image requires stdio detection after alternate-screen setup
        // and before the first draw or terminal-event read.
        #[cfg(feature = "graphics")]
        let graphics = configure_graphics(app, target, &mut StdioGraphicsDetector)?;
        let mut events = CrosstermEvents;
        let result = run_loop(
            &mut terminal,
            app,
            config,
            &mut events,
            &SystemClock,
            #[cfg(feature = "graphics")]
            graphics.as_ref(),
            failure,
        );
        #[cfg(feature = "graphics")]
        let graphics_cleanup = app
            .configure_graphics(None)
            .map_err(|error| format!("application graphics cleanup: {error}"));
        #[cfg(feature = "graphics")]
        drop(graphics);
        drop(terminal);
        #[cfg(feature = "graphics")]
        return finish_graphics(result, graphics_cleanup);
        #[cfg(not(feature = "graphics"))]
        result
    }));

    let restore_state = Arc::clone(&session.state);
    let _ = session.restore();
    drop(session);
    let cleanup = restore_state.take_cleanup_errors();

    match outcome {
        Ok(Ok(())) => {
            let result = finish_after_restore(app, None, cleanup);
            record_terminal_result(&result);
            result
        }
        Ok(Err(primary)) => {
            let result = finish_after_restore(app, Some(primary), cleanup);
            record_terminal_result(&result);
            result
        }
        Err(payload) => resume_original_panic_after_close(app, cleanup, payload),
    }
}

fn record_terminal_result(result: &Result<(), RunnerError>) {
    match result {
        Ok(()) => tracing::info!("terminal session completed"),
        Err(error) => tracing::error!(
            error = %error.primary_message(),
            cleanup_error_count = error.cleanup_errors().len(),
            "terminal session failed"
        ),
    }
}

/// The execution panic remains authoritative even if application cleanup also
/// panics. Terminal restoration has already completed before this helper runs.
fn resume_original_panic_after_close<A: TerminalApp>(
    app: &mut A,
    cleanup: Vec<String>,
    payload: Box<dyn std::any::Any + Send>,
) -> ! {
    let _ = panic::catch_unwind(AssertUnwindSafe(|| {
        let _ = finish_after_restore(app, None, cleanup);
    }));
    panic::resume_unwind(payload);
}

fn finish_before_session<A: TerminalApp>(
    app: &mut A,
    primary: impl Into<String>,
) -> Result<(), RunnerError> {
    finish_after_restore(app, Some(primary.into()), Vec::new())
}

fn finish_after_restore<A: TerminalApp>(
    app: &mut A,
    primary: Option<String>,
    mut cleanup: Vec<String>,
) -> Result<(), RunnerError> {
    if let Err(error) = app.close() {
        tracing::warn!(error = %error, "terminal application close failed");
        cleanup.push(format!("application close: {error}"));
    }
    finish_result(primary, cleanup)
}

fn finish_result(primary: Option<String>, cleanup: Vec<String>) -> Result<(), RunnerError> {
    match (primary, cleanup.is_empty()) {
        (None, true) => Ok(()),
        (Some(primary), _) => Err(RunnerError { primary, cleanup }),
        (None, false) => Err(RunnerError {
            primary: "terminal cleanup failed".to_string(),
            cleanup,
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        cell::Cell,
        collections::{BTreeMap, VecDeque},
        rc::Rc,
        sync::atomic::{AtomicUsize, Ordering as AtomicOrdering},
    };

    use ratatui::backend::TestBackend;

    use super::*;
    use crate::buffer_to_string;

    #[derive(Clone)]
    struct ManualClock {
        base: Instant,
        elapsed: Rc<Cell<Duration>>,
    }

    impl ManualClock {
        fn new() -> Self {
            Self {
                base: Instant::now(),
                elapsed: Rc::new(Cell::new(Duration::ZERO)),
            }
        }

        fn elapsed(&self) -> Duration {
            self.elapsed.get()
        }

        fn advance(&self, duration: Duration) {
            self.elapsed
                .set(self.elapsed.get().saturating_add(duration));
        }

        fn advance_to(&self, elapsed: Duration) {
            if elapsed > self.elapsed.get() {
                self.elapsed.set(elapsed);
            }
        }
    }

    impl Clock for ManualClock {
        fn now(&self) -> Instant {
            self.base + self.elapsed.get()
        }
    }

    struct FakeApp {
        mode: RunnerMode,
        tile_count: usize,
        interval: Duration,
        clock: ManualClock,
        step_work: Duration,
        steps: usize,
        renders: Cell<usize>,
        adds: usize,
        removes: usize,
        closes: usize,
        services: usize,
        service_times: Vec<Duration>,
        service_redraws: VecDeque<bool>,
        step_times: Vec<Duration>,
        calls: Vec<&'static str>,
        close_ops: Option<Arc<FakeTerminalOps>>,
        fail_service: Option<String>,
        fail_step: Option<String>,
        fail_close: Option<String>,
        panic_close: bool,
        #[cfg(feature = "graphics")]
        wants_graphics: bool,
        #[cfg(feature = "graphics")]
        graphics_configurations: Vec<bool>,
    }

    impl FakeApp {
        fn new(clock: ManualClock, interval: Duration) -> Self {
            Self {
                mode: RunnerMode::Scalar,
                tile_count: 2,
                interval,
                clock,
                step_work: Duration::ZERO,
                steps: 0,
                renders: Cell::new(0),
                adds: 0,
                removes: 0,
                closes: 0,
                services: 0,
                service_times: Vec::new(),
                service_redraws: VecDeque::new(),
                step_times: Vec::new(),
                calls: Vec::new(),
                close_ops: None,
                fail_service: None,
                fail_step: None,
                fail_close: None,
                panic_close: false,
                #[cfg(feature = "graphics")]
                wants_graphics: false,
                #[cfg(feature = "graphics")]
                graphics_configurations: Vec::new(),
            }
        }
    }

    impl TerminalApp for FakeApp {
        type Error = String;

        fn mode(&self) -> RunnerMode {
            self.mode
        }

        fn tile_count(&self) -> usize {
            self.tile_count
        }

        fn step_interval(&self) -> Duration {
            self.interval
        }

        fn render(&self, state: &RunnerState, area: Rect, buf: &mut Buffer) {
            self.renders.set(self.renders.get() + 1);
            Paragraph::new(format!(
                "app render={} focus={}",
                self.renders.get(),
                state.focus()
            ))
            .render(area, buf);
        }

        fn service(&mut self) -> Result<bool, Self::Error> {
            self.services += 1;
            self.service_times.push(self.clock.elapsed());
            self.calls.push("service");
            if let Some(error) = &self.fail_service {
                return Err(error.clone());
            }
            Ok(self.service_redraws.pop_front().unwrap_or(false))
        }

        #[cfg(feature = "graphics")]
        fn wants_graphics(&self) -> bool {
            self.wants_graphics
        }

        #[cfg(feature = "graphics")]
        fn configure_graphics(
            &mut self,
            context: Option<GraphicsContext>,
        ) -> Result<(), Self::Error> {
            self.graphics_configurations.push(context.is_some());
            Ok(())
        }

        fn step(&mut self) -> Result<(), Self::Error> {
            self.steps += 1;
            self.step_times.push(self.clock.elapsed());
            self.calls.push("step");
            self.clock.advance(self.step_work);
            if let Some(error) = &self.fail_step {
                return Err(error.clone());
            }
            Ok(())
        }

        fn add_tile(&mut self) -> Result<(), Self::Error> {
            self.adds += 1;
            self.calls.push("add");
            self.tile_count += 1;
            Ok(())
        }

        fn remove_tile(&mut self) -> Result<(), Self::Error> {
            self.removes += 1;
            self.calls.push("remove");
            self.tile_count = self.tile_count.saturating_sub(1).max(1);
            Ok(())
        }

        fn close(&mut self) -> Result<(), Self::Error> {
            self.closes += 1;
            if let Some(ops) = &self.close_ops {
                assert_eq!(
                    ops.calls(),
                    [
                        "show_cursor:stdout",
                        "leave_alternate:stdout",
                        "disable_raw"
                    ],
                    "terminal must be fully restored before app.close"
                );
            }
            assert!(!self.panic_close, "fake close panic");
            if let Some(error) = &self.fail_close {
                return Err(error.clone());
            }
            Ok(())
        }
    }

    struct TimedEvent {
        at: Duration,
        event: Event,
    }

    struct ScriptedEvents {
        clock: ManualClock,
        events: VecDeque<TimedEvent>,
        read_cost: Duration,
        read_permitted: bool,
        fail_poll: Option<String>,
        fail_read: Option<String>,
        calls: Vec<&'static str>,
        timeouts: Vec<Duration>,
    }

    impl ScriptedEvents {
        fn new(clock: ManualClock, events: impl IntoIterator<Item = TimedEvent>) -> Self {
            Self {
                clock,
                events: events.into_iter().collect(),
                read_cost: Duration::ZERO,
                read_permitted: false,
                fail_poll: None,
                fail_read: None,
                calls: Vec::new(),
                timeouts: Vec::new(),
            }
        }
    }

    impl EventSource for ScriptedEvents {
        fn poll(&mut self, timeout: Duration) -> Result<bool, String> {
            self.calls.push("poll");
            self.timeouts.push(timeout);
            if let Some(error) = self.fail_poll.take() {
                return Err(error);
            }

            let now = self.clock.elapsed();
            let ready_at = self.events.front().map(|event| event.at);
            let ready = ready_at.is_some_and(|at| at <= now.saturating_add(timeout));
            if ready {
                self.clock
                    .advance_to(ready_at.expect("ready event has a time"));
            } else {
                self.clock.advance(timeout);
            }
            self.read_permitted = ready;
            Ok(ready)
        }

        fn read(&mut self) -> Result<Event, String> {
            self.calls.push("read");
            if !self.read_permitted {
                return Err("read without successful poll".to_string());
            }
            self.read_permitted = false;
            if let Some(error) = self.fail_read.take() {
                return Err(error);
            }
            let event = self
                .events
                .pop_front()
                .ok_or_else(|| "no scripted event".to_string())?;
            if event.at > self.clock.elapsed() {
                return Err("scripted event read before ready time".to_string());
            }
            self.clock.advance(self.read_cost);
            Ok(event.event)
        }
    }

    fn key(character: char) -> Event {
        Event::Key(KeyEvent::new(
            KeyCode::Char(character),
            ratatui::crossterm::event::KeyModifiers::NONE,
        ))
    }

    fn timed(milliseconds: u64, event: Event) -> TimedEvent {
        TimedEvent {
            at: Duration::from_millis(milliseconds),
            event,
        }
    }

    fn run_script(
        app: &mut FakeApp,
        events: &mut ScriptedEvents,
        config: RunnerConfig,
    ) -> Result<String, String> {
        let backend = TestBackend::new(120, 12);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        run_loop(
            &mut terminal,
            app,
            config,
            events,
            &app.clock.clone(),
            #[cfg(feature = "graphics")]
            None,
            FailureInjection::default(),
        )?;
        Ok(buffer_to_string(terminal.backend().buffer()))
    }

    #[derive(Default)]
    struct FakeOpsState {
        raw_enabled: bool,
        calls: Vec<String>,
        failures: BTreeMap<String, usize>,
    }

    #[derive(Default)]
    struct FakeTerminalOps {
        state: Mutex<FakeOpsState>,
    }

    impl FakeTerminalOps {
        fn with_raw_enabled(raw_enabled: bool) -> Self {
            Self {
                state: Mutex::new(FakeOpsState {
                    raw_enabled,
                    ..FakeOpsState::default()
                }),
            }
        }

        fn fail(&self, operation: &str, count: usize) {
            lock_recover(&self.state)
                .failures
                .insert(operation.to_string(), count);
        }

        fn call(&self, operation: &str) -> Result<(), String> {
            let mut state = lock_recover(&self.state);
            state.calls.push(operation.to_string());
            let remaining = state.failures.entry(operation.to_string()).or_default();
            if *remaining == 0 {
                Ok(())
            } else {
                *remaining -= 1;
                Err(format!("injected {operation} failure"))
            }
        }

        fn calls(&self) -> Vec<String> {
            lock_recover(&self.state).calls.clone()
        }

        fn clear_calls(&self) {
            lock_recover(&self.state).calls.clear();
        }
    }

    impl TerminalOps for FakeTerminalOps {
        fn raw_enabled(&self) -> Result<bool, String> {
            self.call("raw_enabled")?;
            Ok(lock_recover(&self.state).raw_enabled)
        }

        fn enable_raw(&self) -> Result<(), String> {
            self.call("enable_raw")?;
            lock_recover(&self.state).raw_enabled = true;
            Ok(())
        }

        fn enter_alternate(&self, target: OutputTarget) -> Result<(), String> {
            self.call(&format!("enter_alternate:{}", target.as_str()))
        }

        fn hide_cursor(&self, target: OutputTarget) -> Result<(), String> {
            self.call(&format!("hide_cursor:{}", target.as_str()))
        }

        fn flush(&self, target: OutputTarget) -> Result<(), String> {
            self.call(&format!("flush:{}", target.as_str()))
        }

        fn show_cursor(&self, target: OutputTarget) -> Result<(), String> {
            self.call(&format!("show_cursor:{}", target.as_str()))
        }

        fn leave_alternate(&self, target: OutputTarget) -> Result<(), String> {
            self.call(&format!("leave_alternate:{}", target.as_str()))
        }

        fn disable_raw(&self) -> Result<(), String> {
            self.call("disable_raw")?;
            lock_recover(&self.state).raw_enabled = false;
            Ok(())
        }
    }

    struct RestoreAwareApp {
        ops: Arc<FakeTerminalOps>,
        renders: Cell<usize>,
        closes: usize,
    }

    impl RestoreAwareApp {
        fn new(ops: Arc<FakeTerminalOps>) -> Self {
            Self {
                ops,
                renders: Cell::new(0),
                closes: 0,
            }
        }
    }

    impl TerminalApp for RestoreAwareApp {
        type Error = String;

        fn mode(&self) -> RunnerMode {
            RunnerMode::Scalar
        }

        fn tile_count(&self) -> usize {
            1
        }

        fn step_interval(&self) -> Duration {
            Duration::from_millis(10)
        }

        fn render(&self, _state: &RunnerState, _area: Rect, _buf: &mut Buffer) {
            self.renders.set(self.renders.get() + 1);
        }

        fn step(&mut self) -> Result<(), Self::Error> {
            Ok(())
        }

        fn add_tile(&mut self) -> Result<(), Self::Error> {
            Ok(())
        }

        fn remove_tile(&mut self) -> Result<(), Self::Error> {
            Ok(())
        }

        fn close(&mut self) -> Result<(), Self::Error> {
            self.closes += 1;
            assert_eq!(
                self.ops.calls(),
                [
                    "show_cursor:stdout",
                    "leave_alternate:stdout",
                    "disable_raw"
                ],
                "terminal must be fully restored before app.close"
            );
            Ok(())
        }
    }

    fn restore_session(target: OutputTarget, ops: &Arc<FakeTerminalOps>) -> RestoreSession {
        RestoreSession::new(target, Arc::clone(ops) as Arc<dyn TerminalOps>)
    }

    #[test]
    fn terminal_app_default_service_is_a_source_compatible_noop() {
        let ops = Arc::new(FakeTerminalOps::default());
        let mut app = RestoreAwareApp::new(ops);

        assert!(!app.service().unwrap());
    }

    #[test]
    fn keymap_covers_every_documented_binding_and_ignores_releases() {
        let bindings = [
            (KeyCode::Char('q'), RunnerAction::Quit),
            (KeyCode::Esc, RunnerAction::Quit),
            (KeyCode::Char(' '), RunnerAction::TogglePause),
            (KeyCode::Char('.'), RunnerAction::StepOnce),
            (KeyCode::Right, RunnerAction::FocusNext),
            (KeyCode::Down, RunnerAction::FocusNext),
            (KeyCode::Tab, RunnerAction::FocusNext),
            (KeyCode::Char('j'), RunnerAction::FocusNext),
            (KeyCode::Char('l'), RunnerAction::FocusNext),
            (KeyCode::Char('n'), RunnerAction::FocusNext),
            (KeyCode::Left, RunnerAction::FocusPrevious),
            (KeyCode::Up, RunnerAction::FocusPrevious),
            (KeyCode::BackTab, RunnerAction::FocusPrevious),
            (KeyCode::Char('h'), RunnerAction::FocusPrevious),
            (KeyCode::Char('k'), RunnerAction::FocusPrevious),
            (KeyCode::Char('p'), RunnerAction::FocusPrevious),
            (KeyCode::Home, RunnerAction::FocusFirst),
            (KeyCode::End, RunnerAction::FocusLast),
            (KeyCode::Enter, RunnerAction::ToggleZoom),
            (KeyCode::Char('+'), RunnerAction::IncreaseCount),
            (KeyCode::Char('='), RunnerAction::IncreaseCount),
            (KeyCode::Char('-'), RunnerAction::DecreaseCount),
            (KeyCode::Char('['), RunnerAction::Slower),
            (KeyCode::Char(']'), RunnerAction::Faster),
            (KeyCode::Char('?'), RunnerAction::ToggleHelp),
            (KeyCode::Char('m'), RunnerAction::NextPanel),
        ];
        for (code, action) in bindings {
            let press = KeyEvent::new(code, ratatui::crossterm::event::KeyModifiers::NONE);
            assert_eq!(action_for_key(press), Some(action), "key {code:?}");
        }
        assert_eq!(
            action_for_event(Event::Resize(80, 24)),
            Some(RunnerAction::Resize)
        );

        let release = KeyEvent::new_with_kind(
            KeyCode::Char('q'),
            ratatui::crossterm::event::KeyModifiers::NONE,
            KeyEventKind::Release,
        );
        assert_eq!(action_for_key(release), None);
        assert_eq!(
            action_for_key(KeyEvent::new(
                KeyCode::F(12),
                ratatui::crossterm::event::KeyModifiers::NONE,
            )),
            None
        );
        assert_eq!(action_for_event(Event::FocusGained), None);
    }

    #[derive(Default)]
    struct ActionAwareApp {
        actions: Vec<RunnerAction>,
        tile_count: usize,
        steps: usize,
        adds: usize,
        removes: usize,
        closes: usize,
        fail_action: bool,
    }

    impl TerminalApp for ActionAwareApp {
        type Error = &'static str;

        fn mode(&self) -> RunnerMode {
            RunnerMode::Scalar
        }

        fn tile_count(&self) -> usize {
            self.tile_count
        }

        fn step_interval(&self) -> Duration {
            Duration::from_millis(10)
        }

        fn render(&self, _state: &RunnerState, _area: Rect, _buf: &mut Buffer) {}

        fn on_action(
            &mut self,
            action: RunnerAction,
            _state: &RunnerState,
        ) -> Result<(), Self::Error> {
            self.actions.push(action);
            if self.fail_action {
                Err("action failed")
            } else {
                Ok(())
            }
        }

        fn step(&mut self) -> Result<(), Self::Error> {
            self.steps += 1;
            Ok(())
        }

        fn add_tile(&mut self) -> Result<(), Self::Error> {
            self.adds += 1;
            self.tile_count += 1;
            Ok(())
        }

        fn remove_tile(&mut self) -> Result<(), Self::Error> {
            self.removes += 1;
            self.tile_count = self.tile_count.saturating_sub(1);
            Ok(())
        }

        fn close(&mut self) -> Result<(), Self::Error> {
            self.closes += 1;
            Ok(())
        }
    }

    #[test]
    fn action_hook_preserves_one_callback_error_and_quit_semantics() {
        let mut app = ActionAwareApp {
            tile_count: 2,
            ..ActionAwareApp::default()
        };
        let mut state = RunnerState::new(app.tile_count(), 0);

        apply_action(&mut app, &mut state, RunnerAction::FocusNext).unwrap();
        assert_eq!(app.actions, [RunnerAction::FocusNext]);
        assert_eq!((app.steps, app.adds, app.removes), (0, 0, 0));

        apply_action(&mut app, &mut state, RunnerAction::TogglePause).unwrap();
        assert_eq!(
            app.actions,
            [RunnerAction::FocusNext, RunnerAction::TogglePause]
        );
        apply_action(&mut app, &mut state, RunnerAction::StepOnce).unwrap();
        assert_eq!(app.steps, 1);
        assert_eq!(app.actions.len(), 2);

        apply_action(&mut app, &mut state, RunnerAction::IncreaseCount).unwrap();
        assert_eq!((app.tile_count, app.adds), (3, 1));
        assert_eq!(app.actions.len(), 2);

        let quit = apply_action(&mut app, &mut state, RunnerAction::Quit).unwrap();
        assert!(quit.should_quit());
        assert_eq!(app.actions.len(), 2);
        assert_eq!(app.closes, 0);

        app.fail_action = true;
        let error = apply_action(&mut app, &mut state, RunnerAction::FocusPrevious).unwrap_err();
        assert_eq!(error, "action failed");
        assert_eq!(app.actions.last(), Some(&RunnerAction::FocusPrevious));
        assert_eq!((app.steps, app.adds, app.removes, app.closes), (1, 1, 0, 0));
    }

    #[test]
    fn pure_actions_cover_state_and_mode_specific_commands() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock, Duration::from_millis(10));
        let mut state = RunnerState::new(app.tile_count(), 99);
        assert_eq!(state.focus(), 1);

        assert!(apply_action(&mut app, &mut state, RunnerAction::Quit)
            .unwrap()
            .should_quit());
        let running_step = apply_action(&mut app, &mut state, RunnerAction::StepOnce).unwrap();
        assert!(!running_step.should_step());
        assert_eq!(app.steps, 0);
        assert_eq!(state.status(), Some("pause before single-stepping"));

        let pause = apply_action(&mut app, &mut state, RunnerAction::TogglePause).unwrap();
        assert!(state.is_paused());
        assert!(pause.should_reschedule());
        let step = apply_action(&mut app, &mut state, RunnerAction::StepOnce).unwrap();
        assert!(step.should_step());
        assert_eq!(app.steps, 1);

        apply_action(&mut app, &mut state, RunnerAction::FocusNext).unwrap();
        assert_eq!(state.focus(), 0);
        apply_action(&mut app, &mut state, RunnerAction::FocusPrevious).unwrap();
        assert_eq!(state.focus(), 1);
        apply_action(&mut app, &mut state, RunnerAction::FocusFirst).unwrap();
        assert_eq!(state.focus(), 0);
        apply_action(&mut app, &mut state, RunnerAction::FocusLast).unwrap();
        assert_eq!(state.focus(), 1);
        apply_action(&mut app, &mut state, RunnerAction::ToggleZoom).unwrap();
        assert!(state.is_zoomed());
        apply_action(&mut app, &mut state, RunnerAction::ToggleHelp).unwrap();
        assert!(state.is_help_visible());
        apply_action(&mut app, &mut state, RunnerAction::NextPanel).unwrap();
        assert_eq!(state.panel(), 1);

        apply_action(&mut app, &mut state, RunnerAction::IncreaseCount).unwrap();
        assert_eq!((app.tile_count, app.adds), (3, 1));
        apply_action(&mut app, &mut state, RunnerAction::DecreaseCount).unwrap();
        assert_eq!((app.tile_count, app.removes), (2, 1));

        assert!(apply_action(&mut app, &mut state, RunnerAction::Faster)
            .unwrap()
            .should_reschedule());
        assert!(apply_action(&mut app, &mut state, RunnerAction::Faster)
            .unwrap()
            .should_reschedule());
        assert!(!apply_action(&mut app, &mut state, RunnerAction::Faster)
            .unwrap()
            .should_reschedule());
        assert_eq!(state.speed_multiplier(), 4.0);
        for _ in 0..4 {
            assert!(apply_action(&mut app, &mut state, RunnerAction::Slower)
                .unwrap()
                .should_reschedule());
        }
        assert!(!apply_action(&mut app, &mut state, RunnerAction::Slower)
            .unwrap()
            .should_reschedule());
        assert_eq!(state.speed_multiplier(), 0.25);

        app.tile_count = 1;
        apply_action(&mut app, &mut state, RunnerAction::DecreaseCount).unwrap();
        assert_eq!(app.removes, 1);
        assert_eq!(state.status(), Some("at least one scalar tile is required"));

        app.mode = RunnerMode::Vector;
        apply_action(&mut app, &mut state, RunnerAction::IncreaseCount).unwrap();
        assert_eq!(app.adds, 1);
        assert_eq!(
            state.status(),
            Some("vector width fixed at 1; restart with --count to change it")
        );
        apply_action(&mut app, &mut state, RunnerAction::DecreaseCount).unwrap();
        assert_eq!(app.removes, 1);
        assert_eq!(
            state.status(),
            Some("vector width fixed at 1; restart with --count to change it")
        );
        assert!(apply_action(&mut app, &mut state, RunnerAction::Resize)
            .unwrap()
            .should_redraw());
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

    #[test]
    fn footer_always_reports_state_and_clears_reused_buffers() {
        let clock = ManualClock::new();
        let app = FakeApp::new(clock, Duration::from_millis(10));
        let area = Rect::new(0, 0, 100, 4);
        let mut buffer = Buffer::empty(area);
        let mut state = RunnerState::new(app.tile_count(), 0);
        state.set_status("a deliberately long diagnostic");
        render_app(&app, &state, area, &mut buffer);
        let running = buffer_to_string(&buffer);
        assert!(running.contains("running mode=scalar tiles=2 speed=1.00x"));
        assert!(running.contains("diagnostic=a deliberately long diagnostic"));

        state = RunnerState::new(app.tile_count(), 0);
        let _ = state.apply(RunnerAction::TogglePause, app.mode(), app.tile_count());
        render_app(&app, &state, area, &mut buffer);
        let paused = buffer_to_string(&buffer);
        assert!(paused.contains("paused mode=scalar tiles=2 speed=1.00x"));
        assert!(!paused.contains("deliberately long diagnostic"));

        let _ = state.apply(RunnerAction::ToggleHelp, app.mode(), app.tile_count());
        render_app(&app, &state, area, &mut buffer);
        assert!(buffer_to_string(&buffer).contains("paused mode=scalar tiles=2 speed=1.00x"));
    }

    #[test]
    fn loop_draws_before_step_and_polls_before_reading() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(clock, [timed(0, key('q'))]);

        run_script(&mut app, &mut events, RunnerConfig::default()).unwrap();

        assert_eq!(app.renders.get(), 1);
        assert_eq!(app.steps, 0);
        assert_eq!(app.services, 1);
        assert_eq!(events.calls, ["poll", "read", "poll"]);
    }

    #[test]
    fn quit_drains_bounded_input_and_suppresses_later_actions() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(clock, [timed(10, key('q')), timed(10, key('+'))]);

        run_script(&mut app, &mut events, RunnerConfig::default()).unwrap();

        assert!(events.events.is_empty());
        assert_eq!(events.calls, ["poll", "read", "poll", "read", "poll"]);
        assert_eq!(app.calls, ["service"]);
        assert_eq!(app.services, 1);
        assert_eq!(app.service_times, [Duration::from_millis(10)]);
        assert_eq!(app.adds, 0);
        assert_eq!(app.steps, 0);
        assert_eq!(app.renders.get(), 1);
    }

    #[test]
    fn paused_quit_drains_but_suppresses_later_manual_step() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(
            clock,
            [timed(0, key(' ')), timed(0, key('q')), timed(0, key('.'))],
        );

        run_script(&mut app, &mut events, RunnerConfig::default()).unwrap();

        assert!(events.events.is_empty());
        assert_eq!(
            events.calls,
            ["poll", "read", "poll", "read", "poll", "read", "poll"]
        );
        assert_eq!(app.calls, ["service"]);
        assert_eq!(app.services, 1);
        assert_eq!(app.steps, 0);
        assert_eq!(app.renders.get(), 1);
    }

    #[test]
    fn paused_loop_services_max_poll_ticks_and_redraws_on_request() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        app.service_redraws = [false, true, false].into();
        let mut events = ScriptedEvents::new(clock, [timed(0, key(' ')), timed(25, key('q'))]);
        let config = RunnerConfig {
            max_poll: Duration::from_millis(10),
            ..RunnerConfig::default()
        };

        run_script(&mut app, &mut events, config).unwrap();

        assert_eq!(
            app.service_times,
            [
                Duration::ZERO,
                Duration::from_millis(10),
                Duration::from_millis(20),
                Duration::from_millis(25)
            ]
        );
        assert_eq!(app.services, 4);
        assert_eq!(app.steps, 0);
        assert_eq!(app.renders.get(), 3);
    }

    #[test]
    fn service_runs_after_ready_input_and_before_a_due_step() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(clock, [timed(10, key('+')), timed(11, key('q'))]);

        run_script(&mut app, &mut events, RunnerConfig::default()).unwrap();

        assert_eq!(app.calls, ["add", "service", "step", "service"]);
        assert_eq!(
            app.service_times,
            [Duration::from_millis(10), Duration::from_millis(11)]
        );
        assert_eq!(app.step_times, [Duration::from_millis(10)]);
    }

    #[test]
    fn each_bounded_ready_input_batch_gets_exactly_one_service_call() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::MAX);
        let mut events = ScriptedEvents::new(
            clock,
            [
                timed(0, Event::FocusGained),
                timed(0, Event::FocusGained),
                timed(0, Event::FocusGained),
                timed(1, key('q')),
            ],
        );
        let config = RunnerConfig {
            max_immediate_events: 3,
            ..RunnerConfig::default()
        };

        run_script(&mut app, &mut events, config).unwrap();

        assert_eq!(app.services, 2);
        assert_eq!(app.calls, ["service", "service"]);
    }

    #[test]
    fn service_redraw_false_does_not_add_a_draw() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::MAX);
        let mut events = ScriptedEvents::new(clock, [timed(2, key('q'))]);
        let config = RunnerConfig {
            max_poll: Duration::from_millis(1),
            ..RunnerConfig::default()
        };

        run_script(&mut app, &mut events, config).unwrap();

        assert_eq!(app.services, 2);
        assert_eq!(app.renders.get(), 1);
    }

    #[test]
    fn predeadline_input_does_not_advance_absolute_deadline() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events =
            ScriptedEvents::new(clock, [timed(5, Event::FocusGained), timed(21, key('q'))]);

        run_script(&mut app, &mut events, RunnerConfig::default()).unwrap();

        assert_eq!(
            app.step_times,
            [Duration::from_millis(10), Duration::from_millis(20)]
        );
    }

    #[test]
    fn paused_single_step_is_immediate_exactly_once() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(
            clock,
            [timed(0, key(' ')), timed(20, key('.')), timed(40, key('q'))],
        );

        run_script(&mut app, &mut events, RunnerConfig::default()).unwrap();

        assert_eq!(app.step_times, [Duration::from_millis(20)]);
        assert_eq!(app.renders.get(), 3);
    }

    #[test]
    fn resume_and_speed_changes_reanchor_from_input_time() {
        let clock = ManualClock::new();
        let mut resumed = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut resume_events = ScriptedEvents::new(
            clock,
            [timed(5, key(' ')), timed(50, key(' ')), timed(61, key('q'))],
        );
        run_script(&mut resumed, &mut resume_events, RunnerConfig::default()).unwrap();
        assert_eq!(resumed.step_times, [Duration::from_millis(60)]);

        let clock = ManualClock::new();
        let mut faster = FakeApp::new(clock.clone(), Duration::from_millis(20));
        let mut speed_events =
            ScriptedEvents::new(clock, [timed(5, key(']')), timed(16, key('q'))]);
        run_script(&mut faster, &mut speed_events, RunnerConfig::default()).unwrap();
        assert_eq!(faster.step_times, [Duration::from_millis(15)]);
    }

    #[test]
    fn resize_redraws_without_stepping() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events =
            ScriptedEvents::new(clock, [timed(0, Event::Resize(90, 30)), timed(1, key('q'))]);

        run_script(&mut app, &mut events, RunnerConfig::default()).unwrap();

        assert_eq!(app.renders.get(), 2);
        assert_eq!(app.steps, 0);
    }

    #[test]
    fn bounded_drain_services_deadline_under_busy_input() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut script = Vec::new();
        for _ in 0..100 {
            script.push(timed(0, Event::FocusGained));
        }
        script.push(timed(100, key('q')));
        let mut events = ScriptedEvents::new(clock, script);
        events.read_cost = Duration::from_millis(1);
        let config = RunnerConfig {
            max_immediate_events: 64,
            ..RunnerConfig::default()
        };

        run_script(&mut app, &mut events, config).unwrap();

        assert_eq!(app.step_times.first(), Some(&Duration::from_millis(64)));
    }

    #[test]
    fn repeated_speed_keys_at_upper_bound_do_not_starve_due_step() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(40));
        let mut script = Vec::new();
        for _ in 0..100 {
            script.push(timed(0, key(']')));
        }
        script.push(timed(100, key('q')));
        let mut events = ScriptedEvents::new(clock, script);
        events.read_cost = Duration::from_millis(1);
        let config = RunnerConfig {
            max_immediate_events: 64,
            ..RunnerConfig::default()
        };

        run_script(&mut app, &mut events, config).unwrap();

        assert_eq!(app.step_times, [Duration::from_millis(64)]);
    }

    #[test]
    fn step_overrun_reanchors_without_catchup_burst() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        app.step_work = Duration::from_millis(15);
        let mut events = ScriptedEvents::new(clock, [timed(51, key('q'))]);

        run_script(&mut app, &mut events, RunnerConfig::default()).unwrap();

        assert_eq!(
            app.step_times,
            [Duration::from_millis(10), Duration::from_millis(35)]
        );
    }

    #[test]
    fn poll_read_and_step_errors_keep_operation_context() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(clock, []);
        events.fail_poll = Some("poll broke".to_string());
        assert_eq!(
            run_script(&mut app, &mut events, RunnerConfig::default()).unwrap_err(),
            "terminal input poll: poll broke"
        );

        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(clock, [timed(0, key('q'))]);
        events.fail_read = Some("read broke".to_string());
        assert_eq!(
            run_script(&mut app, &mut events, RunnerConfig::default()).unwrap_err(),
            "terminal input read: read broke"
        );

        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        app.fail_step = Some("step broke".to_string());
        let mut events = ScriptedEvents::new(clock, [timed(11, key('q'))]);
        assert_eq!(
            run_script(&mut app, &mut events, RunnerConfig::default()).unwrap_err(),
            "application step: step broke"
        );
    }

    #[test]
    fn post_draw_failure_and_panic_stages_fire_before_event_polling() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(clock.clone(), [timed(0, key('q'))]);
        let backend = TestBackend::new(80, 8);
        let mut terminal = Terminal::new(backend).unwrap();
        assert_eq!(
            run_loop(
                &mut terminal,
                &mut app,
                RunnerConfig::default(),
                &mut events,
                &clock,
                #[cfg(feature = "graphics")]
                None,
                FailureInjection(Some(FailureStage::AfterFirstDraw)),
            )
            .unwrap_err(),
            "injected terminal failure at after_first_draw"
        );
        assert_eq!(app.renders.get(), 1);
        assert!(events.calls.is_empty());

        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(clock.clone(), [timed(0, key('q'))]);
        let backend = TestBackend::new(80, 8);
        let mut terminal = Terminal::new(backend).unwrap();
        let caught = panic::catch_unwind(AssertUnwindSafe(|| {
            run_loop(
                &mut terminal,
                &mut app,
                RunnerConfig::default(),
                &mut events,
                &clock,
                #[cfg(feature = "graphics")]
                None,
                FailureInjection(Some(FailureStage::PanicAfterFirstDraw)),
            )
        }));
        assert!(caught.is_err());
        assert_eq!(app.renders.get(), 1);
        assert!(events.calls.is_empty());
    }

    #[test]
    fn post_draw_error_and_panic_restore_before_closing_application() {
        let ops = Arc::new(FakeTerminalOps::default());
        let session = restore_session(OutputTarget::Stdout, &ops);
        perform_setup(&session, FailureInjection::default()).unwrap();
        ops.clear_calls();
        let clock = ManualClock::new();
        let mut events = ScriptedEvents::new(clock.clone(), [timed(0, key('q'))]);
        let mut app = RestoreAwareApp::new(Arc::clone(&ops));
        let mut terminal = Terminal::new(TestBackend::new(80, 8)).unwrap();

        let primary = run_loop(
            &mut terminal,
            &mut app,
            RunnerConfig::default(),
            &mut events,
            &clock,
            #[cfg(feature = "graphics")]
            None,
            FailureInjection(Some(FailureStage::AfterFirstDraw)),
        )
        .unwrap_err();
        drop(terminal);
        let cleanup = session.restore();
        let error = finish_after_restore(&mut app, Some(primary), cleanup).unwrap_err();
        assert_eq!(
            error.primary_message(),
            "injected terminal failure at after_first_draw"
        );
        assert_eq!(app.closes, 1);

        let ops = Arc::new(FakeTerminalOps::default());
        let session = restore_session(OutputTarget::Stdout, &ops);
        perform_setup(&session, FailureInjection::default()).unwrap();
        ops.clear_calls();
        let clock = ManualClock::new();
        let mut events = ScriptedEvents::new(clock.clone(), [timed(0, key('q'))]);
        let mut app = RestoreAwareApp::new(Arc::clone(&ops));
        let mut terminal = Terminal::new(TestBackend::new(80, 8)).unwrap();
        let execution = panic::catch_unwind(AssertUnwindSafe(|| {
            run_loop(
                &mut terminal,
                &mut app,
                RunnerConfig::default(),
                &mut events,
                &clock,
                #[cfg(feature = "graphics")]
                None,
                FailureInjection(Some(FailureStage::PanicAfterFirstDraw)),
            )
        }));
        drop(terminal);
        let cleanup = session.restore();
        let payload = execution.unwrap_err();
        let resumed = panic::catch_unwind(AssertUnwindSafe(|| {
            resume_original_panic_after_close(&mut app, cleanup, payload);
        }));
        assert!(resumed.is_err());
        assert_eq!(app.closes, 1);
    }

    #[test]
    fn service_error_restores_before_close_and_preserves_primary_and_cleanup() {
        let ops = Arc::new(FakeTerminalOps::default());
        let session = restore_session(OutputTarget::Stdout, &ops);
        perform_setup(&session, FailureInjection::default()).unwrap();
        ops.clear_calls();
        let clock = ManualClock::new();
        let mut events = ScriptedEvents::new(clock.clone(), []);
        let mut app = FakeApp::new(clock.clone(), Duration::MAX);
        app.close_ops = Some(Arc::clone(&ops));
        app.fail_service = Some("service broke".to_string());
        app.fail_close = Some("close broke".to_string());
        let mut terminal = Terminal::new(TestBackend::new(80, 8)).unwrap();

        let primary = run_loop(
            &mut terminal,
            &mut app,
            RunnerConfig {
                max_poll: Duration::from_millis(1),
                ..RunnerConfig::default()
            },
            &mut events,
            &clock,
            #[cfg(feature = "graphics")]
            None,
            FailureInjection::default(),
        )
        .unwrap_err();
        drop(terminal);
        let cleanup = session.restore();
        let error = finish_after_restore(&mut app, Some(primary), cleanup).unwrap_err();

        assert_eq!(
            error.primary_message(),
            "application service: service broke"
        );
        assert_eq!(error.cleanup_errors(), ["application close: close broke"]);
        assert_eq!(app.services, 1);
        assert_eq!(app.closes, 1);
    }

    #[test]
    fn zero_config_limits_normalize_to_progress_safe_minimums() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::MAX);
        let mut events = ScriptedEvents::new(clock, [timed(1, key('q'))]);
        let config = RunnerConfig {
            max_poll: Duration::ZERO,
            max_immediate_events: 0,
            ..RunnerConfig::default()
        };

        run_script(&mut app, &mut events, config).unwrap();

        assert_eq!(events.timeouts.first(), Some(&Duration::from_millis(1)));
        assert_eq!(app.steps, 0);
    }

    #[test]
    fn setup_prearms_each_mutation_and_restores_every_partial_failure() {
        struct Case {
            failure_operation: &'static str,
            primary: &'static str,
            restore_calls: &'static [&'static str],
        }
        let cases = [
            Case {
                failure_operation: "raw_enabled",
                primary: "query raw mode: injected raw_enabled failure",
                restore_calls: &[],
            },
            Case {
                failure_operation: "enable_raw",
                primary: "enable raw mode: injected enable_raw failure",
                restore_calls: &["disable_raw"],
            },
            Case {
                failure_operation: "enter_alternate:stdout",
                primary: "enter alternate screen: injected enter_alternate:stdout failure",
                restore_calls: &["leave_alternate:stdout", "disable_raw"],
            },
            Case {
                failure_operation: "hide_cursor:stdout",
                primary: "hide cursor: injected hide_cursor:stdout failure",
                restore_calls: &[
                    "show_cursor:stdout",
                    "leave_alternate:stdout",
                    "disable_raw",
                ],
            },
            Case {
                failure_operation: "flush:stdout",
                primary: "flush terminal setup: injected flush:stdout failure",
                restore_calls: &[
                    "show_cursor:stdout",
                    "leave_alternate:stdout",
                    "disable_raw",
                ],
            },
        ];

        for case in cases {
            let ops = Arc::new(FakeTerminalOps::default());
            ops.fail(case.failure_operation, 1);
            let session = restore_session(OutputTarget::Stdout, &ops);

            let error = perform_setup(&session, FailureInjection::default()).unwrap_err();
            assert_eq!(error, case.primary, "case {}", case.failure_operation);
            let before_restore = ops.calls().len();
            assert!(session.restore().is_empty());
            let calls = ops.calls();
            assert_eq!(
                &calls[before_restore..],
                case.restore_calls,
                "case {}",
                case.failure_operation
            );
            assert_eq!(session.pending(), 0);
        }
    }

    #[test]
    fn injected_setup_and_terminal_creation_failures_restore_all_armed_stages() {
        let cases = [
            (
                FailureStage::AfterRaw,
                vec!["disable_raw"],
                "injected terminal failure at after_raw",
            ),
            (
                FailureStage::AfterAlternate,
                vec![
                    "show_cursor:stdout",
                    "leave_alternate:stdout",
                    "disable_raw",
                ],
                "injected terminal failure at after_alternate",
            ),
        ];
        for (stage, expected_restore, expected_error) in cases {
            let ops = Arc::new(FakeTerminalOps::default());
            let session = restore_session(OutputTarget::Stdout, &ops);
            let error = perform_setup(&session, FailureInjection(Some(stage))).unwrap_err();
            assert_eq!(error, expected_error);
            let before_restore = ops.calls().len();
            assert!(session.restore().is_empty());
            assert_eq!(&ops.calls()[before_restore..], expected_restore);
        }

        for stage in [None, Some(FailureStage::AfterTerminal)] {
            let ops = Arc::new(FakeTerminalOps::default());
            let session = restore_session(OutputTarget::Stdout, &ops);
            perform_setup(&session, FailureInjection::default()).unwrap();
            let primary = match stage {
                None => finish_terminal_new::<(), _>(Err("constructor broke")).unwrap_err(),
                Some(stage) => FailureInjection(Some(stage))
                    .fail(FailureStage::AfterTerminal)
                    .unwrap_err(),
            };
            assert!(primary.contains(if stage.is_none() {
                "create terminal"
            } else {
                "after_terminal"
            }));
            let before_restore = ops.calls().len();
            assert!(session.restore().is_empty());
            assert_eq!(
                &ops.calls()[before_restore..],
                [
                    "show_cursor:stdout",
                    "leave_alternate:stdout",
                    "disable_raw"
                ]
            );
        }
    }

    #[test]
    fn preexisting_raw_mode_is_preserved_and_output_target_is_exact() {
        for target in [OutputTarget::Stdout, OutputTarget::Stderr] {
            let ops = Arc::new(FakeTerminalOps::with_raw_enabled(true));
            let session = restore_session(target, &ops);
            perform_setup(&session, FailureInjection::default()).unwrap();
            assert!(session.restore().is_empty());
            let calls = ops.calls();
            assert!(!calls.iter().any(|call| call == "enable_raw"));
            assert!(!calls.iter().any(|call| call == "disable_raw"));
            assert!(calls
                .iter()
                .any(|call| call == &format!("enter_alternate:{}", target.as_str())));
            assert!(calls
                .iter()
                .any(|call| call == &format!("show_cursor:{}", target.as_str())));
            assert!(!calls.iter().any(|call| {
                (target == OutputTarget::Stdout && call.contains("stderr"))
                    || (target == OutputTarget::Stderr && call.contains("stdout"))
            }));
        }
    }

    #[test]
    fn restore_attempts_every_stage_and_retries_only_failures() {
        let ops = Arc::new(FakeTerminalOps::default());
        let session = restore_session(OutputTarget::Stdout, &ops);
        session.arm(RAW_RESTORE_NEEDED | ALTERNATE_RESTORE_NEEDED | CURSOR_RESTORE_NEEDED);
        for operation in [
            "show_cursor:stdout",
            "leave_alternate:stdout",
            "disable_raw",
        ] {
            ops.fail(operation, 1);
        }

        assert_eq!(
            session.restore(),
            [
                "show cursor: injected show_cursor:stdout failure",
                "leave alternate screen: injected leave_alternate:stdout failure",
                "disable raw mode: injected disable_raw failure",
            ]
        );
        assert_eq!(
            session.pending(),
            RAW_RESTORE_NEEDED | ALTERNATE_RESTORE_NEEDED | CURSOR_RESTORE_NEEDED
        );

        ops.clear_calls();
        assert!(session.restore().is_empty());
        assert_eq!(
            ops.calls(),
            [
                "show_cursor:stdout",
                "leave_alternate:stdout",
                "disable_raw"
            ]
        );
        assert_eq!(session.pending(), 0);
        assert_eq!(
            session.take_cleanup_errors(),
            [
                "show cursor: injected show_cursor:stdout failure",
                "leave alternate screen: injected leave_alternate:stdout failure",
                "disable raw mode: injected disable_raw failure",
            ]
        );

        ops.clear_calls();
        assert!(session.restore().is_empty());
        assert!(ops.calls().is_empty());
    }

    #[test]
    fn hook_and_drop_restore_failures_remain_available_for_exact_aggregation() {
        let ops = Arc::new(FakeTerminalOps::default());
        let state = Arc::new(restore_session(OutputTarget::Stdout, &ops));
        state.arm(RAW_RESTORE_NEEDED);
        ops.fail("disable_raw", 1);
        let registry = Mutex::new(Some(Arc::clone(&state)));

        restore_registered_then(&registry, || {});
        assert!(state.restore().is_empty());
        assert_eq!(
            state.take_cleanup_errors(),
            ["disable raw mode: injected disable_raw failure"]
        );

        let ops = Arc::new(FakeTerminalOps::default());
        let state = Arc::new(restore_session(OutputTarget::Stdout, &ops));
        state.arm(RAW_RESTORE_NEEDED);
        ops.fail("disable_raw", 2);
        let registry: &'static ActiveRegistry =
            Box::leak(Box::new(Mutex::new(Some(Arc::clone(&state)))));
        let session = TerminalSession {
            state: Arc::clone(&state),
            registry,
        };
        assert_eq!(
            session.restore(),
            ["disable raw mode: injected disable_raw failure"]
        );
        drop(session);
        assert!(lock_recover(registry).is_none());
        assert_eq!(
            state.take_cleanup_errors(),
            [
                "disable raw mode: injected disable_raw failure",
                "disable raw mode: injected disable_raw failure"
            ]
        );
    }

    #[test]
    fn registered_restore_finishes_before_continuation_and_unlocks_registry() {
        let ops = Arc::new(FakeTerminalOps::default());
        let state = Arc::new(restore_session(OutputTarget::Stdout, &ops));
        state.arm(RAW_RESTORE_NEEDED | ALTERNATE_RESTORE_NEEDED | CURSOR_RESTORE_NEEDED);
        let registry = Mutex::new(Some(Arc::clone(&state)));
        restore_registered_then(&registry, || {
            lock_recover(&registry).take();
            ops.call("previous_hook").unwrap();
        });

        assert_eq!(
            ops.calls(),
            [
                "show_cursor:stdout",
                "leave_alternate:stdout",
                "disable_raw",
                "previous_hook"
            ]
        );
        assert!(lock_recover(&registry).is_none());
    }

    #[test]
    fn panic_hook_restores_only_on_owner_thread_and_always_chains() {
        let ops = Arc::new(FakeTerminalOps::default());
        let state = Arc::new(restore_session(OutputTarget::Stdout, &ops));
        state.arm(RAW_RESTORE_NEEDED);
        let registry = Mutex::new(Some(Arc::clone(&state)));

        thread::scope(|scope| {
            let ops = Arc::clone(&ops);
            let registry = &registry;
            scope
                .spawn(move || {
                    restore_registered_on_owner_thread_then(registry, || {
                        ops.call("previous_hook:worker").unwrap();
                    });
                })
                .join()
                .unwrap();
        });

        assert_eq!(ops.calls(), ["previous_hook:worker"]);
        assert_eq!(state.pending(), RAW_RESTORE_NEEDED);

        restore_registered_on_owner_thread_then(&registry, || {
            ops.call("previous_hook:owner").unwrap();
        });
        assert_eq!(
            ops.calls(),
            ["previous_hook:worker", "disable_raw", "previous_hook:owner"]
        );
        assert_eq!(state.pending(), 0);
    }

    #[test]
    fn unregister_is_identity_safe_and_hook_installer_is_permanent_once() {
        let ops = Arc::new(FakeTerminalOps::default());
        let first = Arc::new(restore_session(OutputTarget::Stdout, &ops));
        let second = Arc::new(restore_session(OutputTarget::Stderr, &ops));
        let registry = Mutex::new(Some(Arc::clone(&second)));
        unregister_session(&registry, &first);
        assert!(lock_recover(&registry)
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, &second)));
        unregister_session(&registry, &second);
        assert!(lock_recover(&registry).is_none());

        let cell = OnceLock::new();
        let installs = AtomicUsize::new(0);
        install_once(&cell, || {
            installs.fetch_add(1, AtomicOrdering::SeqCst);
        });
        install_once(&cell, || {
            installs.fetch_add(1, AtomicOrdering::SeqCst);
        });
        assert_eq!(installs.load(AtomicOrdering::SeqCst), 1);
    }

    #[test]
    fn validation_and_failure_injection_reject_before_terminal_mutation() {
        assert!(validate_terminal_matrix(true, true, "stdout").is_ok());
        for (stdin, output) in [(false, false), (false, true), (true, false)] {
            let error = validate_terminal_matrix(stdin, output, "stderr").unwrap_err();
            assert_eq!(
                error.primary_message(),
                "interactive terminal viewing requires stdin and stderr to be terminals"
            );
            assert!(error.cleanup_errors().is_empty());
        }

        let values = [
            ("after_raw", FailureStage::AfterRaw),
            ("after_alternate", FailureStage::AfterAlternate),
            ("after_terminal", FailureStage::AfterTerminal),
            ("after_first_draw", FailureStage::AfterFirstDraw),
            ("panic_after_first_draw", FailureStage::PanicAfterFirstDraw),
        ];
        assert_eq!(
            FailureInjection::parse(None).unwrap(),
            FailureInjection(None)
        );
        for (value, stage) in values {
            assert_eq!(
                FailureInjection::parse(Some(value)).unwrap(),
                FailureInjection(Some(stage))
            );
        }
        assert_eq!(
            FailureInjection::parse(Some("mystery")).unwrap_err(),
            "unknown GYMNASIUM_TUI_TEST_FAIL_AT value 'mystery'"
        );
    }

    #[cfg(feature = "graphics")]
    struct SentinelGraphicsDetector<'a> {
        stdout: &'a mut Vec<u8>,
        succeeds: bool,
    }

    #[cfg(feature = "graphics")]
    impl GraphicsDetector for SentinelGraphicsDetector<'_> {
        fn detect(&mut self) -> Result<Picker, String> {
            self.stdout.extend_from_slice(b"graphics-query");
            self.succeeds
                .then(Picker::halfblocks)
                .ok_or_else(|| "query failed".to_string())
        }
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn default_stdout_graphics_configuration_leaves_detector_bytes_empty() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock, Duration::from_millis(10));
        let mut stdout = Vec::new();
        let mut detector = SentinelGraphicsDetector {
            stdout: &mut stdout,
            succeeds: true,
        };

        let session = configure_graphics(&mut app, OutputTarget::Stdout, &mut detector).unwrap();

        assert!(session.is_none());
        assert_eq!(stdout, Vec::<u8>::new());
        assert_eq!(app.graphics_configurations, [false]);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn stderr_graphics_configuration_leaves_stdout_byte_exact_empty() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock, Duration::from_millis(10));
        app.wants_graphics = true;
        let mut stdout = Vec::new();
        let mut detector = SentinelGraphicsDetector {
            stdout: &mut stdout,
            succeeds: true,
        };

        let session = configure_graphics(&mut app, OutputTarget::Stderr, &mut detector).unwrap();

        assert!(session.is_none());
        assert_eq!(stdout, Vec::<u8>::new());
        assert_eq!(app.graphics_configurations, [false]);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn stdout_queries_once_and_detection_failure_selects_portable_fallback() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        app.wants_graphics = true;
        let mut successful_stdout = Vec::new();
        let mut successful = SentinelGraphicsDetector {
            stdout: &mut successful_stdout,
            succeeds: true,
        };
        let session = configure_graphics(&mut app, OutputTarget::Stdout, &mut successful).unwrap();
        assert!(session.is_some());
        assert_eq!(successful_stdout, b"graphics-query");
        assert_eq!(app.graphics_configurations, [true]);
        drop(session);

        let mut failed_stdout = Vec::new();
        let mut failed = SentinelGraphicsDetector {
            stdout: &mut failed_stdout,
            succeeds: false,
        };
        let fallback = configure_graphics(&mut app, OutputTarget::Stdout, &mut failed).unwrap();
        assert!(fallback.is_none());
        assert_eq!(failed_stdout, b"graphics-query");
        assert_eq!(app.graphics_configurations, [true, false]);
    }

    #[test]
    fn cleanup_aggregation_preserves_primary_order_and_closes_once() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock, Duration::from_millis(10));
        app.fail_close = Some("close broke".to_string());
        let result = finish_after_restore(
            &mut app,
            Some("loop broke".to_string()),
            vec![
                "show cursor: broke".to_string(),
                "disable raw mode: broke".to_string(),
            ],
        )
        .unwrap_err();

        assert_eq!(app.closes, 1);
        assert_eq!(result.primary_message(), "loop broke");
        assert_eq!(
            result.cleanup_errors(),
            [
                "show cursor: broke",
                "disable raw mode: broke",
                "application close: close broke"
            ]
        );
        assert_eq!(
            result.to_string(),
            "loop broke; cleanup errors: show cursor: broke | disable raw mode: broke | \
             application close: close broke"
        );

        let cleanup_only =
            finish_result(None, vec!["leave alternate screen: broke".to_string()]).unwrap_err();
        assert_eq!(cleanup_only.primary_message(), "terminal cleanup failed");
    }

    #[test]
    fn original_execution_panic_survives_a_close_panic() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock, Duration::from_millis(10));
        app.panic_close = true;
        let payload: Box<dyn std::any::Any + Send> = Box::new("original panic".to_string());

        let caught = panic::catch_unwind(AssertUnwindSafe(|| {
            resume_original_panic_after_close(&mut app, Vec::new(), payload);
        }))
        .unwrap_err();

        assert_eq!(
            caught.downcast_ref::<String>().map(String::as_str),
            Some("original panic")
        );
        assert_eq!(app.closes, 1);
    }

    /// Captured span list: one `(span name, fields)` entry per created span.
    type CapturedSpans = Vec<(String, BTreeMap<String, String>)>;

    /// Telemetry schema test: minimal capturing subscriber recording every
    /// span's name and fields exactly as emitted.
    #[derive(Clone, Default)]
    struct SpanRecorder {
        state: Arc<Mutex<CapturedSpans>>,
    }

    struct SpanFieldMap<'a>(&'a mut BTreeMap<String, String>);

    impl tracing::field::Visit for SpanFieldMap<'_> {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
            self.0
                .insert(field.name().to_string(), format!("{value:?}"));
        }

        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
            self.0.insert(field.name().to_string(), value.to_string());
        }
    }

    impl tracing::Subscriber for SpanRecorder {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            let mut state = lock_recover(&self.state);
            let mut fields = BTreeMap::new();
            span.record(&mut SpanFieldMap(&mut fields));
            state.push((span.metadata().name().to_string(), fields));
            tracing::span::Id::from_u64(state.len() as u64)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, _event: &tracing::Event<'_>) {}

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    #[test]
    fn session_lifecycle_span_records_run_correlation_and_schema_version() {
        let recorder = SpanRecorder::default();
        let state = Arc::clone(&recorder.state);
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock, Duration::from_millis(10));

        // A non-terminal stdio matrix fails the terminal contract before any
        // terminal mutation; the lifecycle span is still entered, and the
        // mandatory error stays on the Result path independent of telemetry.
        let result = tracing::subscriber::with_default(recorder, || {
            run_entry(
                &mut app,
                RunnerConfig::default(),
                OutputTarget::Stdout,
                false,
                false,
                BufWriter::new(Vec::new()),
            )
        });
        let error = result.unwrap_err();
        assert!(
            error
                .primary_message()
                .contains("requires stdin and stdout to be terminals"),
            "mandatory error must be returned, not only traced: {error}"
        );
        assert_eq!(app.closes, 1);

        let spans = lock_recover(&state);
        let (_, fields) = spans
            .iter()
            .find(|(name, _)| name == "gymnasium.tui.session")
            .expect("terminal session must open its lifecycle span");
        let run_id = fields
            .get(gymnasium::telemetry::RUN_ID_FIELD)
            .unwrap_or_else(|| panic!("session span must record a run ID; got {fields:?}"));
        assert_eq!(run_id.len(), 32, "run ID must be 32 hex digits: {run_id}");
        assert!(
            run_id
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "run ID must be lowercase hex: {run_id}"
        );
        assert_eq!(
            fields.get(gymnasium::telemetry::TELEMETRY_SCHEMA_FIELD),
            Some(&gymnasium::telemetry::TELEMETRY_SCHEMA_VERSION.to_string()),
            "session span must record the schema version; got {fields:?}"
        );
        for (field, expected) in [
            ("output", "stdout"),
            ("mode", "scalar"),
            ("tile_count", "2"),
        ] {
            assert_eq!(
                fields.get(field).map(String::as_str),
                Some(expected),
                "required session field '{field}' on {fields:?}"
            );
        }
        for forbidden in gymnasium::telemetry::FORBIDDEN_TELEMETRY_FIELDS {
            assert!(
                !fields.contains_key(*forbidden),
                "transition payload field '{forbidden}' must never appear on the session span"
            );
        }
    }
}
