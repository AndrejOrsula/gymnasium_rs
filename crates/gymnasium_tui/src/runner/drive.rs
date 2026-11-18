//! The deterministic event/draw loop (bounded input drain, service, deadline
//! pacing) and the run entries/finishers that order setup → loop → restore →
//! app close so the primary error always outranks cleanup errors.

use std::any::Any;
use std::io::{self, BufWriter, IsTerminal, Write};
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gymnasium::telemetry;
use gymnasium::telemetry::RunId;
use ratatui::Terminal;
use ratatui::backend::Backend;
use ratatui::crossterm::event::{self, Event};
#[cfg(feature = "graphics")]
use ratatui_image::picker::Picker;

use super::session::{
    FailureInjection, FailureStage, OutputTarget, RealTerminalOps, SESSION_LOCK, TerminalOps,
    TerminalSession, TerminalStatus,
};
use super::{RunnerConfig, RunnerError, RunnerState, TerminalApp, input, render, session};
use crate::Pacer;
#[cfg(feature = "graphics")]
use crate::graphics::GraphicsSession;

pub(super) trait Clock {
    fn now(&self) -> Instant;
}

pub(super) trait EventSource {
    fn poll(&mut self, timeout: Duration) -> Result<bool, String>;
    fn read(&mut self) -> Result<Event, String>;
}

pub(super) fn run_loop<B, A, E, C>(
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
    render::draw_terminal(terminal, app, &state)?;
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
                if !quit_requested && let Some(action) = input::action_for_event(event) {
                    let effect = input::apply_action(app, &mut state, action)
                        .map_err(|error| format!("application action: {error}"))?;
                    if effect.should_reschedule() {
                        reanchor_pacer(&mut pacer, &mut pending_deadline, app, &state, clock.now());
                    }
                    if effect.should_step() {
                        render::draw_terminal(terminal, app, &state)?;
                        redraw = false;
                    } else if effect.should_redraw() {
                        redraw = true;
                    }
                    if effect.should_quit() {
                        quit_requested = true;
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
            render::draw_terminal(terminal, app, &state)?;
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
            .map_or(max_poll, |deadline| deadline.saturating_duration_since(now))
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

/// Runs a terminal app on stdout.
///
/// # Errors
///
/// Returns a [`RunnerError`] whose [`primary_message`](RunnerError::primary_message)
/// names the first failure:
///
/// - stdin or stdout is not a terminal (see
///   [`validate_stdout_terminal`](super::validate_stdout_terminal));
/// - terminal setup failed (raw mode, alternate screen, cursor, flush, or
///   backend creation), or a draw, input poll, or input read failed;
/// - in debug builds only, `GYMNASIUM_TUI_TEST_FAIL_AT` holds an unknown
///   stage or non-UTF-8 value, or requests an injected failure;
/// - an application callback failed, as described on each fallible
///   [`TerminalApp`] method, including graphics setup or teardown with the
///   `graphics` feature.
///
/// Terminal-restore failures and a failed [`TerminalApp::close`] are listed in
/// [`RunnerError::cleanup_errors`]; when they are the only failures the primary
/// message is `terminal cleanup failed`. The app is closed exactly once, unless
/// [`TerminalApp::mode`] or [`TerminalApp::tile_count`] panics while the session's
/// tracing span is created, before any cleanup is armed.
///
/// # Panics
///
/// Propagates panics from the app's callbacks. A panic during the session
/// resumes with its original payload after the terminal is restored and the
/// app is closed. In debug builds,
/// `GYMNASIUM_TUI_TEST_FAIL_AT=panic_after_first_draw` panics deliberately.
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
///
/// # Errors
///
/// Same as [`run_stdout`], except that the terminal check is on stdin and
/// stderr (see [`validate_stderr_terminal`](super::validate_stderr_terminal))
/// and graphics protocol negotiation is never attempted: with the `graphics`
/// feature, `TerminalApp::configure_graphics` only receives `None`.
///
/// # Panics
///
/// Same as [`run_stdout`].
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
        run_id = %RunId::generate(),
        telemetry_schema = telemetry::TELEMETRY_SCHEMA_VERSION,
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
    if let Err(error) = session::validate_terminal_matrix(
        TerminalStatus {
            stdin_is_terminal,
            output_is_terminal,
        },
        target.as_str(),
    ) {
        tracing::warn!(error = %error, "terminal contract validation failed");
        return finish_before_session(app, error.primary);
    }

    let _session_guard = super::super::event::lock_recover(&SESSION_LOCK);
    session::install_panic_hook();
    if let Err(primary) = session::install_termination_signal_handler() {
        tracing::warn!(error = %primary, "terminal termination signal handling setup failed");
        return finish_before_session(app, primary);
    }
    let ops: Arc<dyn TerminalOps> = Arc::new(RealTerminalOps);
    let session = match TerminalSession::activate(target, ops) {
        Ok(session) => session,
        Err(primary) => {
            tracing::warn!(error = %primary, "terminal session activation failed");
            return finish_before_session(app, primary);
        }
    };
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        let mut terminal = session::setup_terminal(writer, &session.state, failure)?;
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
        Ok(execution) => {
            let result = finish_after_restore(app, execution.err(), cleanup);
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
    payload: Box<dyn Any + Send>,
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
    use std::collections::BTreeMap;
    use std::fmt;
    use std::sync::Mutex;

    use field::Visit;
    use ratatui::backend::TestBackend;
    use span::{Attributes, Record};
    use tracing::{Metadata, Subscriber, field, span, subscriber};

    use super::super::test_support;
    use super::super::test_support::{
        FakeApp, FakeTerminalOps, ManualClock, RestoreAwareApp, ScriptedEvents,
    };
    use super::*;

    #[test]
    fn loop_draws_before_step_and_polls_before_reading() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events =
            ScriptedEvents::new(clock, [test_support::timed(0, test_support::key('q'))]);

        test_support::run_script(&mut app, &mut events, RunnerConfig::default())
            .expect("scripted runner loop completes successfully");

        assert_eq!(app.renders.get(), 1);
        assert_eq!(app.steps, 0);
        assert_eq!(app.services, 1);
        assert_eq!(events.calls, ["poll", "read", "poll"]);
    }

    #[test]
    fn quit_drains_bounded_input_and_suppresses_later_actions() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(
            clock,
            [
                test_support::timed(10, test_support::key('q')),
                test_support::timed(10, test_support::key('+')),
            ],
        );

        test_support::run_script(&mut app, &mut events, RunnerConfig::default())
            .expect("scripted runner completes successfully");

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
            [
                test_support::timed(0, test_support::key(' ')),
                test_support::timed(0, test_support::key('q')),
                test_support::timed(0, test_support::key('.')),
            ],
        );

        test_support::run_script(&mut app, &mut events, RunnerConfig::default())
            .expect("scripted runner completes successfully");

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
        let mut events = ScriptedEvents::new(
            clock,
            [
                test_support::timed(0, test_support::key(' ')),
                test_support::timed(25, test_support::key('q')),
            ],
        );
        let config = RunnerConfig {
            max_poll: Duration::from_millis(10),
            ..RunnerConfig::default()
        };

        test_support::run_script(&mut app, &mut events, config)
            .expect("scripted runner completes successfully");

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
        let mut events = ScriptedEvents::new(
            clock,
            [
                test_support::timed(10, test_support::key('+')),
                test_support::timed(11, test_support::key('q')),
            ],
        );

        test_support::run_script(&mut app, &mut events, RunnerConfig::default())
            .expect("scripted runner completes successfully");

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
                test_support::timed(0, Event::FocusGained),
                test_support::timed(0, Event::FocusGained),
                test_support::timed(0, Event::FocusGained),
                test_support::timed(1, test_support::key('q')),
            ],
        );
        let config = RunnerConfig {
            max_immediate_events: 3,
            ..RunnerConfig::default()
        };

        test_support::run_script(&mut app, &mut events, config)
            .expect("scripted runner completes successfully");

        assert_eq!(app.services, 2);
        assert_eq!(app.calls, ["service", "service"]);
    }

    #[test]
    fn service_redraw_false_does_not_add_a_draw() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::MAX);
        let mut events =
            ScriptedEvents::new(clock, [test_support::timed(2, test_support::key('q'))]);
        let config = RunnerConfig {
            max_poll: Duration::from_millis(1),
            ..RunnerConfig::default()
        };

        test_support::run_script(&mut app, &mut events, config)
            .expect("scripted runner completes successfully");

        assert_eq!(app.services, 2);
        assert_eq!(app.renders.get(), 1);
    }

    #[test]
    fn predeadline_input_does_not_advance_absolute_deadline() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(
            clock,
            [
                test_support::timed(5, Event::FocusGained),
                test_support::timed(21, test_support::key('q')),
            ],
        );

        test_support::run_script(&mut app, &mut events, RunnerConfig::default())
            .expect("scripted runner completes successfully");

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
            [
                test_support::timed(0, test_support::key(' ')),
                test_support::timed(20, test_support::key('.')),
                test_support::timed(40, test_support::key('q')),
            ],
        );

        test_support::run_script(&mut app, &mut events, RunnerConfig::default())
            .expect("scripted runner completes successfully");

        assert_eq!(app.step_times, [Duration::from_millis(20)]);
        assert_eq!(app.renders.get(), 3);
    }

    #[test]
    fn resume_and_speed_changes_reanchor_from_input_time() {
        let clock = ManualClock::new();
        let mut resumed = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut resume_events = ScriptedEvents::new(
            clock,
            [
                test_support::timed(5, test_support::key(' ')),
                test_support::timed(50, test_support::key(' ')),
                test_support::timed(61, test_support::key('q')),
            ],
        );
        test_support::run_script(&mut resumed, &mut resume_events, RunnerConfig::default())
            .expect("scripted runner completes successfully");
        assert_eq!(resumed.step_times, [Duration::from_millis(60)]);

        let clock = ManualClock::new();
        let mut faster = FakeApp::new(clock.clone(), Duration::from_millis(20));
        let mut speed_events = ScriptedEvents::new(
            clock,
            [
                test_support::timed(5, test_support::key(']')),
                test_support::timed(16, test_support::key('q')),
            ],
        );
        test_support::run_script(&mut faster, &mut speed_events, RunnerConfig::default())
            .expect("scripted runner completes successfully");
        assert_eq!(faster.step_times, [Duration::from_millis(15)]);
    }

    #[test]
    fn resize_redraws_without_stepping() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(
            clock,
            [
                test_support::timed(0, Event::Resize(90, 30)),
                test_support::timed(1, test_support::key('q')),
            ],
        );

        test_support::run_script(&mut app, &mut events, RunnerConfig::default())
            .expect("scripted runner completes successfully");

        assert_eq!(app.renders.get(), 2);
        assert_eq!(app.steps, 0);
    }

    #[test]
    fn bounded_drain_services_deadline_under_busy_input() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut script = Vec::new();
        for _ in 0..100 {
            script.push(test_support::timed(0, Event::FocusGained));
        }
        script.push(test_support::timed(100, test_support::key('q')));
        let mut events = ScriptedEvents::new(clock, script);
        events.read_cost = Duration::from_millis(1);
        let config = RunnerConfig {
            max_immediate_events: 64,
            ..RunnerConfig::default()
        };

        test_support::run_script(&mut app, &mut events, config)
            .expect("scripted runner completes successfully");

        assert_eq!(app.step_times.first(), Some(&Duration::from_millis(64)));
    }

    #[test]
    fn repeated_speed_keys_at_upper_bound_do_not_starve_due_step() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(40));
        let mut script = Vec::new();
        for _ in 0..100 {
            script.push(test_support::timed(0, test_support::key(']')));
        }
        script.push(test_support::timed(100, test_support::key('q')));
        let mut events = ScriptedEvents::new(clock, script);
        events.read_cost = Duration::from_millis(1);
        let config = RunnerConfig {
            max_immediate_events: 64,
            ..RunnerConfig::default()
        };

        test_support::run_script(&mut app, &mut events, config)
            .expect("scripted runner completes successfully");

        assert_eq!(app.step_times, [Duration::from_millis(64)]);
    }

    #[test]
    fn step_overrun_reanchors_without_catchup_burst() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        app.step_work = Duration::from_millis(15);
        let mut events =
            ScriptedEvents::new(clock, [test_support::timed(51, test_support::key('q'))]);

        test_support::run_script(&mut app, &mut events, RunnerConfig::default())
            .expect("scripted runner completes successfully");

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
            test_support::run_script(&mut app, &mut events, RunnerConfig::default()).unwrap_err(),
            "terminal input poll: poll broke"
        );

        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events =
            ScriptedEvents::new(clock, [test_support::timed(0, test_support::key('q'))]);
        events.fail_read = Some("read broke".to_string());
        assert_eq!(
            test_support::run_script(&mut app, &mut events, RunnerConfig::default()).unwrap_err(),
            "terminal input read: read broke"
        );

        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        app.fail_step = Some("step broke".to_string());
        let mut events =
            ScriptedEvents::new(clock, [test_support::timed(11, test_support::key('q'))]);
        assert_eq!(
            test_support::run_script(&mut app, &mut events, RunnerConfig::default()).unwrap_err(),
            "application step: step broke"
        );
    }

    #[test]
    fn post_draw_failure_and_panic_stages_fire_before_event_polling() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(
            clock.clone(),
            [test_support::timed(0, test_support::key('q'))],
        );
        let backend = TestBackend::new(80, 8);
        let mut terminal = Terminal::new(backend).expect("test terminal backend initializes");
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
        assert_eq!(events.calls, [] as [&str; 0]);

        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock.clone(), Duration::from_millis(10));
        let mut events = ScriptedEvents::new(
            clock.clone(),
            [test_support::timed(0, test_support::key('q'))],
        );
        let backend = TestBackend::new(80, 8);
        let mut terminal = Terminal::new(backend).expect("test terminal is created successfully");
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
        assert_eq!(events.calls, [] as [&str; 0]);
    }

    #[test]
    fn post_draw_error_and_panic_restore_before_closing_application() {
        let ops = Arc::new(FakeTerminalOps::default());
        let session = test_support::restore_session(OutputTarget::Stdout, &ops);
        session::perform_setup(&session, FailureInjection::default())
            .expect("test terminal session setup succeeds");
        ops.clear_calls();
        let clock = ManualClock::new();
        let mut events = ScriptedEvents::new(
            clock.clone(),
            [test_support::timed(0, test_support::key('q'))],
        );
        let mut app = RestoreAwareApp::new(Arc::clone(&ops));
        let mut terminal =
            Terminal::new(TestBackend::new(80, 8)).expect("test terminal is created successfully");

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
        let session = test_support::restore_session(OutputTarget::Stdout, &ops);
        session::perform_setup(&session, FailureInjection::default())
            .expect("test terminal setup completes successfully");
        ops.clear_calls();
        let clock = ManualClock::new();
        let mut events = ScriptedEvents::new(
            clock.clone(),
            [test_support::timed(0, test_support::key('q'))],
        );
        let mut app = RestoreAwareApp::new(Arc::clone(&ops));
        let mut terminal =
            Terminal::new(TestBackend::new(80, 8)).expect("test terminal is created successfully");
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
        let session = test_support::restore_session(OutputTarget::Stdout, &ops);
        session::perform_setup(&session, FailureInjection::default())
            .expect("test terminal setup completes successfully");
        ops.clear_calls();
        let clock = ManualClock::new();
        let mut events = ScriptedEvents::new(clock.clone(), []);
        let mut app = FakeApp::new(clock.clone(), Duration::MAX);
        app.close_ops = Some(Arc::clone(&ops));
        app.fail_service = Some("service broke".to_string());
        app.fail_close = Some("close broke".to_string());
        let mut terminal =
            Terminal::new(TestBackend::new(80, 8)).expect("test terminal is created successfully");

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
        let mut events =
            ScriptedEvents::new(clock, [test_support::timed(1, test_support::key('q'))]);
        let config = RunnerConfig {
            max_poll: Duration::ZERO,
            max_immediate_events: 0,
            ..RunnerConfig::default()
        };

        test_support::run_script(&mut app, &mut events, config)
            .expect("scripted runner completes successfully");

        assert_eq!(events.timeouts.first(), Some(&Duration::from_millis(1)));
        assert_eq!(app.steps, 0);
    }

    #[cfg(feature = "graphics")]
    struct SentinelGraphicsDetector<'output> {
        stdout: &'output mut Vec<u8>,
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

        let session = configure_graphics(&mut app, OutputTarget::Stdout, &mut detector)
            .expect("graphics configuration handles the successful detector response");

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

        let session = configure_graphics(&mut app, OutputTarget::Stderr, &mut detector)
            .expect("graphics setup completes successfully");

        assert!(session.is_none());
        assert_eq!(stdout, Vec::<u8>::new());
        assert_eq!(app.graphics_configurations, [false]);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn stdout_queries_once_and_detection_failure_selects_portable_fallback() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock, Duration::from_millis(10));
        app.wants_graphics = true;
        let mut successful_stdout = Vec::new();
        let mut successful = SentinelGraphicsDetector {
            stdout: &mut successful_stdout,
            succeeds: true,
        };
        let session = configure_graphics(&mut app, OutputTarget::Stdout, &mut successful)
            .expect("graphics setup completes successfully");
        assert!(session.is_some());
        assert_eq!(successful_stdout, b"graphics-query");
        assert_eq!(app.graphics_configurations, [true]);
        drop(session);

        let mut failed_stdout = Vec::new();
        let mut failed = SentinelGraphicsDetector {
            stdout: &mut failed_stdout,
            succeeds: false,
        };
        let fallback = configure_graphics(&mut app, OutputTarget::Stdout, &mut failed)
            .expect("graphics setup completes successfully");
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
        let payload: Box<dyn Any + Send> = Box::new("original panic".to_string());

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

    /// Telemetry schema test: minimal capturing subscriber recording
    /// every span's name and fields exactly as emitted.
    #[derive(Clone, Default)]
    struct SpanRecorder {
        state: Arc<Mutex<CapturedSpans>>,
    }

    struct SpanFieldMap<'fields>(&'fields mut BTreeMap<String, String>);

    impl Visit for SpanFieldMap<'_> {
        fn record_debug(&mut self, field: &field::Field, value: &dyn fmt::Debug) {
            self.0
                .insert(field.name().to_string(), format!("{value:?}"));
        }

        fn record_str(&mut self, field: &field::Field, value: &str) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_u64(&mut self, field: &field::Field, value: u64) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_i64(&mut self, field: &field::Field, value: i64) {
            self.0.insert(field.name().to_string(), value.to_string());
        }
    }

    impl Subscriber for SpanRecorder {
        fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, span: &Attributes<'_>) -> span::Id {
            let mut state = super::super::super::event::lock_recover(&self.state);
            let mut fields = BTreeMap::new();
            span.record(&mut SpanFieldMap(&mut fields));
            state.push((span.metadata().name().to_string(), fields));
            span::Id::from_u64(state.len() as u64)
        }

        fn record(&self, _span: &span::Id, _values: &Record<'_>) {}

        fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

        fn event(&self, _event: &tracing::Event<'_>) {}

        fn enter(&self, _span: &span::Id) {}

        fn exit(&self, _span: &span::Id) {}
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
        let result = subscriber::with_default(recorder, || {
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

        let spans = super::super::super::event::lock_recover(&state);
        let (_, fields) = spans
            .iter()
            .find(|(name, _)| name == "gymnasium.tui.session")
            .expect("terminal session must open its lifecycle span");
        let run_id = fields
            .get(telemetry::RUN_ID_FIELD)
            .unwrap_or_else(|| panic!("session span must record a run ID; got {fields:?}"));
        assert_eq!(run_id.len(), 32, "run ID must be 32 hex digits: {run_id}");
        assert!(
            run_id
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "run ID must be lowercase hex: {run_id}"
        );
        assert_eq!(
            fields.get(telemetry::TELEMETRY_SCHEMA_FIELD),
            Some(&telemetry::TELEMETRY_SCHEMA_VERSION.to_string()),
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
        for forbidden in telemetry::FORBIDDEN_TELEMETRY_FIELDS {
            assert!(
                !fields.contains_key(*forbidden),
                "transition payload field '{forbidden}' must never appear on the session span"
            );
        }
    }
}
