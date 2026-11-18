//! Terminal session/restore state machine: raw-mode, alternate-screen, and
//! cursor arming with at-most-once restore per stage, the process-wide
//! active-session registry behind the chained panic hook, stdio TTY-contract
//! validation, and staged failure injection.

#[cfg(unix)]
use std::ffi::c_int;
use std::fmt::Display;
use std::io::{self, BufWriter, IsTerminal, Write};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, ThreadId};
use std::{env, mem, panic, process};

use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::crossterm::cursor::{Hide, Show};
use ratatui::crossterm::terminal::{self, EnterAlternateScreen, LeaveAlternateScreen};
use ratatui::crossterm::{Command, ExecutableCommand};

#[cfg(unix)]
use signal_hook::consts::signal;
#[cfg(unix)]
use signal_hook::low_level;

use super::RunnerError;
use crate::event;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FailureStage {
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
pub(super) struct FailureInjection(pub(super) Option<FailureStage>);

impl FailureInjection {
    #[cfg(any(debug_assertions, test))]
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

    pub(super) fn fail(self, stage: FailureStage) -> Result<(), String> {
        if self.0 == Some(stage) && stage != FailureStage::PanicAfterFirstDraw {
            Err(format!("injected terminal failure at {}", stage.as_str()))
        } else {
            Ok(())
        }
    }

    pub(super) fn panic_if_requested(self, stage: FailureStage) {
        assert!(
            self.0 != Some(stage),
            "injected terminal panic at {}",
            stage.as_str()
        );
    }

    #[cfg(debug_assertions)]
    pub(super) fn from_process_environment() -> Result<Self, String> {
        match env::var("GYMNASIUM_TUI_TEST_FAIL_AT") {
            Ok(value) => Self::parse(Some(&value)),
            Err(env::VarError::NotPresent) => Self::parse(None),
            Err(env::VarError::NotUnicode(_)) => {
                Err("GYMNASIUM_TUI_TEST_FAIL_AT must contain valid UTF-8".to_string())
            }
        }
    }

    #[cfg(not(debug_assertions))]
    #[expect(
        clippy::unnecessary_wraps,
        reason = "Keep the same fallible interface as debug builds while ignoring test injection"
    )]
    pub(super) fn from_process_environment() -> Result<Self, String> {
        Ok(Self::default())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum OutputTarget {
    Stdout,
    Stderr,
}

impl OutputTarget {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Stdout => "stdout",
            Self::Stderr => "stderr",
        }
    }
}

pub(super) trait TerminalOps: Send + Sync {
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
pub(super) struct RealTerminalOps;

impl TerminalOps for RealTerminalOps {
    fn raw_enabled(&self) -> Result<bool, String> {
        terminal::is_raw_mode_enabled().map_err(|error| error.to_string())
    }

    fn enable_raw(&self) -> Result<(), String> {
        terminal::enable_raw_mode().map_err(|error| error.to_string())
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
        terminal::disable_raw_mode().map_err(|error| error.to_string())
    }
}

fn execute_target<C>(target: OutputTarget, command: C, flush: bool) -> Result<(), String>
where
    C: Command,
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
    C: Command,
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

pub(super) struct RestoreSession {
    target: OutputTarget,
    owner_thread: ThreadId,
    stages: AtomicU8,
    ops: Arc<dyn TerminalOps>,
    terminal_operations: Mutex<()>,
    cleanup_errors: Mutex<Vec<String>>,
}

impl RestoreSession {
    pub(super) fn new(target: OutputTarget, ops: Arc<dyn TerminalOps>) -> Self {
        Self {
            target,
            owner_thread: thread::current().id(),
            stages: AtomicU8::new(0),
            ops,
            terminal_operations: Mutex::new(()),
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

    #[must_use]
    pub(super) fn restore(&self) -> Vec<String> {
        // Keep signal-driven cleanup from racing setup or normal restoration.
        // The panic hook runs on the owner thread while setup may already hold
        // this lock, so that path must restore directly during unwinding.
        let _operations = if self.owns_current_thread() && thread::panicking() {
            None
        } else {
            Some(event::lock_recover(&self.terminal_operations))
        };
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
        event::lock_recover(&self.cleanup_errors).extend(errors.iter().cloned());
        errors
    }

    #[must_use]
    pub(super) fn take_cleanup_errors(&self) -> Vec<String> {
        mem::take(&mut *event::lock_recover(&self.cleanup_errors))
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

pub(super) static SESSION_LOCK: Mutex<()> = Mutex::new(());
static ACTIVE_SESSION: ActiveRegistry = Mutex::new(None);
static HOOK_INSTALLED: OnceLock<()> = OnceLock::new();
#[cfg(unix)]
static TERMINATION_SIGNALS_INSTALLED: OnceLock<Result<(), String>> = OnceLock::new();

/// Signals whose default action terminates the process while the terminal is in raw mode. Raw
/// mode delivers a typed Ctrl-C as a key press, so SIGINT here only comes from outside (for
/// example `kill -INT`); it still must restore the terminal before the default action runs.
#[cfg(unix)]
const TERMINATION_SIGNALS: [c_int; 3] = [signal::SIGHUP, signal::SIGINT, signal::SIGTERM];

pub(super) struct TerminalSession {
    pub(super) state: Arc<RestoreSession>,
    registry: &'static ActiveRegistry,
}

impl TerminalSession {
    pub(super) fn activate(
        target: OutputTarget,
        ops: Arc<dyn TerminalOps>,
    ) -> Result<Self, String> {
        let state = Arc::new(RestoreSession::new(target, ops));
        let mut active = event::lock_recover(&ACTIVE_SESSION);
        if active.is_some() {
            return Err("another terminal restore session is already active".to_string());
        }
        *active = Some(Arc::clone(&state));
        Ok(Self {
            state,
            registry: &ACTIVE_SESSION,
        })
    }

    #[must_use]
    pub(super) fn restore(&self) -> Vec<String> {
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
    let mut active = event::lock_recover(registry);
    if active
        .as_ref()
        .is_some_and(|current| Arc::ptr_eq(current, state))
    {
        *active = None;
    }
}

fn install_once(cell: &OnceLock<()>, install: impl FnOnce()) {
    cell.get_or_init(install);
}

#[cfg(unix)]
pub(super) fn install_termination_signal_handler() -> Result<(), String> {
    TERMINATION_SIGNALS_INSTALLED
        .get_or_init(|| {
            use signal_hook::iterator::Signals;

            let mut signals = Signals::new(TERMINATION_SIGNALS)
                .map_err(|error| format!("register terminal termination signals: {error}"))?;
            thread::Builder::new()
                .name("gymnasium-tui-signals".to_string())
                .spawn(move || {
                    for signal in signals.forever() {
                        restore_registered_then(&ACTIVE_SESSION, || {
                            if let Err(error) = low_level::emulate_default_handler(signal) {
                                tracing::error!(
                                    signal,
                                    error = %error,
                                    "failed to restore default termination signal behavior"
                                );
                                process::exit(128 + signal);
                            }
                        });
                    }
                })
                .map_err(|error| format!("start terminal termination signal listener: {error}"))?;
            Ok(())
        })
        .clone()
}

#[cfg(not(unix))]
pub(super) fn install_termination_signal_handler() -> Result<(), String> {
    Ok(())
}

pub(super) fn install_panic_hook() {
    install_once(&HOOK_INSTALLED, || {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            restore_registered_on_owner_thread_then(&ACTIVE_SESSION, || previous(info));
        }));
    });
}

fn restore_registered_on_owner_thread_then(registry: &ActiveRegistry, continuation: impl FnOnce()) {
    let active = event::lock_recover(registry).clone();
    if let Some(active) = active.filter(|active| active.owns_current_thread()) {
        let _ = active.restore();
    }
    continuation();
}

/// Restore the registered session from any thread, then continue. The Unix termination-signal
/// listener uses it; elsewhere only the tests do.
#[cfg(any(test, unix))]
fn restore_registered_then(registry: &ActiveRegistry, continuation: impl FnOnce()) {
    let active = event::lock_recover(registry).clone();
    if let Some(active) = active {
        let _ = active.restore();
    }
    continuation();
}

pub(super) fn perform_setup(
    state: &RestoreSession,
    failure: FailureInjection,
) -> Result<(), String> {
    let _operations = event::lock_recover(&state.terminal_operations);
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

pub(super) fn setup_terminal<W>(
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

/// Validates the stdin/stdout TTY contract without mutating terminal state.
///
/// # Errors
///
/// Returns a [`RunnerError`] with no cleanup errors if stdin or stdout is not
/// a terminal.
pub fn validate_stdout_terminal() -> Result<(), RunnerError> {
    validate_terminal_matrix(
        TerminalStatus {
            stdin_is_terminal: io::stdin().is_terminal(),
            output_is_terminal: io::stdout().is_terminal(),
        },
        "stdout",
    )
}

/// Validates the stdin/stderr TTY contract without consulting stdout.
///
/// # Errors
///
/// Returns a [`RunnerError`] with no cleanup errors if stdin or stderr is not
/// a terminal.
pub fn validate_stderr_terminal() -> Result<(), RunnerError> {
    validate_terminal_matrix(
        TerminalStatus {
            stdin_is_terminal: io::stdin().is_terminal(),
            output_is_terminal: io::stderr().is_terminal(),
        },
        "stderr",
    )
}

/// Terminal status of the input and selected output streams.
#[derive(Clone, Copy, Debug)]
pub(super) struct TerminalStatus {
    pub(super) stdin_is_terminal: bool,
    pub(super) output_is_terminal: bool,
}

pub(super) fn validate_terminal_matrix(
    status: TerminalStatus,
    output_name: &str,
) -> Result<(), RunnerError> {
    if status.stdin_is_terminal && status.output_is_terminal {
        Ok(())
    } else {
        Err(RunnerError::primary(format!(
            "interactive terminal viewing requires stdin and {output_name} to be terminals"
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    use signal_hook::consts;

    use super::super::test_support::{self, FakeTerminalOps};
    use super::*;

    #[cfg(unix)]
    #[test]
    fn termination_signals_include_sigint_sighup_and_sigterm() {
        use signal_hook::consts::signal::{SIGHUP, SIGINT, SIGTERM};

        for signal in [SIGHUP, SIGINT, SIGTERM] {
            assert!(
                TERMINATION_SIGNALS.contains(&signal),
                "signal {signal} must restore the terminal before its default action"
            );
        }
        for signal in TERMINATION_SIGNALS {
            assert!(
                !consts::FORBIDDEN.contains(&signal),
                "signal {signal} cannot be registered"
            );
        }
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
            let session = test_support::restore_session(OutputTarget::Stdout, &ops);

            let error = perform_setup(&session, FailureInjection::default()).unwrap_err();
            assert_eq!(error, case.primary, "case {}", case.failure_operation);
            let before_restore = ops.calls().len();
            assert_eq!(session.restore(), [] as [String; 0]);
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
            let session = test_support::restore_session(OutputTarget::Stdout, &ops);
            let error = perform_setup(&session, FailureInjection(Some(stage))).unwrap_err();
            assert_eq!(error, expected_error);
            let before_restore = ops.calls().len();
            assert_eq!(session.restore(), [] as [String; 0]);
            assert_eq!(&ops.calls()[before_restore..], expected_restore);
        }

        for stage in [None, Some(FailureStage::AfterTerminal)] {
            let ops = Arc::new(FakeTerminalOps::default());
            let session = test_support::restore_session(OutputTarget::Stdout, &ops);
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
            assert_eq!(session.restore(), [] as [String; 0]);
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
            let session = test_support::restore_session(target, &ops);
            perform_setup(&session, FailureInjection::default()).unwrap();
            assert_eq!(session.restore(), [] as [String; 0]);
            let calls = ops.calls();
            assert!(!calls.iter().any(|call| call == "enable_raw"));
            assert!(!calls.iter().any(|call| call == "disable_raw"));
            assert!(
                calls
                    .iter()
                    .any(|call| call == &format!("enter_alternate:{}", target.as_str()))
            );
            assert!(
                calls
                    .iter()
                    .any(|call| call == &format!("show_cursor:{}", target.as_str()))
            );
            assert!(!calls.iter().any(|call| {
                (target == OutputTarget::Stdout && call.contains("stderr"))
                    || (target == OutputTarget::Stderr && call.contains("stdout"))
            }));
        }
    }

    #[test]
    fn restore_attempts_every_stage_and_retries_only_failures() {
        let ops = Arc::new(FakeTerminalOps::default());
        let session = test_support::restore_session(OutputTarget::Stdout, &ops);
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
        assert_eq!(session.restore(), [] as [String; 0]);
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
        assert_eq!(session.restore(), [] as [String; 0]);
        assert_eq!(ops.calls(), [] as [String; 0]);
    }

    #[test]
    fn hook_and_drop_restore_failures_remain_available_for_exact_aggregation() {
        let ops = Arc::new(FakeTerminalOps::default());
        let state = Arc::new(test_support::restore_session(OutputTarget::Stdout, &ops));
        state.arm(RAW_RESTORE_NEEDED);
        ops.fail("disable_raw", 1);
        let registry = Mutex::new(Some(Arc::clone(&state)));

        restore_registered_then(&registry, || {});
        assert_eq!(state.restore(), [] as [String; 0]);
        assert_eq!(
            state.take_cleanup_errors(),
            ["disable raw mode: injected disable_raw failure"]
        );

        let ops = Arc::new(FakeTerminalOps::default());
        let state = Arc::new(test_support::restore_session(OutputTarget::Stdout, &ops));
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
        assert!(event::lock_recover(registry).is_none());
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
        let state = Arc::new(test_support::restore_session(OutputTarget::Stdout, &ops));
        state.arm(RAW_RESTORE_NEEDED | ALTERNATE_RESTORE_NEEDED | CURSOR_RESTORE_NEEDED);
        let registry = Mutex::new(Some(Arc::clone(&state)));
        restore_registered_then(&registry, || {
            event::lock_recover(&registry).take();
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
        assert!(event::lock_recover(&registry).is_none());
    }

    #[test]
    fn panic_hook_restores_only_on_owner_thread_and_always_chains() {
        let ops = Arc::new(FakeTerminalOps::default());
        let state = Arc::new(test_support::restore_session(OutputTarget::Stdout, &ops));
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
        let first = Arc::new(test_support::restore_session(OutputTarget::Stdout, &ops));
        let second = Arc::new(test_support::restore_session(OutputTarget::Stderr, &ops));
        let registry = Mutex::new(Some(Arc::clone(&second)));
        unregister_session(&registry, &first);
        assert!(
            event::lock_recover(&registry)
                .as_ref()
                .is_some_and(|active| Arc::ptr_eq(active, &second))
        );
        unregister_session(&registry, &second);
        assert!(event::lock_recover(&registry).is_none());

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
        assert!(
            validate_terminal_matrix(
                TerminalStatus {
                    stdin_is_terminal: true,
                    output_is_terminal: true
                },
                "stdout"
            )
            .is_ok()
        );
        for (stdin, output) in [(false, false), (false, true), (true, false)] {
            let error = validate_terminal_matrix(
                TerminalStatus {
                    stdin_is_terminal: stdin,
                    output_is_terminal: output,
                },
                "stderr",
            )
            .unwrap_err();
            assert_eq!(
                error.primary_message(),
                "interactive terminal viewing requires stdin and stderr to be terminals"
            );
            assert_eq!(error.cleanup_errors(), [] as [String; 0]);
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
}
