//! End-to-end checks for dashboard terminal restoration and producer shutdown.

use std::any::Any;
use std::env;
use std::error::Error;
#[cfg(unix)]
use std::ffi::CStr;
use std::ffi::OsString;
use std::io;
use std::io::{Read, Write};
use std::process;
use std::str;
use std::sync::{self, Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use gymnasium_tui::RunnerConfig;
use gymnasium_tui::runner::{self, DashboardApp};
use portable_pty::{
    Child, CommandBuilder, ExitStatus as PtyExitStatus, MasterPty, PtySize, native_pty_system,
};

const TEST_NAME: &str = "dashboard_pty_restores_terminal_and_closes_producer";
const CHILD_ENV: &str = "GYMNASIUM_DASHBOARD_PTY_CHILD";
const CAPTURE_LIMIT: usize = 4 * 1024 * 1024;
const WAIT_TIMEOUT: Duration = Duration::from_secs(8);
const PTY_SIZE: PtySize = PtySize {
    rows: 30,
    cols: 120,
    pixel_width: 0,
    pixel_height: 0,
};
const ALT_ENTER: &[u8] = b"\x1b[?1049h";
const ALT_LEAVE: &[u8] = b"\x1b[?1049l";
const CURSOR_HIDE: &[u8] = b"\x1b[?25l";
const CURSOR_SHOW: &[u8] = b"\x1b[?25h";
const DASHBOARD_TITLE: &[u8] = b"CartPole random policy";
const PROGRESS_TITLE: &[u8] = b"progress";
const TILE_STATUS: &[u8] = b"r=";
const DROP_PREFIX: &[u8] = b"telemetry dropped=";
const METRIC_HISTORY: &[u8] = b"metric=episode_return";
const EPISODE_HISTORIES: [&[u8]; 3] = [
    b"episode=terminated",
    b"episode=truncated",
    b"episode=terminated+truncated",
];
const SHUTDOWN_MARKER: &[u8] = b"dashboard shutdown: producer joined; environment closed";

#[derive(Default)]
struct CaptureState {
    bytes: Vec<u8>,
    eof: bool,
    error: Option<String>,
    overflowed: bool,
}

#[derive(Default)]
struct Capture {
    state: Mutex<CaptureState>,
    changed: Condvar,
}

impl Capture {
    fn lock(&self) -> MutexGuard<'_, CaptureState> {
        self.state
            .lock()
            .unwrap_or_else(sync::PoisonError::into_inner)
    }

    fn snapshot(&self) -> Vec<u8> {
        self.lock().bytes.clone()
    }

    fn record(&self, chunk: &[u8]) {
        let mut state = self.lock();
        let remaining = CAPTURE_LIMIT.saturating_sub(state.bytes.len());
        state
            .bytes
            .extend_from_slice(&chunk[..chunk.len().min(remaining)]);
        if chunk.len() > remaining {
            state.overflowed = true;
        }
        drop(state);
        self.changed.notify_all();
    }

    fn finish_eof(&self) {
        self.lock().eof = true;
        self.changed.notify_all();
    }

    fn finish_error(&self, error: impl Into<String>) {
        self.lock().error = Some(error.into());
        self.changed.notify_all();
    }

    fn wait_for_readiness(&self, timeout: Duration) -> u64 {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            if contains_bytes(&state.bytes, DASHBOARD_TITLE)
                && contains_bytes(&state.bytes, PROGRESS_TITLE)
                && contains_bytes(&state.bytes, TILE_STATUS)
                && contains_bytes(&state.bytes, METRIC_HISTORY)
                && has_episode_history(&state.bytes)
                && let Some(dropped) = positive_drop_count(&state.bytes)
            {
                return dropped;
            }
            capture_must_continue(&state, "waiting for dashboard readiness");
            let now = Instant::now();
            assert!(
                now < deadline,
                "timed out after {timeout:?} waiting for dashboard title, progress pane, producer \
                 status, metric history, episode history, and positive drop count; {}",
                capture_diagnostic(&state)
            );
            let waited = self
                .changed
                .wait_timeout(state, deadline.saturating_duration_since(now));
            let (next, _) = waited.unwrap_or_else(sync::PoisonError::into_inner);
            state = next;
        }
    }

    fn wait_for_eof(&self, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            if state.overflowed {
                return Err(format!(
                    "PTY capture overflowed before EOF; {}",
                    capture_diagnostic(&state)
                ));
            }
            if let Some(error) = &state.error {
                return Err(format!(
                    "PTY reader failed before EOF: {error}; {}",
                    capture_diagnostic(&state)
                ));
            }
            if state.eof {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(format!(
                    "timed out after {timeout:?} waiting for PTY EOF; {}",
                    capture_diagnostic(&state)
                ));
            }
            let waited = self
                .changed
                .wait_timeout(state, deadline.saturating_duration_since(now));
            let (next, _) = waited.unwrap_or_else(sync::PoisonError::into_inner);
            state = next;
        }
    }
}

fn capture_must_continue(state: &CaptureState, context: &str) {
    assert!(
        !state.overflowed,
        "PTY capture overflowed while {context}; {}",
        capture_diagnostic(state)
    );
    if let Some(error) = &state.error {
        panic!(
            "PTY reader failed while {context}: {error}; {}",
            capture_diagnostic(state)
        );
    }
    assert!(
        !state.eof,
        "PTY reached EOF while {context}; {}",
        capture_diagnostic(state)
    );
}

fn capture_diagnostic(state: &CaptureState) -> String {
    let start = state.bytes.len().saturating_sub(4096);
    let head_end = state.bytes.len().min(4096);
    format!(
        "len={} eof={} overflow={} error={:?} title={} progress={} status={} metric={} episode={} \
         drop={:?} head={} tail={}",
        state.bytes.len(),
        state.eof,
        state.overflowed,
        state.error,
        contains_bytes(&state.bytes, DASHBOARD_TITLE),
        contains_bytes(&state.bytes, PROGRESS_TITLE),
        contains_bytes(&state.bytes, TILE_STATUS),
        contains_bytes(&state.bytes, METRIC_HISTORY),
        has_episode_history(&state.bytes),
        positive_drop_count(&state.bytes),
        escape_bytes(&state.bytes[..head_end]),
        escape_bytes(&state.bytes[start..])
    )
}

fn escape_bytes(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .flat_map(char::escape_default)
        .collect()
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    needle.is_empty()
        || haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

fn has_episode_history(bytes: &[u8]) -> bool {
    EPISODE_HISTORIES
        .iter()
        .any(|marker| contains_bytes(bytes, marker))
}

fn positive_drop_count(bytes: &[u8]) -> Option<u64> {
    let mut cursor = 0;
    while let Some(offset) = bytes[cursor..]
        .windows(DROP_PREFIX.len())
        .position(|window| window == DROP_PREFIX)
    {
        let digits_start = cursor + offset + DROP_PREFIX.len();
        let digits_end = bytes[digits_start..]
            .iter()
            .position(|byte| !byte.is_ascii_digit())
            .map_or(bytes.len(), |length| digits_start + length);
        if digits_end > digits_start {
            let dropped = str::from_utf8(&bytes[digits_start..digits_end])
                .ok()
                .and_then(|value| value.parse::<u64>().ok());
            if dropped.is_some_and(|value| value > 0) {
                return dropped;
            }
        }
        cursor = digits_end.max(digits_start.saturating_add(1));
    }
    None
}

fn drain_pty(mut reader: Box<dyn Read + Send>, capture: Arc<Capture>) {
    let mut chunk = [0_u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => {
                capture.finish_eof();
                return;
            }
            Ok(count) => capture.record(&chunk[..count]),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) if pty_close_is_eof(&error) => {
                capture.finish_eof();
                return;
            }
            Err(error) => {
                capture.finish_error(error.to_string());
                return;
            }
        }
    }
}

fn pty_close_is_eof(error: &io::Error) -> bool {
    if matches!(
        error.kind(),
        io::ErrorKind::UnexpectedEof | io::ErrorKind::BrokenPipe
    ) {
        return true;
    }
    #[cfg(unix)]
    {
        // Unix PTY masters conventionally report EIO after the final slave closes.
        error.raw_os_error() == Some(5)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

#[cfg(unix)]
type TermiosAssertion = Box<dyn Fn(&dyn MasterPty)>;

struct PtyHarness {
    master: Option<Box<dyn MasterPty + Send>>,
    writer: Option<Box<dyn Write + Send>>,
    child: Option<Box<dyn Child + Send + Sync>>,
    capture: Arc<Capture>,
    reader: Option<JoinHandle<()>>,
    #[cfg(unix)]
    assert_termios: TermiosAssertion,
}

impl PtyHarness {
    fn spawn() -> Self {
        let pair = native_pty_system()
            .openpty(PTY_SIZE)
            .expect("failed to create dashboard PTY");
        #[cfg(unix)]
        let initial_termios = pair
            .master
            .get_termios()
            .expect("PTY should expose termios before child spawn");
        let reader = pair
            .master
            .try_clone_reader()
            .expect("failed to clone dashboard PTY reader");

        let executable = env::current_exe().expect("current PTY test executable");
        let mut command = CommandBuilder::new(executable);
        command.env(CHILD_ENV, "1");
        command.env("TERM", "xterm-256color");
        let child = pair
            .slave
            .spawn_command(command)
            .expect("failed to spawn dashboard PTY child");
        drop(pair.slave);
        let writer = pair
            .master
            .take_writer()
            .expect("failed to take dashboard PTY writer");

        let capture = Arc::new(Capture::default());
        let reader_capture = Arc::clone(&capture);
        let reader = thread::spawn(move || drain_pty(reader, reader_capture));
        #[cfg(unix)]
        let assert_termios: TermiosAssertion = Box::new(move |master| {
            let restored = master
                .get_termios()
                .expect("PTY should expose termios after child exit");
            assert_eq!(
                restored, initial_termios,
                "dashboard child must restore exact PTY termios state"
            );
        });

        Self {
            master: Some(pair.master),
            writer: Some(writer),
            child: Some(child),
            capture,
            reader: Some(reader),
            #[cfg(unix)]
            assert_termios,
        }
    }

    fn send(&mut self, input: &[u8]) {
        let writer = self.writer.as_mut().expect("PTY writer is available");
        writer.write_all(input).expect("failed to write PTY input");
        writer.flush().expect("failed to flush PTY input");
    }

    #[cfg(unix)]
    fn signal_child(&mut self, signal: libc::c_int) {
        let pid = self
            .child
            .as_ref()
            .expect("PTY child is available")
            .process_id()
            .expect("PTY child exposes its process ID");
        let pid = libc::pid_t::try_from(pid).expect("PTY child process ID fits pid_t");
        // SAFETY: pid is the live child process owned by this PTY harness. portable-pty 0.9.0
        // exposes Child::kill without a signal argument, so libc::kill is required to send the
        // requested SIGTERM, SIGHUP or SIGINT signal.
        let result = unsafe { libc::kill(pid, signal) };
        assert_eq!(result, 0, "failed to send signal {signal} to PTY child");
    }

    fn wait_for_child_exit(&mut self, timeout: Duration) -> Result<PtyExitStatus, String> {
        let deadline = Instant::now() + timeout;
        loop {
            let result = self
                .child
                .as_mut()
                .expect("PTY child is available")
                .try_wait();
            match result {
                Ok(Some(status)) => {
                    self.child.take();
                    return Ok(status);
                }
                Ok(None) => {}
                Err(error) => {
                    return Err(format!(
                        "failed to poll PTY child: {error}; {}",
                        capture_diagnostic(&self.capture.lock())
                    ));
                }
            }
            if Instant::now() >= deadline {
                let child = self.child.as_mut().expect("PTY child is available");
                let kill_error = child.kill().err();
                let reap_result = child.wait();
                self.child.take();
                return Err(format!(
                    "PTY child did not exit within {timeout:?}; kill={kill_error:?}; \
                     reap={reap_result:?}; {}",
                    capture_diagnostic(&self.capture.lock())
                ));
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn finish(&mut self) -> PtyExitStatus {
        let child_result = self.wait_for_child_exit(WAIT_TIMEOUT);
        #[cfg(unix)]
        if child_result.is_ok() {
            (self.assert_termios)(
                self.master
                    .as_deref()
                    .expect("PTY master remains open for termios comparison"),
            );
        }
        self.writer.take();
        self.master.take();
        let eof_result = self.capture.wait_for_eof(WAIT_TIMEOUT);
        let reader_result = self
            .reader
            .take()
            .expect("PTY reader thread is available")
            .join();

        if let Err(payload) = reader_result {
            panic!(
                "PTY reader thread panicked: {}",
                panic_message(payload.as_ref())
            );
        }
        if let Err(error) = eof_result {
            panic!("{error}");
        }
        child_result.unwrap_or_else(|error| panic!("{error}"))
    }
}

impl Drop for PtyHarness {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let running = child.try_wait().ok().flatten().is_none();
            if running {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
        self.child.take();
        self.writer.take();
        self.master.take();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_string())
}

fn count_bytes(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() {
        return 0;
    }
    haystack
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

fn first_byte_offset(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn last_byte_offset(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .rposition(|window| window == needle)
}

fn run_parent_test() {
    let mut harness = PtyHarness::spawn();
    let capture = Arc::clone(&harness.capture);
    let dropped = capture.wait_for_readiness(WAIT_TIMEOUT);
    assert!(dropped > 0, "readiness requires a positive drop count");

    harness.send(b"q");
    let status = harness.finish();
    let output = capture.snapshot();
    assert!(
        status.success(),
        "dashboard PTY child status: {status}; output={}",
        escape_bytes(&output)
    );
    assert_eq!(
        count_bytes(&output, ALT_ENTER),
        1,
        "alternate screen must be entered exactly once; output={}",
        escape_bytes(&output)
    );
    assert_eq!(
        count_bytes(&output, ALT_LEAVE),
        1,
        "alternate screen must be left exactly once; output={}",
        escape_bytes(&output)
    );
    assert_eq!(
        count_bytes(&output, SHUTDOWN_MARKER),
        1,
        "shutdown marker must be emitted exactly once; output={}",
        escape_bytes(&output)
    );

    let enter = first_byte_offset(&output, ALT_ENTER).expect("alternate enter should exist");
    let title = first_byte_offset(&output, DASHBOARD_TITLE).expect("dashboard title should exist");
    let first_hide = first_byte_offset(&output, CURSOR_HIDE).expect("cursor hide should exist");
    let last_hide = last_byte_offset(&output, CURSOR_HIDE).expect("cursor hide should exist");
    let first_show = first_byte_offset(&output, CURSOR_SHOW).expect("cursor show should exist");
    let leave = last_byte_offset(&output, ALT_LEAVE).expect("alternate leave should exist");
    let marker = first_byte_offset(&output, SHUTDOWN_MARKER).expect("shutdown marker should exist");
    assert!(
        enter < first_hide
            && first_hide <= last_hide
            && last_hide < first_show
            && first_show < leave,
        "terminal lifecycle must enter, finish hiding, show, then leave; output={}",
        escape_bytes(&output)
    );
    assert!(
        enter < title && title < leave,
        "dashboard must render inside alternate screen; output={}",
        escape_bytes(&output)
    );
    assert!(
        leave < marker,
        "joined/closed marker must follow alternate-screen restoration; output={}",
        escape_bytes(&output)
    );
    assert!(
        positive_drop_count(&output).is_some_and(|value| value > 0),
        "dashboard must visibly report a nonzero drop count; output={}",
        escape_bytes(&output)
    );
    assert!(
        contains_bytes(&output, METRIC_HISTORY),
        "dashboard must visibly report live metric history; output={}",
        escape_bytes(&output)
    );
    assert!(
        has_episode_history(&output),
        "dashboard must visibly report an actual episode outcome; output={}",
        escape_bytes(&output)
    );

    #[cfg(unix)]
    {
        run_termination_signal_test(libc::SIGTERM, "SIGTERM");
        run_termination_signal_test(libc::SIGHUP, "SIGHUP");
        run_termination_signal_test(libc::SIGINT, "SIGINT");
    }
}

#[cfg(unix)]
fn run_termination_signal_test(signal: libc::c_int, name: &str) {
    let mut harness = PtyHarness::spawn();
    harness.capture.wait_for_readiness(WAIT_TIMEOUT);
    harness.signal_child(signal);
    let status = harness.finish();
    let output = harness.capture.snapshot();
    let expected = signal_description(signal);
    assert_eq!(
        status.signal(),
        Some(expected.as_str()),
        "{name} should retain its default signal termination; status={status:?}"
    );
    assert_eq!(
        count_bytes(&output, ALT_ENTER),
        1,
        "{name} child should enter alternate screen once; output={}",
        escape_bytes(&output)
    );
    assert_eq!(
        count_bytes(&output, ALT_LEAVE),
        1,
        "{name} child should leave alternate screen once; output={}",
        escape_bytes(&output)
    );
    assert!(
        contains_bytes(&output, CURSOR_SHOW),
        "{name} child should restore cursor; output={}",
        escape_bytes(&output)
    );
}

/// The description `portable-pty` reports for a child ended by `signal` (its `strsignal` text).
#[cfg(unix)]
fn signal_description(signal: libc::c_int) -> String {
    // SAFETY: `strsignal` accepts any signal number and returns null or a pointer to a
    // NUL-terminated description, which is copied out below before any other `strsignal` call.
    // portable-pty's Unix ExitStatus conversion uses this description, so it matches the status
    // text produced for the child signal.
    let description = unsafe { libc::strsignal(signal) };
    assert!(
        !description.is_null(),
        "strsignal has no description for {signal}"
    );
    // SAFETY: a non-null `strsignal` result points to a valid NUL-terminated string.
    unsafe { CStr::from_ptr(description) }
        .to_string_lossy()
        .into_owned()
}

#[derive(Default)]
struct HarnessSelection {
    exact: bool,
    list: bool,
    ignored_only: bool,
    filters: Vec<String>,
    skips: Vec<String>,
}

impl HarnessSelection {
    fn parse(args: &[OsString]) -> Self {
        let mut selection = Self::default();
        let mut index = 0;
        while index < args.len() {
            let argument = args[index].to_string_lossy();
            match argument.as_ref() {
                "--exact" => selection.exact = true,
                "--list" => selection.list = true,
                "--ignored" => selection.ignored_only = true,
                "--skip" => {
                    index = index.saturating_add(1);
                    if let Some(value) = args.get(index) {
                        selection.skips.push(value.to_string_lossy().into_owned());
                    }
                }
                "--test-threads" | "--format" | "--color" => {
                    index = index.saturating_add(1);
                }
                value if value.starts_with("--skip=") => {
                    selection.skips.push(value["--skip=".len()..].to_string());
                }
                value if value.starts_with('-') => {}
                value => selection.filters.push(value.to_string()),
            }
            index = index.saturating_add(1);
        }
        selection
    }

    fn selected(&self) -> bool {
        if self.ignored_only {
            return false;
        }
        let matches_filters = self.filters.iter().all(|filter| {
            if self.exact {
                TEST_NAME == filter
            } else {
                TEST_NAME.contains(filter)
            }
        });
        let skipped = self.skips.iter().any(|skip| TEST_NAME.contains(skip));
        matches_filters && !skipped
    }
}

fn run_parent(args: &[OsString]) {
    let selection = HarnessSelection::parse(args);
    let selected = selection.selected();
    if selection.list {
        if selected {
            println!("{TEST_NAME}: test");
        }
        return;
    }
    if !selected {
        println!("running 0 tests");
        println!();
        println!("test result: ok. 0 passed; 0 failed; 0 ignored");
        return;
    }

    println!("running 1 test");
    print!("test {TEST_NAME} ... ");
    io::stdout().flush().expect("flush custom harness status");
    run_parent_test();
    println!("ok");
    println!();
    println!("test result: ok. 1 passed; 0 failed; 0 ignored");
}

/// Runs the dashboard exactly as the `dashboard` example does, with a shorter
/// input poll, then proves the producer lifecycle finished before printing the
/// shutdown marker after terminal restoration.
fn run_pty_fixture() -> Result<(), Box<dyn Error>> {
    runner::validate_stdout_terminal()?;
    let mut app = DashboardApp::new()?;
    runner::run_stdout(
        &mut app,
        RunnerConfig {
            max_poll: Duration::from_millis(50),
            ..RunnerConfig::default()
        },
    )?;
    app.verify_shutdown()?;

    let mut stdout = io::stdout().lock();
    stdout.write_all(SHUTDOWN_MARKER)?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}

fn run_child() {
    if let Err(error) = run_pty_fixture() {
        eprintln!("dashboard PTY fixture failed: {error}");
        process::exit(1);
    }
}

fn main() {
    if env::var_os(CHILD_ENV).is_some() {
        run_child();
        return;
    }
    run_parent(&env::args_os().skip(1).collect::<Vec<_>>());
}
