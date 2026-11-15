//! Interactive view lifecycle under a real PTY: pause/step/resize, terminal restore, and failure-stage injection (harness included).

#[cfg(all(feature = "envs", feature = "ratatui"))]
use portable_pty::{
    Child, CommandBuilder, ExitStatus as PtyExitStatus, MasterPty, PtySize, native_pty_system,
};
#[cfg(all(feature = "envs", feature = "ratatui", feature = "dataset"))]
use std::fs;
#[cfg(all(feature = "envs", feature = "ratatui"))]
use std::io::{self, ErrorKind, Read, Write};
#[cfg(all(feature = "envs", feature = "ratatui"))]
use std::str;
#[cfg(all(feature = "envs", feature = "ratatui"))]
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
#[cfg(all(feature = "envs", feature = "ratatui"))]
use std::thread::{self, JoinHandle};
#[cfg(all(feature = "envs", feature = "ratatui"))]
use std::time::{Duration, Instant};

#[cfg(all(feature = "envs", feature = "ratatui"))]
const ALT_ENTER: &[u8] = b"\x1b[?1049h";
#[cfg(all(feature = "envs", feature = "ratatui"))]
const ALT_LEAVE: &[u8] = b"\x1b[?1049l";
#[cfg(all(feature = "envs", feature = "ratatui"))]
const CURSOR_HIDE: &[u8] = b"\x1b[?25l";
#[cfg(all(feature = "envs", feature = "ratatui"))]
const CURSOR_SHOW: &[u8] = b"\x1b[?25h";
#[cfg(all(feature = "envs", feature = "ratatui"))]
const CAPTURE_LIMIT: usize = 8 * 1024 * 1024;
#[cfg(all(feature = "envs", feature = "ratatui"))]
const WAIT_TIMEOUT: Duration = Duration::from_secs(8);
#[cfg(all(feature = "envs", feature = "ratatui"))]
const QUIET_PERIOD: Duration = Duration::from_millis(75);
#[cfg(all(feature = "envs", feature = "ratatui"))]
const PTY_SIZE_A: PtySize = PtySize {
    rows: 30,
    cols: 160,
    pixel_width: 0,
    pixel_height: 0,
};
#[cfg(all(feature = "envs", feature = "ratatui"))]
const PTY_SIZE_B: PtySize = PtySize {
    rows: 31,
    cols: 161,
    pixel_width: 0,
    pixel_height: 0,
};

#[cfg(all(feature = "envs", feature = "ratatui"))]
#[derive(Default)]
struct CaptureState {
    bytes: Vec<u8>,
    eof: bool,
    error: Option<String>,
    overflowed: bool,
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
#[derive(Default)]
struct Capture {
    state: Mutex<CaptureState>,
    changed: Condvar,
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
impl Capture {
    fn lock(&self) -> MutexGuard<'_, CaptureState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn mark(&self) -> usize {
        self.lock().bytes.len()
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

    fn wait_from(&self, start: usize, needle: &[u8], timeout: Duration) -> Vec<u8> {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            assert!(
                start <= state.bytes.len(),
                "capture mark {start} exceeds length {}; {}",
                state.bytes.len(),
                capture_diagnostic(&state)
            );
            if contains_bytes(&state.bytes[start..], needle) {
                return state.bytes[start..].to_vec();
            }
            capture_must_continue(&state, "waiting for PTY output");
            let now = Instant::now();
            assert!(
                now < deadline,
                "timed out after {timeout:?} waiting for {}; {}",
                escape_bytes(needle),
                capture_diagnostic(&state)
            );
            let remaining = deadline.saturating_duration_since(now);
            let waited = self.changed.wait_timeout(state, remaining);
            let (next, _) = waited.unwrap_or_else(PoisonError::into_inner);
            state = next;
        }
    }

    fn wait_for_growth(&self, start: usize, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            if state.bytes.len() > start {
                return;
            }
            capture_must_continue(&state, "waiting for PTY output growth");
            let now = Instant::now();
            assert!(
                now < deadline,
                "timed out after {timeout:?} waiting for output growth from {start}; {}",
                capture_diagnostic(&state)
            );
            let waited = self
                .changed
                .wait_timeout(state, deadline.saturating_duration_since(now));
            let (next, _) = waited.unwrap_or_else(PoisonError::into_inner);
            state = next;
        }
    }

    fn wait_quiet(&self, quiet: Duration, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut quiet_deadline = Instant::now() + quiet;
        let mut state = self.lock();
        let mut observed_len = state.bytes.len();
        loop {
            capture_must_continue(&state, "waiting for PTY output to become quiet");
            let now = Instant::now();
            if now >= quiet_deadline {
                return;
            }
            assert!(
                now < deadline,
                "timed out after {timeout:?} waiting for {quiet:?} of output quiet; {}",
                capture_diagnostic(&state)
            );
            let wait_for = quiet_deadline
                .saturating_duration_since(now)
                .min(deadline.saturating_duration_since(now));
            let waited = self.changed.wait_timeout(state, wait_for);
            let (next, _) = waited.unwrap_or_else(PoisonError::into_inner);
            state = next;
            if state.bytes.len() != observed_len {
                observed_len = state.bytes.len();
                quiet_deadline = Instant::now() + quiet;
            }
        }
    }

    fn wait_for_eof(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            assert!(
                !state.overflowed,
                "PTY capture overflowed before EOF; {}",
                capture_diagnostic(&state)
            );
            if let Some(error) = &state.error {
                panic!(
                    "PTY reader failed before EOF: {error}; {}",
                    capture_diagnostic(&state)
                );
            }
            if state.eof {
                return;
            }
            let now = Instant::now();
            assert!(
                now < deadline,
                "timed out after {timeout:?} waiting for PTY EOF; {}",
                capture_diagnostic(&state)
            );
            let waited = self
                .changed
                .wait_timeout(state, deadline.saturating_duration_since(now));
            let (next, _) = waited.unwrap_or_else(PoisonError::into_inner);
            state = next;
        }
    }
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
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

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn capture_diagnostic(state: &CaptureState) -> String {
    let start = state.bytes.len().saturating_sub(4096);
    format!(
        "len={} eof={} overflow={} error={:?} tail={}",
        state.bytes.len(),
        state.eof,
        state.overflowed,
        state.error,
        escape_bytes(&state.bytes[start..])
    )
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn escape_bytes(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .flat_map(char::escape_default)
        .collect()
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    needle.is_empty()
        || haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn drain_pty(mut reader: Box<dyn Read + Send>, capture: Arc<Capture>) {
    let mut chunk = [0_u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => {
                capture.finish_eof();
                return;
            }
            Ok(count) => capture.record(&chunk[..count]),
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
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

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn pty_close_is_eof(error: &io::Error) -> bool {
    if matches!(
        error.kind(),
        ErrorKind::UnexpectedEof | ErrorKind::BrokenPipe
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

#[cfg(all(feature = "envs", feature = "ratatui"))]
#[cfg(unix)]
type TermiosAssertion = Box<dyn Fn(&dyn MasterPty)>;

#[cfg(all(feature = "envs", feature = "ratatui"))]
struct PtyHarness {
    master: Option<Box<dyn MasterPty + Send>>,
    writer: Option<Box<dyn Write + Send>>,
    child: Option<Box<dyn Child + Send + Sync>>,
    capture: Arc<Capture>,
    reader: Option<JoinHandle<()>>,
    use_size_a: bool,
    #[cfg(unix)]
    assert_termios: TermiosAssertion,
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
impl PtyHarness {
    fn spawn(args: &[&str], failure_stage: Option<&str>) -> Self {
        let pair = native_pty_system()
            .openpty(PTY_SIZE_A)
            .expect("failed to create PTY");
        #[cfg(unix)]
        let initial_termios = pair
            .master
            .get_termios()
            .expect("PTY should expose termios before child spawn");
        let reader = pair
            .master
            .try_clone_reader()
            .expect("failed to clone PTY reader");

        let mut command = CommandBuilder::new(crate::gymnasium_binary_path());
        command.args(args);
        command.env("TERM", "xterm-256color");
        // Crossterm honors NO_COLOR even when the test selects a color mode explicitly.
        command.env_remove("NO_COLOR");
        command.env_remove("GYMNASIUM_TUI_TEST_FAIL_AT");
        if let Some(stage) = failure_stage {
            command.env("GYMNASIUM_TUI_TEST_FAIL_AT", stage);
        }
        let child = pair
            .slave
            .spawn_command(command)
            .expect("failed to spawn gymnasium under PTY");
        drop(pair.slave);
        let writer = pair
            .master
            .take_writer()
            .expect("failed to take PTY writer");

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
                "child must restore exact PTY termios state"
            );
        });

        Self {
            master: Some(pair.master),
            writer: Some(writer),
            child: Some(child),
            capture,
            reader: Some(reader),
            use_size_a: false,
            #[cfg(unix)]
            assert_termios,
        }
    }

    fn send(&mut self, input: &[u8]) {
        let writer = self.writer.as_mut().expect("PTY writer is available");
        writer.write_all(input).expect("failed to write PTY input");
        writer.flush().expect("failed to flush PTY input");
    }

    fn resize_and_capture(&mut self, needle: &[u8]) -> Vec<u8> {
        let size = if self.use_size_a {
            PTY_SIZE_A
        } else {
            PTY_SIZE_B
        };
        self.use_size_a = !self.use_size_a;
        let mark = self.capture.mark();
        let master = self.master.as_ref().expect("PTY master is available");
        master.resize(size).expect("failed to resize PTY");
        assert_eq!(
            master.get_size().expect("failed to query PTY size"),
            size,
            "PTY resize must be observable before waiting for redraw"
        );
        self.capture.wait_from(mark, needle, WAIT_TIMEOUT)
    }

    fn wait_for_child_exit(&mut self, timeout: Duration) -> PtyExitStatus {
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
                    return status;
                }
                Ok(None) => {}
                Err(error) => panic!(
                    "failed to poll PTY child: {error}; {}",
                    capture_diagnostic(&self.capture.lock())
                ),
            }
            if Instant::now() >= deadline {
                let child = self.child.as_mut().expect("PTY child is available");
                let kill_error = child.kill().err();
                let reap_result = child.wait();
                self.child.take();
                panic!(
                    "PTY child did not exit within {timeout:?}; kill={kill_error:?}; \
                     reap={reap_result:?}; {}",
                    capture_diagnostic(&self.capture.lock())
                );
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn finish(&mut self) -> PtyExitStatus {
        let status = self.wait_for_child_exit(WAIT_TIMEOUT);
        #[cfg(unix)]
        (self.assert_termios)(
            self.master
                .as_deref()
                .expect("PTY master remains open for termios comparison"),
        );
        self.writer.take();
        self.master.take();
        self.capture.wait_for_eof(WAIT_TIMEOUT);
        self.reader
            .take()
            .expect("PTY reader thread is available")
            .join()
            .expect("PTY reader thread panicked");
        status
    }
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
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

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn count_bytes(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() {
        return 0;
    }
    haystack
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn first_byte_offset(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn last_byte_offset(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .rposition(|window| window == needle)
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn assert_terminal_sequences(output: &[u8], active: bool) {
    let expected_alternate = usize::from(active);
    for (label, sequence) in [
        ("alternate enter", ALT_ENTER),
        ("alternate leave", ALT_LEAVE),
    ] {
        assert_eq!(
            count_bytes(output, sequence),
            expected_alternate,
            "{label} count mismatch; output={}",
            escape_bytes(output)
        );
    }
    if !active {
        assert_eq!(
            count_bytes(output, CURSOR_HIDE),
            0,
            "unexpected cursor hide; output={}",
            escape_bytes(output)
        );
        assert_eq!(
            count_bytes(output, CURSOR_SHOW),
            0,
            "unexpected cursor show; output={}",
            escape_bytes(output)
        );
        return;
    }

    let enter = first_byte_offset(output, ALT_ENTER).expect("alternate enter should exist");
    let first_hide = first_byte_offset(output, CURSOR_HIDE).expect("cursor hide should exist");
    let last_hide = last_byte_offset(output, CURSOR_HIDE).expect("cursor hide should exist");
    let first_show = first_byte_offset(output, CURSOR_SHOW).expect("cursor show should exist");
    let leave = last_byte_offset(output, ALT_LEAVE).expect("alternate leave should exist");
    assert!(
        enter < first_hide && last_hide < first_show && first_show < leave,
        "terminal lifecycle must enter, finish hiding, show, then leave; output={}",
        escape_bytes(output)
    );
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn parse_worker_steps(frame: &[u8], expected_count: usize) -> Vec<u64> {
    let mut steps = Vec::new();
    let mut cursor = 0;
    while let Some(offset) = frame[cursor..]
        .windows(b"step=".len())
        .position(|window| window == b"step=")
    {
        let digits_start = cursor + offset + b"step=".len();
        let digits_end = frame[digits_start..]
            .iter()
            .position(|byte| !byte.is_ascii_digit())
            .map_or(frame.len(), |length| digits_start + length);
        if digits_end > digits_start {
            let value = str::from_utf8(&frame[digits_start..digits_end])
                .expect("step value should be UTF-8 digits")
                .parse()
                .expect("step value should fit u64");
            steps.push(value);
        }
        cursor = digits_end.max(digits_start + 1);
    }
    assert_eq!(
        steps.len(),
        expected_count,
        "expected {expected_count} worker steps, got {steps:?}; frame={}",
        escape_bytes(frame)
    );
    steps
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn interactive_scalar_view_supports_pause_single_step_resize_and_tile_lifecycle_under_pty() {
    let mut harness = PtyHarness::spawn(
        &[
            "view",
            "rs/classic_control/mountain_car",
            "--interactive",
            "--count",
            "2",
            "--seed",
            "41",
        ],
        None,
    );
    let capture = Arc::clone(&harness.capture);
    capture.wait_from(0, ALT_ENTER, WAIT_TIMEOUT);
    capture.wait_from(0, b"running mode=scalar tiles=2 speed=1.00x", WAIT_TIMEOUT);

    let pause_mark = capture.mark();
    harness.send(b" ");
    capture.wait_for_growth(pause_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let baseline_frame = harness.resize_and_capture(b"paused mode=scalar tiles=2 speed=1.00x");
    let baseline_steps = parse_worker_steps(&baseline_frame, 2);

    let step_mark = capture.mark();
    harness.send(b".");
    capture.wait_for_growth(step_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let stepped_frame = harness.resize_and_capture(b"paused mode=scalar tiles=2 speed=1.00x");
    let stepped = parse_worker_steps(&stepped_frame, 2);
    assert_eq!(
        stepped,
        baseline_steps
            .iter()
            .map(|step| step + 1)
            .collect::<Vec<_>>()
    );

    let add_mark = capture.mark();
    harness.send(b"+");
    capture.wait_for_growth(add_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let added = harness.resize_and_capture(b"paused mode=scalar tiles=3 speed=1.00x");
    assert!(
        contains_bytes(&added, b"paused mode=scalar tiles=3 speed=1.00x"),
        "missing scalar add footer: {}",
        escape_bytes(&added)
    );

    let remove_mark = capture.mark();
    harness.send(b"-");
    capture.wait_for_growth(remove_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let removed = harness.resize_and_capture(b"paused mode=scalar tiles=2 speed=1.00x");
    assert_eq!(parse_worker_steps(&removed, 2), stepped);

    harness.send(b"q");
    let status = harness.finish();
    let output = capture.snapshot();
    assert!(status.success(), "scalar PTY child status: {status}");
    assert_terminal_sequences(&output, true);
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn interactive_vector_view_keeps_fixed_width_diagnostic_under_pty() {
    const DIAGNOSTIC: &[u8] = b"diagnostic=vector width is fixed at 2 for this session";

    let mut harness = PtyHarness::spawn(
        &[
            "view",
            "rs/classic_control/mountain_car",
            "--interactive",
            "--vec",
            "--count",
            "2",
            "--seed",
            "43",
        ],
        None,
    );
    let capture = Arc::clone(&harness.capture);
    capture.wait_from(0, ALT_ENTER, WAIT_TIMEOUT);
    capture.wait_from(0, b"running mode=vector tiles=2 speed=1.00x", WAIT_TIMEOUT);

    let pause_mark = capture.mark();
    harness.send(b" ");
    capture.wait_for_growth(pause_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let paused = harness.resize_and_capture(b"paused mode=vector tiles=2 speed=1.00x");
    assert!(
        !contains_bytes(&paused, b"diagnostic="),
        "vector diagnostic should start clear: {}",
        escape_bytes(&paused)
    );
    let add_mark = capture.mark();
    harness.send(b"+");
    capture.wait_for_growth(add_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let added = harness.resize_and_capture(DIAGNOSTIC);
    assert!(
        contains_bytes(&added, b"paused mode=vector tiles=2 speed=1.00x"),
        "vector width changed after add: {}",
        escape_bytes(&added)
    );

    let remove_mark = capture.mark();
    harness.send(b"-");
    capture.wait_for_growth(remove_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let frame = harness.resize_and_capture(DIAGNOSTIC);
    assert!(
        contains_bytes(&frame, b"paused mode=vector tiles=2 speed=1.00x"),
        "vector width changed unexpectedly: {}",
        escape_bytes(&frame)
    );

    harness.send(b"q");
    let status = harness.finish();
    let output = capture.snapshot();
    assert!(status.success(), "vector PTY child status: {status}");
    assert_terminal_sequences(&output, true);
}

#[test]
#[cfg(all(debug_assertions, feature = "envs", feature = "ratatui"))]
fn interactive_view_failure_and_panic_stages_restore_terminal_under_pty() {
    struct Case {
        stage: &'static str,
        terminal_active: bool,
        expect_footer: bool,
        expect_panic: bool,
    }
    let cases = [
        Case {
            stage: "after_raw",
            terminal_active: false,
            expect_footer: false,
            expect_panic: false,
        },
        Case {
            stage: "after_alternate",
            terminal_active: true,
            expect_footer: false,
            expect_panic: false,
        },
        Case {
            stage: "after_terminal",
            terminal_active: true,
            expect_footer: false,
            expect_panic: false,
        },
        Case {
            stage: "after_first_draw",
            terminal_active: true,
            expect_footer: true,
            expect_panic: false,
        },
        Case {
            stage: "panic_after_first_draw",
            terminal_active: true,
            expect_footer: true,
            expect_panic: true,
        },
    ];

    for case in cases {
        let mut harness = PtyHarness::spawn(
            &[
                "view",
                "rs/classic_control/mountain_car",
                "--interactive",
                "--count",
                "2",
                "--seed",
                "47",
            ],
            Some(case.stage),
        );
        let capture = Arc::clone(&harness.capture);
        let status = harness.finish();
        let output = capture.snapshot();

        assert!(
            !status.success(),
            "injected stage {} unexpectedly succeeded",
            case.stage
        );
        let expected = if case.expect_panic {
            format!("injected terminal panic at {}", case.stage)
        } else {
            format!("injected terminal failure at {}", case.stage)
        };
        assert!(
            contains_bytes(&output, expected.as_bytes()),
            "missing injected-stage error {expected:?}: {}",
            escape_bytes(&output)
        );
        assert_eq!(
            contains_bytes(&output, b"running mode=scalar tiles=2 speed=1.00x"),
            case.expect_footer,
            "unexpected footer state for stage {}: {}",
            case.stage,
            escape_bytes(&output)
        );
        assert_terminal_sequences(&output, case.terminal_active);
    }
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn interactive_continuous_scalar_and_vector_views_run_under_pty() {
    for (vector, footer) in [(false, "scalar"), (true, "vector")] {
        let mut args = vec![
            "view",
            "rs/classic_control/pendulum",
            "--interactive",
            "--count",
            "2",
            "--seed",
            "47",
        ];
        if vector {
            args.push("--vec");
        }
        let mut harness = PtyHarness::spawn(&args, None);
        let capture = Arc::clone(&harness.capture);
        capture.wait_from(0, ALT_ENTER, WAIT_TIMEOUT);
        let running = format!("running mode={footer} tiles=2 speed=1.00x");
        capture.wait_from(0, running.as_bytes(), WAIT_TIMEOUT);

        let pause_mark = capture.mark();
        harness.send(b" ");
        capture.wait_for_growth(pause_mark, WAIT_TIMEOUT);
        capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
        let paused = format!("paused mode={footer} tiles=2 speed=1.00x");
        let frame = harness.resize_and_capture(paused.as_bytes());
        // The focused first title is emitted contiguously; the second tile's
        // index may be cursor-positioned, so count titles instead.
        assert!(
            contains_bytes(&frame, b"rs/classic_control/pendulum #0")
                && count_bytes(&frame, b"rs/classic_control/pendulum") >= 2,
            "{footer} pendulum tiles missing: {}",
            escape_bytes(&frame)
        );

        harness.send(b"q");
        let status = harness.finish();
        let output = capture.snapshot();
        assert!(
            status.success(),
            "{footer} pendulum PTY child status: {status}"
        );
        assert_terminal_sequences(&output, true);
    }
}

/// The device-resident interactive view opens, runs, and shuts the terminal down cleanly.
///
/// This is a smoke test on purpose: it asserts the lifecycle (alternate screen entered, runner
/// running with the requested lane count, clean exit and terminal restoration), not the pixels.
/// What is drawn is covered by the host-side conversion and lane-scene tests in
/// `gymnasium_envs`, which do not need a terminal. Needs a real WGPU device, so it is compiled
/// only into a `cubecl-wgpu` build.
#[test]
#[cfg(all(feature = "envs", feature = "ratatui", feature = "cubecl-wgpu"))]
fn interactive_resident_view_runs_and_restores_the_terminal_under_pty() {
    let mut harness = PtyHarness::spawn(
        &[
            "view",
            "rs/classic_control/flappy",
            "--resident",
            "--interactive",
            "--count",
            "2",
            "--seed",
            "17",
        ],
        None,
    );
    let capture = Arc::clone(&harness.capture);
    capture.wait_from(0, ALT_ENTER, WAIT_TIMEOUT);
    // A resident view is fixed-width, exactly like the host vector view, so it reports the same
    // runner mode.
    capture.wait_from(0, b"running mode=vector tiles=2 speed=1.00x", WAIT_TIMEOUT);

    let pause_mark = capture.mark();
    harness.send(b" ");
    capture.wait_for_growth(pause_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);

    harness.send(b"q");
    let status = harness.finish();
    let output = capture.snapshot();
    assert!(status.success(), "resident PTY child status: {status}");
    assert_terminal_sequences(&output, true);
}

/// A host Flappy recording replays under a real terminal: its pixel-frame observations become
/// scenes, the replay header names the environment, and quitting restores the terminal.
#[test]
#[cfg(all(feature = "envs", feature = "ratatui", feature = "dataset"))]
fn watch_replays_a_host_flappy_recording_under_pty() {
    let path = crate::temp_path("gymnasium-watch-flappy-pty", "jsonl");
    let record = crate::gymnasium(&[
        "record",
        "rs/classic_control/flappy",
        path.to_str().expect("temporary replay path must be UTF-8"),
        "--steps",
        "24",
        "--seed",
        "5",
    ]);
    assert!(
        record.status.success(),
        "stderr: {}",
        crate::stderr(&record)
    );

    let mut harness = PtyHarness::spawn(
        &[
            "watch",
            path.to_str().expect("temporary replay path must be UTF-8"),
            "--format",
            "trajectory",
        ],
        None,
    );
    let capture = Arc::clone(&harness.capture);
    capture.wait_from(0, ALT_ENTER, WAIT_TIMEOUT);
    // Header tokens without spaces: the first draw may cursor-skip blank cells.
    let frame = capture.wait_from(0, b"env_id=rs/classic_control/flappy", WAIT_TIMEOUT);
    assert!(
        contains_bytes(&frame, b"episode_return="),
        "missing replay header: {}",
        escape_bytes(&frame)
    );

    harness.send(b"q");
    let status = harness.finish();
    let output = capture.snapshot();
    fs::remove_file(&path).expect("failed to remove temporary replay dataset");
    assert!(status.success(), "watch PTY child status: {status}");
    assert!(
        !contains_bytes(&output, b"cannot reconstruct"),
        "unexpected reconstruction error: {}",
        escape_bytes(&output)
    );
    assert_terminal_sequences(&output, true);
}

/// `watch` shares `view`'s picture switches: an RGB replay in truecolor emits 24-bit colour
/// sequences, and the same replay in monochrome emits none.
#[test]
#[cfg(all(feature = "envs", feature = "ratatui", feature = "dataset"))]
fn watch_replay_honours_render_pixel_and_colour_switches_under_pty() {
    let path = crate::temp_path("gymnasium-watch-picture-pty", "jsonl");
    let record = crate::gymnasium(&[
        "record",
        "rs/classic_control/cart_pole",
        path.to_str().expect("temporary replay path must be UTF-8"),
        "--option",
        "action=discrete",
        "--steps",
        "8",
        "--seed",
        "3",
    ]);
    assert!(
        record.status.success(),
        "stderr: {}",
        crate::stderr(&record)
    );

    let replay = |color: &str| {
        let mut harness = PtyHarness::spawn(
            &[
                "watch",
                path.to_str().expect("temporary replay path must be UTF-8"),
                "--render",
                "rgb",
                "--pixels",
                "half-block",
                "--color",
                color,
            ],
            None,
        );
        let capture = Arc::clone(&harness.capture);
        capture.wait_from(0, ALT_ENTER, WAIT_TIMEOUT);
        capture.wait_from(0, b"env_id=rs/classic_control/cart_pole", WAIT_TIMEOUT);
        capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
        harness.send(b"q");
        let status = harness.finish();
        let output = capture.snapshot();
        assert!(status.success(), "watch PTY child status: {status}");
        assert_terminal_sequences(&output, true);
        output
    };

    let truecolor = replay("truecolor");
    assert!(
        contains_bytes(&truecolor, b"38;2;") || contains_bytes(&truecolor, b"48;2;"),
        "truecolor replay emitted no 24-bit colour: {}",
        escape_bytes(&truecolor)
    );
    let mono = replay("mono");
    // Only the picture uses 24-bit colour; crossterm writes the chrome's named colours as
    // `38;5;N`, so indexed sequences are not a monochrome failure.
    for sequence in [&b"38;2;"[..], b"48;2;"] {
        assert!(
            !contains_bytes(&mono, sequence),
            "monochrome replay emitted {}: {}",
            escape_bytes(sequence),
            escape_bytes(&mono)
        );
    }
    fs::remove_file(&path).expect("failed to remove temporary replay dataset");
}
