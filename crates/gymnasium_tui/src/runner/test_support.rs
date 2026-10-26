//! Shared deterministic test doubles (manual clock, scripted events, fake
//! apps and terminal ops) used by the runner submodules' unit tests.

use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::crossterm::event::{Event, KeyCode, KeyEvent};
use ratatui::layout::Rect;
use ratatui::widgets::{Paragraph, Widget};

#[cfg(feature = "graphics")]
use crate::GraphicsContext;
use crate::buffer_to_string;
use crate::event::lock_recover;

use super::drive::{Clock, EventSource, run_loop};
use super::session::{FailureInjection, OutputTarget, RestoreSession, TerminalOps};
use super::{RunnerConfig, RunnerMode, RunnerState, TerminalApp};

#[derive(Clone)]
pub(super) struct ManualClock {
    base: Instant,
    elapsed: Rc<Cell<Duration>>,
}

impl ManualClock {
    pub(super) fn new() -> Self {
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

pub(super) struct FakeApp {
    pub(super) mode: RunnerMode,
    pub(super) tile_count: usize,
    interval: Duration,
    clock: ManualClock,
    pub(super) step_work: Duration,
    pub(super) steps: usize,
    pub(super) renders: Cell<usize>,
    pub(super) adds: usize,
    pub(super) removes: usize,
    pub(super) closes: usize,
    pub(super) services: usize,
    pub(super) service_times: Vec<Duration>,
    pub(super) service_redraws: VecDeque<bool>,
    pub(super) step_times: Vec<Duration>,
    pub(super) calls: Vec<&'static str>,
    pub(super) close_ops: Option<Arc<FakeTerminalOps>>,
    pub(super) fail_service: Option<String>,
    pub(super) fail_step: Option<String>,
    pub(super) fail_close: Option<String>,
    pub(super) panic_close: bool,
    #[cfg(feature = "graphics")]
    pub(super) wants_graphics: bool,
    #[cfg(feature = "graphics")]
    pub(super) graphics_configurations: Vec<bool>,
}

impl FakeApp {
    pub(super) fn new(clock: ManualClock, interval: Duration) -> Self {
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
    fn configure_graphics(&mut self, context: Option<GraphicsContext>) -> Result<(), Self::Error> {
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

pub(super) struct TimedEvent {
    at: Duration,
    event: Event,
}

pub(super) struct ScriptedEvents {
    clock: ManualClock,
    pub(super) events: VecDeque<TimedEvent>,
    pub(super) read_cost: Duration,
    read_permitted: bool,
    pub(super) fail_poll: Option<String>,
    pub(super) fail_read: Option<String>,
    pub(super) calls: Vec<&'static str>,
    pub(super) timeouts: Vec<Duration>,
}

impl ScriptedEvents {
    pub(super) fn new(clock: ManualClock, events: impl IntoIterator<Item = TimedEvent>) -> Self {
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

pub(super) fn key(character: char) -> Event {
    Event::Key(KeyEvent::new(
        KeyCode::Char(character),
        ratatui::crossterm::event::KeyModifiers::NONE,
    ))
}

pub(super) fn timed(milliseconds: u64, event: Event) -> TimedEvent {
    TimedEvent {
        at: Duration::from_millis(milliseconds),
        event,
    }
}

pub(super) fn run_script(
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
pub(super) struct FakeTerminalOps {
    state: Mutex<FakeOpsState>,
}

impl FakeTerminalOps {
    pub(super) fn with_raw_enabled(raw_enabled: bool) -> Self {
        Self {
            state: Mutex::new(FakeOpsState {
                raw_enabled,
                ..FakeOpsState::default()
            }),
        }
    }

    pub(super) fn fail(&self, operation: &str, count: usize) {
        lock_recover(&self.state)
            .failures
            .insert(operation.to_string(), count);
    }

    pub(super) fn call(&self, operation: &str) -> Result<(), String> {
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

    pub(super) fn calls(&self) -> Vec<String> {
        lock_recover(&self.state).calls.clone()
    }

    pub(super) fn clear_calls(&self) {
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

pub(super) struct RestoreAwareApp {
    ops: Arc<FakeTerminalOps>,
    renders: Cell<usize>,
    pub(super) closes: usize,
}

impl RestoreAwareApp {
    pub(super) fn new(ops: Arc<FakeTerminalOps>) -> Self {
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

pub(super) fn restore_session(target: OutputTarget, ops: &Arc<FakeTerminalOps>) -> RestoreSession {
    RestoreSession::new(target, Arc::clone(ops) as Arc<dyn TerminalOps>)
}
