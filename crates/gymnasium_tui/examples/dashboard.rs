use std::{
    any::Any,
    error::Error,
    fmt::{self, Display},
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[cfg(test)]
use gymnasium::envs::scene_from_obs;
use gymnasium::{
    Env, RenderMode, RenderOutput, Scene,
    envs::{AnyNativeEnv, CART_POLE_ID, NativeEnvCatalog, NativeEnvConfig},
    space::SpaceSampleUniform,
};
use gymnasium_tui::{
    EnvGrid, EnvTile, EpisodeLog, EpisodeOutcome, EpisodeSummary, FrameSlot, ProgressPane,
    ProgressSlot, ProgressSnapshot, ProgressWindow, RunnerConfig, RunnerMode, RunnerState,
    ScalarSeries, SeriesKey, SparklineStrip, TerminalApp, TileStatus, TrendChart, ViewerEvent,
    ViewerReceiver, ViewerSink,
    rendering::{Buffer, Rect, Widget},
    run_stdout, viewer_channel,
};
use rand::{SeedableRng, rngs::StdRng};
use ratatui_core::{
    layout::{Constraint, Direction, Layout},
    style::{Color, Style},
};
use ratatui_widgets::{clear::Clear, paragraph::Paragraph};

const ENV_SEED: u64 = 0xDA_5A_B0_4D;
const POLICY_SEED: u64 = 0xCA_47_F0_1E;
const TARGET_STEPS: u64 = 10_000;
const SERVICE_LIMIT: usize = 256;
const TELEMETRY_CAPACITY: usize = SERVICE_LIMIT;
const SPARKLINE_CAPACITY: usize = 128;
const EPISODE_CAPACITY: usize = 64;
const PRODUCER_WAIT: Duration = Duration::from_millis(5);
const REDRAW_INTERVAL: Duration = Duration::from_millis(100);
const WORKER: usize = 0;
/// Producer join policy owned by the app that spawned the thread: after the
/// stop signal (plus unpark), joins wait at most this long before detaching a
/// producer stalled inside third-party environment work. A cooperative
/// producer observes the stop signal within one step plus one park wait.
const PRODUCER_JOIN_TIMEOUT: Duration = Duration::from_secs(5);
const PRODUCER_JOIN_POLL: Duration = Duration::from_millis(1);

#[derive(Clone, Debug, Eq, PartialEq)]
struct DashboardError {
    primary: String,
    cleanup: Vec<String>,
}

impl DashboardError {
    fn new(primary: impl Into<String>) -> Self {
        Self {
            primary: primary.into(),
            cleanup: Vec::new(),
        }
    }

    fn with_cleanup(mut self, cleanup: impl Into<String>) -> Self {
        self.cleanup.push(cleanup.into());
        self
    }
}

impl Display for DashboardError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.primary)?;
        if !self.cleanup.is_empty() {
            write!(formatter, "; cleanup errors: {}", self.cleanup.join(" | "))?;
        }
        Ok(())
    }
}

impl Error for DashboardError {}

#[derive(Clone, Debug)]
struct ProducedStep {
    scene: Scene,
    reward: f64,
    terminated: bool,
    truncated: bool,
}

#[derive(Clone, Debug)]
struct DashboardFrame {
    scene: Scene,
    status: TileStatus,
}

trait ProducerEnvironment {
    fn reset(&mut self) -> Result<Scene, String>;
    fn random_step(&mut self, rng: &mut StdRng) -> Result<ProducedStep, String>;
    fn close(&mut self) -> Result<(), String>;
}

struct CartPoleProducerEnvironment {
    env: AnyNativeEnv,
}

impl CartPoleProducerEnvironment {
    fn new() -> Result<Self, String> {
        NativeEnvCatalog::new()
            .and_then(|catalog| {
                catalog.make(
                    NativeEnvConfig::new(CART_POLE_ID)
                        .with_seed(ENV_SEED)
                        .with_render_mode(RenderMode::Scene),
                )
            })
            .map(|env| Self { env })
            .map_err(|error| format!("construct CartPole: {error}"))
    }

    fn scene(&mut self) -> Result<Scene, String> {
        match self
            .env
            .render()
            .map_err(|error| format!("render CartPole: {error}"))?
        {
            RenderOutput::Scene(scene) => Ok(scene),
            output => Err(format!(
                "CartPole returned '{}' instead of scene output",
                output.kind_name()
            )),
        }
    }
}

impl ProducerEnvironment for CartPoleProducerEnvironment {
    fn reset(&mut self) -> Result<Scene, String> {
        self.env
            .reset()
            .map_err(|error| format!("reset CartPole: {error}"))?;
        self.scene()
    }

    fn random_step(&mut self, rng: &mut StdRng) -> Result<ProducedStep, String> {
        let action = self
            .env
            .action_space()
            .sample(rng)
            .map_err(|error| format!("sample CartPole action: {error}"))?;
        let transition = self
            .env
            .step(action)
            .map_err(|error| format!("step CartPole: {error}"))?;
        let scene = self.scene()?;
        Ok(ProducedStep {
            scene,
            reward: f64::from(transition.reward),
            terminated: transition.terminated,
            truncated: transition.truncated,
        })
    }

    fn close(&mut self) -> Result<(), String> {
        self.env
            .close()
            .map_err(|error| format!("close CartPole: {error}"))
    }
}

type EnvironmentFactory =
    Box<dyn FnOnce() -> Result<Box<dyn ProducerEnvironment>, String> + Send + 'static>;

#[derive(Clone)]
struct ProducerChannels {
    sink: ViewerSink,
    frames: FrameSlot<DashboardFrame>,
    progress: ProgressSlot,
}

#[derive(Clone, Copy)]
struct ProducerConfig {
    target: u64,
    wait: Duration,
}

struct ProducerControl {
    stop: Arc<AtomicBool>,
    completed: Arc<AtomicU64>,
    environment_created: Arc<AtomicBool>,
    environment_closed: Arc<AtomicBool>,
}

fn producer_entry(
    factory: EnvironmentFactory,
    channels: ProducerChannels,
    control: ProducerControl,
    config: ProducerConfig,
) -> Result<(), DashboardError> {
    let first = ProgressSnapshot {
        completed: 0,
        target: config.target,
        produced_at: Instant::now(),
    };
    channels.progress.store(first);

    let factory_result = panic::catch_unwind(AssertUnwindSafe(factory));
    let mut environment = match factory_result {
        Ok(Ok(environment)) => environment,
        Ok(Err(error)) => {
            store_final_progress(&channels.progress, &control.completed, config.target);
            return Err(DashboardError::new(format!(
                "construct producer environment: {error}"
            )));
        }
        Err(payload) => {
            store_final_progress(&channels.progress, &control.completed, config.target);
            return Err(DashboardError::new(format!(
                "producer factory panicked: {}",
                panic_message(payload.as_ref())
            )));
        }
    };
    control.environment_created.store(true, Ordering::Release);

    let execution = panic::catch_unwind(AssertUnwindSafe(|| {
        producer_loop(environment.as_mut(), &channels, &control, config)
    }));
    store_final_progress(&channels.progress, &control.completed, config.target);

    let close = panic::catch_unwind(AssertUnwindSafe(|| environment.close()));
    let close_error = match close {
        Ok(Ok(())) => {
            control.environment_closed.store(true, Ordering::Release);
            None
        }
        Ok(Err(error)) => Some(format!("environment close: {error}")),
        Err(payload) => Some(format!(
            "environment close panicked: {}",
            panic_message(payload.as_ref())
        )),
    };

    let execution_error = match execution {
        Ok(Ok(())) => None,
        Ok(Err(error)) => Some(error),
        Err(payload) => Some(DashboardError::new(format!(
            "producer loop panicked: {}",
            panic_message(payload.as_ref())
        ))),
    };
    combine_execution_and_close(execution_error, close_error)
}

fn producer_loop(
    environment: &mut dyn ProducerEnvironment,
    channels: &ProducerChannels,
    control: &ProducerControl,
    config: ProducerConfig,
) -> Result<(), DashboardError> {
    let initial_scene = environment.reset().map_err(DashboardError::new)?;
    channels.frames.store(DashboardFrame {
        scene: initial_scene,
        status: TileStatus::default(),
    });
    let mut rng = StdRng::seed_from_u64(POLICY_SEED);
    let mut episode_return = 0.0;
    let mut episode_length = 0_u64;

    while control.completed.load(Ordering::Relaxed) < config.target
        && !control.stop.load(Ordering::Acquire)
    {
        let step = environment
            .random_step(&mut rng)
            .map_err(DashboardError::new)?;
        let completed = control
            .completed
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        episode_return += step.reward;
        episode_length = episode_length.saturating_add(1);
        channels.frames.store(DashboardFrame {
            scene: step.scene,
            status: TileStatus::new(
                step.reward,
                episode_length,
                episode_return,
                step.terminated,
                step.truncated,
            ),
        });
        channels.progress.store(ProgressSnapshot {
            completed,
            target: config.target,
            produced_at: Instant::now(),
        });

        let episode_outcome = EpisodeOutcome::from_flags(step.terminated, step.truncated);
        if let Some(outcome) = episode_outcome {
            let _ = channels.sink.publish(ViewerEvent::EpisodeEnd {
                worker: WORKER,
                episode_return,
                length: episode_length,
                outcome,
            });
        }
        let _ = channels.sink.publish(ViewerEvent::Metric {
            step: completed,
            key: SeriesKey::from(["dashboard", "worker", "0", "episode_return"]),
            label: "episode return".to_string(),
            value: episode_return,
        });
        let _ = channels.sink.publish(ViewerEvent::Step {
            worker: WORKER,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
        });

        if episode_outcome.is_some() {
            episode_return = 0.0;
            episode_length = 0;
            if completed < config.target && !control.stop.load(Ordering::Acquire) {
                channels.frames.store(DashboardFrame {
                    scene: environment.reset().map_err(DashboardError::new)?,
                    status: TileStatus::default(),
                });
            }
        }

        if completed < config.target && !control.stop.load(Ordering::Acquire) {
            thread::park_timeout(config.wait);
        }
    }
    Ok(())
}

fn store_final_progress(progress: &ProgressSlot, completed: &AtomicU64, target: u64) {
    progress.store(ProgressSnapshot {
        completed: completed.load(Ordering::Acquire),
        target,
        produced_at: Instant::now(),
    });
}

fn combine_execution_and_close(
    execution: Option<DashboardError>,
    close: Option<String>,
) -> Result<(), DashboardError> {
    match (execution, close) {
        (None, None) => Ok(()),
        (Some(error), None) => Err(error),
        (Some(error), Some(close)) => Err(error.with_cleanup(close)),
        (None, Some(close)) => Err(DashboardError::new(close)),
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_string())
}

struct DashboardApp {
    receiver: ViewerReceiver,
    frames: FrameSlot<DashboardFrame>,
    progress_slot: ProgressSlot,
    frame: Option<Arc<DashboardFrame>>,
    progress: Option<ProgressWindow>,
    series: Vec<ScalarSeries>,
    sparklines: SparklineStrip,
    episodes: EpisodeLog,
    next_episode: u64,
    producer_status: String,
    dropped: u64,
    processed_events: u64,
    stop: Arc<AtomicBool>,
    environment_created: Arc<AtomicBool>,
    environment_closed: Arc<AtomicBool>,
    worker: Option<JoinHandle<Result<(), DashboardError>>>,
    join_timeout: Duration,
    closed: bool,
    close_error: Option<DashboardError>,
}

/// Result of waiting on a thread within a bounded policy window.
enum JoinOutcome<T> {
    Finished(thread::Result<T>),
    TimedOut,
}

/// Joins `handle` if the thread exits within `timeout`; otherwise detaches it.
///
/// A thread stalled inside third-party work cannot be cancelled from outside,
/// so dropping the handle (detaching) is the only way to keep shutdown finite.
fn join_bounded<T>(handle: JoinHandle<T>, timeout: Duration) -> JoinOutcome<T> {
    let deadline = Instant::now() + timeout;
    while !handle.is_finished() {
        if Instant::now() >= deadline {
            drop(handle);
            return JoinOutcome::TimedOut;
        }
        thread::sleep(PRODUCER_JOIN_POLL);
    }
    JoinOutcome::Finished(handle.join())
}

impl DashboardApp {
    fn new() -> Result<Self, DashboardError> {
        Self::new_with_factory(
            TELEMETRY_CAPACITY,
            ProducerConfig {
                target: TARGET_STEPS,
                wait: PRODUCER_WAIT,
            },
            Box::new(|| {
                CartPoleProducerEnvironment::new()
                    .map(|environment| Box::new(environment) as Box<dyn ProducerEnvironment>)
            }),
            true,
        )
    }

    fn new_with_factory(
        capacity: usize,
        producer_config: ProducerConfig,
        factory: EnvironmentFactory,
        prefill_overflow: bool,
    ) -> Result<Self, DashboardError> {
        let (sink, receiver) =
            viewer_channel(capacity).map_err(|error| DashboardError::new(error.to_string()))?;
        if prefill_overflow {
            for queued in 0..capacity {
                let _ = sink.publish(ViewerEvent::Status {
                    phase: "startup".to_string(),
                    message: format!("overflow probe queued={queued}"),
                });
            }
            let _ = sink.publish(ViewerEvent::Status {
                phase: "startup".to_string(),
                message: "overflow probe".to_string(),
            });
        }
        let initial_dropped = receiver.dropped_count();
        let frames = FrameSlot::new();
        let progress_slot = ProgressSlot::new();
        let mut sparklines = SparklineStrip::new(SPARKLINE_CAPACITY)
            .map_err(|error| DashboardError::new(error.to_string()))?;
        sparklines.ensure_worker(WORKER);
        let episodes = EpisodeLog::new(EPISODE_CAPACITY)
            .map_err(|error| DashboardError::new(error.to_string()))?;
        let stop = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicU64::new(0));
        let environment_created = Arc::new(AtomicBool::new(false));
        let environment_closed = Arc::new(AtomicBool::new(false));
        let channels = ProducerChannels {
            sink,
            frames: frames.clone(),
            progress: progress_slot.clone(),
        };
        let control = ProducerControl {
            stop: Arc::clone(&stop),
            completed,
            environment_created: Arc::clone(&environment_created),
            environment_closed: Arc::clone(&environment_closed),
        };
        let worker = thread::Builder::new()
            .name("gymnasium-dashboard-producer".to_string())
            .spawn(move || producer_entry(factory, channels, control, producer_config))
            .map_err(|error| DashboardError::new(format!("spawn dashboard producer: {error}")))?;

        Ok(Self {
            receiver,
            frames,
            progress_slot,
            frame: None,
            progress: None,
            series: Vec::new(),
            sparklines,
            episodes,
            next_episode: 0,
            producer_status: "starting".to_string(),
            dropped: initial_dropped,
            processed_events: 0,
            stop,
            environment_created,
            environment_closed,
            worker: Some(worker),
            join_timeout: PRODUCER_JOIN_TIMEOUT,
            closed: false,
            close_error: None,
        })
    }

    /// Drains telemetry and reaps a finished producer.
    ///
    /// A producer that has already exited cannot make further progress, so
    /// its result is retrieved here (never blocking: the thread is finished)
    /// and a failure is returned immediately instead of being delayed to
    /// shutdown. A surfaced failure already carries its full cleanup
    /// disposition (including the environment-close verification) and the
    /// worker is joined, so the app marks itself closed and the later
    /// [`Self::shutdown`] reports `Ok` rather than duplicating the failure.
    fn service_telemetry(&mut self) -> Result<bool, DashboardError> {
        let mut pending = Vec::with_capacity(SERVICE_LIMIT);
        let report = self
            .receiver
            .drain_pending(SERVICE_LIMIT, |event| pending.push(event));
        debug_assert_eq!(report.drained, pending.len());
        let mut changed = !pending.is_empty();
        for event in pending {
            self.apply_event(event);
            self.processed_events = self.processed_events.saturating_add(1);
        }

        if let Some(latest) = self.frames.latest() {
            let frame_changed = self
                .frame
                .as_ref()
                .is_none_or(|current| !Arc::ptr_eq(current, &latest));
            if frame_changed {
                self.frame = Some(latest);
                changed = true;
            }
        }
        let progress = self.progress_slot.latest();
        if progress != self.progress {
            self.progress = progress;
            changed = true;
        }
        let dropped = self.receiver.dropped_count();
        if dropped != self.dropped {
            self.dropped = dropped;
            changed = true;
        }
        if self.worker.as_ref().is_some_and(JoinHandle::is_finished) {
            match self.reap_finished_producer() {
                Ok(()) => {
                    if self.producer_status != "producer finished" {
                        self.producer_status = "producer finished".to_string();
                        changed = true;
                    }
                }
                Err(error) => {
                    self.closed = true;
                    self.close_error = None;
                    return Err(error);
                }
            }
        }
        Ok(changed)
    }

    /// Joins a producer whose thread has already finished and verifies the
    /// environment-close disposition. Callers must have observed
    /// `JoinHandle::is_finished`, so the join returns without waiting.
    fn reap_finished_producer(&mut self) -> Result<(), DashboardError> {
        let result = self
            .worker
            .take()
            .map_or(Ok(()), |worker| match worker.join() {
                Ok(result) => result,
                Err(payload) => Err(DashboardError::new(format!(
                    "producer thread panicked: {}",
                    panic_message(payload.as_ref())
                ))),
            });
        self.verify_environment_close(result)
    }

    /// Appends the unverified-environment-close disposition to `result`.
    fn verify_environment_close(
        &self,
        result: Result<(), DashboardError>,
    ) -> Result<(), DashboardError> {
        if self.environment_created.load(Ordering::Acquire)
            && !self.environment_closed.load(Ordering::Acquire)
        {
            match result {
                Ok(()) => Err(DashboardError::new(
                    "producer did not verify environment close",
                )),
                Err(error) => Err(error.with_cleanup("producer did not verify environment close")),
            }
        } else {
            result
        }
    }

    fn apply_event(&mut self, event: ViewerEvent) {
        match event {
            ViewerEvent::Step { worker, reward, .. } => {
                let _ = self.sparklines.append(worker, reward);
            }
            ViewerEvent::EpisodeEnd {
                worker,
                episode_return,
                length,
                outcome,
            } => {
                self.episodes.append(EpisodeSummary {
                    episode: self.next_episode,
                    worker,
                    episode_return,
                    length,
                    outcome,
                });
                self.next_episode = self.next_episode.saturating_add(1);
            }
            ViewerEvent::Metric {
                step,
                key,
                label,
                value,
            } => {
                let index = match self
                    .series
                    .binary_search_by(|series| series.key().cmp(&key))
                {
                    Ok(index) => index,
                    Err(index) => {
                        self.series.insert(index, ScalarSeries::new(key, label));
                        index
                    }
                };
                let _ = self.series[index].push(step, value);
            }
            ViewerEvent::Status { phase, message } => {
                self.producer_status = format!("{phase}: {message}");
            }
        }
    }

    /// Stops the producer and joins it within `join_timeout`.
    ///
    /// The app owns the producer thread and therefore its join policy: the
    /// stop signal plus unpark releases a cooperative producer within one
    /// step plus one park wait, while a provider stalled inside third-party
    /// work cannot be cancelled from outside. After `join_timeout` the thread
    /// is detached and the returned error states what was cleaned up (the
    /// stop signal was delivered) and what was not (the thread was not
    /// joined; the environment close was not verified).
    fn shutdown(&mut self) -> Result<(), DashboardError> {
        if self.closed {
            return self.close_error.clone().map_or(Ok(()), Err);
        }
        self.closed = true;
        self.stop.store(true, Ordering::Release);

        let result = self.worker.take().map_or(Ok(()), |worker| {
            worker.thread().unpark();
            match join_bounded(worker, self.join_timeout) {
                JoinOutcome::Finished(Ok(result)) => result,
                JoinOutcome::Finished(Err(payload)) => Err(DashboardError::new(format!(
                    "producer thread panicked: {}",
                    panic_message(payload.as_ref())
                ))),
                JoinOutcome::TimedOut => Err(DashboardError::new(format!(
                    "producer was not joined within {:?} after the stop signal was delivered; \
                     the producer thread was detached and may still be running third-party \
                     environment work",
                    self.join_timeout
                ))),
            }
        });
        let result = self.verify_environment_close(result);
        self.close_error = result.as_ref().err().cloned();
        result
    }

    fn render_dashboard(&self, state: &RunnerState, area: Rect, buf: &mut Buffer) {
        let area = area.intersection(*buf.area());
        if area.is_empty() {
            return;
        }
        Clear.render(area, buf);
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(1), Constraint::Min(0)])
            .split(area);
        let telemetry_status = match (
            self.series.iter().find(|series| !series.is_empty()),
            self.episodes.entries().next_back(),
        ) {
            (Some(series), Some(episode)) => format!(
                "telemetry dropped={} metric={} episode={}",
                self.dropped,
                series.label().replace(' ', "_"),
                episode.outcome.as_str()
            ),
            _ => format!("telemetry dropped={}", self.dropped),
        };
        Paragraph::new(telemetry_status)
            .style(Style::default().fg(Color::Yellow))
            .render(rows[0], buf);
        if rows[1].is_empty() {
            return;
        }

        let halves = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(46), Constraint::Percentage(54)])
            .split(rows[1]);
        let upper = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
            .split(halves[0]);
        self.render_environment(state, upper[0], buf);
        ProgressPane::new(self.progress, "steps").render(upper[1], buf);

        let lower = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
            .split(halves[1]);
        let trends = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(0), Constraint::Length(3)])
            .split(lower[0]);
        TrendChart::new(self.series.iter())
            .threshold("solved", 195.0)
            .render(trends[0], buf);
        (&self.sparklines).render(trends[1], buf);
        (&self.episodes).render(lower[1], buf);
    }

    fn render_environment(&self, state: &RunnerState, area: Rect, buf: &mut Buffer) {
        let waiting = format!("{}\nwaiting for producer", self.producer_status);
        let tile = self.frame.as_ref().map_or_else(
            || EnvTile::text("CartPole random policy", &waiting),
            |frame| EnvTile::scene("CartPole random policy", &frame.scene),
        );
        let tiles = [tile.maybe_status(self.frame.as_ref().map(|frame| frame.status))];
        EnvGrid::new(&tiles)
            .focused_index(Some(state.focus()))
            .zoom_to_focused(state.is_zoomed())
            .render(area, buf);
    }
}

impl TerminalApp for DashboardApp {
    type Error = DashboardError;

    fn mode(&self) -> RunnerMode {
        RunnerMode::Vector
    }

    fn tile_count(&self) -> usize {
        1
    }

    fn step_interval(&self) -> Duration {
        REDRAW_INTERVAL
    }

    fn render(&self, state: &RunnerState, area: Rect, buf: &mut Buffer) {
        self.render_dashboard(state, area, buf);
    }

    fn service(&mut self) -> Result<bool, Self::Error> {
        self.service_telemetry()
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
        self.shutdown()
    }
}

impl Drop for DashboardApp {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn run_dashboard(config: RunnerConfig) -> Result<DashboardApp, Box<dyn Error>> {
    gymnasium_tui::runner::validate_stdout_terminal()?;
    let mut app = DashboardApp::new()?;
    run_stdout(&mut app, config)?;
    Ok(app)
}

#[allow(
    dead_code,
    reason = "the PTY test also compiles this example as a module and never calls `main`"
)]
fn main() -> Result<(), Box<dyn Error>> {
    let _app = run_dashboard(RunnerConfig::default())?;
    Ok(())
}

#[cfg(test)]
#[allow(dead_code, reason = "only the PTY test target calls the fixture")]
pub(crate) fn run_pty_fixture() -> Result<(), Box<dyn Error>> {
    use std::io::Write as _;

    let app = run_dashboard(RunnerConfig {
        max_poll: Duration::from_millis(50),
        ..RunnerConfig::default()
    })?;
    if !app.closed {
        return Err(DashboardError::new("runner returned before closing dashboard").into());
    }
    if app.worker.is_some() {
        return Err(DashboardError::new("runner returned before joining producer").into());
    }
    if !app.environment_created.load(Ordering::Acquire) {
        return Err(DashboardError::new("producer environment was never created").into());
    }
    if !app.environment_closed.load(Ordering::Acquire) {
        return Err(DashboardError::new("producer environment close was not verified").into());
    }

    let mut stdout = std::io::stdout().lock();
    writeln!(
        stdout,
        "dashboard shutdown: producer joined; environment closed"
    )?;
    stdout.flush()?;
    Ok(())
}

#[cfg(test)]
#[allow(
    dead_code,
    unused_imports,
    reason = "the PTY test target compiles these tests too and uses a subset"
)]
mod tests {
    use std::sync::{Barrier, atomic::AtomicUsize, mpsc};

    use gymnasium_tui::{PublishOutcome, RunnerAction, buffer_to_string};

    use super::*;

    #[derive(Clone, Copy)]
    enum StepMode {
        Success {
            terminated_at: Option<usize>,
            truncated_at: Option<usize>,
        },
        Error,
        Panic,
    }

    #[derive(Clone, Copy)]
    enum CloseMode {
        Success,
        Error,
        Panic,
    }

    #[derive(Default)]
    struct MockState {
        resets: AtomicUsize,
        steps: AtomicUsize,
        close_calls: AtomicUsize,
        closed: AtomicBool,
    }

    struct MockEnvironment {
        state: Arc<MockState>,
        step_mode: StepMode,
        close_mode: CloseMode,
    }

    impl ProducerEnvironment for MockEnvironment {
        fn reset(&mut self) -> Result<Scene, String> {
            let reset = self.state.resets.fetch_add(1, Ordering::AcqRel);
            Ok(fixture_scene(reset as f32 * 0.01))
        }

        fn random_step(&mut self, _rng: &mut StdRng) -> Result<ProducedStep, String> {
            let step = self
                .state
                .steps
                .fetch_add(1, Ordering::AcqRel)
                .saturating_add(1);
            match self.step_mode {
                StepMode::Error => Err("mock step error".to_string()),
                StepMode::Panic => panic!("mock step panic"),
                StepMode::Success {
                    terminated_at,
                    truncated_at,
                } => Ok(ProducedStep {
                    scene: fixture_scene(step as f32 * 0.01),
                    reward: step as f64,
                    terminated: terminated_at == Some(step),
                    truncated: truncated_at == Some(step),
                }),
            }
        }

        fn close(&mut self) -> Result<(), String> {
            self.state.close_calls.fetch_add(1, Ordering::AcqRel);
            match self.close_mode {
                CloseMode::Success => {
                    self.state.closed.store(true, Ordering::Release);
                    Ok(())
                }
                CloseMode::Error => Err("mock close error".to_string()),
                CloseMode::Panic => panic!("mock close panic"),
            }
        }
    }

    fn fixture_scene(offset: f32) -> Scene {
        scene_from_obs(CART_POLE_ID, &[offset, 0.02, -0.03, 0.04])
            .expect("valid CartPole fixture observation")
    }

    fn mock_factory(
        state: Arc<MockState>,
        step_mode: StepMode,
        close_mode: CloseMode,
    ) -> EnvironmentFactory {
        Box::new(move || {
            Ok(Box::new(MockEnvironment {
                state,
                step_mode,
                close_mode,
            }))
        })
    }

    fn config(target: u64, wait: Duration) -> ProducerConfig {
        ProducerConfig { target, wait }
    }

    fn fixture_app(
        capacity: usize,
    ) -> (
        DashboardApp,
        ViewerSink,
        FrameSlot<DashboardFrame>,
        ProgressSlot,
    ) {
        let (sink, receiver) = viewer_channel(capacity).expect("valid fixture channel");
        let frames = FrameSlot::new();
        let progress_slot = ProgressSlot::new();
        let mut sparklines =
            SparklineStrip::new(SPARKLINE_CAPACITY).expect("valid sparkline capacity");
        sparklines.ensure_worker(WORKER);
        let app = DashboardApp {
            receiver,
            frames: frames.clone(),
            progress_slot: progress_slot.clone(),
            frame: None,
            progress: None,
            series: Vec::new(),
            sparklines,
            episodes: EpisodeLog::new(EPISODE_CAPACITY).expect("valid episode capacity"),
            next_episode: 0,
            producer_status: "fixture".to_string(),
            dropped: 0,
            processed_events: 0,
            stop: Arc::new(AtomicBool::new(false)),
            environment_created: Arc::new(AtomicBool::new(false)),
            environment_closed: Arc::new(AtomicBool::new(false)),
            worker: None,
            join_timeout: PRODUCER_JOIN_TIMEOUT,
            closed: false,
            close_error: None,
        };
        (app, sink, frames, progress_slot)
    }

    fn render(app: &DashboardApp, width: u16, height: u16) -> Buffer {
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        app.render_dashboard(&RunnerState::new(1, 0), area, &mut buffer);
        buffer
    }

    fn wait_until(mut predicate: impl FnMut() -> bool, description: &str) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !predicate() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {description}"
            );
            thread::yield_now();
        }
    }

    fn wait_for_worker(app: &DashboardApp) {
        wait_until(
            || app.worker.as_ref().is_some_and(JoinHandle::is_finished),
            "dashboard producer",
        );
    }

    #[test]
    fn deterministic_fixture_renders_complete_dashboard_snapshot() {
        let (mut app, sink, frames, progress) = fixture_app(5);
        let started = Instant::now();
        frames.store(DashboardFrame {
            scene: fixture_scene(0.15),
            status: TileStatus::new(1.0, 20, 20.0, false, false),
        });
        progress.store(ProgressSnapshot {
            completed: 0,
            target: 100,
            produced_at: started,
        });
        progress.store(ProgressSnapshot {
            completed: 40,
            target: 100,
            produced_at: started + Duration::from_secs(10),
        });

        let events = [
            ViewerEvent::Step {
                worker: WORKER,
                reward: 0.5,
                terminated: false,
                truncated: false,
            },
            ViewerEvent::Step {
                worker: WORKER,
                reward: 1.0,
                terminated: true,
                truncated: false,
            },
            ViewerEvent::Metric {
                step: 10,
                key: SeriesKey::from(["dashboard", "fixture", "return"]),
                label: "fixture return".to_string(),
                value: 8.0,
            },
            ViewerEvent::Metric {
                step: 40,
                key: SeriesKey::from(["dashboard", "fixture", "return"]),
                label: "fixture return".to_string(),
                value: 20.0,
            },
            ViewerEvent::EpisodeEnd {
                worker: WORKER,
                episode_return: 17.0,
                length: 17,
                outcome: EpisodeOutcome::Terminated,
            },
        ];
        for event in events {
            assert_eq!(sink.publish(event), PublishOutcome::Enqueued);
        }
        assert_eq!(
            sink.publish(ViewerEvent::Status {
                phase: "fixture".to_string(),
                message: "overflow".to_string(),
            }),
            PublishOutcome::DroppedFull
        );

        assert!(app.service_telemetry().expect("service telemetry"));
        assert_eq!(app.dropped, 1);
        assert_eq!(app.series.len(), 1);
        assert_eq!(app.episodes.len(), 1);
        let first = render(&app, 120, 30);
        let second = render(&app, 120, 30);
        assert_eq!(first, second);
        insta::assert_snapshot!("dashboard_fixture_120x30", buffer_to_string(&first));
    }

    #[test]
    fn overflow_warning_is_permanent_visible_and_yellow() {
        let (mut app, sink, _frames, _progress) = fixture_app(1);
        assert_eq!(
            sink.publish(ViewerEvent::Status {
                phase: "one".to_string(),
                message: "queued".to_string(),
            }),
            PublishOutcome::Enqueued
        );
        assert_eq!(
            sink.publish(ViewerEvent::Status {
                phase: "two".to_string(),
                message: "dropped".to_string(),
            }),
            PublishOutcome::DroppedFull
        );
        assert!(app.service_telemetry().expect("service telemetry"));

        let buffer = render(&app, 40, 8);
        assert!(buffer_to_string(&buffer).contains("telemetry dropped=1"));
        for x in 0..u16::try_from("telemetry dropped=1".len()).expect("banner width") {
            let cell = &buffer[(x, 0)];
            if cell.symbol() != " " {
                assert_eq!(cell.fg, Color::Yellow);
            }
        }
    }

    #[test]
    fn latest_frame_status_and_progress_survive_event_loss() {
        let (mut app, sink, frames, progress) = fixture_app(1);
        let expected_status = TileStatus::new(2.5, 42, 91.5, true, false);
        frames.store(DashboardFrame {
            scene: fixture_scene(0.2),
            status: expected_status,
        });
        progress.store(ProgressSnapshot {
            completed: 42,
            target: 100,
            produced_at: Instant::now(),
        });
        assert_eq!(
            sink.publish(ViewerEvent::Step {
                worker: WORKER,
                reward: -999.0,
                terminated: false,
                truncated: true,
            }),
            PublishOutcome::Enqueued
        );
        assert_eq!(
            sink.publish(ViewerEvent::Step {
                worker: WORKER,
                reward: -998.0,
                terminated: false,
                truncated: false,
            }),
            PublishOutcome::DroppedFull
        );

        assert!(app.service_telemetry().expect("service telemetry"));
        assert_eq!(
            app.frame.as_ref().map(|frame| frame.status),
            Some(expected_status)
        );
        assert_eq!(app.progress.map(|window| window.latest.completed), Some(42));
        assert_eq!(app.dropped, 1);
    }

    #[test]
    fn service_drain_is_bounded_to_256_events() {
        let (mut app, sink, _frames, _progress) = fixture_app(SERVICE_LIMIT + 2);
        for index in 0..(SERVICE_LIMIT + 2) {
            assert_eq!(
                sink.publish(ViewerEvent::Status {
                    phase: "fixture".to_string(),
                    message: index.to_string(),
                }),
                PublishOutcome::Enqueued
            );
        }

        assert!(app.service_telemetry().expect("service telemetry"));
        assert_eq!(app.processed_events, SERVICE_LIMIT as u64);
        assert!(app.service_telemetry().expect("service telemetry"));
        assert_eq!(app.processed_events, (SERVICE_LIMIT + 2) as u64);
        assert!(!app.service_telemetry().expect("service telemetry"));
    }

    #[test]
    fn metric_series_insertion_preserves_both_keys_and_samples() {
        let (mut app, sink, _frames, _progress) = fixture_app(4);
        for (step, key, label, value) in [
            (1, ["z", "return"], "z-return", 10.0),
            (1, ["a", "loss"], "a-loss", 1.0),
            (2, ["z", "return"], "z-return", 20.0),
            (2, ["a", "loss"], "a-loss", 2.0),
        ] {
            assert_eq!(
                sink.publish(ViewerEvent::Metric {
                    step,
                    key: SeriesKey::from(key),
                    label: label.to_string(),
                    value,
                }),
                PublishOutcome::Enqueued
            );
        }
        assert!(app.service_telemetry().expect("service telemetry"));

        assert_eq!(app.series.len(), 2);
        assert_eq!(app.series[0].key(), &SeriesKey::from(["a", "loss"]));
        assert_eq!(app.series[1].key(), &SeriesKey::from(["z", "return"]));
        assert_eq!(
            app.series[0]
                .points()
                .into_iter()
                .map(|point| (point.x, point.value))
                .collect::<Vec<_>>(),
            [(1, 1.0), (2, 2.0)]
        );
        assert_eq!(
            app.series[1]
                .points()
                .into_iter()
                .map(|point| (point.x, point.value))
                .collect::<Vec<_>>(),
            [(1, 10.0), (2, 20.0)]
        );
    }

    #[test]
    fn tiny_and_offset_areas_render_without_panicking_or_escaping() {
        let (app, _sink, _frames, _progress) = fixture_app(1);
        let mut zero = Buffer::empty(Rect::new(0, 0, 0, 0));
        app.render_dashboard(&RunnerState::new(1, 0), Rect::new(0, 0, 0, 0), &mut zero);

        for area in [Rect::new(0, 0, 1, 1), Rect::new(7, 9, 3, 2)] {
            let mut buffer = Buffer::empty(area);
            app.render_dashboard(&RunnerState::new(1, 0), area, &mut buffer);
            assert_eq!(*buffer.area(), area);
        }
    }

    #[test]
    fn fixed_single_tile_uses_vector_diagnostics_and_step_is_noop() {
        let (mut app, _sink, _frames, _progress) = fixture_app(1);
        assert_eq!(app.mode(), RunnerMode::Vector);
        assert_eq!(app.tile_count(), 1);
        app.step().expect("dashboard stepping belongs to producer");

        let mut state = RunnerState::new(1, 0);
        let effect = state.apply(RunnerAction::IncreaseCount, app.mode(), app.tile_count());
        assert!(!effect.should_step());
        assert_eq!(
            state.status(),
            Some("vector width is fixed at 1 for this session")
        );
    }

    /// A provider stalled inside third-party work: it ignores the stop signal
    /// and blocks until the test releases it (or its long timeout elapses).
    struct StalledEnvironment {
        state: Arc<MockState>,
        release: mpsc::Receiver<()>,
    }

    impl ProducerEnvironment for StalledEnvironment {
        fn reset(&mut self) -> Result<Scene, String> {
            self.state.resets.fetch_add(1, Ordering::AcqRel);
            Ok(fixture_scene(0.0))
        }

        fn random_step(&mut self, _rng: &mut StdRng) -> Result<ProducedStep, String> {
            self.state.steps.fetch_add(1, Ordering::AcqRel);
            let _ = self.release.recv_timeout(Duration::from_secs(3600));
            Err("stalled provider released".to_string())
        }

        fn close(&mut self) -> Result<(), String> {
            self.state.close_calls.fetch_add(1, Ordering::AcqRel);
            self.state.closed.store(true, Ordering::Release);
            Ok(())
        }
    }

    #[test]
    fn producer_failure_surfaces_through_service_while_dashboard_runs() {
        let state = Arc::new(MockState::default());
        let mut app = DashboardApp::new_with_factory(
            8,
            config(1, Duration::ZERO),
            mock_factory(Arc::clone(&state), StepMode::Error, CloseMode::Success),
            false,
        )
        .expect("spawn failing producer");
        wait_for_worker(&app);

        let error = TerminalApp::service(&mut app)
            .expect_err("a finished producer's failure must surface through service, not shutdown");
        assert_eq!(error.primary, "mock step error");
        assert!(
            state.closed.load(Ordering::Acquire),
            "the producer itself closed the environment before exiting"
        );

        // The failure was already surfaced with its full cleanup disposition;
        // the worker is joined, so the later close has nothing left to clean.
        app.shutdown()
            .expect("service already surfaced the producer failure");
    }

    #[test]
    fn stalled_producer_shutdown_detaches_within_policy_with_a_typed_error() {
        let state = Arc::new(MockState::default());
        let (release, stall) = mpsc::channel::<()>();
        let factory_state = Arc::clone(&state);
        let mut app = DashboardApp::new_with_factory(
            8,
            config(u64::MAX, Duration::ZERO),
            Box::new(move || {
                Ok(Box::new(StalledEnvironment {
                    state: factory_state,
                    release: stall,
                }) as Box<dyn ProducerEnvironment>)
            }),
            false,
        )
        .expect("spawn stalled producer");
        app.join_timeout = Duration::from_millis(100);
        wait_until(
            || state.steps.load(Ordering::Acquire) >= 1,
            "first stalled producer step",
        );

        let started = Instant::now();
        let error = app
            .shutdown()
            .expect_err("a stalled producer must be reported, never joined forever");
        let elapsed = started.elapsed();

        assert!(
            elapsed < Duration::from_secs(2),
            "shutdown must stay within the join policy, took {elapsed:?}"
        );
        assert!(
            error.primary.contains("was not joined") && error.primary.contains("detached"),
            "the error must state the thread was not joined and was detached: {error}"
        );
        assert!(
            error
                .cleanup
                .iter()
                .any(|message| message == "producer did not verify environment close"),
            "the error must state the environment close was not verified: {error}"
        );
        assert!(
            !state.closed.load(Ordering::Acquire),
            "the stalled provider never reached close"
        );
        drop(release);
    }

    #[test]
    fn producer_success_publishes_exact_episode_and_closes_once() {
        let state = Arc::new(MockState::default());
        let mut app = DashboardApp::new_with_factory(
            16,
            config(3, Duration::ZERO),
            mock_factory(
                Arc::clone(&state),
                StepMode::Success {
                    terminated_at: Some(2),
                    truncated_at: Some(2),
                },
                CloseMode::Success,
            ),
            false,
        )
        .expect("spawn producer");
        wait_for_worker(&app);
        assert!(app.service_telemetry().expect("service telemetry"));

        assert_eq!(app.progress.map(|window| window.latest.completed), Some(3));
        let episode = app.episodes.entries().next().expect("completed episode");
        assert_eq!(episode.episode_return, 3.0);
        assert_eq!(episode.length, 2);
        assert_eq!(episode.outcome, EpisodeOutcome::TerminatedAndTruncated);
        assert_eq!(
            app.frame.as_ref().map(|frame| frame.status),
            Some(TileStatus::new(3.0, 1, 3.0, false, false))
        );

        app.shutdown().expect("producer shutdown");
        assert!(app.environment_created.load(Ordering::Acquire));
        assert!(app.environment_closed.load(Ordering::Acquire));
        assert!(state.closed.load(Ordering::Acquire));
        assert_eq!(state.close_calls.load(Ordering::Acquire), 1);
        app.shutdown().expect("idempotent producer shutdown");
        assert_eq!(state.close_calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn producer_stop_interrupts_long_wait_and_drop_is_a_fallback_join() {
        let stopped = Arc::new(MockState::default());
        let mut app = DashboardApp::new_with_factory(
            16,
            config(u64::MAX, Duration::from_secs(60)),
            mock_factory(
                Arc::clone(&stopped),
                StepMode::Success {
                    terminated_at: None,
                    truncated_at: None,
                },
                CloseMode::Success,
            ),
            false,
        )
        .expect("spawn stoppable producer");
        wait_until(
            || stopped.steps.load(Ordering::Acquire) >= 1,
            "first producer step",
        );
        app.shutdown().expect("stop producer");
        assert!(stopped.closed.load(Ordering::Acquire));
        assert_eq!(stopped.close_calls.load(Ordering::Acquire), 1);

        let dropped = Arc::new(MockState::default());
        let app = DashboardApp::new_with_factory(
            16,
            config(u64::MAX, Duration::from_secs(60)),
            mock_factory(
                Arc::clone(&dropped),
                StepMode::Success {
                    terminated_at: None,
                    truncated_at: None,
                },
                CloseMode::Success,
            ),
            false,
        )
        .expect("spawn drop-fallback producer");
        wait_until(
            || dropped.steps.load(Ordering::Acquire) >= 1,
            "drop-fallback producer step",
        );
        drop(app);
        assert!(dropped.closed.load(Ordering::Acquire));
        assert_eq!(dropped.close_calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn producer_combines_execution_and_close_errors() {
        let state = Arc::new(MockState::default());
        let mut app = DashboardApp::new_with_factory(
            8,
            config(1, Duration::ZERO),
            mock_factory(Arc::clone(&state), StepMode::Error, CloseMode::Error),
            false,
        )
        .expect("spawn failing producer");
        wait_for_worker(&app);

        let error = app.shutdown().expect_err("producer errors must surface");
        assert_eq!(error.primary, "mock step error");
        assert!(
            error
                .cleanup
                .iter()
                .any(|message| message == "environment close: mock close error")
        );
        assert!(
            error
                .cleanup
                .iter()
                .any(|message| message == "producer did not verify environment close")
        );
        assert_eq!(state.close_calls.load(Ordering::Acquire), 1);
        assert!(!state.closed.load(Ordering::Acquire));
        assert_eq!(
            app.shutdown().expect_err("cached close error"),
            error,
            "idempotent close must replay the same failure"
        );
    }

    #[test]
    fn producer_catches_loop_factory_and_close_panics() {
        let loop_state = Arc::new(MockState::default());
        let mut loop_app = DashboardApp::new_with_factory(
            8,
            config(1, Duration::ZERO),
            mock_factory(Arc::clone(&loop_state), StepMode::Panic, CloseMode::Success),
            false,
        )
        .expect("spawn panicking loop");
        wait_for_worker(&loop_app);
        let loop_error = loop_app.shutdown().expect_err("loop panic must surface");
        assert!(
            loop_error
                .primary
                .contains("producer loop panicked: mock step panic")
        );
        assert!(loop_state.closed.load(Ordering::Acquire));

        let close_state = Arc::new(MockState::default());
        let mut close_app = DashboardApp::new_with_factory(
            8,
            config(0, Duration::ZERO),
            mock_factory(
                Arc::clone(&close_state),
                StepMode::Success {
                    terminated_at: None,
                    truncated_at: None,
                },
                CloseMode::Panic,
            ),
            false,
        )
        .expect("spawn panicking close");
        wait_for_worker(&close_app);
        let close_error = close_app.shutdown().expect_err("close panic must surface");
        assert!(
            close_error
                .primary
                .contains("environment close panicked: mock close panic")
        );
        assert_eq!(close_state.close_calls.load(Ordering::Acquire), 1);

        let mut factory_app = DashboardApp::new_with_factory(
            8,
            config(1, Duration::ZERO),
            Box::new(|| -> Result<Box<dyn ProducerEnvironment>, String> {
                panic!("mock factory panic")
            }),
            false,
        )
        .expect("spawn panicking factory");
        wait_for_worker(&factory_app);
        let factory_error = factory_app
            .service_telemetry()
            .expect_err("factory panic must surface through service");
        assert!(
            factory_error
                .primary
                .contains("producer factory panicked: mock factory panic")
        );
        assert!(!factory_app.environment_created.load(Ordering::Acquire));
        factory_app
            .shutdown()
            .expect("service already surfaced the factory failure");
    }

    #[test]
    fn join_panic_and_unverified_close_are_reported() {
        let (mut panic_app, _sink, _frames, _progress) = fixture_app(1);
        panic_app.worker = Some(thread::spawn(|| -> Result<(), DashboardError> {
            panic!("orphan worker panic")
        }));
        let error = panic_app.shutdown().expect_err("join panic must surface");
        assert!(
            error
                .primary
                .contains("producer thread panicked: orphan worker panic")
        );

        let (mut unverified, _sink, _frames, _progress) = fixture_app(1);
        unverified
            .environment_created
            .store(true, Ordering::Release);
        let error = unverified
            .shutdown()
            .expect_err("missing close verification must surface");
        assert_eq!(error.primary, "producer did not verify environment close");
    }

    #[test]
    fn constructor_rejects_invalid_capacity_before_invoking_factory() {
        let factory_calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&factory_calls);
        let result = DashboardApp::new_with_factory(
            0,
            config(1, Duration::ZERO),
            Box::new(move || {
                observed.fetch_add(1, Ordering::AcqRel);
                Err("factory should not run".to_string())
            }),
            false,
        );

        let Err(error) = result else {
            panic!("zero-capacity construction unexpectedly succeeded")
        };
        assert_eq!(error.primary, "viewer channel capacity must be non-zero");
        assert_eq!(factory_calls.load(Ordering::Acquire), 0);
    }

    #[test]
    fn production_prefill_guarantees_a_visible_drop_before_spawn() {
        let state = Arc::new(MockState::default());
        let mut app = DashboardApp::new_with_factory(
            TELEMETRY_CAPACITY,
            config(0, Duration::ZERO),
            mock_factory(
                Arc::clone(&state),
                StepMode::Success {
                    terminated_at: None,
                    truncated_at: None,
                },
                CloseMode::Success,
            ),
            true,
        )
        .expect("spawn prefilled producer");
        wait_for_worker(&app);
        assert!(app.service_telemetry().expect("service telemetry"));
        assert_eq!(app.dropped, 1);
        assert!(buffer_to_string(&render(&app, 40, 8)).contains("telemetry dropped=1"));
        app.shutdown().expect("close prefilled producer");
    }

    #[test]
    fn production_overflow_still_delivers_live_metrics_and_episode_rows() {
        let state = Arc::new(MockState::default());
        let producer_gate = Arc::new(Barrier::new(2));
        let factory_gate = Arc::clone(&producer_gate);
        let factory_state = Arc::clone(&state);
        let mut app = DashboardApp::new_with_factory(
            TELEMETRY_CAPACITY,
            config(3, Duration::ZERO),
            Box::new(move || {
                factory_gate.wait();
                Ok(Box::new(MockEnvironment {
                    state: factory_state,
                    step_mode: StepMode::Success {
                        terminated_at: Some(2),
                        truncated_at: None,
                    },
                    close_mode: CloseMode::Success,
                }))
            }),
            true,
        )
        .expect("spawn gated producer");

        assert!(
            app.service_telemetry().expect("service telemetry"),
            "startup overflow state should be observable before producer release"
        );
        assert!(app.dropped > 0, "startup overflow must remain visible");
        producer_gate.wait();
        wait_for_worker(&app);
        assert!(app.service_telemetry().expect("service telemetry"));

        assert!(
            app.series.iter().any(|series| !series.is_empty()),
            "a normal live run must populate the trend chart despite prior overflow"
        );
        assert!(
            !app.episodes.is_empty(),
            "a normal live run must populate the episode log despite prior overflow"
        );
        app.shutdown().expect("close gated producer");
        assert!(state.closed.load(Ordering::Acquire));
    }

    #[test]
    fn saturated_queue_preserves_metric_and_episode_history() {
        let state = Arc::new(MockState::default());
        let producer_gate = Arc::new(Barrier::new(2));
        let factory_gate = Arc::clone(&producer_gate);
        let factory_state = Arc::clone(&state);
        let mut app = DashboardApp::new_with_factory(
            3,
            config(3, Duration::ZERO),
            Box::new(move || {
                factory_gate.wait();
                Ok(Box::new(MockEnvironment {
                    state: factory_state,
                    step_mode: StepMode::Success {
                        terminated_at: Some(2),
                        truncated_at: None,
                    },
                    close_mode: CloseMode::Success,
                }))
            }),
            true,
        )
        .expect("spawn gated producer");

        assert!(app.service_telemetry().expect("service telemetry"));
        producer_gate.wait();
        wait_for_worker(&app);
        assert!(app.service_telemetry().expect("service telemetry"));

        assert!(app.dropped > 0, "the fixture must exercise overflow");
        assert!(
            app.series.iter().any(|series| !series.is_empty()),
            "metric history should survive queue pressure"
        );
        assert!(
            !app.episodes.is_empty(),
            "rare episode history should be published before per-step telemetry"
        );
        app.shutdown().expect("close saturated producer");
        assert!(state.closed.load(Ordering::Acquire));
    }

    #[test]
    fn catalog_cartpole_factory_is_seeded_and_time_limited() {
        let mut first = CartPoleProducerEnvironment::new().expect("first CartPole");
        let mut second = CartPoleProducerEnvironment::new().expect("second CartPole");
        assert_eq!(
            first.env.spec().max_episode_steps(),
            Some(gymnasium::envs::CART_POLE_MAX_EPISODE_STEPS)
        );
        assert_eq!(
            first.reset().expect("first reset"),
            second.reset().expect("second reset")
        );

        let mut first_rng = StdRng::seed_from_u64(POLICY_SEED);
        let mut second_rng = StdRng::seed_from_u64(POLICY_SEED);
        for _ in 0..8 {
            let first_step = first.random_step(&mut first_rng).expect("first step");
            let second_step = second.random_step(&mut second_rng).expect("second step");
            assert_eq!(first_step.scene, second_step.scene);
            assert_eq!(first_step.reward, second_step.reward);
            assert_eq!(first_step.terminated, second_step.terminated);
            assert_eq!(first_step.truncated, second_step.truncated);
            if first_step.terminated || first_step.truncated {
                break;
            }
        }
        first.close().expect("close first CartPole");
        second.close().expect("close second CartPole");
    }
}
