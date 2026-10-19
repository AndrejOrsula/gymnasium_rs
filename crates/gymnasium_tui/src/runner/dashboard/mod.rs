//! The CartPole telemetry dashboard, the crate's reference terminal app.
//!
//! One producer thread steps a native CartPole under a seeded random policy
//! and publishes latest-wins frames and progress plus lossy telemetry events;
//! `DashboardApp` drains the telemetry within a fixed budget per service call
//! and renders the scene, progress, trend, sparkline, and episode panes. The
//! `dashboard` example and its PTY test drive it through the public runner
//! API.
//!
//! - `producer` — the producer thread and the handle owning it: spawn, panic
//!   containment, the stop signal, the bounded join policy, and
//!   environment-close verification.
//! - `cart_pole` — the catalog CartPole adapter behind the producer's
//!   environment seam.

mod cart_pole;
mod producer;
#[cfg(test)]
mod tests;

use std::{
    error::Error,
    fmt::{self, Display},
    sync::Arc,
    time::Duration,
};

use gymnasium::Scene;
use ratatui_core::{
    layout::{Constraint, Direction, Layout},
    style::{Color, Style},
};
use ratatui_widgets::{clear::Clear, paragraph::Paragraph};

use self::{
    cart_pole::CartPoleProducerEnvironment,
    producer::{
        EnvironmentFactory, PRODUCER_JOIN_TIMEOUT, Producer, ProducerChannels, ProducerConfig,
        ProducerEnvironment,
    },
};
use super::{RunnerMode, RunnerState, TerminalApp};
use crate::{
    EnvGrid, EnvTile, EpisodeLog, EpisodeSummary, FrameSlot, ProgressPane, ProgressSlot,
    ProgressWindow, ScalarSeries, SparklineStrip, TileStatus, TrendChart, ViewerEvent,
    ViewerReceiver,
    rendering::{Buffer, Rect, Widget},
    viewer_channel,
};

const TARGET_STEPS: u64 = 10_000;
const SERVICE_LIMIT: usize = 256;
const TELEMETRY_CAPACITY: usize = SERVICE_LIMIT;
const SPARKLINE_CAPACITY: usize = 128;
const EPISODE_CAPACITY: usize = 64;
const PRODUCER_WAIT: Duration = Duration::from_millis(5);
const REDRAW_INTERVAL: Duration = Duration::from_millis(100);
const WORKER: usize = 0;

/// Dashboard failure preserving the primary error and every cleanup error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DashboardError {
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

/// Latest scene and tile status published by the producer.
#[derive(Clone, Debug)]
struct DashboardFrame {
    scene: Scene,
    status: TileStatus,
}

/// Live CartPole telemetry dashboard for the terminal runner.
///
/// [`DashboardApp::new`] spawns a producer thread that steps the catalog
/// CartPole under a seeded random policy for up to 10,000 steps. Each
/// [`TerminalApp::service`] call drains at most 256 telemetry events, keeps
/// the latest frame and progress even when events were dropped, and surfaces
/// a producer failure as soon as its thread exits. [`TerminalApp::close`]
/// (or dropping the app) stops the producer and joins it within five seconds;
/// a producer stalled inside environment code is then detached and reported
/// instead of being waited on forever.
#[derive(Debug)]
pub struct DashboardApp {
    // Declared first: dropping the app stops and joins the producer before
    // the telemetry receiver closes, as an explicit close would.
    producer: Producer,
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
}

impl DashboardApp {
    /// Spawns the CartPole producer and returns the dashboard draining it.
    ///
    /// The telemetry queue is overfilled once before the spawn, so the
    /// permanent `telemetry dropped=N` warning is visible from the first
    /// frame. Environment construction runs on the producer thread; its
    /// failure surfaces through [`TerminalApp::service`].
    ///
    /// # Errors
    ///
    /// Returns an error if the producer thread cannot be spawned.
    pub fn new() -> Result<Self, DashboardError> {
        Self::new_with_factory(
            TELEMETRY_CAPACITY,
            ProducerConfig {
                target: TARGET_STEPS,
                wait: PRODUCER_WAIT,
                join_timeout: PRODUCER_JOIN_TIMEOUT,
            },
            Box::new(|| {
                CartPoleProducerEnvironment::new()
                    .map(|environment| Box::new(environment) as Box<dyn ProducerEnvironment>)
            }),
            true,
        )
    }

    /// Confirms a completed shutdown: the app was closed, its producer thread
    /// was joined rather than detached, and the environment the producer
    /// created was verifiably closed. A producer failure that
    /// [`TerminalApp::service`] already returned is not repeated.
    ///
    /// # Errors
    ///
    /// Returns the first unmet condition: `dashboard was not closed` before
    /// [`TerminalApp::close`] ran, the error that close returned (for example
    /// a detached producer), `producer environment was never created`, or
    /// `producer environment close was not verified`.
    pub fn verify_shutdown(&self) -> Result<(), DashboardError> {
        self.producer.verify_shutdown()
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
        let producer = Producer::spawn(
            factory,
            ProducerChannels {
                sink,
                frames: frames.clone(),
                progress: progress_slot.clone(),
            },
            producer_config,
        )?;

        Ok(Self {
            producer,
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
        })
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

    /// Drains telemetry and reaps a finished producer.
    ///
    /// A producer that has already exited cannot make further progress, so
    /// its result is retrieved here (never blocking: the thread is finished)
    /// and a failure is returned immediately instead of being delayed to
    /// shutdown. A surfaced failure already carries its full cleanup
    /// disposition (including the environment-close verification) and the
    /// worker is joined, so the later [`TerminalApp::close`] reports `Ok`
    /// rather than duplicating the failure.
    fn service(&mut self) -> Result<bool, Self::Error> {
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
        if self.producer.is_finished() {
            self.producer.reap_finished()?;
            if self.producer_status != "producer finished" {
                self.producer_status = "producer finished".to_string();
                changed = true;
            }
        }
        Ok(changed)
    }

    /// Stepping belongs to the producer thread, so runner-paced steps are
    /// no-ops.
    fn step(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn add_tile(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn remove_tile(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Stops the producer and joins it within the five-second join policy,
    /// then verifies the environment close; repeated calls replay the first
    /// result.
    fn close(&mut self) -> Result<(), Self::Error> {
        self.producer.shutdown()
    }
}
