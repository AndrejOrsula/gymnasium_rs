use std::sync::Arc;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use gymnasium::Scene;
use gymnasium::envs::CartPoleEnv;
use ratatui_core::style::Color;

use super::super::{RunnerMode, RunnerState, TerminalApp};
use super::dashboard_app::SERVICE_LIMIT;
use super::producer::ProducedStep;
use super::producer::{
    EnvironmentFactory, PRODUCER_JOIN_TIMEOUT, Producer, ProducerConfig, ProducerEnvironment,
};
use super::{
    DashboardApp, DashboardError, DashboardFrame, EPISODE_CAPACITY, SPARKLINE_CAPACITY,
    TELEMETRY_CAPACITY, WORKER,
};
use crate::rendering::{Buffer, Rect};
use crate::runner::RunnerAction;
use crate::{
    EpisodeLog, EpisodeOutcome, FrameSlot, ProgressSlot, ProgressSnapshot, PublishOutcome,
    SeriesKey, SparklineStrip, TileStatus, ViewerEvent, ViewerSink,
};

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

    fn step(&mut self) -> Result<ProducedStep, String> {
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
    gymnasium::envs::scene_from_identity(
        CartPoleEnv::spec().unwrap().identity(),
        &[offset, 0.02, -0.03, 0.04],
        None,
    )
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
    ProducerConfig {
        target,
        wait,
        join_timeout: PRODUCER_JOIN_TIMEOUT,
    }
}

fn fixture_app(
    capacity: usize,
) -> (
    DashboardApp,
    ViewerSink,
    FrameSlot<DashboardFrame>,
    ProgressSlot,
) {
    let (sink, receiver) = crate::viewer_channel(capacity).expect("valid fixture channel");
    let frames = FrameSlot::new();
    let progress_slot = ProgressSlot::new();
    let mut sparklines = SparklineStrip::new(SPARKLINE_CAPACITY).expect("valid sparkline capacity");
    sparklines.ensure_worker(WORKER);
    let app = DashboardApp {
        producer: Producer::idle(),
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
    };
    (app, sink, frames, progress_slot)
}

fn render(app: &DashboardApp, width: u16, height: u16) -> Buffer {
    let area = Rect::new(0, 0, width, height);
    let mut buffer = Buffer::empty(area);
    app.render(&RunnerState::new(1, 0), area, &mut buffer);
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
    wait_until(|| app.producer.is_finished(), "dashboard producer");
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

    assert!(app.service().expect("service telemetry"));
    assert_eq!(app.dropped, 1);
    assert_eq!(app.series.len(), 1);
    assert_eq!(app.episodes.len(), 1);
    let first = render(&app, 120, 30);
    let second = render(&app, 120, 30);
    assert_eq!(first, second);
    insta::assert_snapshot!("dashboard_fixture_120x30", crate::buffer_to_string(&first));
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
    assert!(app.service().expect("service telemetry"));

    let buffer = render(&app, 40, 8);
    assert!(crate::buffer_to_string(&buffer).contains("telemetry dropped=1"));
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

    assert!(app.service().expect("service telemetry"));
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

    assert!(app.service().expect("service telemetry"));
    assert_eq!(app.processed_events, SERVICE_LIMIT as u64);
    assert!(app.service().expect("service telemetry"));
    assert_eq!(app.processed_events, (SERVICE_LIMIT + 2) as u64);
    assert!(!app.service().expect("service telemetry"));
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
    assert!(app.service().expect("service telemetry"));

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
    app.render(&RunnerState::new(1, 0), Rect::new(0, 0, 0, 0), &mut zero);

    for area in [Rect::new(0, 0, 1, 1), Rect::new(7, 9, 3, 2)] {
        let mut buffer = Buffer::empty(area);
        app.render(&RunnerState::new(1, 0), area, &mut buffer);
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

    fn step(&mut self) -> Result<ProducedStep, String> {
        self.state.steps.fetch_add(1, Ordering::AcqRel);
        let _ = self.release.recv_timeout(Duration::from_hours(1));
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

    let error = app
        .service()
        .expect_err("a finished producer's failure must surface through service, not shutdown");
    assert_eq!(error.primary, "mock step error");
    assert!(
        state.closed.load(Ordering::Acquire),
        "the producer itself closed the environment before exiting"
    );

    // The failure was already surfaced with its full cleanup disposition;
    // the worker is joined, so the later close has nothing left to clean.
    app.close()
        .expect("service already surfaced the producer failure");
}

#[test]
fn stalled_producer_shutdown_detaches_within_policy_with_a_typed_error() {
    let state = Arc::new(MockState::default());
    let (release, stall) = mpsc::channel::<()>();
    let factory_state = Arc::clone(&state);
    let mut app = DashboardApp::new_with_factory(
        8,
        ProducerConfig {
            join_timeout: Duration::from_millis(100),
            ..config(u64::MAX, Duration::ZERO)
        },
        Box::new(move || {
            Ok(Box::new(StalledEnvironment {
                state: factory_state,
                release: stall,
            }) as Box<dyn ProducerEnvironment>)
        }),
        false,
    )
    .expect("spawn stalled producer");
    wait_until(
        || state.steps.load(Ordering::Acquire) >= 1,
        "first stalled producer step",
    );

    let started = Instant::now();
    let error = app
        .close()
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
    assert!(app.service().expect("service telemetry"));

    assert_eq!(app.progress.map(|window| window.latest.completed), Some(3));
    let episode = app.episodes.entries().next().expect("completed episode");
    assert_eq!(episode.episode_return, 3.0);
    assert_eq!(episode.length, 2);
    assert_eq!(episode.outcome, EpisodeOutcome::TerminatedAndTruncated);
    assert_eq!(
        app.frame.as_ref().map(|frame| frame.status),
        Some(TileStatus::new(3.0, 1, 3.0, false, false))
    );

    app.close().expect("producer shutdown");
    app.verify_shutdown()
        .expect("joined producer created and closed its environment");
    assert!(state.closed.load(Ordering::Acquire));
    assert_eq!(state.close_calls.load(Ordering::Acquire), 1);
    app.close().expect("idempotent producer shutdown");
    assert_eq!(state.close_calls.load(Ordering::Acquire), 1);
}

#[test]
fn producer_stop_interrupts_long_wait_and_drop_is_a_fallback_join() {
    let stopped = Arc::new(MockState::default());
    let mut app = DashboardApp::new_with_factory(
        16,
        config(u64::MAX, Duration::from_mins(1)),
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
    app.close().expect("stop producer");
    assert!(stopped.closed.load(Ordering::Acquire));
    assert_eq!(stopped.close_calls.load(Ordering::Acquire), 1);

    let dropped = Arc::new(MockState::default());
    let app = DashboardApp::new_with_factory(
        16,
        config(u64::MAX, Duration::from_mins(1)),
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

    let error = app.close().expect_err("producer errors must surface");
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
        app.close().expect_err("cached close error"),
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
    let loop_error = loop_app.close().expect_err("loop panic must surface");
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
    let close_error = close_app.close().expect_err("close panic must surface");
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
        .service()
        .expect_err("factory panic must surface through service");
    assert!(
        factory_error
            .primary
            .contains("producer factory panicked: mock factory panic")
    );
    assert_eq!(
        factory_app.verify_shutdown(),
        Err(DashboardError::new(
            "producer environment was never created"
        ))
    );
    factory_app
        .close()
        .expect("service already surfaced the factory failure");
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
    assert!(app.service().expect("service telemetry"));
    assert_eq!(app.dropped, 1);
    assert!(crate::buffer_to_string(&render(&app, 40, 8)).contains("telemetry dropped=1"));
    app.close().expect("close prefilled producer");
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
        app.service().expect("service telemetry"),
        "startup overflow state should be observable before producer release"
    );
    assert!(app.dropped > 0, "startup overflow must remain visible");
    producer_gate.wait();
    wait_for_worker(&app);
    assert!(app.service().expect("service telemetry"));

    assert!(
        app.series.iter().any(|series| !series.is_empty()),
        "a normal live run must populate the trend chart despite prior overflow"
    );
    assert!(
        !app.episodes.is_empty(),
        "a normal live run must populate the episode log despite prior overflow"
    );
    app.close().expect("close gated producer");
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

    assert!(app.service().expect("service telemetry"));
    producer_gate.wait();
    wait_for_worker(&app);
    assert!(app.service().expect("service telemetry"));

    assert!(app.dropped > 0, "the fixture must exercise overflow");
    assert!(
        app.series.iter().any(|series| !series.is_empty()),
        "metric history should survive queue pressure"
    );
    assert!(
        !app.episodes.is_empty(),
        "rare episode history should be published before per-step telemetry"
    );
    app.close().expect("close saturated producer");
    assert!(state.closed.load(Ordering::Acquire));
}
