//! The dashboard's producer thread and the `Producer` handle that owns it.
//!
//! The thread builds its environment through a factory, steps it until the
//! target or the stop signal, and closes it, containing a panic at each stage
//! so every failure and the close disposition reach the handle. The handle
//! owns the join policy: stop plus unpark, then a bounded join that detaches a
//! producer stalled inside third-party environment work.

use std::any::Any;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use gymnasium::Scene;

use super::{DashboardError, DashboardFrame, WORKER};
use crate::{
    EpisodeOutcome, FrameSlot, ProgressSlot, ProgressSnapshot, SeriesKey, TileStatus, ViewerEvent,
    ViewerSink,
};

/// Producer join policy owned by the app that spawned the thread: after the
/// stop signal (plus unpark), joins wait at most this long before detaching a
/// producer stalled inside third-party environment work. A cooperative
/// producer observes the stop signal within one step plus one park wait.
pub(super) const PRODUCER_JOIN_TIMEOUT: Duration = Duration::from_secs(5);
const PRODUCER_JOIN_POLL: Duration = Duration::from_millis(1);

/// One environment step as published by the producer.
#[derive(Clone, Debug)]
pub(super) struct ProducedStep {
    pub(super) scene: Scene,
    pub(super) reward: f64,
    pub(super) terminated: bool,
    pub(super) truncated: bool,
}

/// Environment seam stepped on the producer thread; an adapter owns its
/// action policy.
pub(super) trait ProducerEnvironment {
    fn reset(&mut self) -> Result<Scene, String>;
    fn step(&mut self) -> Result<ProducedStep, String>;
    fn close(&mut self) -> Result<(), String>;
}

/// Builds the environment on the producer thread.
pub(super) type EnvironmentFactory =
    Box<dyn FnOnce() -> Result<Box<dyn ProducerEnvironment>, String> + Send + 'static>;

/// Latest-wins slots and the lossy telemetry sink the producer publishes to.
pub(super) struct ProducerChannels {
    pub(super) sink: ViewerSink,
    pub(super) frames: FrameSlot<DashboardFrame>,
    pub(super) progress: ProgressSlot,
}

/// Run length, pacing, and join policy of one producer.
#[derive(Clone, Copy, Debug)]
pub(super) struct ProducerConfig {
    /// Completed steps after which the producer finishes on its own.
    pub(super) target: u64,
    /// Park between steps; the stop signal unparks it.
    pub(super) wait: Duration,
    /// Bound on the shutdown join before the thread is detached.
    pub(super) join_timeout: Duration,
}

/// State shared between the producer thread and its handle.
struct ProducerControl {
    stop: Arc<AtomicBool>,
    completed: Arc<AtomicU64>,
    environment_created: Arc<AtomicBool>,
    environment_closed: Arc<AtomicBool>,
}

/// Owning handle of the producer thread.
///
/// Dropping the handle performs [`Self::shutdown`], so the thread is stopped
/// and joined (or reported as detached) however its owner goes away.
#[derive(Debug)]
pub(super) struct Producer {
    stop: Arc<AtomicBool>,
    environment_created: Arc<AtomicBool>,
    environment_closed: Arc<AtomicBool>,
    worker: Option<JoinHandle<Result<(), DashboardError>>>,
    join_timeout: Duration,
    closed: bool,
    close_error: Option<DashboardError>,
}

impl Producer {
    /// Spawns the producer thread; `factory` runs on that thread.
    pub(super) fn spawn(
        factory: EnvironmentFactory,
        channels: ProducerChannels,
        config: ProducerConfig,
    ) -> Result<Self, DashboardError> {
        let stop = Arc::new(AtomicBool::new(false));
        let environment_created = Arc::new(AtomicBool::new(false));
        let environment_closed = Arc::new(AtomicBool::new(false));
        let control = ProducerControl {
            stop: Arc::clone(&stop),
            completed: Arc::new(AtomicU64::new(0)),
            environment_created: Arc::clone(&environment_created),
            environment_closed: Arc::clone(&environment_closed),
        };
        let worker = thread::Builder::new()
            .name("gymnasium-dashboard-producer".to_string())
            .spawn(move || producer_entry(factory, channels, control, config))
            .map_err(|error| DashboardError::new(format!("spawn dashboard producer: {error}")))?;
        Ok(Self {
            stop,
            environment_created,
            environment_closed,
            worker: Some(worker),
            join_timeout: config.join_timeout,
            closed: false,
            close_error: None,
        })
    }

    /// A handle without a thread, for fixtures that publish directly.
    #[cfg(test)]
    pub(super) fn idle() -> Self {
        Self {
            stop: Arc::new(AtomicBool::new(false)),
            environment_created: Arc::new(AtomicBool::new(false)),
            environment_closed: Arc::new(AtomicBool::new(false)),
            worker: None,
            join_timeout: PRODUCER_JOIN_TIMEOUT,
            closed: false,
            close_error: None,
        }
    }

    /// Whether the thread has exited and awaits [`Self::reap_finished`].
    pub(super) fn is_finished(&self) -> bool {
        self.worker.as_ref().is_some_and(JoinHandle::is_finished)
    }

    /// Joins a producer whose thread has already finished and verifies the
    /// environment-close disposition. Callers must have observed
    /// [`Self::is_finished`], so the join returns without waiting.
    ///
    /// A failure already carries its full cleanup disposition and the thread
    /// is joined, so the handle marks itself closed and the later
    /// [`Self::shutdown`] reports `Ok` rather than duplicating the failure.
    pub(super) fn reap_finished(&mut self) -> Result<(), DashboardError> {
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
        let result = self.verify_environment_close(result);
        if result.is_err() {
            self.closed = true;
            self.close_error = None;
        }
        result
    }

    /// Stops the producer and joins it within `join_timeout`.
    ///
    /// The app owns the producer thread and therefore its join policy: the
    /// stop signal plus unpark releases a cooperative producer within one
    /// step plus one park wait, while a provider stalled inside third-party
    /// work cannot be cancelled from outside. After `join_timeout` the thread
    /// is detached and the returned error states what was cleaned up (the
    /// stop signal was delivered) and what was not (the thread was not
    /// joined; the environment close was not verified). Repeated calls replay
    /// the first result.
    pub(super) fn shutdown(&mut self) -> Result<(), DashboardError> {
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

    /// Confirms a completed shutdown; see `DashboardApp::verify_shutdown`.
    pub(super) fn verify_shutdown(&self) -> Result<(), DashboardError> {
        if !self.closed {
            return Err(DashboardError::new("dashboard was not closed"));
        }
        if let Some(error) = &self.close_error {
            return Err(error.clone());
        }
        if !self.environment_created.load(Ordering::Acquire) {
            return Err(DashboardError::new(
                "producer environment was never created",
            ));
        }
        if !self.environment_closed.load(Ordering::Acquire) {
            return Err(DashboardError::new(
                "producer environment close was not verified",
            ));
        }
        Ok(())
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
}

impl Drop for Producer {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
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
    let mut episode_return = 0.0;
    let mut episode_length = 0_u64;

    while control.completed.load(Ordering::Relaxed) < config.target
        && !control.stop.load(Ordering::Acquire)
    {
        let step = environment.step().map_err(DashboardError::new)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_panic_and_unverified_close_are_reported() {
        let mut panicked = Producer::idle();
        panicked.worker = Some(thread::spawn(|| -> Result<(), DashboardError> {
            panic!("orphan worker panic")
        }));
        let error = panicked.shutdown().expect_err("join panic must surface");
        assert!(
            error
                .primary
                .contains("producer thread panicked: orphan worker panic")
        );

        let mut unverified = Producer::idle();
        unverified
            .environment_created
            .store(true, Ordering::Release);
        let error = unverified
            .shutdown()
            .expect_err("missing close verification must surface");
        assert_eq!(error.primary, "producer did not verify environment close");
    }
}
