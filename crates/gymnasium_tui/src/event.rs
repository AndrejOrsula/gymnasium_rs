//! Bounded, best-effort viewer telemetry and latest-state slots.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use thiserror::Error;

use crate::SeriesKey;

/// Why a bounded event drain stopped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DrainState {
    /// The requested bound was reached. More events may remain queued.
    LimitReached,
    /// The channel is still connected but currently empty.
    Empty,
    /// Every producer has gone away and the queue is empty.
    Disconnected,
}

/// Result of one bounded receiver drain.
#[must_use]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DrainReport {
    /// Number of events consumed by the drain.
    pub drained: usize,
    /// Why draining stopped.
    pub state: DrainState,
}

/// Result of a non-blocking telemetry publication.
#[must_use]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PublishOutcome {
    /// The event entered the bounded channel.
    Enqueued,
    /// The event was dropped because the channel was full.
    DroppedFull,
    /// The event was dropped because the receiver was gone.
    DroppedDisconnected,
}

/// Error returned while constructing a viewer channel.
#[must_use]
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum ViewerChannelError {
    /// A bounded channel requires a positive capacity.
    #[error("viewer channel capacity must be non-zero")]
    ZeroCapacity,
}

/// The terminal reason for an episode ending.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EpisodeOutcome {
    /// The episode ended by termination.
    Terminated,
    /// The episode ended by truncation.
    Truncated,
    /// Both terminal flags were set at the episode boundary.
    TerminatedAndTruncated,
}

impl EpisodeOutcome {
    /// Builds an outcome only when at least one terminal flag is set.
    #[must_use]
    pub const fn from_flags(terminated: bool, truncated: bool) -> Option<Self> {
        match (terminated, truncated) {
            (true, false) => Some(Self::Terminated),
            (false, true) => Some(Self::Truncated),
            (true, true) => Some(Self::TerminatedAndTruncated),
            (false, false) => None,
        }
    }

    /// Returns the stable lowercase label used by the episode table.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Terminated => "terminated",
            Self::Truncated => "truncated",
            Self::TerminatedAndTruncated => "terminated+truncated",
        }
    }
}

/// In-process, best-effort telemetry consumed by terminal viewers.
///
/// This type deliberately has no serialization contract.
#[derive(Clone, Debug, PartialEq)]
pub enum ViewerEvent {
    /// One environment step a worker took.
    Step {
        /// Worker that produced the environment step.
        worker: usize,
        /// Reward returned by the step.
        reward: f64,
        /// Whether the step terminated the episode.
        terminated: bool,
        /// Whether the step truncated the episode.
        truncated: bool,
    },
    /// A worker finished an episode.
    EpisodeEnd {
        /// Worker that completed the episode.
        worker: usize,
        /// Sum of rewards accumulated during the episode.
        episode_return: f64,
        /// Number of environment steps in the episode.
        length: u64,
        /// Terminal outcome reported by the environment.
        outcome: EpisodeOutcome,
    },
    /// One scalar sample of a named metric series.
    Metric {
        /// Environment step associated with the metric.
        step: u64,
        /// Structural identity of the metric series.
        key: SeriesKey,
        /// Human-readable label shown in the viewer.
        label: String,
        /// Metric value at `step`.
        value: f64,
    },
    /// A change in the viewer's phase or status text.
    Status {
        /// Current viewer phase.
        phase: String,
        /// Human-readable status detail.
        message: String,
    },
}

/// Cheaply cloned, non-blocking producer handle.
#[derive(Clone, Debug)]
pub struct ViewerSink {
    sender: SyncSender<ViewerEvent>,
    dropped: Arc<AtomicU64>,
}

impl ViewerSink {
    /// Attempts to publish without ever waiting for the receiver.
    pub fn publish(&self, event: ViewerEvent) -> PublishOutcome {
        match self.sender.try_send(event) {
            Ok(()) => PublishOutcome::Enqueued,
            Err(TrySendError::Full(_)) => {
                record_drop(&self.dropped, "full");
                PublishOutcome::DroppedFull
            }
            Err(TrySendError::Disconnected(_)) => {
                record_drop(&self.dropped, "disconnected");
                PublishOutcome::DroppedDisconnected
            }
        }
    }

    /// Number of events rejected by a full or disconnected channel.
    #[must_use]
    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// Single-consumer side of a bounded viewer channel.
#[derive(Debug)]
pub struct ViewerReceiver {
    receiver: Receiver<ViewerEvent>,
    dropped: Arc<AtomicU64>,
}

impl ViewerReceiver {
    /// Waits for one event for at most `timeout`.
    ///
    /// # Errors
    ///
    /// Returns [`RecvTimeoutError::Timeout`] if no event arrives within
    /// `timeout`, or [`RecvTimeoutError::Disconnected`] once every
    /// [`ViewerSink`] has been dropped and the queue is empty.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<ViewerEvent, RecvTimeoutError> {
        self.receiver.recv_timeout(timeout)
    }

    /// Drains at most `limit` events without consuming a look-ahead event.
    pub fn drain_pending(&self, limit: usize, mut consume: impl FnMut(ViewerEvent)) -> DrainReport {
        if limit == 0 {
            return DrainReport {
                drained: 0,
                state: DrainState::LimitReached,
            };
        }

        let mut drained = 0;
        while drained < limit {
            match self.receiver.try_recv() {
                Ok(event) => {
                    consume(event);
                    drained += 1;
                }
                Err(TryRecvError::Empty) => {
                    return DrainReport {
                        drained,
                        state: DrainState::Empty,
                    };
                }
                Err(TryRecvError::Disconnected) => {
                    return DrainReport {
                        drained,
                        state: DrainState::Disconnected,
                    };
                }
            }
        }
        DrainReport {
            drained,
            state: DrainState::LimitReached,
        }
    }

    /// Shared number of rejected publications.
    #[must_use]
    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// Creates one bounded, non-blocking viewer channel.
///
/// # Errors
///
/// Returns [`ViewerChannelError::ZeroCapacity`] if `capacity` is zero.
pub fn viewer_channel(capacity: usize) -> Result<(ViewerSink, ViewerReceiver), ViewerChannelError> {
    if capacity == 0 {
        return Err(ViewerChannelError::ZeroCapacity);
    }
    let (sender, receiver) = mpsc::sync_channel(capacity);
    let dropped = Arc::new(AtomicU64::new(0));
    Ok((
        ViewerSink {
            sender,
            dropped: Arc::clone(&dropped),
        },
        ViewerReceiver { receiver, dropped },
    ))
}

fn record_drop(counter: &AtomicU64, reason: &'static str) {
    #[allow(deprecated, reason = "try_update is unstable on the Rust 1.92 MSRV")]
    let previous = counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            Some(value.saturating_add(1))
        })
        .unwrap_or_else(|value| value);
    let dropped = previous.saturating_add(1);
    if dropped.is_power_of_two() {
        tracing::warn!(
            dropped_event_count = dropped,
            reason,
            "viewer event channel rejected events"
        );
    }
}

/// Latest-wins slot returning cheap snapshots that survive later overwrites.
#[derive(Debug)]
pub struct FrameSlot<T> {
    inner: Arc<Mutex<Option<Arc<T>>>>,
}

impl<T> Clone for FrameSlot<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> Default for FrameSlot<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> FrameSlot<T> {
    /// Creates an empty latest-value slot.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(None)),
        }
    }

    /// Replaces the current value and releases the superseded value unlocked.
    pub fn store(&self, value: T) {
        let superseded = {
            let mut slot = lock_recover(&self.inner);
            slot.replace(Arc::new(value))
        };
        drop(superseded);
    }

    /// Returns a cheap snapshot that remains valid after later stores.
    #[must_use]
    pub fn latest(&self) -> Option<Arc<T>> {
        lock_recover(&self.inner).as_ref().map(Arc::clone)
    }

    /// Removes the current value, dropping it after releasing the lock.
    pub fn clear(&self) {
        let superseded = {
            let mut slot = lock_recover(&self.inner);
            slot.take()
        };
        drop(superseded);
    }
}

/// Producer-stamped progress state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProgressSnapshot {
    /// Number of completed steps at this observation.
    pub completed: u64,
    /// Target number of steps for the invocation.
    pub target: u64,
    /// Monotonic timestamp when the producer created this snapshot.
    pub produced_at: Instant,
}

/// Bounded invocation baseline plus the latest producer state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProgressWindow {
    /// First snapshot observed for the current invocation.
    pub first: ProgressSnapshot,
    /// Most recently stored snapshot for the invocation.
    pub latest: ProgressSnapshot,
}

/// Latest-wins progress slot retaining the first invocation snapshot.
#[derive(Clone, Debug, Default)]
pub struct ProgressSlot {
    inner: Arc<Mutex<Option<ProgressWindow>>>,
}

impl ProgressSlot {
    /// Creates an empty progress slot.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stores a snapshot while preserving the invocation's first snapshot.
    pub fn store(&self, snapshot: ProgressSnapshot) {
        let mut window = lock_recover(&self.inner);
        match window.as_mut() {
            Some(window) => window.latest = snapshot,
            None => {
                *window = Some(ProgressWindow {
                    first: snapshot,
                    latest: snapshot,
                });
            }
        }
    }

    /// Returns the invocation baseline and latest progress snapshot.
    #[must_use]
    pub fn latest(&self) -> Option<ProgressWindow> {
        *lock_recover(&self.inner)
    }

    /// Clears the current invocation window.
    pub fn clear(&self) {
        *lock_recover(&self.inner) = None;
    }
}

/// Locks `mutex`, recovering the guard when a panicking holder poisoned it.
pub(crate) fn lock_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::sync::Weak;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::thread;

    use super::*;

    fn status(message: &str) -> ViewerEvent {
        ViewerEvent::Status {
            phase: "test".to_string(),
            message: message.to_string(),
        }
    }

    #[test]
    fn rejects_zero_capacity_and_reports_full_without_blocking() {
        assert_eq!(
            viewer_channel(0).unwrap_err(),
            ViewerChannelError::ZeroCapacity
        );
        let (sink, receiver) = viewer_channel(1).unwrap();
        assert_eq!(sink.publish(status("first")), PublishOutcome::Enqueued);
        assert_eq!(sink.publish(status("second")), PublishOutcome::DroppedFull);
        assert_eq!(sink.dropped_count(), 1);
        assert_eq!(receiver.dropped_count(), 1);
        assert_eq!(
            receiver.recv_timeout(Duration::ZERO).unwrap(),
            status("first")
        );
    }

    #[test]
    fn disconnected_publish_is_distinct_and_counter_saturates() {
        let (sink, receiver) = viewer_channel(1).unwrap();
        drop(receiver);
        assert_eq!(
            sink.publish(status("orphan")),
            PublishOutcome::DroppedDisconnected
        );
        sink.dropped.store(u64::MAX, Ordering::Relaxed);
        assert_eq!(
            sink.publish(status("still orphan")),
            PublishOutcome::DroppedDisconnected
        );
        assert_eq!(sink.dropped_count(), u64::MAX);
    }

    #[test]
    fn bounded_drain_never_consumes_lookahead_and_reports_states() {
        let (sink, receiver) = viewer_channel(3).unwrap();
        for message in ["one", "two", "three"] {
            assert_eq!(sink.publish(status(message)), PublishOutcome::Enqueued);
        }

        let mut messages = Vec::new();
        assert_eq!(
            receiver.drain_pending(0, |_| panic!("zero limit consumed an event")),
            DrainReport {
                drained: 0,
                state: DrainState::LimitReached,
            }
        );
        assert_eq!(
            receiver.drain_pending(2, |event| messages.push(event)),
            DrainReport {
                drained: 2,
                state: DrainState::LimitReached,
            }
        );
        assert_eq!(messages, [status("one"), status("two")]);
        assert_eq!(
            receiver.recv_timeout(Duration::ZERO).unwrap(),
            status("three"),
            "the bound check must not consume N+1"
        );
        assert_eq!(
            receiver.drain_pending(2, |_| {}),
            DrainReport {
                drained: 0,
                state: DrainState::Empty,
            }
        );
        drop(sink);
        assert_eq!(
            receiver.drain_pending(2, |_| {}),
            DrainReport {
                drained: 0,
                state: DrainState::Disconnected,
            }
        );
    }

    #[test]
    fn cloned_sinks_share_drop_accounting() {
        let (sink, receiver) = viewer_channel(1).unwrap();
        let cloned = sink.clone();
        assert_eq!(sink.publish(status("queued")), PublishOutcome::Enqueued);
        assert_eq!(cloned.publish(status("drop")), PublishOutcome::DroppedFull);
        assert_eq!(sink.dropped_count(), 1);
        assert_eq!(receiver.dropped_count(), 1);
    }

    struct DropProbe {
        slot: Weak<Mutex<Option<Arc<Self>>>>,
        dropped: Arc<AtomicUsize>,
        dropped_unlocked: Arc<AtomicBool>,
    }

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            let unlocked = self
                .slot
                .upgrade()
                .is_none_or(|slot| slot.try_lock().is_ok());
            self.dropped_unlocked.store(unlocked, Ordering::Relaxed);
        }
    }

    #[test]
    fn frame_snapshots_survive_overwrite_and_superseded_drop_is_unlocked() {
        let slot = FrameSlot::new();
        slot.store(String::from("first"));
        let first = slot.latest().unwrap();
        slot.store(String::from("second"));
        assert_eq!(first.as_str(), "first");
        assert_eq!(slot.latest().unwrap().as_str(), "second");

        let probe_slot = FrameSlot::new();
        let dropped = Arc::new(AtomicUsize::new(0));
        let dropped_unlocked = Arc::new(AtomicBool::new(false));
        probe_slot.store(DropProbe {
            slot: Arc::downgrade(&probe_slot.inner),
            dropped: Arc::clone(&dropped),
            dropped_unlocked: Arc::clone(&dropped_unlocked),
        });
        probe_slot.store(DropProbe {
            slot: Weak::new(),
            dropped: Arc::new(AtomicUsize::new(0)),
            dropped_unlocked: Arc::new(AtomicBool::new(false)),
        });
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        assert!(dropped_unlocked.load(Ordering::Relaxed));
    }

    #[test]
    fn frame_slot_recovers_from_poison_and_clear_is_unlocked() {
        let slot = FrameSlot::new();
        let poison = slot.clone();
        assert!(
            thread::spawn(move || {
                let _guard = poison.inner.lock().unwrap();
                panic!("poison frame slot");
            })
            .join()
            .is_err()
        );
        slot.store(7);
        assert_eq!(*slot.latest().unwrap(), 7);
        slot.clear();
        assert!(slot.latest().is_none());
    }

    #[test]
    fn progress_preserves_first_and_latest_and_recovers_from_poison() {
        let slot = ProgressSlot::new();
        let start = Instant::now();
        let first = ProgressSnapshot {
            completed: 20,
            target: 100,
            produced_at: start,
        };
        let latest = ProgressSnapshot {
            completed: 75,
            target: 100,
            produced_at: start + Duration::from_secs(5),
        };
        slot.store(first);
        slot.store(latest);
        assert_eq!(slot.latest(), Some(ProgressWindow { first, latest }));

        let poison = slot.clone();
        assert!(
            thread::spawn(move || {
                let _guard = poison.inner.lock().unwrap();
                panic!("poison progress slot");
            })
            .join()
            .is_err()
        );
        let final_snapshot = ProgressSnapshot {
            completed: 100,
            target: 100,
            produced_at: start + Duration::from_secs(10),
        };
        slot.store(final_snapshot);
        assert_eq!(
            slot.latest(),
            Some(ProgressWindow {
                first,
                latest: final_snapshot,
            })
        );
        slot.clear();
        assert!(slot.latest().is_none());
    }

    #[test]
    fn final_progress_survives_historical_event_overflow() {
        let (sink, receiver) = viewer_channel(1).unwrap();
        let progress = ProgressSlot::new();
        let start = Instant::now();
        progress.store(ProgressSnapshot {
            completed: 0,
            target: 2,
            produced_at: start,
        });
        assert_eq!(sink.publish(status("queued")), PublishOutcome::Enqueued);
        assert_eq!(sink.publish(status("dropped")), PublishOutcome::DroppedFull);
        let final_snapshot = ProgressSnapshot {
            completed: 2,
            target: 2,
            produced_at: start + Duration::from_secs(1),
        };
        progress.store(final_snapshot);

        assert_eq!(receiver.dropped_count(), 1);
        assert_eq!(progress.latest().unwrap().latest, final_snapshot);
    }

    #[test]
    fn episode_outcomes_preserve_both_flags_and_reject_neither() {
        assert_eq!(
            EpisodeOutcome::from_flags(true, false),
            Some(EpisodeOutcome::Terminated)
        );
        assert_eq!(
            EpisodeOutcome::from_flags(false, true),
            Some(EpisodeOutcome::Truncated)
        );
        assert_eq!(
            EpisodeOutcome::from_flags(true, true),
            Some(EpisodeOutcome::TerminatedAndTruncated)
        );
        assert_eq!(EpisodeOutcome::from_flags(false, false), None);
    }
}
