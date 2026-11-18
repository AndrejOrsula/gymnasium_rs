//! Opt-in background serialization: a [`TrajectoryWriter`] adapter that runs another writer on
//! one worker thread behind a byte-budgeted queue.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::{fmt, mem, panic};

use super::{TrajectoryBatch, TrajectoryWriter};
use crate::{GymnasiumError, GymnasiumResult};

/// Runs another [`TrajectoryWriter`] on a dedicated worker thread, so a format's encoding and
/// output overlap with the caller's stepping instead of running between steps.
///
/// [`write_batch`](TrajectoryWriter::write_batch) copies the batch, waits until the queue admits
/// it, and returns; the worker hands queued batches to the wrapped writer one at a time in
/// submission order. The queue is bounded by `max_queued_bytes`, charged with each batch's
/// deterministic logical bytes (the accounting the recorders' active-episode byte budget uses:
/// tensor shapes and values, info payloads and record headers, the batch's own included, excluding
/// allocator capacity and metadata) from admission until the wrapped writer returns from that
/// batch. Every charge is positive, so the budget also bounds a run of empty batches. A submission waits
/// while its charge would exceed the budget; a batch larger than the whole budget is admitted
/// alone once nothing is queued or being written. The copy waiting for admission is not charged.
///
/// The first error from the wrapped writer is latched: the worker writes no later batch and drops
/// the queued ones unwritten, and the next `write_batch` or [`finish`](TrajectoryWriter::finish)
/// returns that error unchanged; every later call returns an error naming the failed batch.
/// Acceptance is not completion: a caller that counts successful `write_batch` calls (such as a
/// streamed rollout's `chunks_written`) can count batches the wrapped writer never completed, and
/// a caller can return success before a background failure surfaces. The outcome is final only
/// when `finish` returns; [`Self::completed_batches`] reports how many batches the wrapped writer
/// completed.
///
/// `finish` drains the queue, joins the worker, then finishes the wrapped writer on the calling
/// thread, so the wrapped writer publishes exactly as it defines and only after every accepted
/// batch was written. After a latched failure `finish` returns the failure and does not finish
/// the wrapped writer, which a transactional writer leaves unpublished. Dropping the adapter
/// without `finish` also drains the queue and joins the worker, then drops the wrapped writer
/// unfinished. A panic in the wrapped writer resumes on the caller at the next `write_batch` or
/// `finish`; a drop discards it after the panic hook has reported it.
///
/// Opt-in: only `Send` writers qualify, and error timing differs from calling the wrapped writer
/// inline. Targets without threads, such as `wasm32-unknown-unknown`, fail at construction.
pub struct ThreadedTrajectoryWriter<W, O, A, R> {
    shared: Arc<Shared<O, A, R>>,
    worker: Option<JoinHandle<W>>,
    max_queued_bytes: usize,
    finished: bool,
}

impl<W, O, A, R> ThreadedTrajectoryWriter<W, O, A, R>
where
    W: TrajectoryWriter<O, A, R> + Send + 'static,
    O: Send + 'static,
    A: Send + 'static,
    R: Send + 'static,
{
    /// Moves `writer` onto a new worker thread with a queue bounded by `max_queued_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] if `max_queued_bytes` is zero, or
    /// [`GymnasiumError::IoError`] if the platform cannot start the worker thread; either way
    /// `writer` is dropped unfinished.
    pub fn new(writer: W, max_queued_bytes: usize) -> GymnasiumResult<Self> {
        if max_queued_bytes == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "Threaded trajectory writer requires a positive queued-byte budget; no worker \
                 thread was started"
                    .to_string(),
            ));
        }
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue {
                batches: VecDeque::new(),
                charged_bytes: 0,
                peak_charged_bytes: 0,
                completed_batches: 0,
                closed: false,
                worker_exited: false,
                failure: None,
            }),
            queued: Condvar::new(),
            released: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("gymnasium-trajectory-writer".to_string())
            .spawn(move || run_worker(&worker_shared, writer))?;
        Ok(Self {
            shared,
            worker: Some(worker),
            max_queued_bytes,
            finished: false,
        })
    }
}

impl<W, O, A, R> ThreadedTrajectoryWriter<W, O, A, R> {
    /// The queued-byte budget.
    #[must_use]
    pub const fn max_queued_bytes(&self) -> usize {
        self.max_queued_bytes
    }

    /// Bytes charged now: queued batches plus the batch being written.
    #[must_use]
    pub fn queued_bytes(&self) -> usize {
        self.shared.lock().charged_bytes
    }

    /// The largest charge the queue has held. It exceeds [`Self::max_queued_bytes`] only while a
    /// single batch larger than the budget was admitted alone.
    #[must_use]
    pub fn peak_queued_bytes(&self) -> usize {
        self.shared.lock().peak_charged_bytes
    }

    /// Batches the wrapped writer has written successfully.
    #[must_use]
    pub fn completed_batches(&self) -> usize {
        self.shared.lock().completed_batches
    }

    /// Closes the queue and joins the worker once; the worker writes every batch still queued
    /// unless a failure is latched.
    fn close_and_join(&mut self) -> Option<thread::Result<W>> {
        let worker = self.worker.take()?;
        self.shared.lock().closed = true;
        self.shared.queued.notify_one();
        Some(worker.join())
    }

    /// The worker exited without a latched failure, so the wrapped writer panicked: resume that
    /// panic on the caller.
    fn worker_lost(&mut self) -> GymnasiumError {
        self.finished = true;
        match self.close_and_join() {
            Some(Err(payload)) => panic::resume_unwind(payload),
            Some(Ok(_)) | None => GymnasiumError::ValueError(
                "Threaded trajectory writer's worker thread exited unexpectedly; no later batch \
                 was written"
                    .to_string(),
            ),
        }
    }
}

impl<W, O, A, R> TrajectoryWriter<O, A, R> for ThreadedTrajectoryWriter<W, O, A, R>
where
    W: TrajectoryWriter<O, A, R>,
    O: Clone,
    A: Clone,
    R: Clone,
{
    fn write_batch(&mut self, batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<()> {
        if self.finished {
            return Err(already_finished());
        }
        let charge = super::recorder::batch_logical_bytes(batch);
        let copy = batch.clone();
        let mut queue = self.shared.lock();
        loop {
            if let Some(error) = queue.report_failure() {
                return Err(error);
            }
            if queue.worker_exited {
                drop(queue);
                return Err(self.worker_lost());
            }
            if queue.charged_bytes == 0
                || queue.charged_bytes.saturating_add(charge) <= self.max_queued_bytes
            {
                break;
            }
            queue = self
                .shared
                .released
                .wait(queue)
                .unwrap_or_else(PoisonError::into_inner);
        }
        queue.charged_bytes = queue.charged_bytes.saturating_add(charge);
        queue.peak_charged_bytes = queue.peak_charged_bytes.max(queue.charged_bytes);
        queue.batches.push_back(Queued {
            batch: copy,
            charge,
        });
        drop(queue);
        self.shared.queued.notify_one();
        Ok(())
    }

    fn finish(&mut self) -> GymnasiumResult<()> {
        if self.finished {
            return Err(already_finished());
        }
        self.finished = true;
        let mut writer = match self.close_and_join() {
            Some(Ok(writer)) => writer,
            Some(Err(payload)) => panic::resume_unwind(payload),
            None => return Err(already_finished()),
        };
        if let Some(error) = self.shared.lock().report_failure() {
            return Err(error);
        }
        writer.finish()
    }
}

impl<W, O, A, R> Drop for ThreadedTrajectoryWriter<W, O, A, R> {
    fn drop(&mut self) {
        // Drains accepted batches into the wrapped writer, then drops it unfinished. A worker
        // panic was already reported by the panic hook, so it is not raised again here.
        drop(self.close_and_join());
    }
}

impl<W, O, A, R> fmt::Debug for ThreadedTrajectoryWriter<W, O, A, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let queue = self.shared.lock();
        f.debug_struct("ThreadedTrajectoryWriter")
            .field("max_queued_bytes", &self.max_queued_bytes)
            .field("queued_bytes", &queue.charged_bytes)
            .field("queued_batches", &queue.batches.len())
            .field("completed_batches", &queue.completed_batches)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

fn already_finished() -> GymnasiumError {
    GymnasiumError::ValueError(
        "Threaded trajectory writer was already finished; the wrapped writer was not called"
            .to_string(),
    )
}

struct Shared<O, A, R> {
    queue: Mutex<Queue<O, A, R>>,
    /// Wakes the worker: a batch was queued or the queue was closed.
    queued: Condvar,
    /// Wakes the producer: charged bytes were released, a failure was latched, or the worker
    /// exited.
    released: Condvar,
}

impl<O, A, R> Shared<O, A, R> {
    fn lock(&self) -> MutexGuard<'_, Queue<O, A, R>> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Blocks until a batch is queued; `None` once the queue is closed and empty.
    fn next_batch(&self) -> Option<Queued<O, A, R>> {
        let mut queue = self.lock();
        loop {
            if let Some(next) = queue.batches.pop_front() {
                return Some(next);
            }
            if queue.closed {
                return None;
            }
            queue = self
                .queued
                .wait(queue)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Releases a written batch's charge and records its outcome. A failure is latched, and the
    /// still-queued batches are returned so they are dropped outside the lock.
    fn complete(
        &self,
        charge: usize,
        result: GymnasiumResult<()>,
    ) -> Result<(), VecDeque<Queued<O, A, R>>> {
        let mut queue = self.lock();
        queue.charged_bytes = queue.charged_bytes.saturating_sub(charge);
        let outcome = match result {
            Ok(()) => {
                queue.completed_batches += 1;
                Ok(())
            }
            Err(error) => {
                let batch = queue.completed_batches + 1;
                queue.failure = Some(Failure::Pending { batch, error });
                queue.charged_bytes = 0;
                Err(mem::take(&mut queue.batches))
            }
        };
        drop(queue);
        self.released.notify_all();
        outcome
    }
}

struct Queue<O, A, R> {
    batches: VecDeque<Queued<O, A, R>>,
    /// Logical bytes of the queued batches plus the batch being written.
    charged_bytes: usize,
    peak_charged_bytes: usize,
    completed_batches: usize,
    closed: bool,
    worker_exited: bool,
    failure: Option<Failure>,
}

impl<O, A, R> Queue<O, A, R> {
    /// The latched failure: the original error once, then an error naming the failed batch.
    fn report_failure(&mut self) -> Option<GymnasiumError> {
        let batch = match self.failure.take()? {
            Failure::Pending { batch, error } => {
                self.failure = Some(Failure::Reported { batch });
                return Some(error);
            }
            Failure::Reported { batch } => batch,
        };
        self.failure = Some(Failure::Reported { batch });
        Some(GymnasiumError::ValueError(format!(
            "Threaded trajectory writer already failed on batch {batch}; later batches were \
             not written and the wrapped writer was not finished"
        )))
    }
}

struct Queued<O, A, R> {
    batch: TrajectoryBatch<O, A, R>,
    charge: usize,
}

enum Failure {
    /// The wrapped writer's error, not yet returned to the caller.
    Pending { batch: usize, error: GymnasiumError },
    /// The error was returned; `batch` is the one-based index of the failed batch.
    Reported { batch: usize },
}

/// Marks the worker as exited on every path, including a panic in the wrapped writer, and wakes
/// a producer waiting for queue space.
struct WorkerExit<'shared, O, A, R>(&'shared Shared<O, A, R>);

impl<O, A, R> Drop for WorkerExit<'_, O, A, R> {
    fn drop(&mut self) {
        self.0.lock().worker_exited = true;
        self.0.released.notify_all();
    }
}

fn run_worker<W, O, A, R>(shared: &Shared<O, A, R>, mut writer: W) -> W
where
    W: TrajectoryWriter<O, A, R>,
{
    let _exit = WorkerExit(shared);
    while let Some(Queued { batch, charge }) = shared.next_batch() {
        let result = writer.write_batch(&batch);
        drop(batch);
        if let Err(discarded) = shared.complete(charge, result) {
            drop(discarded);
            break;
        }
    }
    writer
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Info;
    #[cfg(feature = "arrow")]
    use crate::dataset::ArrowIpcTrajectoryWriter;
    use crate::dataset::{
        AutoResetMode, DatasetMetadata, Episode, JsonlTrajectoryWriter, ResetRecord, TensorRecord,
    };
    use std::fs::File;
    use std::panic;
    use std::panic::AssertUnwindSafe;
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::Duration;

    /// How long a test waits to confirm a submission is still blocked. A correct queue never
    /// admits within it; the value only bounds how quickly a broken bound is detected.
    const BLOCKED: Duration = Duration::from_millis(200);

    type Batch = TrajectoryBatch<f32, usize, f32>;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        Accepted(usize),
        Started(usize),
        Written(usize),
        Failed(usize),
        Finished,
        Dropped,
    }

    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<Event>>>);

    impl Log {
        fn push(&self, event: Event) {
            self.0.lock().unwrap().push(event);
        }

        fn events(&self) -> Vec<Event> {
            self.0.lock().unwrap().clone()
        }

        fn position(&self, event: Event) -> usize {
            self.events()
                .iter()
                .position(|candidate| *candidate == event)
                .unwrap_or_else(|| panic!("{event:?} missing from {:?}", self.events()))
        }
    }

    /// A deterministic slow writer: each `write_batch` blocks until the test releases one permit.
    struct GatedWriter {
        log: Log,
        permits: mpsc::Receiver<()>,
        fail_on: Option<usize>,
        panic_on: Option<usize>,
    }

    impl GatedWriter {
        fn new(log: &Log) -> (Self, mpsc::Sender<()>) {
            let (release, permits) = mpsc::channel();
            let writer = Self {
                log: log.clone(),
                permits,
                fail_on: None,
                panic_on: None,
            };
            (writer, release)
        }
    }

    impl TrajectoryWriter<f32, usize, f32> for GatedWriter {
        fn write_batch(&mut self, batch: &Batch) -> GymnasiumResult<()> {
            let id = batch_id(batch);
            self.log.push(Event::Started(id));
            self.permits.recv().expect("the test releases every batch");
            assert_ne!(
                self.panic_on,
                Some(id),
                "injected writer panic on batch {id}"
            );
            if self.fail_on == Some(id) {
                self.log.push(Event::Failed(id));
                return Err(GymnasiumError::ValueError(format!(
                    "injected writer failure on batch {id}"
                )));
            }
            self.log.push(Event::Written(id));
            Ok(())
        }

        fn finish(&mut self) -> GymnasiumResult<()> {
            self.log.push(Event::Finished);
            Ok(())
        }
    }

    impl Drop for GatedWriter {
        fn drop(&mut self) {
            self.log.push(Event::Dropped);
        }
    }

    /// One episode whose reset observation holds `values` floats; the worker index is the id.
    fn batch(id: usize, values: usize) -> Batch {
        let episode = Episode {
            worker_index: Some(id),
            auto_reset_mode: AutoResetMode::None,
            reset: ResetRecord {
                observation: TensorRecord::new(vec![values], vec![0.0; values]).unwrap(),
                info: Info::default(),
            },
            transitions: Vec::new(),
        };
        TrajectoryBatch::new(DatasetMetadata::new("threaded", "Test-v0"), vec![episode])
    }

    fn batch_id(batch: &Batch) -> usize {
        batch.episodes()[0].worker_index().unwrap()
    }

    fn release(permits: &mpsc::Sender<()>, count: usize) {
        for _ in 0..count {
            permits.send(()).unwrap();
        }
    }

    /// Blocks every batch, empty ones included, until the test releases one permit.
    struct BlockingWriter(mpsc::Receiver<()>);

    impl TrajectoryWriter<f32, usize, f32> for BlockingWriter {
        fn write_batch(&mut self, _batch: &Batch) -> GymnasiumResult<()> {
            self.0.recv().expect("the test releases every batch");
            Ok(())
        }

        fn finish(&mut self) -> GymnasiumResult<()> {
            Ok(())
        }
    }

    #[test]
    fn empty_batches_are_charged_so_the_budget_bounds_them() {
        let empty = Batch::new(DatasetMetadata::new("threaded", "Test-v0"), Vec::new());
        let charge = super::super::recorder::batch_logical_bytes(&empty);
        assert!(charge > 0, "an empty batch charges its record header");
        let (permits, blocked) = mpsc::channel();
        let mut threaded =
            ThreadedTrajectoryWriter::new(BlockingWriter(blocked), 2 * charge).unwrap();
        let (accepted_tx, accepted) = mpsc::channel();

        thread::scope(|scope| {
            let producer = scope.spawn(|| {
                for id in 1..=4 {
                    threaded.write_batch(&empty)?;
                    accepted_tx.send(id).unwrap();
                }
                threaded.finish()
            });

            assert_eq!(accepted.recv().unwrap(), 1);
            assert_eq!(accepted.recv().unwrap(), 2);
            // The writer holds the first batch, so a third would exceed the two-batch budget.
            assert_eq!(
                accepted.recv_timeout(BLOCKED),
                Err(RecvTimeoutError::Timeout)
            );
            release(&permits, 4);
            assert_eq!(accepted.recv().unwrap(), 3);
            assert_eq!(accepted.recv().unwrap(), 4);
            producer.join().unwrap().unwrap();
        });
        assert_eq!(threaded.completed_batches(), 4);
        assert_eq!(threaded.peak_queued_bytes(), 2 * charge);
    }

    #[test]
    fn slow_writer_overlaps_bounds_queued_bytes_preserves_order_and_finishes_cleanly() {
        let log = Log::default();
        let (writer, permits) = GatedWriter::new(&log);
        let charge = super::super::recorder::batch_logical_bytes(&batch(0, 64));
        let mut threaded = ThreadedTrajectoryWriter::new(writer, 2 * charge).unwrap();
        let (accepted_tx, accepted) = mpsc::channel();

        thread::scope(|scope| {
            let producer = scope.spawn(|| {
                for id in 1..=4 {
                    threaded.write_batch(&batch(id, 64)).unwrap();
                    log.push(Event::Accepted(id));
                    accepted_tx.send(id).unwrap();
                }
                threaded.finish()
            });

            // Overlap: two batches are accepted while the writer still holds the first.
            assert_eq!(accepted.recv().unwrap(), 1);
            assert_eq!(accepted.recv().unwrap(), 2);
            assert!(
                !log.events().contains(&Event::Written(1)),
                "{:?}",
                log.events()
            );
            // Bound: the third batch would charge three batches against a two-batch budget.
            assert_eq!(
                accepted.recv_timeout(BLOCKED),
                Err(RecvTimeoutError::Timeout)
            );
            release(&permits, 1);
            assert_eq!(accepted.recv().unwrap(), 3);
            assert!(log.position(Event::Written(1)) < log.position(Event::Accepted(3)));
            release(&permits, 3);
            assert_eq!(accepted.recv().unwrap(), 4);
            producer.join().unwrap().unwrap();
        });

        let written: Vec<_> = log
            .events()
            .into_iter()
            .filter(|event| matches!(event, Event::Written(_)))
            .collect();
        assert_eq!(
            written,
            [1, 2, 3, 4].map(Event::Written),
            "chunk order must be preserved"
        );
        // Clean shutdown: finish drained every batch, finished the wrapped writer once, and
        // joined the worker (which released the writer) before returning.
        assert_eq!(
            log.events()[log.events().len() - 2..],
            [Event::Finished, Event::Dropped]
        );
        assert_eq!(threaded.peak_queued_bytes(), 2 * charge);
        assert!(threaded.peak_queued_bytes() <= threaded.max_queued_bytes());
        assert_eq!(threaded.queued_bytes(), 0);
        assert_eq!(threaded.completed_batches(), 4);
        assert!(
            threaded
                .write_batch(&batch(5, 1))
                .unwrap_err()
                .to_string()
                .contains("already finished")
        );
        assert!(
            threaded
                .finish()
                .unwrap_err()
                .to_string()
                .contains("already finished")
        );
    }

    #[test]
    fn batch_larger_than_the_budget_is_admitted_alone() {
        let log = Log::default();
        let (writer, permits) = GatedWriter::new(&log);
        let charge = super::super::recorder::batch_logical_bytes(&batch(0, 64));
        let mut threaded = ThreadedTrajectoryWriter::new(writer, charge / 2).unwrap();
        let (accepted_tx, accepted) = mpsc::channel();

        thread::scope(|scope| {
            let producer = scope.spawn(|| {
                for id in 1..=2 {
                    threaded.write_batch(&batch(id, 64)).unwrap();
                    log.push(Event::Accepted(id));
                    accepted_tx.send(id).unwrap();
                }
                threaded.finish()
            });

            assert_eq!(accepted.recv().unwrap(), 1);
            assert_eq!(
                accepted.recv_timeout(BLOCKED),
                Err(RecvTimeoutError::Timeout)
            );
            release(&permits, 1);
            assert_eq!(accepted.recv().unwrap(), 2);
            assert!(log.position(Event::Written(1)) < log.position(Event::Accepted(2)));
            release(&permits, 1);
            producer.join().unwrap().unwrap();
        });

        assert_eq!(threaded.peak_queued_bytes(), charge);
        assert_eq!(threaded.completed_batches(), 2);
    }

    #[test]
    fn first_writer_error_is_latched_for_the_next_write_and_finish() {
        let log = Log::default();
        let (mut writer, permits) = GatedWriter::new(&log);
        writer.fail_on = Some(2);
        let charge = super::super::recorder::batch_logical_bytes(&batch(0, 64));
        let mut threaded = ThreadedTrajectoryWriter::new(writer, 2 * charge).unwrap();
        release(&permits, 2);

        threaded.write_batch(&batch(1, 64)).unwrap();
        threaded.write_batch(&batch(2, 64)).unwrap();
        // Twice the per-batch charge: admitted only once nothing is charged, which is after the
        // failing batch released its charge and latched its error in the same critical section.
        let error = threaded.write_batch(&batch(3, 2 * 64 + 16)).unwrap_err();
        assert!(
            matches!(&error, GymnasiumError::ValueError(message) if message == "injected writer failure on batch 2"),
            "{error:?}"
        );
        let later = threaded.write_batch(&batch(4, 1)).unwrap_err();
        assert!(
            later.to_string().contains("already failed on batch 2"),
            "{later}"
        );
        let finish = threaded.finish().unwrap_err();
        assert!(
            finish.to_string().contains("already failed on batch 2"),
            "{finish}"
        );

        assert_eq!(threaded.completed_batches(), 1);
        assert_eq!(
            log.events(),
            [
                Event::Started(1),
                Event::Written(1),
                Event::Started(2),
                Event::Failed(2),
                Event::Dropped,
            ],
            "no batch after the failure reaches the writer and the writer is not finished"
        );
    }

    #[test]
    fn failure_discards_queued_batches_and_is_returned_by_finish() {
        let log = Log::default();
        let (mut writer, permits) = GatedWriter::new(&log);
        writer.fail_on = Some(2);
        let mut threaded = ThreadedTrajectoryWriter::new(writer, usize::MAX).unwrap();

        for id in 1..=3 {
            threaded.write_batch(&batch(id, 8)).unwrap();
        }
        release(&permits, 2);
        let error = threaded.finish().unwrap_err();

        assert!(
            matches!(&error, GymnasiumError::ValueError(message) if message == "injected writer failure on batch 2"),
            "{error:?}"
        );
        assert_eq!(threaded.completed_batches(), 1);
        assert_eq!(threaded.queued_bytes(), 0);
        assert_eq!(
            log.events(),
            [
                Event::Started(1),
                Event::Written(1),
                Event::Started(2),
                Event::Failed(2),
                Event::Dropped,
            ]
        );
    }

    #[test]
    fn drop_without_finish_drains_then_drops_the_writer_unfinished() {
        let log = Log::default();
        let (writer, permits) = GatedWriter::new(&log);
        let mut threaded = ThreadedTrajectoryWriter::new(writer, usize::MAX).unwrap();
        release(&permits, 3);
        for id in 1..=3 {
            threaded.write_batch(&batch(id, 8)).unwrap();
        }
        drop(threaded);

        let events = log.events();
        assert_eq!(events.last(), Some(&Event::Dropped), "{events:?}");
        assert!(!events.contains(&Event::Finished), "{events:?}");
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::Written(_)))
                .count(),
            3
        );
    }

    #[test]
    fn writer_panic_resumes_on_the_caller() {
        let log = Log::default();
        let (mut writer, permits) = GatedWriter::new(&log);
        writer.panic_on = Some(1);
        let mut threaded = ThreadedTrajectoryWriter::new(writer, usize::MAX).unwrap();
        release(&permits, 1);
        threaded.write_batch(&batch(1, 8)).unwrap();

        let payload = panic::catch_unwind(AssertUnwindSafe(|| threaded.finish()))
            .expect_err("the worker's panic resumes on the caller");
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        assert!(
            message.contains("injected writer panic on batch 1"),
            "{message}"
        );
        assert!(log.events().contains(&Event::Dropped));
        assert!(
            threaded
                .write_batch(&batch(2, 8))
                .unwrap_err()
                .to_string()
                .contains("already finished")
        );
    }

    #[test]
    fn zero_budget_is_rejected_before_a_thread_starts() {
        let log = Log::default();
        let (writer, _permits) = GatedWriter::new(&log);
        let error = ThreadedTrajectoryWriter::<_, f32, usize, f32>::new(writer, 0).unwrap_err();
        assert!(
            matches!(&error, GymnasiumError::InvalidConfigError(message) if message.contains("positive queued-byte budget")),
            "{error:?}"
        );
        assert_eq!(log.events(), [Event::Dropped]);
    }

    #[test]
    fn shipped_file_writers_qualify() {
        fn wraps<W: TrajectoryWriter<f32, usize, f32> + Send + 'static>() {}

        wraps::<JsonlTrajectoryWriter<File>>();
        #[cfg(feature = "arrow")]
        wraps::<ArrowIpcTrajectoryWriter<File>>();
    }
}
