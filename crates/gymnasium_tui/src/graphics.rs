//! Optional terminal graphics protocol state.
//!
//! The public types in this module intentionally hide `ratatui-image` types.
//! A runner owns one session and protocol picker; applications receive a weak
//! [`GraphicsContext`] and create one [`GraphicsFrameState`] per displayed tile.
//!
//! # Shutdown ownership and join policy
//!
//! The runner session owns worker shutdown. Dropping the session (or the last
//! frame-state handle) closes a worker's request/response channels, which
//! releases an idle or currently sending worker immediately; native
//! resize/encode work is small and bounded. A worker stalled inside
//! third-party resize/encode work cannot be cancelled from outside, so every
//! join waits at most `WORKER_JOIN_TIMEOUT` per worker and then detaches the
//! thread. A detachment is recorded on the frame state's `last_error` (when
//! the state survives shutdown) and as a `tracing` warning, in both cases
//! stating what was cleaned up and what was not.

use std::{
    fmt,
    panic::{self, AssertUnwindSafe},
    sync::{
        Arc, Mutex, MutexGuard, Weak,
        mpsc::{self, Receiver, SyncSender, TryRecvError},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use gymnasium::RenderFrame;
use image::{DynamicImage, ImageBuffer, Rgb};
use ratatui_core::{
    buffer::Buffer,
    layout::Rect,
    widgets::{StatefulWidget, Widget},
};
use ratatui_image::{
    Resize, StatefulImage,
    picker::Picker,
    protocol::StatefulProtocol,
    thread::{ResizeRequest, ResizeResponse, ThreadProtocol},
};
use thiserror::Error;

use crate::{FrameWidget, FrameWidgetError};

/// Per-worker shutdown join policy: after a worker's channels are closed,
/// joins wait at most this long before detaching the thread. Channel teardown
/// releases every worker that is not stalled inside third-party resize/encode
/// work, so this bound is generous for healthy workers and exists only to
/// keep shutdown finite when a provider stalls.
const WORKER_JOIN_TIMEOUT: Duration = Duration::from_secs(5);
const WORKER_JOIN_POLL: Duration = Duration::from_millis(1);

/// A session-scoped handle used to create terminal graphics frame states.
///
/// The terminal runner owns the underlying session. Retaining this handle
/// beyond the runner lifetime does not retain terminal protocol state or worker
/// threads.
#[derive(Clone)]
pub struct GraphicsContext {
    session: Weak<GraphicsSessionInner>,
}

impl fmt::Debug for GraphicsContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GraphicsContext")
            .field("active", &(self.session.strong_count() != 0))
            .finish()
    }
}

impl GraphicsContext {
    /// Creates one mutable graphics protocol state for a displayed frame tile.
    ///
    /// # Errors
    ///
    /// Returns an error if the frame is invalid, the runner session has ended,
    /// or the resize/encode worker cannot be started.
    pub fn frame_state(&self, frame: &RenderFrame) -> Result<GraphicsFrameState, GraphicsError> {
        let session = self.session.upgrade().ok_or(GraphicsError::SessionClosed)?;
        let image = dynamic_image(frame)?;

        let (request_tx, request_rx) = mpsc::channel();
        let (response_tx, response_rx) = mpsc::sync_channel(1);
        let worker = spawn_worker(request_rx, response_tx)?;
        let protocol =
            ThreadProtocol::new(request_tx, Some(session.picker.new_resize_protocol(image)));
        let shared = Arc::new(GraphicsFrameShared {
            session: Arc::downgrade(&session),
            inner: Mutex::new(GraphicsFrameInner {
                protocol: Some(protocol),
                responses: Some(response_rx),
                worker: Some(worker),
                in_flight: false,
                pending: None,
                last_error: None,
                join_timeout: WORKER_JOIN_TIMEOUT,
            }),
        });
        lock_recover(&session.states).push(Arc::downgrade(&shared));
        Ok(GraphicsFrameState { shared })
    }
}

/// Interior-mutable protocol state for one displayed RGB frame tile.
///
/// The type implements [`Widget`] for `&GraphicsFrameState`, preserving the
/// terminal runner's immutable render callback. Resize and terminal-protocol
/// encoding is sent to a dedicated worker rather than performed by that
/// callback. Protocol rendering requires an area wholly contained by the
/// target buffer. A partially out-of-bounds area is a no-op because terminal
/// image protocols do not share portable cropping semantics.
///
/// While the first encode is still in flight — and permanently after the
/// worker has stopped — the tile draws nothing. [`Self::is_active`] and
/// [`Self::last_error`] expose that state as soon as it is observed (the
/// runner drains worker responses every loop iteration), so applications can
/// surface the failure or fall back to portable rendering such as
/// [`crate::ImageWidget`] instead of showing a silently blank tile.
#[derive(Clone)]
pub struct GraphicsFrameState {
    shared: Arc<GraphicsFrameShared>,
}

impl fmt::Debug for GraphicsFrameState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GraphicsFrameState")
            .field("active", &self.is_active())
            .field("last_error", &self.last_error())
            .finish()
    }
}

impl PartialEq for GraphicsFrameState {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }
}

impl GraphicsFrameState {
    /// Replaces the source frame while preserving this tile's worker.
    ///
    /// If a resize is already in flight, this overwrites the one pending source
    /// instead of queuing stale intermediate work.
    ///
    /// # Errors
    ///
    /// Returns an error if the frame is invalid, the runner session ended, or
    /// this frame state's worker has stopped.
    pub fn replace_frame(&self, frame: &RenderFrame) -> Result<(), GraphicsError> {
        let session = self
            .shared
            .session
            .upgrade()
            .ok_or(GraphicsError::SessionClosed)?;
        self.shared.drain_responses();
        if !lock_recover(&self.shared.inner).is_active() {
            return Err(GraphicsError::WorkerStopped);
        }
        let protocol = session.picker.new_resize_protocol(dynamic_image(frame)?);
        let mut inner = lock_recover(&self.shared.inner);
        inner.replace_protocol(protocol)
    }

    /// Returns the latest worker error, if encoding failed.
    #[must_use]
    pub fn last_error(&self) -> Option<String> {
        self.shared.drain_responses();
        lock_recover(&self.shared.inner).last_error.clone()
    }

    /// Reports whether the runner session still owns an active protocol worker.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.shared.drain_responses();
        lock_recover(&self.shared.inner).is_active()
    }
}

impl Widget for &GraphicsFrameState {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.is_empty() || area.intersection(*buf.area()) != area {
            return;
        }

        self.shared.drain_responses();
        let mut inner = lock_recover(&self.shared.inner);
        inner.render(area, buf);
    }
}

/// Failure while preparing optional terminal graphics state.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum GraphicsError {
    /// The RGB frame failed portable validation.
    #[error(transparent)]
    Frame(#[from] FrameWidgetError),
    /// The terminal runner no longer owns the graphics session.
    #[error("terminal graphics session is no longer active")]
    SessionClosed,
    /// The off-UI resize/encode worker could not be started.
    #[error("failed to start terminal graphics worker: {0}")]
    WorkerSpawn(String),
    /// The frame state's resize/encode worker has stopped.
    #[error("terminal graphics worker is no longer active")]
    WorkerStopped,
}

pub(crate) struct GraphicsSession {
    inner: Arc<GraphicsSessionInner>,
}

impl GraphicsSession {
    pub(crate) fn new(picker: Picker) -> Self {
        Self {
            inner: Arc::new(GraphicsSessionInner {
                picker,
                states: Mutex::new(Vec::new()),
            }),
        }
    }

    pub(crate) fn context(&self) -> GraphicsContext {
        GraphicsContext {
            session: Arc::downgrade(&self.inner),
        }
    }

    pub(crate) fn service(&self) -> bool {
        let states = {
            let mut registry = lock_recover(&self.inner.states);
            let mut states = Vec::with_capacity(registry.len());
            registry.retain(|weak| match weak.upgrade() {
                Some(state) => {
                    states.push(state);
                    true
                }
                None => false,
            });
            states
        };
        let mut redraw = false;
        for state in states {
            redraw |= state.drain_responses();
        }
        redraw
    }
}

struct GraphicsSessionInner {
    picker: Picker,
    states: Mutex<Vec<Weak<GraphicsFrameShared>>>,
}

impl Drop for GraphicsSessionInner {
    fn drop(&mut self) {
        let states = self
            .states
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for state in std::mem::take(states) {
            if let Some(state) = state.upgrade() {
                state.shutdown();
            }
        }
    }
}

struct GraphicsFrameShared {
    session: Weak<GraphicsSessionInner>,
    inner: Mutex<GraphicsFrameInner>,
}

impl GraphicsFrameShared {
    fn drain_responses(&self) -> bool {
        lock_recover(&self.inner).drain_responses()
    }

    fn shutdown(&self) {
        lock_recover(&self.inner).shutdown();
    }
}

impl Drop for GraphicsFrameShared {
    fn drop(&mut self) {
        self.inner
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .shutdown();
    }
}

struct GraphicsFrameInner {
    protocol: Option<ThreadProtocol>,
    responses: Option<Receiver<WorkerResponse>>,
    worker: Option<JoinHandle<()>>,
    in_flight: bool,
    pending: Option<StatefulProtocol>,
    last_error: Option<String>,
    join_timeout: Duration,
}

impl GraphicsFrameInner {
    fn is_active(&self) -> bool {
        self.protocol.is_some() && self.responses.is_some() && self.worker.is_some()
    }

    fn replace_protocol(&mut self, protocol: StatefulProtocol) -> Result<(), GraphicsError> {
        if !self.is_active() {
            return Err(GraphicsError::WorkerStopped);
        }
        if self.in_flight {
            self.pending = Some(protocol);
        } else if let Some(state) = self.protocol.as_mut() {
            state.replace_protocol(protocol);
            self.pending = None;
        }
        Ok(())
    }

    fn render(&mut self, area: Rect, buf: &mut Buffer) {
        if self.in_flight || !self.is_active() {
            return;
        }
        let Some(protocol) = self.protocol.as_mut() else {
            return;
        };
        if protocol.protocol_type().is_none() {
            return;
        }
        StatefulWidget::render(StatefulImage::new(), area, buf, protocol);
        self.in_flight = protocol.protocol_type().is_none();
        // The protocol image covers only its fitted size from the top-left, so
        // reset the rest of the area: a portable fallback drawn underneath
        // must not stay visible beside it.
        if let Some(size) = protocol.size_for(Resize::Fit(None), area.as_size()) {
            let drawn = Rect::new(area.x, area.y, size.width, size.height);
            for y in area.top()..area.bottom() {
                for x in area.left()..area.right() {
                    if !drawn.contains((x, y).into()) {
                        buf[(x, y)].reset();
                    }
                }
            }
        }
    }

    fn drain_responses(&mut self) -> bool {
        let mut redraw = false;
        loop {
            let response = match self.responses.as_ref().map(Receiver::try_recv) {
                Some(Ok(response)) => response,
                Some(Err(TryRecvError::Empty)) | None => break,
                Some(Err(TryRecvError::Disconnected)) => {
                    self.stop_worker("terminal graphics worker disconnected");
                    redraw = true;
                    break;
                }
            };

            match response {
                WorkerResponse::Complete(response) => {
                    redraw |= self.complete_resize(*response);
                }
                WorkerResponse::Failed(error) => {
                    redraw |= self.fail_resize(error);
                }
                WorkerResponse::Panicked => {
                    self.stop_worker("terminal graphics worker panicked");
                    redraw = true;
                    break;
                }
            }
        }
        redraw
    }

    fn complete_resize(&mut self, response: ResizeResponse) -> bool {
        if !self.in_flight {
            return false;
        }
        let Some(protocol) = self.protocol.as_mut() else {
            return false;
        };
        if !protocol.update_resized_protocol(response) {
            return false;
        }

        self.in_flight = false;
        match self.pending.take() {
            Some(pending) => {
                protocol.replace_protocol(pending);
            }
            None => {
                self.last_error = None;
            }
        }
        true
    }

    fn fail_resize(&mut self, error: String) -> bool {
        if !self.in_flight {
            return false;
        }
        self.in_flight = false;
        match self.pending.take() {
            Some(pending) => {
                if let Some(protocol) = self.protocol.as_mut() {
                    protocol.replace_protocol(pending);
                }
            }
            None => {
                self.last_error = Some(error);
            }
        }
        true
    }

    fn stop_worker(&mut self, error: &str) {
        self.protocol.take();
        self.pending.take();
        self.responses.take();
        self.in_flight = false;
        let mut message = error.to_string();
        if let Some(detached) = self.join_worker_bounded() {
            message.push_str("; ");
            message.push_str(&detached);
        }
        tracing::warn!(error = %message, "terminal graphics worker stopped");
        self.last_error = Some(message);
    }

    fn shutdown(&mut self) {
        // Dropping the only request sender makes an idle worker leave recv().
        self.protocol.take();
        self.pending.take();
        // Dropping the bounded receiver unblocks a worker currently sending.
        self.responses.take();
        self.in_flight = false;
        if let Some(detached) = self.join_worker_bounded() {
            self.last_error = Some(detached);
        }
    }

    /// Joins the worker within the module's shutdown join policy.
    ///
    /// The caller has already dropped the worker's channels, which releases
    /// any worker not stalled inside third-party resize/encode work. A thread
    /// still running after `join_timeout` cannot be cancelled from outside;
    /// it is detached, and the returned message states what was cleaned up
    /// (protocol state and channels) and what was not (the thread itself).
    fn join_worker_bounded(&mut self) -> Option<String> {
        let worker = self.worker.take()?;
        let deadline = Instant::now() + self.join_timeout;
        while !worker.is_finished() {
            if Instant::now() >= deadline {
                tracing::warn!(
                    timeout = ?self.join_timeout,
                    "terminal graphics worker stalled; thread detached after the join policy \
                     window"
                );
                drop(worker);
                return Some(format!(
                    "terminal graphics worker was not joined within {:?}: its protocol state \
                     and channels were released, but the worker thread was detached and may \
                     still be running third-party resize/encode work",
                    self.join_timeout
                ));
            }
            thread::sleep(WORKER_JOIN_POLL);
        }
        let _ = worker.join();
        None
    }
}

impl Drop for GraphicsFrameInner {
    fn drop(&mut self) {
        self.shutdown();
    }
}

enum WorkerResponse {
    Complete(Box<ResizeResponse>),
    Failed(String),
    Panicked,
}

fn spawn_worker(
    requests: Receiver<ResizeRequest>,
    responses: SyncSender<WorkerResponse>,
) -> Result<JoinHandle<()>, GraphicsError> {
    thread::Builder::new()
        .name("gymnasium-tui-image".to_string())
        .spawn(move || {
            while let Ok(request) = requests.recv() {
                let response = panic::catch_unwind(AssertUnwindSafe(|| request.resize_encode()))
                    .map_or(WorkerResponse::Panicked, |result| match result {
                        Ok(response) => WorkerResponse::Complete(Box::new(response)),
                        Err(error) => WorkerResponse::Failed(error.to_string()),
                    });
                let panicked = matches!(response, WorkerResponse::Panicked);
                if responses.send(response).is_err() || panicked {
                    break;
                }
            }
        })
        .map_err(|error| GraphicsError::WorkerSpawn(error.to_string()))
}

fn dynamic_image(frame: &RenderFrame) -> Result<DynamicImage, FrameWidgetError> {
    let widget = FrameWidget::try_new(frame)?;
    let (width, height) = widget.dimensions();
    let data = match frame {
        RenderFrame::RgbArray { data, .. } => data.clone(),
        RenderFrame::None | RenderFrame::Text(_) => unreachable!(),
    };
    let image = ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, data)
        .expect("FrameWidget validation guarantees an exact RGB buffer");
    Ok(DynamicImage::ImageRgb8(image))
}

fn lock_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use ratatui_core::style::Color;

    use super::*;

    fn frame(color: [u8; 3]) -> RenderFrame {
        RenderFrame::rgb_array(color.to_vec(), 1, 1).unwrap()
    }

    #[derive(Debug)]
    enum WorkerCommand {
        Complete,
        CompleteAndProbeQueue,
        Fail(&'static str),
        Panicked,
        Disconnect,
    }

    #[derive(Debug, Eq, PartialEq)]
    enum WorkerEvent {
        Received(usize),
        Responded(usize),
        QueueEmpty(usize),
        QueueOccupied(usize),
        Disconnected(usize),
    }

    struct ControlledWorker {
        commands: mpsc::Sender<WorkerCommand>,
        events: Receiver<WorkerEvent>,
        exited: Arc<AtomicBool>,
    }

    struct ExitFlag(Arc<AtomicBool>);

    impl Drop for ExitFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    impl ControlledWorker {
        fn command(&self, command: WorkerCommand) {
            self.commands.send(command).unwrap();
        }

        fn expect(&self, expected: WorkerEvent) {
            assert_eq!(
                self.events.recv_timeout(Duration::from_secs(2)).unwrap(),
                expected
            );
        }

        fn has_exited(&self) -> bool {
            self.exited.load(Ordering::SeqCst)
        }
    }

    fn controlled_state(
        session: &GraphicsSession,
        frame: &RenderFrame,
    ) -> (GraphicsFrameState, ControlledWorker) {
        let image = dynamic_image(frame).unwrap();
        let (request_tx, request_rx) = mpsc::channel::<ResizeRequest>();
        let (response_tx, response_rx) = mpsc::sync_channel(1);
        let (command_tx, command_rx) = mpsc::channel();
        let (event_tx, event_rx) = mpsc::channel();
        let exited = Arc::new(AtomicBool::new(false));
        let worker_exited = Arc::clone(&exited);
        let worker = thread::Builder::new()
            .name("gymnasium-tui-image-test".to_string())
            .spawn(move || {
                let _exit_flag = ExitFlag(worker_exited);
                let mut count = 0;
                let mut queued = None;
                loop {
                    let request = match queued.take() {
                        Some(request) => request,
                        None => match request_rx.recv() {
                            Ok(request) => request,
                            Err(_) => break,
                        },
                    };
                    count += 1;
                    if event_tx.send(WorkerEvent::Received(count)).is_err() {
                        break;
                    }
                    let Ok(command) = command_rx.recv_timeout(Duration::from_secs(2)) else {
                        break;
                    };
                    let probe_queue = matches!(command, WorkerCommand::CompleteAndProbeQueue);
                    let response = match command {
                        WorkerCommand::Complete | WorkerCommand::CompleteAndProbeQueue => {
                            match request.resize_encode() {
                                Ok(response) => WorkerResponse::Complete(Box::new(response)),
                                Err(error) => WorkerResponse::Failed(error.to_string()),
                            }
                        }
                        WorkerCommand::Fail(error) => WorkerResponse::Failed(error.to_string()),
                        WorkerCommand::Panicked => WorkerResponse::Panicked,
                        WorkerCommand::Disconnect => {
                            let _ = event_tx.send(WorkerEvent::Disconnected(count));
                            break;
                        }
                    };
                    let panicked = matches!(response, WorkerResponse::Panicked);
                    if response_tx.send(response).is_err() {
                        break;
                    }
                    if event_tx.send(WorkerEvent::Responded(count)).is_err() {
                        break;
                    }
                    if panicked {
                        break;
                    }
                    if probe_queue {
                        match request_rx.try_recv() {
                            Ok(request) => {
                                queued = Some(request);
                                if event_tx.send(WorkerEvent::QueueOccupied(count)).is_err() {
                                    break;
                                }
                            }
                            Err(TryRecvError::Empty) => {
                                if event_tx.send(WorkerEvent::QueueEmpty(count)).is_err() {
                                    break;
                                }
                            }
                            Err(TryRecvError::Disconnected) => break,
                        }
                    }
                }
            })
            .unwrap();
        let protocol = ThreadProtocol::new(
            request_tx,
            Some(session.inner.picker.new_resize_protocol(image)),
        );
        let shared = Arc::new(GraphicsFrameShared {
            session: Arc::downgrade(&session.inner),
            inner: Mutex::new(GraphicsFrameInner {
                protocol: Some(protocol),
                responses: Some(response_rx),
                worker: Some(worker),
                in_flight: false,
                pending: None,
                last_error: None,
                join_timeout: WORKER_JOIN_TIMEOUT,
            }),
        });
        lock_recover(&session.inner.states).push(Arc::downgrade(&shared));
        (
            GraphicsFrameState { shared },
            ControlledWorker {
                commands: command_tx,
                events: event_rx,
                exited,
            },
        )
    }

    /// Builds a frame state whose worker is stalled inside simulated
    /// third-party work: it ignores channel teardown until released.
    fn stalled_state(
        session: &GraphicsSession,
        frame: &RenderFrame,
    ) -> (GraphicsFrameState, mpsc::Sender<()>) {
        let image = dynamic_image(frame).unwrap();
        let (request_tx, request_rx) = mpsc::channel::<ResizeRequest>();
        let (response_tx, response_rx) = mpsc::sync_channel::<WorkerResponse>(1);
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let worker = thread::Builder::new()
            .name("gymnasium-tui-image-stalled".to_string())
            .spawn(move || {
                let _requests = request_rx;
                let _responses = response_tx;
                let _ = release_rx.recv_timeout(Duration::from_secs(3600));
            })
            .unwrap();
        let protocol = ThreadProtocol::new(
            request_tx,
            Some(session.inner.picker.new_resize_protocol(image)),
        );
        let shared = Arc::new(GraphicsFrameShared {
            session: Arc::downgrade(&session.inner),
            inner: Mutex::new(GraphicsFrameInner {
                protocol: Some(protocol),
                responses: Some(response_rx),
                worker: Some(worker),
                in_flight: false,
                pending: None,
                last_error: None,
                join_timeout: Duration::from_millis(100),
            }),
        });
        lock_recover(&session.inner.states).push(Arc::downgrade(&shared));
        (GraphicsFrameState { shared }, release_tx)
    }

    #[test]
    fn stalled_worker_shutdown_detaches_within_policy_and_reports_the_unjoined_thread() {
        let session = GraphicsSession::new(Picker::halfblocks());
        let (state, release) = stalled_state(&session, &frame([1, 2, 3]));

        let started = Instant::now();
        drop(session);
        let elapsed = started.elapsed();

        assert!(
            elapsed < Duration::from_secs(2),
            "dropping the session must stay within the join policy with a stalled worker, \
             took {elapsed:?}"
        );
        assert!(!state.is_active());
        let error = state
            .last_error()
            .expect("a detached worker must be reported");
        assert!(
            error.contains("was not joined") && error.contains("detached"),
            "the error must state the thread was not joined and was detached: {error}"
        );
        drop(release);
    }

    fn wait_for_redraw(session: &GraphicsSession) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !session.service() {
            assert!(Instant::now() < deadline, "graphics worker timed out");
            thread::yield_now();
        }
    }

    #[test]
    fn state_rejects_invalid_frames_without_starting_a_worker() {
        let session = GraphicsSession::new(Picker::halfblocks());
        assert_eq!(
            session
                .context()
                .frame_state(&RenderFrame::None)
                .unwrap_err(),
            GraphicsError::Frame(FrameWidgetError::WrongVariant { actual: "None" })
        );
        assert!(lock_recover(&session.inner.states).is_empty());
    }

    #[test]
    fn threaded_halfblock_state_completes_and_requests_redraw() {
        let session = GraphicsSession::new(Picker::halfblocks());
        let state = session.context().frame_state(&frame([12, 34, 56])).unwrap();
        let area = Rect::new(2, 3, 2, 1);
        let mut buffer = Buffer::empty(area);

        (&state).render(area, &mut buffer);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !session.service() {
            assert!(Instant::now() < deadline, "graphics worker timed out");
            thread::yield_now();
        }
        (&state).render(area, &mut buffer);

        assert_eq!(buffer[(2, 3)].symbol(), "▀");
        assert!(matches!(buffer[(2, 3)].fg, Color::Rgb(_, _, _)));
        assert!(matches!(buffer[(2, 3)].bg, Color::Rgb(_, _, _)));
        assert_eq!(state.last_error(), None);
    }

    #[test]
    fn protocol_render_resets_cells_beside_the_fitted_image() {
        let session = GraphicsSession::new(Picker::halfblocks());
        let state = session.context().frame_state(&frame([12, 34, 56])).unwrap();
        let area = Rect::new(0, 0, 6, 3);
        let mut buffer = Buffer::empty(area);
        (&state).render(area, &mut buffer);
        wait_for_redraw(&session);
        for cell in buffer.content.iter_mut() {
            cell.set_symbol("x");
        }
        (&state).render(area, &mut buffer);

        assert_eq!(buffer[(0, 0)].symbol(), "▀");
        // A fallback drawn underneath must not survive beside the protocol image.
        assert!(buffer.content().iter().all(|cell| cell.symbol() != "x"));
        assert!(buffer.content().iter().any(|cell| cell.symbol() == " "));
    }

    #[test]
    fn partial_or_extreme_overlap_does_not_schedule_protocol_resize() {
        let source = RenderFrame::rgb_array(
            [10_u8, 20, 30, 40, 50, 60, 70, 80]
                .into_iter()
                .flat_map(|red| [red, 0, 0])
                .collect(),
            2,
            4,
        )
        .unwrap();
        let session = GraphicsSession::new(Picker::halfblocks());
        let (state, worker) = controlled_state(&session, &source);
        let requested = Rect::new(0, 0, 2, 2);
        let mut buffer = Buffer::empty(Rect::new(1, 1, 1, 1));
        buffer[(1, 1)].set_symbol("sentinel");
        let before = buffer.clone();

        (&state).render(requested, &mut buffer);
        assert_eq!(buffer, before);
        assert!(matches!(worker.events.try_recv(), Err(TryRecvError::Empty)));
        assert!(!lock_recover(&state.shared.inner).in_flight);

        (&state).render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut buffer);
        assert_eq!(buffer, before);
        assert!(matches!(worker.events.try_recv(), Err(TryRecvError::Empty)));
        assert!(!lock_recover(&state.shared.inner).in_flight);
    }

    #[test]
    fn rapid_replacement_keeps_one_request_and_only_activates_latest_pending_frame() {
        let session = GraphicsSession::new(Picker::halfblocks());
        let (state, worker) = controlled_state(&session, &frame([1, 2, 3]));
        let area = Rect::new(0, 0, 1, 1);
        let mut buffer = Buffer::empty(area);

        (&state).render(area, &mut buffer);
        worker.expect(WorkerEvent::Received(1));
        state.replace_frame(&frame([40, 50, 60])).unwrap();
        (&state).render(area, &mut buffer);
        state.replace_frame(&frame([200, 210, 220])).unwrap();
        (&state).render(area, &mut buffer);

        worker.command(WorkerCommand::CompleteAndProbeQueue);
        worker.expect(WorkerEvent::Responded(1));
        worker.expect(WorkerEvent::QueueEmpty(1));
        wait_for_redraw(&session);

        (&state).render(area, &mut buffer);
        worker.expect(WorkerEvent::Received(2));
        worker.command(WorkerCommand::Complete);
        worker.expect(WorkerEvent::Responded(2));
        wait_for_redraw(&session);
        (&state).render(area, &mut buffer);

        assert!(
            matches!(buffer[(0, 0)].fg, Color::Rgb(red, green, blue) if red > 150 && green > 150 && blue > 150)
        );
        assert_eq!(state.last_error(), None);
    }

    #[test]
    fn superseded_failure_does_not_poison_latest_pending_frame() {
        let session = GraphicsSession::new(Picker::halfblocks());
        let (state, worker) = controlled_state(&session, &frame([1, 2, 3]));
        let area = Rect::new(0, 0, 1, 1);
        let mut buffer = Buffer::empty(area);

        (&state).render(area, &mut buffer);
        worker.expect(WorkerEvent::Received(1));
        state.replace_frame(&frame([200, 210, 220])).unwrap();
        worker.command(WorkerCommand::Fail("superseded resize failed"));
        worker.expect(WorkerEvent::Responded(1));
        wait_for_redraw(&session);

        assert_eq!(state.last_error(), None);
        (&state).render(area, &mut buffer);
        worker.expect(WorkerEvent::Received(2));
        worker.command(WorkerCommand::Complete);
        worker.expect(WorkerEvent::Responded(2));
        wait_for_redraw(&session);
        (&state).render(area, &mut buffer);

        assert!(
            matches!(buffer[(0, 0)].fg, Color::Rgb(red, green, blue) if red > 150 && green > 150 && blue > 150)
        );
        assert_eq!(state.last_error(), None);
    }

    #[test]
    fn latest_matching_success_clears_retained_error_after_supersession() {
        let session = GraphicsSession::new(Picker::halfblocks());
        let (state, worker) = controlled_state(&session, &frame([1, 2, 3]));
        let area = Rect::new(0, 0, 1, 1);
        let mut buffer = Buffer::empty(area);

        (&state).render(area, &mut buffer);
        worker.expect(WorkerEvent::Received(1));
        worker.command(WorkerCommand::Fail("current resize failed"));
        worker.expect(WorkerEvent::Responded(1));
        wait_for_redraw(&session);
        assert_eq!(state.last_error().as_deref(), Some("current resize failed"));

        state.replace_frame(&frame([90, 80, 70])).unwrap();
        assert_eq!(state.last_error().as_deref(), Some("current resize failed"));
        (&state).render(area, &mut buffer);
        worker.expect(WorkerEvent::Received(2));
        state.replace_frame(&frame([200, 210, 220])).unwrap();
        worker.command(WorkerCommand::Fail("superseded resize failed"));
        worker.expect(WorkerEvent::Responded(2));
        wait_for_redraw(&session);
        assert_eq!(state.last_error().as_deref(), Some("current resize failed"));

        (&state).render(area, &mut buffer);
        worker.expect(WorkerEvent::Received(3));
        worker.command(WorkerCommand::Complete);
        worker.expect(WorkerEvent::Responded(3));
        wait_for_redraw(&session);

        assert_eq!(state.last_error(), None);
    }

    #[test]
    fn worker_panic_marks_state_inactive_and_rejects_replacement() {
        let session = GraphicsSession::new(Picker::halfblocks());
        let (state, worker) = controlled_state(&session, &frame([1, 2, 3]));
        let area = Rect::new(0, 0, 1, 1);
        let mut buffer = Buffer::empty(area);

        (&state).render(area, &mut buffer);
        worker.expect(WorkerEvent::Received(1));
        worker.command(WorkerCommand::Panicked);
        worker.expect(WorkerEvent::Responded(1));
        wait_for_redraw(&session);

        assert!(!state.is_active());
        assert!(worker.has_exited());
        assert_eq!(
            state.last_error().as_deref(),
            Some("terminal graphics worker panicked")
        );
        assert_eq!(
            state.replace_frame(&frame([4, 5, 6])).unwrap_err(),
            GraphicsError::WorkerStopped
        );
    }

    #[test]
    fn worker_disconnect_marks_state_inactive_and_rejects_replacement() {
        let session = GraphicsSession::new(Picker::halfblocks());
        let (state, worker) = controlled_state(&session, &frame([1, 2, 3]));
        let area = Rect::new(0, 0, 1, 1);
        let mut buffer = Buffer::empty(area);

        (&state).render(area, &mut buffer);
        worker.expect(WorkerEvent::Received(1));
        worker.command(WorkerCommand::Disconnect);
        worker.expect(WorkerEvent::Disconnected(1));
        wait_for_redraw(&session);

        assert!(!state.is_active());
        assert!(worker.has_exited());
        assert_eq!(
            state.last_error().as_deref(),
            Some("terminal graphics worker disconnected")
        );
        assert_eq!(
            state.replace_frame(&frame([4, 5, 6])).unwrap_err(),
            GraphicsError::WorkerStopped
        );
    }

    #[test]
    fn dropping_session_shuts_down_workers_even_if_state_handle_survives() {
        let session = GraphicsSession::new(Picker::halfblocks());
        let context = session.context();
        let state = context.frame_state(&frame([1, 2, 3])).unwrap();
        assert!(state.is_active());

        drop(session);

        assert!(!state.is_active());
        assert_eq!(
            context.frame_state(&frame([4, 5, 6])).unwrap_err(),
            GraphicsError::SessionClosed
        );
        assert_eq!(
            state.replace_frame(&frame([4, 5, 6])).unwrap_err(),
            GraphicsError::SessionClosed
        );
    }
}
