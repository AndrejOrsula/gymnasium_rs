//! Optional terminal graphics protocol state.
//!
//! The public types in this module intentionally hide `ratatui-image` types.
//! A runner owns one session and protocol picker; applications receive a weak
//! [`GraphicsContext`] and create one [`GraphicsFrameState`] per displayed tile.

use std::{
    fmt,
    panic::{self, AssertUnwindSafe},
    sync::{
        mpsc::{self, Receiver, SyncSender, TryRecvError},
        Arc, Mutex, MutexGuard, Weak,
    },
    thread::{self, JoinHandle},
};

use gymnasium::RenderFrame;
use image::{DynamicImage, ImageBuffer, Rgb};
use ratatui_core::{
    buffer::Buffer,
    layout::Rect,
    widgets::{StatefulWidget, Widget},
};
use ratatui_image::{
    picker::Picker,
    protocol::StatefulProtocol,
    thread::{ResizeRequest, ResizeResponse, ThreadProtocol},
    StatefulImage,
};
use thiserror::Error;

use crate::{FrameWidget, FrameWidgetError};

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
/// target buffer. A partially out-of-bounds area is a no-op because supported
/// terminal protocols do not share portable cropping semantics.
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
            registry.retain(|weak| {
                if let Some(state) = weak.upgrade() {
                    states.push(state);
                    true
                } else {
                    false
                }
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
        if let Some(pending) = self.pending.take() {
            protocol.replace_protocol(pending);
        } else {
            self.last_error = None;
        }
        true
    }

    fn fail_resize(&mut self, error: String) -> bool {
        if !self.in_flight {
            return false;
        }
        self.in_flight = false;
        if let Some(pending) = self.pending.take() {
            if let Some(protocol) = self.protocol.as_mut() {
                protocol.replace_protocol(pending);
            }
        } else {
            self.last_error = Some(error);
        }
        true
    }

    fn stop_worker(&mut self, error: &str) {
        self.protocol.take();
        self.pending.take();
        self.responses.take();
        self.in_flight = false;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        self.last_error = Some(error.to_string());
    }

    fn shutdown(&mut self) {
        // Dropping the only request sender makes an idle worker leave recv().
        self.protocol.take();
        self.pending.take();
        // Dropping the bounded receiver unblocks a worker currently sending.
        self.responses.take();
        self.in_flight = false;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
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
