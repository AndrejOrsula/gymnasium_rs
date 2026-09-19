//! PRIVATE host-summary owner for the resident area: the one checked device→host readback door.
//! Every host-side summary of resident device values — rollout observation/signal readbacks
//! (e.g. `WgpuResidentCartPole::step_k`'s `ResidentRollout`) and the lease validators'
//! validity-flag reads — routes through [`read_device_values`], which contains provider panics
//! and rejects byte-extent mismatches instead of reinterpreting short reads.

use core::fmt::Display;
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::WgpuRuntime;
use gymnasium_core::{CubeClWgpuBuffer, GymnasiumError, GymnasiumResult};

use super::runtime::catch_provider_panic;

fn provider_read_error<E: Display>(label: &str, error: E) -> GymnasiumError {
    GymnasiumError::DependencyError(format!("CubeCL/WGPU {label} read failed: {error}"))
}

/// Read `expected_len` typed values from a resident device handle back to the host, as a typed
/// provider error on failure. The read is length-checked against the expectation BEFORE the bytes
/// are reinterpreted, so a short or oversized provider read cannot masquerade as data.
pub(crate) fn read_device_values<T: CubeElement>(
    client: &ComputeClient<WgpuRuntime>,
    handle: Handle,
    expected_len: usize,
    label: &str,
) -> GymnasiumResult<Vec<T>> {
    catch_provider_panic(label, || {
        let bytes = client
            .read_one(handle)
            .map_err(|error| provider_read_error(label, error))?;
        let expected_bytes = expected_len
            .checked_mul(core::mem::size_of::<T>())
            .ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "resident {label} read length {expected_len} overflows byte count"
                ))
            })?;
        if bytes.len() != expected_bytes {
            return Err(GymnasiumError::DependencyError(format!(
                "CubeCL/WGPU {label} read returned {} bytes, expected {expected_bytes}",
                bytes.len()
            )));
        }
        Ok(T::from_bytes(&bytes).to_vec())
    })
}

/// Keep a provider read alive after submission when its owner future is cancelled.
///
/// CubeCL's WGPU read future owns the mapped staging allocation. Dropping that future while it is
/// pending can release the allocation before the provider unmaps it. The guard therefore drains a
/// pending read on cancellation using CubeCL's cross-platform detached executor. The future passed
/// to [`ReadDrainGuard::new`] must defer provider submission until its first poll; an unpolled
/// future is dropped directly because no provider work exists yet. A read that has returned
/// (including a provider error) removes the future before the guard is dropped and needs no
/// detached task.
struct ReadDrainGuard<F>
where
    F: Future + Send + 'static,
{
    pending: Option<Pin<Box<F>>>,
    started: bool,
}

impl<F> ReadDrainGuard<F>
where
    F: Future + Send + 'static,
{
    fn new(future: F) -> Self {
        Self {
            pending: Some(Box::pin(future)),
            started: false,
        }
    }

    /// Drop a provider future after a native poll panic. A poisoned future must never be polled
    /// again by the cancellation drain.
    fn disarm(&mut self) {
        self.pending.take();
        self.started = false;
    }
}

// Moving this wrapper never moves the future inside its `Pin<Box<_>>`.
impl<F> Unpin for ReadDrainGuard<F> where F: Future + Send + 'static {}

impl<F> Future for ReadDrainGuard<F>
where
    F: Future + Send + 'static,
{
    type Output = F::Output;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.started = true;
        let future = self
            .pending
            .as_mut()
            .expect("polled a completed resident read guard");
        match future.as_mut().poll(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(output) => {
                self.pending.take();
                Poll::Ready(output)
            }
        }
    }
}

/// Poll a provider read while containing native provider panics in the existing typed error
/// boundary. WASM keeps provider behavior unchanged: CubeCL 0.10 may abort internally on mapping
/// or device-loss failures before Rust can observe a panic.
struct CatchProviderPanic<'a, F>
where
    F: Future + Send + 'static,
{
    guard: ReadDrainGuard<F>,
    operation: &'a str,
}

impl<'a, F> CatchProviderPanic<'a, F>
where
    F: Future + Send + 'static,
{
    fn new(guard: ReadDrainGuard<F>, operation: &'a str) -> Self {
        Self { guard, operation }
    }
}

impl<F> Future for CatchProviderPanic<'_, F>
where
    F: Future + Send + 'static,
{
    type Output = GymnasiumResult<F::Output>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let operation = self.operation;
        let result = catch_provider_panic(operation, || Ok(Pin::new(&mut self.guard).poll(cx)));
        match result {
            Ok(Poll::Pending) => Poll::Pending,
            Ok(Poll::Ready(output)) => Poll::Ready(Ok(output)),
            Err(error) => {
                self.guard.disarm();
                Poll::Ready(Err(error))
            }
        }
    }
}

/// Drain a pending provider read on the detached executor. The output is deliberately discarded:
/// the caller cancelled, but provider completion still owns the staging/unmap lifetime.
struct DrainFuture<F>
where
    F: Future + Send + 'static,
{
    pending: Option<Pin<Box<F>>>,
}

impl<F> Unpin for DrainFuture<F> where F: Future + Send + 'static {}

impl<F> Future for DrainFuture<F>
where
    F: Future + Send + 'static,
{
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let future = self
            .pending
            .as_mut()
            .expect("polled a completed resident read drain");

        let result = catch_provider_panic("detached resident read drain", || {
            Ok(future.as_mut().poll(cx))
        });

        match result {
            Ok(Poll::Pending) => Poll::Pending,
            Ok(Poll::Ready(_)) | Err(_) => {
                self.pending.take();
                Poll::Ready(())
            }
        }
    }
}

impl<F> Drop for ReadDrainGuard<F>
where
    F: Future + Send + 'static,
{
    fn drop(&mut self) {
        let Some(future) = self.pending.take() else {
            return;
        };
        if !self.started {
            return;
        }
        cubecl::future::spawn_detached_fut(DrainFuture {
            pending: Some(future),
        });
    }
}

/// Read one typed device buffer without blocking the current executor.
///
/// The provider future is created from owned clones so a cancelled caller can hand it to the
/// private drain guard. Result count and byte extent are checked before bytes are reinterpreted,
/// matching [`read_device_values`].
pub(crate) async fn read_device_values_async<T: CubeElement>(
    client: &ComputeClient<WgpuRuntime>,
    handle: Handle,
    expected_len: usize,
    label: &str,
) -> GymnasiumResult<Vec<T>> {
    let expected_bytes = expected_len
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "resident {label} read length {expected_len} overflows byte count"
            ))
        })?;

    let owned_client = client.clone();
    let provider_future = async move { owned_client.read_async(vec![handle]).await };
    let bytes_result = CatchProviderPanic::new(ReadDrainGuard::new(provider_future), label).await?;
    let mut results = bytes_result.map_err(|error| provider_read_error(label, error))?;
    if results.len() != 1 {
        return Err(GymnasiumError::DependencyError(format!(
            "CubeCL/WGPU {label} read returned {} result buffers, expected 1",
            results.len()
        )));
    }
    let bytes = results.pop().expect("one read result checked above");
    if bytes.len() != expected_bytes {
        return Err(GymnasiumError::DependencyError(format!(
            "CubeCL/WGPU {label} read returned {} bytes, expected {expected_bytes}",
            bytes.len()
        )));
    }
    Ok(T::from_bytes(&bytes).to_vec())
}

/// Read a typed `f32` lease back to the host, length-checked against the caller's expectation.
///
/// The lease already carries its own shape, so this door checks the caller's expectation against
/// it BEFORE any read: a viewer that miscomputed `N · C · H · W` should be told so, rather than
/// be handed a correctly read buffer of the wrong meaning.
pub(crate) fn read_lease_f32(
    buffer: &CubeClWgpuBuffer,
    expected_len: usize,
    label: &str,
) -> GymnasiumResult<Vec<f32>> {
    let elements: usize = buffer.shape().iter().product();
    if elements != expected_len {
        return Err(GymnasiumError::ValueError(format!(
            "resident {label} lease holds {elements} values, expected {expected_len}"
        )));
    }
    let client = super::runtime::runtime_client(buffer.device());
    read_device_values::<f32>(&client, buffer.as_handle().clone(), expected_len, label)
}

#[cfg(test)]
mod tests {
    use super::{provider_read_error, CatchProviderPanic, ReadDrainGuard};
    use core::future::Future;
    use core::pin::Pin;
    use core::task::{Context, Poll, Waker};
    use gymnasium_core::GymnasiumError;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc, Mutex};
    use std::time::Duration;

    #[derive(Clone, Copy)]
    enum FakeOutcome {
        PendingThenReady,
        PendingUntilReleased,
        Ready,
        Error,
        Panic,
    }

    struct Gate {
        ready: AtomicBool,
        waker: Mutex<Option<Waker>>,
    }

    impl Gate {
        fn new() -> Self {
            Self {
                ready: AtomicBool::new(false),
                waker: Mutex::new(None),
            }
        }
    }

    struct DropSentinel {
        drops: Arc<AtomicUsize>,
        signal: mpsc::Sender<&'static str>,
    }

    impl Drop for DropSentinel {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
            let _ = self.signal.send("dropped");
        }
    }

    struct FakeRead {
        polls: Arc<AtomicUsize>,
        signal: mpsc::Sender<&'static str>,
        outcome: FakeOutcome,
        gate: Option<Arc<Gate>>,
        _resource: Option<DropSentinel>,
    }

    impl FakeRead {
        fn new(signal: mpsc::Sender<&'static str>, outcome: FakeOutcome) -> Self {
            Self {
                polls: Arc::new(AtomicUsize::new(0)),
                signal,
                outcome,
                gate: None,
                _resource: None,
            }
        }
    }

    impl Future for FakeRead {
        type Output = Result<(), ()>;

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let this = self.get_mut();
            let poll = this.polls.fetch_add(1, Ordering::SeqCst);
            match this.outcome {
                FakeOutcome::PendingThenReady if poll == 0 => {
                    let _ = this.signal.send("pending");
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
                FakeOutcome::PendingThenReady => {
                    let _ = this.signal.send("ready");
                    Poll::Ready(Ok(()))
                }
                FakeOutcome::PendingUntilReleased => {
                    let gate = this.gate.as_ref().expect("gated fake read has a gate");
                    if gate.ready.load(Ordering::SeqCst) {
                        let _ = this.signal.send("ready");
                        Poll::Ready(Ok(()))
                    } else {
                        *gate.waker.lock().expect("gated fake read waker") =
                            Some(cx.waker().clone());
                        let event = if poll == 0 {
                            "pending"
                        } else {
                            "drain-pending"
                        };
                        let _ = this.signal.send(event);
                        Poll::Pending
                    }
                }
                FakeOutcome::Ready => {
                    let _ = this.signal.send("ready");
                    Poll::Ready(Ok(()))
                }
                FakeOutcome::Error => {
                    let _ = this.signal.send("error");
                    Poll::Ready(Err(()))
                }
                FakeOutcome::Panic => {
                    let _ = this.signal.send("panic");
                    panic!("fake provider read panic")
                }
            }
        }
    }

    fn context() -> Context<'static> {
        Context::from_waker(std::task::Waker::noop())
    }

    fn receive(receiver: &mpsc::Receiver<&'static str>, expected: &'static str) {
        assert_eq!(
            receiver
                .recv_timeout(Duration::from_secs(1))
                .expect("fake provider event"),
            expected
        );
    }

    #[test]
    fn cancelled_before_first_poll_does_not_spawn_a_drain() {
        let (signal, receiver) = mpsc::channel();
        let future = FakeRead::new(signal, FakeOutcome::PendingThenReady);
        drop(ReadDrainGuard::new(future));
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn cancelled_after_pending_drains_to_ready() {
        let (signal, receiver) = mpsc::channel();
        let future = FakeRead::new(signal, FakeOutcome::PendingThenReady);
        let mut guard = Box::pin(ReadDrainGuard::new(future));
        let mut context = context();
        assert!(guard.as_mut().poll(&mut context).is_pending());
        receive(&receiver, "pending");
        drop(guard);
        receive(&receiver, "ready");
    }

    #[test]
    fn cancelled_pending_read_retains_resource_until_explicit_ready() {
        let (signal, receiver) = mpsc::channel();
        let gate = Arc::new(Gate::new());
        let drops = Arc::new(AtomicUsize::new(0));
        let future = FakeRead {
            polls: Arc::new(AtomicUsize::new(0)),
            signal: signal.clone(),
            outcome: FakeOutcome::PendingUntilReleased,
            gate: Some(gate.clone()),
            _resource: Some(DropSentinel {
                drops: drops.clone(),
                signal,
            }),
        };
        let mut guard = Box::pin(ReadDrainGuard::new(future));
        let mut context = context();
        assert!(guard.as_mut().poll(&mut context).is_pending());
        receive(&receiver, "pending");
        drop(guard);

        receive(&receiver, "drain-pending");
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        gate.ready.store(true, Ordering::SeqCst);
        gate.waker
            .lock()
            .expect("gated fake read waker")
            .take()
            .expect("detached drain registered a waker")
            .wake();
        receive(&receiver, "ready");
        receive(&receiver, "dropped");
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn ready_read_does_not_spawn_a_drain() {
        let (signal, receiver) = mpsc::channel();
        let future = FakeRead::new(signal, FakeOutcome::Ready);
        let mut guard = Box::pin(ReadDrainGuard::new(future));
        let mut context = context();
        assert!(guard.as_mut().poll(&mut context).is_ready());
        receive(&receiver, "ready");
        drop(guard);
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn provider_error_is_returned_without_a_detached_repoll() {
        let (signal, receiver) = mpsc::channel();
        let polls = Arc::new(AtomicUsize::new(0));
        let future = FakeRead {
            polls: polls.clone(),
            signal,
            outcome: FakeOutcome::Error,
            gate: None,
            _resource: None,
        };
        let mut guarded = Box::pin(CatchProviderPanic::new(
            ReadDrainGuard::new(future),
            "fake provider error",
        ));
        let mut context = context();
        assert!(matches!(
            guarded.as_mut().poll(&mut context),
            Poll::Ready(Ok(Err(())))
        ));
        receive(&receiver, "error");
        drop(guarded);
        assert_eq!(polls.load(Ordering::SeqCst), 1);
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn provider_read_failures_are_typed_dependency_errors() {
        let error = provider_read_error("fake read", "mapping failed");
        assert!(matches!(
            error,
            GymnasiumError::DependencyError(message)
                if message == "CubeCL/WGPU fake read read failed: mapping failed"
        ));
    }

    #[test]
    fn provider_panic_is_typed_and_never_repolled() {
        let (signal, receiver) = mpsc::channel();
        let polls = Arc::new(AtomicUsize::new(0));
        let future = FakeRead {
            polls: polls.clone(),
            signal,
            outcome: FakeOutcome::Panic,
            gate: None,
            _resource: None,
        };
        let mut guarded = Box::pin(CatchProviderPanic::new(
            ReadDrainGuard::new(future),
            "fake provider panic",
        ));
        let mut context = context();
        let result = guarded.as_mut().poll(&mut context);
        assert!(matches!(result, Poll::Ready(Err(error)) if error
            .to_string()
            .contains("CubeCL provider fake provider panic panicked")));
        receive(&receiver, "panic");
        drop(guarded);
        assert_eq!(polls.load(Ordering::SeqCst), 1);
        assert!(receiver.try_recv().is_err());
    }
}
