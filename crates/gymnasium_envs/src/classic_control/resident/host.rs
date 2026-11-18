//! PRIVATE host-summary owner for the resident area: the one checked device→host readback door.
//! Every host-side summary of resident device values — rollout observation/signal readbacks
//! (e.g. `ResidentCartPole::step_k`'s `ResidentRollout`) and the lease validators'
//! validity-flag reads — routes through [`read_device_values`] or, for many handles in one
//! provider read, [`read_device_bytes_batch`]. Both contain provider panics and reject
//! byte-extent mismatches instead of reinterpreting short reads.

#[cfg(test)]
use core::cell;
use core::fmt::Display;
use core::pin::Pin;
use core::task::{Context, Poll};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cubecl::bytes::Bytes;
use cubecl::future;
use cubecl::future::reader;
use cubecl::prelude::*;
use cubecl::server::Handle;
use gymnasium_core::{CubeClBackend, CubeClBuffer, DeviceDType, GymnasiumError, GymnasiumResult};

use super::runtime;

#[cfg(test)]
thread_local! {
    static PROVIDER_READS: cell::Cell<usize> = const { cell::Cell::new(0) };
}

/// Count one provider read (one host synchronization) on this thread. Test-only evidence for the
/// number of synchronizations an operation pays; production builds compile it away.
fn record_provider_read() {
    #[cfg(test)]
    PROVIDER_READS.with(|count| count.set(count.get() + 1));
}

/// Provider reads requested from this thread through this module's read doors.
#[cfg(test)]
pub(crate) fn provider_read_count() -> usize {
    PROVIDER_READS.with(cell::Cell::get)
}

fn provider_read_error<R: CubeClBackend, E: Display>(label: &str, error: E) -> GymnasiumError {
    GymnasiumError::DependencyError(format!("{} {label} read failed: {error}", R::LABEL))
}

/// The byte extent of `expected_len` values of `T`, rejecting an overflowing count.
fn expected_byte_len<T: CubeElement>(expected_len: usize, label: &str) -> GymnasiumResult<usize> {
    expected_len.checked_mul(size_of::<T>()).ok_or_else(|| {
        GymnasiumError::ValueError(format!(
            "resident {label} read length {expected_len} overflows byte count"
        ))
    })
}

/// Reject a provider read whose byte extent differs from the requested one.
fn check_read_extent<R: CubeClBackend>(
    actual_bytes: usize,
    expected_bytes: usize,
    label: &str,
) -> GymnasiumResult<()> {
    if actual_bytes == expected_bytes {
        Ok(())
    } else {
        Err(GymnasiumError::DependencyError(format!(
            "{} {label} read returned {actual_bytes} bytes, expected {expected_bytes}",
            R::LABEL
        )))
    }
}

/// Read `expected_len` typed values from a resident device handle back to the host, as a typed
/// provider error on failure. The read is length-checked against the expectation BEFORE the bytes
/// are reinterpreted, so a short or oversized provider read cannot masquerade as data.
pub(crate) fn read_device_values<R: CubeClBackend, T: CubeElement>(
    client: &Client,
    handle: Handle,
    expected_len: usize,
    label: &str,
) -> GymnasiumResult<Vec<T>> {
    let expected_bytes = expected_byte_len::<T>(expected_len, label)?;
    record_provider_read();
    runtime::catch_provider_panic(label, || {
        let bytes = client
            .read_one(handle)
            .map_err(|error| provider_read_error::<R, _>(label, error))?;
        check_read_extent::<R>(bytes.len(), expected_bytes, label)?;
        Ok(T::from_bytes(&bytes).to_vec())
    })
}

/// One handle of a [`read_device_bytes_batch`] call: the values it must hold and the label its
/// own errors carry.
pub(crate) struct DeviceRead<'label> {
    handle: Handle,
    expected_bytes: usize,
    label: &'label str,
}

impl<'label> DeviceRead<'label> {
    /// Request `expected_len` values of `T` from `handle`. The byte count is checked here exactly
    /// as [`read_device_values`] checks it, so an overflowing request never reaches the provider.
    pub(crate) fn new<T: CubeElement>(
        handle: Handle,
        expected_len: usize,
        label: &'label str,
    ) -> GymnasiumResult<Self> {
        Ok(Self {
            handle,
            expected_bytes: expected_byte_len::<T>(expected_len, label)?,
            label,
        })
    }
}

/// Read many resident device handles back to the host in ONE provider read: CubeCL 0.11's
/// `read_async` copies every handle into staging, flushes once and waits once, so a host summary
/// over several buffers pays one synchronization instead of one per buffer.
///
/// Returns each handle's bytes in request order; the caller reinterprets entry `i` with the `T`
/// it requested in `reads[i]`. Every extent is checked against its request — with that request's
/// label and [`read_device_values`]'s message — before any bytes are returned. A provider error
/// or panic carries `label`, since it belongs to the whole read. An empty batch submits nothing.
pub(crate) fn read_device_bytes_batch<R: CubeClBackend>(
    client: &Client,
    reads: Vec<DeviceRead<'_>>,
    label: &str,
) -> GymnasiumResult<Vec<Bytes>> {
    if reads.is_empty() {
        return Ok(Vec::new());
    }
    record_provider_read();
    runtime::catch_provider_panic(label, || {
        let (handles, extents): (Vec<_>, Vec<_>) = reads
            .into_iter()
            .map(|read| (read.handle, (read.expected_bytes, read.label)))
            .unzip();
        let results = reader::read_sync(client.read_async(handles))
            .map_err(|error| provider_read_error::<R, _>(label, error))?;
        if results.len() != extents.len() {
            return Err(GymnasiumError::DependencyError(format!(
                "{} {label} read returned {} result buffers, expected {}",
                R::LABEL,
                results.len(),
                extents.len()
            )));
        }
        for (bytes, &(expected_bytes, read_label)) in results.iter().zip(&extents) {
            check_read_extent::<R>(bytes.len(), expected_bytes, read_label)?;
        }
        Ok(results)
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

/// Observe an owned provider read from inside the cancellation guard.
///
/// The observer is part of the future retained by [`ReadDrainGuard`], rather than a wrapper around
/// that guard. A cancelled caller therefore still records a provider error, malformed result
/// count/byte extent, or native poll panic when the detached drain eventually resolves it.
struct ObserveProviderRead<F>
where
    F: Future + Send + 'static,
{
    pending: Pin<Box<F>>,
    provider_failed: Arc<AtomicBool>,
    operation: &'static str,
}

impl<F> ObserveProviderRead<F>
where
    F: Future + Send + 'static,
{
    fn new(future: F, provider_failed: Arc<AtomicBool>, operation: &'static str) -> Self {
        Self {
            pending: Box::pin(future),
            provider_failed,
            operation,
        }
    }
}

impl<F> Unpin for ObserveProviderRead<F> where F: Future + Send + 'static {}

impl<F, T> Future for ObserveProviderRead<F>
where
    F: Future<Output = GymnasiumResult<Vec<T>>> + Send + 'static,
{
    type Output = GymnasiumResult<Vec<T>>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.as_mut().get_mut();
        let result =
            runtime::catch_provider_panic(this.operation, || Ok(this.pending.as_mut().poll(cx)));
        match result {
            Ok(Poll::Pending) => Poll::Pending,
            Ok(Poll::Ready(Ok(values))) => Poll::Ready(Ok(values)),
            Ok(Poll::Ready(Err(error))) | Err(error) => {
                this.provider_failed.store(true, Ordering::Release);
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

        let result = runtime::catch_provider_panic("detached resident read drain", || {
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
        future::spawn_detached(DrainFuture {
            pending: Some(future),
        });
    }
}

/// Read one typed device buffer without blocking the current executor.
///
/// The provider future is created from owned clones so a cancelled caller can hand it to the
/// private drain guard. Result count and byte extent are checked before bytes are reinterpreted,
/// matching [`read_device_values`].
pub(crate) async fn read_device_values_async<R: CubeClBackend, T: CubeElement>(
    client: &Client,
    handle: Handle,
    expected_len: usize,
    label: &'static str,
    provider_failed: Arc<AtomicBool>,
) -> GymnasiumResult<Vec<T>> {
    let expected_bytes = expected_byte_len::<T>(expected_len, label)?;
    record_provider_read();

    let owned_client = client.clone();
    let provider_label = label;
    let provider_future = async move {
        let mut results = owned_client
            .read_async(vec![handle])
            .await
            .map_err(|error| provider_read_error::<R, _>(provider_label, error))?;
        if results.len() != 1 {
            return Err(GymnasiumError::DependencyError(format!(
                "{} {provider_label} read returned {} result buffers, expected 1",
                R::LABEL,
                results.len()
            )));
        }
        let bytes = results.pop().expect("one read result checked above");
        check_read_extent::<R>(bytes.len(), expected_bytes, provider_label)?;
        Ok(T::from_bytes(&bytes).to_vec())
    };
    ReadDrainGuard::new(ObserveProviderRead::new(
        provider_future,
        provider_failed,
        label,
    ))
    .await
}

/// Read an `f32` lease after admitting its exact shape, dtype and expected device.
/// Equal element counts alone cannot establish the lane layout or element representation.
/// All metadata checks precede client acquisition and provider readback.
pub(crate) fn read_lease_f32<R: CubeClBackend>(
    buffer: &CubeClBuffer<R>,
    expected_shape: &[usize],
    expected_device: &R::Device,
    label: &str,
) -> GymnasiumResult<Vec<f32>> {
    buffer.expect(expected_shape, DeviceDType::F32, expected_device)?;
    let expected_len = runtime::validate_host_shape(expected_shape, DeviceDType::F32, label)?;
    let client =
        runtime::catch_provider_panic(label, || Ok(runtime::runtime_client::<R>(expected_device)))?;
    read_device_values::<R, f32>(&client, buffer.as_handle().clone(), expected_len, label)
}

#[cfg(test)]
mod tests {
    use core::pin::Pin;
    use core::task::{Context, Poll, Waker};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    #[cfg(not(feature = "cubecl-wgpu"))]
    use cubecl::cpu;
    #[cfg(feature = "cubecl-wgpu")]
    use cubecl::wgpu;
    use cubecl_runtime::runtime::Runtime;
    use gymnasium_core::GymnasiumError;

    use super::{ObserveProviderRead, ReadDrainGuard, provider_read_error};
    // One runtime per feature profile: WGPU when enabled, else CubeCL CPU; the feature matrix
    // runs both.
    #[cfg(feature = "cubecl-wgpu")]
    type Rt = wgpu::WgpuRuntime;
    #[cfg(not(feature = "cubecl-wgpu"))]
    type Rt = cpu::CpuRuntime;

    #[derive(Clone, Copy)]
    enum FakeOutcome {
        PendingThenReady,
        PendingThenError,
        PendingThenPanic,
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
                FakeOutcome::PendingThenReady
                | FakeOutcome::PendingThenError
                | FakeOutcome::PendingThenPanic
                    if poll == 0 =>
                {
                    let _ = this.signal.send("pending");
                    cx.waker().wake_by_ref();
                    Poll::Pending
                }
                FakeOutcome::PendingThenReady | FakeOutcome::Ready => {
                    let _ = this.signal.send("ready");
                    Poll::Ready(Ok(()))
                }
                FakeOutcome::PendingThenError => {
                    let _ = this.signal.send("drain-error");
                    Poll::Ready(Err(()))
                }
                FakeOutcome::PendingThenPanic => {
                    let _ = this.signal.send("drain-panic");
                    panic!("fake provider read panic after cancellation")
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

    struct SignalAfter<F> {
        future: F,
        signal: mpsc::Sender<&'static str>,
    }

    impl<F> Future for SignalAfter<F>
    where
        F: Future + Send + Unpin + 'static,
    {
        type Output = F::Output;

        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let this = self.as_mut().get_mut();
            let result = Pin::new(&mut this.future).poll(cx);
            if result.is_ready() {
                let _ = this.signal.send("observed");
            }
            result
        }
    }

    fn observed_read(
        future: FakeRead,
        provider_failed: Arc<AtomicBool>,
    ) -> ObserveProviderRead<impl Future<Output = gymnasium_core::GymnasiumResult<Vec<u8>>> + Send>
    {
        let provider = async move {
            future
                .await
                .map(|()| vec![7])
                .map_err(|()| GymnasiumError::DependencyError("fake provider read failed".into()))
        };
        ObserveProviderRead::new(provider, provider_failed, "fake provider read")
    }

    fn context() -> Context<'static> {
        Context::from_waker(Waker::noop())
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
    fn provider_read_failures_are_typed_dependency_errors() {
        let error = provider_read_error::<Rt, _>("fake read", "mapping failed");
        assert!(matches!(
            error,
            GymnasiumError::DependencyError(message)
                if message == format!("{} fake read read failed: mapping failed", <Rt as gymnasium_core::CubeClBackend>::LABEL)
        ));
    }

    #[test]
    fn observed_success_leaves_provider_latch_clear() {
        let (signal, receiver) = mpsc::channel();
        let provider_failed = Arc::new(AtomicBool::new(false));
        let mut guarded = Box::pin(ReadDrainGuard::new(observed_read(
            FakeRead::new(signal, FakeOutcome::Ready),
            provider_failed.clone(),
        )));
        let mut context = context();
        assert!(matches!(
            guarded.as_mut().poll(&mut context),
            Poll::Ready(Ok(values)) if values == vec![7]
        ));
        receive(&receiver, "ready");
        assert!(!provider_failed.load(Ordering::Acquire));
    }

    #[test]
    fn observed_direct_error_and_panic_set_provider_latch() {
        for outcome in [FakeOutcome::Error, FakeOutcome::Panic] {
            let (signal, receiver) = mpsc::channel();
            let polls = Arc::new(AtomicUsize::new(0));
            let future = FakeRead {
                polls: polls.clone(),
                signal,
                outcome,
                gate: None,
                _resource: None,
            };
            let provider_failed = Arc::new(AtomicBool::new(false));
            let mut guarded = Box::pin(ReadDrainGuard::new(observed_read(
                future,
                provider_failed.clone(),
            )));
            let mut context = context();
            let result = guarded.as_mut().poll(&mut context);
            assert!(matches!(
                result,
                Poll::Ready(Err(ref error))
                    if match outcome {
                        FakeOutcome::Error => true,
                        FakeOutcome::Panic => error
                            .to_string()
                            .contains("CubeCL provider fake provider read panicked"),
                        FakeOutcome::PendingThenReady
                        | FakeOutcome::PendingThenError
                        | FakeOutcome::PendingThenPanic
                        | FakeOutcome::PendingUntilReleased
                        | FakeOutcome::Ready => false,
                    }
            ));
            receive(
                &receiver,
                match outcome {
                    FakeOutcome::Error => "error",
                    FakeOutcome::Panic => "panic",
                    FakeOutcome::PendingThenReady
                    | FakeOutcome::PendingThenError
                    | FakeOutcome::PendingThenPanic
                    | FakeOutcome::PendingUntilReleased
                    | FakeOutcome::Ready => unreachable!(),
                },
            );
            assert!(provider_failed.load(Ordering::Acquire));
            drop(guarded);
            assert_eq!(polls.load(Ordering::SeqCst), 1);
            assert!(receiver.try_recv().is_err());
        }
    }

    #[test]
    fn cancelled_pending_error_and_panic_set_latch_after_drain_and_release_resource() {
        for outcome in [FakeOutcome::PendingThenError, FakeOutcome::PendingThenPanic] {
            let (signal, receiver) = mpsc::channel();
            let (observed_signal, observed_receiver) = mpsc::channel();
            let polls = Arc::new(AtomicUsize::new(0));
            let drops = Arc::new(AtomicUsize::new(0));
            let future = FakeRead {
                polls: polls.clone(),
                signal: signal.clone(),
                outcome,
                gate: None,
                _resource: Some(DropSentinel {
                    drops: drops.clone(),
                    signal,
                }),
            };
            let provider_failed = Arc::new(AtomicBool::new(false));
            let observed = observed_read(future, provider_failed.clone());
            let mut guarded = Box::pin(ReadDrainGuard::new(SignalAfter {
                future: observed,
                signal: observed_signal,
            }));
            let mut context = context();
            assert!(guarded.as_mut().poll(&mut context).is_pending());
            receive(&receiver, "pending");
            drop(guarded);
            receive(
                &receiver,
                match outcome {
                    FakeOutcome::PendingThenError => "drain-error",
                    FakeOutcome::PendingThenPanic => "drain-panic",
                    FakeOutcome::PendingThenReady
                    | FakeOutcome::PendingUntilReleased
                    | FakeOutcome::Ready
                    | FakeOutcome::Error
                    | FakeOutcome::Panic => unreachable!(),
                },
            );
            receive(&observed_receiver, "observed");
            receive(&receiver, "dropped");
            assert!(provider_failed.load(Ordering::Acquire));
            assert_eq!(drops.load(Ordering::SeqCst), 1);
            assert_eq!(polls.load(Ordering::SeqCst), 2);
            assert!(receiver.try_recv().is_err());
        }
    }

    /// The batched reader returns exactly what one read per handle returns, in request order, and
    /// reports a malformed extent with the same typed error and message as the single reader.
    #[test]
    fn batched_read_matches_individual_reads_and_their_errors() {
        use cubecl::prelude::*;

        use super::super::runtime::runtime_client;
        use super::{DeviceRead, read_device_bytes_batch, read_device_values};

        let client = runtime_client::<Rt>(&<Rt as Runtime>::Device::default());
        let state = [1.5f32, -0.0, f32::MIN_POSITIVE, 3.25e7, -2.5, 0.1];
        let flags = [0u32, 1, 7, u32::MAX];
        let state_h = client.create_from_slice(f32::as_bytes(&state));
        let flags_h = client.create_from_slice(u32::as_bytes(&flags));

        let batch = read_device_bytes_batch::<Rt>(
            &client,
            vec![
                DeviceRead::new::<f32>(state_h.clone(), state.len(), "fake state")
                    .expect("state request"),
                DeviceRead::new::<u32>(flags_h.clone(), flags.len(), "fake flags")
                    .expect("flags request"),
                DeviceRead::new::<f32>(state_h.clone(), state.len(), "fake state again")
                    .expect("repeated state request"),
            ],
            "fake batch",
        )
        .expect("batched read");
        assert_eq!(batch.len(), 3);
        let single_state = read_device_values::<Rt, f32>(&client, state_h.clone(), 6, "fake state")
            .expect("single state read");
        let single_flags = read_device_values::<Rt, u32>(&client, flags_h.clone(), 4, "fake flags")
            .expect("single flags read");
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(f32::from_bytes(&batch[0])), bits(&single_state));
        assert_eq!(bits(&single_state), bits(&state));
        assert_eq!(u32::from_bytes(&batch[1]), single_flags.as_slice());
        assert_eq!(single_flags, flags);
        assert_eq!(bits(f32::from_bytes(&batch[2])), bits(&single_state));

        // A wrong expected length on any handle fails the whole batch with that handle's message.
        let single_error = read_device_values::<Rt, u32>(&client, flags_h.clone(), 5, "fake flags")
            .expect_err("single read rejects a wrong extent");
        let batch_error = read_device_bytes_batch::<Rt>(
            &client,
            vec![
                DeviceRead::new::<f32>(state_h.clone(), state.len(), "fake state")
                    .expect("state request"),
                DeviceRead::new::<u32>(flags_h, 5, "fake flags").expect("flags request"),
            ],
            "fake batch",
        )
        .expect_err("batched read rejects a wrong extent");
        assert!(matches!(single_error, GymnasiumError::DependencyError(_)));
        assert!(matches!(batch_error, GymnasiumError::DependencyError(_)));
        assert_eq!(batch_error.to_string(), single_error.to_string());
        assert_eq!(
            single_error.to_string(),
            format!(
                "Dependency error: {} fake flags read returned 16 bytes, expected 20",
                <Rt as gymnasium_core::CubeClBackend>::LABEL
            )
        );

        // An overflowing request is rejected before the provider sees it, as the single read does.
        let single_overflow =
            read_device_values::<Rt, f32>(&client, state_h.clone(), usize::MAX, "big")
                .expect_err("single read rejects an overflowing extent");
        let Err(batch_overflow) = DeviceRead::new::<f32>(state_h, usize::MAX, "big") else {
            panic!("batched request rejects an overflowing extent");
        };
        assert!(matches!(single_overflow, GymnasiumError::ValueError(_)));
        assert!(matches!(batch_overflow, GymnasiumError::ValueError(_)));
        assert_eq!(batch_overflow.to_string(), single_overflow.to_string());

        let empty =
            read_device_bytes_batch::<Rt>(&client, Vec::new(), "empty batch").expect("empty batch");
        assert_eq!(empty.len(), 0, "an empty batch reads nothing");
    }
}
