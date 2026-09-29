//! Native compatibility and admission tests for asynchronous resident stepping.
#![cfg(feature = "cubecl-wgpu")]
#![allow(deprecated)]

use std::{
    fmt::Debug,
    future::Future,
    pin::Pin,
    sync::{Arc, OnceLock},
    task::{Context, Poll, Wake, Waker},
    thread,
    time::{Duration, Instant},
};

use cubecl::prelude::*;
use cubecl::wgpu::{
    AutoGraphicsApi, RuntimeOptions, WgpuDevice, WgpuRuntime, init_device, init_setup,
};
use gymnasium_core::{
    CubeClWgpuBuffer, DeviceDType, EnvironmentOperation, GymnasiumError, GymnasiumResult,
    MutationDisposition,
};
use gymnasium_envs::{
    DeviceStep, ResidentContinuousEnv, ResidentPixelEnv, ResidentSceneEnv, WgpuResidentCartPole,
    WgpuResidentFlappy, WgpuResidentMountainCarContinuous, WgpuResidentPendulum,
    WgpuResidentPointMass,
};

struct ThreadWaker {
    thread: thread::Thread,
}

/// Every test initializes this before constructing environments. The two registered clients
/// share one selected physical setup, so mismatch coverage needs no second adapter or CPU ICD.
fn init_test_clients() -> &'static WgpuDevice {
    static FOREIGN_DEVICE: OnceLock<WgpuDevice> = OnceLock::new();
    FOREIGN_DEVICE.get_or_init(|| {
        let setup =
            init_setup::<AutoGraphicsApi>(&WgpuDevice::default(), RuntimeOptions::default());
        init_device(setup, RuntimeOptions::default())
    })
}

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.thread.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.thread.unpark();
    }
}

/// Drive a non-`Send` resident future and record whether its provider readback yielded once.
fn drive<F: Future>(future: F) -> (F::Output, bool) {
    let current = thread::current();
    let waker = Waker::from(Arc::new(ThreadWaker {
        thread: current.clone(),
    }));
    let mut context = Context::from_waker(&waker);
    let mut future = Box::pin(future);
    let mut saw_pending = false;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        assert!(
            Instant::now() < deadline,
            "resident async future exceeded its 30-second native test deadline"
        );
        match Future::poll(Pin::as_mut(&mut future), &mut context) {
            Poll::Ready(output) => return (output, saw_pending),
            Poll::Pending => {
                saw_pending = true;
                thread::park_timeout(Duration::from_millis(1));
            }
        }
    }
}

/// Force one caller-visible suspension before polling the provider future. This proves that an
/// async resident step remains usable across a deterministic `Pending`; it does not claim that
/// the native provider itself yielded on its first poll.
struct YieldOnce<F> {
    inner: Pin<Box<F>>,
    yielded: bool,
}

impl<F: Future> Future for YieldOnce<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: only the `yielded` flag is modified; the pinned `inner` remains pinned.
        let this = unsafe { self.get_unchecked_mut() };
        if !this.yielded {
            this.yielded = true;
            context.waker().wake_by_ref();
            return Poll::Pending;
        }
        this.inner.as_mut().poll(context)
    }
}

fn yield_once<F: Future>(future: F) -> YieldOnce<F> {
    YieldOnce {
        inner: Box::pin(future),
        yielded: false,
    }
}

fn raw_lease(
    bytes: &[u8],
    shape: Vec<usize>,
    dtype: DeviceDType,
    device: WgpuDevice,
) -> CubeClWgpuBuffer {
    let client = WgpuRuntime::client(&device);
    // SAFETY: the handle is allocated by the client for the recorded `device`. Shape/dtype
    // mismatches describe valid byte extents; foreign-device cases use the actual other client.
    unsafe {
        CubeClWgpuBuffer::try_from_handle(client.create_from_slice(bytes), shape, dtype, device)
    }
    .expect("test action lease byte extent")
}

fn u32_lease(values: &[u32], shape: Vec<usize>) -> CubeClWgpuBuffer {
    raw_lease(
        u32::as_bytes(values),
        shape,
        DeviceDType::U32,
        WgpuDevice::default(),
    )
}

fn f32_lease(values: &[f32], shape: Vec<usize>) -> CubeClWgpuBuffer {
    raw_lease(
        f32::as_bytes(values),
        shape,
        DeviceDType::F32,
        WgpuDevice::default(),
    )
}

fn read_f32(lease: CubeClWgpuBuffer) -> Vec<f32> {
    let client = WgpuRuntime::client(lease.device());
    f32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
}

fn read_u32(lease: CubeClWgpuBuffer) -> Vec<u32> {
    let client = WgpuRuntime::client(lease.device());
    u32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
}

fn assert_steps_equal(expected: &DeviceStep, actual: &DeviceStep, label: &str) {
    assert_eq!(
        read_f32(expected.reward_buffer().expect("expected reward lease")),
        read_f32(actual.reward_buffer().expect("actual reward lease")),
        "{label}: reward"
    );
    assert_eq!(
        read_u32(
            expected
                .terminated_buffer()
                .expect("expected terminated lease"),
        ),
        read_u32(actual.terminated_buffer().expect("actual terminated lease"),),
        "{label}: terminated"
    );
    assert_eq!(
        read_u32(
            expected
                .truncated_buffer()
                .expect("expected truncated lease"),
        ),
        read_u32(actual.truncated_buffer().expect("actual truncated lease"),),
        "{label}: truncated"
    );
    assert_eq!(
        read_u32(expected.first_buffer().expect("expected first lease")),
        read_u32(actual.first_buffer().expect("actual first lease")),
        "{label}: first"
    );
    assert_eq!(
        read_f32(
            expected
                .observation_buffer()
                .expect("expected observation lease"),
        ),
        read_f32(
            actual
                .observation_buffer()
                .expect("actual observation lease"),
        ),
        "{label}: observation"
    );
    assert_eq!(expected.infos(), actual.infos(), "{label}: infos");
    assert_eq!(
        expected.final_infos(),
        actual.final_infos(),
        "{label}: final infos"
    );
    assert_eq!(
        expected.num_envs(),
        actual.num_envs(),
        "{label}: lane count"
    );
    assert_eq!(
        expected.auto_reset_mode(),
        actual.auto_reset_mode(),
        "{label}: reset mode"
    );
}

fn assert_unchanged_step_error(error: GymnasiumError, label: &str) {
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::Unchanged,
            ..
        } => {}
        other => panic!("{label}: expected unchanged Step error, got {other:?}"),
    }
}

fn cartpole_state(env: &WgpuResidentCartPole) -> Vec<f32> {
    read_f32(
        env.obs_packed_buffer()
            .expect("resident CartPole observation lease"),
    )
}

fn flappy_state(env: &WgpuResidentFlappy) -> Vec<gymnasium_core::Scene> {
    env.lane_scenes().expect("resident Flappy scene state")
}

fn pixel_parity<E, S>(label: &str, seed: u64, lanes: usize, state: fn(&E) -> S)
where
    E: ResidentPixelEnv,
    S: Debug + PartialEq,
{
    let mut sync = E::new(lanes, seed);
    let mut asynchronous = E::new(lanes, seed);
    sync.reset_env();
    asynchronous.reset_env();
    assert_eq!(state(&sync), state(&asynchronous), "{label}: reset");

    let retained_sync = sync
        .render_packed_buffer()
        .expect("retained sync pixel lease");
    let retained_async = asynchronous
        .render_packed_buffer()
        .expect("retained async pixel lease");
    let retained_sync_values = read_f32(retained_sync.clone());
    let retained_async_values = read_f32(retained_async.clone());
    let mut retained_sync_step = None;
    let mut retained_async_step = None;
    let mut retained_sync_step_values = Vec::new();
    let mut retained_async_step_values = Vec::new();

    for step_index in 0..4 {
        let actions: Vec<u32> = (0..lanes)
            .map(|lane| ((lane + step_index) % E::N_ACTIONS) as u32)
            .collect();
        let sync_step = sync
            .step_device(u32_lease(&actions, vec![lanes]))
            .expect("sync resident pixel step");
        let (async_step, _saw_pending) =
            drive(asynchronous.step_device_async(u32_lease(&actions, vec![lanes])));
        let async_step = async_step.expect("async resident pixel step");
        if step_index == 0 {
            retained_sync_step = Some(
                sync_step
                    .observation_buffer()
                    .expect("retained sync transition lease"),
            );
            retained_async_step = Some(
                async_step
                    .observation_buffer()
                    .expect("retained async transition lease"),
            );
            retained_sync_step_values = read_f32(
                retained_sync_step
                    .as_ref()
                    .expect("retained sync transition lease")
                    .clone(),
            );
            retained_async_step_values = read_f32(
                retained_async_step
                    .as_ref()
                    .expect("retained async transition lease")
                    .clone(),
            );
        }
        assert_steps_equal(
            &sync_step,
            &async_step,
            &format!("{label} step {step_index}"),
        );
        assert_eq!(state(&sync), state(&asynchronous), "{label}: state");
    }

    assert_eq!(
        read_f32(retained_sync),
        retained_sync_values,
        "{label}: old sync lease changed after later steps"
    );
    assert_eq!(
        read_f32(retained_async),
        retained_async_values,
        "{label}: old async lease changed after later steps"
    );
    assert_eq!(
        read_f32(retained_sync_step.expect("retained sync transition lease must exist")),
        retained_sync_step_values,
        "{label}: old sync transition lease changed after later steps"
    );
    assert_eq!(
        read_f32(retained_async_step.expect("retained async transition lease must exist")),
        retained_async_step_values,
        "{label}: old async transition lease changed after later steps"
    );

    sync.reset_env();
    asynchronous.reset_env();
    assert_eq!(
        state(&sync),
        state(&asynchronous),
        "{label}: reset RNG/state trajectory"
    );
}

fn continuous_state<E: ResidentContinuousEnv>(env: &E) -> Vec<f32> {
    env.lane_observations()
        .expect("resident continuous observation")
        .into_iter()
        .flatten()
        .collect()
}

fn continuous_action(step_index: usize, lanes: usize, dim: usize) -> Vec<f32> {
    (0..lanes * dim)
        .map(|index| {
            if dim == 1 {
                if step_index.is_multiple_of(2) {
                    0.5
                } else {
                    -0.5
                }
            } else if index % dim == 0 {
                0.5
            } else if step_index.is_multiple_of(2) {
                1.5
            } else {
                -1.5
            }
        })
        .collect()
}

fn continuous_parity<E: ResidentContinuousEnv>(label: &str, seed: u64, lanes: usize) {
    let mut sync = E::new(lanes, seed);
    let mut asynchronous = E::new(lanes, seed);
    sync.reset();
    asynchronous.reset();
    assert_eq!(
        continuous_state(&sync),
        continuous_state(&asynchronous),
        "{label}: reset"
    );

    let retained_sync = sync
        .obs_packed_buffer()
        .expect("retained sync continuous lease");
    let retained_async = asynchronous
        .obs_packed_buffer()
        .expect("retained async continuous lease");
    let retained_sync_values = read_f32(retained_sync.clone());
    let retained_async_values = read_f32(retained_async.clone());
    let mut retained_sync_step = None;
    let mut retained_async_step = None;
    let mut retained_sync_step_values = Vec::new();
    let mut retained_async_step_values = Vec::new();

    for step_index in 0..4 {
        let actions = continuous_action(step_index, lanes, E::ACT_DIM);
        let sync_step = sync
            .step_device(f32_lease(&actions, vec![lanes, E::ACT_DIM]))
            .expect("sync resident continuous step");
        let (async_step, _saw_pending) =
            drive(asynchronous.step_device_async(f32_lease(&actions, vec![lanes, E::ACT_DIM])));
        let async_step = async_step.expect("async resident continuous step");
        if step_index == 0 {
            retained_sync_step = Some(
                sync_step
                    .observation_buffer()
                    .expect("retained sync transition lease"),
            );
            retained_async_step = Some(
                async_step
                    .observation_buffer()
                    .expect("retained async transition lease"),
            );
            retained_sync_step_values = read_f32(
                retained_sync_step
                    .as_ref()
                    .expect("retained sync transition lease")
                    .clone(),
            );
            retained_async_step_values = read_f32(
                retained_async_step
                    .as_ref()
                    .expect("retained async transition lease")
                    .clone(),
            );
        }
        assert_steps_equal(
            &sync_step,
            &async_step,
            &format!("{label} step {step_index}"),
        );
        assert_eq!(
            continuous_state(&sync),
            continuous_state(&asynchronous),
            "{label}: state"
        );
    }

    assert_eq!(
        read_f32(retained_sync),
        retained_sync_values,
        "{label}: old sync lease changed after later steps"
    );
    assert_eq!(
        read_f32(retained_async),
        retained_async_values,
        "{label}: old async lease changed after later steps"
    );
    assert_eq!(
        read_f32(retained_sync_step.expect("retained sync transition lease must exist"),),
        retained_sync_step_values,
        "{label}: old sync transition lease changed after later steps"
    );
    assert_eq!(
        read_f32(retained_async_step.expect("retained async transition lease must exist"),),
        retained_async_step_values,
        "{label}: old async transition lease changed after later steps"
    );

    sync.reset();
    asynchronous.reset();
    assert_eq!(
        continuous_state(&sync),
        continuous_state(&asynchronous),
        "{label}: reset RNG/state trajectory"
    );
}

fn pixel_terminal_parity<E, S>(
    label: &str,
    seed: u64,
    lanes: usize,
    state: fn(&E) -> S,
    action: fn(usize) -> Vec<u32>,
) where
    E: ResidentPixelEnv,
    S: Debug + PartialEq,
{
    let mut sync = E::new(lanes, seed);
    let mut asynchronous = E::new(lanes, seed);
    sync.reset_env();
    asynchronous.reset_env();

    let mut terminal_seen = false;
    for step_index in 0..512 {
        let actions = action(lanes);
        let sync_step = sync
            .step_device(u32_lease(&actions, vec![lanes]))
            .expect("sync terminal probe step");
        let (async_step, _provider_saw_pending) =
            drive(asynchronous.step_device_async(u32_lease(&actions, vec![lanes])));
        let async_step = async_step.expect("async terminal probe step");
        let sync_terminated = read_u32(
            sync_step
                .terminated_buffer()
                .expect("sync terminal mask lease"),
        );
        let async_terminated = read_u32(
            async_step
                .terminated_buffer()
                .expect("async terminal mask lease"),
        );
        let sync_truncated = read_u32(
            sync_step
                .truncated_buffer()
                .expect("sync truncated mask lease"),
        );
        let async_truncated = read_u32(
            async_step
                .truncated_buffer()
                .expect("async truncated mask lease"),
        );
        assert_eq!(
            sync_terminated, async_terminated,
            "{label}: terminated mask"
        );
        assert_eq!(sync_truncated, async_truncated, "{label}: truncated mask");
        assert_eq!(
            state(&sync),
            state(&asynchronous),
            "{label}: terminal state"
        );
        if sync_terminated.iter().any(|&flag| flag != 0)
            || sync_truncated.iter().any(|&flag| flag != 0)
        {
            terminal_seen = true;
            assert_steps_equal(
                &sync_step,
                &async_step,
                &format!("{label}: terminal step {step_index}"),
            );
            let reset_actions = action(lanes);
            let sync_reset = sync
                .step_device(u32_lease(&reset_actions, vec![lanes]))
                .expect("sync next-step reset");
            let (async_reset, _provider_saw_pending) =
                drive(asynchronous.step_device_async(u32_lease(&reset_actions, vec![lanes])));
            let async_reset = async_reset.expect("async next-step reset");
            assert_steps_equal(&sync_reset, &async_reset, &format!("{label}: reset step"));
            assert_eq!(
                read_u32(sync_reset.first_buffer().expect("sync first mask lease")),
                read_u32(async_reset.first_buffer().expect("async first mask lease")),
                "{label}: reset first mask"
            );
            assert!(
                read_u32(sync_reset.first_buffer().expect("sync first mask lease"))
                    .iter()
                    .any(|&flag| flag != 0),
                "{label}: terminal lane must report first=1 on next step"
            );
            assert_eq!(state(&sync), state(&asynchronous), "{label}: reset state");
            break;
        }
    }
    assert!(
        terminal_seen,
        "{label}: terminal/reset probe never reached an end"
    );
}

fn cartpole_terminal_action(lanes: usize) -> Vec<u32> {
    vec![1_u32; lanes]
}

fn flappy_terminal_action(lanes: usize) -> Vec<u32> {
    vec![0_u32; lanes]
}

fn continuous_horizon_parity<E: ResidentContinuousEnv>(label: &str, seed: u64, lanes: usize) {
    let mut sync = E::new(lanes, seed);
    let mut asynchronous = E::new(lanes, seed);
    sync.reset();
    asynchronous.reset();

    let mut final_sync_step = None;
    let mut final_async_step = None;
    for step_index in 0..E::MAX_EPISODE_STEPS {
        let actions = vec![0.0_f32; lanes * E::ACT_DIM];
        let sync_step = sync
            .step_device(f32_lease(&actions, vec![lanes, E::ACT_DIM]))
            .expect("sync horizon step");
        let (async_step, _provider_saw_pending) =
            drive(asynchronous.step_device_async(f32_lease(&actions, vec![lanes, E::ACT_DIM])));
        let async_step = async_step.expect("async horizon step");
        assert_eq!(
            read_u32(
                sync_step
                    .terminated_buffer()
                    .expect("sync horizon terminated lease")
            ),
            read_u32(
                async_step
                    .terminated_buffer()
                    .expect("async horizon terminated lease")
            ),
            "{label}: horizon terminated mask at step {step_index}"
        );
        assert_eq!(
            read_u32(
                sync_step
                    .truncated_buffer()
                    .expect("sync horizon truncated lease")
            ),
            read_u32(
                async_step
                    .truncated_buffer()
                    .expect("async horizon truncated lease")
            ),
            "{label}: horizon truncated mask at step {step_index}"
        );
        if step_index + 1 == E::MAX_EPISODE_STEPS {
            final_sync_step = Some(sync_step);
            final_async_step = Some(async_step);
        }
    }

    let final_sync_step = final_sync_step.expect("continuous horizon has one final step");
    let final_async_step = final_async_step.expect("continuous horizon has one final step");
    assert_steps_equal(
        &final_sync_step,
        &final_async_step,
        &format!("{label}: horizon"),
    );
    let final_terminated = read_u32(
        final_sync_step
            .terminated_buffer()
            .expect("final terminated mask lease"),
    );
    let final_truncated = read_u32(
        final_sync_step
            .truncated_buffer()
            .expect("final truncated mask lease"),
    );
    assert!(
        final_terminated.iter().any(|&flag| flag != 0)
            || final_truncated.iter().any(|&flag| flag != 0),
        "{label}: horizon boundary must end at least one lane"
    );
    assert_eq!(
        continuous_state(&sync),
        continuous_state(&asynchronous),
        "{label}: horizon state"
    );

    let actions = vec![0.0_f32; lanes * E::ACT_DIM];
    let sync_reset = sync
        .step_device(f32_lease(&actions, vec![lanes, E::ACT_DIM]))
        .expect("sync horizon next-step reset");
    let (async_reset, _provider_saw_pending) =
        drive(asynchronous.step_device_async(f32_lease(&actions, vec![lanes, E::ACT_DIM])));
    let async_reset = async_reset.expect("async horizon next-step reset");
    assert_steps_equal(
        &sync_reset,
        &async_reset,
        &format!("{label}: horizon reset"),
    );
    assert!(
        read_u32(sync_reset.first_buffer().expect("sync horizon first lease"))
            .iter()
            .any(|&flag| flag != 0),
        "{label}: horizon next step must report first=1"
    );
    assert_eq!(
        continuous_state(&sync),
        continuous_state(&asynchronous),
        "{label}: horizon reset state"
    );
}

fn pixel_invalid_actions<E: ResidentPixelEnv>(
    lanes: usize,
) -> Vec<(&'static str, CubeClWgpuBuffer)> {
    let valid = vec![0_u32; lanes];
    vec![
        (
            "shape",
            raw_lease(
                u32::as_bytes(&valid),
                vec![1, lanes],
                DeviceDType::U32,
                WgpuDevice::default(),
            ),
        ),
        (
            "dtype",
            raw_lease(
                u32::as_bytes(&valid),
                vec![lanes],
                DeviceDType::F32,
                WgpuDevice::default(),
            ),
        ),
        (
            "device",
            raw_lease(
                u32::as_bytes(&valid),
                vec![lanes],
                DeviceDType::U32,
                init_test_clients().clone(),
            ),
        ),
        (
            "discrete value",
            u32_lease(&vec![E::N_ACTIONS as u32; lanes], vec![lanes]),
        ),
    ]
}

fn pixel_validation<E, S>(label: &str, seed: u64, lanes: usize, state: fn(&E) -> S)
where
    E: ResidentPixelEnv,
    S: Debug + PartialEq,
{
    let mut asynchronous = E::new(lanes, seed);
    let mut sync = E::new(lanes, seed);
    let mut twin = E::new(lanes, seed);
    asynchronous.reset_env();
    sync.reset_env();
    twin.reset_env();

    for (kind, action) in pixel_invalid_actions::<E>(lanes) {
        let before = state(&asynchronous);
        let (result, _saw_pending) = drive(asynchronous.step_device_async(action));
        let error = result.expect_err("invalid async pixel action");
        assert_unchanged_step_error(error, &format!("{label} async {kind}"));
        assert_eq!(state(&asynchronous), before, "{label} async {kind} state");
    }

    for (kind, action) in pixel_invalid_actions::<E>(lanes) {
        let before = state(&sync);
        let error = sync
            .step_device(action)
            .expect_err("invalid sync pixel action");
        assert_unchanged_step_error(error, &format!("{label} sync {kind}"));
        assert_eq!(state(&sync), before, "{label} sync {kind} state");
    }

    let valid = vec![1_u32; lanes];
    let (async_step, _saw_pending) =
        drive(asynchronous.step_device_async(u32_lease(&valid, vec![lanes])));
    let async_step = async_step.expect("valid async pixel action after rejection");
    let sync_step = sync
        .step_device(u32_lease(&valid, vec![lanes]))
        .expect("valid sync pixel action after rejection");
    let twin_step = twin
        .step_device(u32_lease(&valid, vec![lanes]))
        .expect("valid twin pixel action");
    assert_steps_equal(&async_step, &twin_step, &format!("{label}: async RNG"));
    assert_steps_equal(&sync_step, &twin_step, &format!("{label}: sync RNG"));
    assert_eq!(
        state(&asynchronous),
        state(&twin),
        "{label}: async RNG state"
    );
    assert_eq!(state(&sync), state(&twin), "{label}: sync RNG state");
}

fn continuous_invalid_actions<E: ResidentContinuousEnv>(
    lanes: usize,
) -> Vec<(&'static str, CubeClWgpuBuffer)> {
    let elements = lanes * E::ACT_DIM;
    let valid = vec![0.0_f32; elements];
    let mut nan = valid.clone();
    nan[0] = f32::NAN;
    let mut infinity = valid.clone();
    infinity[0] = f32::INFINITY;
    let mut below = valid.clone();
    below[0] = E::ACTION_LOW_PER_DIM[0] - 1.0;
    let mut above = valid.clone();
    above[0] = E::ACTION_HIGH_PER_DIM[0] + 1.0;
    let shape = vec![lanes, E::ACT_DIM];
    vec![
        (
            "shape",
            raw_lease(
                f32::as_bytes(&valid),
                vec![elements],
                DeviceDType::F32,
                WgpuDevice::default(),
            ),
        ),
        (
            "dtype",
            raw_lease(
                f32::as_bytes(&valid),
                shape.clone(),
                DeviceDType::U32,
                WgpuDevice::default(),
            ),
        ),
        (
            "device",
            raw_lease(
                f32::as_bytes(&valid),
                shape.clone(),
                DeviceDType::F32,
                init_test_clients().clone(),
            ),
        ),
        ("NaN", f32_lease(&nan, shape.clone())),
        ("infinity", f32_lease(&infinity, shape.clone())),
        ("below lower bound", f32_lease(&below, shape.clone())),
        ("above upper bound", f32_lease(&above, shape)),
    ]
}

fn continuous_validation<E: ResidentContinuousEnv>(label: &str, seed: u64, lanes: usize) {
    let mut asynchronous = E::new(lanes, seed);
    let mut sync = E::new(lanes, seed);
    let mut twin = E::new(lanes, seed);
    asynchronous.reset();
    sync.reset();
    twin.reset();

    for (kind, action) in continuous_invalid_actions::<E>(lanes) {
        let before = continuous_state(&asynchronous);
        let (result, _saw_pending) = drive(asynchronous.step_device_async(action));
        let error = result.expect_err("invalid async continuous action");
        assert_unchanged_step_error(error, &format!("{label} async {kind}"));
        assert_eq!(
            continuous_state(&asynchronous),
            before,
            "{label} async {kind} state"
        );
    }

    for (kind, action) in continuous_invalid_actions::<E>(lanes) {
        let before = continuous_state(&sync);
        let error = sync
            .step_device(action)
            .expect_err("invalid sync continuous action");
        assert_unchanged_step_error(error, &format!("{label} sync {kind}"));
        assert_eq!(continuous_state(&sync), before, "{label} sync {kind} state");
    }

    let valid = continuous_action(0, lanes, E::ACT_DIM);
    let (async_step, _saw_pending) =
        drive(asynchronous.step_device_async(f32_lease(&valid, vec![lanes, E::ACT_DIM])));
    let async_step = async_step.expect("valid async continuous action after rejection");
    let sync_step = sync
        .step_device(f32_lease(&valid, vec![lanes, E::ACT_DIM]))
        .expect("valid sync continuous action after rejection");
    let twin_step = twin
        .step_device(f32_lease(&valid, vec![lanes, E::ACT_DIM]))
        .expect("valid twin continuous action");
    assert_steps_equal(&async_step, &twin_step, &format!("{label}: async RNG"));
    assert_steps_equal(&sync_step, &twin_step, &format!("{label}: sync RNG"));
    assert_eq!(
        continuous_state(&asynchronous),
        continuous_state(&twin),
        "{label}: async RNG state"
    );
    assert_eq!(
        continuous_state(&sync),
        continuous_state(&twin),
        "{label}: sync RNG state"
    );
}

fn drop_before_poll_pixel<E, S>(label: &str, seed: u64, lanes: usize, state: fn(&E) -> S)
where
    E: ResidentPixelEnv,
    S: Debug + PartialEq,
{
    let mut env = E::new(lanes, seed);
    env.reset_env();
    let before = state(&env);
    let action = u32_lease(&vec![0_u32; lanes], vec![lanes]);
    let future = env.step_device_async(action);
    drop(future);
    assert_eq!(state(&env), before, "{label}: dropped future mutated state");

    let (result, saw_pending) = drive(yield_once(
        env.step_device_async(u32_lease(&vec![0_u32; lanes], vec![lanes])),
    ));
    assert!(
        saw_pending,
        "{label}: deterministic caller suspension did not yield Pending"
    );
    result.expect("{label}: valid step after dropped future");
}

fn drop_before_poll_continuous<E: ResidentContinuousEnv>(label: &str, seed: u64, lanes: usize) {
    let mut env = E::new(lanes, seed);
    env.reset();
    let before = continuous_state(&env);
    let action = f32_lease(&vec![0.0_f32; lanes * E::ACT_DIM], vec![lanes, E::ACT_DIM]);
    let future = env.step_device_async(action);
    drop(future);
    assert_eq!(
        continuous_state(&env),
        before,
        "{label}: dropped future mutated state"
    );

    let (result, saw_pending) = drive(yield_once(env.step_device_async(f32_lease(
        &vec![0.0_f32; lanes * E::ACT_DIM],
        vec![lanes, E::ACT_DIM],
    ))));
    assert!(
        saw_pending,
        "{label}: deterministic caller suspension did not yield Pending"
    );
    result.expect("{label}: valid step after dropped future");
}

#[test]
fn native_sync_async_parity_covers_all_resident_families_and_shapes() {
    init_test_clients();
    for &seed in &[7_u64, 71_u64] {
        for &lanes in &[1_usize, 3_usize] {
            pixel_parity::<WgpuResidentCartPole, _>("CartPole", seed, lanes, cartpole_state);
            pixel_parity::<WgpuResidentFlappy, _>("Flappy", seed, lanes, flappy_state);
            continuous_parity::<WgpuResidentPendulum>("Pendulum", seed, lanes);
            continuous_parity::<WgpuResidentMountainCarContinuous>(
                "MountainCarContinuous",
                seed,
                lanes,
            );
            continuous_parity::<WgpuResidentPointMass>("PointMass", seed, lanes);
        }
    }
}

#[test]
fn native_sync_async_validation_preserves_state_and_rng_for_all_families() {
    init_test_clients();
    pixel_validation::<WgpuResidentCartPole, _>("CartPole", 101, 3, cartpole_state);
    pixel_validation::<WgpuResidentFlappy, _>("Flappy", 103, 3, flappy_state);
    continuous_validation::<WgpuResidentPendulum>("Pendulum", 107, 3);
    continuous_validation::<WgpuResidentMountainCarContinuous>("MountainCarContinuous", 109, 3);
    continuous_validation::<WgpuResidentPointMass>("PointMass", 113, 3);
}

#[test]
fn native_async_terminal_and_horizon_reset_parity() {
    init_test_clients();
    pixel_terminal_parity::<WgpuResidentCartPole, _>(
        "CartPole",
        121,
        1,
        cartpole_state,
        cartpole_terminal_action,
    );
    pixel_terminal_parity::<WgpuResidentFlappy, _>(
        "Flappy",
        123,
        1,
        flappy_state,
        flappy_terminal_action,
    );
    continuous_horizon_parity::<WgpuResidentPendulum>("Pendulum", 127, 1);
    continuous_horizon_parity::<WgpuResidentMountainCarContinuous>("MountainCarContinuous", 127, 1);
    continuous_horizon_parity::<WgpuResidentPointMass>("PointMass", 127, 1);
}

#[test]
fn native_async_cancellation_and_default_capability_are_safe() {
    init_test_clients();
    drop_before_poll_pixel::<WgpuResidentCartPole, _>("CartPole", 127, 2, cartpole_state);
    drop_before_poll_pixel::<WgpuResidentFlappy, _>("Flappy", 127, 2, flappy_state);
    drop_before_poll_continuous::<WgpuResidentPendulum>("Pendulum", 127, 2);
    drop_before_poll_continuous::<WgpuResidentMountainCarContinuous>(
        "MountainCarContinuous",
        127,
        2,
    );
    drop_before_poll_continuous::<WgpuResidentPointMass>("PointMass", 127, 2);

    let mut fixture = ExternalPixelFixture {
        device: WgpuDevice::default(),
    };
    let (result, _saw_pending) = drive(fixture.step_device_async(u32_lease(&[0], vec![1])));
    match result.expect_err("external fixture must use the default unsupported async method") {
        GymnasiumError::UnsupportedEnvironmentCapability {
            capability: "asynchronous resident stepping",
            ..
        } => {}
        error => panic!("external fixture returned the wrong async error: {error:?}"),
    }
}

struct ExternalPixelFixture {
    device: WgpuDevice,
}

impl ResidentPixelEnv for ExternalPixelFixture {
    const N_ACTIONS: usize = 2;
    const RENDER_C: usize = 1;
    const RENDER_H: usize = 1;
    const RENDER_W: usize = 1;

    fn try_new_on(_num_envs: usize, _seed: u64, device: WgpuDevice) -> GymnasiumResult<Self> {
        Ok(Self { device })
    }

    fn num_envs(&self) -> usize {
        1
    }

    fn device(&self) -> &WgpuDevice {
        &self.device
    }

    fn reset_env(&mut self) {}

    fn render_packed_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        Err(GymnasiumError::ValueError("fixture render".to_string()))
    }

    fn step_device(&mut self, _action: CubeClWgpuBuffer) -> GymnasiumResult<DeviceStep> {
        panic!("default async method must not fall back to sync stepping")
    }
}
