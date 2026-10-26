//! Browser WebGPU regression for validated asynchronous resident stepping.
//!
//! Build with `cargo test --locked -p gymnasium_envs --no-default-features
//! --features cubecl-wgpu --target wasm32-unknown-unknown --test resident_async_wasm
//! --no-run`, then run the emitted WASM through a matching wasm-bindgen-test-runner.
//! Physical adapter attribution is a separate runner requirement; this test never
//! falls back to synchronous device reads.
#![cfg(all(feature = "cubecl-wgpu", target_arch = "wasm32", target_os = "unknown"))]

use cubecl_runtime::runtime::Runtime;
use js_sys::Promise;
use std::task::{Context, Poll, Waker};

use cubecl::prelude::*;
use cubecl::wgpu::{self as wgpu, AutoCompiler, RuntimeOptions, WebGpu, WgpuDevice, WgpuRuntime};
use gymnasium_core::{
    CubeClWgpuBuffer, DeviceDType, EnvironmentOperation, GymnasiumError, MutationDisposition,
};
use gymnasium_envs::{
    DeviceStep, ResidentContinuousEnv, ResidentPixelEnv, WgpuResidentCartPole, WgpuResidentFlappy,
    WgpuResidentMountainCarContinuous, WgpuResidentPendulum, WgpuResidentPointMass,
};
use wasm_bindgen::JsValue;
use wasm_bindgen_futures::JsFuture;
use wasm_bindgen_test::{wasm_bindgen_test, wasm_bindgen_test_configure};

wasm_bindgen_test_configure!(run_in_browser);

// Chromium can answer a request made while its GPU process is still starting with null, and
// wgpu's browser backend panics on that answer. One warm-up request, asked again after a null,
// lets the provider's own request find the adapter; a second null still fails the test.
#[wasm_bindgen::prelude::wasm_bindgen(
    inline_js = "export async function warm_webgpu_adapter() { const o = {powerPreference:'high-performance'}; return Boolean((await navigator.gpu.requestAdapter(o)) || (await navigator.gpu.requestAdapter(o))); }"
)]
extern "C" {
    async fn warm_webgpu_adapter() -> JsValue;
}

#[derive(Debug, PartialEq)]
struct StepDigest {
    observation: Vec<f32>,
    reward: Vec<f32>,
    terminated: Vec<u32>,
    truncated: Vec<u32>,
    first: Vec<u32>,
}

async fn read_values<T: CubeElement>(buffer: &CubeClWgpuBuffer) -> Vec<T> {
    let client = WgpuRuntime::<AutoCompiler>::client(buffer.device());
    let mut results = client
        .read_async(vec![buffer.as_handle().clone()])
        .await
        .expect("async CubeCL read");
    assert_eq!(results.len(), 1, "one async read result");
    T::from_bytes(&results.remove(0)).to_vec()
}

async fn digest(step: &DeviceStep) -> StepDigest {
    let observation = step.observation_buffer().expect("step observation lease");
    let reward = step.reward_buffer().expect("step reward lease");
    let terminated = step.terminated_buffer().expect("step terminated lease");
    let truncated = step.truncated_buffer().expect("step truncated lease");
    let first = step.first_buffer().expect("step first lease");
    StepDigest {
        observation: read_values(&observation).await,
        reward: read_values(&reward).await,
        terminated: read_values(&terminated).await,
        truncated: read_values(&truncated).await,
        first: read_values(&first).await,
    }
}

async fn pixel_state<E: ResidentPixelEnv>(env: &E) -> Vec<f32> {
    let buffer = env
        .render_packed_buffer()
        .expect("resident pixel state lease");
    read_values(&buffer).await
}

async fn continuous_state<E: ResidentContinuousEnv>(env: &E) -> Vec<f32> {
    let buffer = env
        .obs_packed_buffer()
        .expect("resident continuous state lease");
    read_values(&buffer).await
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

async fn assert_invalid_pixel_action<E: ResidentPixelEnv>(
    env: &mut E,
    action: CubeClWgpuBuffer,
    label: &str,
) {
    let before = pixel_state(env).await;
    let error = env
        .step_device_async(action)
        .await
        .expect_err("invalid async pixel action");
    assert_unchanged_step_error(error, label);
    assert_eq!(
        pixel_state(env).await,
        before,
        "{label}: invalid action advanced state"
    );
}

async fn assert_invalid_continuous_action<E: ResidentContinuousEnv>(
    env: &mut E,
    action: CubeClWgpuBuffer,
    label: &str,
) {
    let before = continuous_state(env).await;
    let error = env
        .step_device_async(action)
        .await
        .expect_err("invalid async continuous action");
    assert_unchanged_step_error(error, label);
    assert_eq!(
        continuous_state(env).await,
        before,
        "{label}: invalid action advanced state"
    );
}

fn u32_lease(
    device: &WgpuDevice,
    values: &[u32],
    shape: Vec<usize>,
    metadata_device: WgpuDevice,
    dtype: DeviceDType,
) -> CubeClWgpuBuffer {
    assert_eq!(
        device, &metadata_device,
        "test lease must retain its actual origin"
    );
    let client = WgpuRuntime::<AutoCompiler>::client(device);
    let handle = client.create_from_slice(u32::as_bytes(values));
    // SAFETY: the handle is allocated by `device`, whose identity matches the recorded selector.
    unsafe { CubeClWgpuBuffer::try_from_handle(handle, shape, dtype, metadata_device) }
        .expect("probe lease byte extent")
}

fn f32_lease(
    device: &WgpuDevice,
    values: &[f32],
    shape: Vec<usize>,
    metadata_device: WgpuDevice,
    dtype: DeviceDType,
) -> CubeClWgpuBuffer {
    assert_eq!(
        device, &metadata_device,
        "test lease must retain its actual origin"
    );
    let client = WgpuRuntime::<AutoCompiler>::client(device);
    let handle = client.create_from_slice(f32::as_bytes(values));
    // SAFETY: the handle is allocated by `device`, whose identity matches the recorded selector.
    unsafe { CubeClWgpuBuffer::try_from_handle(handle, shape, dtype, metadata_device) }
        .expect("probe lease byte extent")
}

async fn yield_microtasks() {
    for _ in 0..4 {
        JsFuture::from(Promise::resolve(&JsValue::UNDEFINED))
            .await
            .expect("microtask turn");
    }
}

async fn exercise_discrete<E: ResidentPixelEnv>(label: &str, wrong_device: &WgpuDevice) {
    const LANES: usize = 2;
    const SEED: u64 = 0x519e_3779;
    let device = WgpuDevice::default();
    let mut control = E::try_new_on(LANES, SEED, device.clone()).expect("control resident env");
    let mut tested = E::try_new_on(LANES, SEED, device.clone()).expect("tested resident env");

    // The first validation read must be Pending in the browser. Dropping that future exercises
    // cancellation, then the same environment must accept and complete a later step.
    let cancelled_action = u32_lease(
        &device,
        &[0, 0],
        vec![LANES],
        device.clone(),
        DeviceDType::U32,
    );
    {
        let mut future = Box::pin(tested.step_device_async(cancelled_action));
        let mut context = Context::from_waker(Waker::noop());
        assert!(
            matches!(future.as_mut().poll(&mut context), Poll::Pending),
            "{label}: first async validation poll must be Pending"
        );
    }
    yield_microtasks().await;
    let control_after_cancel = control
        .step_device_async(u32_lease(
            &device,
            &[0, 0],
            vec![LANES],
            device.clone(),
            DeviceDType::U32,
        ))
        .await
        .expect("control step after cancellation");
    let tested_after_cancel = tested
        .step_device_async(u32_lease(
            &device,
            &[0, 0],
            vec![LANES],
            device.clone(),
            DeviceDType::U32,
        ))
        .await
        .expect("tested step after cancellation");
    assert_eq!(
        digest(&control_after_cancel).await,
        digest(&tested_after_cancel).await,
        "{label}: cancelled step changed state or RNG"
    );

    // Metadata doors reject shape, dtype, and recorded-device mismatches before any mutation.
    let bad_shape = u32_lease(
        &device,
        &[0, 0],
        vec![1, LANES],
        device.clone(),
        DeviceDType::U32,
    );
    let kind = format!("{label}: shape mismatch");
    assert_invalid_pixel_action(&mut tested, bad_shape, &kind).await;
    let bad_dtype = u32_lease(
        &device,
        &[0, 0],
        vec![LANES],
        device.clone(),
        DeviceDType::F32,
    );
    let kind = format!("{label}: dtype mismatch");
    assert_invalid_pixel_action(&mut tested, bad_dtype, &kind).await;
    let bad_device = u32_lease(
        wrong_device,
        &[0, 0],
        vec![LANES],
        wrong_device.clone(),
        DeviceDType::U32,
    );
    let kind = format!("{label}: device mismatch");
    assert_invalid_pixel_action(&mut tested, bad_device, &kind).await;

    // Discrete range validation must preserve the seeded state/RNG stream.
    let invalid = u32_lease(
        &device,
        &[E::N_ACTIONS as u32, 0],
        vec![LANES],
        device.clone(),
        DeviceDType::U32,
    );
    let kind = format!("{label}: out-of-range action");
    assert_invalid_pixel_action(&mut tested, invalid, &kind).await;
    let expected = control
        .step_device_async(u32_lease(
            &device,
            &[1 % E::N_ACTIONS as u32, 0],
            vec![LANES],
            device.clone(),
            DeviceDType::U32,
        ))
        .await
        .expect("control valid discrete step");
    let actual = tested
        .step_device_async(u32_lease(
            &device,
            &[1 % E::N_ACTIONS as u32, 0],
            vec![LANES],
            device.clone(),
            DeviceDType::U32,
        ))
        .await
        .expect("tested valid discrete step");
    let expected_digest = digest(&expected).await;
    assert_eq!(
        expected_digest,
        digest(&actual).await,
        "{label}: invalid action changed state/RNG"
    );

    // Keep both transition leases alive across another launch, then prove their old readbacks are
    // still stable. All host observations below use read_async; no read_one/read_sync path exists.
    let old_expected = expected_digest;
    let old_actual = digest(&actual).await;
    let _next_control = control
        .step_device_async(u32_lease(
            &device,
            &[0, 1 % E::N_ACTIONS as u32],
            vec![LANES],
            device.clone(),
            DeviceDType::U32,
        ))
        .await
        .expect("next control step");
    let _next_tested = tested
        .step_device_async(u32_lease(
            &device,
            &[0, 1 % E::N_ACTIONS as u32],
            vec![LANES],
            device.clone(),
            DeviceDType::U32,
        ))
        .await
        .expect("next tested step");
    assert_eq!(
        old_expected,
        digest(&expected).await,
        "{label}: control lease changed after next step"
    );
    assert_eq!(
        old_actual,
        digest(&actual).await,
        "{label}: tested lease changed after next step"
    );
}

async fn exercise_continuous<E: ResidentContinuousEnv>(label: &str, wrong_device: &WgpuDevice) {
    const LANES: usize = 2;
    const SEED: u64 = 0x7a_11_4d_22;
    let device = WgpuDevice::default();
    let mut control = E::try_new_on(LANES, SEED, device.clone()).expect("control resident env");
    let mut tested = E::try_new_on(LANES, SEED, device.clone()).expect("tested resident env");
    let expected_shape = vec![LANES, E::ACT_DIM];
    let valid = vec![0.0f32; LANES * E::ACT_DIM];

    // Cancellation must leave a reusable env and its RNG stream unchanged.
    {
        let mut future = Box::pin(tested.step_device_async(f32_lease(
            &device,
            &valid,
            expected_shape.clone(),
            device.clone(),
            DeviceDType::F32,
        )));
        let mut context = Context::from_waker(Waker::noop());
        assert!(
            matches!(future.as_mut().poll(&mut context), Poll::Pending),
            "{label}: first async validation poll must be Pending"
        );
    }
    yield_microtasks().await;
    let control_after_cancel = control
        .step_device_async(f32_lease(
            &device,
            &valid,
            expected_shape.clone(),
            device.clone(),
            DeviceDType::F32,
        ))
        .await
        .expect("control step after cancellation");
    let tested_after_cancel = tested
        .step_device_async(f32_lease(
            &device,
            &valid,
            expected_shape.clone(),
            device.clone(),
            DeviceDType::F32,
        ))
        .await
        .expect("tested step after cancellation");
    assert_eq!(
        digest(&control_after_cancel).await,
        digest(&tested_after_cancel).await,
        "{label}: cancelled step changed state or RNG"
    );

    // Metadata rejects shape, dtype, and recorded-device mismatches before mutation.
    let wrong_shape = if E::ACT_DIM == 1 {
        vec![1, LANES]
    } else {
        vec![1, LANES * E::ACT_DIM]
    };
    let bad_shape = f32_lease(
        &device,
        &valid,
        wrong_shape,
        device.clone(),
        DeviceDType::F32,
    );
    let kind = format!("{label}: shape mismatch");
    assert_invalid_continuous_action(&mut tested, bad_shape, &kind).await;
    let bad_dtype = f32_lease(
        &device,
        &valid,
        expected_shape.clone(),
        device.clone(),
        DeviceDType::U32,
    );
    let kind = format!("{label}: dtype mismatch");
    assert_invalid_continuous_action(&mut tested, bad_dtype, &kind).await;
    let bad_device = f32_lease(
        wrong_device,
        &valid,
        expected_shape.clone(),
        wrong_device.clone(),
        DeviceDType::F32,
    );
    let kind = format!("{label}: device mismatch");
    assert_invalid_continuous_action(&mut tested, bad_device, &kind).await;

    // NaN, both infinities, and both sides of every per-dimension bound must be rejected.
    let mut invalid_values = vec![
        ("NaN", 0, f32::NAN),
        ("+Inf", 0, f32::INFINITY),
        ("-Inf", 0, f32::NEG_INFINITY),
        ("above-high dimension 0", 0, E::ACTION_HIGH_PER_DIM[0] + 1.0),
        ("below-low dimension 0", 0, E::ACTION_LOW_PER_DIM[0] - 1.0),
    ];
    if E::ACT_DIM > 1 {
        invalid_values.extend([
            ("above-high dimension 1", 1, E::ACTION_HIGH_PER_DIM[1] + 1.0),
            ("below-low dimension 1", 1, E::ACTION_LOW_PER_DIM[1] - 1.0),
        ]);
    }
    for (name, dimension, value) in invalid_values {
        let mut values = valid.clone();
        values[dimension] = value;
        let kind = format!("{label}: {name} action");
        assert_invalid_continuous_action(
            &mut tested,
            f32_lease(
                &device,
                &values,
                expected_shape.clone(),
                device.clone(),
                DeviceDType::F32,
            ),
            &kind,
        )
        .await;
    }

    // Valid control/test steps must still match exactly after every rejected value.
    let expected = control
        .step_device_async(f32_lease(
            &device,
            &valid,
            expected_shape.clone(),
            device.clone(),
            DeviceDType::F32,
        ))
        .await
        .expect("control valid continuous step");
    let actual = tested
        .step_device_async(f32_lease(
            &device,
            &valid,
            expected_shape,
            device.clone(),
            DeviceDType::F32,
        ))
        .await
        .expect("tested valid continuous step");
    let expected_digest = digest(&expected).await;
    assert_eq!(
        expected_digest,
        digest(&actual).await,
        "{label}: invalid action changed state/RNG"
    );
    let old_actual = digest(&actual).await;
    let _next = control
        .step_device_async(f32_lease(
            &device,
            &valid,
            vec![LANES, E::ACT_DIM],
            device.clone(),
            DeviceDType::F32,
        ))
        .await
        .expect("next control step");
    let _next_tested = tested
        .step_device_async(f32_lease(
            &device,
            &valid,
            vec![LANES, E::ACT_DIM],
            device.clone(),
            DeviceDType::F32,
        ))
        .await
        .expect("next tested step");
    assert_eq!(
        old_actual,
        digest(&actual).await,
        "{label}: transition lease changed after next step"
    );
}

#[wasm_bindgen_test]
async fn async_resident_all_five_validation_and_cancellation() {
    assert!(
        warm_webgpu_adapter().await.is_truthy(),
        "the browser offers no WebGPU adapter"
    );
    let device = WgpuDevice::default();
    let setup = wgpu::init_setup_async::<WebGpu>(&device, RuntimeOptions::default()).await;
    println!("ASYNC_PROBE_WGPU_ADAPTER={:?}", setup.adapter.get_info());
    println!("ASYNC_PROBE_WGPU_BACKEND={:?}", setup.backend);
    // Register the setup once under a distinct client selector. Foreign leases are allocated
    // through that actual client, preserving the typed lease's unsafe provenance contract.
    let foreign_device = wgpu::init_device(setup, RuntimeOptions::default());
    assert_ne!(device, foreign_device);

    exercise_discrete::<WgpuResidentCartPole>("CartPole", &foreign_device).await;
    exercise_discrete::<WgpuResidentFlappy>("Flappy", &foreign_device).await;
    exercise_continuous::<WgpuResidentPendulum>("Pendulum", &foreign_device).await;
    exercise_continuous::<WgpuResidentMountainCarContinuous>(
        "MountainCarContinuous",
        &foreign_device,
    )
    .await;
    exercise_continuous::<WgpuResidentPointMass>("PointMass", &foreign_device).await;
}

#[wasm_bindgen_test]
async fn async_pendulum_wide_reset_angles_preserve_reward_geometry() {
    use gymnasium_core::EnvParams;
    use gymnasium_envs::classic_control::pendulum_params::PendulumParams;

    assert!(
        warm_webgpu_adapter().await.is_truthy(),
        "the browser offers no WebGPU adapter"
    );
    let device = WgpuDevice::default();
    let setup = wgpu::init_setup_async::<WebGpu>(&device, RuntimeOptions::default()).await;
    println!("ASYNC_PROBE_WGPU_ADAPTER={:?}", setup.adapter.get_info());
    println!("ASYNC_PROBE_WGPU_BACKEND={:?}", setup.backend);
    for bound in [0.0, std::f64::consts::PI, 4.0 * std::f64::consts::PI, 1.0e6] {
        let params = PendulumParams {
            gravity: 0.0,
            reset_theta_bound: bound,
            reset_thetadot_bound: 0.0,
            ..PendulumParams::defaults()
        };
        let mut env = WgpuResidentPendulum::try_new_with_params_on(8, 42, params, device.clone())
            .expect("admitted reset range");
        env.try_reset_device().expect("browser-safe reset");
        let before = continuous_state(&env).await;
        let step = env
            .step_device_async(f32_lease(
                &device,
                &[0.0; 8],
                vec![8, 1],
                device.clone(),
                DeviceDType::F32,
            ))
            .await
            .expect("async step after reset");
        let actual = digest(&step).await;
        assert_eq!(actual.first, [0; 8]);
        for (lane, &[cos, sin, omega]) in before.as_chunks::<3>().0.iter().enumerate() {
            let theta = f64::from(sin).atan2(f64::from(cos));
            let omega = f64::from(omega);
            let expected = -(theta * theta + 0.1 * omega * omega);
            assert!(
                (f64::from(actual.reward[lane]) - expected).abs() < 1.0e-4,
                "reset bound {bound}, lane {lane}: expected {expected}, got {}",
                actual.reward[lane]
            );
        }
    }
}
