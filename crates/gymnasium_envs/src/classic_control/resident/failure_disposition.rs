//! Unit witnesses for the resident health owner.
//!
//! The five concrete WGPU families all route through [`super::ResidentCore`]. These tests inject
//! synthetic and panic failures at each shared commit boundary and then exercise the public
//! checked door, proving that the concrete wrappers do not invent family-specific recovery
//! semantics.

use super::ResidentFailureStage;
use crate::classic_control::resident::{
    DeviceStep, ResidentContinuousEnv, ResidentPixelEnv, ResidentSceneEnv,
};
use crate::classic_control::{
    cart_pole_cubecl::WgpuResidentCartPole, flappy_cubecl::WgpuResidentFlappy,
    mountain_car_continuous_cubecl::WgpuResidentMountainCarContinuous,
    pendulum_cubecl::WgpuResidentPendulum, point_mass_cubecl::WgpuResidentPointMass,
};
use cubecl::future::block_on;
use cubecl::prelude::*;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
use gymnasium_core::{
    CubeClWgpuBuffer, DeviceDType, EnvironmentOperation, GymnasiumError, GymnasiumResult,
    MutationDisposition,
};

fn action_u32(values: &[u32], shape: Vec<usize>) -> CubeClWgpuBuffer {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    // SAFETY: the handle is allocated by the default WGPU client and the supplied metadata
    // describes its contiguous bytes exactly.
    unsafe {
        CubeClWgpuBuffer::try_from_handle(
            client.create_from_slice(u32::as_bytes(values)),
            shape,
            DeviceDType::U32,
            WgpuDevice::default(),
        )
    }
    .expect("test action lease")
}

fn action_f32(values: &[f32], shape: Vec<usize>) -> CubeClWgpuBuffer {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    // SAFETY: the handle is allocated by the default WGPU client and the supplied metadata
    // describes its contiguous bytes exactly.
    unsafe {
        CubeClWgpuBuffer::try_from_handle(
            client.create_from_slice(f32::as_bytes(values)),
            shape,
            DeviceDType::F32,
            WgpuDevice::default(),
        )
    }
    .expect("test action lease")
}

fn read_f32(result: GymnasiumResult<CubeClWgpuBuffer>) -> Vec<f32> {
    let lease = result.expect("resident observation lease");
    let client = WgpuRuntime::client(&WgpuDevice::default());
    f32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
}

fn assert_error(
    result: GymnasiumResult<DeviceStep>,
    operation: EnvironmentOperation,
    disposition: MutationDisposition,
) {
    let error = result.expect_err("failure injection must return an error");
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation: actual_operation,
            disposition: actual_disposition,
            ..
        } => {
            assert_eq!(actual_operation, operation);
            assert_eq!(actual_disposition, disposition);
        }
        other => panic!("expected typed resident operation error, got {other:?}"),
    }
}

fn assert_caught_panic(
    result: GymnasiumResult<DeviceStep>,
    operation: EnvironmentOperation,
    disposition: MutationDisposition,
) {
    let error = match result {
        Ok(_) => panic!("panic injection unexpectedly returned a step"),
        Err(error) => error,
    };
    match &error {
        GymnasiumError::EnvironmentOperationError {
            operation: actual_operation,
            disposition: actual_disposition,
            ..
        } => {
            assert_eq!(*actual_operation, operation);
            assert_eq!(*actual_disposition, disposition);
        }
        other => panic!("expected typed resident panic error, got {other:?}"),
    }
    assert!(
        error.to_string().contains("panicked"),
        "panic injection must be converted by catch_provider_panic: {error}"
    );
}

fn assert_scene_error(env: &impl ResidentSceneEnv, disposition: MutationDisposition) {
    match env
        .lane_scenes()
        .expect_err("failed resident must reject scenes")
    {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Render,
            disposition: actual,
            ..
        } => assert_eq!(actual, disposition),
        other => panic!("expected typed resident scene error, got {other:?}"),
    }
}

fn assert_reset_error(result: GymnasiumResult<()>, disposition: MutationDisposition) {
    let error = result.expect_err("resident reset must return a typed error");
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Reset,
            disposition: actual_disposition,
            ..
        } => assert_eq!(actual_disposition, disposition),
        other => panic!("expected typed resident reset error, got {other:?}"),
    }
}

fn assert_caught_reset_panic(result: GymnasiumResult<()>, disposition: MutationDisposition) {
    let error = match result {
        Ok(()) => panic!("reset panic injection unexpectedly succeeded"),
        Err(error) => error,
    };
    match &error {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Reset,
            disposition: actual_disposition,
            ..
        } => assert_eq!(*actual_disposition, disposition),
        other => panic!("expected typed resident reset panic error, got {other:?}"),
    }
    assert!(
        error.to_string().contains("panicked"),
        "reset panic injection must be converted by catch_provider_panic: {error}"
    );
}

fn assert_validation_provider_error(result: GymnasiumResult<DeviceStep>, panic: bool) {
    let error = result.expect_err("validation provider failure must return an error");
    match &error {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        } => {}
        other => panic!("expected unknown Step validation provider error, got {other:?}"),
    }
    if panic {
        assert!(
            error.to_string().contains("panicked"),
            "validation provider panic must be converted by catch_provider_panic: {error}"
        );
    }
}

fn assert_set_params_error(result: GymnasiumResult<()>, disposition: MutationDisposition) {
    match result.expect_err("resident parameter mutation must be gated") {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::SetParams,
            disposition: actual,
            ..
        } => assert_eq!(actual, disposition),
        other => panic!("expected typed resident parameter error, got {other:?}"),
    }
}

macro_rules! resident_failure_matrix {
    ($type:ty, $seed:expr_2021, $reset:ident, $action:expr_2021, $obs:ident) => {{
        // First boundary: pure preflight failure. State remains readable and the next valid
        // checked action succeeds.
        let mut env: $type = <$type>::new(2, $seed);
        env.$reset();
        let before = $obs(&env);
        env.inject_failure(ResidentFailureStage::Preflight);
        assert_error(
            env.step_device($action()),
            EnvironmentOperation::Step,
            MutationDisposition::Unchanged,
        );
        assert_eq!(before, $obs(&env));
        env.step_device($action())
            .expect("preflight failure must be recoverable");

        // Middle boundary: provider launch progress is unknowable. Every later stateful door,
        // including reset, is deterministically gated until reconstruction.
        let mut env: $type = <$type>::new(2, $seed + 1);
        env.$reset();
        env.inject_failure(ResidentFailureStage::Provider);
        assert_error(
            env.step_device($action()),
            EnvironmentOperation::Step,
            MutationDisposition::ProviderUnknown,
        );
        assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
        assert_error(
            env.step_device($action()),
            EnvironmentOperation::Step,
            MutationDisposition::ProviderUnknown,
        );
        assert_reset_error(env.try_reset_device(), MutationDisposition::ProviderUnknown);
        assert_scene_error(&env, MutationDisposition::ProviderUnknown);

        // A real Rust panic from the provider boundary is caught at the same synchronous seam and
        // has the same unknown-progress disposition as an ordinary provider error.
        let mut env: $type = <$type>::new(2, $seed + 10);
        env.$reset();
        env.inject_failure(ResidentFailureStage::ProviderPanic);
        assert_caught_panic(
            env.step_device($action()),
            EnvironmentOperation::Step,
            MutationDisposition::ProviderUnknown,
        );
        assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
        assert_error(
            env.step_device($action()),
            EnvironmentOperation::Step,
            MutationDisposition::ProviderUnknown,
        );
        assert_reset_error(env.try_reset_device(), MutationDisposition::ProviderUnknown);
        assert_scene_error(&env, MutationDisposition::ProviderUnknown);

        // Post-commit boundary: state handles have been replaced before transition assembly
        // failed, so the owner reports Poisoned and remains terminal.
        let mut env: $type = <$type>::new(2, $seed + 2);
        env.$reset();
        env.inject_failure(ResidentFailureStage::PostCommit);
        assert_error(
            env.step_device($action()),
            EnvironmentOperation::Step,
            MutationDisposition::Poisoned,
        );
        assert_eq!(env.disposition(), MutationDisposition::Poisoned);
        assert_error(
            env.step_device($action()),
            EnvironmentOperation::Step,
            MutationDisposition::Poisoned,
        );
        assert_reset_error(env.try_reset_device(), MutationDisposition::Poisoned);
        assert_scene_error(&env, MutationDisposition::Poisoned);

        // A real panic after state-handle commit is caught by the post-commit seam and poisons the
        // owner deterministically; neither a later step nor reset can reuse those handles.
        let mut env: $type = <$type>::new(2, $seed + 20);
        env.$reset();
        env.inject_failure(ResidentFailureStage::PostCommitPanic);
        assert_caught_panic(
            env.step_device($action()),
            EnvironmentOperation::Step,
            MutationDisposition::Poisoned,
        );
        assert_eq!(env.disposition(), MutationDisposition::Poisoned);
        assert_error(
            env.step_device($action()),
            EnvironmentOperation::Step,
            MutationDisposition::Poisoned,
        );
        assert_reset_error(env.try_reset_device(), MutationDisposition::Poisoned);
        assert_scene_error(&env, MutationDisposition::Poisoned);

        // Each family adds an output/classification boundary after the shared core returns. A
        // real panic there is caught at that family call site and is poisoned after commit.
        let mut env: $type = <$type>::new(2, $seed + 30);
        env.$reset();
        env.inject_failure(ResidentFailureStage::FamilyPostCommitPanic);
        assert_caught_panic(
            env.step_device($action()),
            EnvironmentOperation::Step,
            MutationDisposition::Poisoned,
        );
        assert_eq!(env.disposition(), MutationDisposition::Poisoned);
        assert_error(
            env.step_device($action()),
            EnvironmentOperation::Step,
            MutationDisposition::Poisoned,
        );
        assert_reset_error(env.try_reset_device(), MutationDisposition::Poisoned);
        assert_scene_error(&env, MutationDisposition::Poisoned);
    }};
}

macro_rules! validation_provider_failure_matrix {
    ($type:ty, $seed:expr_2021, $reset:ident, $action:expr_2021, $obs_lease:ident) => {{
        for (is_panic, stage) in [
            (false, ResidentFailureStage::ValidationProvider),
            (true, ResidentFailureStage::ValidationProviderPanic),
        ] {
            // The synchronous checked door must classify a readback failure as unknown even
            // though simulation admission has not happened. A lease retained before the failed
            // validation remains readable, while every stateful door is gated afterwards.
            let mut sync: $type = <$type>::new(2, $seed);
            sync.$reset();
            let retained = $obs_lease(&sync).expect("retained resident observation lease");
            let retained_values = read_f32(Ok(retained.clone()));
            sync.inject_failure(stage);
            assert_validation_provider_error(sync.step_device($action()), is_panic);
            assert_eq!(
                sync.disposition(),
                MutationDisposition::ProviderUnknown,
                "sync validation provider failure must update resident health"
            );
            assert_eq!(
                read_f32(Ok(retained)),
                retained_values,
                "sync validation provider failure must preserve retained observation lease"
            );
            assert_error(
                sync.step_device($action()),
                EnvironmentOperation::Step,
                MutationDisposition::ProviderUnknown,
            );
            assert_error(
                block_on(sync.step_device_async($action())),
                EnvironmentOperation::Step,
                MutationDisposition::ProviderUnknown,
            );
            assert_reset_error(
                sync.try_reset_device(),
                MutationDisposition::ProviderUnknown,
            );
            assert_scene_error(&sync, MutationDisposition::ProviderUnknown);
            assert_set_params_error(
                sync.set_lanes_params(&[]),
                MutationDisposition::ProviderUnknown,
            );

            // The asynchronous checked door must classify the same read boundary and retain the
            // same terminal health. Its subsequent synchronous and asynchronous doors fail closed.
            let mut asynchronous: $type = <$type>::new(2, $seed + 1);
            asynchronous.$reset();
            let retained = $obs_lease(&asynchronous)
                .expect("retained asynchronous resident observation lease");
            let retained_values = read_f32(Ok(retained.clone()));
            asynchronous.inject_failure(stage);
            assert_validation_provider_error(
                block_on(asynchronous.step_device_async($action())),
                is_panic,
            );
            assert_eq!(
                asynchronous.disposition(),
                MutationDisposition::ProviderUnknown,
                "async validation provider failure must update resident health"
            );
            assert_eq!(
                read_f32(Ok(retained)),
                retained_values,
                "async validation provider failure must preserve retained observation lease"
            );
            assert_error(
                asynchronous.step_device($action()),
                EnvironmentOperation::Step,
                MutationDisposition::ProviderUnknown,
            );
            assert_error(
                block_on(asynchronous.step_device_async($action())),
                EnvironmentOperation::Step,
                MutationDisposition::ProviderUnknown,
            );
            assert_reset_error(
                asynchronous.try_reset_device(),
                MutationDisposition::ProviderUnknown,
            );
            assert_scene_error(&asynchronous, MutationDisposition::ProviderUnknown);
            assert_set_params_error(
                asynchronous.set_lanes_params(&[]),
                MutationDisposition::ProviderUnknown,
            );
        }
    }};
}

fn cart_action() -> CubeClWgpuBuffer {
    action_u32(&[0, 1], vec![2])
}

fn cart_obs(env: &WgpuResidentCartPole) -> Vec<f32> {
    read_f32(env.obs_packed_buffer())
}

fn cart_obs_lease(env: &WgpuResidentCartPole) -> GymnasiumResult<CubeClWgpuBuffer> {
    env.obs_packed_buffer()
}

#[test]
fn cart_pole_resident_failure_disposition_matrix() {
    resident_failure_matrix!(
        WgpuResidentCartPole,
        501,
        reset_device,
        cart_action,
        cart_obs
    );
}

#[test]
fn cart_pole_reset_provider_failures_are_contained_and_terminal() {
    // Every resident family's reset starts with ResidentCore::reset_flags, so this representative
    // CartPole witness covers the shared reset provider boundary used by all five families.
    for stage in [
        ResidentFailureStage::ResetProvider,
        ResidentFailureStage::ResetProviderPanic,
    ] {
        let mut env = WgpuResidentCartPole::new(2, 507);
        env.reset_device();
        env.inject_failure(stage);
        let result = env.try_reset_device();
        match stage {
            ResidentFailureStage::ResetProvider => {
                assert_reset_error(result, MutationDisposition::ProviderUnknown);
            }
            ResidentFailureStage::ResetProviderPanic => {
                assert_caught_reset_panic(result, MutationDisposition::ProviderUnknown);
            }
            _ => unreachable!("only reset stages are injected here"),
        }
        assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
        assert_error(
            env.step_device(cart_action()),
            EnvironmentOperation::Step,
            MutationDisposition::ProviderUnknown,
        );
        assert_reset_error(env.try_reset_device(), MutationDisposition::ProviderUnknown);
        assert_scene_error(&env, MutationDisposition::ProviderUnknown);
    }
}

fn flappy_action() -> CubeClWgpuBuffer {
    action_u32(&[0, 1], vec![2])
}

fn flappy_obs(env: &WgpuResidentFlappy) -> Vec<f32> {
    read_f32(env.render_packed_buffer())
}

fn flappy_obs_lease(env: &WgpuResidentFlappy) -> GymnasiumResult<CubeClWgpuBuffer> {
    env.render_packed_buffer()
}

#[test]
fn flappy_resident_failure_disposition_matrix() {
    resident_failure_matrix!(
        WgpuResidentFlappy,
        502,
        reset_device,
        flappy_action,
        flappy_obs
    );
}

fn pendulum_action() -> CubeClWgpuBuffer {
    action_f32(&[0.5, -0.5], vec![2, 1])
}

fn pendulum_obs(env: &WgpuResidentPendulum) -> Vec<f32> {
    read_f32(env.obs_packed_buffer())
}

fn pendulum_obs_lease(env: &WgpuResidentPendulum) -> GymnasiumResult<CubeClWgpuBuffer> {
    env.obs_packed_buffer()
}

#[test]
fn pendulum_resident_failure_disposition_matrix() {
    resident_failure_matrix!(
        WgpuResidentPendulum,
        503,
        reset_device,
        pendulum_action,
        pendulum_obs
    );
}

fn mountain_car_action() -> CubeClWgpuBuffer {
    action_f32(&[0.5, -0.5], vec![2, 1])
}

fn mountain_car_obs(env: &WgpuResidentMountainCarContinuous) -> Vec<f32> {
    read_f32(env.obs_packed_buffer())
}

fn mountain_car_obs_lease(
    env: &WgpuResidentMountainCarContinuous,
) -> GymnasiumResult<CubeClWgpuBuffer> {
    env.obs_packed_buffer()
}

#[test]
fn mountain_car_resident_failure_disposition_matrix() {
    resident_failure_matrix!(
        WgpuResidentMountainCarContinuous,
        504,
        reset_device,
        mountain_car_action,
        mountain_car_obs
    );
}

#[test]
fn mountain_car_classification_panic_is_caught_after_state_commit() {
    let mut env = WgpuResidentMountainCarContinuous::new(2, 506);
    env.reset_device();
    env.inject_failure(ResidentFailureStage::ClassificationPanic);
    assert_caught_panic(
        env.step_device(mountain_car_action()),
        EnvironmentOperation::Step,
        MutationDisposition::Poisoned,
    );
    assert_eq!(env.disposition(), MutationDisposition::Poisoned);
    assert_error(
        env.step_device(mountain_car_action()),
        EnvironmentOperation::Step,
        MutationDisposition::Poisoned,
    );
    assert_reset_error(env.try_reset_device(), MutationDisposition::Poisoned);
    assert_scene_error(&env, MutationDisposition::Poisoned);
}

fn point_mass_action() -> CubeClWgpuBuffer {
    action_f32(&[0.5, -1.5, -0.5, 1.5], vec![2, 2])
}

fn point_mass_obs(env: &WgpuResidentPointMass) -> Vec<f32> {
    read_f32(env.obs_packed_buffer())
}

fn point_mass_obs_lease(env: &WgpuResidentPointMass) -> GymnasiumResult<CubeClWgpuBuffer> {
    env.obs_packed_buffer()
}

#[test]
fn point_mass_resident_failure_disposition_matrix() {
    resident_failure_matrix!(
        WgpuResidentPointMass,
        505,
        reset_device,
        point_mass_action,
        point_mass_obs
    );
}

#[test]
fn cart_pole_validation_provider_failure_is_terminal_sync_and_async() {
    validation_provider_failure_matrix!(
        WgpuResidentCartPole,
        601,
        reset_device,
        cart_action,
        cart_obs_lease
    );
}

#[test]
fn flappy_validation_provider_failure_is_terminal_sync_and_async() {
    validation_provider_failure_matrix!(
        WgpuResidentFlappy,
        602,
        reset_device,
        flappy_action,
        flappy_obs_lease
    );
}

#[test]
fn pendulum_validation_provider_failure_is_terminal_sync_and_async() {
    validation_provider_failure_matrix!(
        WgpuResidentPendulum,
        603,
        reset_device,
        pendulum_action,
        pendulum_obs_lease
    );
}

#[test]
fn mountain_car_validation_provider_failure_is_terminal_sync_and_async() {
    validation_provider_failure_matrix!(
        WgpuResidentMountainCarContinuous,
        604,
        reset_device,
        mountain_car_action,
        mountain_car_obs_lease
    );
}

#[test]
fn point_mass_validation_provider_failure_is_terminal_sync_and_async() {
    validation_provider_failure_matrix!(
        WgpuResidentPointMass,
        605,
        reset_device,
        point_mass_action,
        point_mass_obs_lease
    );
}
