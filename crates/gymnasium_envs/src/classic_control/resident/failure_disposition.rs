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

macro_rules! resident_failure_matrix {
    ($type:ty, $seed:expr, $reset:ident, $action:expr, $obs:ident) => {{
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

fn cart_action() -> CubeClWgpuBuffer {
    action_u32(&[0, 1], vec![2])
}

fn cart_obs(env: &WgpuResidentCartPole) -> Vec<f32> {
    read_f32(env.obs_packed_buffer())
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
