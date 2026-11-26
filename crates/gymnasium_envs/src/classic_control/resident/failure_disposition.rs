//! Unit witnesses for the resident health owner, compiled once per enabled CubeCL runtime:
//! `mod.rs` mounts this file under a per-runtime parent module that names the runtime under test as `Rt`.
//!
//! The seven concrete families all route through [`super::super::ResidentCore`]. These
//! tests inject synthetic and panic failures at each shared commit boundary and then exercise the
//! public checked method, proving that the concrete wrappers do not invent family-specific recovery
//! semantics.

use cubecl::future;
use cubecl::prelude::*;
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::{
    CubeClBuffer, DeviceDType, EnvironmentOperation, GymnasiumError, GymnasiumResult,
    MutationDisposition,
};

use super::Rt;
use crate::classic_control;
use crate::classic_control::acrobot_cubecl::ResidentAcrobot;
use crate::classic_control::cart_pole_cubecl::ResidentCartPole;
use crate::classic_control::flappy_cubecl::ResidentFlappy;
use crate::classic_control::mountain_car_continuous_cubecl::ResidentMountainCarContinuous;
use crate::classic_control::mountain_car_cubecl::ResidentMountainCar;
use crate::classic_control::pendulum_cubecl::ResidentPendulum;
use crate::classic_control::point_mass_cubecl::ResidentPointMass;
use crate::classic_control::resident::{
    DeviceStep, ResidentContinuousEnv, ResidentFailureStage, ResidentPixelEnv, ResidentSceneEnv,
};

type Dev = <Rt as Runtime>::Device;
type Lease = CubeClBuffer<Rt>;
type CartPole = ResidentCartPole<Rt>;
type Flappy = ResidentFlappy<Rt>;
type Pendulum = ResidentPendulum<Rt>;
type MountainCar = ResidentMountainCarContinuous<Rt>;
type PointMass = ResidentPointMass<Rt>;
type DiscreteMountainCar = ResidentMountainCar<Rt>;
type Acrobot = ResidentAcrobot<Rt>;

fn action_u32(values: &[u32], shape: Vec<usize>) -> Lease {
    let client = Rt::client(&Dev::default());
    // SAFETY: the handle is allocated by the default client of the runtime under test and the
    // supplied metadata describes its contiguous bytes exactly.
    unsafe {
        Lease::try_from_handle(
            client.create_from_slice(u32::as_bytes(values)),
            shape,
            DeviceDType::U32,
            Dev::default(),
        )
    }
    .expect("test action lease")
}

fn action_f32(values: &[f32], shape: Vec<usize>) -> Lease {
    let client = Rt::client(&Dev::default());
    // SAFETY: the handle is allocated by the default client of the runtime under test and the
    // supplied metadata describes its contiguous bytes exactly.
    unsafe {
        Lease::try_from_handle(
            client.create_from_slice(f32::as_bytes(values)),
            shape,
            DeviceDType::F32,
            Dev::default(),
        )
    }
    .expect("test action lease")
}

fn read_f32(result: GymnasiumResult<Lease>) -> Vec<f32> {
    let lease = result.expect("resident observation lease");
    let client = Rt::client(&Dev::default());
    f32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
}

fn assert_error(
    result: GymnasiumResult<DeviceStep<Rt>>,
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
            assert_eq!(
                actual_operation, operation,
                "resident error must report the operation that failed"
            );
            assert_eq!(
                actual_disposition, disposition,
                "resident error must preserve the mutation disposition"
            );
        }
        other => panic!("expected typed resident operation error, got {other:?}"),
    }
}

fn assert_caught_panic(
    result: GymnasiumResult<DeviceStep<Rt>>,
    operation: EnvironmentOperation,
    disposition: MutationDisposition,
) {
    let Err(error) = result else {
        panic!("panic injection unexpectedly returned a step")
    };
    match &error {
        GymnasiumError::EnvironmentOperationError {
            operation: actual_operation,
            disposition: actual_disposition,
            ..
        } => {
            assert_eq!(
                *actual_operation, operation,
                "caught provider panic must retain its operation"
            );
            assert_eq!(
                *actual_disposition, disposition,
                "caught provider panic must retain its mutation disposition"
            );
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
        } => assert_eq!(
            actual, disposition,
            "scene rejection must retain the resident disposition"
        ),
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
        } => assert_eq!(
            actual_disposition, disposition,
            "reset rejection must retain the resident disposition"
        ),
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
        } => assert_eq!(
            *actual_disposition, disposition,
            "caught reset panic must retain the resident disposition"
        ),
        other => panic!("expected typed resident reset panic error, got {other:?}"),
    }
    assert!(
        error.to_string().contains("panicked"),
        "reset panic injection must be converted by catch_provider_panic: {error}"
    );
}

fn assert_validation_provider_error(result: GymnasiumResult<DeviceStep<Rt>>, panic: bool) {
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
    match result.expect_err("resident parameter mutation must be rejected") {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::SetParams,
            disposition: actual,
            ..
        } => assert_eq!(
            actual, disposition,
            "parameter rejection must retain the resident disposition"
        ),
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

        // Middle boundary: provider launch progress is unknowable. Every later stateful operation,
        // including reset, are rejected until reconstruction.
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
            // The synchronous checked method must classify a readback failure as unknown even
            // though simulation admission has not happened. A lease retained before the failed
            // validation remains readable, while later stateful operations are refused.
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
                future::block_on(sync.step_device_async($action())),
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

            // The asynchronous checked method must classify the same read boundary and retain the
            // same terminal health. Its subsequent synchronous and asynchronous calls fail.
            let mut asynchronous: $type = <$type>::new(2, $seed + 1);
            asynchronous.$reset();
            let retained = $obs_lease(&asynchronous)
                .expect("retained asynchronous resident observation lease");
            let retained_values = read_f32(Ok(retained.clone()));
            asynchronous.inject_failure(stage);
            assert_validation_provider_error(
                future::block_on(asynchronous.step_device_async($action())),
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
                future::block_on(asynchronous.step_device_async($action())),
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

fn cart_action() -> Lease {
    action_u32(&[0, 1], vec![2])
}

fn cart_obs(env: &CartPole) -> Vec<f32> {
    read_f32(env.obs_packed_buffer())
}

fn cart_obs_lease(env: &CartPole) -> GymnasiumResult<Lease> {
    env.obs_packed_buffer()
}

#[test]
fn cart_pole_resident_failure_disposition_matrix() {
    resident_failure_matrix!(CartPole, 501, reset_device, cart_action, cart_obs);
}

#[test]
fn cart_pole_reset_provider_failures_are_contained_and_terminal() {
    // Every resident family's reset starts with ResidentCore::reset_flags, so this representative
    // CartPole witness covers the shared reset provider boundary used by all seven families.
    for stage in [
        ResidentFailureStage::ResetProvider,
        ResidentFailureStage::ResetProviderPanic,
    ] {
        let mut env = CartPole::new(2, 507);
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

fn flappy_action() -> Lease {
    action_u32(&[0, 1], vec![2])
}

fn flappy_obs(env: &Flappy) -> Vec<f32> {
    read_f32(env.render_packed_buffer())
}

fn flappy_obs_lease(env: &Flappy) -> GymnasiumResult<Lease> {
    env.render_packed_buffer()
}

#[test]
fn flappy_resident_failure_disposition_matrix() {
    resident_failure_matrix!(Flappy, 502, reset_device, flappy_action, flappy_obs);
}

fn pendulum_action() -> Lease {
    action_f32(&[0.5, -0.5], vec![2, 1])
}

fn pendulum_obs(env: &Pendulum) -> Vec<f32> {
    read_f32(env.obs_packed_buffer())
}

fn pendulum_obs_lease(env: &Pendulum) -> GymnasiumResult<Lease> {
    env.obs_packed_buffer()
}

#[test]
fn pendulum_resident_failure_disposition_matrix() {
    resident_failure_matrix!(Pendulum, 503, reset_device, pendulum_action, pendulum_obs);
}

fn mountain_car_action() -> Lease {
    action_f32(&[0.5, -0.5], vec![2, 1])
}

fn mountain_car_obs(env: &MountainCar) -> Vec<f32> {
    read_f32(env.obs_packed_buffer())
}

fn mountain_car_obs_lease(env: &MountainCar) -> GymnasiumResult<Lease> {
    env.obs_packed_buffer()
}

#[test]
fn mountain_car_resident_failure_disposition_matrix() {
    resident_failure_matrix!(
        MountainCar,
        504,
        reset_device,
        mountain_car_action,
        mountain_car_obs
    );
}

#[test]
fn mountain_car_classification_panic_is_caught_after_state_commit() {
    let mut env = MountainCar::new(2, 506);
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

fn point_mass_action() -> Lease {
    action_f32(&[0.5, -1.5, -0.5, 1.5], vec![2, 2])
}

fn point_mass_obs(env: &PointMass) -> Vec<f32> {
    read_f32(env.obs_packed_buffer())
}

fn point_mass_obs_lease(env: &PointMass) -> GymnasiumResult<Lease> {
    env.obs_packed_buffer()
}

#[test]
fn point_mass_resident_failure_disposition_matrix() {
    resident_failure_matrix!(
        PointMass,
        505,
        reset_device,
        point_mass_action,
        point_mass_obs
    );
}

#[test]
fn cart_pole_validation_provider_failure_is_terminal_sync_and_async() {
    validation_provider_failure_matrix!(CartPole, 601, reset_device, cart_action, cart_obs_lease);
}

#[test]
fn flappy_validation_provider_failure_is_terminal_sync_and_async() {
    validation_provider_failure_matrix!(Flappy, 602, reset_device, flappy_action, flappy_obs_lease);
}

#[test]
fn pendulum_validation_provider_failure_is_terminal_sync_and_async() {
    validation_provider_failure_matrix!(
        Pendulum,
        603,
        reset_device,
        pendulum_action,
        pendulum_obs_lease
    );
}

#[test]
fn mountain_car_validation_provider_failure_is_terminal_sync_and_async() {
    validation_provider_failure_matrix!(
        MountainCar,
        604,
        reset_device,
        mountain_car_action,
        mountain_car_obs_lease
    );
}

#[test]
fn point_mass_validation_provider_failure_is_terminal_sync_and_async() {
    validation_provider_failure_matrix!(
        PointMass,
        605,
        reset_device,
        point_mass_action,
        point_mass_obs_lease
    );
}

fn discrete_action() -> Lease {
    action_u32(&[0, 2], vec![2])
}

fn discrete_mountain_car_obs(env: &DiscreteMountainCar) -> Vec<f32> {
    read_f32(
        <DiscreteMountainCar as classic_control::ResidentDiscreteEnv<Rt>>::obs_packed_buffer(env),
    )
}

fn discrete_mountain_car_obs_lease(env: &DiscreteMountainCar) -> GymnasiumResult<Lease> {
    <DiscreteMountainCar as classic_control::ResidentDiscreteEnv<Rt>>::obs_packed_buffer(env)
}

fn acrobot_obs(env: &Acrobot) -> Vec<f32> {
    read_f32(<Acrobot as classic_control::ResidentDiscreteEnv<Rt>>::obs_packed_buffer(env))
}

fn acrobot_obs_lease(env: &Acrobot) -> GymnasiumResult<Lease> {
    <Acrobot as classic_control::ResidentDiscreteEnv<Rt>>::obs_packed_buffer(env)
}

#[test]
fn discrete_mountain_car_failure_disposition_matrix() {
    use crate::classic_control::ResidentDiscreteEnv;
    resident_failure_matrix!(
        DiscreteMountainCar,
        705,
        reset_device,
        discrete_action,
        discrete_mountain_car_obs
    );
}

#[test]
fn acrobot_failure_disposition_matrix() {
    use crate::classic_control::ResidentDiscreteEnv;
    resident_failure_matrix!(Acrobot, 706, reset_device, discrete_action, acrobot_obs);
}

#[test]
fn new_discrete_validation_provider_failures_are_terminal() {
    use crate::classic_control::ResidentDiscreteEnv;
    validation_provider_failure_matrix!(
        DiscreteMountainCar,
        707,
        reset_device,
        discrete_action,
        discrete_mountain_car_obs_lease
    );
    validation_provider_failure_matrix!(
        Acrobot,
        708,
        reset_device,
        discrete_action,
        acrobot_obs_lease
    );
}

/// Witnesses for the fallible trait resets and the state-observation discrete trait.
///
/// A separate module because importing [`ResidentDiscreteEnv`] beside [`ResidentPixelEnv`] makes
/// resident CartPole's method-call `step_device` ambiguous, and the matrices above call it that
/// way. Every call here names its trait.
mod trait_doors {
    use cubecl::future;
    use gymnasium_core::{
        DeviceDType, GymnasiumError, GymnasiumResult, MutationDisposition, VectorAutoResetMode,
    };

    use super::{CartPole, Dev, Flappy, Lease, MountainCar, Pendulum, PointMass, Rt};
    use crate::classic_control::resident::{
        DeviceStep, ResidentContinuousEnv, ResidentDiscreteEnv, ResidentFailureStage,
        ResidentPixelEnv,
    };

    /// Healthy trait reset succeeds; after an injected reset-provider failure the trait reset
    /// returns it, the infallible reset still swallows it, and the environment still requires reconstruction.
    fn assert_pixel_try_reset_reports<E: ResidentPixelEnv<Rt>>(
        mut env: E,
        inject: impl FnOnce(&mut E),
    ) {
        env.try_reset_env().expect("healthy pixel trait reset");
        inject(&mut env);
        super::assert_reset_error(env.try_reset_env(), MutationDisposition::ProviderUnknown);
        env.reset_env();
        super::assert_reset_error(env.try_reset_env(), MutationDisposition::ProviderUnknown);
    }

    fn assert_continuous_try_reset_reports<E: ResidentContinuousEnv<Rt>>(
        mut env: E,
        inject: impl FnOnce(&mut E),
    ) {
        env.try_reset().expect("healthy continuous trait reset");
        inject(&mut env);
        super::assert_reset_error(env.try_reset(), MutationDisposition::ProviderUnknown);
        env.reset();
        super::assert_reset_error(env.try_reset(), MutationDisposition::ProviderUnknown);
    }

    #[test]
    fn pixel_trait_try_reset_env_returns_the_provider_failure() {
        assert_pixel_try_reset_reports(<CartPole as ResidentPixelEnv<Rt>>::new(2, 701), |env| {
            env.inject_failure(ResidentFailureStage::ResetProvider);
        });
        assert_pixel_try_reset_reports(<Flappy as ResidentPixelEnv<Rt>>::new(2, 702), |env| {
            env.inject_failure(ResidentFailureStage::ResetProvider);
        });
    }

    #[test]
    fn continuous_trait_try_reset_returns_the_provider_failure() {
        assert_continuous_try_reset_reports(Pendulum::new(2, 703), |env| {
            env.inject_failure(ResidentFailureStage::ResetProvider);
        });
        assert_continuous_try_reset_reports(MountainCar::new(2, 704), |env| {
            env.inject_failure(ResidentFailureStage::ResetProvider);
        });
        assert_continuous_try_reset_reports(PointMass::new(2, 705), |env| {
            env.inject_failure(ResidentFailureStage::ResetProvider);
        });
    }

    /// Generic state-space driver: everything a discrete trainer touches, through the trait only.
    fn drive_discrete<E: ResidentDiscreteEnv<Rt>>(seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut env = E::try_new_on(3, seed, Dev::default()).expect("discrete build");
        assert_eq!(
            env.num_envs(),
            3,
            "discrete trait constructor must preserve the requested lane count"
        );
        assert_eq!(
            env.device(),
            &Dev::default(),
            "discrete trait constructor must preserve the requested device"
        );
        assert_eq!(
            E::AUTO_RESET_MODE,
            VectorAutoResetMode::NextStep,
            "resident discrete environments must use next-step autoreset"
        );
        env.try_reset_device().expect("discrete reset");
        let lease = env.obs_packed_buffer().expect("discrete obs lease");
        assert_eq!(
            lease.shape(),
            &[3, E::OBS_DIM],
            "discrete observation lease must match lane and observation dimensions"
        );
        assert_eq!(
            lease.dtype(),
            DeviceDType::F32,
            "discrete observation lease must use f32 values"
        );
        let reset_obs = super::read_f32(Ok(lease));

        let out_of_domain = u32::try_from(E::N_ACTIONS).expect("small action count");
        assert!(
            env.step_device(super::action_u32(&[0, out_of_domain, 1], vec![3]))
                .is_err(),
            "an out-of-domain action must be rejected"
        );
        assert_eq!(
            super::read_f32(env.obs_packed_buffer()),
            reset_obs,
            "a rejected action must leave resident state unchanged"
        );

        let step = env
            .step_device(super::action_u32(&[0, 1, 1], vec![3]))
            .expect("discrete step");
        assert_eq!(
            step.num_envs(),
            3,
            "discrete step must return one transition per lane"
        );
        let stepped_obs = super::read_f32(env.obs_packed_buffer());
        future::block_on(env.step_device_async(super::action_u32(&[1, 0, 1], vec![3])))
            .expect("discrete async step");
        (
            reset_obs,
            stepped_obs,
            super::read_f32(env.obs_packed_buffer()),
        )
    }

    #[test]
    fn cart_pole_discrete_trait_matches_the_inherent_and_pixel_doors() {
        let through_trait = drive_discrete::<CartPole>(711);

        let mut control = CartPole::try_new_on(3, 711, Dev::default()).expect("control build");
        control.try_reset_device().expect("control reset");
        let reset_obs = super::read_f32(control.obs_packed_buffer());
        <CartPole as ResidentPixelEnv<Rt>>::step_device(
            &mut control,
            super::action_u32(&[0, 1, 1], vec![3]),
        )
        .expect("control step");
        let stepped_obs = super::read_f32(control.obs_packed_buffer());
        future::block_on(<CartPole as ResidentPixelEnv<Rt>>::step_device_async(
            &mut control,
            super::action_u32(&[1, 0, 1], vec![3]),
        ))
        .expect("control async step");
        let async_obs = super::read_f32(control.obs_packed_buffer());

        assert_eq!(through_trait, (reset_obs, stepped_obs, async_obs));
    }

    #[test]
    fn cart_pole_discrete_trait_reset_returns_the_provider_failure() {
        let mut env = <CartPole as ResidentDiscreteEnv<Rt>>::new(2, 712);
        <CartPole as ResidentDiscreteEnv<Rt>>::try_reset_device(&mut env)
            .expect("healthy discrete reset");
        env.inject_failure(ResidentFailureStage::ResetProvider);
        super::assert_reset_error(
            <CartPole as ResidentDiscreteEnv<Rt>>::try_reset_device(&mut env),
            MutationDisposition::ProviderUnknown,
        );
        assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
    }

    /// A third-party implementer written against the pre-existing required methods only. Needs
    /// no adapter: it never touches a provider.
    #[derive(Default)]
    struct LegacyDouble {
        device: Dev,
        resets: usize,
    }

    fn unsupported<T>() -> GymnasiumResult<T> {
        Err(GymnasiumError::ValueError("test double".to_string()))
    }

    impl ResidentPixelEnv<Rt> for LegacyDouble {
        const N_ACTIONS: usize = 2;
        const RENDER_C: usize = 1;
        const RENDER_H: usize = 1;
        const RENDER_W: usize = 1;

        fn try_new_on(_: usize, _: u64, device: Dev) -> GymnasiumResult<Self> {
            Ok(Self { device, resets: 0 })
        }
        fn num_envs(&self) -> usize {
            1
        }
        fn device(&self) -> &Dev {
            &self.device
        }
        fn reset_env(&mut self) {
            self.resets += 1;
        }
        fn render_packed_buffer(&self) -> GymnasiumResult<Lease> {
            unsupported()
        }
        fn step_device(&mut self, _: Lease) -> GymnasiumResult<DeviceStep<Rt>> {
            unsupported()
        }
    }

    impl ResidentContinuousEnv<Rt> for LegacyDouble {
        const OBS_DIM: usize = 1;
        const ACT_DIM: usize = 1;
        const ACTION_LOW: f32 = -1.0;
        const ACTION_HIGH: f32 = 1.0;
        const ACTION_LOW_PER_DIM: &'static [f32] = &[-1.0];
        const ACTION_HIGH_PER_DIM: &'static [f32] = &[1.0];
        const MAX_EPISODE_STEPS: usize = 1;

        fn try_new_on(_: usize, _: u64, device: Dev) -> GymnasiumResult<Self> {
            Ok(Self { device, resets: 0 })
        }
        fn num_envs(&self) -> usize {
            1
        }
        fn device(&self) -> &Dev {
            &self.device
        }
        fn reset(&mut self) {
            self.resets += 10;
        }
        fn obs_packed_buffer(&self) -> GymnasiumResult<Lease> {
            unsupported()
        }
        fn step_device(&mut self, _: Lease) -> GymnasiumResult<DeviceStep<Rt>> {
            unsupported()
        }
    }

    impl ResidentDiscreteEnv<Rt> for LegacyDouble {
        const OBS_DIM: usize = 1;
        const N_ACTIONS: usize = 2;

        fn try_new_on(_: usize, _: u64, device: Dev) -> GymnasiumResult<Self> {
            Ok(Self { device, resets: 0 })
        }
        fn num_envs(&self) -> usize {
            1
        }
        fn device(&self) -> &Dev {
            &self.device
        }
        fn try_reset_device(&mut self) -> GymnasiumResult<()> {
            self.resets += 100;
            Ok(())
        }
        fn obs_packed_buffer(&self) -> GymnasiumResult<Lease> {
            unsupported()
        }
        fn step_device(&mut self, _: Lease) -> GymnasiumResult<DeviceStep<Rt>> {
            unsupported()
        }
    }

    #[test]
    fn provided_trait_resets_forward_to_the_infallible_reset() {
        let mut env = LegacyDouble::default();
        <LegacyDouble as ResidentPixelEnv<Rt>>::try_reset_env(&mut env)
            .expect("default pixel try_reset_env forwards to reset_env");
        assert_eq!(env.resets, 1);
        <LegacyDouble as ResidentContinuousEnv<Rt>>::try_reset(&mut env)
            .expect("default continuous try_reset forwards to reset");
        assert_eq!(env.resets, 11);
        <LegacyDouble as ResidentDiscreteEnv<Rt>>::try_reset_device(&mut env)
            .expect("required discrete reset");
        assert_eq!(env.resets, 111);
    }

    #[test]
    fn discrete_default_async_step_is_a_typed_unsupported_capability() {
        let mut env = LegacyDouble::default();
        match future::block_on(
            <LegacyDouble as ResidentDiscreteEnv<Rt>>::step_device_async(
                &mut env,
                super::action_u32(&[0], vec![1]),
            ),
        ) {
            Err(GymnasiumError::UnsupportedEnvironmentCapability { capability, .. }) => {
                assert_eq!(capability, "asynchronous resident stepping");
            }
            Err(other) => panic!("expected unsupported capability, got {other:?}"),
            Ok(_) => panic!("the default async method must not step"),
        }
    }
}
