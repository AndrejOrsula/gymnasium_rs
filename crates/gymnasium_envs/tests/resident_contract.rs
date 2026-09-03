//! Contract witnesses for checked versus genuinely resident WGPU action doors.
#![cfg(feature = "cubecl-wgpu")]
#![allow(deprecated)]

use cubecl::prelude::*;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
use gymnasium_core::MutationDisposition;
use gymnasium_core::{
    CubeClWgpuBuffer, DeviceDType, GymnasiumError, GymnasiumResult, VectorAutoResetMode,
};
use gymnasium_envs::{
    CartPoleConfig, ResidentContinuousEnv, ResidentPixelEnv, WgpuCartPoleVectorEnv,
    WgpuHostCartPoleVectorEnv, WgpuResidentCartPole, WgpuResidentFlappy,
    WgpuResidentMountainCarContinuous, WgpuResidentPendulum, WgpuResidentPointMass,
};

fn u32_action(values: &[u32], shape: Vec<usize>) -> CubeClWgpuBuffer {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    // SAFETY: the handle is allocated by the default WGPU client and the shape matches its bytes.
    unsafe {
        CubeClWgpuBuffer::try_from_handle(
            client.create_from_slice(u32::as_bytes(values)),
            shape,
            DeviceDType::U32,
            WgpuDevice::default(),
        )
    }
    .expect("typed u32 action lease")
}

fn f32_action(values: &[f32], shape: Vec<usize>) -> CubeClWgpuBuffer {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    // SAFETY: the handle is allocated by the default WGPU client and the shape matches its bytes.
    unsafe {
        CubeClWgpuBuffer::try_from_handle(
            client.create_from_slice(f32::as_bytes(values)),
            shape,
            DeviceDType::F32,
            WgpuDevice::default(),
        )
    }
    .expect("typed f32 action lease")
}

fn read_f32(lease: GymnasiumResult<CubeClWgpuBuffer>) -> Vec<f32> {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    f32::from_bytes(
        &client.read_one_unchecked(lease.expect("typed resident f32 lease").into_handle()),
    )
    .to_vec()
}

fn read_u32(lease: GymnasiumResult<CubeClWgpuBuffer>) -> Vec<u32> {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    u32::from_bytes(
        &client.read_one_unchecked(lease.expect("typed resident u32 lease").into_handle()),
    )
    .to_vec()
}

fn assert_steps_match(
    checked: &gymnasium_envs::DeviceStep,
    unchecked: &gymnasium_envs::DeviceStep,
) {
    assert_eq!(
        read_f32(checked.reward_buffer()),
        read_f32(unchecked.reward_buffer())
    );
    assert_eq!(
        read_u32(checked.terminated_buffer()),
        read_u32(unchecked.terminated_buffer())
    );
    assert_eq!(
        read_u32(checked.truncated_buffer()),
        read_u32(unchecked.truncated_buffer())
    );
    assert_eq!(
        read_u32(checked.first_buffer()),
        read_u32(unchecked.first_buffer())
    );
    assert_eq!(
        read_f32(checked.observation_buffer()),
        read_f32(unchecked.observation_buffer())
    );
}

#[test]
fn resident_unchecked_valid_steps_match_checked_for_all_families() {
    let n = 2;

    let mut checked = WgpuResidentCartPole::new(n, 71);
    let mut unchecked = WgpuResidentCartPole::new(n, 71);
    checked.reset_device();
    unchecked.reset_device();
    let checked_step = checked
        .step_device(u32_action(&[1, 0], vec![n]))
        .expect("checked CartPole step");
    // SAFETY: the action is a default-device, contiguous `[N]` u32 lease containing only 0/1.
    let unchecked_step = unsafe {
        unchecked
            .step_device_unchecked(u32_action(&[1, 0], vec![n]))
            .expect("unchecked CartPole step")
    };
    assert_steps_match(&checked_step, &unchecked_step);

    let mut checked = WgpuResidentFlappy::new(n, 72);
    let mut unchecked = WgpuResidentFlappy::new(n, 72);
    checked.reset_env();
    unchecked.reset_env();
    let checked_step = checked
        .step_device(u32_action(&[1, 0], vec![n]))
        .expect("checked Flappy step");
    // SAFETY: the action is a default-device, contiguous `[N]` u32 lease containing only 0/1.
    let unchecked_step = unsafe {
        unchecked
            .step_device_unchecked(u32_action(&[1, 0], vec![n]))
            .expect("unchecked Flappy step")
    };
    assert_steps_match(&checked_step, &unchecked_step);

    let mut checked = WgpuResidentPendulum::new(n, 73);
    let mut unchecked = WgpuResidentPendulum::new(n, 73);
    checked.reset_device();
    unchecked.reset_device();
    let checked_step = checked
        .step_device(f32_action(&[0.5, -0.5], vec![n, 1]))
        .expect("checked Pendulum step");
    // SAFETY: the action is a default-device, contiguous `[N, 1]` f32 lease in [-2, 2].
    let unchecked_step = unsafe {
        unchecked
            .step_device_unchecked(f32_action(&[0.5, -0.5], vec![n, 1]))
            .expect("unchecked Pendulum step")
    };
    assert_steps_match(&checked_step, &unchecked_step);

    let mut checked = WgpuResidentMountainCarContinuous::new(n, 74);
    let mut unchecked = WgpuResidentMountainCarContinuous::new(n, 74);
    checked.reset_device();
    unchecked.reset_device();
    let checked_step = checked
        .step_device(f32_action(&[0.5, -0.5], vec![n, 1]))
        .expect("checked MountainCarContinuous step");
    // SAFETY: the action is a default-device, contiguous `[N, 1]` f32 lease in [-1, 1].
    let unchecked_step = unsafe {
        unchecked
            .step_device_unchecked(f32_action(&[0.5, -0.5], vec![n, 1]))
            .expect("unchecked MountainCarContinuous step")
    };
    assert_steps_match(&checked_step, &unchecked_step);

    let mut checked = WgpuResidentPointMass::new(n, 75);
    let mut unchecked = WgpuResidentPointMass::new(n, 75);
    checked.reset_device();
    unchecked.reset_device();
    let checked_step = checked
        .step_device(f32_action(&[0.5, -1.5, -0.5, 1.5], vec![n, 2]))
        .expect("checked PointMass step");
    // SAFETY: the action is a default-device, contiguous `[N, 2]` f32 lease in the per-dim
    // intervals [-1, 1] × [-2, 2].
    let unchecked_step = unsafe {
        unchecked
            .step_device_unchecked(f32_action(&[0.5, -1.5, -0.5, 1.5], vec![n, 2]))
            .expect("unchecked PointMass step")
    };
    assert_steps_match(&checked_step, &unchecked_step);
}

#[test]
fn checked_validation_overwrites_reusable_flags_after_repeated_invalid_calls() {
    let n = 2;
    let mut cart_pole = WgpuResidentCartPole::new(n, 81);
    cart_pole.reset_device();
    let before = read_f32(cart_pole.obs_packed_buffer());
    for _ in 0..2 {
        let error = cart_pole
            .step_device(u32_action(&[0, 2], vec![n]))
            .expect_err("invalid CartPole action");
        assert!(error.to_string().contains("outside [0, 2)"));
        assert_eq!(cart_pole.disposition(), MutationDisposition::Unchanged);
        assert_eq!(read_f32(cart_pole.obs_packed_buffer()), before);
    }
    cart_pole
        .step_device(u32_action(&[0, 1], vec![n]))
        .expect("valid action must clear prior invalid flags");

    let mut flappy = WgpuResidentFlappy::new(n, 83);
    flappy.reset_env();
    let before = read_f32(flappy.render_packed_buffer());
    for _ in 0..2 {
        let error = flappy
            .step_device(u32_action(&[0, 2], vec![n]))
            .expect_err("invalid Flappy action");
        assert!(error.to_string().contains("outside [0, 2)"));
        assert_eq!(flappy.disposition(), MutationDisposition::Unchanged);
        assert_eq!(read_f32(flappy.render_packed_buffer()), before);
    }
    flappy
        .step_device(u32_action(&[0, 1], vec![n]))
        .expect("valid action must clear prior invalid flags");

    let mut pendulum = WgpuResidentPendulum::new(n, 84);
    pendulum.reset_device();
    let before = read_f32(pendulum.obs_packed_buffer());
    for _ in 0..2 {
        let error = pendulum
            .step_device(f32_action(&[0.0, 2.5], vec![n, 1]))
            .expect_err("invalid Pendulum action");
        assert!(error.to_string().contains("is not finite or is outside"));
        assert_eq!(pendulum.disposition(), MutationDisposition::Unchanged);
        assert_eq!(read_f32(pendulum.obs_packed_buffer()), before);
    }
    pendulum
        .step_device(f32_action(&[0.0, 1.0], vec![n, 1]))
        .expect("valid action must clear prior invalid flags");

    let mut mountain_car = WgpuResidentMountainCarContinuous::new(n, 85);
    mountain_car.reset_device();
    let before = read_f32(mountain_car.obs_packed_buffer());
    for _ in 0..2 {
        let error = mountain_car
            .step_device(f32_action(&[0.0, 1.5], vec![n, 1]))
            .expect_err("invalid MountainCarContinuous action");
        assert!(error.to_string().contains("is not finite or is outside"));
        assert_eq!(mountain_car.disposition(), MutationDisposition::Unchanged);
        assert_eq!(read_f32(mountain_car.obs_packed_buffer()), before);
    }
    mountain_car
        .step_device(f32_action(&[0.0, 0.5], vec![n, 1]))
        .expect("valid action must clear prior invalid flags");

    let mut point_mass = WgpuResidentPointMass::new(n, 82);
    point_mass.reset_device();
    let before = read_f32(point_mass.obs_packed_buffer());
    for _ in 0..2 {
        let error = point_mass
            .step_device(f32_action(&[0.0, 2.5, 0.0, 2.5], vec![n, 2]))
            .expect_err("invalid PointMass action");
        assert!(error.to_string().contains("is not finite or is outside"));
        assert_eq!(point_mass.disposition(), MutationDisposition::Unchanged);
        assert_eq!(read_f32(point_mass.obs_packed_buffer()), before);
    }
    point_mass
        .step_device(f32_action(&[0.0, 1.5, 0.0, 1.5], vec![n, 2]))
        .expect("valid action must clear prior invalid flags");
}

#[test]
#[allow(deprecated)]
fn host_cartpole_aliases_compile_with_distinct_device_resident_name() {
    let cfg = CartPoleConfig::default();
    let _new_name = WgpuHostCartPoleVectorEnv::new(cfg.clone(), 1, VectorAutoResetMode::Disabled)
        .expect("host-state WGPU alias construction");
    let _old_name = WgpuCartPoleVectorEnv::new(cfg, 1, VectorAutoResetMode::Disabled)
        .expect("deprecated host-state alias construction");
}

#[test]
fn container_wgpu_runtime_is_operational_or_fails_closed() {
    match WgpuResidentPointMass::try_new(1, 97) {
        Ok(mut env) => match env.try_reset_device() {
            Ok(()) => {
                println!("container WGPU provider acquired and executed a resident reset");
            }
            Err(
                error @ GymnasiumError::EnvironmentOperationError {
                    disposition:
                        MutationDisposition::ProviderUnknown | MutationDisposition::Poisoned,
                    ..
                },
            ) => {
                println!("container WGPU provider failed closed during resident reset: {error}");
            }
            Err(error) => {
                panic!("container WGPU reset returned an unexpected error: {error}")
            }
        },
        Err(GymnasiumError::DependencyError(message)) => {
            assert!(
                message.contains("CubeCL provider"),
                "unexpected dependency failure: {message}"
            );
            println!("container WGPU provider unavailable through typed boundary: {message}");
        }
        Err(error) => panic!("container WGPU acquisition returned an unexpected error: {error}"),
    }
}
