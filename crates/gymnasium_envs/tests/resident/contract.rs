//! Contract witnesses for checked versus genuinely resident action doors.

use super::Rt;
use cubecl::prelude::*;
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::{CubeClBuffer, DeviceDType, GymnasiumResult, MutationDisposition};
use gymnasium_envs::{
    DeviceStep, ResidentAcrobot, ResidentCartPole, ResidentContinuousEnv, ResidentFlappy,
    ResidentMountainCar, ResidentMountainCarContinuous, ResidentPendulum, ResidentPixelEnv,
    ResidentPointMass,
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

fn u32_action(values: &[u32], shape: Vec<usize>) -> Lease {
    let client = Rt::client(&Dev::default());
    // SAFETY: the handle is allocated by the default client and the shape matches its bytes.
    unsafe {
        Lease::try_from_handle(
            client.create_from_slice(u32::as_bytes(values)),
            shape,
            DeviceDType::U32,
            Dev::default(),
        )
    }
    .expect("typed u32 action lease")
}

fn f32_action(values: &[f32], shape: Vec<usize>) -> Lease {
    let client = Rt::client(&Dev::default());
    // SAFETY: the handle is allocated by the default client and the shape matches its bytes.
    unsafe {
        Lease::try_from_handle(
            client.create_from_slice(f32::as_bytes(values)),
            shape,
            DeviceDType::F32,
            Dev::default(),
        )
    }
    .expect("typed f32 action lease")
}

fn read_f32(lease: GymnasiumResult<Lease>) -> Vec<f32> {
    let client = Rt::client(&Dev::default());
    f32::from_bytes(
        &client.read_one_unchecked(lease.expect("typed resident f32 lease").into_handle()),
    )
    .to_vec()
}

fn read_u32(lease: GymnasiumResult<Lease>) -> Vec<u32> {
    let client = Rt::client(&Dev::default());
    u32::from_bytes(
        &client.read_one_unchecked(lease.expect("typed resident u32 lease").into_handle()),
    )
    .to_vec()
}

fn assert_steps_match(checked: &DeviceStep<Rt>, unchecked: &DeviceStep<Rt>) {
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
    use gymnasium_envs::ResidentDiscreteEnv;

    let n = 2;

    let mut checked = CartPole::new(n, 71);
    let mut unchecked = CartPole::new(n, 71);
    checked.reset_device();
    unchecked.reset_device();
    let checked_step = <CartPole as ResidentDiscreteEnv<Rt>>::step_device(
        &mut checked,
        u32_action(&[1, 0], vec![n]),
    )
    .expect("checked CartPole step");
    // SAFETY: the action is a default-device, contiguous `[N]` u32 lease containing only 0/1.
    let unchecked_step = unsafe {
        unchecked
            .step_device_unchecked(u32_action(&[1, 0], vec![n]))
            .expect("unchecked CartPole step")
    };
    assert_steps_match(&checked_step, &unchecked_step);

    let mut checked = DiscreteMountainCar::new(n, 76);
    let mut unchecked = DiscreteMountainCar::new(n, 76);
    checked
        .try_reset_device()
        .expect("device reset must succeed");
    unchecked
        .try_reset_device()
        .expect("device reset must succeed");
    let checked_step = <DiscreteMountainCar as ResidentDiscreteEnv<Rt>>::step_device(
        &mut checked,
        u32_action(&[2, 0], vec![n]),
    )
    .expect("device step must succeed");
    // SAFETY: default-device contiguous [N] u32 values in [0, 3).
    let unchecked_step = unsafe {
        unchecked
            .step_device_unchecked(u32_action(&[2, 0], vec![n]))
            .expect("step device unchecked result must succeed")
    };
    assert_steps_match(&checked_step, &unchecked_step);

    let mut checked = Acrobot::new(n, 77);
    let mut unchecked = Acrobot::new(n, 77);
    checked
        .try_reset_device()
        .expect("device reset must succeed");
    unchecked
        .try_reset_device()
        .expect("device reset must succeed");
    let checked_step = <Acrobot as ResidentDiscreteEnv<Rt>>::step_device(
        &mut checked,
        u32_action(&[2, 0], vec![n]),
    )
    .expect("device step must succeed");
    // SAFETY: default-device contiguous [N] u32 values in [0, 3).
    let unchecked_step = unsafe {
        unchecked
            .step_device_unchecked(u32_action(&[2, 0], vec![n]))
            .expect("step device unchecked result must succeed")
    };
    assert_steps_match(&checked_step, &unchecked_step);

    let mut checked = Flappy::new(n, 72);
    let mut unchecked = Flappy::new(n, 72);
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

    let mut checked = Pendulum::new(n, 73);
    let mut unchecked = Pendulum::new(n, 73);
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

    let mut checked = MountainCar::new(n, 74);
    let mut unchecked = MountainCar::new(n, 74);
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

    let mut checked = PointMass::new(n, 75);
    let mut unchecked = PointMass::new(n, 75);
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
    let mut cart_pole = CartPole::new(n, 81);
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

    let mut flappy = Flappy::new(n, 83);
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

    let mut pendulum = Pendulum::new(n, 84);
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

    let mut mountain_car = MountainCar::new(n, 85);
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

    let mut point_mass = PointMass::new(n, 82);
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
