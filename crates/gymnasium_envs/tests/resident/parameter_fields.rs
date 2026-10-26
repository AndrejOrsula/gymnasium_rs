//! Every resident parameter row is exercised against its owning field layout.
//!
//! Defaults alone cannot distinguish a device read from a baked literal. Dynamic fields use
//! independent reset or physics probes; static fields are proven by the resident constructor's
//! default-only gate. These tests run on every enabled CubeCL runtime.

use super::Rt;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::{CubeClBuffer, DeviceDType, EnvParams, GymnasiumResult};
use gymnasium_envs::classic_control::acrobot_params::{ACROBOT_PARAM_COUNT, AcrobotParams};
use gymnasium_envs::classic_control::mountain_car_continuous_params::{
    IDX_GOAL_POSITION as MCC_IDX_GOAL_POSITION, IDX_GOAL_VELOCITY as MCC_IDX_GOAL_VELOCITY,
    IDX_GRAVITY as MCC_IDX_GRAVITY, IDX_MAX_ACTION as MCC_IDX_MAX_ACTION,
    IDX_MAX_POSITION as MCC_IDX_MAX_POSITION, IDX_MAX_SPEED as MCC_IDX_MAX_SPEED,
    IDX_MIN_ACTION as MCC_IDX_MIN_ACTION, IDX_MIN_POSITION as MCC_IDX_MIN_POSITION,
    IDX_POWER as MCC_IDX_POWER, IDX_RESET_HIGH as MCC_IDX_RESET_HIGH,
    IDX_RESET_LOW as MCC_IDX_RESET_LOW, MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT,
    MountainCarContinuousParams,
};
use gymnasium_envs::classic_control::mountain_car_params::{
    MOUNTAIN_CAR_PARAM_COUNT, MountainCarParams,
};
use gymnasium_envs::classic_control::pendulum_params::{
    IDX_DT as PENDULUM_IDX_DT, IDX_GRAVITY as PENDULUM_IDX_GRAVITY,
    IDX_LENGTH as PENDULUM_IDX_LENGTH, IDX_MASS as PENDULUM_IDX_MASS,
    IDX_MAX_SPEED as PENDULUM_IDX_MAX_SPEED, IDX_MAX_TORQUE as PENDULUM_IDX_MAX_TORQUE,
    IDX_RESET_THETA_BOUND as PENDULUM_IDX_RESET_THETA_BOUND,
    IDX_RESET_THETADOT_BOUND as PENDULUM_IDX_RESET_THETADOT_BOUND, PENDULUM_PARAM_COUNT,
    PendulumParams,
};
use gymnasium_envs::classic_control::point_mass_params::{
    IDX_ACTION_COST as POINT_MASS_IDX_ACTION_COST,
    IDX_ACTION_HIGH_X as POINT_MASS_IDX_ACTION_HIGH_X,
    IDX_ACTION_HIGH_Y as POINT_MASS_IDX_ACTION_HIGH_Y,
    IDX_ACTION_LOW_X as POINT_MASS_IDX_ACTION_LOW_X,
    IDX_ACTION_LOW_Y as POINT_MASS_IDX_ACTION_LOW_Y, IDX_ARENA_BOUND as POINT_MASS_IDX_ARENA_BOUND,
    IDX_DRAG as POINT_MASS_IDX_DRAG, IDX_DT as POINT_MASS_IDX_DT,
    IDX_MAX_SPEED as POINT_MASS_IDX_MAX_SPEED,
    IDX_RESET_RADIUS_HIGH as POINT_MASS_IDX_RESET_RADIUS_HIGH,
    IDX_RESET_RADIUS_LOW as POINT_MASS_IDX_RESET_RADIUS_LOW, POINT_MASS_PARAM_COUNT,
    PointMassParams,
};
use gymnasium_envs::{
    ResidentAcrobot, ResidentContinuousEnv, ResidentMountainCar, ResidentMountainCarContinuous,
    ResidentPendulum, ResidentPointMass,
};

type Dev = <Rt as Runtime>::Device;
type Lease = CubeClBuffer<Rt>;
type Pendulum = ResidentPendulum<Rt>;
type MountainCar = ResidentMountainCarContinuous<Rt>;
type PointMass = ResidentPointMass<Rt>;

fn client() -> Client {
    Rt::client(&Dev::default())
}

fn read_f32(handle: Handle) -> Vec<f32> {
    f32::from_bytes(&client().read_one_unchecked(handle)).to_vec()
}

fn read_u32(handle: Handle) -> Vec<u32> {
    u32::from_bytes(&client().read_one_unchecked(handle)).to_vec()
}

fn action(n: usize, act_dim: usize, value: f32) -> Lease {
    // SAFETY: the handle comes from the default client and has the declared contiguous shape.
    unsafe {
        Lease::try_from_handle(
            client().create_from_slice(f32::as_bytes(&vec![value; n * act_dim])),
            vec![n, act_dim],
            DeviceDType::F32,
            Dev::default(),
        )
    }
    .expect("typed resident action")
}

fn assert_static_rejected<T>(label: &str, result: GymnasiumResult<T>) {
    let error = match result {
        Ok(_) => panic!("{label}: a changed static field must be rejected"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.to_ascii_lowercase().contains("static"),
        "{label}: expected static-field error, got {error}"
    );
}

#[test]
fn new_discrete_static_fields_are_rejected_at_construction() {
    let mountain_car = MountainCarParams {
        max_speed: 0.08,
        ..Default::default()
    };
    assert_static_rejected(
        "MountainCar max_speed",
        ResidentMountainCar::<Rt>::try_new_with_params_on(1, 1, mountain_car, Dev::default()),
    );
    let acrobot = AcrobotParams {
        dt: 0.3,
        ..Default::default()
    };
    assert_static_rejected(
        "Acrobot dt",
        ResidentAcrobot::<Rt>::try_new_with_params_on(1, 1, acrobot, Dev::default()),
    );
}

fn assert_f32_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 2.0e-4 + 2.0e-4 * expected.abs();
        assert!(
            (actual - expected).abs() <= tolerance,
            "{label}: value {index}: actual {actual}, expected {expected}, tolerance {tolerance}"
        );
    }
}

fn clamp(value: f32, low: f32, high: f32) -> f32 {
    value.max(low).min(high)
}

#[test]
fn owner_index_tables_cover_all_five_state_resident_rows() {
    let mountain_car = MountainCarParams::schema();
    assert_eq!(mountain_car.fields().len(), MOUNTAIN_CAR_PARAM_COUNT);
    for (index, name) in [
        "force",
        "gravity",
        "goal_position",
        "goal_velocity",
        "reset_low",
        "reset_high",
        "min_position",
        "max_position",
        "max_speed",
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(mountain_car.fields()[index].name, name);
    }
    let acrobot = AcrobotParams::schema();
    assert_eq!(acrobot.fields().len(), ACROBOT_PARAM_COUNT);
    for (index, name) in [
        "link_length_1",
        "link_mass_1",
        "link_mass_2",
        "link_com_pos_1",
        "link_com_pos_2",
        "link_moi",
        "gravity",
        "reset_bound",
        "dt",
        "max_vel_1",
        "max_vel_2",
        "torque_magnitude",
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(acrobot.fields()[index].name, name);
    }
    let pendulum = PendulumParams::schema();
    assert_eq!(pendulum.fields().len(), PENDULUM_PARAM_COUNT);
    for (index, name) in [
        "gravity",
        "mass",
        "length",
        "reset_theta_bound",
        "reset_thetadot_bound",
        "dt",
        "max_speed",
        "max_torque",
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(pendulum.fields()[index].name, name);
    }

    let point_mass = PointMassParams::schema();
    assert_eq!(point_mass.fields().len(), POINT_MASS_PARAM_COUNT);
    for (index, name) in [
        "drag",
        "action_cost",
        "reset_radius_low",
        "reset_radius_high",
        "arena_bound",
        "max_speed",
        "dt",
        "action_low_x",
        "action_low_y",
        "action_high_x",
        "action_high_y",
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(point_mass.fields()[index].name, name);
    }

    let mountain_car = MountainCarContinuousParams::schema();
    assert_eq!(
        mountain_car.fields().len(),
        MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT
    );
    for (index, name) in [
        "power",
        "gravity",
        "goal_position",
        "goal_velocity",
        "reset_low",
        "reset_high",
        "min_position",
        "max_position",
        "max_speed",
        "min_action",
        "max_action",
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(mountain_car.fields()[index].name, name);
    }
}

#[test]
fn exported_indices_select_each_f32_transport_field() {
    let pendulum = PendulumParams {
        gravity: 11.25,
        mass: 1.25,
        length: 1.75,
        reset_theta_bound: 0.7,
        reset_thetadot_bound: 0.8,
        dt: 0.06,
        max_speed: 7.0,
        max_torque: 1.5,
    };
    let pendulum_values = pendulum.to_f32_values();
    for (index, expected) in [
        (PENDULUM_IDX_GRAVITY, pendulum.gravity as f32),
        (PENDULUM_IDX_MASS, pendulum.mass as f32),
        (PENDULUM_IDX_LENGTH, pendulum.length as f32),
        (
            PENDULUM_IDX_RESET_THETA_BOUND,
            pendulum.reset_theta_bound as f32,
        ),
        (
            PENDULUM_IDX_RESET_THETADOT_BOUND,
            pendulum.reset_thetadot_bound as f32,
        ),
        (PENDULUM_IDX_DT, pendulum.dt as f32),
        (PENDULUM_IDX_MAX_SPEED, pendulum.max_speed as f32),
        (PENDULUM_IDX_MAX_TORQUE, pendulum.max_torque as f32),
    ] {
        assert_eq!(pendulum_values[index], expected, "Pendulum index {index}");
    }

    let point_mass = PointMassParams {
        drag: 0.2,
        action_cost: 0.12,
        reset_radius_low: 0.8,
        reset_radius_high: 2.2,
        arena_bound: 4.0,
        max_speed: 6.0,
        dt: 0.07,
        action_low_x: -0.8,
        action_low_y: -1.8,
        action_high_x: 0.8,
        action_high_y: 1.8,
    };
    let point_mass_values = point_mass.to_f32_values();
    for (index, expected) in [
        (POINT_MASS_IDX_DRAG, point_mass.drag as f32),
        (POINT_MASS_IDX_ACTION_COST, point_mass.action_cost as f32),
        (
            POINT_MASS_IDX_RESET_RADIUS_LOW,
            point_mass.reset_radius_low as f32,
        ),
        (
            POINT_MASS_IDX_RESET_RADIUS_HIGH,
            point_mass.reset_radius_high as f32,
        ),
        (POINT_MASS_IDX_ARENA_BOUND, point_mass.arena_bound as f32),
        (POINT_MASS_IDX_MAX_SPEED, point_mass.max_speed as f32),
        (POINT_MASS_IDX_DT, point_mass.dt as f32),
        (POINT_MASS_IDX_ACTION_LOW_X, point_mass.action_low_x as f32),
        (POINT_MASS_IDX_ACTION_LOW_Y, point_mass.action_low_y as f32),
        (
            POINT_MASS_IDX_ACTION_HIGH_X,
            point_mass.action_high_x as f32,
        ),
        (
            POINT_MASS_IDX_ACTION_HIGH_Y,
            point_mass.action_high_y as f32,
        ),
    ] {
        assert_eq!(
            point_mass_values[index], expected,
            "PointMass index {index}"
        );
    }

    let mountain_car = MountainCarContinuousParams {
        power: 0.002,
        gravity: 0.003,
        goal_position: 0.4,
        goal_velocity: 0.02,
        reset_low: -0.55,
        reset_high: -0.35,
        min_position: -1.2,
        max_position: 0.6,
        max_speed: 0.07,
        min_action: -1.0,
        max_action: 1.0,
    };
    let mountain_car_values = mountain_car.to_f32_values();
    for (index, expected) in [
        (MCC_IDX_POWER, mountain_car.power as f32),
        (MCC_IDX_GRAVITY, mountain_car.gravity as f32),
        (MCC_IDX_GOAL_POSITION, mountain_car.goal_position as f32),
        (MCC_IDX_GOAL_VELOCITY, mountain_car.goal_velocity as f32),
        (MCC_IDX_RESET_LOW, mountain_car.reset_low as f32),
        (MCC_IDX_RESET_HIGH, mountain_car.reset_high as f32),
        (MCC_IDX_MIN_POSITION, mountain_car.min_position as f32),
        (MCC_IDX_MAX_POSITION, mountain_car.max_position as f32),
        (MCC_IDX_MAX_SPEED, mountain_car.max_speed as f32),
        (MCC_IDX_MIN_ACTION, mountain_car.min_action as f32),
        (MCC_IDX_MAX_ACTION, mountain_car.max_action as f32),
    ] {
        assert_eq!(
            mountain_car_values[index], expected,
            "MountainCarContinuous index {index}"
        );
    }
}

fn pendulum_reset(params: PendulumParams) -> Vec<f32> {
    let n = 8;
    let mut env = Pendulum::try_new_with_params_on(n, 1001, params, Dev::default())
        .expect("resident Pendulum");
    env.step_device(action(n, Pendulum::ACT_DIM, 0.0))
        .expect("Pendulum reset step");
    read_f32(
        env.obs_packed_buffer()
            .expect("Pendulum observation")
            .into_handle(),
    )
}

fn pendulum_reset_and_live(params: PendulumParams, action_value: f32) -> (Vec<f32>, Vec<f32>) {
    let n = 8;
    let mut env = Pendulum::try_new_with_params_on(n, 1002, params, Dev::default())
        .expect("resident Pendulum");
    env.step_device(action(n, Pendulum::ACT_DIM, 0.0))
        .expect("Pendulum reset step");
    let reset = read_f32(
        env.obs_packed_buffer()
            .expect("Pendulum reset observation")
            .into_handle(),
    );
    env.step_device(action(n, Pendulum::ACT_DIM, action_value))
        .expect("Pendulum live step");
    let live = read_f32(
        env.obs_packed_buffer()
            .expect("Pendulum observation")
            .into_handle(),
    );
    (reset, live)
}

fn pendulum_expected_live(initial: &[f32], params: PendulumParams, action_value: f32) -> Vec<f32> {
    let values = params.to_f32_values();
    let gravity = values[PENDULUM_IDX_GRAVITY];
    let mass = values[PENDULUM_IDX_MASS];
    let length = values[PENDULUM_IDX_LENGTH];
    let dt = values[PENDULUM_IDX_DT];
    let max_speed = values[PENDULUM_IDX_MAX_SPEED];
    let max_torque = values[PENDULUM_IDX_MAX_TORQUE];
    let mut expected = Vec::with_capacity(initial.len());
    for obs in initial.as_chunks::<3>().0 {
        let theta = obs[1].atan2(obs[0]);
        let theta_dot = obs[2];
        let torque = clamp(action_value, -max_torque, max_torque);
        let newthdot0 = theta_dot
            + (3.0_f32 * gravity / (2.0_f32 * length) * theta.sin()
                + 3.0_f32 / (mass * length * length) * torque)
                * dt;
        let newthdot = clamp(newthdot0, -max_speed, max_speed);
        let pi = std::f32::consts::PI;
        let two_pi = std::f32::consts::TAU;
        let nth0 = theta + newthdot * dt;
        let nth1 = if nth0 > pi { nth0 - two_pi } else { nth0 };
        let nth = if nth1 < -pi { nth1 + two_pi } else { nth1 };
        expected.extend([nth.cos(), nth.sin(), newthdot]);
    }
    expected
}

#[test]
fn pendulum_dynamic_fields_reach_the_kernel_independently() {
    let defaults = PendulumParams::defaults();

    let gravity_base = PendulumParams {
        reset_theta_bound: 0.5,
        reset_thetadot_bound: 0.0,
        ..defaults
    };
    let gravity_changed = PendulumParams {
        gravity: 20.0,
        ..gravity_base
    };
    let (gravity_reset, gravity_live) = pendulum_reset_and_live(gravity_base, 0.0);
    let (changed_gravity_reset, changed_gravity_live) =
        pendulum_reset_and_live(gravity_changed, 0.0);
    assert_f32_close(
        &gravity_reset,
        &changed_gravity_reset,
        "Pendulum gravity reset parity",
    );
    assert_f32_close(
        &gravity_live,
        &pendulum_expected_live(&gravity_reset, gravity_base, 0.0),
        "Pendulum gravity baseline oracle",
    );
    assert_f32_close(
        &changed_gravity_live,
        &pendulum_expected_live(&changed_gravity_reset, gravity_changed, 0.0),
        "Pendulum gravity changed oracle",
    );

    let force_base = PendulumParams {
        gravity: 0.0,
        reset_theta_bound: 0.0,
        reset_thetadot_bound: 0.0,
        ..defaults
    };
    for (label, changed) in [
        (
            "mass",
            PendulumParams {
                mass: 2.0,
                ..force_base
            },
        ),
        (
            "length",
            PendulumParams {
                length: 2.0,
                ..force_base
            },
        ),
    ] {
        let (base_reset, base_live) = pendulum_reset_and_live(force_base, 1.0);
        let (changed_reset, changed_live) = pendulum_reset_and_live(changed, 1.0);
        assert_f32_close(
            &base_reset,
            &changed_reset,
            &format!("Pendulum {label} reset"),
        );
        assert_f32_close(
            &base_live,
            &pendulum_expected_live(&base_reset, force_base, 1.0),
            &format!("Pendulum {label} baseline oracle"),
        );
        assert_f32_close(
            &changed_live,
            &pendulum_expected_live(&changed_reset, changed, 1.0),
            &format!("Pendulum {label} changed oracle"),
        );
    }

    let default_reset = pendulum_reset(defaults);
    let theta_pinned = pendulum_reset(PendulumParams {
        reset_theta_bound: 0.0,
        ..defaults
    });
    for lane in 0..8 {
        assert!(
            (theta_pinned[lane * 3] - 1.0).abs() < 1.0e-5,
            "lane {lane}: pinned theta is {}, expected 1",
            theta_pinned[lane * 3]
        );
        assert!(
            theta_pinned[lane * 3 + 1].abs() < 1.0e-5,
            "lane {lane}: pinned sine component is {}, expected 0",
            theta_pinned[lane * 3 + 1]
        );
    }
    assert!(
        default_reset
            .as_chunks::<3>()
            .0
            .iter()
            .any(|obs| (obs[0] - 1.0).abs() > 1.0e-5 || obs[1].abs() > 1.0e-5),
        "reset_theta_bound must affect the reset angle"
    );

    let thetadot_pinned = pendulum_reset(PendulumParams {
        reset_thetadot_bound: 0.0,
        ..defaults
    });
    for lane in 0..8 {
        assert!(
            thetadot_pinned[lane * 3 + 2].abs() < 1.0e-5,
            "lane {lane}: pinned angular velocity is {}, expected 0",
            thetadot_pinned[lane * 3 + 2]
        );
    }
    assert!(
        default_reset
            .as_chunks::<3>()
            .0
            .iter()
            .any(|obs| obs[2].abs() > 1.0e-5),
        "reset_thetadot_bound must affect the reset velocity"
    );
}

#[test]
fn pendulum_static_fields_are_default_only() {
    let cases = [
        (
            "dt",
            PendulumParams {
                dt: 0.1,
                ..PendulumParams::defaults()
            },
        ),
        (
            "max_speed",
            PendulumParams {
                max_speed: 4.0,
                ..PendulumParams::defaults()
            },
        ),
        (
            "max_torque",
            PendulumParams {
                max_torque: 1.0,
                ..PendulumParams::defaults()
            },
        ),
    ];
    for (label, changed) in cases {
        assert_static_rejected(
            label,
            Pendulum::try_new_with_params_on(1, 1003, changed, Dev::default()),
        );
    }

    let mut env = Pendulum::try_new_on(1, 1004, Dev::default()).expect("default resident Pendulum");
    for (label, changed) in cases {
        assert_static_rejected(label, env.set_params(changed));
    }
}

fn point_mass_reset(params: PointMassParams) -> Vec<f32> {
    let n = 8;
    let mut env = PointMass::try_new_with_params_on(n, 2001, params, Dev::default())
        .expect("resident PointMass");
    env.step_device(action(n, PointMass::ACT_DIM, 0.0))
        .expect("PointMass reset step");
    read_f32(
        env.obs_packed_buffer()
            .expect("PointMass observation")
            .into_handle(),
    )
}

fn point_mass_reset_and_live(
    params: PointMassParams,
    action_value: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = 8;
    let mut env = PointMass::try_new_with_params_on(n, 2002, params, Dev::default())
        .expect("resident PointMass");
    env.step_device(action(n, PointMass::ACT_DIM, 0.0))
        .expect("PointMass reset step");
    let reset = read_f32(
        env.obs_packed_buffer()
            .expect("PointMass reset observation")
            .into_handle(),
    );
    env.step_device(action(n, PointMass::ACT_DIM, action_value))
        .expect("PointMass first live step");
    let first = read_f32(
        env.obs_packed_buffer()
            .expect("PointMass first live observation")
            .into_handle(),
    );
    env.step_device(action(n, PointMass::ACT_DIM, action_value))
        .expect("PointMass second live step");
    let second = read_f32(
        env.obs_packed_buffer()
            .expect("PointMass second live observation")
            .into_handle(),
    );
    (reset, first, second)
}

fn point_mass_expected_step(state: &[f32], params: PointMassParams, action_value: f32) -> Vec<f32> {
    let values = params.to_f32_values();
    let drag = values[POINT_MASS_IDX_DRAG];
    let arena = values[POINT_MASS_IDX_ARENA_BOUND];
    let max_speed = values[POINT_MASS_IDX_MAX_SPEED];
    let dt = values[POINT_MASS_IDX_DT];
    let ax_low = values[POINT_MASS_IDX_ACTION_LOW_X];
    let ay_low = values[POINT_MASS_IDX_ACTION_LOW_Y];
    let ax_high = values[POINT_MASS_IDX_ACTION_HIGH_X];
    let ay_high = values[POINT_MASS_IDX_ACTION_HIGH_Y];
    let mut expected = Vec::with_capacity(state.len());
    for lane in state.as_chunks::<4>().0 {
        let x = lane[0];
        let y = lane[1];
        let vx = lane[2];
        let vy = lane[3];
        let fx = clamp(action_value, ax_low, ax_high);
        let fy = clamp(action_value, ay_low, ay_high);

        let nvx0 = vx + fx * dt - drag * vx * dt;
        let nvx1 = clamp(nvx0, -max_speed, max_speed);
        let nx0 = x + nvx1 * dt;
        let nx = clamp(nx0, -arena, arena);
        let vx_low_wall = if nvx1 < 0.0 { 0.0 } else { nvx1 };
        let vx_walled = if nx <= -arena { vx_low_wall } else { nvx1 };
        let vx_high_wall = if vx_walled > 0.0 { 0.0 } else { vx_walled };
        let nvx = if nx >= arena { vx_high_wall } else { vx_walled };

        let nvy0 = vy + fy * dt - drag * vy * dt;
        let nvy1 = clamp(nvy0, -max_speed, max_speed);
        let ny0 = y + nvy1 * dt;
        let ny = clamp(ny0, -arena, arena);
        let vy_low_wall = if nvy1 < 0.0 { 0.0 } else { nvy1 };
        let vy_walled = if ny <= -arena { vy_low_wall } else { nvy1 };
        let vy_high_wall = if vy_walled > 0.0 { 0.0 } else { vy_walled };
        let nvy = if ny >= arena { vy_high_wall } else { vy_walled };
        expected.extend([nx, ny, nvx, nvy]);
    }
    expected
}

fn radius(obs: &[f32], lane: usize) -> f32 {
    let x = obs[lane * 4];
    let y = obs[lane * 4 + 1];
    (x * x + y * y).sqrt()
}

#[test]
fn point_mass_dynamic_fields_reach_the_kernel_independently() {
    let defaults = PointMassParams::defaults();

    let changed = PointMassParams {
        drag: 5.0,
        ..defaults
    };
    let (default_reset, default_first, default_second) = point_mass_reset_and_live(defaults, 1.0);
    let (changed_reset, changed_first, changed_second) = point_mass_reset_and_live(changed, 1.0);
    assert_f32_close(
        &default_reset,
        &changed_reset,
        "PointMass drag reset parity",
    );
    assert_f32_close(
        &default_first,
        &point_mass_expected_step(&default_reset, defaults, 1.0),
        "PointMass drag baseline first oracle",
    );
    assert_f32_close(
        &default_second,
        &point_mass_expected_step(&default_first, defaults, 1.0),
        "PointMass drag baseline second oracle",
    );
    assert_f32_close(
        &changed_first,
        &point_mass_expected_step(&changed_reset, changed, 1.0),
        "PointMass drag changed first oracle",
    );
    assert_f32_close(
        &changed_second,
        &point_mass_expected_step(&changed_first, changed, 1.0),
        "PointMass drag changed second oracle",
    );

    let default_reset = point_mass_reset(defaults);
    let inner_pushed = point_mass_reset(PointMassParams {
        reset_radius_low: 2.4,
        ..defaults
    });
    for lane in 0..8 {
        let observed_radius = radius(&inner_pushed, lane);
        assert!(
            observed_radius >= 2.4 - 1.0e-5,
            "lane {lane}: inner radius {observed_radius} must be at least {}",
            2.4 - 1.0e-5
        );
    }
    assert!(
        (0..8).any(|lane| radius(&default_reset, lane) < 2.4 - 1.0e-5),
        "reset_radius_low must affect the reset ring"
    );

    let outer_pulled = point_mass_reset(PointMassParams {
        reset_radius_high: 1.6,
        ..defaults
    });
    for lane in 0..8 {
        let observed_radius = radius(&outer_pulled, lane);
        assert!(
            observed_radius < 1.6 + 1.0e-5,
            "lane {lane}: outer radius {observed_radius} must be below {}",
            1.6 + 1.0e-5
        );
    }
    assert!(
        (0..8).any(|lane| radius(&default_reset, lane) >= 1.6 + 1.0e-5),
        "reset_radius_high must affect the reset ring"
    );
}

#[test]
fn point_mass_static_fields_are_default_only() {
    let cases = [
        (
            "action_cost",
            PointMassParams {
                action_cost: 0.2,
                ..PointMassParams::defaults()
            },
        ),
        (
            "arena_bound",
            PointMassParams {
                arena_bound: 4.0,
                ..PointMassParams::defaults()
            },
        ),
        (
            "max_speed",
            PointMassParams {
                max_speed: 4.0,
                ..PointMassParams::defaults()
            },
        ),
        (
            "dt",
            PointMassParams {
                dt: 0.1,
                ..PointMassParams::defaults()
            },
        ),
        (
            "action_low_x",
            PointMassParams {
                action_low_x: -0.5,
                ..PointMassParams::defaults()
            },
        ),
        (
            "action_low_y",
            PointMassParams {
                action_low_y: -1.5,
                ..PointMassParams::defaults()
            },
        ),
        (
            "action_high_x",
            PointMassParams {
                action_high_x: 0.5,
                ..PointMassParams::defaults()
            },
        ),
        (
            "action_high_y",
            PointMassParams {
                action_high_y: 1.5,
                ..PointMassParams::defaults()
            },
        ),
    ];
    for (label, changed) in cases {
        assert_static_rejected(
            label,
            PointMass::try_new_with_params_on(1, 2003, changed, Dev::default()),
        );
    }

    let mut env =
        PointMass::try_new_on(1, 2004, Dev::default()).expect("default resident PointMass");
    for (label, changed) in cases {
        assert_static_rejected(label, env.set_params(changed));
    }
}

fn mountain_car_reset(params: MountainCarContinuousParams) -> Vec<f32> {
    let n = 8;
    let mut env = MountainCar::try_new_with_params_on(n, 3001, params, Dev::default())
        .expect("resident MountainCarContinuous");
    env.step_device(action(n, MountainCar::ACT_DIM, 0.0))
        .expect("MountainCarContinuous reset step");
    read_f32(
        env.obs_packed_buffer()
            .expect("MountainCarContinuous observation")
            .into_handle(),
    )
}

fn mountain_car_live(
    params: MountainCarContinuousParams,
    action_value: f32,
) -> (Vec<f32>, Vec<u32>) {
    let (_, live, terminated) = mountain_car_reset_and_live(params, action_value);
    (live, terminated)
}

fn mountain_car_reset_and_live(
    params: MountainCarContinuousParams,
    action_value: f32,
) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    let n = 8;
    let mut env = MountainCar::try_new_with_params_on(n, 3002, params, Dev::default())
        .expect("resident MountainCarContinuous");
    env.step_device(action(n, MountainCar::ACT_DIM, 0.0))
        .expect("MountainCarContinuous reset step");
    let reset = read_f32(
        env.obs_packed_buffer()
            .expect("MountainCarContinuous reset observation")
            .into_handle(),
    );
    let step = env
        .step_device(action(n, MountainCar::ACT_DIM, action_value))
        .expect("MountainCarContinuous live step");
    let live = read_f32(
        env.obs_packed_buffer()
            .expect("MountainCarContinuous observation")
            .into_handle(),
    );
    let terminated = read_u32(
        step.terminated_buffer()
            .expect("termination lease")
            .into_handle(),
    );
    (reset, live, terminated)
}

fn mountain_car_expected_step(
    state: &[f32],
    params: MountainCarContinuousParams,
    action_value: f32,
) -> Vec<f32> {
    let values = params.to_f32_values();
    let power = values[MCC_IDX_POWER];
    let gravity = values[MCC_IDX_GRAVITY];
    let min_position = values[MCC_IDX_MIN_POSITION];
    let max_position = values[MCC_IDX_MAX_POSITION];
    let max_speed = values[MCC_IDX_MAX_SPEED];
    let min_action = values[MCC_IDX_MIN_ACTION];
    let max_action = values[MCC_IDX_MAX_ACTION];
    let force = clamp(action_value, min_action, max_action);
    let mut expected = Vec::with_capacity(state.len());
    for lane in state.as_chunks::<2>().0 {
        let position = lane[0];
        let velocity = lane[1];
        let newvel0 = velocity + force * power - gravity * (3.0_f32 * position).cos();
        let newvel1 = clamp(newvel0, -max_speed, max_speed);
        let newpos0 = position + newvel1;
        let newpos1 = clamp(newpos0, min_position, max_position);
        let vel_if_wall = if newvel1 < 0.0 { 0.0 } else { newvel1 };
        let newvel = if newpos1 <= min_position {
            vel_if_wall
        } else {
            newvel1
        };
        expected.extend([newpos1, newvel]);
    }
    expected
}

#[test]
fn mountain_car_continuous_dynamic_fields_reach_the_kernel_independently() {
    let defaults = MountainCarContinuousParams::defaults();

    for (label, changed) in [
        (
            "power",
            MountainCarContinuousParams {
                power: 0.01,
                ..defaults
            },
        ),
        (
            "gravity",
            MountainCarContinuousParams {
                gravity: 0.01,
                ..defaults
            },
        ),
    ] {
        let (default_reset, default_live, _) = mountain_car_reset_and_live(defaults, 1.0);
        let (changed_reset, changed_live, _) = mountain_car_reset_and_live(changed, 1.0);
        assert_f32_close(
            &default_reset,
            &changed_reset,
            &format!("MountainCarContinuous {label} reset"),
        );
        assert_f32_close(
            &default_live,
            &mountain_car_expected_step(&default_reset, defaults, 1.0),
            &format!("MountainCarContinuous {label} baseline oracle"),
        );
        assert_f32_close(
            &changed_live,
            &mountain_car_expected_step(&changed_reset, changed, 1.0),
            &format!("MountainCarContinuous {label} changed oracle"),
        );
    }

    let default_reset = mountain_car_reset(defaults);
    let low_pushed = mountain_car_reset(MountainCarContinuousParams {
        reset_low: -0.45,
        ..defaults
    });
    for lane in 0..8 {
        assert!(low_pushed[lane * 2] >= -0.45 - 1.0e-5);
    }
    assert!(
        (0..8).any(|lane| default_reset[lane * 2] < -0.45 - 1.0e-5),
        "reset_low must affect the reset interval"
    );

    let high_pulled = mountain_car_reset(MountainCarContinuousParams {
        reset_high: -0.55,
        ..defaults
    });
    for lane in 0..8 {
        assert!(high_pulled[lane * 2] < -0.55 + 1.0e-5);
    }
    assert!(
        (0..8).any(|lane| default_reset[lane * 2] >= -0.55 + 1.0e-5),
        "reset_high must affect the reset interval"
    );

    let goal_position_base = MountainCarContinuousParams {
        goal_position: -1.1,
        goal_velocity: -0.07,
        ..defaults
    };
    let (_, position_open) = mountain_car_live(
        MountainCarContinuousParams {
            goal_position: 0.45,
            ..goal_position_base
        },
        -1.0,
    );
    let (_, position_closed) = mountain_car_live(goal_position_base, -1.0);
    assert!(position_open.iter().all(|flag| *flag == 0));
    assert!(position_closed.iter().all(|flag| *flag == 1));

    let velocity_base = MountainCarContinuousParams {
        goal_position: -1.1,
        ..defaults
    };
    let (_, velocity_open) = mountain_car_live(velocity_base, -1.0);
    let (_, velocity_closed) = mountain_car_live(
        MountainCarContinuousParams {
            goal_velocity: -0.07,
            ..velocity_base
        },
        -1.0,
    );
    assert!(velocity_open.iter().all(|flag| *flag == 0));
    assert!(velocity_closed.iter().all(|flag| *flag == 1));
}

#[test]
fn mountain_car_continuous_static_fields_are_default_only() {
    let cases = [
        (
            "min_position",
            MountainCarContinuousParams {
                min_position: -1.1,
                ..MountainCarContinuousParams::defaults()
            },
        ),
        (
            "max_position",
            MountainCarContinuousParams {
                max_position: 0.5,
                ..MountainCarContinuousParams::defaults()
            },
        ),
        (
            "max_speed",
            MountainCarContinuousParams {
                max_speed: 0.06,
                ..MountainCarContinuousParams::defaults()
            },
        ),
        (
            "min_action",
            MountainCarContinuousParams {
                min_action: -0.5,
                ..MountainCarContinuousParams::defaults()
            },
        ),
        (
            "max_action",
            MountainCarContinuousParams {
                max_action: 0.5,
                ..MountainCarContinuousParams::defaults()
            },
        ),
    ];
    for (label, changed) in cases {
        assert_static_rejected(
            label,
            MountainCar::try_new_with_params_on(1, 3003, changed, Dev::default()),
        );
    }

    let mut env = MountainCar::try_new_on(1, 3004, Dev::default())
        .expect("default resident MountainCarContinuous");
    for (label, changed) in cases {
        assert_static_rejected(label, env.set_params(changed));
    }
}

#[test]
fn typed_batch_updates_retarget_selected_lanes_in_all_three_families() {
    const N: usize = 4;

    let mut pendulum_baseline =
        Pendulum::try_new_on(N, 4001, Dev::default()).expect("baseline resident Pendulum");
    let mut pendulum = Pendulum::try_new_on(N, 4001, Dev::default()).expect("resident Pendulum");
    let mut pendulum_params = PendulumParams::defaults();
    pendulum_params.reset_theta_bound = 0.0;
    pendulum_params.reset_thetadot_bound = 0.0;
    pendulum
        .set_lanes_params(&[(1, pendulum_params), (3, pendulum_params)])
        .expect("batched Pendulum update");
    ResidentContinuousEnv::reset(&mut pendulum_baseline);
    ResidentContinuousEnv::reset(&mut pendulum);
    pendulum_baseline
        .step_device(action(N, Pendulum::ACT_DIM, 0.0))
        .expect("baseline Pendulum reset");
    pendulum
        .step_device(action(N, Pendulum::ACT_DIM, 0.0))
        .expect("batched Pendulum reset");
    let pendulum_obs = read_f32(
        pendulum
            .obs_packed_buffer()
            .expect("Pendulum observation")
            .into_handle(),
    );
    let pendulum_baseline_obs = read_f32(
        pendulum_baseline
            .obs_packed_buffer()
            .expect("baseline Pendulum observation")
            .into_handle(),
    );
    for lane in [0usize, 2] {
        assert_eq!(
            &pendulum_obs[lane * 3..lane * 3 + 3],
            &pendulum_baseline_obs[lane * 3..lane * 3 + 3],
            "unselected Pendulum lane {lane} changed"
        );
    }
    for lane in [1usize, 3] {
        assert!((pendulum_obs[lane * 3] - 1.0).abs() < 1.0e-5);
        assert!(pendulum_obs[lane * 3 + 1].abs() < 1.0e-5);
        assert!(pendulum_obs[lane * 3 + 2].abs() < 1.0e-5);
    }

    let mut point_mass_baseline =
        PointMass::try_new_on(N, 4002, Dev::default()).expect("baseline resident PointMass");
    let mut point_mass =
        PointMass::try_new_on(N, 4002, Dev::default()).expect("resident PointMass");
    let point_mass_params = PointMassParams {
        reset_radius_low: 2.0,
        reset_radius_high: 2.01,
        ..PointMassParams::defaults()
    };
    point_mass
        .set_lanes_params(&[(1, point_mass_params), (3, point_mass_params)])
        .expect("batched PointMass update");
    ResidentContinuousEnv::reset(&mut point_mass_baseline);
    ResidentContinuousEnv::reset(&mut point_mass);
    point_mass_baseline
        .step_device(action(N, PointMass::ACT_DIM, 0.0))
        .expect("baseline PointMass reset");
    point_mass
        .step_device(action(N, PointMass::ACT_DIM, 0.0))
        .expect("batched PointMass reset");
    let point_mass_obs = read_f32(
        point_mass
            .obs_packed_buffer()
            .expect("PointMass observation")
            .into_handle(),
    );
    let point_mass_baseline_obs = read_f32(
        point_mass_baseline
            .obs_packed_buffer()
            .expect("baseline PointMass observation")
            .into_handle(),
    );
    for lane in [0usize, 2] {
        assert_eq!(
            &point_mass_obs[lane * 4..lane * 4 + 4],
            &point_mass_baseline_obs[lane * 4..lane * 4 + 4],
            "unselected PointMass lane {lane} changed"
        );
    }
    for lane in [1usize, 3] {
        assert!(radius(&point_mass_obs, lane) >= 2.0 - 1.0e-5);
        assert!(radius(&point_mass_obs, lane) < 2.01 + 1.0e-5);
    }

    let mut mountain_car_baseline = MountainCar::try_new_on(N, 4003, Dev::default())
        .expect("baseline resident MountainCarContinuous");
    let mut mountain_car =
        MountainCar::try_new_on(N, 4003, Dev::default()).expect("resident MountainCarContinuous");
    let mountain_car_params = MountainCarContinuousParams {
        reset_low: -0.5,
        reset_high: -0.49,
        ..MountainCarContinuousParams::defaults()
    };
    mountain_car
        .set_lanes_params(&[(1, mountain_car_params), (3, mountain_car_params)])
        .expect("batched MountainCarContinuous update");
    ResidentContinuousEnv::reset(&mut mountain_car_baseline);
    ResidentContinuousEnv::reset(&mut mountain_car);
    mountain_car_baseline
        .step_device(action(N, MountainCar::ACT_DIM, 0.0))
        .expect("baseline MountainCarContinuous reset");
    mountain_car
        .step_device(action(N, MountainCar::ACT_DIM, 0.0))
        .expect("batched MountainCarContinuous reset");
    let mountain_car_obs = read_f32(
        mountain_car
            .obs_packed_buffer()
            .expect("MountainCarContinuous observation")
            .into_handle(),
    );
    let mountain_car_baseline_obs = read_f32(
        mountain_car_baseline
            .obs_packed_buffer()
            .expect("baseline MountainCarContinuous observation")
            .into_handle(),
    );
    for lane in [0usize, 2] {
        assert_eq!(
            &mountain_car_obs[lane * 2..lane * 2 + 2],
            &mountain_car_baseline_obs[lane * 2..lane * 2 + 2],
            "unselected MountainCarContinuous lane {lane} changed"
        );
    }
    for lane in [1usize, 3] {
        assert!(mountain_car_obs[lane * 2] >= -0.5 - 1.0e-5);
        assert!(mountain_car_obs[lane * 2] < -0.49 + 1.0e-5);
    }
}
