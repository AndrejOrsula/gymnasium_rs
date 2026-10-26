//! `ResidentMountainCar` end-to-end on every enabled CubeCL runtime: the discrete MountainCar
//! steps from an on-device `u32` action lease, terminates at the goal, truncates at the 200-step
//! cap, and autoresets — all on-device. Mounted once per CubeCL runtime.

use super::Rt;
use cubecl::prelude::*;
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::{CubeClBuffer, DeviceDType};
use gymnasium_envs::classic_control::mountain_car_params::MountainCarParams;
use gymnasium_envs::{ResidentDiscreteEnv, ResidentMountainCar};

type Dev = <Rt as Runtime>::Device;
type Env = ResidentMountainCar<Rt>;

/// Read a typed `f32` device lease back to the host.
fn read_f32(lease: CubeClBuffer<Rt>) -> Vec<f32> {
    let client = Rt::client(lease.device());
    f32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
}

/// Read a typed `u32` device lease back to the host.
fn read_u32(lease: CubeClBuffer<Rt>) -> Vec<u32> {
    let client = Rt::client(lease.device());
    u32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
}

/// A typed `[N]` `u32` action lease over freshly uploaded host values.
fn action(values: &[u32]) -> CubeClBuffer<Rt> {
    let device = Dev::default();
    let client = Rt::client(&device);
    // SAFETY: the upload and lease use the same device, exact extent and dtype.
    unsafe {
        CubeClBuffer::try_from_handle(
            client.create_from_slice(u32::as_bytes(values)),
            vec![values.len()],
            DeviceDType::U32,
            device,
        )
    }
    .expect("typed action lease")
}

/// One f32 scalar MountainCar step at the default parameters, in the host's expression order:
/// force plus gravity, speed clamp, position clamp, the left-wall velocity zeroing, and the goal.
/// Returns `(position, velocity, goal reached)`.
fn oracle(pos: f32, vel: f32, a: u32) -> (f32, f32, bool) {
    let v = (vel + ((a as f32 - 1.0) * 0.001f32 + (3.0 * pos).cos() * -0.0025)).clamp(-0.07, 0.07);
    let p = (pos + v).clamp(-1.2, 0.6);
    let v = if p == -1.2 && v < 0.0 { 0.0 } else { v };
    (p, v, p >= 0.5 && v >= 0.0)
}

/// Reset draws a position in `[-0.6, -0.4)` at rest, and a bang-bang policy then tracks the
/// oracle every step until it reaches the goal well before the cap.
#[test]
fn reset_and_goal_oracle() {
    let mut env = Env::new(1, 7);
    env.try_reset_device().expect("resident reset");
    let obs = read_f32(env.obs_packed_buffer().expect("resident observation lease"));
    assert!((-0.6..-0.4).contains(&obs[0]));
    assert_eq!(obs[1], 0.0);
    let (mut p, mut v) = (obs[0], obs[1]);
    let mut reached = false;
    for i in 0..200 {
        let a = if v >= 0.0 { 2 } else { 0 };
        let step = env.step_device(action(&[a])).expect("resident step");
        let (np, nv, goal) = oracle(p, v, a);
        let observed = read_f32(step.observation_buffer().expect("step observation lease"));
        assert_eq!(
            observed,
            read_f32(env.obs_packed_buffer().expect("resident observation lease"))
        );
        assert!((observed[0] - np).abs() <= 1e-4, "step {i} position");
        assert!((observed[1] - nv).abs() <= 1e-4, "step {i} velocity");
        assert_eq!(
            read_f32(step.reward_buffer().expect("step reward lease")),
            [-1.0]
        );
        assert_eq!(
            read_u32(step.terminated_buffer().expect("step termination lease")),
            [u32::from(goal)]
        );
        if goal {
            assert_eq!(
                read_u32(step.truncated_buffer().expect("step truncation lease")),
                [0]
            );
            reached = true;
            break;
        }
        p = np;
        v = nv;
    }
    assert!(
        reached,
        "bang-bang policy must reach the goal before step 200"
    );
}

/// A coasting lane that cannot reach the goal truncates at exactly step 200; retargeting the goal
/// so the 200th step reaches it reports both flags, as Gymnasium's TimeLimit does, and the next
/// step autoresets.
#[test]
fn cap_and_goal_on_cap() {
    let mut env = Env::new(1, 41);
    env.try_reset_device().expect("resident reset");
    let mut params = MountainCarParams {
        goal_velocity: MountainCarParams::default().max_speed,
        ..Default::default()
    };
    env.set_params(params).expect("resident parameter update");
    let mut cap_only = Env::new(1, 41);
    cap_only.try_reset_device().expect("resident reset");
    cap_only
        .set_params(params)
        .expect("resident parameter update");
    for i in 1..=200 {
        let step = cap_only.step_device(action(&[1])).expect("resident step");
        assert_eq!(
            read_u32(step.terminated_buffer().expect("step termination lease")),
            [0]
        );
        assert_eq!(
            read_u32(step.truncated_buffer().expect("step truncation lease")),
            [u32::from(i == 200)]
        );
    }
    for i in 1..=200 {
        if i == 200 {
            params.goal_position = params.min_position;
            params.goal_velocity = -params.max_speed;
            env.set_params(params).expect("resident parameter update");
        }
        let step = env.step_device(action(&[1])).expect("resident step");
        assert_eq!(
            read_u32(step.truncated_buffer().expect("step truncation lease")),
            [u32::from(i == 200)]
        );
        assert_eq!(
            read_u32(step.terminated_buffer().expect("step termination lease")),
            [u32::from(i == 200)]
        );
    }
    let reset = env.step_device(action(&[1])).expect("resident reset step");
    assert_eq!(
        read_u32(reset.first_buffer().expect("reset first lease")),
        [1]
    );
    assert_eq!(
        read_f32(reset.reward_buffer().expect("reset reward lease")),
        [0.0]
    );
}

/// 129 lanes span three 64-unit cubes. Same seed and actions reproduce every lease bit for bit,
/// every tiled lane draws a valid reset, and an out-of-range action is refused with the resident
/// state unchanged.
#[test]
fn deterministic_tiled_and_invalid_action() {
    let n = 129;
    let mut a = Env::new(n, 99);
    let mut b = Env::new(n, 99);
    a.try_reset_device().expect("resident reset");
    b.try_reset_device().expect("resident reset");
    let first = read_f32(a.obs_packed_buffer().expect("resident observation lease"));
    assert_eq!(
        first,
        read_f32(b.obs_packed_buffer().expect("resident observation lease"))
    );
    for lane in 0..n {
        assert!(
            (-0.6..-0.4).contains(&first[lane * 2]),
            "lane {lane} sampled reset position {} outside expected range",
            first[lane * 2]
        );
        assert_eq!(first[lane * 2 + 1], 0.0);
    }
    let actions: Vec<_> = (0..n).map(|i| (i % 3) as u32).collect();
    for _ in 0..3 {
        let sa = a.step_device(action(&actions)).expect("resident step");
        let sb = b.step_device(action(&actions)).expect("resident step");
        assert_eq!(
            read_f32(sa.observation_buffer().expect("step observation lease")),
            read_f32(sb.observation_buffer().expect("step observation lease"))
        );
        assert_eq!(
            read_f32(sa.reward_buffer().expect("step reward lease")),
            read_f32(sb.reward_buffer().expect("step reward lease"))
        );
        assert_eq!(
            read_u32(sa.terminated_buffer().expect("step termination lease")),
            read_u32(sb.terminated_buffer().expect("step termination lease"))
        );
        assert_eq!(
            read_u32(sa.truncated_buffer().expect("step truncation lease")),
            read_u32(sb.truncated_buffer().expect("step truncation lease"))
        );
        assert_eq!(
            read_u32(sa.first_buffer().expect("step first lease")),
            read_u32(sb.first_buffer().expect("step first lease"))
        );
    }
    let before = read_f32(a.obs_packed_buffer().expect("resident observation lease"));
    let mut invalid = actions;
    invalid[64] = 3;
    assert!(a.step_device(action(&invalid)).is_err());
    assert_eq!(
        before,
        read_f32(a.obs_packed_buffer().expect("resident observation lease"))
    );
}
