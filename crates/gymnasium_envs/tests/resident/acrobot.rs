//! `ResidentAcrobot` end-to-end on every enabled CubeCL runtime: the discrete Acrobot steps from
//! an on-device `u32` action lease through one RK4 step, packs the six-value trigonometric
//! observation, terminates at the swing-up goal, truncates at the 500-step cap, and autoresets —
//! all on-device.

use super::Rt;
use cubecl::prelude::*;
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::{CubeClBuffer, DeviceDType};
use gymnasium_envs::classic_control::acrobot_params::AcrobotParams;
use gymnasium_envs::{ResidentAcrobot, ResidentDiscreteEnv};

type Dev = <Rt as Runtime>::Device;
type Env = ResidentAcrobot<Rt>;

/// Absolute tolerance between the kernel and the f32 oracle after ONE step. The only divergence
/// is `sin`/`cos` ULPs and contraction choices, which one RK4 step keeps far below this.
const ONE_STEP_TOLERANCE: f32 = 1e-4;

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
    .unwrap()
}

/// Recover `[θ1, θ2, θ̇1, θ̇2]` from one observation row. `atan2` of an f32 `(sin, cos)` pair is
/// within a few ULPs of the stored angle, so the oracle can restart from the kernel's own state.
fn state_from_obs(obs: &[f32]) -> [f32; 4] {
    [obs[1].atan2(obs[0]), obs[3].atan2(obs[2]), obs[4], obs[5]]
}

/// The host observation of a state.
fn observe(s: [f32; 4]) -> [f32; 6] {
    [s[0].cos(), s[0].sin(), s[1].cos(), s[1].sin(), s[2], s[3]]
}

/// One reset row must be a valid trigonometric encoding of four components drawn from
/// `[-bound, bound)`: both angles AND both velocities, since the kernel draws all four.
fn assert_reset_row(row: &[f32], bound: f32, label: &str) {
    for (cos, sin) in [(row[0], row[1]), (row[2], row[3])] {
        assert!(
            (cos * cos + sin * sin - 1.0).abs() <= 1e-5,
            "{label}: ({cos}, {sin}) is not a unit vector"
        );
    }
    let state = state_from_obs(row);
    for (dim, value) in state.iter().enumerate() {
        // Angles decode through atan2, so allow its few-ULP error at the bound.
        assert!(
            value.abs() <= bound + 1e-6,
            "{label}: reset component {dim} = {value} outside [-{bound}, {bound})"
        );
    }
}

/// Gymnasium's `dsdt` in f32, in the host's expression order.
fn derivative(s: [f32; 4], torque: f32, p: &AcrobotParams) -> [f32; 4] {
    let (t1, t2, v1, v2) = (s[0], s[1], s[2], s[3]);
    let (m1, m2, l1, lc1, lc2, moi, g) = (
        p.link_mass_1 as f32,
        p.link_mass_2 as f32,
        p.link_length_1 as f32,
        p.link_com_pos_1 as f32,
        p.link_com_pos_2 as f32,
        p.link_moi as f32,
        p.gravity as f32,
    );
    let d1 = m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2.0 * l1 * lc2 * t2.cos()) + moi + moi;
    let d2 = m2 * (lc2 * lc2 + l1 * lc2 * t2.cos()) + moi;
    let phi2 = m2 * lc2 * g * (t1 + t2 - std::f32::consts::PI / 2.0).cos();
    let phi1 = -m2 * l1 * lc2 * v2 * v2 * t2.sin() - 2.0 * m2 * l1 * lc2 * v2 * v1 * t2.sin()
        + (m1 * lc1 + m2 * l1) * g * (t1 - std::f32::consts::PI / 2.0).cos()
        + phi2;
    let dd2 = (torque + d2 / d1 * phi1 - m2 * l1 * lc2 * v1 * v1 * t2.sin() - phi2)
        / (m2 * lc2 * lc2 + moi - d2 * d2 / d1);
    let dd1 = -(d2 * dd2 + phi1) / d1;
    [v1, v2, dd1, dd2]
}

fn add_scaled(a: [f32; 4], b: [f32; 4], scale: f32) -> [f32; 4] {
    std::array::from_fn(|i| a[i] + scale * b[i])
}

/// One f32 scalar Acrobot step mirroring the host: RK4, additive angle wrap, velocity clamp, and
/// the swing-up goal. Returns `(next state, goal reached)`.
fn step_oracle(s: [f32; 4], a: u32, p: &AcrobotParams) -> ([f32; 4], bool) {
    let torque = (a as f32 - 1.0) * p.torque_magnitude as f32;
    let dt = p.dt as f32;
    let k1 = derivative(s, torque, p);
    let k2 = derivative(add_scaled(s, k1, dt / 2.0), torque, p);
    let k3 = derivative(add_scaled(s, k2, dt / 2.0), torque, p);
    let k4 = derivative(add_scaled(s, k3, dt), torque, p);
    let mut n =
        std::array::from_fn(|i| s[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
    for x in &mut n[..2] {
        for _ in 0..16 {
            if *x > std::f32::consts::PI {
                *x -= std::f32::consts::TAU;
            }
            if *x < -std::f32::consts::PI {
                *x += std::f32::consts::TAU;
            }
        }
    }
    n[2] = n[2].clamp(-(p.max_vel_1 as f32), p.max_vel_1 as f32);
    n[3] = n[3].clamp(-(p.max_vel_2 as f32), p.max_vel_2 as f32);
    let goal = -n[0].cos() - (n[1] + n[0]).cos() > 1.0;
    (n, goal)
}

/// Compare one observation row against the oracle's observation, dimension by dimension.
fn assert_obs_close(actual: &[f32], expected: [f32; 6], tolerance: f32, label: &str) {
    for (dim, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= tolerance,
            "{label} dim {dim}: kernel {got} vs oracle {want}"
        );
    }
}

/// After reset, every lane's observation encodes four components inside `[-0.1, 0.1)`.
#[test]
fn reset_draws_all_four_components_inside_the_reset_bound() {
    let n = 8;
    let mut env = Env::new(n, 31);
    env.try_reset_device().unwrap();
    let obs = read_f32(env.obs_packed_buffer().unwrap());
    assert_eq!(obs.len(), n * Env::OBS_DIM, "obs is [N, 6]");
    for (lane, row) in obs.as_chunks::<{ Env::OBS_DIM }>().0.iter().enumerate() {
        assert_reset_row(row, 0.1, &format!("lane {lane}"));
    }
}

/// With zero torque the free-running kernel tracks the f32 oracle from the reset state for 120
/// steps without resynchronising: the passive pendulum is mild enough that ULP drift stays inside
/// the tolerance, so this pins the integrator as a whole rather than step by step.
#[test]
fn passive_trajectory_tracks_the_free_running_oracle() {
    let mut env = Env::new(1, 31);
    env.try_reset_device().unwrap();
    let mut state = state_from_obs(&read_f32(env.obs_packed_buffer().unwrap()));
    let params = AcrobotParams::default();
    for i in 0..120 {
        let step = env.step_device(action(&[1])).unwrap();
        let (next, goal) = step_oracle(state, 1, &params);
        let actual = read_f32(step.observation_buffer().unwrap());
        assert_eq!(actual, read_f32(env.obs_packed_buffer().unwrap()));
        assert_obs_close(&actual, observe(next), 1e-4, &format!("step {i}"));
        assert!(!goal, "a passive swing never reaches the goal height");
        assert_eq!(read_u32(step.terminated_buffer().unwrap()), [0]);
        assert_eq!(read_u32(step.truncated_buffer().unwrap()), [0]);
        assert_eq!(read_f32(step.reward_buffer().unwrap()), [-1.0]);
        state = next;
    }
}

/// Under an energy-pumping torque policy every step matches a one-step oracle restarted from the
/// kernel's previous observation, through the swing-up goal and the autoreset after it. The
/// restart keeps the comparison step-local, so all three torques, both velocity clamps' regimes
/// and the angle wrap are compared without the chaotic dynamics amplifying ULP drift.
#[test]
fn torque_driven_steps_match_the_one_step_oracle_through_the_goal() {
    let params = AcrobotParams::default();
    let mut env = Env::new(1, 5);
    env.try_reset_device().unwrap();
    let mut obs = read_f32(env.obs_packed_buffer().unwrap());
    let mut goals = 0;
    let mut used = [false; 3];
    for i in 0..500 {
        let state = state_from_obs(&obs);
        // Pump with the second joint's velocity, which swings up from rest within the cap; a
        // fixed stride mixes in the neutral torque.
        let a = match i % 13 {
            0 => 1,
            _ if state[3] >= 0.0 => 2,
            _ => 0,
        };
        used[a as usize] = true;
        let step = env.step_device(action(&[a])).unwrap();
        let (next, goal) = step_oracle(state, a, &params);
        let actual = read_f32(step.observation_buffer().unwrap());
        let label = format!("step {i} action {a}");
        assert_obs_close(&actual, observe(next), ONE_STEP_TOLERANCE, &label);
        assert_eq!(
            read_u32(step.terminated_buffer().unwrap()),
            [u32::from(goal)],
            "{label}"
        );
        assert_eq!(
            read_f32(step.reward_buffer().unwrap()),
            [if goal { 0.0 } else { -1.0 }],
            "{label}"
        );
        assert_eq!(read_u32(step.first_buffer().unwrap()), [0], "{label}");
        obs = actual;
        if goal {
            goals += 1;
            // The terminal lane autoresets on the next step whatever its action.
            let reset = env.step_device(action(&[2])).unwrap();
            assert_eq!(read_u32(reset.first_buffer().unwrap()), [1]);
            assert_eq!(read_f32(reset.reward_buffer().unwrap()), [0.0]);
            assert_eq!(read_u32(reset.terminated_buffer().unwrap()), [0]);
            obs = read_f32(reset.observation_buffer().unwrap());
            assert_reset_row(&obs, 0.1, &format!("reset after step {i}"));
            if goals == 2 {
                break;
            }
        }
    }
    assert_eq!(used, [true; 3], "every torque must be exercised");
    assert!(
        goals >= 1,
        "the energy-pumping policy must reach the swing-up goal"
    );
}

/// A lane that never reaches the goal truncates at exactly step 500. With gravity and torque at
/// zero and a near-zero start the arm cannot swing up; retargeting the torque so the 500th step
/// reaches the goal then reports both flags, as Gymnasium's TimeLimit does.
#[test]
fn cap_truncates_and_a_goal_on_the_capped_step_reports_both_flags() {
    let mut p = AcrobotParams {
        gravity: 0.0,
        torque_magnitude: 0.0,
        reset_bound: 1e-6,
        ..Default::default()
    };
    let mut env = Env::try_new_with_params_on(1, 7, p, Dev::default()).unwrap();
    let mut cap_only = Env::try_new_with_params_on(1, 7, p, Dev::default()).unwrap();
    env.try_reset_device().unwrap();
    cap_only.try_reset_device().unwrap();
    for i in 1..=500 {
        let step = cap_only.step_device(action(&[1])).unwrap();
        assert_eq!(read_u32(step.terminated_buffer().unwrap()), [0]);
        assert_eq!(
            read_u32(step.truncated_buffer().unwrap()),
            [u32::from(i == 500)],
            "only step 500 is the TimeLimit boundary"
        );
    }
    let reset = cap_only.step_device(action(&[1])).unwrap();
    assert_eq!(read_u32(reset.first_buffer().unwrap()), [1]);
    assert_eq!(read_u32(reset.truncated_buffer().unwrap()), [0]);

    for i in 1..500 {
        let step = env.step_device(action(&[1])).unwrap();
        assert_eq!(read_u32(step.terminated_buffer().unwrap()), [0], "step {i}");
        assert_eq!(read_u32(step.truncated_buffer().unwrap()), [0], "step {i}");
    }
    let state = state_from_obs(&read_f32(env.obs_packed_buffer().unwrap()));
    let magnitude = (1..=10000)
        .map(|v| v as f32 * 0.1)
        .find(|&mag| {
            p.torque_magnitude = mag as f64;
            step_oracle(state, 2, &p).1
        })
        .expect("a torque reaches the goal on the capped step");
    p.torque_magnitude = magnitude as f64;
    env.set_params(p).unwrap();
    let step = env.step_device(action(&[2])).unwrap();
    assert_eq!(read_u32(step.terminated_buffer().unwrap()), [1]);
    assert_eq!(read_u32(step.truncated_buffer().unwrap()), [1]);
    let reset = env.step_device(action(&[1])).unwrap();
    assert_eq!(read_u32(reset.first_buffer().unwrap()), [1]);
}

/// 129 lanes span three 64-unit cubes. Same seed and actions reproduce every lease bit for bit,
/// the last tiled lane draws a valid reset, and an out-of-range action is refused with the
/// resident state unchanged.
#[test]
fn deterministic_tiled_and_invalid_action() {
    let n = 129;
    let mut a = Env::new(n, 99);
    let mut b = Env::new(n, 99);
    a.try_reset_device().unwrap();
    b.try_reset_device().unwrap();
    let first = read_f32(a.obs_packed_buffer().unwrap());
    assert_eq!(first, read_f32(b.obs_packed_buffer().unwrap()));
    for (lane, row) in first.as_chunks::<{ Env::OBS_DIM }>().0.iter().enumerate() {
        assert_reset_row(row, 0.1, &format!("lane {lane}"));
    }
    let actions: Vec<_> = (0..n).map(|i| (i % 3) as u32).collect();
    for _ in 0..3 {
        let sa = a.step_device(action(&actions)).unwrap();
        let sb = b.step_device(action(&actions)).unwrap();
        assert_eq!(
            read_f32(sa.observation_buffer().unwrap()),
            read_f32(sb.observation_buffer().unwrap())
        );
        assert_eq!(
            read_f32(sa.reward_buffer().unwrap()),
            read_f32(sb.reward_buffer().unwrap())
        );
        assert_eq!(
            read_u32(sa.terminated_buffer().unwrap()),
            read_u32(sb.terminated_buffer().unwrap())
        );
        assert_eq!(
            read_u32(sa.truncated_buffer().unwrap()),
            read_u32(sb.truncated_buffer().unwrap())
        );
        assert_eq!(
            read_u32(sa.first_buffer().unwrap()),
            read_u32(sb.first_buffer().unwrap())
        );
    }
    let before = read_f32(a.obs_packed_buffer().unwrap());
    let mut invalid = actions;
    invalid[64] = 3;
    assert!(a.step_device(action(&invalid)).is_err());
    assert_eq!(before, read_f32(a.obs_packed_buffer().unwrap()));
}

/// The inherent host-action door steps exactly like the device-lease door and refuses a short
/// row and an out-of-range action without changing state.
#[test]
fn host_action_door_matches_the_device_door() {
    let mut host = Env::new(3, 41);
    let mut device = Env::new(3, 41);
    host.try_reset_device().unwrap();
    device.try_reset_device().unwrap();
    for actions in [[0, 1, 2], [2, 2, 0], [1, 0, 1]] {
        let h = host.step_host_actions(&actions).unwrap();
        let d = device.step_device(action(&actions)).unwrap();
        assert_eq!(
            read_f32(h.observation_buffer().unwrap()),
            read_f32(d.observation_buffer().unwrap())
        );
    }
    let before = read_f32(host.obs_packed_buffer().unwrap());
    assert!(host.step_host_actions(&[0, 1]).is_err());
    assert!(host.step_host_actions(&[0, 3, 1]).is_err());
    assert_eq!(before, read_f32(host.obs_packed_buffer().unwrap()));
}
