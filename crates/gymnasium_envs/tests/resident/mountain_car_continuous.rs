//! `ResidentMountainCarContinuous` end-to-end on every enabled CubeCL runtime: the SECOND continuous
//! resident env steps from an on-device `f32` force action lease, packs a `[position, velocity]`
//! obs, terminates at the goal, truncates at the 999-step cap, and autoresets — all on-device.

use super::Rt;
use cubecl::prelude::*;
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::{CubeClBuffer, DeviceDType, GymnasiumResult};
use gymnasium_envs::classic_control::mountain_car_continuous_params::MountainCarContinuousParams;
use gymnasium_envs::{ResidentContinuousEnv, ResidentMountainCarContinuous};

type Dev = <Rt as Runtime>::Device;
type Lease = CubeClBuffer<Rt>;
type MountainCar = ResidentMountainCarContinuous<Rt>;

/// One f32 scalar step mirroring the kernel's physics EXACTLY (same clip/clamp/wall-stop/goal/reward
/// order, all in f32) — the parity oracle. Returns `(position', velocity', reward, terminated)`.
/// The only source of divergence from the kernel is `cos` ULPs (WGSL vs std), so a tight tolerance
/// holds across a whole energy-pumping trajectory.
fn mcc_scalar_step(pos: f32, vel: f32, a0: f32) -> (f32, f32, f32, bool) {
    let (min_pos, max_pos, max_speed, goal_pos) = (-1.2f32, 0.6f32, 0.07f32, 0.45f32);
    let (power, gravity, goal_velocity) = (0.0015f32, 0.0025f32, 0.0f32);
    let force = a0.clamp(-1.0, 1.0);
    let nv0 = vel + force * power - gravity * (3.0 * pos).cos();
    let nv1 = nv0.clamp(-max_speed, max_speed);
    let np0 = pos + nv1;
    let np1 = np0.clamp(min_pos, max_pos);
    // Left-wall inelastic stop (matches the kernel's nested-select form).
    let nv = if np1 <= min_pos && nv1 < 0.0 {
        0.0
    } else {
        nv1
    };
    let terminated = np1 >= goal_pos && nv >= goal_velocity;
    let reward = if terminated { 100.0 } else { 0.0 } - a0 * a0 * 0.1;
    (np1, nv, reward, terminated)
}

fn read_f32(h: cubecl::server::Handle) -> Vec<f32> {
    let client = Rt::client(&Dev::default());
    f32::from_bytes(&client.read_one_unchecked(h)).to_vec()
}

fn read_u32(h: cubecl::server::Handle) -> Vec<u32> {
    let client = Rt::client(&Dev::default());
    u32::from_bytes(&client.read_one_unchecked(h)).to_vec()
}

/// Read a typed `f32` device lease back to the host — the leases are the only door onto the
/// resident observation and transition signals.
fn read_lease_f32(lease: GymnasiumResult<Lease>) -> Vec<f32> {
    read_f32(
        lease
            .expect("device lease metadata must match its allocation")
            .into_handle(),
    )
}

/// Read a typed `u32` device lease back to the host.
fn read_lease_u32(lease: GymnasiumResult<Lease>) -> Vec<u32> {
    read_u32(
        lease
            .expect("device lease metadata must match its allocation")
            .into_handle(),
    )
}

/// A typed `[N, ACT_DIM]` `f32` force lease over freshly uploaded host values.
fn force(client: &Client, values: &[f32]) -> Lease {
    let n = values.len() / MountainCar::ACT_DIM;
    // SAFETY: the handle is allocated here by the default client, whose selector is
    // `Dev::default()`.
    unsafe {
        Lease::try_from_handle(
            client.create_from_slice(f32::as_bytes(values)),
            vec![n, MountainCar::ACT_DIM],
            DeviceDType::F32,
            Dev::default(),
        )
    }
    .expect("typed continuous action")
}

/// After reset, the obs is `[N, 2] = [position, velocity]` with each lane's init state drawn into
/// `position ∈ [-0.6, -0.4)`, `velocity = 0` on-device.
#[test]
fn resident_mcc_reset_obs_is_pos_vel_in_bounds() {
    let n = 8usize;
    let mut env = MountainCar::new(n, 7);
    assert_eq!(env.num_envs(), n);
    env.reset();
    let obs = read_lease_f32(env.obs_packed_buffer());
    assert_eq!(obs.len(), n * MountainCar::OBS_DIM, "obs is [N, 2]");
    for i in 0..n {
        let (pos, vel) = (obs[i * 2], obs[i * 2 + 1]);
        assert!(
            (-0.6..-0.4).contains(&pos),
            "lane {i}: init position {pos} must be in [-0.6, -0.4)"
        );
        assert_eq!(vel, 0.0, "lane {i}: init velocity must be 0");
    }
}

/// The kernel physics tracks the f32 scalar oracle to <=1e-4 across a full energy-pumping trajectory
/// that reaches the goal — exercising the clamp branches, the left-wall inelastic stop (the car
/// rolls back into the wall early), the goal termination, and the `+100 - 0.1·a²` reward. The action
/// stream is driven by the ORACLE's velocity so both see identical actions regardless of ULP drift.
#[test]
fn resident_mcc_matches_scalar_oracle_to_goal() {
    let mut env = MountainCar::new(1, 123);
    env.reset();
    let client = Rt::client(&Dev::default());

    let obs0 = read_lease_f32(env.obs_packed_buffer());
    let (mut oracle_position, mut oracle_velocity) = (obs0[0], obs0[1]);

    let mut terminated = false;
    let mut hit_wall = false;
    for step_i in 0..999usize {
        // Bang-bang energy pumping (the textbook MountainCarContinuous solution), from the ORACLE.
        let a = if oracle_velocity >= 0.0 {
            1.0f32
        } else {
            -1.0f32
        };
        let device_step = env
            .step_device(force(&client, &[a]))
            .expect("typed resident step");

        let (next_position, next_velocity, oracle_reward, oracle_terminated) =
            mcc_scalar_step(oracle_position, oracle_velocity, a);
        let kernel_observation = read_lease_f32(env.obs_packed_buffer());
        let kernel_reward = read_lease_f32(device_step.reward_buffer());
        let kernel_terminated = read_lease_u32(device_step.terminated_buffer());
        let kernel_truncated = read_lease_u32(device_step.truncated_buffer());

        assert!(
            (kernel_observation[0] - next_position).abs() <= 1e-4,
            "step {step_i}: kernel pos {} vs oracle {next_position}",
            kernel_observation[0]
        );
        assert!(
            (kernel_observation[1] - next_velocity).abs() <= 1e-4,
            "step {step_i}: kernel vel {} vs oracle {next_velocity}",
            kernel_observation[1]
        );
        assert!(
            (kernel_reward[0] - oracle_reward).abs() <= 1e-3,
            "step {step_i}: kernel reward {} vs oracle {oracle_reward}",
            kernel_reward[0]
        );
        assert_eq!(
            kernel_terminated[0] == 1,
            oracle_terminated,
            "step {step_i}: kernel terminated {} vs oracle {oracle_terminated}",
            kernel_terminated[0]
        );
        assert_eq!(
            kernel_truncated[0], 0,
            "goal trajectory must not report a time-limit truncation"
        );

        if next_position <= -1.2 {
            hit_wall = true;
        }
        if oracle_terminated {
            terminated = true;
            assert!(
                (kernel_reward[0] - 99.9).abs() <= 1e-3,
                "goal reward is +100 - 0.1·a² = 99.9, got {}",
                kernel_reward[0]
            );
            break;
        }
        oracle_position = next_position;
        oracle_velocity = next_velocity;
    }
    assert!(
        terminated,
        "energy pumping must reach the goal within 999 steps"
    );
    assert!(
        hit_wall,
        "the car must roll back into the left wall at least once"
    );

    // One more step after the terminal: the lane autoresets on-device (first=1, reward 0, fresh
    // init position in [-0.6, -0.4)).
    let dstep = env
        .step_device(force(&client, &[0.0]))
        .expect("typed resident step");
    assert_eq!(
        read_lease_u32(dstep.first_buffer())[0],
        1,
        "terminal lane autoresets (first=1)"
    );
    assert_eq!(
        read_lease_f32(dstep.reward_buffer())[0],
        0.0,
        "reset step reward is 0"
    );
    let robs = read_lease_f32(env.obs_packed_buffer());
    assert!(
        (-0.6..-0.4).contains(&robs[0]),
        "reset draws a fresh init position, got {}",
        robs[0]
    );
}

/// A lane that does not reach the goal reports the 999-step TimeLimit as `truncated`, not
/// `terminated`, while still driving the next-step autoreset entirely on-device.
#[test]
fn resident_mcc_distinguishes_step_cap_from_goal() {
    let mut env = MountainCar::new(1, 17);
    env.reset();
    let client = Rt::client(&Dev::default());

    for step_i in 0..999usize {
        let step = env
            .step_device(force(&client, &[0.0]))
            .expect("typed resident step");
        if step_i == 0 {
            assert_eq!(
                step.observation_buffer()
                    .expect("step observation lease")
                    .shape(),
                &[1, MountainCar::OBS_DIM]
            );
            assert_eq!(
                step.final_observation_buffer()
                    .expect("step final observation lease")
                    .shape(),
                &[1, MountainCar::OBS_DIM]
            );
            assert!(step.infos().is_empty());
            assert!(step.final_infos().is_empty());
        }
        let terminated = read_lease_u32(step.terminated_buffer())[0];
        let truncated = read_lease_u32(step.truncated_buffer())[0];
        assert_eq!(terminated, 0, "zero force must not reach the goal");
        assert_eq!(
            truncated,
            u32::from(step_i == 998),
            "only step 999 is the TimeLimit boundary"
        );
    }

    let reset_step = env
        .step_device(force(&client, &[0.0]))
        .expect("typed resident step");
    assert_eq!(read_lease_u32(reset_step.first_buffer())[0], 1);
    assert_eq!(read_lease_u32(reset_step.terminated_buffer())[0], 0);
    assert_eq!(read_lease_u32(reset_step.truncated_buffer())[0], 0);
}

/// A goal reached on the capped step reports both flags, as Gymnasium's TimeLimit does: the
/// budget sets `truncated` whatever the inner environment reported.
#[test]
fn resident_mcc_reports_a_goal_on_the_capped_step_as_terminated_and_truncated() {
    let mut env = MountainCar::new(1, 17);
    env.reset();
    let client = Rt::client(&Dev::default());

    for _ in 0..998usize {
        let step = env
            .step_device(force(&client, &[0.0]))
            .expect("typed resident step");
        assert_eq!(read_lease_u32(step.terminated_buffer())[0], 0);
        assert_eq!(read_lease_u32(step.truncated_buffer())[0], 0);
    }

    // Every state satisfies this goal, so the 999th step reaches it.
    let defaults = MountainCarContinuousParams::default();
    env.set_params(MountainCarContinuousParams {
        goal_position: defaults.min_position,
        goal_velocity: -defaults.max_speed,
        ..defaults
    })
    .expect("valid always-reached goal");
    let step = env
        .step_device(force(&client, &[0.0]))
        .expect("typed resident step");
    assert_eq!(read_lease_u32(step.terminated_buffer())[0], 1);
    assert_eq!(read_lease_u32(step.truncated_buffer())[0], 1);

    // A goal before the cap stays a pure termination.
    let reset_step = env
        .step_device(force(&client, &[0.0]))
        .expect("typed resident step");
    assert_eq!(read_lease_u32(reset_step.first_buffer())[0], 1);
    let step = env
        .step_device(force(&client, &[0.0]))
        .expect("typed resident step");
    assert_eq!(read_lease_u32(step.terminated_buffer())[0], 1);
    assert_eq!(read_lease_u32(step.truncated_buffer())[0], 0);
}

/// Same seed + same action stream reproduce bit-for-bit (on-device init draw + kernel both
/// deterministic). Exact byte equality, not a tolerance.
#[test]
fn resident_mcc_is_run_to_run_deterministic() {
    let run = || {
        let n = 4usize;
        let mut env = MountainCar::new(n, 31);
        env.reset();
        let client = Rt::client(&Dev::default());
        let mut trace: Vec<u8> = Vec::new();
        for i in 0..60usize {
            let base = (i % 3) as f32 - 1.0; // -1.0, 0.0, 1.0, ...
            let acts = [base, -base, 0.5, -0.5];
            let dstep = env
                .step_device(force(&client, &acts))
                .expect("typed resident step");
            trace
                .extend_from_slice(&client.read_one_unchecked(
                    dstep.reward_buffer().expect("reward lease").into_handle(),
                ));
            trace.extend_from_slice(
                &client
                    .read_one_unchecked(env.obs_packed_buffer().expect("obs lease").into_handle()),
            );
        }
        trace
    };
    assert_eq!(run(), run());
}

/// num_envs (2048) exceeds RESIDENT_CUBE_BLOCK (64), forcing a multi-cube grid. Every lane — including
/// the last — must init, pack its obs, and step (a non-executed lane would read stale `empty()`).
#[test]
fn resident_mcc_tiles_beyond_one_workgroup() {
    let n = 2048usize;
    let mut env = MountainCar::new(n, 5);
    env.reset();

    let obs = read_lease_f32(env.obs_packed_buffer());
    assert_eq!(obs.len(), n * 2);
    let (last_pos, last_vel) = (obs[(n - 1) * 2], obs[(n - 1) * 2 + 1]);
    assert!(
        (-0.6..-0.4).contains(&last_pos) && last_vel == 0.0,
        "the last tiled lane must draw a valid init state, got ({last_pos}, {last_vel})"
    );

    let client = Rt::client(&Dev::default());
    let dstep = env
        .step_device(force(&client, &vec![1.0f32; n]))
        .expect("typed resident step");
    let reward = read_lease_f32(dstep.reward_buffer());
    // No lane reaches the goal in one step from the valley floor, so every reward is -0.1·1² = -0.1.
    assert!(
        reward.iter().all(|&r| (r + 0.1).abs() <= 1e-4),
        "all {n} tiled lanes step (reward -0.1 from a non-goal step)"
    );
    println!("MountainCar tiled: {n} lanes drawn + stepped across a grid");
}
