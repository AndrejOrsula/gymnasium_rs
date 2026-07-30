//! `WgpuResidentMountainCarContinuous` end-to-end (feature `cubecl-wgpu`): the SECOND continuous
//! resident env steps from an on-device `f32` force action handle, packs a `[position, velocity]`
//! obs, terminates at the goal, truncates at the 999-step cap, and autoresets — all on-device.
//! Only under `--features cubecl-wgpu`.
#![cfg(feature = "cubecl-wgpu")]

use cubecl::prelude::*;
use cubecl::wgpu::WgpuRuntime;
use gymnasium_envs::{ResidentContinuousEnv, WgpuResidentMountainCarContinuous};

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
    let client = WgpuRuntime::client(&Default::default());
    f32::from_bytes(&client.read_one_unchecked(h)).to_vec()
}

fn read_u32(h: cubecl::server::Handle) -> Vec<u32> {
    let client = WgpuRuntime::client(&Default::default());
    u32::from_bytes(&client.read_one_unchecked(h)).to_vec()
}

/// After reset, the obs is `[N, 2] = [position, velocity]` with each lane's init state drawn into
/// `position ∈ [-0.6, -0.4)`, `velocity = 0` on-device.
#[test]
fn wgpu_resident_mcc_reset_obs_is_pos_vel_in_bounds() {
    let n = 8usize;
    let mut env = WgpuResidentMountainCarContinuous::new(n, 7);
    assert_eq!(env.num_envs(), n);
    env.reset();
    let obs = read_f32(env.obs_packed_handle());
    assert_eq!(
        obs.len(),
        n * WgpuResidentMountainCarContinuous::OBS_DIM,
        "obs is [N, 2]"
    );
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
fn wgpu_resident_mcc_matches_scalar_oracle_to_goal() {
    let mut env = WgpuResidentMountainCarContinuous::new(1, 123);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());

    let obs0 = read_f32(env.obs_packed_handle());
    let (mut opos, mut ovel) = (obs0[0], obs0[1]);

    let mut terminated = false;
    let mut hit_wall = false;
    for step_i in 0..999usize {
        // Bang-bang energy pumping (the textbook MountainCarContinuous solution), from the ORACLE.
        let a = if ovel >= 0.0 { 1.0f32 } else { -1.0f32 };
        let action = client.create_from_slice(f32::as_bytes(&[a]));
        let dstep = env.step_device(action);

        let (npos, nvel, orew, oterm) = mcc_scalar_step(opos, ovel, a);
        let kobs = read_f32(env.obs_packed_handle());
        let krew = read_f32(dstep.reward);
        let kterm = read_u32(dstep.terminated);
        let ktrunc = read_u32(dstep.truncated);

        assert!(
            (kobs[0] - npos).abs() <= 1e-4,
            "step {step_i}: kernel pos {} vs oracle {npos}",
            kobs[0]
        );
        assert!(
            (kobs[1] - nvel).abs() <= 1e-4,
            "step {step_i}: kernel vel {} vs oracle {nvel}",
            kobs[1]
        );
        assert!(
            (krew[0] - orew).abs() <= 1e-3,
            "step {step_i}: kernel reward {} vs oracle {orew}",
            krew[0]
        );
        assert_eq!(
            kterm[0] == 1,
            oterm,
            "step {step_i}: kernel terminated {} vs oracle {oterm}",
            kterm[0]
        );
        assert_eq!(
            ktrunc[0], 0,
            "goal trajectory must not report a time-limit truncation"
        );

        if npos <= -1.2 {
            hit_wall = true;
        }
        if oterm {
            terminated = true;
            assert!(
                (krew[0] - 99.9).abs() <= 1e-3,
                "goal reward is +100 - 0.1·a² = 99.9, got {}",
                krew[0]
            );
            break;
        }
        opos = npos;
        ovel = nvel;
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
    let action = client.create_from_slice(f32::as_bytes(&[0.0f32]));
    let dstep = env.step_device(action);
    assert_eq!(
        read_u32(dstep.first)[0],
        1,
        "terminal lane autoresets (first=1)"
    );
    assert_eq!(read_f32(dstep.reward)[0], 0.0, "reset step reward is 0");
    let robs = read_f32(env.obs_packed_handle());
    assert!(
        (-0.6..-0.4).contains(&robs[0]),
        "reset draws a fresh init position, got {}",
        robs[0]
    );
}

/// A lane that does not reach the goal reports the 999-step TimeLimit as `truncated`, not
/// `terminated`, while still driving the next-step autoreset entirely on-device.
#[test]
fn wgpu_resident_mcc_distinguishes_step_cap_from_goal() {
    let mut env = WgpuResidentMountainCarContinuous::new(1, 17);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());

    for step_i in 0..999usize {
        let action = client.create_from_slice(f32::as_bytes(&[0.0f32]));
        let step = env.step_device(action);
        if step_i == 0 {
            assert_eq!(
                step.observation_buffer().unwrap().shape(),
                &[1, WgpuResidentMountainCarContinuous::OBS_DIM]
            );
            assert_eq!(
                step.final_observation_buffer().unwrap().shape(),
                &[1, WgpuResidentMountainCarContinuous::OBS_DIM]
            );
            assert!(step.infos().is_empty());
            assert!(step.final_infos().is_empty());
        }
        let terminated = read_u32(step.terminated)[0];
        let truncated = read_u32(step.truncated)[0];
        assert_eq!(terminated, 0, "zero force must not reach the goal");
        assert_eq!(
            truncated,
            u32::from(step_i == 998),
            "only step 999 is the TimeLimit boundary"
        );
    }

    let action = client.create_from_slice(f32::as_bytes(&[0.0f32]));
    let reset_step = env.step_device(action);
    assert_eq!(read_u32(reset_step.first)[0], 1);
    assert_eq!(read_u32(reset_step.terminated)[0], 0);
    assert_eq!(read_u32(reset_step.truncated)[0], 0);
}

/// Same seed + same action stream reproduce bit-for-bit (on-device init draw + kernel both
/// deterministic). Exact byte equality, not a tolerance.
#[test]
fn wgpu_resident_mcc_is_run_to_run_deterministic() {
    let run = || {
        let n = 4usize;
        let mut env = WgpuResidentMountainCarContinuous::new(n, 31);
        env.reset();
        let client = WgpuRuntime::client(&Default::default());
        let mut trace: Vec<u8> = Vec::new();
        for i in 0..60usize {
            let base = (i % 3) as f32 - 1.0; // -1.0, 0.0, 1.0, ...
            let acts = vec![base, -base, 0.5, -0.5];
            let dstep = env.step_device(client.create_from_slice(f32::as_bytes(&acts)));
            trace.extend_from_slice(&client.read_one_unchecked(dstep.reward));
            trace.extend_from_slice(&client.read_one_unchecked(env.obs_packed_handle()));
        }
        trace
    };
    assert_eq!(run(), run());
}

/// num_envs (2048) exceeds MCC_CUBE_BLOCK (64), forcing a multi-cube grid. Every lane — including
/// the last — must init, pack its obs, and step (a non-executed lane would read stale `empty()`).
#[test]
fn wgpu_resident_mcc_tiles_beyond_one_workgroup() {
    let n = 2048usize;
    let mut env = WgpuResidentMountainCarContinuous::new(n, 5);
    env.reset();

    let obs = read_f32(env.obs_packed_handle());
    assert_eq!(obs.len(), n * 2);
    let (last_pos, last_vel) = (obs[(n - 1) * 2], obs[(n - 1) * 2 + 1]);
    assert!(
        (-0.6..-0.4).contains(&last_pos) && last_vel == 0.0,
        "the last tiled lane must draw a valid init state, got ({last_pos}, {last_vel})"
    );

    let client = WgpuRuntime::client(&Default::default());
    let dstep = env.step_device(client.create_from_slice(f32::as_bytes(&vec![1.0f32; n])));
    let reward = read_f32(dstep.reward);
    // No lane reaches the goal in one step from the valley floor, so every reward is -0.1·1² = -0.1.
    assert!(
        reward.iter().all(|&r| (r + 0.1).abs() <= 1e-4),
        "all {n} tiled lanes step (reward -0.1 from a non-goal step)"
    );
    println!("WgpuResidentMountainCarContinuous tiled: {n} lanes drawn + stepped across a grid");
}
