//! `WgpuResidentPointMass` end-to-end (feature `cubecl-wgpu`): the FIRST resident continuous env
//! with `ACT_DIM = 2` and per-dimension-DIFFERING bounds steps from an on-device `[N, 2]` `f32`
//! thrust lease, packs a `[x, y, vx, vy]` obs, truncates at the 200-step cap, and autoresets —
//! all on-device. Only under `--features cubecl-wgpu`.
#![cfg(feature = "cubecl-wgpu")]

use cubecl::prelude::*;
use cubecl::wgpu::WgpuRuntime;
use gymnasium_core::{CubeClWgpuBuffer, DeviceDType, GymnasiumResult};
use gymnasium_envs::{ResidentContinuousEnv, WgpuResidentPointMass};

/// One f32 scalar step mirroring the kernel's physics EXACTLY (per-dim clip, drag-damped
/// velocity, per-component clamp/wall-stop, post-step-position reward, all in f32) — the parity
/// oracle. Returns `(next_state, reward)`. The only source of divergence from the kernel is
/// `sqrt`/`cos`/`sin` ULPs (WGSL vs std), so a tight tolerance holds across a trajectory.
fn pm_scalar_step(state: [f32; 4], a: [f32; 2]) -> ([f32; 4], f32) {
    let (arena, max_speed, dt, drag) = (3.0f32, 5.0f32, 0.05f32, 0.1f32);
    let bounds = [1.0f32, 2.0f32];
    let mut next = [0.0f32; 4];
    for k in 0..2 {
        let force = a[k].clamp(-bounds[k], bounds[k]);
        let v = (state[2 + k] + force * dt - drag * state[2 + k] * dt).clamp(-max_speed, max_speed);
        let p = (state[k] + v * dt).clamp(-arena, arena);
        let v = if (p <= -arena && v < 0.0) || (p >= arena && v > 0.0) {
            0.0
        } else {
            v
        };
        next[k] = p;
        next[2 + k] = v;
    }
    let reward =
        -((next[0] * next[0] + next[1] * next[1]).sqrt() + 0.05 * (a[0] * a[0] + a[1] * a[1]));
    (next, reward)
}

fn read_f32(h: cubecl::server::Handle) -> Vec<f32> {
    let client = WgpuRuntime::client(&Default::default());
    f32::from_bytes(&client.read_one_unchecked(h)).to_vec()
}

fn read_u32(h: cubecl::server::Handle) -> Vec<u32> {
    let client = WgpuRuntime::client(&Default::default());
    u32::from_bytes(&client.read_one_unchecked(h)).to_vec()
}

/// Read a typed `f32` device lease back to the host.
fn read_lease_f32(lease: GymnasiumResult<CubeClWgpuBuffer>) -> Vec<f32> {
    read_f32(
        lease
            .expect("device lease metadata must match its allocation")
            .into_handle(),
    )
}

/// Read a typed `u32` device lease back to the host.
fn read_lease_u32(lease: GymnasiumResult<CubeClWgpuBuffer>) -> Vec<u32> {
    read_u32(
        lease
            .expect("device lease metadata must match its allocation")
            .into_handle(),
    )
}

/// A typed `[N, ACT_DIM]` `f32` thrust lease over freshly uploaded host values (lane-major).
fn thrust(client: &ComputeClient<WgpuRuntime>, values: &[f32]) -> CubeClWgpuBuffer {
    use cubecl::wgpu::WgpuDevice;

    let n = values.len() / WgpuResidentPointMass::ACT_DIM;
    // SAFETY: the handle is allocated here by the default WGPU client, whose selector is
    // `WgpuDevice::default()`.
    unsafe {
        CubeClWgpuBuffer::try_from_handle(
            client.create_from_slice(f32::as_bytes(values)),
            vec![n, WgpuResidentPointMass::ACT_DIM],
            DeviceDType::F32,
            WgpuDevice::default(),
        )
    }
    .expect("typed continuous action")
}

/// The per-dim bounds metadata is the contract this env exists to exercise: `ACT_DIM = 2`
/// with genuinely DIFFERING per-dimension bounds served by `action_bounds()`, while the legacy
/// scalar consts carry the widest symmetric envelope.
#[test]
fn wgpu_resident_point_mass_declares_per_dim_differing_bounds() {
    assert_eq!(WgpuResidentPointMass::ACT_DIM, 2);
    assert_eq!(WgpuResidentPointMass::OBS_DIM, 4);
    assert_eq!(WgpuResidentPointMass::ACTION_LOW_PER_DIM, &[-1.0, -2.0]);
    assert_eq!(WgpuResidentPointMass::ACTION_HIGH_PER_DIM, &[1.0, 2.0]);
    assert_ne!(
        (
            WgpuResidentPointMass::ACTION_LOW_PER_DIM[0],
            WgpuResidentPointMass::ACTION_HIGH_PER_DIM[0]
        ),
        (
            WgpuResidentPointMass::ACTION_LOW_PER_DIM[1],
            WgpuResidentPointMass::ACTION_HIGH_PER_DIM[1]
        ),
        "the exerciser env must carry per-dim-DIFFERING bounds"
    );
    // Legacy scalar envelope: the widest per-dim bound, still symmetric.
    assert_eq!(WgpuResidentPointMass::ACTION_LOW, -2.0);
    assert_eq!(WgpuResidentPointMass::ACTION_HIGH, 2.0);
    assert_eq!(
        WgpuResidentPointMass::action_bounds().expect("valid per-dimension action bounds"),
        (
            WgpuResidentPointMass::ACTION_LOW_PER_DIM,
            WgpuResidentPointMass::ACTION_HIGH_PER_DIM
        )
    );
}

/// After reset, the obs is `[N, 4] = [x, y, vx, vy]` with each lane's init state drawn on-device
/// into the outer ring `|p| in [1.5, 2.5)` with zero velocity.
#[test]
fn wgpu_resident_point_mass_reset_obs_is_ring_state() {
    let n = 8usize;
    let mut env = WgpuResidentPointMass::new(n, 7);
    assert_eq!(env.num_envs(), n);
    env.reset();
    let obs = read_lease_f32(env.obs_packed_buffer());
    assert_eq!(
        obs.len(),
        n * WgpuResidentPointMass::OBS_DIM,
        "obs is [N, 4]"
    );
    for i in 0..n {
        let (x, y, vx, vy) = (obs[i * 4], obs[i * 4 + 1], obs[i * 4 + 2], obs[i * 4 + 3]);
        let radius = (x * x + y * y).sqrt();
        assert!(
            (1.5..2.5).contains(&radius),
            "lane {i}: init radius {radius} must be in [1.5, 2.5)"
        );
        assert_eq!(vx, 0.0, "lane {i}: init vx must be 0");
        assert_eq!(vy, 0.0, "lane {i}: init vy must be 0");
    }
}

/// The kernel physics tracks the f32 scalar oracle to <=1e-4 across a wall-bouncing trajectory
/// driven per-dim (max +x thrust, alternating y), exercising the per-dim clip, the drag
/// integration, the wall stop, and the always-<=0 post-step reward. The action stream is fixed,
/// so oracle and kernel see identical inputs; state is re-read each step from the kernel to keep
/// ULP drift from compounding in the comparison.
#[test]
fn wgpu_resident_point_mass_matches_scalar_oracle() {
    let mut env = WgpuResidentPointMass::new(1, 123);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());

    let obs0 = read_lease_f32(env.obs_packed_buffer());
    let mut oracle = [obs0[0], obs0[1], obs0[2], obs0[3]];

    for step_i in 0..150usize {
        let a = [1.0f32, if step_i % 2 == 0 { 2.0 } else { -2.0 }];
        let dstep = env
            .step_device(thrust(&client, &a))
            .expect("typed resident step");

        let (onext, orew) = pm_scalar_step(oracle, a);
        let kobs = read_lease_f32(env.obs_packed_buffer());
        let krew = read_lease_f32(dstep.reward_buffer());
        assert!(krew[0] <= 0.0, "step {step_i}: reward must stay <= 0");
        for d in 0..4 {
            assert!(
                (kobs[d] - onext[d]).abs() <= 1e-4,
                "step {step_i} dim {d}: kernel {} vs oracle {}",
                kobs[d],
                onext[d]
            );
        }
        assert!(
            (krew[0] - orew).abs() <= 1e-3,
            "step {step_i}: kernel reward {} vs oracle {orew}",
            krew[0]
        );
        assert_eq!(
            read_lease_u32(dstep.terminated_buffer())[0],
            0,
            "PointMass never terminates"
        );
        oracle = [kobs[0], kobs[1], kobs[2], kobs[3]];
    }
    // The +x drive must actually have reached and stuck to the wall at least by now.
    assert_eq!(oracle[0], 3.0, "constant +x thrust must pin the +x wall");
    assert_eq!(oracle[2], 0.0, "the wall stop must zero vx");
}

/// A lane reports the 200-step cap as `truncated` (never `terminated`) and autoresets next step
/// entirely on-device — Pendulum's no-terminal-state convention.
#[test]
fn wgpu_resident_point_mass_truncates_at_step_cap_and_autoresets() {
    let mut env = WgpuResidentPointMass::new(1, 17);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());

    for step_i in 0..WgpuResidentPointMass::MAX_EPISODE_STEPS {
        let step = env
            .step_device(thrust(&client, &[0.0, 0.0]))
            .expect("typed resident step");
        if step_i == 0 {
            assert_eq!(
                step.observation_buffer().unwrap().shape(),
                &[1, WgpuResidentPointMass::OBS_DIM]
            );
            assert!(step.infos().is_empty());
        }
        assert_eq!(read_lease_u32(step.terminated_buffer())[0], 0);
        assert_eq!(
            read_lease_u32(step.truncated_buffer())[0],
            u32::from(step_i == WgpuResidentPointMass::MAX_EPISODE_STEPS - 1),
            "only step 200 is the TimeLimit boundary"
        );
    }

    let reset_step = env
        .step_device(thrust(&client, &[0.0, 0.0]))
        .expect("typed resident step");
    assert_eq!(read_lease_u32(reset_step.first_buffer())[0], 1);
    assert_eq!(read_lease_f32(reset_step.reward_buffer())[0], 0.0);
    let robs = read_lease_f32(env.obs_packed_buffer());
    let radius = (robs[0] * robs[0] + robs[1] * robs[1]).sqrt();
    assert!(
        (1.5..2.5).contains(&radius),
        "autoreset draws a fresh ring state, got radius {radius}"
    );
}

/// Device action validation is PER DIMENSION: 1.5 is valid for dim 1 (bounds [-2, 2]) but not
/// for dim 0 (bounds [-1, 1]), and a rejected action leaves resident state unchanged.
#[test]
fn wgpu_resident_point_mass_validates_actions_per_dimension() {
    let n = 2usize;
    let mut env = WgpuResidentPointMass::new(n, 43);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());
    let before = read_lease_f32(env.obs_packed_buffer());

    // In-bounds per dim (dim 1 exceeds dim 0's bound — legal there).
    env.step_device(thrust(&client, &[1.0, 1.5, -1.0, -2.0]))
        .expect("per-dim in-bounds action must step");

    // The same 1.5 on dim 0 is out of ITS bounds: rejected before any launch.
    let mid = read_lease_f32(env.obs_packed_buffer());
    let error = env
        .step_device(thrust(&client, &[1.5, 0.0, 0.0, 0.0]))
        .expect_err("dim-0 out-of-bounds action must fail validation");
    assert!(
        error.to_string().contains("dimension 0"),
        "error must name the offending dimension: {error}"
    );
    assert_eq!(
        read_lease_f32(env.obs_packed_buffer()),
        mid,
        "a rejected action must leave resident state unchanged"
    );
    assert_ne!(
        before, mid,
        "the accepted step must have advanced the state"
    );
}

/// Same seed + same action stream reproduce bit-for-bit (on-device init draw + kernel both
/// deterministic). Exact byte equality, not a tolerance.
#[test]
fn wgpu_resident_point_mass_is_run_to_run_deterministic() {
    let run = || {
        let n = 4usize;
        let mut env = WgpuResidentPointMass::new(n, 31);
        env.reset();
        let client = WgpuRuntime::client(&Default::default());
        let mut trace: Vec<u8> = Vec::new();
        for i in 0..60usize {
            let base = (i % 3) as f32 - 1.0; // -1.0, 0.0, 1.0, ...
            let mut acts = Vec::with_capacity(n * 2);
            for lane in 0..n {
                acts.push(if lane % 2 == 0 { base } else { -base });
                acts.push(base * 2.0);
            }
            let dstep = env
                .step_device(thrust(&client, &acts))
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

/// num_envs (2048) exceeds PM_CUBE_BLOCK (64), forcing a multi-cube grid. Every lane — including
/// the last — must init, pack its obs, and step through the ACT_DIM = 2 action indexing.
#[test]
fn wgpu_resident_point_mass_tiles_beyond_one_workgroup() {
    let n = 2048usize;
    let mut env = WgpuResidentPointMass::new(n, 5);
    env.reset();

    let obs = read_lease_f32(env.obs_packed_buffer());
    assert_eq!(obs.len(), n * 4);
    let last = &obs[(n - 1) * 4..n * 4];
    let radius = (last[0] * last[0] + last[1] * last[1]).sqrt();
    assert!(
        (1.5..2.5).contains(&radius) && last[2] == 0.0 && last[3] == 0.0,
        "the last tiled lane must draw a valid ring init state, got {last:?}"
    );

    let client = WgpuRuntime::client(&Default::default());
    let dstep = env
        .step_device(thrust(&client, &vec![0.0f32; n * 2]))
        .expect("typed resident step");
    let reward = read_lease_f32(dstep.reward_buffer());
    // Zero thrust from the ring: reward = -|p'| stays within [-2.5..-1.4] for every lane (drag
    // only; a non-executed lane would read stale `empty()` garbage instead).
    assert!(
        reward.iter().all(|&r| (-2.6..=-1.4).contains(&r)),
        "all {n} tiled lanes step (ring-distance rewards)"
    );
    println!("WgpuResidentPointMass tiled: {n} lanes drawn + stepped across a grid");
}
