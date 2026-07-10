//! `WgpuResidentPendulum` end-to-end (feature `cubecl-wgpu`): the CONTINUOUS resident env steps
//! from an on-device `f32` torque action handle, packs a `[cos θ, sin θ, θ̇]` obs, and autoresets
//! at the 200-step cap — all on-device. Only under `--features cubecl-wgpu`.
#![cfg(feature = "cubecl-wgpu")]

use cubecl::prelude::*;
use cubecl::wgpu::WgpuRuntime;
use gymnasium_envs::{ResidentContinuousEnv, WgpuResidentPendulum};

#[test]
fn wgpu_resident_pendulum_steps_and_autoresets() {
    let n = 16usize;
    let mut env = WgpuResidentPendulum::new(n, 42);
    assert_eq!(env.num_envs(), n);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());

    // Pendulum never self-terminates → a lane resets at the 200-step cap. Run > 200 steps.
    let k = 250usize;
    let mut any_reset = false;
    for _ in 0..k {
        let action = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n]));
        let step = env.step_device(action);
        let reward = f32::from_bytes(&client.read_one_unchecked(step.reward)).to_vec();
        let first = u32::from_bytes(&client.read_one_unchecked(step.first)).to_vec();
        assert_eq!(reward.len(), n);
        for i in 0..n {
            if first[i] == 1 {
                assert_eq!(reward[i], 0.0, "reset step reward must be 0");
                any_reset = true;
            } else {
                // Pendulum reward is a cost -(θ² + 0.1θ̇² + 0.001u²) ≤ 0.
                assert!(reward[i] <= 0.0, "live pendulum reward is a cost (≤ 0)");
            }
        }
    }
    assert!(
        any_reset,
        "a lane must hit the 200-step cap and autoreset on-device (first=1)"
    );
    println!("WgpuResidentPendulum: {k}x{n} on-device steps, step-cap autoresets observed");
}

#[test]
fn wgpu_resident_pendulum_obs_is_cos_sin_thetadot() {
    let n = 8usize;
    let mut env = WgpuResidentPendulum::new(n, 7);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());
    let obs = f32::from_bytes(&client.read_one_unchecked(env.obs_packed_handle())).to_vec();
    assert_eq!(
        obs.len(),
        n * WgpuResidentPendulum::OBS_DIM,
        "obs is [N, 3]"
    );
    for i in 0..n {
        let (c, s) = (obs[i * 3], obs[i * 3 + 1]);
        assert!(
            (c * c + s * s - 1.0).abs() < 1e-3,
            "cos²+sin²≈1 (lane {i}: {c},{s})"
        );
    }
    println!("WgpuResidentPendulum obs: {n}x3 = [cos θ, sin θ, θ̇] on-device");
}

/// Tiling across a `CubeCount` grid at N > one workgroup: every lane — including the last — must
/// init, pack its obs, and step.
#[test]
fn wgpu_resident_pendulum_tiles_beyond_one_workgroup() {
    let n = 2048usize;
    let mut env = WgpuResidentPendulum::new(n, 5);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());

    let obs = f32::from_bytes(&client.read_one_unchecked(env.obs_packed_handle())).to_vec();
    assert_eq!(obs.len(), n * 3);
    let last = &obs[(n - 1) * 3..];
    assert!(
        (last[0] * last[0] + last[1] * last[1] - 1.0).abs() < 1e-3,
        "the last tiled lane must pack a valid obs"
    );

    let action = client.create_from_slice(f32::as_bytes(&vec![1.0f32; n]));
    let step = env.step_device(action);
    let reward = f32::from_bytes(&client.read_one_unchecked(step.reward)).to_vec();
    assert!(
        reward.iter().all(|&r| r <= 0.0),
        "all {n} tiled lanes step (reward is a cost)"
    );
    println!("WgpuResidentPendulum tiled: {n} lanes rendered + stepped across a CubeCount grid");
}
