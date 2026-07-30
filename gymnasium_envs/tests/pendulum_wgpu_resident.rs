//! `WgpuResidentPendulum` end-to-end (feature `cubecl-wgpu`): the CONTINUOUS resident env steps
//! from an on-device `f32` torque action handle, packs a `[cos θ, sin θ, θ̇]` obs, and autoresets
//! at the 200-step cap — all on-device. Only under `--features cubecl-wgpu`.
#![cfg(feature = "cubecl-wgpu")]

use cubecl::prelude::*;
use cubecl::wgpu::WgpuRuntime;
use gymnasium_core::{CubeClWgpuBuffer, DeviceDType, VectorAutoResetMode};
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
    let mut any_truncation = false;
    for _ in 0..k {
        let action = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n]));
        let step = env.step_device(action);
        let reward = f32::from_bytes(&client.read_one_unchecked(step.reward)).to_vec();
        let terminated = u32::from_bytes(&client.read_one_unchecked(step.terminated)).to_vec();
        let truncated = u32::from_bytes(&client.read_one_unchecked(step.truncated)).to_vec();
        let first = u32::from_bytes(&client.read_one_unchecked(step.first)).to_vec();
        assert_eq!(reward.len(), n);
        for i in 0..n {
            assert_eq!(
                terminated[i], 0,
                "Pendulum has no terminal state; the step cap is a truncation"
            );
            any_truncation |= truncated[i] == 1;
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
    assert!(
        any_truncation,
        "the 200-step TimeLimit boundary must be reported as truncated"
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

#[test]
fn wgpu_resident_checked_continuous_step_rejects_wrong_bytes_without_mutation() {
    assert_eq!(
        <WgpuResidentPendulum as ResidentContinuousEnv>::AUTO_RESET_MODE,
        VectorAutoResetMode::NextStep
    );

    let n = 3usize;
    let mut env = WgpuResidentPendulum::new(n, 41);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());
    let read = |handle| f32::from_bytes(&client.read_one_unchecked(handle)).to_vec();
    let before = read(env.obs_packed_handle());

    let oversized_action = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n + 1]));
    let error = env
        .step_device_checked(oversized_action)
        .expect_err("wrong action byte length must fail before launch");
    assert!(
        error
            .to_string()
            .contains("shape [3, 1] with dtype f32 requires 12 bytes")
            && error.to_string().contains("got 16 bytes"),
        "error must report expected action shape and byte length: {error}"
    );
    assert_eq!(
        read(env.obs_packed_handle()),
        before,
        "rejected action must not advance resident state"
    );
}

#[test]
fn wgpu_resident_typed_continuous_buffers_use_matrix_action_shape() {
    use cubecl::wgpu::WgpuDevice;

    let n = 3usize;
    let mut env = WgpuResidentPendulum::new(n, 43);
    assert_eq!(
        WgpuResidentPendulum::ACTION_LOW_PER_DIM,
        &[WgpuResidentPendulum::ACTION_LOW]
    );
    assert_eq!(
        WgpuResidentPendulum::ACTION_HIGH_PER_DIM,
        &[WgpuResidentPendulum::ACTION_HIGH]
    );
    assert_eq!(
        WgpuResidentPendulum::action_bounds().expect("valid per-dimension action bounds"),
        (
            WgpuResidentPendulum::ACTION_LOW_PER_DIM,
            WgpuResidentPendulum::ACTION_HIGH_PER_DIM
        )
    );
    env.reset();
    let client = WgpuRuntime::client(&Default::default());

    let observation = env
        .obs_packed_buffer()
        .expect("resident observation metadata must match allocation");
    assert_eq!(observation.shape(), &[n, WgpuResidentPendulum::OBS_DIM]);
    assert_eq!(observation.dtype(), DeviceDType::F32);

    // SAFETY: the handle is allocated here by the default WGPU client.
    let action = unsafe {
        CubeClWgpuBuffer::try_from_handle(
            client.create_from_slice(f32::as_bytes(&vec![0.0f32; n])),
            vec![n, WgpuResidentPendulum::ACT_DIM],
            DeviceDType::F32,
            WgpuDevice::default(),
        )
    }
    .expect("typed continuous action");
    let step = env.step_buffer(action).expect("typed resident step");
    assert_eq!(step.device(), env.device());
    assert_eq!(step.num_envs(), n);
    assert_eq!(step.auto_reset_mode(), VectorAutoResetMode::NextStep);
    assert_eq!(step.reward_buffer().unwrap().shape(), &[n]);
    assert_eq!(
        step.observation_buffer().unwrap().shape(),
        &[n, WgpuResidentPendulum::OBS_DIM]
    );
    assert_eq!(
        step.final_observation_buffer().unwrap().shape(),
        &[n, WgpuResidentPendulum::OBS_DIM]
    );
    assert_eq!(step.infos().num_envs(), n);
    assert!(step.infos().is_empty());
    assert_eq!(step.final_infos().num_envs(), n);
    assert!(step.final_infos().is_empty());
}
