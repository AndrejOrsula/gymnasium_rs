//! `WgpuResidentFlappy` end-to-end (feature `cubecl-wgpu`): the resident *image* env steps and
//! renders fully on-device (gravity/flap physics, collision termination, dense survival reward,
//! on-device NextStep autoreset via an in-kernel PRNG) through the [`ResidentPixelEnv`] trait. It
//! renders a SINGLE honest frame per step (RENDER_C = 1) — no baked velocity. Only under
//! `--features cubecl-wgpu`.
#![cfg(feature = "cubecl-wgpu")]

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::WgpuRuntime;
use gymnasium_core::{CubeClWgpuBuffer, DeviceDType, GymnasiumResult};
use gymnasium_envs::{ResidentPixelEnv, WgpuResidentFlappy};

const C: usize = <WgpuResidentFlappy as ResidentPixelEnv>::RENDER_C;
const H: usize = <WgpuResidentFlappy as ResidentPixelEnv>::RENDER_H;
const W: usize = <WgpuResidentFlappy as ResidentPixelEnv>::RENDER_W;

/// The `[N, C, H, W]` render as a raw handle to read back, taken through the typed lease that is
/// now the only door onto it.
fn render_handle(env: &WgpuResidentFlappy) -> Handle {
    env.render_packed_buffer()
        .expect("resident render lease metadata must match its allocation")
        .into_handle()
}

/// A typed `[N]` `u32` action lease over freshly uploaded host values.
fn action(client: &ComputeClient<WgpuRuntime>, values: &[u32]) -> CubeClWgpuBuffer {
    use cubecl::wgpu::WgpuDevice;

    // SAFETY: the handle is allocated here by the default WGPU client, whose selector is
    // `WgpuDevice::default()`.
    unsafe {
        CubeClWgpuBuffer::try_from_handle(
            client.create_from_slice(u32::as_bytes(values)),
            vec![values.len()],
            DeviceDType::U32,
            WgpuDevice::default(),
        )
    }
    .expect("typed pixel action")
}

/// Read a typed device lease back to the host as raw bytes.
fn lease_bytes(lease: GymnasiumResult<CubeClWgpuBuffer>) -> Vec<u8> {
    let client = WgpuRuntime::client(&Default::default());
    client
        .read_one_unchecked(
            lease
                .expect("device lease metadata must match its allocation")
                .into_handle(),
        )
        .to_vec()
}

#[test]
fn wgpu_resident_flappy_steps_terminates_autoresets() {
    let n = 16usize;
    let mut env = WgpuResidentFlappy::new(n, 42);
    assert_eq!(env.num_envs(), n);
    env.reset_env();
    let client = WgpuRuntime::client(&Default::default());

    // No-flap: gravity pulls the bird into the floor within a few steps → crash → autoreset.
    let k = 120usize;
    let mut any_term = false;
    let mut any_reset = false;
    for step_index in 0..k {
        let step = env
            .step_device(action(&client, &vec![0u32; n]))
            .expect("typed resident step");
        if step_index == 0 {
            assert_eq!(step.num_envs(), n);
            assert_eq!(step.observation_buffer().unwrap().shape(), &[n, C, H, W]);
            assert_eq!(
                step.final_observation_buffer().unwrap().shape(),
                &[n, C, H, W]
            );
            assert!(step.infos().is_empty());
            assert!(step.final_infos().is_empty());
        }
        let reward = f32::from_bytes(&lease_bytes(step.reward_buffer())).to_vec();
        let term = u32::from_bytes(&lease_bytes(step.terminated_buffer())).to_vec();
        let trunc = u32::from_bytes(&lease_bytes(step.truncated_buffer())).to_vec();
        let first = u32::from_bytes(&lease_bytes(step.first_buffer())).to_vec();
        assert!(
            trunc.iter().all(|&flag| flag == 0),
            "Flappy has no TimeLimit truncation"
        );
        assert_eq!(reward.len(), n);
        for i in 0..n {
            // Dense survival reward: reset steps score 0, every other (live) step scores 1.
            if first[i] == 1 {
                assert_eq!(reward[i], 0.0, "reset step lane {i}: reward must be 0");
                any_reset = true;
            } else {
                assert_eq!(reward[i], 1.0, "live step lane {i}: reward must be 1");
            }
            // A reset step never also reports termination (mutually exclusive branches).
            if first[i] == 1 {
                assert_eq!(term[i], 0, "reset step lane {i} must not report terminated");
            }
            if term[i] == 1 {
                any_term = true;
            }
        }
    }
    assert!(
        any_term,
        "no-flap gravity must crash some lane into the floor"
    );
    assert!(
        any_reset,
        "a crashed lane must autoreset on-device (first=1)"
    );
    println!(
        "WgpuResidentFlappy: {k}x{n} on-device steps, terminations + on-device autoresets observed"
    );
}

#[test]
fn wgpu_resident_flappy_render_shape_and_motion() {
    let n = 4usize;
    let mut env = WgpuResidentFlappy::new(n, 1);
    env.reset_env();
    let client = WgpuRuntime::client(&Default::default());
    let read = |handle| f32::from_bytes(&client.read_one_unchecked(handle)).to_vec();

    let img0 = read(render_handle(&env));
    assert_eq!(img0.len(), n * C * H * W, "render is [N, 1, 16, 16]");
    assert!(
        img0.iter().any(|&v| v > 0.5),
        "render must light some pixels (bird + pipe)"
    );
    assert!(
        img0.iter().all(|&v| (0.0..=1.0).contains(&v)),
        "render values must be in [0, 1]"
    );

    // A few no-flap steps: the bird falls and the pipe scrolls, so the frame must change.
    for _ in 0..4 {
        let _ = env
            .step_device(action(&client, &vec![0u32; n]))
            .expect("typed resident step");
    }
    let img1 = read(render_handle(&env));
    assert!(
        img0 != img1,
        "render must change as the bird falls / pipe scrolls"
    );
    println!(
        "WgpuResidentFlappy render: {n}x{C}x{H}x{W} single honest frame; changes under motion"
    );
}

/// The resident kernels tile across a `CubeCount` grid, so `num_envs` may exceed one workgroup.
/// N = 2048 forces tiling: every lane — including the last — must init, render and step.
#[test]
fn wgpu_resident_flappy_tiles_beyond_one_workgroup() {
    let n = 2048usize;
    let mut env = WgpuResidentFlappy::new(n, 5);
    env.reset_env();
    let client = WgpuRuntime::client(&Default::default());

    let img = f32::from_bytes(&client.read_one_unchecked(render_handle(&env))).to_vec();
    assert_eq!(img.len(), n * C * H * W);
    let last = &img[(n - 1) * C * H * W..];
    assert!(
        last.iter().any(|&v| v > 0.5),
        "the last tiled lane must render"
    );

    // Right after reset every lane is live, so step 0 scores reward 1 on all N tiled lanes.
    let step = env
        .step_device(action(&client, &vec![0u32; n]))
        .expect("typed resident step");
    let reward = f32::from_bytes(&lease_bytes(step.reward_buffer())).to_vec();
    assert!(
        reward.iter().all(|&r| r == 1.0),
        "all {n} tiled lanes must step live on step 0"
    );
    println!(
        "WgpuResidentFlappy tiled: {n} lanes (> 1 workgroup) rendered + stepped across a CubeCount grid"
    );
}
