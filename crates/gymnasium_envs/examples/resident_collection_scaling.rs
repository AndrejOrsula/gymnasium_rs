//! GPU-resident collection vs CPU scalar collection, swept over N (the parallel-env count).
//!
//! This locates the crossover the wedge exists for. CPU collection steps N envs SERIALLY per
//! collection step (as `run_vectorized` does), so its cost is ~linear in N. The GPU-resident
//! env steps all N lanes in one launch and keeps state device-resident, so a K-step rollout
//! costs K launches + ONE host sync regardless of N. Small N → GPU launch overhead dominates
//! (CPU wins); large N → the CPU serial tax should let the GPU win. For CartPole the physics
//! is trivially cheap, so this is the honest test of whether massive parallelism alone tips it.
//!
//! GPU timing is COMPUTE + one final sync (the wedge keeps data resident and reads a single
//! reduction/obs at the end — the realistic collector cost), NOT `step_k`'s full `[K][N]`
//! readback, which is bandwidth-bound and not what an on-device collector pays.
//!
//! Run: `cargo run -p gymnasium_envs --features cubecl-wgpu --example resident_collection_scaling --release`
#![cfg(feature = "cubecl-wgpu")]

use cubecl::prelude::*;
use cubecl::wgpu::WgpuRuntime;
use gymnasium_core::{CubeClWgpuBuffer, DeviceDType, Env};
use gymnasium_envs::{CartPoleConfig, CartPoleEnv, ResidentPixelEnv, WgpuResidentCartPole};
use std::hint::black_box;
use std::time::Instant;

/// N scalar CartPole envs, K steps each, stepped serially (push-right; reset on terminate) —
/// the CPU collection cost `run_vectorized` pays.
fn cpu_collect(n: usize, k: usize) -> f64 {
    let push = CartPoleEnv::action(1).unwrap();
    let mut envs: Vec<CartPoleEnv> = (0..n)
        .map(|i| {
            let cfg = CartPoleConfig {
                seed: Some(i as u64),
                ..Default::default()
            };
            let mut e = <CartPoleEnv as Env>::new(cfg).unwrap();
            e.reset().unwrap();
            e
        })
        .collect();
    let t = Instant::now();
    for _ in 0..k {
        for e in envs.iter_mut() {
            let s = e.step(push.clone()).unwrap();
            if s.terminated {
                e.reset().unwrap();
            }
        }
    }
    black_box(&envs);
    t.elapsed().as_secs_f64()
}

/// N GPU-resident lanes, K on-device steps (reusing one action lease, no per-step host
/// upload), then ONE small sync — the wedge's real collection cost (state stays resident).
fn gpu_collect(n: usize, k: usize) -> f64 {
    let mut env = WgpuResidentCartPole::new(n, 0);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());
    // SAFETY: the handle is allocated here by the default WGPU client, whose selector is the
    // default device the env was built on.
    let action = unsafe {
        CubeClWgpuBuffer::try_from_handle(
            client.create_from_slice(u32::as_bytes(&vec![1u32; n])),
            vec![n],
            DeviceDType::U32,
            Default::default(),
        )
    }
    .expect("typed pixel action");
    let t = Instant::now();
    for _ in 0..k {
        // Drop this step's reward/term/first leases immediately — the state stays resident, so
        // memory is O(N), not O(N·K). The action buffer is reused (its handle is a cheap ref).
        let _ = env
            .step_device(action.clone())
            .expect("typed resident step");
    }
    // One host sync forces the whole K-launch pipeline to finish (reads only [N·OBS_DIM]).
    let obs = env
        .obs_packed_buffer()
        .expect("resident obs lease")
        .into_handle();
    let done = f32::from_bytes(&client.read_one_unchecked(obs)).to_vec();
    black_box(&done);
    t.elapsed().as_secs_f64()
}

fn main() {
    let k = 50usize;

    // Warm up JIT + autotune (GPU) and caches (CPU) before timing.
    let _ = gpu_collect(1024, 5);
    let _ = cpu_collect(1024, 5);

    println!(
        "CartPole collection: {k} steps/rollout — CPU serial N-env vs GPU-resident (one sync)"
    );
    println!(
        "{:>9} {:>11} {:>11} {:>9}  {:>13} {:>13}",
        "N", "cpu_ms", "gpu_ms", "gpu/cpu", "cpu_Mstep/s", "gpu_Mstep/s"
    );
    for &n in &[256usize, 1024, 4096, 16_384, 65_536, 262_144] {
        let cpu = cpu_collect(n, k);
        let gpu = gpu_collect(n, k);
        let steps = (n * k) as f64;
        println!(
            "{:>9} {:>11.2} {:>11.2} {:>9.2}  {:>13.2} {:>13.2}",
            n,
            cpu * 1e3,
            gpu * 1e3,
            gpu / cpu,
            steps / cpu / 1e6,
            steps / gpu / 1e6,
        );
    }
    println!(
        "(gpu_ms = K on-device steps + one final sync; CPU is single-threaded serial, matching \
         run_vectorized. CartPole physics is trivial, so this is the pure parallelism-vs-serial \
         crossover — a threaded CPU collector would narrow, not close, the large-N gap.)"
    );
}
