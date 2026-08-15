//! GPU-resident collection vs CPU scalar collection, swept over N (the parallel-env count).
//!
//! This locates the crossover the wedge exists for. CPU collection steps N envs SERIALLY per
//! collection step (as `run_vectorized` does), so its cost is ~linear in N. The GPU-resident
//! env steps all N lanes in one launch and keeps state device-resident. Small N → GPU overhead
//! dominates (CPU wins); large N → the CPU serial tax should let the GPU win. For CartPole the
//! physics is trivially cheap, so this is the honest test of whether massive parallelism alone
//! tips it.
//!
//! # What each timed region contains (measurement contract)
//!
//! `gpu_ms` times K steps through the SINGLE public resident door, `step_device`, plus one
//! final obs sync. Since the raw-handle surface was deleted, every `step_device` call pays the
//! door's safety cost as well as the env kernel: per step that is the action-lease metadata
//! check (host), the value-validation kernel launch, and the validation-flag readback — a
//! device→host sync — before the env kernel launches. `gpu_ms` therefore measures the real
//! per-step cost the wedge's consumer (oniro's collector) pays through this door, NOT a
//! "K launches + one sync" pipeline.
//!
//! `val_ms` SEPARATES the validation share from the timed step region: it times K deliberate
//! invalid-action probes (correct shape/dtype/device, out-of-domain value), which run the exact
//! same metadata check, validation kernel, and flag readback, then fail BEFORE the env kernel
//! with resident state unmutated (the door's documented contract). `gpu_ms - val_ms` is the
//! step-compute estimate with validation separated out; the small residual bias is the probe's
//! error formatting vs the valid path's env-kernel enqueue overlap.
//!
//! The final sync (inside `gpu_ms`, after the K steps) is `obs_packed_buffer` — one pack-kernel
//! launch + typed-lease mint (host-side metadata only) + one `[N·OBS_DIM]` read that drains the
//! whole pipeline — the realistic collector cost of reading a reduction/obs at rollout end, NOT
//! `step_k`'s full `[K][N]` readback, which is bandwidth-bound and not what an on-device
//! collector pays.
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

/// Mint an `[N]` u32 action lease with every lane set to `value`, on the default WGPU device.
fn action_lease(n: usize, value: u32) -> CubeClWgpuBuffer {
    let client = WgpuRuntime::client(&Default::default());
    // SAFETY: the handle is allocated here by the default WGPU client, whose selector is the
    // default device the env was built on.
    unsafe {
        CubeClWgpuBuffer::try_from_handle(
            client.create_from_slice(u32::as_bytes(&vec![value; n])),
            vec![n],
            DeviceDType::U32,
            Default::default(),
        )
    }
    .expect("typed pixel action")
}

/// N GPU-resident lanes, K validated `step_device` steps (reusing one action lease, no per-step
/// host upload), then ONE small obs sync. See the module docs for the exact timed contents.
fn gpu_collect(env: &mut WgpuResidentCartPole, action: &CubeClWgpuBuffer, k: usize) -> f64 {
    let client = WgpuRuntime::client(&Default::default());
    let t = Instant::now();
    for _ in 0..k {
        // Drop this step's reward/term/first leases immediately — the state stays resident, so
        // memory is O(N), not O(N·K). The action buffer is reused (its handle is a cheap ref).
        let _ = env
            .step_device(action.clone())
            .expect("typed resident step");
    }
    // One obs read forces the remaining pipeline to finish (reads only [N·OBS_DIM]).
    let obs = env
        .obs_packed_buffer()
        .expect("resident obs lease")
        .into_handle();
    let done = f32::from_bytes(&client.read_one_unchecked(obs)).to_vec();
    black_box(&done);
    t.elapsed().as_secs_f64()
}

/// K validation-only probes: an out-of-domain action (value 2 for CartPole's 2-action space)
/// passes the metadata check, runs the validation kernel, reads the flags back (the same
/// per-step sync a valid step pays), then fails BEFORE the env kernel launch with resident
/// state unmutated. This isolates the single-door validation share of `gpu_ms`.
fn gpu_validation_probe(
    env: &mut WgpuResidentCartPole,
    invalid: &CubeClWgpuBuffer,
    k: usize,
) -> f64 {
    let t = Instant::now();
    for _ in 0..k {
        let result = env.step_device(invalid.clone());
        assert!(
            result.is_err(),
            "the out-of-domain probe action must fail validation"
        );
        black_box(&result);
    }
    t.elapsed().as_secs_f64()
}

fn main() {
    let k = 50usize;

    // Warm up JIT + autotune (GPU: env, validation, and pack kernels) and caches (CPU)
    // before timing.
    {
        let mut warm = WgpuResidentCartPole::new(1024, 0);
        warm.reset();
        let act = action_lease(1024, 1);
        let bad = action_lease(1024, 2);
        let _ = gpu_collect(&mut warm, &act, 5);
        let _ = gpu_validation_probe(&mut warm, &bad, 5);
    }
    let _ = cpu_collect(1024, 5);

    println!(
        "CartPole collection: {k} steps/rollout — CPU serial N-env vs GPU-resident single door"
    );
    println!(
        "{:>9} {:>11} {:>11} {:>11} {:>9}  {:>13} {:>13}",
        "N", "cpu_ms", "gpu_ms", "val_ms", "gpu/cpu", "cpu_Mstep/s", "gpu_Mstep/s"
    );
    for &n in &[256usize, 1024, 4096, 16_384, 65_536, 262_144] {
        let cpu = cpu_collect(n, k);
        let mut env = WgpuResidentCartPole::new(n, 0);
        env.reset();
        let action = action_lease(n, 1);
        let gpu = gpu_collect(&mut env, &action, k);
        // Probe AFTER the timed rollout on the same env: validation failures leave resident
        // state unmutated, so ordering does not matter for correctness — only for JIT warmth,
        // which the warmup above already covers.
        let invalid = action_lease(n, 2);
        let val = gpu_validation_probe(&mut env, &invalid, k);
        let steps = (n * k) as f64;
        println!(
            "{:>9} {:>11.2} {:>11.2} {:>11.2} {:>9.2}  {:>13.2} {:>13.2}",
            n,
            cpu * 1e3,
            gpu * 1e3,
            val * 1e3,
            gpu / cpu,
            steps / cpu / 1e6,
            steps / gpu / 1e6,
        );
    }
    println!(
        "(gpu_ms = K validated steps through the single step_device door — each pays the \
         action-validation kernel + flag readback sync — plus one final obs sync; val_ms \
         isolates that per-step validation share via the invalid-action Err probe, so \
         gpu_ms - val_ms estimates step compute with validation separated. CPU is \
         single-threaded serial, matching run_vectorized; CartPole physics is trivial, so this \
         is the parallelism-vs-serial crossover under the door's real safety cost.)"
    );
}
