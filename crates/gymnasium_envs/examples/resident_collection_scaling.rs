//! Resident collection vs CPU scalar collection, swept over N (the parallel-env count), on every
//! enabled CubeCL runtime: WGPU (`cubecl-wgpu`) and CubeCL CPU (`cubecl-cpu`).
//!
//! This locates the crossover the wedge exists for. CPU scalar collection steps N envs SERIALLY
//! per collection step (as `run_vectorized` does), so its cost is ~linear in N. A resident env
//! steps all N lanes in one launch and keeps state device-resident: on WGPU the lanes run on the
//! GPU; on CubeCL CPU the same kernel, JIT-compiled through MLIR/LLVM, runs one worker thread
//! per host core. Small N → launch overhead dominates (scalar wins); large N → the serial tax
//! should let the resident runtime win. For CartPole the physics is trivially cheap, so this is
//! the honest test of whether parallelism alone tips it.
//!
//! # What each timed region contains (measurement contract)
//!
//! `dev_ms` times K steps through the checked public resident door, `step_device`, plus one
//! final obs sync. Every `step_device` call pays the door's safety cost as well as the env
//! kernel: per step that is the action-lease metadata check (host), the value-validation kernel
//! launch, and the validation-flag readback — a device→host sync — before the env kernel
//! launches. `dev_ms` therefore measures the real per-step cost the wedge's consumer (oniro's
//! collector) pays through this door, NOT a "K launches + one sync" pipeline.
//!
//! `val_ms` SEPARATES the validation share from the timed step region: it times K deliberate
//! invalid-action probes (correct shape/dtype/device, out-of-domain value), which run the exact
//! same metadata check, validation kernel, and flag readback, then fail BEFORE the env kernel
//! with resident state unmutated (the door's documented contract). `dev_ms - val_ms` is the
//! step-compute estimate with validation separated out; the small residual bias is the probe's
//! error formatting vs the valid path's env-kernel enqueue overlap.
//!
//! `raw_ms` times the same K steps through `step_device_unchecked` (no validation launch and no
//! readback) plus the same final sync: K pipelined launches, the cost a caller pays when it
//! proves its actions valid itself.
//!
//! The final sync (inside `dev_ms` and `raw_ms`, after the K steps) is `obs_packed_buffer` — one
//! pack-kernel launch + typed-lease mint (host-side metadata only) + one `[N·OBS_DIM]` read that
//! drains the whole pipeline — the realistic collector cost of reading a reduction/obs at rollout
//! end, NOT `step_k`'s full `[K][N]` readback, which is bandwidth-bound and not what an
//! on-device collector pays.
//!
//! A second sweep repeats the comparison for Pendulum, a state-only family: the resident step
//! publishes its `[N, 3]` state observation and renders nothing, so it isolates the stepping
//! cost from CartPole's per-step `[N, 2, 16, 16]` pixel render. The scalar baseline renders
//! nothing either, which makes the Pendulum sweep the like-for-like stepping comparison.
//!
//! Run: `cargo run -p gymnasium_envs --features cubecl-wgpu,cubecl-cpu --example
//! resident_collection_scaling --release [-- --runtime cpu|wgpu]`. Without `--runtime`, every
//! enabled runtime is measured in turn.

#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
mod sweep {
    use cubecl::prelude::*;
    use gymnasium_core::{CubeClBackend, CubeClBuffer, DeviceDType, Env};
    use gymnasium_envs::{
        CartPoleConfig, CartPoleEnv, PendulumConfig, PendulumEnv, ResidentCartPole,
        ResidentContinuousEnv, ResidentPendulum, ResidentPixelEnv,
    };
    use std::hint::black_box;
    use std::time::Instant;

    const K: usize = 50;
    const LANES: [usize; 6] = [256, 1024, 4096, 16_384, 65_536, 262_144];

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

    /// Mint an `[N]` u32 action lease with every lane set to `value`, on `R`'s default device.
    fn action_lease<R: CubeClBackend>(n: usize, value: u32) -> CubeClBuffer<R> {
        let client = R::client(&Default::default());
        // SAFETY: the handle is allocated here by the default client of `R`, whose selector is
        // the default device the env was built on.
        unsafe {
            CubeClBuffer::<R>::try_from_handle(
                client.create_from_slice(u32::as_bytes(&vec![value; n])),
                vec![n],
                DeviceDType::U32,
                Default::default(),
            )
        }
        .expect("typed pixel action")
    }

    /// Drain the pipeline with ONE small obs read (`[N·OBS_DIM]`).
    fn sync<R: CubeClBackend>(env: &ResidentCartPole<R>) {
        let client = R::client(&Default::default());
        let obs = env
            .obs_packed_buffer()
            .expect("resident obs lease")
            .into_handle();
        let done = f32::from_bytes(&client.read_one_unchecked(obs)).to_vec();
        black_box(&done);
    }

    /// N resident lanes, K validated `step_device` steps (reusing one action lease, no per-step
    /// host upload), then ONE small obs sync. See the module docs for the exact timed contents.
    fn checked_collect<R: CubeClBackend>(
        env: &mut ResidentCartPole<R>,
        action: &CubeClBuffer<R>,
        k: usize,
    ) -> f64 {
        let t = Instant::now();
        for _ in 0..k {
            // Drop this step's reward/term/first leases immediately — the state stays resident,
            // so memory is O(N), not O(N·K). The action buffer is reused (a cheap handle ref).
            let _ = env
                .step_device(action.clone())
                .expect("typed resident step");
        }
        sync(env);
        t.elapsed().as_secs_f64()
    }

    /// The same K steps through the unchecked door: no validation launch, no readback.
    fn unchecked_collect<R: CubeClBackend>(
        env: &mut ResidentCartPole<R>,
        action: &CubeClBuffer<R>,
        k: usize,
    ) -> f64 {
        let t = Instant::now();
        for _ in 0..k {
            // SAFETY: `action` is a default-device `[N]` u32 lease allocated by `action_lease`
            // with every lane 1 (inside CartPole's `[0, 2)`), not aliased by the env, and kept
            // alive by the caller until after the final sync below has submitted every step.
            let _ = unsafe {
                env.step_device_unchecked(action.clone())
                    .expect("unchecked resident step")
            };
        }
        sync(env);
        t.elapsed().as_secs_f64()
    }

    /// K validation-only probes: an out-of-domain action (value 2 for CartPole's 2-action
    /// space) passes the metadata check, runs the validation kernel, reads the flags back (the
    /// same per-step sync a valid step pays), then fails BEFORE the env kernel launch with
    /// resident state unmutated. This isolates the checked door's validation share of `dev_ms`.
    fn validation_probe<R: CubeClBackend>(
        env: &mut ResidentCartPole<R>,
        invalid: &CubeClBuffer<R>,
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

    pub fn run<R: CubeClBackend>() {
        // Warm up JIT + autotune (env, validation, and pack kernels) and caches before timing.
        {
            let mut warm = ResidentCartPole::<R>::new(1024, 0);
            warm.reset();
            let act = action_lease::<R>(1024, 1);
            let bad = action_lease::<R>(1024, 2);
            let _ = checked_collect(&mut warm, &act, 5);
            let _ = unchecked_collect(&mut warm, &act, 5);
            let _ = validation_probe(&mut warm, &bad, 5);
        }
        let _ = cpu_collect(1024, 5);

        println!(
            "CartPole collection on {}: {K} steps/rollout — CPU serial N-env vs resident",
            R::LABEL
        );
        println!(
            "{:>9} {:>11} {:>11} {:>11} {:>11} {:>9}  {:>13} {:>13} {:>13}",
            "N",
            "cpu_ms",
            "dev_ms",
            "val_ms",
            "raw_ms",
            "dev/cpu",
            "cpu_Mstep/s",
            "dev_Mstep/s",
            "raw_Mstep/s"
        );
        for n in LANES {
            let cpu = cpu_collect(n, K);
            let mut env = ResidentCartPole::<R>::new(n, 0);
            env.reset();
            let action = action_lease::<R>(n, 1);
            let checked = checked_collect(&mut env, &action, K);
            let raw = unchecked_collect(&mut env, &action, K);
            // Probe AFTER the timed rollouts on the same env: validation failures leave resident
            // state unmutated, so ordering does not matter for correctness — only for JIT
            // warmth, which the warmup above already covers.
            let invalid = action_lease::<R>(n, 2);
            let val = validation_probe(&mut env, &invalid, K);
            let steps = (n * K) as f64;
            println!(
                "{:>9} {:>11.2} {:>11.2} {:>11.2} {:>11.2} {:>9.2}  {:>13.2} {:>13.2} {:>13.2}",
                n,
                cpu * 1e3,
                checked * 1e3,
                val * 1e3,
                raw * 1e3,
                checked / cpu,
                steps / cpu / 1e6,
                steps / checked / 1e6,
                steps / raw / 1e6,
            );
        }
        println!(
            "(dev_ms = K validated steps through the checked step_device door — each pays the \
             action-validation kernel + flag readback sync — plus one final obs sync; val_ms \
             isolates that per-step validation share via the invalid-action Err probe; raw_ms is \
             the same rollout through step_device_unchecked. CPU is single-threaded serial, \
             matching run_vectorized; CartPole physics is trivial, so this is the \
             parallelism-vs-serial crossover.)\n"
        );
        pendulum::<R>();
    }

    /// N scalar Pendulum envs, K constant-torque steps each, stepped serially. Pendulum never
    /// terminates and K stays below its 200-step truncation, so no lane resets mid-rollout.
    fn pendulum_cpu_collect(n: usize, k: usize) -> f64 {
        let torque = PendulumEnv::action(0.5).unwrap();
        let mut envs: Vec<PendulumEnv> = (0..n)
            .map(|i| {
                let cfg = PendulumConfig {
                    seed: Some(i as u64),
                    ..Default::default()
                };
                let mut e = <PendulumEnv as Env>::new(cfg).unwrap();
                e.reset().unwrap();
                e
            })
            .collect();
        let t = Instant::now();
        for _ in 0..k {
            for e in envs.iter_mut() {
                black_box(e.step(torque.clone()).unwrap());
            }
        }
        black_box(&envs);
        t.elapsed().as_secs_f64()
    }

    /// One `[N, 1]` constant-torque f32 action lease on `R`'s default device.
    fn torque_lease<R: CubeClBackend>(n: usize) -> CubeClBuffer<R> {
        let client = R::client(&Default::default());
        // SAFETY: the handle is allocated here by the default client of `R`, whose selector is
        // the default device the env is built on, and `[n, 1]` f32 describes its bytes.
        unsafe {
            CubeClBuffer::<R>::try_from_handle(
                client.create_from_slice(f32::as_bytes(&vec![0.5; n])),
                vec![n, 1],
                DeviceDType::F32,
                Default::default(),
            )
        }
        .expect("typed torque action")
    }

    /// K resident Pendulum steps (checked or unchecked) plus one final obs sync.
    fn pendulum_collect<R: CubeClBackend>(
        env: &mut ResidentPendulum<R>,
        action: &CubeClBuffer<R>,
        k: usize,
        checked: bool,
    ) -> f64 {
        let client = R::client(&Default::default());
        let t = Instant::now();
        for _ in 0..k {
            let _ = if checked {
                env.step_device(action.clone())
                    .expect("typed resident step")
            } else {
                // SAFETY: `action` is a default-device `[N, 1]` f32 lease from `torque_lease`
                // holding 0.5 (inside Pendulum's `[-2, 2]`), not aliased by the env, and kept
                // alive by the caller until after the final sync below.
                unsafe { env.step_device_unchecked(action.clone()) }.expect("unchecked step")
            };
        }
        let obs = env.obs_packed_buffer().expect("resident obs lease");
        black_box(client.read_one_unchecked(obs.into_handle()));
        t.elapsed().as_secs_f64()
    }

    /// The state-only sweep: Pendulum's resident step renders nothing, like the scalar baseline.
    fn pendulum<R: CubeClBackend>() {
        {
            let mut warm = ResidentPendulum::<R>::new(1024, 0);
            warm.reset();
            let act = torque_lease::<R>(1024);
            let _ = pendulum_collect(&mut warm, &act, 5, true);
            let _ = pendulum_collect(&mut warm, &act, 5, false);
        }
        let _ = pendulum_cpu_collect(1024, 5);

        println!(
            "Pendulum collection on {}: {K} steps/rollout — CPU serial N-env vs resident \
             (state only, no render)",
            R::LABEL
        );
        println!(
            "{:>9} {:>11} {:>11} {:>11} {:>9}  {:>13} {:>13} {:>13}",
            "N",
            "cpu_ms",
            "dev_ms",
            "raw_ms",
            "dev/cpu",
            "cpu_Mstep/s",
            "dev_Mstep/s",
            "raw_Mstep/s"
        );
        for n in LANES {
            let cpu = pendulum_cpu_collect(n, K);
            let mut env = ResidentPendulum::<R>::new(n, 0);
            env.reset();
            let action = torque_lease::<R>(n);
            let checked = pendulum_collect(&mut env, &action, K, true);
            let raw = pendulum_collect(&mut env, &action, K, false);
            let steps = (n * K) as f64;
            println!(
                "{:>9} {:>11.2} {:>11.2} {:>11.2} {:>9.2}  {:>13.2} {:>13.2} {:>13.2}",
                n,
                cpu * 1e3,
                checked * 1e3,
                raw * 1e3,
                checked / cpu,
                steps / cpu / 1e6,
                steps / checked / 1e6,
                steps / raw / 1e6,
            );
        }
        println!();
    }
}

#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let selected = match args.as_slice() {
        [] => None,
        [flag, runtime] if flag == "--runtime" => Some(runtime.as_str()),
        _ => panic!("usage: resident_collection_scaling [--runtime cpu|wgpu]"),
    };
    let wants = |name: &str| selected.is_none_or(|runtime| runtime == name);
    let mut ran = false;
    #[cfg(feature = "cubecl-wgpu")]
    if wants("wgpu") {
        sweep::run::<cubecl::wgpu::WgpuRuntime>();
        ran = true;
    }
    #[cfg(feature = "cubecl-cpu")]
    if wants("cpu") {
        sweep::run::<cubecl::cpu::CpuRuntime>();
        ran = true;
    }
    assert!(ran, "runtime {selected:?} is not enabled in this build");
}

#[cfg(not(any(feature = "cubecl-cpu", feature = "cubecl-wgpu")))]
fn main() {
    eprintln!("resident_collection_scaling needs the cubecl-cpu and/or cubecl-wgpu feature");
}
