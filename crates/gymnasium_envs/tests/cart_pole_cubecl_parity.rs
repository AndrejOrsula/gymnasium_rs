//! CubeCL CPU host-state CartPole parity tests: the f64 kernel against the scalar env.
//!
//! Every test first runs one kernel in an isolated child process. A host whose JIT faults
//! natively (for example a binary linked by mold 1.0.3, which leaves an LLVM register-allocator
//! constructor null) then fails with a typed message instead of a SIGSEGV that takes down the
//! whole test binary.
#![cfg(feature = "cubecl-cpu")]

use gymnasium_core::{
    CheckOptions, Env, GymnasiumError, VectorAutoResetMode, VectorEnv, VectorResetOptions,
    VectorWorkerStepKind, split_batched_tensor,
};
use gymnasium_envs::{
    CartPoleConfig, CartPoleEnv, CartPoleState, CubeCartPoleVectorEnv, DiscreteAction, Observation,
};
use std::env;
use std::process::Command;
use std::sync::OnceLock;

const INIT: CartPoleState = CartPoleState::new(0.0, 0.0, 0.05, 0.0);
const CUBECL_PROBE_CHILD: &str = "GYMNASIUM_RS_CUBECL_CPU_PROBE_CHILD";

fn require_cubecl_cpu_runtime() {
    static PROBED: OnceLock<()> = OnceLock::new();
    PROBED.get_or_init(|| {
        let output = Command::new(env::current_exe().expect("test executable should resolve"))
            .args([
                "--exact",
                "cubecl_cpu_runtime_probe",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CUBECL_PROBE_CHILD, "1")
            .output()
            .expect("CubeCL CPU probe subprocess should start");
        if !output.status.success() {
            let details = format!(
                "CubeCL CPU JIT probe failed with {}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            panic!("{details}");
        }
    });
}

/// Probe the native CubeCL/MLIR JIT in an isolated process. A host can link the
/// CubeCL toolchain and still crash inside LLVM during first-kernel compilation;
/// isolation keeps that native fault from taking down every unrelated Rust test.
/// This is an internal child entrypoint, not standalone parity evidence.
#[test]
#[ignore = "internal probe child; the parity tests run it in an isolated process"]
fn cubecl_cpu_runtime_probe() {
    assert!(
        env::var_os(CUBECL_PROBE_CHILD).is_some(),
        "internal probe is not standalone evidence; run a named parity test so the isolated child marker is installed"
    );

    let cfg = CartPoleConfig::default().with_initial_state(INIT);
    let mut env = CubeCartPoleVectorEnv::new(cfg, 1, VectorAutoResetMode::Disabled)
        .expect("construct the one-lane CartPole probe");
    env.reset(VectorResetOptions::new())
        .expect("reset the one-lane CartPole probe");
    env.step(batched_actions(&[1]))
        .expect("step the one-lane CartPole probe");
}

fn batched_actions(values: &[usize]) -> DiscreteAction {
    let singles: Vec<DiscreteAction> = values
        .iter()
        .map(|&a| CartPoleEnv::action(a).expect("CartPole test action is in range"))
        .collect();
    gymnasium_core::batch_tensors::<usize, DiscreteAction>(singles.iter())
        .expect("CartPole test actions form a batched tensor")
}

fn lane_obs(batched: &Observation, num_envs: usize) -> Vec<Vec<f32>> {
    split_batched_tensor::<f32, Observation>(batched, num_envs, &[4])
        .expect("batched CartPole observations split into lanes")
        .iter()
        .map(|o| {
            o.as_slice_memory_order()
                .expect("CartPole lane observation is contiguous")
                .to_vec()
        })
        .collect()
}

/// The kernel's f64 physics must track the scalar oracle's f64 physics to <=1e-4
/// across a full trajectory that ends in termination (only divergence: trig ULPs).
#[test]
fn cube_cart_pole_matches_scalar_trajectory_within_1e_4() {
    require_cubecl_cpu_runtime();
    let cfg = CartPoleConfig::default().with_initial_state(INIT);
    let mut kernel = CubeCartPoleVectorEnv::new(cfg.clone(), 1, VectorAutoResetMode::Disabled)
        .expect("construct the CubeCL CartPole vector fixture");
    let mut scalar = <CartPoleEnv as Env>::new(cfg).expect("construct the scalar CartPole oracle");
    kernel
        .reset(VectorResetOptions::new())
        .expect("reset the CartPole test environment");
    scalar.reset().expect("reset the CartPole test environment");

    // Always push right: x grows monotonically and crosses the 2.4 threshold,
    // guaranteeing termination within the horizon.
    let mut terminated = false;
    for i in 0..200usize {
        let s = scalar
            .step(CartPoleEnv::action(1).expect("encode the in-range CartPole test action"))
            .expect("execute the CartPole test transition");
        let k = kernel
            .step(batched_actions(&[1]))
            .expect("execute the CartPole test transition");

        let kobs = lane_obs(&k.observations, 1);
        let sobs = s
            .observation
            .as_slice_memory_order()
            .expect("read the contiguous scalar CartPole observation");
        for (ka, sa) in kobs[0].iter().zip(sobs) {
            assert!(
                (ka - sa).abs() <= 1e-4,
                "step {i}: kernel obs {ka} vs scalar obs {sa}"
            );
        }
        assert_eq!(
            k.terminations[0], s.terminated,
            "step {i}: termination flag"
        );

        if s.terminated {
            terminated = true;
            break;
        }
    }
    assert!(terminated, "trajectory should terminate within 200 steps");
}

/// Distinct per-lane action streams must produce distinct, independently-correct
/// trajectories within one batched kernel launch.
#[test]
fn cube_cart_pole_lanes_are_independent() {
    require_cubecl_cpu_runtime();
    let cfg = CartPoleConfig::default().with_initial_state(INIT);
    let mut kernel = CubeCartPoleVectorEnv::new(cfg.clone(), 3, VectorAutoResetMode::Disabled)
        .expect("construct the CubeCL CartPole vector fixture");
    kernel
        .reset(VectorResetOptions::new())
        .expect("reset the CartPole test environment");
    let mut oracles: Vec<CartPoleEnv> = (0..3)
        .map(|_| {
            let mut e = <CartPoleEnv as Env>::new(cfg.clone())
                .expect("construct the scalar CartPole oracle");
            e.reset().expect("reset the CartPole test environment");
            e
        })
        .collect();

    // Three different action streams; 5 steps from theta=0.05 never terminates.
    let steps = [[1usize, 0, 1], [1, 0, 0], [1, 0, 1], [1, 0, 0], [1, 0, 1]];
    let mut diverged = false;
    for (step_i, actions) in steps.iter().enumerate() {
        let k = kernel
            .step(batched_actions(actions))
            .expect("execute the CartPole test transition");
        let kobs = lane_obs(&k.observations, 3);
        for (w, oracle) in oracles.iter_mut().enumerate() {
            let s = oracle
                .step(
                    CartPoleEnv::action(actions[w])
                        .expect("encode the in-range CartPole test action"),
                )
                .expect("execute the CartPole test transition");
            let sobs = s
                .observation
                .as_slice_memory_order()
                .expect("read the contiguous scalar CartPole observation");
            for (ka, sa) in kobs[w].iter().zip(sobs) {
                assert!(
                    (ka - sa).abs() <= 1e-4,
                    "lane {w} step {step_i}: kernel {ka} vs scalar {sa}"
                );
            }
        }
        if kobs[0] != kobs[1] {
            diverged = true;
        }
    }
    assert!(diverged, "lanes with different actions must diverge");
}

/// Same seed + same actions reproduce bit-for-bit (host RNG + kernel both
/// deterministic). Exact equality, not a tolerance.
#[test]
fn cube_cart_pole_is_run_to_run_deterministic() {
    require_cubecl_cpu_runtime();
    let run = || {
        let cfg = CartPoleConfig::default().with_seed(7);
        let mut env = CubeCartPoleVectorEnv::new(cfg, 4, VectorAutoResetMode::NextStep)
            .expect("construct the CubeCL CartPole vector fixture");
        env.reset(VectorResetOptions::new())
            .expect("reset the CartPole test environment");
        let mut trace: Vec<Vec<f32>> = Vec::new();
        for i in 0usize..30 {
            let acts = vec![i % 2, (i + 1) % 2, 1, 0];
            let k = env
                .step(batched_actions(&acts))
                .expect("execute the CartPole test transition");
            trace.extend(lane_obs(&k.observations, 4));
        }
        trace
    };
    assert_eq!(run(), run());
}

/// NextStep autoreset invariant: the terminal reward+obs are delivered ON
/// the terminating transition at t; the reset is deferred to t+1 (reward 0,
/// auto_reset_mask set) and does not clobber t's emitted values.
#[test]
fn cube_cart_pole_nextstep_autoreset_delivers_terminal_then_reset() {
    require_cubecl_cpu_runtime();
    // x_new = 2.39 + 0.02*1.0 = 2.41 > 2.4 -> terminates in exactly one step.
    let init = CartPoleState::new(2.39, 1.0, 0.0, 0.0);
    let cfg = CartPoleConfig::default().with_initial_state(init);
    let mut env = CubeCartPoleVectorEnv::new(cfg, 1, VectorAutoResetMode::NextStep)
        .expect("construct the CubeCL CartPole vector fixture");
    env.reset(VectorResetOptions::new())
        .expect("reset the CartPole test environment");

    // Step t: the terminating transition.
    let t = env
        .step(batched_actions(&[1]))
        .expect("execute the CartPole test transition");
    assert!(t.terminations[0], "x crosses 2.4 -> terminates at t");
    assert_eq!(t.rewards[0], 1.0, "terminal reward delivered at t");
    assert!(
        t.final_observation_mask[0],
        "final observation captured at t"
    );
    assert!(!t.auto_reset_mask[0], "NextStep defers the reset past t");
    let tobs = lane_obs(&t.observations, 1);
    assert!(
        tobs[0][0] > 2.4,
        "observations at t are the terminal obs (x>2.4)"
    );
    let t_final_obs = lane_obs(
        t.final_observations
            .as_ref()
            .expect("read the terminal step final observations"),
        1,
    );
    assert_eq!(
        t_final_obs[0], tobs[0],
        "NextStep final observation reuses the terminal primary row"
    );

    // Step t+1: the deferred reset, as a placeholder row.
    let r = env
        .step(batched_actions(&[1]))
        .expect("execute the CartPole test transition");
    assert!(r.auto_reset_mask[0], "reset performed at t+1");
    assert_eq!(r.rewards[0], 0.0, "reset row carries reward 0");
    assert!(!r.terminations[0], "reset row is not a termination");
    let robs = lane_obs(&r.observations, 1);
    assert!(
        (robs[0][0] - 2.39).abs() <= 1e-4,
        "reset obs returns to the fixed initial state, got x={}",
        robs[0][0]
    );
}

/// SameStep keeps a distinct terminal row while Disabled publishes that row as
/// both the primary and final observation.
#[test]
fn cube_cart_pole_final_observation_modes_preserve_primary_rows() {
    require_cubecl_cpu_runtime();
    let init = CartPoleState::new(2.39, 1.0, 0.0, 0.0);
    let cfg = CartPoleConfig::default().with_initial_state(init);

    let mut same = CubeCartPoleVectorEnv::new(cfg.clone(), 1, VectorAutoResetMode::SameStep)
        .expect("construct the CubeCL CartPole vector fixture");
    same.reset(VectorResetOptions::new())
        .expect("reset the CartPole test environment");
    let same_step = same
        .step(batched_actions(&[1]))
        .expect("execute the CartPole test transition");
    assert!(same_step.final_observation_mask[0]);
    assert!(same_step.auto_reset_mask[0]);
    let same_primary = lane_obs(&same_step.observations, 1);
    let same_final = lane_obs(
        same_step
            .final_observations
            .as_ref()
            .expect("read the terminal step final observations"),
        1,
    );
    assert!((same_primary[0][0] - 2.39).abs() <= 1e-4);
    assert!(same_final[0][0] > 2.4);
    assert_ne!(same_primary[0], same_final[0]);

    let mut disabled = CubeCartPoleVectorEnv::new(cfg, 1, VectorAutoResetMode::Disabled)
        .expect("construct the CubeCL CartPole vector fixture");
    disabled
        .reset(VectorResetOptions::new())
        .expect("reset the CartPole test environment");
    let disabled_step = disabled
        .step(batched_actions(&[1]))
        .expect("execute the CartPole test transition");
    assert!(disabled_step.final_observation_mask[0]);
    assert!(!disabled_step.auto_reset_mask[0]);
    let disabled_primary = lane_obs(&disabled_step.observations, 1);
    let disabled_final = lane_obs(
        disabled_step
            .final_observations
            .as_ref()
            .expect("read the terminal step final observations"),
        1,
    );
    assert_eq!(
        disabled_primary[0], disabled_final[0],
        "Disabled final observation reuses the terminal primary row"
    );
}

/// Trait-conformance: the core strict checker must pass for every auto-reset mode.
#[test]
fn cube_cart_pole_passes_strict_vector_checker() {
    require_cubecl_cpu_runtime();
    for mode in [
        VectorAutoResetMode::NextStep,
        VectorAutoResetMode::SameStep,
        VectorAutoResetMode::Disabled,
    ] {
        let cfg = CartPoleConfig::default().with_seed(7);
        let mut env = CubeCartPoleVectorEnv::new(cfg, 2, mode)
            .expect("construct the CubeCL CartPole vector fixture");
        let report =
            gymnasium_core::check_vector_env(&mut env, CheckOptions::strict().with_seed(1))
                .expect("run the strict CartPole vector checker");
        assert!(report.is_ok(), "mode {mode:?}: {:?}", report.issues());
    }
}

/// num_envs (100) exceeds CARTPOLE_CUBE_BLOCK (64), forcing a multi-cube grid.
/// Every lane must execute: all share INIT + the same action, so each must match
/// the scalar step (a non-executed lane would read stale `empty()` memory).
#[test]
fn cube_cart_pole_tiles_large_num_envs_across_cubes() {
    require_cubecl_cpu_runtime();
    let n = 100;
    let cfg = CartPoleConfig::default().with_initial_state(INIT);
    let mut kernel = CubeCartPoleVectorEnv::new(cfg.clone(), n, VectorAutoResetMode::Disabled)
        .expect("construct the CubeCL CartPole vector fixture");
    kernel
        .reset(VectorResetOptions::new())
        .expect("reset the CartPole test environment");
    let mut scalar = <CartPoleEnv as Env>::new(cfg).expect("construct the scalar CartPole oracle");
    scalar.reset().expect("reset the CartPole test environment");

    let k = kernel
        .step(batched_actions(&vec![1usize; n]))
        .expect("execute the CartPole test transition");
    let s = scalar
        .step(CartPoleEnv::action(1).expect("encode the in-range CartPole test action"))
        .expect("execute the CartPole test transition");
    let sobs = s
        .observation
        .as_slice_memory_order()
        .expect("read the contiguous scalar CartPole observation");
    for (w, lane) in lane_obs(&k.observations, n).iter().enumerate() {
        for (ka, sa) in lane.iter().zip(sobs) {
            assert!(
                (ka - sa).abs() <= 1e-4,
                "lane {w} not executed / wrong: {ka} vs {sa}"
            );
        }
    }
}

/// The classified per-worker step kinds match the contract at termination:
/// NextStep -> terminating step is a Transition, the t+1 row is NextStepAutoReset;
/// SameStep -> the terminating step itself is a SameStepAutoReset.
#[test]
fn cube_cart_pole_termination_worker_step_kinds() {
    require_cubecl_cpu_runtime();
    let init = CartPoleState::new(2.39, 1.0, 0.0, 0.0); // terminates in one step

    let cfg = CartPoleConfig::default().with_initial_state(init);
    let mut env = CubeCartPoleVectorEnv::new(cfg, 2, VectorAutoResetMode::NextStep)
        .expect("construct the CubeCL CartPole vector fixture");
    env.reset(VectorResetOptions::new())
        .expect("reset the CartPole test environment");
    let t = env
        .step(batched_actions(&[1, 1]))
        .expect("execute the CartPole test transition");
    t.validate_worker_lengths(2)
        .expect("validate the CartPole worker result lengths");
    for w in 0..2 {
        assert_eq!(
            t.worker_step(w)
                .expect("read the CartPole worker step result")
                .kind(),
            VectorWorkerStepKind::Transition
        );
    }
    let r = env
        .step(batched_actions(&[1, 1]))
        .expect("execute the CartPole test transition");
    r.validate_worker_lengths(2)
        .expect("validate the CartPole worker result lengths");
    for w in 0..2 {
        assert_eq!(
            r.worker_step(w)
                .expect("read the CartPole worker step result")
                .kind(),
            VectorWorkerStepKind::NextStepAutoReset
        );
    }

    let cfg = CartPoleConfig::default().with_initial_state(init);
    let mut same = CubeCartPoleVectorEnv::new(cfg, 2, VectorAutoResetMode::SameStep)
        .expect("construct the CubeCL CartPole vector fixture");
    same.reset(VectorResetOptions::new())
        .expect("reset the CartPole test environment");
    let st = same
        .step(batched_actions(&[1, 1]))
        .expect("execute the CartPole test transition");
    st.validate_worker_lengths(2)
        .expect("validate the CartPole worker result lengths");
    for w in 0..2 {
        assert_eq!(
            st.worker_step(w)
                .expect("read the CartPole worker step result")
                .kind(),
            VectorWorkerStepKind::SameStepAutoReset
        );
    }
}

/// A mask that keeps a lane which was never reset is refused, as in SyncVectorEnv: here an
/// all-false mask before the first reset. After a reset, an all-false mask is a valid no-op.
#[test]
fn cube_cart_pole_rejects_keeping_a_lane_that_was_never_reset() {
    let cfg = CartPoleConfig::default().with_seed(1);
    let mut env = CubeCartPoleVectorEnv::new(cfg, 2, VectorAutoResetMode::NextStep)
        .expect("construct the CubeCL CartPole vector fixture");
    let result = env.reset(VectorResetOptions::new().with_reset_mask(vec![false, false]));
    let error = result.expect_err("keeping a never-reset lane must be rejected");
    assert!(
        error.to_string().contains("has no cached observation"),
        "{error}"
    );
}

#[test]
fn cube_cart_pole_explicitly_rejects_unsupported_worker_reset_options() {
    let cfg = CartPoleConfig::default().with_seed(1);
    let mut env = CubeCartPoleVectorEnv::new(cfg, 2, VectorAutoResetMode::NextStep)
        .expect("construct the CubeCL CartPole vector fixture");
    let Err(error) = env.reset(VectorResetOptions::new().with_worker_seeds([Some(3), None])) else {
        panic!("CubeCL vector reset options should be rejected")
    };

    match error {
        GymnasiumError::VectorWorkerError {
            operation,
            worker_index,
            source,
        } => {
            assert_eq!(operation, "reset");
            assert_eq!(worker_index, 0);
            assert!(matches!(
                *source,
                GymnasiumError::UnsupportedResetOptions {
                    seed_requested: true,
                    ..
                }
            ));
        }
        error => panic!("expected structured vector worker error, got {error}"),
    }
}
