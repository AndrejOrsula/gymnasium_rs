//! Env-level parity for the wgpu (f32) host-state CartPole: `WgpuHostCartPoleVectorEnv` must
//! track the scalar f64 oracle within f32 tolerance (WGSL has no f64). This validates the
//! full generic env — the `WgpuPhysics` step plus the shared host-side orchestration
//! (termination / reward / spaces) reused from the cubecl-cpu path. Only under
//! `--features cubecl-wgpu`.
#![cfg(feature = "cubecl-wgpu")]

use gymnasium_core::{Env, VectorAutoResetMode, VectorEnv, VectorResetOptions};
use gymnasium_envs::{
    CartPoleConfig, CartPoleEnv, CartPoleState, DiscreteAction, Observation,
    WgpuHostCartPoleVectorEnv,
};

const INIT: CartPoleState = CartPoleState::new(0.0, 0.0, 0.05, 0.0);

fn batched_actions(values: &[usize]) -> DiscreteAction {
    let singles: Vec<DiscreteAction> = values
        .iter()
        .map(|&a| CartPoleEnv::action(a).expect("CartPole test action is in range"))
        .collect();
    gymnasium_core::batch_tensors::<usize, DiscreteAction>(singles.iter())
        .expect("single-lane actions form a batched action tensor")
}

fn lane_obs(batched: &Observation, num_envs: usize) -> Vec<Vec<f32>> {
    gymnasium_core::split_batched_tensor::<f32, Observation>(batched, num_envs, &[4])
        .expect("batched observations split into lanes")
        .iter()
        .map(|o| {
            o.as_slice_memory_order()
                .expect("lane observation is contiguous")
                .to_vec()
        })
        .collect()
}

#[test]
fn wgpu_cart_pole_matches_scalar_within_f32_tol() {
    let cfg = CartPoleConfig::default().with_initial_state(INIT);
    let mut env = WgpuHostCartPoleVectorEnv::new(cfg.clone(), 1, VectorAutoResetMode::Disabled)
        .expect("construct the one-lane wgpu CartPole environment");
    let mut scalar = <CartPoleEnv as Env>::new(cfg).expect("construct the scalar CartPole oracle");
    env.reset(VectorResetOptions::new())
        .expect("reset the wgpu CartPole environment");
    scalar.reset().expect("reset the scalar CartPole oracle");

    // Push right for a bounded pre-termination window (INIT needs ~100+ steps to cross the
    // 2.4 threshold, so 30 stays safely below it). Compare within f32 tolerance — chaotic
    // long-horizon divergence is expected past this window and is not an integrator bug.
    let mut max_err = 0.0f32;
    for i in 0..30usize {
        let s = scalar
            .step(CartPoleEnv::action(1).expect("right CartPole action is in range"))
            .expect("step the scalar CartPole oracle");
        let k = env
            .step(batched_actions(&[1]))
            .expect("step the wgpu CartPole environment");

        let kobs = lane_obs(&k.observations, 1);
        let sobs = s
            .observation
            .as_slice_memory_order()
            .expect("scalar CartPole observation is contiguous");
        for (ka, sa) in kobs[0].iter().zip(sobs) {
            max_err = max_err.max((ka - sa).abs());
        }
        assert_eq!(
            k.terminations[0], s.terminated,
            "step {i}: termination flag must match"
        );
        if s.terminated {
            break;
        }
    }
    println!("WgpuHostCartPoleVectorEnv vs scalar f64: max obs err = {max_err:.3e} (f32)");
    assert!(
        max_err < 1e-2,
        "wgpu env diverges from the scalar oracle beyond f32 tol: {max_err}"
    );
}
