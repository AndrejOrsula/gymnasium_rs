//! Integration coverage for [`WrappedEnv`] over a real env: the stateful
//! [`NormalizeObservation`] wrapper, and `reset_with` options forwarding.
#![cfg(feature = "ndarray")]

use gymnasium_core::backend::TensorLike;
use gymnasium_core::env::{Env, ResetOptions};
use gymnasium_core::wrappers::WrappedEnv;
use gymnasium_core::wrappers::normalize::NormalizeObservation;
use gymnasium_envs::{CartPoleConfig, CartPoleEnv};

fn cartpole() -> WrappedEnv<CartPoleEnv> {
    WrappedEnv::new(
        CartPoleEnv::new(CartPoleConfig::default().with_seed(0))
            .expect("default CartPole config constructs"),
    )
}

/// Reset, then drive `actions` (resetting on episode end), returning the final observation.
fn drive(mut env: WrappedEnv<CartPoleEnv>, actions: &[usize]) -> Vec<f32> {
    env.reset().expect("CartPole reset succeeds");
    let mut last = Vec::new();
    for &action in actions {
        let step = env
            .step(CartPoleEnv::action(action).expect("CartPole action is valid"))
            .expect("CartPole step succeeds");
        last = step
            .observation
            .to_vec()
            .expect("CartPole observation converts to a vector");
        if step.terminated || step.truncated {
            env.reset()
                .expect("CartPole reset after episode end succeeds");
        }
    }
    last
}

#[test]
fn normalize_observation_transforms_and_bounds_cartpole_obs() {
    let actions: Vec<usize> = (0..300).map(|t| usize::from(t % 2 == 0)).collect();

    // Same seed + same actions → identical underlying trajectory; the only difference is the
    // normalizing wrapper, so a divergence in the final observation is the wrapper's transform.
    let raw = drive(cartpole(), &actions);
    let normalized = drive(
        cartpole().with_wrapper(NormalizeObservation::<CartPoleEnv>::new()),
        &actions,
    );

    assert!(
        normalized.iter().all(|x| x.is_finite()),
        "normalized observation must stay finite: {normalized:?}"
    );
    // Raw CartPole angular velocity in particular ranges far past unit scale; normalization pulls
    // every component onto a common few-standard-deviations band.
    assert!(
        normalized.iter().all(|x| x.abs() < 10.0),
        "normalized observation must be bounded to a few std: {normalized:?}"
    );
    assert_ne!(
        raw, normalized,
        "the normalizer must actually transform the observation"
    );
}

#[test]
fn wrapped_env_reset_with_forwards_options_to_inner_env() {
    let mut baseline = CartPoleEnv::new(CartPoleConfig::default().with_seed(42))
        .expect("baseline CartPole config constructs");
    baseline.reset().expect("baseline CartPole reset succeeds");
    let baseline_state = baseline.state().expect("baseline state is available");

    let mut wrapped = WrappedEnv::new(
        CartPoleEnv::new(CartPoleConfig::default().with_seed(999))
            .expect("wrapped CartPole config constructs"),
    );
    wrapped.reset().expect("wrapped CartPole reset succeeds");
    assert_ne!(
        wrapped
            .inner()
            .state()
            .expect("wrapped CartPole state is available"),
        baseline_state,
        "sanity check: different construction-time seeds must diverge"
    );

    // If `WrappedEnv` relied on the `Env::reset_with` default (`let _ = options; self.reset()`),
    // this would silently drop the seed and the inner state would stay wherever the previous
    // reset left it, not reproduce `baseline_state`.
    wrapped
        .reset_with(ResetOptions::new().with_seed(42))
        .expect("wrapped CartPole reset forwards options");
    assert_eq!(
        wrapped
            .inner()
            .state()
            .expect("wrapped CartPole state is available after reset"),
        baseline_state,
        "WrappedEnv::reset_with must forward options to the inner env instead of dropping them"
    );
}
