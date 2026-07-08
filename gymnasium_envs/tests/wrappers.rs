//! Integration coverage for the stateful [`NormalizeObservation`] wrapper over a real env.

use gymnasium_core::backend::TensorLike;
use gymnasium_core::env::Env;
use gymnasium_core::wrappers::{normalize::NormalizeObservation, WrappedEnv};
use gymnasium_envs::{CartPoleConfig, CartPoleEnv};

fn cartpole() -> WrappedEnv<CartPoleEnv> {
    WrappedEnv::new(CartPoleEnv::new(CartPoleConfig::default().with_seed(0)).unwrap())
}

/// Reset, then drive `actions` (resetting on episode end), returning the final observation.
fn drive(mut env: WrappedEnv<CartPoleEnv>, actions: &[usize]) -> Vec<f32> {
    env.reset().unwrap();
    let mut last = Vec::new();
    for &action in actions {
        let step = env.step(CartPoleEnv::action(action).unwrap()).unwrap();
        last = step.observation.as_slice().unwrap().to_vec();
        if step.terminated || step.truncated {
            env.reset().unwrap();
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
