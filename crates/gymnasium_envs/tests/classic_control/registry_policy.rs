//! Registry/spec policy: registration of ids + aliases, spec metadata
//! (max-episode-steps time limits, action repeat, reward semantics and range,
//! decision intervals), and the registry-applied TimeLimit boundary.

use gymnasium_core::{Env, Registry, RewardSemantics};
use gymnasium_envs::{
    classic_control::register_all, CartPoleConfig, CartPoleEnv, CartPoleState, MountainCarConfig,
    MountainCarEnv, MountainCarState, PendulumConfig, PendulumEnv, PendulumState, ACROBOT_ID,
    ACROBOT_MAX_EPISODE_STEPS, CART_POLE_ID, CART_POLE_MAX_EPISODE_STEPS,
    MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS, MOUNTAIN_CAR_ID,
    MOUNTAIN_CAR_MAX_EPISODE_STEPS, PENDULUM_ID, PENDULUM_MAX_EPISODE_STEPS,
};
use std::{num::NonZeroU32, time::Duration};

#[test]
fn cart_pole_reward_range_covers_both_reward_configurations() {
    let spec = CartPoleEnv::spec().unwrap();
    let range = spec.reward_range().unwrap();
    let (min, max) = (range.min.unwrap(), range.max.unwrap());

    // The default regime emits 0.0/1.0 while the Sutton–Barto regime emits
    // -1.0/0.0; the declared metadata range must bound every accepted
    // configuration, not only the default one.
    for sutton_barto in [false, true] {
        let mut env = CartPoleEnv::new(
            CartPoleConfig::default()
                .with_sutton_barto_reward(sutton_barto)
                .with_initial_state(CartPoleState::new(2.39, 10.0, 0.0, 0.0)),
        )
        .unwrap();
        env.reset().unwrap();
        let step = env.step(CartPoleEnv::action(1).unwrap()).unwrap();
        assert!(
            step.terminated,
            "the crafted initial state terminates in one step"
        );
        let reward = f64::from(step.reward);
        assert!(
            reward >= min && reward <= max,
            "reward {reward} (sutton_barto = {sutton_barto}) must lie inside the declared \
             range ({min}, {max})"
        );
    }
}

#[test]
fn registry_specs_register_aliases_and_time_limits() {
    let mut registry = Registry::new();
    register_all(&mut registry).unwrap();

    assert!(registry.contains(CART_POLE_ID));
    assert!(registry.contains("rs/classic_control/cartpole"));
    assert!(registry.contains(MOUNTAIN_CAR_ID));
    assert!(registry.contains("rs/classic_control/mountaincar"));
    assert!(registry.contains(MOUNTAIN_CAR_CONTINUOUS_ID));
    assert!(registry.contains("rs/classic_control/mountaincarcontinuous"));
    assert!(registry.contains(ACROBOT_ID));
    assert!(registry.contains(PENDULUM_ID));
    assert_eq!(
        registry.spec(ACROBOT_ID).unwrap().max_episode_steps(),
        Some(ACROBOT_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry.spec(CART_POLE_ID).unwrap().max_episode_steps(),
        Some(CART_POLE_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry.spec(MOUNTAIN_CAR_ID).unwrap().max_episode_steps(),
        Some(MOUNTAIN_CAR_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry.spec(PENDULUM_ID).unwrap().max_episode_steps(),
        Some(PENDULUM_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry
            .spec(MOUNTAIN_CAR_CONTINUOUS_ID)
            .unwrap()
            .max_episode_steps(),
        Some(MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS),
    );
    for env_id in [
        ACROBOT_ID,
        CART_POLE_ID,
        MOUNTAIN_CAR_ID,
        MOUNTAIN_CAR_CONTINUOUS_ID,
        PENDULUM_ID,
    ] {
        let spec = registry.spec(env_id).unwrap();
        assert_eq!(spec.action_repeat(), Some(NonZeroU32::MIN));
        assert_eq!(spec.reward_semantics(), Some(RewardSemantics::Event));
    }
    assert_eq!(
        registry.spec(CART_POLE_ID).unwrap().decision_interval(),
        Some(Duration::from_millis(20)),
    );
    assert_eq!(
        registry.spec(ACROBOT_ID).unwrap().decision_interval(),
        Some(Duration::from_millis(200)),
    );
    assert_eq!(
        registry.spec(PENDULUM_ID).unwrap().decision_interval(),
        Some(Duration::from_millis(50)),
    );
    assert_eq!(
        registry.spec(MOUNTAIN_CAR_ID).unwrap().decision_interval(),
        None,
    );
    assert_eq!(
        registry
            .spec(MOUNTAIN_CAR_CONTINUOUS_ID)
            .unwrap()
            .decision_interval(),
        None,
    );

    let mut env = registry
        .make::<MountainCarEnv>(
            MOUNTAIN_CAR_ID,
            MountainCarConfig::default().with_initial_state(MountainCarState::new(-0.5, 0.0)),
        )
        .unwrap();
    env.reset().unwrap();

    for step_index in 1..=MOUNTAIN_CAR_MAX_EPISODE_STEPS {
        let step = env.step(MountainCarEnv::action(1).unwrap()).unwrap();
        assert_eq!(step.truncated, step_index == MOUNTAIN_CAR_MAX_EPISODE_STEPS);
    }

    // Pendulum never terminates, so the registry's TimeLimit wrapper is the
    // only episode boundary — it must truncate at exactly 200 steps.
    let mut env = registry
        .make::<PendulumEnv>(
            PENDULUM_ID,
            PendulumConfig::default().with_initial_state(PendulumState::new(0.0, 0.0)),
        )
        .unwrap();
    env.reset().unwrap();

    for step_index in 1..=PENDULUM_MAX_EPISODE_STEPS {
        let step = env.step(PendulumEnv::action(0.0).unwrap()).unwrap();
        assert!(!step.terminated);
        assert_eq!(step.truncated, step_index == PENDULUM_MAX_EPISODE_STEPS);
    }
}
