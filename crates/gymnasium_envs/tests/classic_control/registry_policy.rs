//! Registry/spec policy: registration of ids + aliases, spec metadata
//! (max-episode-steps time limits, action repeat, reward semantics and range,
//! decision intervals), and the registry-applied TimeLimit boundary.

use gymnasium_core::{Env, Registry, RewardSemantics};
use gymnasium_envs::{
    classic_control::register_all, AcrobotConfig, AcrobotEnv, CartPoleConfig, CartPoleEnv,
    CartPoleState, MountainCarConfig, MountainCarContinuousConfig, MountainCarContinuousEnv,
    MountainCarEnv, MountainCarState, PendulumConfig, PendulumEnv, PendulumState, PointMassConfig,
    PointMassEnv, ACROBOT_ID, ACROBOT_MAX_EPISODE_STEPS, CART_POLE_ID, CART_POLE_MAX_EPISODE_STEPS,
    MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS, MOUNTAIN_CAR_ID,
    MOUNTAIN_CAR_MAX_EPISODE_STEPS, PENDULUM_ID, PENDULUM_MAX_EPISODE_STEPS, POINT_MASS_ID,
    POINT_MASS_MAX_EPISODE_STEPS,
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
fn every_native_spec_reward_range_bounds_the_rewards_the_env_actually_emits() {
    // The CartPole companion above pinned only CartPole. Every other native env
    // declared a reward range that nothing compared against a real reward, so
    // mutation testing (2026-08-19) could rewrite Pendulum's computed
    // `min_reward` arithmetic and MountainCar's `-1.0` bounds with the suite
    // still green. A wrong declared range is not cosmetic: it is the contract
    // consumers clip and normalize against.
    //
    // Each env is driven with a fixed action so the check stays deterministic;
    // the point is that emitted rewards honour the declared metadata, not that
    // any particular trajectory occurs.
    // Rewards are emitted in f32 while the declared range is f64, so the comparison
    // is done in the reward's own precision. Widening first would fail at an exact
    // boundary without any real violation: MountainCarContinuous computes its
    // penalty in f64 as exactly -0.1, narrows it to the f32 reward dtype, and that
    // f32 widens back to -0.10000000149011612, marginally below the declared -0.1.
    // Nothing in the library compares emitted rewards against the range at runtime,
    // but a consumer that does should compare in f32 for the same reason.
    fn assert_within(env_id: &str, reward: f32, min: f64, max: f64, step: usize) {
        let (min, max) = (min as f32, max as f32);
        assert!(
            reward >= min && reward <= max,
            "{env_id} reward {reward} at step {step} must lie inside the declared \
             range ({min}, {max})"
        );
    }

    const STEPS: usize = 20;

    let spec = MountainCarEnv::spec().unwrap();
    let range = spec.reward_range().unwrap();
    let (min, max) = (range.min.unwrap(), range.max.unwrap());
    let mut env = MountainCarEnv::new(MountainCarConfig::default().with_seed(0)).unwrap();
    env.reset().unwrap();
    for step in 1..=STEPS {
        let outcome = env.step(MountainCarEnv::action(2).unwrap()).unwrap();
        assert_within("MountainCar", outcome.reward, min, max, step);
    }

    let spec = AcrobotEnv::spec().unwrap();
    let range = spec.reward_range().unwrap();
    let (min, max) = (range.min.unwrap(), range.max.unwrap());
    let mut env = AcrobotEnv::new(AcrobotConfig::default().with_seed(0)).unwrap();
    env.reset().unwrap();
    for step in 1..=STEPS {
        let outcome = env.step(AcrobotEnv::action(2).unwrap()).unwrap();
        assert_within("Acrobot", outcome.reward, min, max, step);
    }

    let spec = PendulumEnv::spec().unwrap();
    let range = spec.reward_range().unwrap();
    let (min, max) = (range.min.unwrap(), range.max.unwrap());
    let mut env = PendulumEnv::new(PendulumConfig::default().with_seed(0)).unwrap();
    env.reset().unwrap();
    for step in 1..=STEPS {
        // Max torque keeps the cost term at its largest, so this drives the
        // reward toward the declared minimum rather than hovering near zero.
        let outcome = env.step(PendulumEnv::action(2.0).unwrap()).unwrap();
        assert_within("Pendulum", outcome.reward, min, max, step);
    }

    let spec = MountainCarContinuousEnv::spec().unwrap();
    let range = spec.reward_range().unwrap();
    let (min, max) = (range.min.unwrap(), range.max.unwrap());
    let mut env =
        MountainCarContinuousEnv::new(MountainCarContinuousConfig::default().with_seed(0)).unwrap();
    env.reset().unwrap();
    for step in 1..=STEPS {
        let outcome = env
            .step(MountainCarContinuousEnv::action(1.0).unwrap())
            .unwrap();
        assert_within("MountainCarContinuous", outcome.reward, min, max, step);
    }

    let spec = PointMassEnv::spec().unwrap();
    let range = spec.reward_range().unwrap();
    let (min, max) = (range.min.unwrap(), range.max.unwrap());
    let mut env = PointMassEnv::new(PointMassConfig::default().with_seed(0)).unwrap();
    env.reset().unwrap();
    for step in 1..=STEPS {
        // Max thrust on both dims keeps the action penalty at its largest while the mass
        // accelerates toward a wall, driving the reward toward the declared minimum.
        let outcome = env.step(PointMassEnv::action(1.0, 2.0).unwrap()).unwrap();
        assert_within("PointMass", outcome.reward, min, max, step);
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
    assert!(registry.contains(POINT_MASS_ID));
    assert!(registry.contains("rs/classic_control/pointmass"));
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
    assert_eq!(
        registry.spec(POINT_MASS_ID).unwrap().max_episode_steps(),
        Some(POINT_MASS_MAX_EPISODE_STEPS),
    );
    for env_id in [
        ACROBOT_ID,
        CART_POLE_ID,
        MOUNTAIN_CAR_ID,
        MOUNTAIN_CAR_CONTINUOUS_ID,
        PENDULUM_ID,
        POINT_MASS_ID,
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
        registry.spec(POINT_MASS_ID).unwrap().decision_interval(),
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
