//! Registry/spec policy: registration of ids + aliases, spec metadata
//! (max-episode-steps time limits, action repeat, reward semantics and range,
//! decision intervals), and the registry-applied TimeLimit boundary.

use gymnasium_core::{
    Env, InfoValue, Registry, ResetOptions, RewardRange, RewardSemantics, Space, VectorEnv,
    VectorResetOptions,
};
use gymnasium_envs::classic_control;
use gymnasium_envs::{
    ACROBOT_ID, ACROBOT_MAX_EPISODE_STEPS, AcrobotConfig, AcrobotEnv, CART_POLE_ID,
    CART_POLE_MAX_EPISODE_STEPS, CartPoleConfig, CartPoleEnv, CartPoleState, ContinuousAction,
    MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS, MOUNTAIN_CAR_ID, MOUNTAIN_CAR_MAX_EPISODE_STEPS,
    MountainCarConfig, MountainCarContinuousConfig, MountainCarContinuousEnv, MountainCarEnv,
    MountainCarState, NativeEnvCatalog, NativeEnvConfig, NativeVectorEnvConfig, PENDULUM_ID,
    PENDULUM_MAX_EPISODE_STEPS, POINT_MASS_ID, POINT_MASS_MAX_EPISODE_STEPS, PendulumConfig,
    PendulumEnv, PendulumState, PointMassConfig, PointMassEnv,
};
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::time::Duration;

fn assert_reward_endpoint(reward: f32, range: RewardRange) {
    let min = range.min.unwrap();
    // Both comparisons matter: the old custom bounds could fail even after
    // narrowing metadata; the published f64 value must also contain the reward.
    assert!(
        reward >= min as f32,
        "reward {reward:?} below rounded minimum {min:?}"
    );
    assert!(
        f64::from(reward) >= min,
        "reward {reward:?} below minimum {min:?}"
    );
    assert!(f64::from(reward) <= range.max.unwrap());
    assert_eq!(
        f64::from(reward),
        min,
        "the crafted state/action attains the minimum"
    );
}

#[test]
fn pendulum_reward_metadata_contains_f32_endpoint_costs() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for (max_torque, max_speed) in [(123.4, 8.0), (999999.97, 1.0e-6), (2.0, 8.0)] {
        let mut env = catalog
            .make_continuous(
                NativeEnvConfig::new(PENDULUM_ID).with_params_map(BTreeMap::from([
                    ("max_torque".to_string(), InfoValue::F64(max_torque)),
                    ("max_speed".to_string(), InfoValue::F64(max_speed)),
                    ("reset_thetadot_bound".to_string(), InfoValue::F64(0.0)),
                ])),
            )
            .unwrap();
        for sign in [-1.0, 1.0] {
            env.reset_with(
                ResetOptions::new()
                    .with_initial_state(vec![std::f64::consts::PI, sign * max_speed]),
            )
            .unwrap();
            let action = PendulumEnv::action(sign as f32 * max_torque as f32).unwrap();
            assert!(env.action_space().contains(&action));
            let step = env.step(action).unwrap();
            assert!(!step.terminated && !step.truncated);
            assert_reward_endpoint(step.reward, env.spec().reward_range().unwrap());
        }
        env.close().unwrap();
    }
}

#[test]
fn mountain_car_continuous_reward_metadata_contains_f32_endpoint_costs() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for (low, high) in [
        (-1.0_f64, 1.1_f64),
        (-1.1, 1.0),
        (-0.2, 0.3),
        (-1000.0, 999.97),
        (0.0, 1.0e-300),
        (-1.0, 1.0),
    ] {
        let mut env = catalog
            .make_continuous(
                NativeEnvConfig::new(MOUNTAIN_CAR_ID).with_params_map(BTreeMap::from([
                    ("min_action".to_string(), InfoValue::F64(low)),
                    ("max_action".to_string(), InfoValue::F64(high)),
                ])),
            )
            .unwrap();
        env.reset_with(ResetOptions::new().with_initial_state(vec![-0.5, 0.0]))
            .unwrap();
        let action = MountainCarContinuousEnv::action(if low.abs() > high.abs() {
            low as f32
        } else {
            high as f32
        })
        .unwrap();
        assert!(env.action_space().contains(&action));
        let step = env.step(action).unwrap();
        assert!(!step.terminated && !step.truncated);
        assert_reward_endpoint(step.reward, env.spec().reward_range().unwrap());
        env.close().unwrap();
    }
}

#[test]
fn point_mass_reward_metadata_contains_f32_endpoint_costs() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for (low_x, high_x, low_y, high_y, action_cost) in [
        (-1.0_f64, 1.1_f64, -2.0_f64, 2.0_f64, 0.05),
        (-123.4, 1.0, -2.1, 2.0, 0.05),
        (-1.0, 999999.97, -2.0, 999999.97, 100.0),
        (-1.0, 1.0, -2.0, 2.0, 0.0),
        (-1.0, 1.0, -2.0, 2.0, 0.05),
    ] {
        let mut env = catalog
            .make_continuous(
                NativeEnvConfig::new(POINT_MASS_ID).with_params_map(BTreeMap::from([
                    ("action_low_x".to_string(), InfoValue::F64(low_x)),
                    ("action_high_x".to_string(), InfoValue::F64(high_x)),
                    ("action_low_y".to_string(), InfoValue::F64(low_y)),
                    ("action_high_y".to_string(), InfoValue::F64(high_y)),
                    ("action_cost".to_string(), InfoValue::F64(action_cost)),
                ])),
            )
            .unwrap();
        let ax = if low_x.abs() > high_x.abs() {
            low_x as f32
        } else {
            high_x as f32
        };
        let ay = if low_y.abs() > high_y.abs() {
            low_y as f32
        } else {
            high_y as f32
        };
        env.reset_with(ResetOptions::new().with_initial_state(vec![
            3.0 * f64::from(ax.signum()),
            3.0 * f64::from(ay.signum()),
            0.0,
            0.0,
        ]))
        .unwrap();
        let action = PointMassEnv::action(ax, ay).unwrap();
        assert!(env.action_space().contains(&action));
        let step = env.step(action).unwrap();
        assert!(!step.terminated && !step.truncated);
        assert_reward_endpoint(step.reward, env.spec().reward_range().unwrap());
        env.close().unwrap();
    }
}

#[test]
fn default_continuous_reward_metadata_matches_constructed_specs() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for spec in [
        PendulumEnv::spec().unwrap(),
        MountainCarContinuousEnv::spec().unwrap(),
        PointMassEnv::spec().unwrap(),
    ] {
        let mut env = catalog
            .make_continuous(NativeEnvConfig::new(spec.id()))
            .unwrap();
        assert_eq!(env.spec().reward_range(), spec.reward_range());
        env.close().unwrap();
        let mut vector = catalog
            .make_continuous_vector(NativeVectorEnvConfig::new(spec.id(), 2))
            .unwrap();
        assert_eq!(vector.spec().reward_range(), spec.reward_range());
        vector.close().unwrap();
    }
}

#[test]
fn continuous_vector_reward_metadata_contains_lane_endpoint_costs() {
    use gymnasium_core::TensorLike;
    let catalog = NativeEnvCatalog::new().unwrap();
    for (id, field, value, state, action) in [
        (
            PENDULUM_ID,
            "max_torque",
            123.4,
            vec![std::f64::consts::PI, 8.0],
            vec![123.4_f32],
        ),
        (
            MOUNTAIN_CAR_ID,
            "min_action",
            -1.1,
            vec![-0.5, 0.0],
            vec![-1.1],
        ),
        (
            POINT_MASS_ID,
            "action_high_x",
            1.1,
            vec![3.0, 3.0, 0.0, 0.0],
            vec![1.1, 2.0],
        ),
    ] {
        let mut env = catalog
            .make_continuous_vector(
                NativeVectorEnvConfig::new(id, 2)
                    .with_params_map(BTreeMap::from([(field.to_string(), InfoValue::F64(value))])),
            )
            .unwrap();
        env.reset(VectorResetOptions::new().with_worker_options(vec![
                ResetOptions::new()
                    .with_initial_state(state);
                2
            ]))
        .unwrap();
        let actions = <ContinuousAction as TensorLike<f32>>::from_shape_vec(
            &[2, action.len()],
            action.repeat(2),
        )
        .unwrap();
        assert!(env.batched_action_space().contains(&actions));
        let step = env.step(actions).unwrap();
        assert_eq!(step.rewards.len(), 2);
        for reward in step.rewards {
            assert_reward_endpoint(reward, env.spec().reward_range().unwrap());
        }
        env.close().unwrap();
    }
}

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
    // The CartPole companion above pins only CartPole; this compares every other
    // native env's declared reward range (e.g. Pendulum's computed `min_reward`,
    // MountainCar's `-1.0`) with real rewards. The declared range is the
    // contract consumers clip and normalize against.
    //
    // Each env is driven with a fixed action so the check stays deterministic;
    // the point is that emitted rewards honour the declared metadata, not that
    // any particular trajectory occurs.
    // Metadata contains the emitted reward, including its final f32 rounding.
    // Widen the reward exactly; consumers need not narrow published bounds.
    fn assert_within(env_id: &str, reward: f32, min: f64, max: f64, step: usize) {
        let reward = f64::from(reward);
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
    classic_control::register_all(&mut registry).unwrap();

    assert!(registry.contains(CART_POLE_ID));
    assert!(registry.contains("rs/classic_control/cartpole"));
    assert!(registry.contains(MOUNTAIN_CAR_ID));
    assert!(registry.contains("rs/classic_control/mountaincar"));
    assert!(registry.contains("rs/classic_control/mountaincarcontinuous"));
    assert_eq!(registry.contains(ACROBOT_ID), cfg!(feature = "rapier"));
    assert!(registry.contains(PENDULUM_ID));
    assert!(registry.contains(POINT_MASS_ID));
    assert!(registry.contains("rs/classic_control/pointmass"));
    assert_eq!(
        registry
            .spec_with_identity(AcrobotEnv::spec().unwrap().identity())
            .unwrap()
            .max_episode_steps(),
        Some(ACROBOT_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry
            .spec_with_identity(CartPoleEnv::spec().unwrap().identity())
            .unwrap()
            .max_episode_steps(),
        Some(CART_POLE_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry
            .spec_with_identity(MountainCarEnv::spec().unwrap().identity())
            .unwrap()
            .max_episode_steps(),
        Some(MOUNTAIN_CAR_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry.spec(PENDULUM_ID).unwrap().max_episode_steps(),
        Some(PENDULUM_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry.spec(MOUNTAIN_CAR_ID).unwrap().max_episode_steps(),
        Some(MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry.spec(POINT_MASS_ID).unwrap().max_episode_steps(),
        Some(POINT_MASS_MAX_EPISODE_STEPS),
    );
    for identity in registry.identities() {
        let spec = registry.spec_with_identity(identity).unwrap();
        assert_eq!(spec.action_repeat(), Some(NonZeroU32::MIN));
        assert_eq!(spec.reward_semantics(), Some(RewardSemantics::Event));
    }
    assert_eq!(
        registry
            .spec_with_identity(CartPoleEnv::spec().unwrap().identity())
            .unwrap()
            .decision_interval(),
        Some(Duration::from_millis(20)),
    );
    assert_eq!(
        registry
            .spec_with_identity(AcrobotEnv::spec().unwrap().identity())
            .unwrap()
            .decision_interval(),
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
        registry
            .spec_with_identity(MountainCarEnv::spec().unwrap().identity())
            .unwrap()
            .decision_interval(),
        None,
    );
    assert_eq!(
        registry.spec(MOUNTAIN_CAR_ID).unwrap().decision_interval(),
        None,
    );

    let mut env = registry
        .make_with_identity::<MountainCarEnv>(
            MountainCarEnv::spec().unwrap().identity(),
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

#[test]
fn specs_declare_gymnasium_reward_thresholds() {
    // Gymnasium registers these for CartPole-v1, MountainCar-v0,
    // MountainCarContinuous-v0 and Acrobot-v1; Pendulum-v1 has none.
    assert_eq!(CartPoleEnv::spec().unwrap().reward_threshold(), Some(475.0));
    assert_eq!(
        MountainCarEnv::spec().unwrap().reward_threshold(),
        Some(-110.0)
    );
    assert_eq!(
        MountainCarContinuousEnv::spec().unwrap().reward_threshold(),
        Some(90.0)
    );
    assert_eq!(AcrobotEnv::spec().unwrap().reward_threshold(), Some(-100.0));
    assert_eq!(PendulumEnv::spec().unwrap().reward_threshold(), None);
    assert_eq!(PointMassEnv::spec().unwrap().reward_threshold(), None);

    let catalog = NativeEnvCatalog::new().unwrap();
    let discrete = BTreeMap::from([("action".to_owned(), "discrete".to_owned())]);
    assert_eq!(
        catalog
            .spec_with_options(CART_POLE_ID, &discrete)
            .unwrap()
            .reward_threshold(),
        Some(475.0)
    );
}
