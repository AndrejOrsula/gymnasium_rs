#![cfg(feature = "ndarray")]

use gymnasium_core::{check_env, Env, EnvCheckOptions, EnvExt, Registry};
use gymnasium_envs::{
    classic_control::register_all, CartPoleConfig, CartPoleEnv, CartPoleState, MountainCarConfig,
    MountainCarEnv, MountainCarState, CART_POLE_ID, CART_POLE_MAX_EPISODE_STEPS, MOUNTAIN_CAR_ID,
    MOUNTAIN_CAR_MAX_EPISODE_STEPS,
};

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1.0e-12,
        "expected {expected}, got {actual}",
    );
}

fn assert_observation_close(observation: &ndarray::Array<f32, ndarray::IxDyn>, expected: &[f64]) {
    let values = observation
        .as_slice_memory_order()
        .expect("contiguous observation");
    assert_eq!(values.len(), expected.len());
    for (actual, expected) in values.iter().zip(expected.iter()) {
        assert!(
            (f64::from(*actual) - expected).abs() < 1.0e-6,
            "expected {expected}, got {actual}",
        );
    }
}

#[test]
fn cart_pole_trace_matches_gymnasium_equations() {
    let mut env = CartPoleEnv::new(
        CartPoleConfig::default()
            .with_initial_state(CartPoleState::new(0.0, 0.0, 0.05, 0.0))
            .with_render_mode(gymnasium_core::RenderMode::Text),
    )
    .unwrap();

    let reset = env.reset().unwrap();
    assert_observation_close(&reset.observation, &[0.0, 0.0, 0.05, 0.0]);

    let step = env.step(CartPoleEnv::action(1).unwrap()).unwrap();
    assert_eq!(step.reward, 1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    assert_close(state.x, 0.0);
    assert_close(state.x_dot, 0.194370546605301);
    assert_close(state.theta, 0.05);
    assert_close(state.theta_dot, -0.2764975752871551);

    let step = env.step(CartPoleEnv::action(0).unwrap()).unwrap();
    assert_eq!(step.reward, 1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    assert_close(state.x, 0.0038874109321060204);
    assert_close(state.x_dot, -0.0014277685738404988);
    assert_close(state.theta, 0.0444700484942569);
    assert_close(state.theta_dot, 0.031526727883519345);

    env.render().unwrap();
}

#[test]
fn mountain_car_trace_matches_gymnasium_equations() {
    let mut env = MountainCarEnv::new(
        MountainCarConfig::default()
            .with_initial_state(MountainCarState::new(-0.5, 0.0))
            .with_render_mode(gymnasium_core::RenderMode::Text),
    )
    .unwrap();

    let reset = env.reset().unwrap();
    assert_observation_close(&reset.observation, &[-0.5, 0.0]);

    let step = env.step(MountainCarEnv::action(2).unwrap()).unwrap();
    assert_eq!(step.reward, -1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    assert_close(state.position, -0.49917684300416926);
    assert_close(state.velocity, 0.0008231569958307428);

    env.step(MountainCarEnv::action(1).unwrap()).unwrap();
    let state = env.state().unwrap();
    assert_close(state.position, -0.49853668667935325);
    assert_close(state.velocity, 0.0006401563248160245);

    env.step(MountainCarEnv::action(0).unwrap()).unwrap();
    let state = env.state().unwrap();
    assert_close(state.position, -0.4990843189772845);
    assert_close(state.velocity, -0.0005476322979312693);

    env.render().unwrap();
}

#[test]
fn registry_specs_register_aliases_and_time_limits() {
    let mut registry = Registry::new();
    register_all(&mut registry).unwrap();

    assert!(registry.contains(CART_POLE_ID));
    assert!(registry.contains("rs/classic_control/cartpole"));
    assert!(registry.contains(MOUNTAIN_CAR_ID));
    assert!(registry.contains("rs/classic_control/mountaincar"));
    assert_eq!(
        registry.spec(CART_POLE_ID).unwrap().max_episode_steps(),
        Some(CART_POLE_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry.spec(MOUNTAIN_CAR_ID).unwrap().max_episode_steps(),
        Some(MOUNTAIN_CAR_MAX_EPISODE_STEPS),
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
}

#[test]
fn checked_envs_pass_strict_checker() {
    let mut cart_pole = CartPoleEnv::new(CartPoleConfig::default().with_seed(7))
        .unwrap()
        .checked();
    let report = check_env(&mut cart_pole, EnvCheckOptions::strict().with_seed(1)).unwrap();
    assert!(report.is_ok());

    let mut mountain_car = MountainCarEnv::new(MountainCarConfig::default().with_seed(7))
        .unwrap()
        .checked();
    let report = check_env(&mut mountain_car, EnvCheckOptions::strict().with_seed(2)).unwrap();
    assert!(report.is_ok());
}
