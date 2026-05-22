#![cfg(feature = "ndarray")]

use gymnasium_core::{
    check_env, Env, EnvCheckOptions, EnvExt, Registry, RenderMode, TensorLike, VectorEnv,
    VectorResetOptions,
};
use gymnasium_envs::{
    classic_control::register_all, CartPoleConfig, CartPoleEnv, CartPoleState, MountainCarConfig,
    MountainCarEnv, MountainCarState, NativeEnvCatalog, NativeEnvConfig, NativeEnvKind,
    NativeVectorEnvConfig, CART_POLE_ID, CART_POLE_MAX_EPISODE_STEPS, MOUNTAIN_CAR_ID,
    MOUNTAIN_CAR_MAX_EPISODE_STEPS,
};
#[cfg(feature = "dataset")]
use gymnasium_envs::{NativeRolloutConfig, NativeVectorRolloutConfig};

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

#[test]
fn native_catalog_resolves_aliases_and_builds_type_erased_scalar_envs() {
    let catalog = NativeEnvCatalog::new().unwrap();

    assert_eq!(
        catalog.kind("rs/classic_control/cartpole").unwrap(),
        NativeEnvKind::CartPole,
    );
    assert_eq!(
        catalog.spec("rs/classic_control/cartpole").unwrap().id(),
        CART_POLE_ID,
    );

    let mut env = catalog
        .make(
            NativeEnvConfig::new("rs/classic_control/cartpole")
                .with_seed(7)
                .with_render_mode(RenderMode::Text),
        )
        .unwrap();
    assert_eq!(env.env_id(), CART_POLE_ID);
    assert_eq!(env.action_space().end(), 2);
    assert_eq!(env.observation_space().shape(), &[4]);

    let reset = env.reset().unwrap();
    assert_eq!(reset.observation.shape(), &[4]);

    let step = env.step(env.discrete_action(1).unwrap()).unwrap();
    assert_eq!(step.observation.shape(), &[4]);
    assert_eq!(step.reward, 1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);

    let text = env.render_text().unwrap();
    assert!(text.contains("CartPole x="), "{text}");
    env.close().unwrap();
}

#[test]
fn native_catalog_builds_vector_envs_and_text_frames_without_callers_matching_env_ids() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let mut env = catalog
        .make_vector(
            NativeVectorEnvConfig::new("rs/classic_control/mountaincar", 3)
                .with_seed(11)
                .with_render_mode(RenderMode::Text),
        )
        .unwrap();

    assert_eq!(env.env_id(), MOUNTAIN_CAR_ID);
    assert_eq!(env.num_envs(), 3);
    assert_eq!(env.action_space().end(), 3);
    assert_eq!(env.observation_space().shape(), &[2]);

    let reset = env.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(reset.observations.shape(), &[3, 2]);

    let action =
        <gymnasium_envs::classic_control::DiscreteAction as TensorLike<usize>>::from_shape_vec(
            &[3, 1],
            vec![0_usize, 1, 2],
        )
        .unwrap();
    let step = env.step(action).unwrap();
    assert_eq!(step.observations.shape(), &[3, 2]);
    assert_eq!(step.rewards, vec![-1.0; 3]);

    let frames = catalog
        .text_frames("rs/classic_control/mountaincar", 3, 17)
        .unwrap();
    assert_eq!(frames.len(), 3);
    assert!(
        frames
            .iter()
            .all(|frame: &String| frame.contains("MountainCar position=")),
        "{frames:?}"
    );
}

#[test]
#[cfg(feature = "dataset")]
fn native_catalog_records_scalar_rollouts_without_callers_matching_env_ids() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let rollout = catalog
        .record_rollout(
            NativeRolloutConfig::new("rs/classic_control/cartpole", 2)
                .with_seed(4)
                .with_render_mode(RenderMode::Text)
                .with_metadata_name("native_catalog_rollout")
                .with_tag("source", "native_catalog_test"),
        )
        .unwrap();

    assert_eq!(rollout.spec().id(), CART_POLE_ID);
    assert_eq!(rollout.reset_observation().shape(), &[4]);
    assert_eq!(rollout.steps().len(), 2);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.observation().shape() == [4]),);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.render_text().contains("CartPole x=")),);

    let batch = rollout.into_trajectory_batch();
    assert_eq!(batch.metadata().name(), "native_catalog_rollout");
    assert_eq!(batch.metadata().env_id(), CART_POLE_ID);
    assert_eq!(
        batch.metadata().tags().get("source").unwrap(),
        "native_catalog_test",
    );
    assert_eq!(batch.len(), 1);
    assert_eq!(batch.episodes()[0].transitions().len(), 2);
}

#[test]
#[cfg(feature = "dataset")]
fn native_catalog_records_vector_rollouts_without_callers_matching_env_ids() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let rollout = catalog
        .record_vector_rollout(
            NativeVectorRolloutConfig::new("rs/classic_control/cartpole", 2, 3)
                .with_seed(8)
                .with_render_mode(RenderMode::Text)
                .with_metadata_name("native_catalog_vector_rollout")
                .with_tag("source", "native_catalog_vector_test"),
        )
        .unwrap();

    assert_eq!(rollout.spec().id(), CART_POLE_ID);
    assert_eq!(rollout.num_envs(), 2);
    assert_eq!(rollout.reset_observations().shape(), &[2, 4]);
    assert_eq!(rollout.reset_render_texts().len(), 2);
    assert!(rollout
        .reset_render_texts()
        .iter()
        .all(|text| text.contains("CartPole x=")),);
    assert_eq!(rollout.steps().len(), 3);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.actions().shape() == [2, 1]),);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.observations().shape() == [2, 4]),);
    assert!(rollout.steps().iter().all(|step| step.rewards().len() == 2),);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.render_texts().len() == 2),);

    let batch = rollout.into_trajectory_batch();
    assert_eq!(batch.metadata().name(), "native_catalog_vector_rollout");
    assert_eq!(batch.metadata().env_id(), CART_POLE_ID);
    assert_eq!(
        batch.metadata().tags().get("source").unwrap(),
        "native_catalog_vector_test",
    );
    assert_eq!(batch.len(), 2);
    assert!(batch
        .episodes()
        .iter()
        .all(|episode| episode.transitions().len() == 3),);
}
