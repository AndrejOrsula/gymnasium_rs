//! Integration tests for physics environment reset preflight.
#![cfg(all(feature = "rapier", feature = "ndarray"))]

use std::collections::BTreeMap;

use ndarray::{Array, IxDyn};

use gymnasium_core::{
    Env, InfoValue, ParameterizedEnv, ResetOptions, VectorAutoResetMode, VectorEnv,
    VectorResetOptions,
};
use gymnasium_envs::physics::{
    PusherConfig, PusherEnv, PusherState, ReacherConfig, ReacherEnv, ReacherParams, ReacherState,
};
use gymnasium_envs::{NativeEnvCatalog, NativeVectorEnvConfig};

fn config(id: &'static str) -> NativeVectorEnvConfig {
    NativeVectorEnvConfig::new(id, 2)
        .with_worker_seeds([Some(0xa11ce), Some(0xb0b)])
        .with_auto_reset_mode(VectorAutoResetMode::Disabled)
}

fn values(params: &[(&str, f64)], initial_state: &[f64]) -> ResetOptions {
    ResetOptions::new()
        .with_params(
            params
                .iter()
                .map(|(name, value)| ((*name).to_owned(), InfoValue::F64(*value)))
                .collect(),
        )
        .with_initial_state(initial_state.to_vec())
        .with_seed(0xface)
}

fn reject_discrete_lander_reset() {
    let catalog = NativeEnvCatalog::new().expect("native catalog constructs");
    let mut tested = catalog
        .make_discrete_vector(config("rs/physics/lander").with_option("action", "discrete"))
        .expect("make_discrete_vector succeeds");
    let mut reference = catalog
        .make_discrete_vector(config("rs/physics/lander").with_option("action", "discrete"))
        .expect("make_discrete_vector succeeds");
    tested
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");
    reference
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");

    let before_params = tested
        .worker_params_map(0)
        .expect("worker_params_map succeeds");
    let invalid = VectorResetOptions::new().with_worker_options([
        values(&[("gravity", 10.0)], &[0.2, 4.0, 0.1, 0.0, 0.0, 0.0]),
        values(&[("gravity", 12.0)], &[0.0, 16.0, 0.0, 0.0, 0.0, 0.0]),
    ]);
    assert!(tested.reset(invalid).is_err());
    assert_eq!(
        tested
            .worker_params_map(0)
            .expect("worker_params_map succeeds"),
        before_params
    );
    assert_eq!(
        tested
            .worker_params_map(1)
            .expect("worker_params_map succeeds"),
        reference
            .worker_params_map(1)
            .expect("worker_params_map succeeds")
    );

    let actions = || Array::zeros(IxDyn(&[2, 1]));
    let tested_step = tested.step(actions()).expect("step succeeds");
    let reference_step = reference.step(actions()).expect("step succeeds");
    assert_eq!(tested_step.observations, reference_step.observations);
    assert_eq!(tested_step.rewards, reference_step.rewards);
    assert_eq!(tested_step.terminations, reference_step.terminations);

    let tested_reset = tested
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");
    let reference_reset = reference
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");
    assert_eq!(tested_reset.observations, reference_reset.observations);
}

fn reject_continuous_reset(
    id: &'static str,
    lane_zero_params: &[(&str, f64)],
    lane_zero_state: &[f64],
    lane_one_params: &[(&str, f64)],
    lane_one_state: &[f64],
) {
    let catalog = NativeEnvCatalog::new().expect("native catalog constructs");
    let mut tested = catalog
        .make_continuous_vector(config(id))
        .expect("make_continuous_vector succeeds");
    let mut reference = catalog
        .make_continuous_vector(config(id))
        .expect("make_continuous_vector succeeds");
    tested
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");
    reference
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");

    let before_params = tested
        .worker_params_map(0)
        .expect("worker_params_map succeeds");
    let invalid = VectorResetOptions::new().with_worker_options([
        values(lane_zero_params, lane_zero_state),
        values(lane_one_params, lane_one_state),
    ]);
    assert!(tested.reset(invalid).is_err(), "{id}");
    assert_eq!(
        tested
            .worker_params_map(0)
            .expect("worker_params_map succeeds"),
        before_params,
        "{id}"
    );
    assert_eq!(
        tested
            .worker_params_map(1)
            .expect("worker_params_map succeeds"),
        reference
            .worker_params_map(1)
            .expect("worker_params_map succeeds"),
        "{id}"
    );

    let actions = || Array::zeros(IxDyn(&[2, 2]));
    let tested_step = tested.step(actions()).expect("step succeeds");
    let reference_step = reference.step(actions()).expect("step succeeds");
    assert_eq!(
        tested_step.observations, reference_step.observations,
        "{id}"
    );
    assert_eq!(tested_step.rewards, reference_step.rewards, "{id}");
    assert_eq!(
        tested_step.terminations, reference_step.terminations,
        "{id}"
    );

    let tested_reset = tested
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");
    let reference_reset = reference
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");
    assert_eq!(
        tested_reset.observations, reference_reset.observations,
        "{id}"
    );
}

#[test]
fn later_semantic_lander_lane_is_rejected_atomically() {
    reject_discrete_lander_reset();
}

#[test]
fn later_semantic_continuous_lander_lane_is_rejected_atomically() {
    reject_continuous_reset(
        "rs/physics/lander",
        &[("gravity", 10.0)],
        &[0.2, 4.0, 0.1, 0.0, 0.0, 0.0],
        &[("gravity", 12.0)],
        &[0.0, 16.0, 0.0, 0.0, 0.0, 0.0],
    );
}

#[test]
fn later_semantic_reacher_lane_is_rejected_atomically() {
    reject_continuous_reset(
        "rs/physics/reacher",
        &[("goal_radius", 0.9)],
        &[0.2, 0.1, 0.0, 0.0, 0.2, 0.1],
        &[("goal_radius", 0.4)],
        &[0.0, 0.0, 0.0, 0.0, 0.8, 0.0],
    );
}

#[test]
fn later_semantic_pusher_lane_is_rejected_atomically() {
    reject_continuous_reset(
        "rs/physics/pusher",
        &[("success_radius", 0.4)],
        &[-1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 3.0, 2.0],
        &[("success_radius", 0.7)],
        &[-1.0, -1.0, 0.0, 0.0, 0.36, -1.0, 0.0, 0.0, 0.0, -1.0],
    );
}

#[test]
fn configured_physics_pins_are_validated_with_candidate_params() {
    let mut reacher = ReacherEnv::new(
        ReacherConfig::default()
            .with_params(ReacherParams {
                goal_radius: 0.7,
                ..ReacherParams::default()
            })
            .with_initial_state(ReacherState::new(0.0, 0.0, 0.0, 0.0, 0.6, 0.0)),
    )
    .expect("environment construction succeeds");
    reacher.reset().expect("reset succeeds");
    let reacher_params = BTreeMap::from([("goal_radius".to_owned(), InfoValue::F64(0.4))]);
    let reacher_options = ResetOptions::new().with_params(reacher_params);
    assert!(reacher.preflight_reset_with(&reacher_options).is_err());
    let reacher_state = reacher.state();
    let reacher_params_before = *reacher.params();
    assert!(reacher.reset_with(reacher_options).is_err());
    assert_eq!(reacher.state(), reacher_state);
    assert_eq!(*reacher.params(), reacher_params_before);

    let mut pusher = PusherEnv::new(PusherConfig::default().with_initial_state(PusherState::new(
        [-1.0, -1.0, 0.0, 0.0, 0.6, -1.0, 0.0, 0.0, 0.0, -1.0],
    )))
    .expect("Pusher constructs");
    pusher.reset().expect("reset succeeds");
    let pusher_params = BTreeMap::from([("success_radius".to_owned(), InfoValue::F64(0.7))]);
    let pusher_options = ResetOptions::new().with_params(pusher_params);
    assert!(pusher.preflight_reset_with(&pusher_options).is_err());
    let pusher_state = pusher.state();
    let pusher_params_before = *pusher.params();
    assert!(pusher.reset_with(pusher_options).is_err());
    assert_eq!(pusher.state(), pusher_state);
    assert_eq!(*pusher.params(), pusher_params_before);
}
