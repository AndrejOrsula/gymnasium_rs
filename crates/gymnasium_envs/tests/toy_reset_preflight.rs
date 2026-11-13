#![cfg(feature = "ndarray")]

//! Catalog-vector reset preflight must validate every lane before committing any lane.

use std::collections::BTreeMap;

use gymnasium_core::{InfoValue, ResetOptions, VectorAutoResetMode, VectorEnv, VectorResetOptions};
use gymnasium_envs::{NativeEnvCatalog, NativeVectorEnvConfig};
use ndarray::{Array, IxDyn};

fn assert_invalid_later_lane_preserves_vector(
    env_id: &'static str,
    options: &[(&str, &str)],
    state_before_request: Vec<f64>,
    first_state: Vec<f64>,
    invalid_state: Vec<f64>,
    params: BTreeMap<String, InfoValue>,
    action: usize,
) {
    let catalog = NativeEnvCatalog::new().expect("catalog registers");
    let config = || {
        NativeVectorEnvConfig::new(env_id, 2)
            .with_options(
                options
                    .iter()
                    .map(|(name, value)| ((*name).into(), (*value).into()))
                    .collect(),
            )
            .with_seed(0x5EED)
            .with_auto_reset_mode(VectorAutoResetMode::Disabled)
    };
    let mut actual = catalog
        .make_discrete_vector(config())
        .expect("toy text vector");
    let mut reference = catalog
        .make_discrete_vector(config())
        .expect("reference toy text vector");

    let initial = || {
        VectorResetOptions::new().with_worker_options([
            ResetOptions::new().with_initial_state(state_before_request.clone()),
            ResetOptions::new().with_initial_state(state_before_request.clone()),
        ])
    };
    actual.reset(initial()).expect("initial vector reset");
    reference.reset(initial()).expect("reference reset");

    let invalid = VectorResetOptions::new().with_worker_options([
        ResetOptions::new()
            .with_seed(0x0BAD_5EED)
            .with_params(params)
            .with_initial_state(first_state),
        ResetOptions::new().with_initial_state(invalid_state),
    ]);
    assert!(
        actual.reset(invalid).is_err(),
        "{env_id} accepted invalid lane state"
    );

    assert_eq!(
        actual
            .worker_params_map(0)
            .expect("actual lane zero parameters remain available after rejection"),
        reference
            .worker_params_map(0)
            .expect("reference lane zero parameters remain available")
    );
    assert_eq!(
        actual
            .worker_params_map(1)
            .expect("actual lane one parameters remain available after rejection"),
        reference
            .worker_params_map(1)
            .expect("reference lane one parameters remain available")
    );

    let action =
        || Array::from_shape_vec(IxDyn(&[2, 1]), vec![action; 2]).expect("one action per lane");
    let actual_step = actual.step(action()).expect("vector remains usable");
    let reference_step = reference.step(action()).expect("reference step");
    assert_eq!(
        actual_step.observations, reference_step.observations,
        "{env_id} state/RNG"
    );
    assert_eq!(
        actual_step.rewards, reference_step.rewards,
        "{env_id} rewards"
    );
    assert_eq!(
        actual_step.terminations, reference_step.terminations,
        "{env_id} terminals"
    );
}

#[test]
fn invalid_later_lane_leaves_all_four_toy_vectors_unchanged() {
    // A committed first lane would change its state, parameters, and seed before lane one fails.
    // Use stochastic parameters on the two lake tasks so the next step also observes RNG drift.
    assert_invalid_later_lane_preserves_vector(
        "rs/toy_text/grid_world",
        &[("map", "frozen_lake")],
        vec![0.0],
        vec![4.0],
        vec![16.0],
        BTreeMap::from([("slippery_rate".into(), InfoValue::F64(2.0 / 3.0))]),
        2,
    );
    assert_invalid_later_lane_preserves_vector(
        "rs/toy_text/grid_world",
        &[("map", "cliff_walking")],
        vec![0.0],
        vec![12.0],
        vec![37.0],
        BTreeMap::from([("step_reward".into(), InfoValue::F64(-2.0))]),
        1,
    );
    assert_invalid_later_lane_preserves_vector(
        "rs/toy_text/taxi",
        &[],
        vec![1.0, 1.0, 0.0, 1.0],
        vec![0.0, 0.0, 0.0, 1.0],
        vec![5.0, 0.0, 0.0, 1.0],
        BTreeMap::from([("step_reward".into(), InfoValue::F64(-2.0))]),
        2,
    );
    assert_invalid_later_lane_preserves_vector(
        "rs/toy_text/grid_world",
        &[("map", "grid_world")],
        vec![1.0],
        vec![0.0],
        vec![4.0],
        BTreeMap::from([("slipperiness".into(), InfoValue::F64(0.0))]),
        1,
    );
}
