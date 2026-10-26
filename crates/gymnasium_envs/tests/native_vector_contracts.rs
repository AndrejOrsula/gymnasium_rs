#![cfg(feature = "ndarray")]

//! Focused catalog-vector regressions for native tasks whose lane-local state or
//! terminal records need an explicit oracle.

use std::collections::BTreeMap;

use ndarray::{Array, ArrayD, IxDyn};

use gymnasium_core::{InfoValue, ResetOptions, VectorAutoResetMode, VectorEnv, VectorResetOptions};
use gymnasium_envs::{NativeEnvCatalog, NativeVectorEnvConfig};

fn catalog() -> NativeEnvCatalog {
    NativeEnvCatalog::new().expect("native catalog registers")
}

fn discrete_actions(actions: &[usize]) -> ArrayD<usize> {
    Array::from_shape_vec(IxDyn(&[actions.len(), 1]), actions.to_vec())
        .expect("one discrete action per lane")
}

fn lane(values: &ArrayD<f32>, lane_index: usize, width: usize) -> Vec<f32> {
    values.as_slice().expect("standard-layout observations")
        [lane_index * width..(lane_index + 1) * width]
        .to_vec()
}

#[cfg(feature = "rapier")]
#[test]
fn reacher_partial_reset_isolates_other_world_and_preserves_the_200_step_limit() {
    let catalog = catalog();
    let config = || {
        NativeVectorEnvConfig::new("rs/physics/reacher", 2)
            .with_seed(0x5EA_CAFE)
            .with_auto_reset_mode(VectorAutoResetMode::Disabled)
    };
    let mut actual = catalog
        .make_continuous_vector(config())
        .expect("Reacher vector");
    let mut reference = catalog
        .make_continuous_vector(config())
        .expect("reference vector");
    assert_eq!(actual.spec().max_episode_steps(), Some(200));
    actual
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");
    reference
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");

    let actions = || {
        Array::from_shape_vec(IxDyn(&[2, 2]), vec![0.0_f32; 4]).expect("two zero-torque actions")
    };
    for _ in 0..37 {
        let actual_step = actual.step(actions()).expect("pre-reset step");
        let reference_step = reference.step(actions()).expect("reference step");
        assert_eq!(actual_step.truncations, [false, false]);
        assert_eq!(
            lane(&actual_step.observations, 1, 14),
            lane(&reference_step.observations, 1, 14)
        );
    }

    let before_reset = actual
        .reset(
            VectorResetOptions::new()
                .with_reset_mask([true, false])
                .with_worker_seeds([Some(99), None]),
        )
        .expect("reset only lane zero");
    let reference_now = reference
        .reset(VectorResetOptions::new().with_reset_mask([false, false]))
        .expect("valid no-op reset");
    assert_eq!(before_reset.reset_mask, [true, false]);
    assert_eq!(
        lane(&before_reset.observations, 1, 14),
        lane(&reference_now.observations, 1, 14)
    );

    for step_index in 38..=200 {
        let actual_step = actual.step(actions()).expect("step after partial reset");
        let reference_step = reference.step(actions()).expect("reference continuation");
        assert_eq!(
            lane(&actual_step.observations, 1, 14),
            lane(&reference_step.observations, 1, 14),
            "lane one diverged at vector step {step_index}"
        );
        assert_eq!(actual_step.truncations[1], step_index == 200);
        assert!(!actual_step.terminations[1]);
    }
}

#[cfg(feature = "rapier")]
#[test]
fn a_nan_reacher_action_refuses_the_whole_vector_step() {
    let catalog = catalog();
    let config = || {
        NativeVectorEnvConfig::new("rs/physics/reacher", 2)
            .with_seed(701)
            .with_auto_reset_mode(VectorAutoResetMode::Disabled)
    };
    let mut actual = catalog
        .make_continuous_vector(config())
        .expect("make_continuous_vector succeeds");
    let mut reference = catalog
        .make_continuous_vector(config())
        .expect("make_continuous_vector succeeds");
    actual
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");
    reference
        .reset(VectorResetOptions::new())
        .expect("reset succeeds");

    let invalid = Array::from_shape_vec(IxDyn(&[2, 2]), vec![0.25_f32, -0.25, f32::NAN, 0.0])
        .expect("action array has the expected shape");
    assert!(actual.step(invalid).is_err());

    let valid = || {
        Array::from_shape_vec(IxDyn(&[2, 2]), vec![0.25_f32, -0.25, 0.0, 0.0])
            .expect("action array has the expected shape")
    };
    let actual_step = actual
        .step(valid())
        .expect("vector remains usable after refusal");
    let reference_step = reference.step(valid()).expect("reference step");
    assert_eq!(actual_step.observations, reference_step.observations);
    assert_eq!(actual_step.rewards, reference_step.rewards);
    assert_eq!(actual_step.terminations, reference_step.terminations);
    assert_eq!(actual_step.truncations, reference_step.truncations);
}

#[test]
fn taxi_same_step_delivery_keeps_the_terminal_state_and_lane_infos() {
    let catalog = catalog();
    let mut vector = catalog
        .make_discrete_vector(
            NativeVectorEnvConfig::new("rs/toy_text/taxi", 2)
                .with_seed(81)
                .with_auto_reset_mode(VectorAutoResetMode::SameStep),
        )
        .expect("Taxi vector");
    vector
        .set_worker_params_map(
            0,
            &BTreeMap::from([("success_reward".to_owned(), InfoValue::F64(30.0))]),
        )
        .expect("worker parameters update succeeds");
    vector
        .set_worker_params_map(
            1,
            &BTreeMap::from([("success_reward".to_owned(), InfoValue::F64(25.0))]),
        )
        .expect("worker parameters update succeeds");
    let reset = vector
        .reset(
            VectorResetOptions::new().with_worker_options([
                ResetOptions::new()
                    .with_initial_state([4.0, 3.0, 4.0, 3.0])
                    .with_tag("delivery-lane"),
                ResetOptions::new()
                    .with_initial_state([0.0, 0.0, 0.0, 1.0])
                    .with_tag("ordinary-lane"),
            ]),
        )
        .expect("reset with tag succeeds");
    assert_eq!(
        reset
            .infos
            .worker_info(0)
            .expect("worker_info succeeds")
            .get("tag"),
        Some(&InfoValue::String("delivery-lane".into()))
    );
    assert_eq!(
        reset
            .infos
            .worker_info(1)
            .expect("worker_info succeeds")
            .get("tag"),
        Some(&InfoValue::String("ordinary-lane".into()))
    );

    let step = vector
        .step(discrete_actions(&[5, 5]))
        .expect("drop-off actions");
    assert_eq!(step.rewards, [30.0, -10.0]);
    assert_eq!(step.terminations, [true, false]);
    assert_eq!(step.truncations, [false, false]);
    assert_eq!(step.final_observation_mask, [true, false]);
    assert_eq!(step.auto_reset_mask, [true, false]);
    let finals = step
        .final_observations
        .as_ref()
        .expect("delivery final observation");
    assert_eq!(lane(finals, 0, 4), [4.0, 3.0, 3.0, 3.0]);
    assert_eq!(lane(finals, 1, 4), lane(&step.observations, 1, 4));
    assert!(
        step.final_infos
            .worker_info(0)
            .expect("worker_info succeeds")
            .is_empty()
    );
    assert!(matches!(
        step.infos.worker_info(0).expect("worker_info succeeds").get("params"),
        Some(InfoValue::Map(values))
            if values.get("success_reward") == Some(&InfoValue::F64(30.0))
    ));
    assert!(
        step.infos
            .worker_info(1)
            .expect("worker_info succeeds")
            .is_empty()
    );
}

#[test]
fn blackjack_lane_rules_are_reported_and_bad_lane_action_spends_no_card_rng() {
    let catalog = catalog();
    let mut rules = catalog
        .make_discrete_vector(
            NativeVectorEnvConfig::new("rs/toy_text/blackjack", 2)
                .with_seed(55)
                .with_param("natural", true)
                .with_auto_reset_mode(VectorAutoResetMode::Disabled),
        )
        .expect("Blackjack vector");
    rules
        .set_worker_params_map(
            1,
            &BTreeMap::from([("natural".to_owned(), InfoValue::Bool(false))]),
        )
        .expect("worker parameters update succeeds");
    let natural_hand = [21.0, 1.0, 1.0, 20.0, 0.0, 0.0, 10.0];
    let reset = rules
        .reset(
            VectorResetOptions::new().with_worker_options([
                ResetOptions::new()
                    .with_initial_state(natural_hand)
                    .with_tag("natural-rule"),
                ResetOptions::new()
                    .with_initial_state(natural_hand)
                    .with_tag("default-rule"),
            ]),
        )
        .expect("reset with tag succeeds");
    assert_eq!(
        rules
            .worker_params_map(0)
            .expect("worker_params_map succeeds")
            .get("natural"),
        Some(&InfoValue::Bool(true))
    );
    assert_eq!(
        rules
            .worker_params_map(1)
            .expect("worker_params_map succeeds")
            .get("natural"),
        Some(&InfoValue::Bool(false))
    );
    let lane_zero_params = reset.infos.worker_info(0).expect("worker_info succeeds");
    assert!(matches!(
        lane_zero_params.get("params"),
        Some(InfoValue::Map(values)) if values.get("natural") == Some(&InfoValue::Bool(true))
    ));
    assert_eq!(
        reset
            .infos
            .worker_info(1)
            .expect("worker_info succeeds")
            .get("tag"),
        Some(&InfoValue::String("default-rule".into()))
    );
    let natural_step = rules
        .step(discrete_actions(&[0, 0]))
        .expect("step succeeds");
    assert_eq!(natural_step.rewards, [1.5, 1.0]);
    assert_eq!(natural_step.terminations, [true, true]);

    let make_rng_vector = || {
        catalog
            .make_discrete_vector(
                NativeVectorEnvConfig::new("rs/toy_text/blackjack", 2)
                    .with_worker_seeds([Some(0xCA4D), Some(0xCA4E)])
                    .with_auto_reset_mode(VectorAutoResetMode::Disabled),
            )
            .expect("Blackjack vector for RNG check")
    };
    let mut actual = make_rng_vector();
    let mut reference = make_rng_vector();
    let rng_hand = [12.0, 0.0, 0.0, 17.0, 0.0, 0.0, 10.0];
    let reset_rng = || {
        VectorResetOptions::new().with_worker_options([
            ResetOptions::new().with_initial_state(rng_hand),
            ResetOptions::new().with_initial_state(rng_hand),
        ])
    };
    actual.reset(reset_rng()).expect("reset succeeds");
    reference.reset(reset_rng()).expect("reset succeeds");
    assert!(actual.step(discrete_actions(&[1, 2])).is_err());
    let actual_step = actual
        .step(discrete_actions(&[1, 1]))
        .expect("step succeeds");
    let reference_step = reference
        .step(discrete_actions(&[1, 1]))
        .expect("step succeeds");
    assert_eq!(actual_step.observations, reference_step.observations);
    assert_eq!(actual_step.rewards, reference_step.rewards);
    assert_eq!(actual_step.terminations, reference_step.terminations);
}
