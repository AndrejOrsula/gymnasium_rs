#![cfg(feature = "ndarray")]

use std::collections::BTreeMap;

use gymnasium_core::{InfoValue, ResetOptions, VectorAutoResetMode, VectorEnv, VectorResetOptions};
use gymnasium_envs::{NativeEnvCatalog, NativeVectorEnvConfig};
use ndarray::{Array, ArrayD, IxDyn};

fn catalog() -> NativeEnvCatalog {
    NativeEnvCatalog::new().expect("native catalog registers")
}

fn actions() -> ArrayD<f32> {
    Array::from_shape_vec(IxDyn(&[2, 1]), vec![0.25, -0.25])
        .expect("one continuous action per lane")
}

#[test]
fn invalid_later_lane_reset_preserves_earlier_lane_state_parameters_and_rng() {
    let catalog = catalog();
    let make_vector = || {
        catalog
            .make_continuous_vector(
                NativeVectorEnvConfig::new("rs/classic_control/cart_pole_swing_up", 2)
                    .with_seed(0x51_1A_6E)
                    .with_auto_reset_mode(VectorAutoResetMode::Disabled),
            )
            .expect("CartPoleSwingUp vector")
    };
    let mut actual = make_vector();
    let mut twin = make_vector();
    actual.reset(VectorResetOptions::new()).unwrap();
    twin.reset(VectorResetOptions::new()).unwrap();

    let rejected = actual.reset(
        VectorResetOptions::new().with_worker_options([
            ResetOptions::new()
                .with_seed(99)
                .with_params(BTreeMap::from([(
                    "gravity".to_owned(),
                    InfoValue::F64(15.0),
                )]))
                .with_initial_state([0.3, -0.2, 0.4, 0.1]),
            ResetOptions::new().with_initial_state([0.0, 0.0, 9.0, 0.0]),
        ]),
    );
    assert!(
        rejected.is_err(),
        "lane one's invalid pin must reject the vector reset"
    );

    let actual_step = actual
        .step(actions())
        .expect("vector usable after rejected reset");
    let twin_step = twin.step(actions()).expect("twin vector remains usable");
    assert_eq!(actual_step.observations, twin_step.observations);
    assert_eq!(actual_step.rewards, twin_step.rewards);
    assert_eq!(actual_step.terminations, twin_step.terminations);
    assert_eq!(actual_step.truncations, twin_step.truncations);

    let actual_reset = actual
        .reset(VectorResetOptions::new())
        .expect("reset actual after rejection");
    let twin_reset = twin
        .reset(VectorResetOptions::new())
        .expect("reset twin after rejection");
    assert_eq!(actual_reset.observations, twin_reset.observations);

    let invalid_params = actual.reset(
        VectorResetOptions::new().with_worker_options([
            ResetOptions::new()
                .with_initial_state([0.2, 0.1, -0.4, 0.0])
                .with_params(BTreeMap::from([(
                    "gravity".to_owned(),
                    InfoValue::F64(12.0),
                )])),
            ResetOptions::new()
                .with_initial_state([0.0, 0.0, 0.0, 0.0])
                .with_params(BTreeMap::from([(
                    "gravity".to_owned(),
                    InfoValue::F64(21.0),
                )])),
        ]),
    );
    assert!(
        invalid_params.is_err(),
        "lane one's invalid candidate parameters must reject the vector reset"
    );

    let actual_step = actual
        .step(actions())
        .expect("vector usable after invalid candidate parameters");
    let twin_step = twin.step(actions()).expect("twin vector remains usable");
    assert_eq!(actual_step.observations, twin_step.observations);
    assert_eq!(actual_step.rewards, twin_step.rewards);
    assert_eq!(actual_step.terminations, twin_step.terminations);
    assert_eq!(actual_step.truncations, twin_step.truncations);

    let actual_reset = actual
        .reset(VectorResetOptions::new())
        .expect("reset actual after parameter rejection");
    let twin_reset = twin
        .reset(VectorResetOptions::new())
        .expect("reset twin after parameter rejection");
    assert_eq!(actual_reset.observations, twin_reset.observations);
}
