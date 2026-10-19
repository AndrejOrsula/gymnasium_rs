#![cfg(all(feature = "ndarray", not(target_arch = "wasm32")))]
//! Catalog execution strategies must preserve complete seeded outputs for every native row.

use gymnasium_core::{VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorStepReturn};
use gymnasium_envs::NativeFamilyVectorStep::{Continuous, Discrete};
use gymnasium_envs::{
    AnyNativeFamilyVectorEnv, NativeEnvCatalog, NativeVectorEnvConfig, VectorizationMode,
};
use ndarray::ArrayD;
use rand::{SeedableRng, rngs::StdRng};

fn snapshot<V: VectorEnv<BatchedTensorLike = ArrayD<f32>, RewardType = f32>>(
    s: VectorStepReturn<V>,
) -> String {
    format!(
        "{:?}",
        (
            s.observations.shape(),
            s.observations
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            s.rewards.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s.terminations,
            s.truncations,
            s.infos,
            s.auto_reset_mask,
            s.final_observation_mask,
            s.final_observations
                .as_ref()
                .map(|o| o.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
            s.final_infos
        )
    )
}
fn compare(id: &str, lanes: usize, mode: VectorAutoResetMode) {
    let catalog = NativeEnvCatalog::new().unwrap();
    let cfg = NativeVectorEnvConfig::new(id, lanes)
        .with_seed(21)
        .with_auto_reset_mode(mode);
    let mut sync = catalog.make_family_vector(cfg.clone()).unwrap();
    let mut asynchronous = catalog
        .make_family_vector(cfg.with_vectorization_mode(VectorizationMode::Async))
        .unwrap();
    assert_eq!(sync.spec(), asynchronous.spec());
    let a = sync
        .reset(VectorResetOptions::new().with_base_seed(44))
        .unwrap()
        .into_parts();
    let b = asynchronous
        .reset(VectorResetOptions::new().with_base_seed(44))
        .unwrap()
        .into_parts();
    assert_eq!(a, b);
    let mut left_rngs = (0..lanes)
        .map(|lane| StdRng::seed_from_u64(lane as u64))
        .collect::<Vec<_>>();
    let mut right_rngs = (0..lanes)
        .map(|lane| StdRng::seed_from_u64(lane as u64))
        .collect::<Vec<_>>();
    for step in 0..16 {
        let a = sync.step_sampled_per_worker(&mut left_rngs).unwrap();
        let b = asynchronous
            .step_sampled_per_worker(&mut right_rngs)
            .unwrap();
        let (a, b, mask) = match (a, b) {
            (Discrete(a), Discrete(b)) => {
                let mask = a.final_observation_mask.clone();
                (snapshot(a), snapshot(b), mask)
            }
            (Continuous(a), Continuous(b)) => {
                let mask = a.final_observation_mask.clone();
                (snapshot(a), snapshot(b), mask)
            }
            _ => panic!("family changed"),
        };
        assert_eq!(a, b, "{id}, {lanes} lanes, {mode:?}, step {step}");
        if mode == VectorAutoResetMode::Disabled && mask.iter().any(|&done| done) {
            let opts = VectorResetOptions::new().with_reset_mask(mask);
            assert_eq!(
                sync.reset(opts.clone()).unwrap().into_parts(),
                asynchronous.reset(opts).unwrap().into_parts()
            );
        }
    }
    // Parameter reads and writes still go through the same public catalog vector.
    assert_eq!(
        sync.worker_params_map(0).unwrap(),
        asynchronous.worker_params_map(0).unwrap()
    );
    asynchronous.close().unwrap();
    sync.close().unwrap();
}
#[test]
fn classic_control_and_toy_rows_match_at_1_8_64_lanes() {
    for id in [
        "rs/classic_control/cart_pole",
        "rs/classic_control/mountain_car",
        "rs/classic_control/acrobot",
        "rs/classic_control/flappy",
        "rs/classic_control/pendulum",
        "rs/classic_control/mountain_car_continuous",
        "rs/classic_control/point_mass",
        "rs/classic_control/cart_pole_swing_up",
        "rs/toy_text/frozen_lake",
        "rs/toy_text/cliff_walking",
        "rs/toy_text/taxi",
        "rs/toy_text/blackjack",
        "rs/toy_text/grid_world",
    ] {
        for mode in [
            VectorAutoResetMode::NextStep,
            VectorAutoResetMode::SameStep,
            VectorAutoResetMode::Disabled,
        ] {
            for lanes in [1, 8, 64] {
                compare(id, lanes, mode);
            }
        }
    }
}
#[test]
fn classic_control_matches_at_1024_lanes() {
    compare(
        "rs/classic_control/pendulum",
        1024,
        VectorAutoResetMode::SameStep,
    );
}
#[cfg(feature = "rapier")]
#[test]
fn all_four_rapier_rows_match_at_1_8_64_lanes() {
    for id in [
        "rs/physics/lander",
        "rs/physics/lander_continuous",
        "rs/physics/reacher",
        "rs/physics/pusher",
    ] {
        for mode in [
            VectorAutoResetMode::NextStep,
            VectorAutoResetMode::SameStep,
            VectorAutoResetMode::Disabled,
        ] {
            for lanes in [1, 8, 64] {
                compare(id, lanes, mode);
            }
        }
    }
}
#[test]
fn sync_split_phase_refusal_and_async_parameter_updates() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let cfg = NativeVectorEnvConfig::new("rs/classic_control/cart_pole", 2);
    let AnyNativeFamilyVectorEnv::Discrete(mut sync) =
        catalog.make_family_vector(cfg.clone()).unwrap()
    else {
        panic!()
    };
    assert!(
        sync.reset_async(VectorResetOptions::new())
            .unwrap_err()
            .to_string()
            .contains("vectorization_mode=async")
    );
    let mut asynchronous = catalog
        .make_family_vector(
            cfg.clone()
                .with_vectorization_mode(VectorizationMode::Async),
        )
        .unwrap();
    let map = std::collections::BTreeMap::from([(
        "gravity".to_string(),
        gymnasium_core::InfoValue::F64(8.0),
    )]);
    asynchronous.set_all_params_map(&map).unwrap();
    assert_eq!(
        asynchronous.worker_params_map(1).unwrap()["gravity"],
        gymnasium_core::InfoValue::F64(8.0)
    );
    asynchronous
        .set_worker_params_map(
            0,
            &std::collections::BTreeMap::from([(
                "gravity".to_string(),
                gymnasium_core::InfoValue::F64(9.0),
            )]),
        )
        .unwrap();
    assert_eq!(
        asynchronous.worker_params_map(0).unwrap()["gravity"],
        gymnasium_core::InfoValue::F64(9.0)
    );
    assert_eq!(
        asynchronous.worker_params_map(1).unwrap()["gravity"],
        gymnasium_core::InfoValue::F64(8.0)
    );
    assert!(
        catalog
            .make_batch(cfg.with_vectorization_mode(VectorizationMode::Async))
            .unwrap_err()
            .to_string()
            .contains("asynchronous")
    );
}
