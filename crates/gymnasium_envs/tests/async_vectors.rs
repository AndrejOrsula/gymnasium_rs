#![cfg(all(feature = "ndarray", not(target_arch = "wasm32")))]
//! Catalog execution strategies must preserve complete seeded outputs for every native row.

use gymnasium_core::{VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorStepReturn};
use gymnasium_envs::NativeFamilyVectorStep::{Continuous, Discrete};
use gymnasium_envs::{
    AnyNativeFamilyVectorEnv, NativeEnvCatalog, NativeVectorEnvConfig, VectorizationMode,
};
use ndarray::ArrayD;
use rand::rngs::StdRng;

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
    use rand::SeedableRng;

    let catalog = NativeEnvCatalog::new().expect("construct native env catalog");
    let cfg = NativeVectorEnvConfig::new(id, lanes)
        .with_seed(21)
        .with_auto_reset_mode(mode);
    let mut sync = catalog
        .make_family_vector(cfg.clone())
        .expect("construct sync vector env");
    let mut asynchronous = catalog
        .make_family_vector(cfg.with_vectorization_mode(VectorizationMode::Async))
        .expect("construct async vector env");
    assert_eq!(sync.spec(), asynchronous.spec());
    let a = sync
        .reset(VectorResetOptions::new().with_base_seed(44))
        .expect("reset sync vector env")
        .into_parts();
    let b = asynchronous
        .reset(VectorResetOptions::new().with_base_seed(44))
        .expect("reset async vector env")
        .into_parts();
    assert_eq!(a, b);
    let mut left_rngs = (0..lanes)
        .map(|lane| StdRng::seed_from_u64(lane as u64))
        .collect::<Vec<_>>();
    let mut right_rngs = (0..lanes)
        .map(|lane| StdRng::seed_from_u64(lane as u64))
        .collect::<Vec<_>>();
    for step in 0..16 {
        let a = sync
            .step_sampled_per_worker(&mut left_rngs)
            .expect("step sync vector env");
        let b = asynchronous
            .step_sampled_per_worker(&mut right_rngs)
            .expect("step async vector env");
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
                sync.reset(opts.clone())
                    .expect("reset sync vector lanes")
                    .into_parts(),
                asynchronous
                    .reset(opts)
                    .expect("reset async vector lanes")
                    .into_parts()
            );
        }
    }
    // Parameter reads and writes still go through the same public catalog vector.
    assert_eq!(
        sync.worker_params_map(0)
            .expect("read sync worker parameters"),
        asynchronous
            .worker_params_map(0)
            .expect("read async worker parameters")
    );
    asynchronous.close().expect("close async vector env");
    sync.close().expect("close sync vector env");
}
#[test]
fn host_rows_match_at_1_8_64_lanes() {
    for id in [
        "rs/classic_control/cart_pole",
        "rs/classic_control/mountain_car",
        "rs/classic_control/acrobot",
        "rs/classic_control/flappy",
        "rs/classic_control/pendulum",
        "rs/classic_control/mountain_car_continuous",
        "rs/classic_control/point_mass",
        "rs/classic_control/cart_pole_swing_up",
        "rs/classic_control/double_cart_pole",
        "rs/classic_control/ball_beam",
        "rs/classic_control/furuta_pendulum",
        "rs/classic_control/quadrotor_2d",
        "rs/control_suite/cartpole_swingup",
        "rs/control_suite/cartpole_swingup_sparse",
        "rs/control_suite/cartpole_balance",
        "rs/control_suite/cartpole_balance_sparse",
        "rs/toy_text/frozen_lake",
        "rs/toy_text/cliff_walking",
        "rs/toy_text/taxi",
        "rs/toy_text/blackjack",
        "rs/toy_text/grid_world",
        "rs/board_games/four_in_a_row",
        "rs/board_games/reversi",
        "rs/combinatorial/tsp",
        "rs/combinatorial/knapsack",
        "rs/board_games/block_tower",
        "rs/arcade/volleyball",
        "rs/arcade/air_hockey",
        "rs/arcade/paddle_ball",
        "rs/maze/beacon",
        "rs/maze/keys",
        "rs/maze/recall",
        "rs/fields/fluid_herding",
        "rs/fields/wildfire",
        "rs/fields/pattern_sculpting",
        "rs/fields/cell_garden",
        "rs/fields/echo_locate",
        "rs/swarm/shepherd",
        "rs/meta/hidden_lander",
        "rs/swarm/flocking",
        "rs/swarm/target_tracking",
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
fn lander_reacher_and_pusher_rows_match_at_1_8_64_lanes() {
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
#[cfg(feature = "rapier")]
#[test]
fn locomotion_and_control_suite_rows_match_at_1_and_8_lanes() {
    for id in [
        "rs/physics/half_cheetah",
        "rs/physics/hopper",
        "rs/physics/walker2d",
        "rs/control_suite/cheetah_run",
        "rs/control_suite/walker_walk",
        "rs/control_suite/walker_run",
        "rs/control_suite/finger_spin",
        "rs/physics/inverted_pendulum",
        "rs/physics/inverted_double_pendulum",
        "rs/physics/swimmer",
        "rs/control_suite/walker_stand",
        "rs/control_suite/pendulum_swingup",
        "rs/control_suite/acrobot_swingup",
        "rs/control_suite/acrobot_swingup_sparse",
        "rs/control_suite/reacher_easy",
        "rs/control_suite/reacher_hard",
        "rs/control_suite/point_mass_easy",
        "rs/control_suite/swimmer_swimmer6",
        "rs/control_suite/swimmer_swimmer15",
        "rs/control_suite/cartpole_two_poles",
        "rs/control_suite/cartpole_three_poles",
        "rs/control_suite/hopper_stand",
        "rs/control_suite/hopper_hop",
        #[cfg(feature = "rapier3d")]
        "rs/physics/ant",
        #[cfg(feature = "rapier3d")]
        "rs/physics/humanoid",
        #[cfg(feature = "rapier3d")]
        "rs/physics/humanoid_standup",
    ] {
        for mode in [VectorAutoResetMode::NextStep, VectorAutoResetMode::SameStep] {
            for lanes in [1, 8] {
                compare(id, lanes, mode);
            }
        }
    }
}
#[test]
fn sync_split_phase_refusal_and_async_parameter_updates() {
    use gymnasium_core::InfoValue;
    use std::collections::BTreeMap;

    let catalog = NativeEnvCatalog::new().expect("construct native env catalog");
    let cfg = NativeVectorEnvConfig::new("rs/classic_control/cart_pole", 2);
    let AnyNativeFamilyVectorEnv::Discrete(mut sync) = catalog
        .make_family_vector(cfg.clone())
        .expect("construct sync vector env")
    else {
        panic!("CartPole catalog entry has a discrete action family")
    };
    let error = sync.reset_async(VectorResetOptions::new()).unwrap_err();
    assert!(
        error.to_string().contains("vectorization_mode=async"),
        "{error}"
    );
    let mut asynchronous = catalog
        .make_family_vector(
            cfg.clone()
                .with_vectorization_mode(VectorizationMode::Async),
        )
        .expect("construct async vector env");
    let map = BTreeMap::from([("gravity".to_string(), InfoValue::F64(8.0))]);
    asynchronous
        .set_all_params_map(&map)
        .expect("set parameters for all async workers");
    assert_eq!(
        asynchronous
            .worker_params_map(1)
            .expect("read async worker 1 parameters")["gravity"],
        InfoValue::F64(8.0)
    );
    asynchronous
        .set_worker_params_map(
            0,
            &BTreeMap::from([("gravity".to_string(), InfoValue::F64(9.0))]),
        )
        .expect("set parameters for async worker 0");
    assert_eq!(
        asynchronous
            .worker_params_map(0)
            .expect("read async worker 0 parameters")["gravity"],
        InfoValue::F64(9.0)
    );
    assert_eq!(
        asynchronous
            .worker_params_map(1)
            .expect("read async worker 1 parameters")["gravity"],
        InfoValue::F64(8.0)
    );
    let error = catalog
        .make_batch(cfg.with_vectorization_mode(VectorizationMode::Async))
        .unwrap_err();
    assert!(error.to_string().contains("asynchronous"), "{error}");
}
