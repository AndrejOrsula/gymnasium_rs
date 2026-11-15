//! Contract tests for parameter schemas on native toy-text environments.

#![cfg(feature = "ndarray")]

use std::collections::BTreeMap;

use gymnasium_core::{Env, EnvParams, InfoValue, ParameterizedEnv, ResetOptions};
use gymnasium_envs::{
    BlackjackConfig, BlackjackEnv, BlackjackParams, BlackjackState, CliffWalkingConfig,
    CliffWalkingEnv, CliffWalkingParams, CliffWalkingState, FrozenLakeConfig, FrozenLakeEnv,
    FrozenLakeParams, FrozenLakeState, GridWorldConfig, GridWorldEnv, GridWorldParams, TaxiConfig,
    TaxiEnv, TaxiParams, TaxiState,
};

fn params(entries: &[(&str, InfoValue)]) -> BTreeMap<String, InfoValue> {
    entries
        .iter()
        .map(|(key, value)| ((*key).to_owned(), value.clone()))
        .collect()
}

fn f64_param(value: f64) -> InfoValue {
    InfoValue::F64(value)
}

#[test]
fn continuous_parameter_schemas_accept_endpoints_and_reject_adjacent_or_non_finite_values() {
    let just_above_one = f64::from_bits(1.0_f64.to_bits() + 1);
    let just_below_minus_one = f64::from_bits((-1.0_f64).to_bits() + 1);

    for edge in [0.0, 1.0] {
        assert!(FrozenLakeParams::from_values_checked(&[edge]).is_ok());
        assert!(GridWorldParams::from_values_checked(&[edge, -0.5]).is_ok());
    }
    for bad in [
        -f64::from_bits(1),
        just_above_one,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        assert!(
            FrozenLakeParams::from_values_checked(&[bad]).is_err(),
            "{bad}"
        );
        assert!(
            GridWorldParams::from_values_checked(&[bad, -0.5]).is_err(),
            "{bad}"
        );
    }

    for edge in [-1.0, 0.0] {
        assert!(GridWorldParams::from_values_checked(&[0.5, edge]).is_ok());
    }
    for bad in [
        just_below_minus_one,
        f64::from_bits(1),
        f64::NAN,
        f64::INFINITY,
    ] {
        assert!(
            GridWorldParams::from_values_checked(&[0.5, bad]).is_err(),
            "{bad}"
        );
    }

    for edge in [-10.0, 0.0] {
        assert!(CliffWalkingParams::from_values_checked(&[edge, -100.0]).is_ok());
    }
    for edge in [-1000.0, 0.0] {
        assert!(CliffWalkingParams::from_values_checked(&[-1.0, edge]).is_ok());
    }
    for bad in [
        just_below_minus_one * 10.0,
        f64::from_bits(1),
        f64::NAN,
        f64::NEG_INFINITY,
    ] {
        assert!(
            CliffWalkingParams::from_values_checked(&[bad, -100.0]).is_err(),
            "{bad}"
        );
    }
    for bad in [
        -1_000.000_000_000_000_2,
        f64::from_bits(1),
        f64::NAN,
        f64::INFINITY,
    ] {
        assert!(
            CliffWalkingParams::from_values_checked(&[-1.0, bad]).is_err(),
            "{bad}"
        );
    }

    for (step, illegal, success) in [(-10.0, -100.0, 0.0), (0.0, 0.0, 100.0)] {
        assert!(TaxiParams::from_values_checked(&[step, illegal, success]).is_ok());
    }
    for values in [
        [-10.000_000_000_000_002, -10.0, 20.0],
        [0.0, -100.000_000_000_000_01, 20.0],
        [-1.0, -10.0, -f64::from_bits(1)],
        [f64::NAN, -10.0, 20.0],
        [-1.0, f64::INFINITY, 20.0],
        [-1.0, -10.0, f64::NEG_INFINITY],
    ] {
        assert!(
            TaxiParams::from_values_checked(&values).is_err(),
            "{values:?}"
        );
    }
}

#[test]
fn invalid_dynamic_parameter_writes_leave_live_state_and_parameters_unchanged() {
    let mut lake = FrozenLakeEnv::new(FrozenLakeConfig::default().with_seed(3)).unwrap();
    lake.reset().unwrap();
    let lake_state = lake.state();
    let lake_params = *lake.params();
    for value in [
        f64::NAN,
        f64::NEG_INFINITY,
        -f64::from_bits(1),
        1.0 + f64::EPSILON,
    ] {
        assert!(
            lake.set_params(FrozenLakeParams {
                slippery_rate: value
            })
            .is_err()
        );
        assert_eq!(lake.state(), lake_state);
        assert_eq!(*lake.params(), lake_params);
    }

    let mut cliff = CliffWalkingEnv::new(CliffWalkingConfig::default()).unwrap();
    cliff.reset().unwrap();
    let cliff_state = cliff.state();
    let cliff_params = *cliff.params();
    for candidate in [
        CliffWalkingParams {
            step_reward: 0.0_f64.next_up(),
            cliff_reward: -100.0,
        },
        CliffWalkingParams {
            step_reward: -1.0,
            cliff_reward: f64::NEG_INFINITY,
        },
    ] {
        assert!(cliff.set_params(candidate).is_err());
        assert_eq!(cliff.state(), cliff_state);
        assert_eq!(*cliff.params(), cliff_params);
    }

    let mut grid = GridWorldEnv::new(GridWorldConfig::default()).unwrap();
    grid.reset().unwrap();
    let grid_state = grid.state();
    let grid_params = *grid.params();
    for candidate in [
        GridWorldParams {
            slipperiness: 0.0,
            step_cost: f64::NAN,
        },
        GridWorldParams {
            slipperiness: 1.0_f64.next_up(),
            step_cost: -0.01,
        },
    ] {
        assert!(grid.set_params(candidate).is_err());
        assert_eq!(grid.state(), grid_state);
        assert_eq!(*grid.params(), grid_params);
    }

    let mut taxi = TaxiEnv::new(TaxiConfig::default()).unwrap();
    taxi.reset().unwrap();
    let taxi_state = taxi.state();
    let taxi_params = *taxi.params();
    for candidate in [
        TaxiParams {
            step_reward: (-10.0_f64).next_down(),
            ..taxi_params
        },
        TaxiParams {
            illegal_reward: f64::NAN,
            ..taxi_params
        },
        TaxiParams {
            success_reward: 100.0_f64.next_up(),
            ..taxi_params
        },
    ] {
        assert!(taxi.set_params(candidate).is_err(), "{candidate:?}");
        assert_eq!(taxi.state(), taxi_state);
        assert_eq!(*taxi.params(), taxi_params);
    }

    let mut blackjack = BlackjackEnv::new(BlackjackConfig::default().with_seed(4)).unwrap();
    blackjack.reset().unwrap();
    let blackjack_state = blackjack.state();
    let blackjack_params = *blackjack.params();
    assert!(
        blackjack
            .reset_with(
                ResetOptions::new()
                    .with_params(params(&[("natural", f64_param(0.5))]))
                    .with_initial_state([20.0, 0.0, 0.0, 17.0, 0.0, 0.0, 10.0]),
            )
            .is_err()
    );
    assert_eq!(blackjack.state(), blackjack_state);
    assert_eq!(*blackjack.params(), blackjack_params);
}

#[test]
fn frozen_lake_slip_probability_endpoints_have_independent_known_outcomes() {
    let make = |slippery_rate| {
        FrozenLakeEnv::new(FrozenLakeConfig {
            seed: Some(77),
            params: FrozenLakeParams { slippery_rate },
            ..FrozenLakeConfig::default()
        })
        .unwrap()
    };
    let mut dry = make(0.0);
    dry.reset().unwrap();
    let step = dry.step(FrozenLakeEnv::action(2).unwrap()).unwrap();
    assert_eq!(dry.state(), Some(FrozenLakeState::new(1)));
    assert_eq!(step.reward, 0.0);

    let mut always_slips = make(1.0);
    always_slips.reset().unwrap();
    for _ in 0..12 {
        let mut trial = make(1.0);
        trial.reset().unwrap();
        let result = trial.step(FrozenLakeEnv::action(2).unwrap()).unwrap();
        assert!([0, 4].contains(&trial.state().unwrap().position));
        assert_eq!(result.reward, 0.0);
    }
}

#[test]
fn all_blackjack_rule_switch_combinations_are_valid_and_pay_known_natural_outcomes() {
    let natural = BlackjackState::new(
        21, true, // Player has a usable ace.
        true, // Player has a natural blackjack.
        20, false, // Dealer has no usable ace.
        false, // Dealer has no natural blackjack.
        10,
    );
    for (natural_rule, sab_rule, expected_reward) in [
        (false, false, 1.0),
        (true, false, 1.5),
        (false, true, 1.0),
        (true, true, 1.0),
    ] {
        let candidate = BlackjackParams {
            natural: natural_rule,
            sab: sab_rule,
        };
        assert!(BlackjackParams::from_values_checked(&candidate.to_values()).is_ok());
        let mut env = BlackjackEnv::new(
            BlackjackConfig::default()
                .with_initial_state(natural)
                .with_seed(8)
                .with_params(candidate),
        )
        .unwrap();
        env.reset().unwrap();
        let result = env.step(BlackjackEnv::action(0).unwrap()).unwrap();
        assert_eq!(result.reward, expected_reward, "{candidate:?}");
        assert!(result.terminated);
    }
    for bad in [
        [0.5, 0.0],
        [0.0, 0.5],
        [f64::NAN, 0.0],
        [0.0, f64::INFINITY],
    ] {
        assert!(
            BlackjackParams::from_values_checked(&bad).is_err(),
            "{bad:?}"
        );
    }
}

#[test]
fn successful_parameter_and_pinned_state_resets_apply_together() {
    let mut lake = FrozenLakeEnv::new(FrozenLakeConfig::default()).unwrap();
    lake.reset().unwrap();
    lake.reset_with(
        ResetOptions::new()
            .with_params(params(&[("slippery_rate", f64_param(0.0))]))
            .with_initial_state([14.0]),
    )
    .unwrap();
    let goal = lake.step(FrozenLakeEnv::action(2).unwrap()).unwrap();
    assert_eq!(goal.reward, 1.0);
    assert!(goal.terminated);

    let mut cliff = CliffWalkingEnv::new(CliffWalkingConfig::default()).unwrap();
    cliff.reset().unwrap();
    cliff
        .reset_with(
            ResetOptions::new()
                .with_params(params(&[("cliff_reward", f64_param(-37.0))]))
                .with_initial_state([36.0]),
        )
        .unwrap();
    let fall = cliff.step(CliffWalkingEnv::action(1).unwrap()).unwrap();
    assert_eq!(fall.reward, -37.0);
    assert_eq!(cliff.state(), Some(CliffWalkingState::new(36)));

    let mut taxi = TaxiEnv::new(TaxiConfig::default()).unwrap();
    taxi.reset().unwrap();
    taxi.reset_with(
        ResetOptions::new()
            .with_params(params(&[("success_reward", f64_param(43.0))]))
            .with_initial_state([0.0, 0.0, 4.0, 0.0]),
    )
    .unwrap();
    let delivered = taxi.step(TaxiEnv::action(5).unwrap()).unwrap();
    assert_eq!(delivered.reward, 43.0);
    assert!(delivered.terminated);
    assert_eq!(taxi.state(), Some(TaxiState::new(0, 0, 0, 0)));

    let mut grid = GridWorldEnv::new(GridWorldConfig::default()).unwrap();
    grid.reset().unwrap();
    grid.reset_with(
        ResetOptions::new()
            .with_params(params(&[("step_cost", f64_param(-0.25))]))
            .with_initial_state([22.0]),
    )
    .unwrap();
    let step = grid.step(GridWorldEnv::action(1).unwrap()).unwrap();
    assert_eq!(step.reward, -0.25);
    assert!(!step.terminated);

    let natural = BlackjackState::new(
        21, true, // Player has a usable ace.
        true, // Player has a natural blackjack.
        20, false, // Dealer has no usable ace.
        false, // Dealer has no natural blackjack.
        10,
    );
    let mut blackjack = BlackjackEnv::new(BlackjackConfig::default()).unwrap();
    blackjack.reset().unwrap();
    blackjack
        .reset_with(
            ResetOptions::new()
                .with_params(params(&[("natural", InfoValue::Bool(true))]))
                .with_initial_state([21.0, 1.0, 1.0, 20.0, 0.0, 0.0, 10.0]),
        )
        .unwrap();
    let payout = blackjack.step(BlackjackEnv::action(0).unwrap()).unwrap();
    assert_eq!(payout.reward, 1.5);
    assert_eq!(blackjack.state(), Some(natural));
}
