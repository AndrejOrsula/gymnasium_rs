#![cfg(feature = "ndarray")]

//! Independent transition oracle for the native 4x4 FrozenLake implementation.

use gymnasium_core::backend::TensorLike;
use gymnasium_core::{Env, ResetOptions};
use gymnasium_envs::{
    DiscreteAction, FrozenLakeConfig, FrozenLakeEnv, FrozenLakeParams, FrozenLakeState,
};

// Literal fixture, authored independently from the production module.
const BOARD: [u8; 16] = *b"SFFFFHFHFFFHHFFG";

// Actions are left, down, right, up. Each pair is a row/column delta.
const DELTAS: [(isize, isize); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

fn config(position: usize, seed: u64, slippery_rate: f64) -> FrozenLakeConfig {
    FrozenLakeConfig {
        seed: Some(seed),
        initial_state: Some(FrozenLakeState::new(position)),
        params: FrozenLakeParams { slippery_rate },
        ..FrozenLakeConfig::default()
    }
}

fn observation_position(observation: &[f32]) -> usize {
    assert_eq!(observation.len(), 16);
    let active: Vec<_> = observation
        .iter()
        .enumerate()
        .filter_map(|(index, value)| (*value == 1.0).then_some(index))
        .collect();
    assert_eq!(active.len(), 1, "observation must be one-hot");
    assert!(
        observation
            .iter()
            .all(|value| *value == 0.0 || *value == 1.0)
    );
    active[0]
}

fn oracle_move(position: usize, action: usize) -> usize {
    let row = (position / 4).cast_signed();
    let column = (position % 4).cast_signed();
    let (row_delta, column_delta) = DELTAS[action];
    let next_row = (row + row_delta).clamp(0, 3) as usize;
    let next_column = (column + column_delta).clamp(0, 3) as usize;
    next_row * 4 + next_column
}

fn terminal(position: usize) -> bool {
    matches!(BOARD[position], b'H' | b'G')
}

#[test]
fn slippery_outcome_frequencies_match_configured_probability_masses() {
    const SAMPLES: usize = 2048;
    const TOLERANCE: f64 = 0.05;
    // The tolerance is about 4.8 standard errors for the one-third masses and over
    // 7 for the 0.1 masses, while rejecting a sizeable shift between outcome weights.
    for (seed, rate, expected) in [
        (101, 0.2, [0.8, 0.1, 0.1]),
        (202, 2.0 / 3.0, [1.0 / 3.0; 3]),
    ] {
        let mut env = FrozenLakeEnv::new(config(0, seed, rate)).unwrap();
        env.reset().unwrap();
        let mut counts = [0usize; 3];

        for _ in 0..SAMPLES {
            env.reset_with(ResetOptions::new().with_initial_state(vec![0.0]))
                .unwrap();
            let step = env.step(FrozenLakeEnv::action(2).unwrap()).unwrap();
            let position = observation_position(step.observation.as_slice_memory_order().unwrap());
            let count = match position {
                1 => &mut counts[0],
                4 => &mut counts[1],
                0 => &mut counts[2],
                _ => panic!("unexpected slippery cell {position}"),
            };
            *count += 1;
        }

        assert_eq!(counts.iter().sum::<usize>(), SAMPLES);
        for (position, (count, probability)) in
            [1, 4, 0].into_iter().zip(counts.into_iter().zip(expected))
        {
            let frequency = count as f64 / SAMPLES as f64;
            assert!(
                (frequency - probability).abs() <= TOLERANCE,
                "rate {rate}, cell {position}: count {count}/{SAMPLES}, frequency {frequency}, expected {probability} ± {TOLERANCE}"
            );
        }
    }
}

#[test]
fn deterministic_transitions_match_literal_board_for_every_cell_and_action() {
    for position in 0..16 {
        for action in 0..4 {
            let mut env = FrozenLakeEnv::new(config(position, 17, 0.0)).unwrap();
            let reset = env.reset().unwrap();
            assert_eq!(
                observation_position(reset.observation.as_slice_memory_order().unwrap()),
                position
            );

            let (expected_position, expected_reward, expected_terminated) = if terminal(position) {
                (position, 0.0, true)
            } else {
                let next = oracle_move(position, action);
                (next, f32::from(BOARD[next] == b'G'), terminal(next))
            };
            let step = env.step(FrozenLakeEnv::action(action).unwrap()).unwrap();
            assert_eq!(
                observation_position(step.observation.as_slice_memory_order().unwrap()),
                expected_position,
                "from cell {position}, action {action}"
            );
            assert_eq!(
                step.reward, expected_reward,
                "from cell {position}, action {action}"
            );
            assert_eq!(
                step.terminated, expected_terminated,
                "from cell {position}, action {action}"
            );
            assert!(!step.truncated);
        }
    }
}

#[test]
fn slippery_steps_stay_within_the_three_independent_outcomes_and_replay_by_seed() {
    // From the start, action right can resolve to right, down, or up. Boundary clamping
    // maps those moves to cells 1, 4, and 0. This checks the support, not RNG draw parity.
    let mut observed = Vec::new();
    for seed in 0..64 {
        let mut first = FrozenLakeEnv::new(config(0, seed, 2.0 / 3.0)).unwrap();
        let mut replay = FrozenLakeEnv::new(config(0, seed, 2.0 / 3.0)).unwrap();
        first.reset().unwrap();
        replay.reset().unwrap();

        let first_step = first.step(FrozenLakeEnv::action(2).unwrap()).unwrap();
        let replay_step = replay.step(FrozenLakeEnv::action(2).unwrap()).unwrap();
        let position =
            observation_position(first_step.observation.as_slice_memory_order().unwrap());
        assert!(
            [0, 1, 4].contains(&position),
            "unexpected slippery cell {position}"
        );
        assert_eq!(
            first_step.observation, replay_step.observation,
            "seed {seed}"
        );
        assert_eq!(first_step.reward, replay_step.reward, "seed {seed}");
        assert_eq!(first_step.terminated, replay_step.terminated, "seed {seed}");
        observed.push(position);

        // Continue an action sequence and compare the complete seeded replay, including
        // absorbing terminal behavior if either trajectory reaches a hole or the goal.
        for action in [1, 2, 0, 3, 1, 2, 2, 1] {
            let a = first.step(FrozenLakeEnv::action(action).unwrap()).unwrap();
            let b = replay.step(FrozenLakeEnv::action(action).unwrap()).unwrap();
            assert_eq!(a.observation, b.observation, "seed {seed}, action {action}");
            assert_eq!(a.reward, b.reward, "seed {seed}, action {action}");
            assert_eq!(a.terminated, b.terminated, "seed {seed}, action {action}");
            assert_eq!(a.truncated, b.truncated, "seed {seed}, action {action}");
        }
    }
    observed.sort_unstable();
    observed.dedup();
    assert!(
        observed.len() > 1,
        "slipperiness must produce multiple outcomes"
    );
}

#[test]
fn invalid_initial_states_are_rejected_without_changing_live_state() {
    let mut env = FrozenLakeEnv::new(config(2, 29, 0.0)).unwrap();
    env.reset().unwrap();
    let before = env.state();

    for invalid in [vec![1.5], vec![-1.0], vec![16.0], vec![f64::NAN]] {
        let error = match env.reset_with(ResetOptions::new().with_initial_state(invalid)) {
            Ok(_) => panic!("invalid initial_state must be rejected"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("initial_state"), "{error}");
        assert_eq!(env.state(), before, "rejected reset must preserve state");
    }

    let mut construction = config(16, 31, 0.0);
    assert!(FrozenLakeEnv::new(construction.clone()).is_err());
    construction.initial_state = Some(FrozenLakeState::new(15));
    assert!(FrozenLakeEnv::new(construction).is_ok());
}

#[test]
fn invalid_action_does_not_change_state_or_consume_slippery_rng() {
    let mut env = FrozenLakeEnv::new(config(0, 41, 2.0 / 3.0)).unwrap();
    let mut control = FrozenLakeEnv::new(config(0, 41, 2.0 / 3.0)).unwrap();
    env.reset().unwrap();
    control.reset().unwrap();

    let before = env.state();
    assert!(env.step(FrozenLakeEnv::action(4).unwrap()).is_err());
    assert_eq!(env.state(), before, "invalid action must preserve state");
    for malformed in [
        <DiscreteAction as TensorLike<usize>>::from_shape_vec(&[], vec![2]).unwrap(),
        <DiscreteAction as TensorLike<usize>>::from_shape_vec(&[1, 1], vec![2]).unwrap(),
    ] {
        assert!(env.step(malformed).is_err(), "wrong-rank action must fail");
        assert_eq!(env.state(), before, "rejected action must preserve state");
    }

    let actual = env.step(FrozenLakeEnv::action(2).unwrap()).unwrap();
    let expected = control.step(FrozenLakeEnv::action(2).unwrap()).unwrap();
    assert_eq!(actual.observation, expected.observation);
    assert_eq!(actual.reward, expected.reward);
    assert_eq!(actual.terminated, expected.terminated);
    assert_eq!(actual.truncated, expected.truncated);
}
