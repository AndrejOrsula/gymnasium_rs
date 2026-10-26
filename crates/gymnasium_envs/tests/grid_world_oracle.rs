#![cfg(feature = "ndarray")]

//! Independent transition oracle for the native 5x5 GridWorld contract.

use gymnasium_core::{Env, ResetOptions};
use gymnasium_envs::{GridWorldConfig, GridWorldEnv, GridWorldParams, GridWorldState, Observation};

// The published row-major map: S...# / .#..H / ...#. / #..H. / ....G.
const BOARD: [u8; 25] = *b"S...#.#..H...#.#..H.....G";

// Literal observation planes in the documented order: walls, hazards, goal, start.
const WALLS: [f32; 25] = [
    0., 0., 0., 0., 1., 0., 1., 0., 0., 0., 0., 0., 0., 1., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0.,
    0.,
];
const HAZARDS: [f32; 25] = [
    0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0.,
    0.,
];
const GOAL: [f32; 25] = [
    0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    1.,
];
const START: [f32; 25] = [
    1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
    0.,
];

// Action indices follow the public contract: up, right, down, left.
const DELTAS: [(isize, isize); 4] = [(-1, 0), (0, 1), (1, 0), (0, -1)];

fn make_env(position: usize, seed: u64, slipperiness: f64) -> GridWorldEnv {
    GridWorldEnv::new(GridWorldConfig {
        seed: Some(seed),
        initial_state: Some(GridWorldState::new(position)),
        params: GridWorldParams {
            slipperiness,
            ..GridWorldParams::default()
        },
        ..GridWorldConfig::default()
    })
    .expect("GridWorld environment construction succeeds")
}

fn expected_observation(position: usize) -> Vec<f32> {
    let mut expected = Vec::with_capacity(125);
    expected.extend_from_slice(&WALLS);
    expected.extend_from_slice(&HAZARDS);
    expected.extend_from_slice(&GOAL);
    expected.extend_from_slice(&START);
    let mut agent = [0.0; 25];
    agent[position] = 1.0;
    expected.extend_from_slice(&agent);
    expected
}

fn observation_values(observation: &Observation) -> &[f32] {
    observation
        .as_slice_memory_order()
        .expect("observation exposes its contiguous memory-order slice")
}

fn expected_move(position: usize, action: usize) -> usize {
    let row = (position / 5).cast_signed();
    let column = (position % 5).cast_signed();
    let (row_delta, column_delta) = DELTAS[action];
    let candidate_row = row + row_delta;
    let candidate_column = column + column_delta;
    if !(0..5).contains(&candidate_row) || !(0..5).contains(&candidate_column) {
        return position;
    }
    let candidate = candidate_row as usize * 5 + candidate_column as usize;
    if BOARD[candidate] == b'#' {
        position
    } else {
        candidate
    }
}

fn expected_step(position: usize, action: usize) -> (usize, f32, bool) {
    if matches!(BOARD[position], b'H' | b'G') {
        return (position, 0.0, true);
    }
    let next = expected_move(position, action);
    match BOARD[next] {
        b'H' => (next, -1.0, true),
        b'G' => (next, 1.0, true),
        _ => (next, -0.01, false),
    }
}

#[test]
fn slippery_outcome_frequencies_match_configured_probability_masses() {
    const SAMPLES: usize = 2048;
    const TOLERANCE: f64 = 0.05;
    // The intended move is blocked by the wall at cell 13; perpendicular moves reach 7 and 17.
    // At the 0.3 masses, this tolerance spans about 4.9 standard errors.
    for (seed, slipperiness, expected) in [(303, 0.2, [0.1, 0.8, 0.1]), (404, 0.6, [0.3, 0.4, 0.3])]
    {
        let mut env = make_env(12, seed, slipperiness);
        env.reset().expect("GridWorld reset succeeds");
        let mut counts = [0usize; 3];

        for _ in 0..SAMPLES {
            env.reset_with(ResetOptions::new().with_initial_state(vec![12.0]))
                .expect("GridWorld reset with pinned initial state succeeds");
            env.step(
                GridWorldEnv::action(1)
                    .expect("GridWorld scalar action array construction succeeds"),
            )
            .expect("GridWorld step with action 1 succeeds");
            let position = env
                .state()
                .expect("GridWorld state exists after reset and step")
                .position;
            let count = match position {
                7 => &mut counts[0],
                12 => &mut counts[1],
                17 => &mut counts[2],
                _ => panic!("unexpected slippery cell {position}"),
            };
            *count += 1;
        }

        assert_eq!(counts.iter().sum::<usize>(), SAMPLES);
        for (position, (count, probability)) in [7, 12, 17]
            .into_iter()
            .zip(counts.into_iter().zip(expected))
        {
            let frequency = count as f64 / SAMPLES as f64;
            assert!(
                (frequency - probability).abs() <= TOLERANCE,
                "slipperiness {slipperiness}, cell {position}: count {count}/{SAMPLES}, frequency {frequency}, expected {probability} ± {TOLERANCE}"
            );
        }
    }
}

#[test]
fn literal_map_and_all_observation_planes_match_at_every_valid_position() {
    for (position, tile) in BOARD.iter().copied().enumerate() {
        if tile == b'#' {
            continue;
        }
        let mut env = make_env(position, 11, 0.0);
        let reset = env.reset().expect("GridWorld reset succeeds");
        assert_eq!(
            observation_values(&reset.observation),
            expected_observation(position),
            "reset observation at cell {position}"
        );
    }
}

#[test]
fn every_deterministic_transition_matches_the_literal_board_oracle() {
    for (position, tile) in BOARD.iter().copied().enumerate() {
        if tile == b'#' {
            continue;
        }
        for action in 0..4 {
            let mut env = make_env(position, 17, 0.0);
            env.reset().expect("GridWorld reset succeeds");
            let (next, reward, terminated) = expected_step(position, action);
            let result = env
                .step(
                    GridWorldEnv::action(action)
                        .expect("GridWorld scalar action array construction succeeds"),
                )
                .expect("GridWorld step with the selected action succeeds");

            assert_eq!(env.state(), Some(GridWorldState::new(next)));
            assert_eq!(
                observation_values(&result.observation),
                expected_observation(next)
            );
            assert_eq!(result.reward, reward, "cell {position}, action {action}");
            assert_eq!(
                result.terminated, terminated,
                "cell {position}, action {action}"
            );
            assert!(!result.truncated, "cell {position}, action {action}");
        }
    }
}

#[test]
fn known_safe_route_reaches_goal_without_touching_a_hazard() {
    let mut env = make_env(0, 23, 0.0);
    env.reset().expect("GridWorld reset succeeds");
    for (action, position) in [(2, 5), (2, 10), (1, 11), (1, 12), (2, 17), (2, 22), (1, 23)] {
        let result = env
            .step(
                GridWorldEnv::action(action)
                    .expect("GridWorld scalar action array construction succeeds"),
            )
            .expect("GridWorld step with the selected route action succeeds");
        assert_eq!(env.state(), Some(GridWorldState::new(position)));
        assert_eq!(result.reward, -0.01);
        assert!(!result.terminated);
    }
    let goal = env
        .step(GridWorldEnv::action(1).expect("GridWorld scalar action array construction succeeds"))
        .expect("GridWorld step onto the goal succeeds");
    assert_eq!(env.state(), Some(GridWorldState::new(24)));
    assert_eq!(goal.reward, 1.0);
    assert!(goal.terminated);
}

#[test]
fn perpendicular_slips_are_supported_and_replay_for_equal_seeds() {
    let mut observed = Vec::new();
    for seed in 0..64 {
        let mut first = make_env(12, seed, 0.6);
        let mut replay = make_env(12, seed, 0.6);
        first.reset().expect("first GridWorld reset succeeds");
        replay.reset().expect("replay GridWorld reset succeeds");

        // Right may go up/down, or stay in place when its intended cell is a wall.
        let a = first
            .step(
                GridWorldEnv::action(1)
                    .expect("GridWorld scalar action array construction succeeds"),
            )
            .expect("first GridWorld step with action 1 succeeds");
        let b = replay
            .step(
                GridWorldEnv::action(1)
                    .expect("GridWorld scalar action array construction succeeds"),
            )
            .expect("replay GridWorld step with action 1 succeeds");
        let position = first
            .state()
            .expect("first GridWorld state exists after reset and step")
            .position;
        assert!([7, 12, 17].contains(&position), "seed {seed}: {position}");
        assert_eq!(
            observation_values(&a.observation),
            observation_values(&b.observation),
            "seed {seed}"
        );
        assert_eq!(a.reward, b.reward, "seed {seed}");
        assert_eq!(a.terminated, b.terminated, "seed {seed}");
        observed.push(position);

        for action in [0, 3, 2, 1, 1, 0, 2] {
            let a = first
                .step(
                    GridWorldEnv::action(action)
                        .expect("GridWorld scalar action array construction succeeds"),
                )
                .expect("first replayed GridWorld step succeeds");
            let b = replay
                .step(
                    GridWorldEnv::action(action)
                        .expect("GridWorld scalar action array construction succeeds"),
                )
                .expect("second replayed GridWorld step succeeds");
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
        "slipperiness should produce varied outcomes; observed positions: {observed:?}"
    );
}

#[test]
fn rejected_pinned_states_and_actions_preserve_state_and_random_stream() {
    let mut env = make_env(12, 41, 0.6);
    let mut control = make_env(12, 41, 0.6);
    env.reset().expect("GridWorld reset succeeds");
    control.reset().expect("control GridWorld reset succeeds");

    for invalid in [vec![4.0], vec![6.0], vec![25.0], vec![1.5], vec![f64::NAN]] {
        let before = env.state();
        assert!(
            env.reset_with(ResetOptions::new().with_initial_state(invalid))
                .is_err()
        );
        assert_eq!(env.state(), before, "rejected pinned reset changed state");
    }

    let before = env.state();
    assert!(
        env.step(
            GridWorldEnv::action(4).expect("GridWorld scalar action array construction succeeds")
        )
        .is_err()
    );
    assert_eq!(env.state(), before, "rejected action changed state");

    let actual = env
        .step(GridWorldEnv::action(1).expect("GridWorld scalar action array construction succeeds"))
        .expect("GridWorld step after rejected action succeeds");
    let expected = control
        .step(GridWorldEnv::action(1).expect("GridWorld scalar action array construction succeeds"))
        .expect("control GridWorld step after rejected action succeeds");
    assert_eq!(actual.observation, expected.observation);
    assert_eq!(actual.reward, expected.reward);
    assert_eq!(actual.terminated, expected.terminated);
    assert_eq!(actual.truncated, expected.truncated);
}

#[test]
fn wrong_rank_singleton_actions_preserve_state_and_random_stream() {
    let mut env = make_env(12, 43, 0.6);
    let mut control = make_env(12, 43, 0.6);
    env.reset().expect("GridWorld reset succeeds");
    control.reset().expect("control GridWorld reset succeeds");

    let invalid_actions = [
        ndarray::Array::from_elem(ndarray::IxDyn(&[]), 1),
        ndarray::Array::from_elem(ndarray::IxDyn(&[1, 1]), 1),
    ];
    for invalid in invalid_actions {
        let before = env.state();
        assert!(env.step(invalid).is_err());
        assert_eq!(env.state(), before, "rejected action changed state");
    }

    let actual = env
        .step(GridWorldEnv::action(1).expect("GridWorld scalar action array construction succeeds"))
        .expect("GridWorld step after rejected actions succeeds");
    let expected = control
        .step(GridWorldEnv::action(1).expect("GridWorld scalar action array construction succeeds"))
        .expect("control GridWorld step after rejected actions succeeds");
    assert_eq!(actual.observation, expected.observation);
    assert_eq!(actual.reward, expected.reward);
    assert_eq!(actual.terminated, expected.terminated);
    assert_eq!(actual.truncated, expected.truncated);
}
