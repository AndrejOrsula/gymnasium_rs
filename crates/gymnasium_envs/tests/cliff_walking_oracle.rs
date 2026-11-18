//! Oracle checks for the native CliffWalking environment.
#![cfg(feature = "ndarray")]

use std::collections::BTreeMap;
use std::iter;

use gymnasium_core::{Env, InfoValue, ParameterizedEnv, ResetOptions};
use gymnasium_envs::{
    CliffWalkingConfig, CliffWalkingEnv, CliffWalkingParams, CliffWalkingState, DiscreteAction,
};
use ndarray::{ArrayD, IxDyn};

// An explicit board keeps the expected cliff and goal cells independent of the
// environment's row-major constants and transition helper.
const BOARD: [&[u8; 12]; 4] = [
    b"............",
    b"............",
    b"............",
    b"SCCCCCCCCCCG",
];

const START: (usize, usize) = (3, 0);
const GOAL: (usize, usize) = (3, 11);
const DELTAS: [(isize, isize); 4] = [(-1, 0), (0, 1), (1, 0), (0, -1)];

#[derive(Clone, Copy, Debug)]
struct ExpectedStep {
    position: (usize, usize),
    reward: f32,
    terminated: bool,
}

fn oracle_step(
    position: (usize, usize),
    action: usize,
    params: CliffWalkingParams,
) -> ExpectedStep {
    let (dr, dc) = DELTAS[action];
    let row = (position.0.cast_signed() + dr).clamp(0, 3) as usize;
    let col = (position.1.cast_signed() + dc).clamp(0, 11) as usize;
    match BOARD[row][col] {
        b'C' => ExpectedStep {
            position: START,
            reward: params.cliff_reward as f32,
            terminated: false,
        },
        tile => ExpectedStep {
            position: (row, col),
            reward: params.step_reward as f32,
            terminated: tile == b'G',
        },
    }
}

fn discrete_action(shape: &[usize], values: Vec<usize>) -> DiscreteAction {
    ArrayD::from_shape_vec(IxDyn(shape), values).unwrap()
}

#[test]
fn every_safe_board_cell_and_action_matches_literal_transition_oracle() {
    for params in [
        CliffWalkingParams::default(),
        CliffWalkingParams {
            step_reward: -2.5,
            cliff_reward: -73.0,
        },
    ] {
        for (row, board_row) in BOARD.iter().enumerate() {
            for (col, tile) in board_row.iter().copied().enumerate() {
                if tile == b'C' {
                    continue;
                }

                let position = row * 12 + col;
                for action in 0..DELTAS.len() {
                    let mut env = CliffWalkingEnv::new(
                        CliffWalkingConfig::default()
                            .with_initial_state(CliffWalkingState::new(position))
                            .with_params(params),
                    )
                    .unwrap();
                    let reset = env.reset().unwrap();
                    assert_eq!(reset.observation.as_slice().unwrap(), &[position as f32]);

                    let expected = oracle_step((row, col), action, params);
                    let result = env.step(discrete_action(&[1], vec![action])).unwrap();
                    let expected_index = expected.position.0 * 12 + expected.position.1;
                    assert_eq!(
                        result.observation.as_slice().unwrap(),
                        &[expected_index as f32],
                        "from cell {position}, action {action}"
                    );
                    assert_eq!(
                        env.state().unwrap().position,
                        expected_index,
                        "from cell {position}, action {action}"
                    );
                    assert_eq!(
                        result.reward, expected.reward,
                        "from cell {position}, action {action}"
                    );
                    assert_eq!(
                        result.terminated, expected.terminated,
                        "from cell {position}, action {action}"
                    );
                    assert!(!result.truncated, "from cell {position}, action {action}");
                }
            }
        }
    }
}

#[test]
fn safe_path_takes_thirteen_steps_and_terminates_only_at_goal() {
    let mut env = CliffWalkingEnv::new(
        CliffWalkingConfig::default().with_initial_state(CliffWalkingState::new(36)),
    )
    .unwrap();
    env.reset().unwrap();

    let path = iter::once(0).chain(iter::repeat_n(1, 11)).chain([2]);
    for (index, action) in path.enumerate() {
        let result = env.step(discrete_action(&[1], vec![action])).unwrap();
        assert_eq!(result.reward, -1.0, "path step {index}");
        assert_eq!(result.terminated, index == 12, "path step {index}");
        assert!(!result.truncated, "path step {index}");
    }
    assert_eq!(env.state().unwrap().position, 47);
    assert_eq!(GOAL, (3, 11));
}

#[test]
fn rejected_reset_with_invalid_initial_state_preserves_parameters_state_and_future_steps() {
    let params = CliffWalkingParams {
        step_reward: -2.0,
        cliff_reward: -80.0,
    };
    let config = CliffWalkingConfig::default()
        .with_seed(19)
        .with_params(params)
        .with_initial_state(CliffWalkingState::new(35));
    let mut tested = CliffWalkingEnv::new(config.clone()).unwrap();
    let mut control = CliffWalkingEnv::new(config).unwrap();
    tested.reset().unwrap();
    control.reset().unwrap();

    let rejected = ResetOptions::new()
        .with_initial_state([37.0])
        .with_params(BTreeMap::from([
            ("step_reward".to_owned(), InfoValue::F64(-9.0)),
            ("cliff_reward".to_owned(), InfoValue::F64(-900.0)),
        ]));
    assert!(tested.reset_with(rejected).is_err());
    assert_eq!(tested.state(), control.state());
    assert_eq!(tested.params(), &params);

    for action in [0, 1, 1, 2, 3, 0] {
        let expected = control.step(discrete_action(&[1], vec![action])).unwrap();
        let actual = tested.step(discrete_action(&[1], vec![action])).unwrap();
        assert_eq!(actual.observation, expected.observation);
        assert_eq!(actual.reward, expected.reward);
        assert_eq!(actual.terminated, expected.terminated);
        assert_eq!(actual.truncated, expected.truncated);
        assert_eq!(tested.state(), control.state());
    }
}

#[test]
fn invalid_values_and_malformed_action_shapes_are_rejected_without_state_change() {
    let mut env = CliffWalkingEnv::new(
        CliffWalkingConfig::default().with_initial_state(CliffWalkingState::new(35)),
    )
    .unwrap();
    env.reset().unwrap();
    let before = env.state();

    for (action, context) in [
        (discrete_action(&[1], vec![4]), "shape [1], value [4]"),
        (
            discrete_action(&[2], vec![0, 1]),
            "shape [2], values [0, 1]",
        ),
        (discrete_action(&[], vec![0]), "shape [], value [0]"),
        (discrete_action(&[1, 1], vec![0]), "shape [1, 1], value [0]"),
    ] {
        assert!(env.step(action).is_err(), "malformed action {context}");
        assert_eq!(env.state(), before, "malformed action {context}");
    }
}
