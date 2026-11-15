//! Independent oracle checks for Taxi's published map and transition behavior.

#![cfg(feature = "ndarray")]

use std::collections::HashSet;

use gymnasium_core::{Env, RenderMode, RenderOutput, ResetOptions};
use gymnasium_envs::toy_text::{TaxiConfig, TaxiEnv, TaxiState};
use ndarray::{Array, IxDyn};

// Canonical east/west passages transcribed from the published Taxi map. The production
// implementation has its own wall predicate; keeping this table literal makes the oracle
// independent of that predicate.
const EAST_PASSAGES: [[bool; 4]; 5] = [
    [true, false, true, true],
    [true, false, true, true],
    [true, true, true, true],
    [false, true, false, true],
    [false, true, false, true],
];

const LANDMARKS: [(usize, usize); 4] = [(0, 0), (0, 4), (4, 0), (4, 3)];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct OracleState {
    row: usize,
    col: usize,
    passenger: usize,
    destination: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct OracleStep {
    state: OracleState,
    reward: f32,
    terminated: bool,
}

fn oracle_step(state: OracleState, action: usize) -> OracleStep {
    let mut next = state;
    let mut reward = -1.0;
    let mut terminated = false;

    match action {
        0 => next.row = (state.row + 1).min(4),
        1 => next.row = state.row.saturating_sub(1),
        2 if state.col < 4 && EAST_PASSAGES[state.row][state.col] => next.col += 1,
        3 if state.col > 0 && EAST_PASSAGES[state.row][state.col - 1] => next.col -= 1,
        4 if state.passenger < 4 && LANDMARKS[state.passenger] == (state.row, state.col) => {
            next.passenger = 4;
        }
        5 if state.passenger == 4 => {
            if let Some(location) = LANDMARKS
                .iter()
                .position(|&landmark| landmark == (state.row, state.col))
            {
                next.passenger = location;
                if location == state.destination {
                    reward = 20.0;
                    terminated = true;
                }
            } else {
                reward = -10.0;
            }
        }
        // Blocked moves keep the state; failed pickups and dropoffs are illegal.
        2 | 3 => {}
        4 | 5 => reward = -10.0,
        _ => unreachable!("oracle only receives actions 0..=5"),
    }

    OracleStep {
        state: next,
        reward,
        terminated,
    }
}

fn oracle_state(state: TaxiState) -> OracleState {
    OracleState {
        row: state.row,
        col: state.col,
        passenger: state.passenger,
        destination: state.destination,
    }
}

fn pinned_reset(state: OracleState) -> ResetOptions {
    ResetOptions::new().with_initial_state([
        state.row as f64,
        state.col as f64,
        state.passenger as f64,
        state.destination as f64,
    ])
}

fn assert_observation(env: &TaxiEnv, observation: &Array<f32, IxDyn>, state: OracleState) {
    use gymnasium_core::Space;
    assert_eq!(observation.shape(), &[4]);
    assert_eq!(
        observation
            .as_slice()
            .expect("Taxi observation is contiguous"),
        &[
            state.row as f32,
            state.col as f32,
            state.passenger as f32,
            state.destination as f32,
        ]
    );
    assert_eq!(env.observation_space().check(observation).issue(), None);
}

#[test]
fn every_admitted_state_and_action_matches_the_independent_oracle() {
    let mut env = TaxiEnv::new(TaxiConfig::default()).unwrap();
    let mut states = 0;
    let mut transitions = 0;

    for row in 0..5 {
        for col in 0..5 {
            for passenger in 0..5 {
                for destination in 0..4 {
                    let initial = OracleState {
                        row,
                        col,
                        passenger,
                        destination,
                    };
                    states += 1;

                    for action in 0..6 {
                        let reset = env.reset_with(pinned_reset(initial)).unwrap();
                        assert_observation(&env, &reset.observation, initial);

                        let expected = oracle_step(initial, action);
                        let result = env.step(TaxiEnv::action(action).unwrap()).unwrap();
                        let actual_state = oracle_state(env.state().unwrap());
                        assert_eq!(
                            actual_state, expected.state,
                            "state={initial:?}, action={action}"
                        );
                        assert_eq!(
                            result.reward, expected.reward,
                            "state={initial:?}, action={action}"
                        );
                        assert_eq!(
                            result.terminated, expected.terminated,
                            "state={initial:?}, action={action}"
                        );
                        assert!(!result.truncated);
                        assert_observation(&env, &result.observation, expected.state);
                        transitions += 1;
                    }
                }
            }
        }
    }

    assert_eq!(states, 500);
    assert_eq!(transitions, 3_000);
}

#[test]
fn shortest_delivery_and_special_rewards_match_the_taxi_rules() {
    let mut env =
        TaxiEnv::new(TaxiConfig::default().with_initial_state(TaxiState::new(0, 0, 0, 1))).unwrap();
    env.reset().unwrap();

    // Red to Green: pick up at Red, follow the 8-edge shortest route through row 2,
    // then drop off at Green.
    let route = [4, 0, 0, 2, 2, 2, 2, 1, 1, 5];
    let mut state = OracleState {
        row: 0,
        col: 0,
        passenger: 0,
        destination: 1,
    };
    for (index, action) in route.into_iter().enumerate() {
        let expected = oracle_step(state, action);
        let result = env.step(TaxiEnv::action(action).unwrap()).unwrap();
        assert_eq!(
            oracle_state(env.state().unwrap()),
            expected.state,
            "route step {index}"
        );
        assert_eq!(result.reward, expected.reward, "route step {index}");
        assert_eq!(result.terminated, expected.terminated, "route step {index}");
        assert_observation(&env, &result.observation, expected.state);
        state = expected.state;
    }
    assert_eq!(env.state().unwrap().passenger, 1);

    let mut env =
        TaxiEnv::new(TaxiConfig::default().with_initial_state(TaxiState::new(4, 0, 4, 3))).unwrap();
    env.reset().unwrap();
    let wrong_dropoff = env.step(TaxiEnv::action(5).unwrap()).unwrap();
    assert_eq!(wrong_dropoff.reward, -1.0);
    assert!(!wrong_dropoff.terminated);
    assert_eq!(env.state().unwrap().passenger, 2);

    let mut env =
        TaxiEnv::new(TaxiConfig::default().with_initial_state(TaxiState::new(2, 2, 0, 3))).unwrap();
    env.reset().unwrap();
    assert_eq!(env.step(TaxiEnv::action(4).unwrap()).unwrap().reward, -10.0);
    assert_eq!(env.step(TaxiEnv::action(5).unwrap()).unwrap().reward, -10.0);
}

#[test]
fn seeded_resets_stay_in_the_300_valid_start_states() {
    let mut samples = HashSet::new();

    for seed in 0..128 {
        let mut env = TaxiEnv::new(TaxiConfig::default().with_seed(seed)).unwrap();
        let reset = env.reset().unwrap();
        let state = oracle_state(env.state().unwrap());
        assert_observation(&env, &reset.observation, state);
        assert!(
            state.passenger < 4,
            "passenger must start at a landmark: {state:?}"
        );
        assert_ne!(
            state.passenger, state.destination,
            "invalid start: {state:?}"
        );
        samples.insert((state.row, state.col, state.passenger, state.destination));
    }

    assert!(
        samples.len() >= 80,
        "only {} distinct start states sampled",
        samples.len()
    );
}

#[test]
fn invalid_action_and_reset_leave_state_and_rng_unchanged() {
    let mut env = TaxiEnv::new(TaxiConfig::default().with_seed(12)).unwrap();
    let mut control = TaxiEnv::new(TaxiConfig::default().with_seed(12)).unwrap();
    let first = env.reset().unwrap();
    let control_first = control.reset().unwrap();
    assert_eq!(first.observation, control_first.observation);
    let state_before = env.state();

    let invalid_reset = ResetOptions::new()
        .with_seed(99)
        .with_initial_state([0.5, 0.0, 1.0, 2.0]);
    assert!(env.reset_with(invalid_reset).is_err());
    assert_eq!(env.state(), state_before);
    assert!(env.step(TaxiEnv::action(6).unwrap()).is_err());
    assert_eq!(env.state(), state_before);

    let next = env.reset().unwrap();
    let control_next = control.reset().unwrap();
    assert_eq!(next.observation, control_next.observation);
}

#[test]
fn text_render_distinguishes_every_admitted_state() {
    const LOCATION_NAMES: [&str; 4] = ["Red", "Green", "Yellow", "Blue"];
    const PASSENGER_LOCATIONS: [&str; 5] = ["Red", "Green", "Yellow", "Blue", "aboard"];

    let render = |state| {
        let mut env = TaxiEnv::new(
            TaxiConfig::default()
                .with_initial_state(state)
                .with_render_mode(RenderMode::Text),
        )
        .unwrap();
        env.reset().unwrap();
        let RenderOutput::Text(text) = env.render().unwrap() else {
            panic!("Taxi text render must return text");
        };
        text
    };

    let mut rendered_states = HashSet::new();
    for row in 0..5 {
        for col in 0..5 {
            for (passenger, passenger_location) in PASSENGER_LOCATIONS.iter().enumerate() {
                for (destination, destination_name) in LOCATION_NAMES.iter().enumerate() {
                    let state = TaxiState::new(row, col, passenger, destination);
                    let text = render(state);
                    let passenger_status = if passenger == 4 {
                        "aboard".to_string()
                    } else {
                        format!("waiting at {passenger_location}")
                    };

                    assert!(text.contains(&format!("Taxi: ({row}, {col})")));
                    assert!(text.contains(&format!("Passenger: {passenger_status}")));
                    assert!(text.contains(&format!("Destination: {destination_name}")));
                    rendered_states.insert(text);
                }
            }
        }
    }

    assert_eq!(
        rendered_states.len(),
        500,
        "each admitted Taxi state needs distinct text"
    );
}

#[test]
fn rgb_render_marks_a_passenger_aboard_at_the_taxi_landmark() {
    let waiting_state = TaxiState::new(0, 0, 0, 1);
    let aboard_state = TaxiState::new(0, 0, 4, 1);
    let mut waiting = TaxiEnv::new(
        TaxiConfig::default()
            .with_seed(42)
            .with_initial_state(waiting_state)
            .with_render_mode(RenderMode::Image),
    )
    .unwrap();
    let mut aboard = TaxiEnv::new(
        TaxiConfig::default()
            .with_seed(42)
            .with_initial_state(aboard_state)
            .with_render_mode(RenderMode::Image),
    )
    .unwrap();
    waiting.reset().unwrap();
    aboard.reset().unwrap();

    let rgb = |env: &mut TaxiEnv| {
        let RenderOutput::RgbArray {
            data,
            width,
            height,
        } = env.render().unwrap()
        else {
            panic!("Taxi RGB render must return pixels");
        };
        assert_eq!((width, height), (550, 350));
        data
    };
    let waiting_rgb = rgb(&mut waiting);
    let aboard_rgb = rgb(&mut aboard);
    assert_ne!(
        waiting_rgb, aboard_rgb,
        "passenger state must change the image"
    );

    // The top-left taxi cell is centered at pixel (135, 35). In the aboard frame,
    // a blue pixel in this cell proves the passenger indicator remains visible.
    let cell_has_passenger_blue = (0..350).any(|y| {
        (100..170).any(|x| {
            let offset = (y * 550 + x) * 3;
            aboard_rgb[offset..offset + 3] == [50, 120, 230]
        })
    });
    assert!(
        cell_has_passenger_blue,
        "aboard marker must be visible on the taxi"
    );
}

#[test]
fn rgb_render_keeps_a_waiting_passenger_visible_at_each_taxi_landmark() {
    let rgb = |state: TaxiState| {
        let mut env = TaxiEnv::new(
            TaxiConfig::default()
                .with_initial_state(state)
                .with_render_mode(RenderMode::Image),
        )
        .unwrap();
        env.reset().unwrap();
        let RenderOutput::RgbArray {
            data,
            width,
            height,
        } = env.render().unwrap()
        else {
            panic!("Taxi RGB render must return pixels");
        };
        assert_eq!((width, height), (550, 350));
        data
    };
    let count_blue = |image: &[u8], bounds: (usize, usize, usize, usize)| {
        let (x0, y0, x1, y1) = bounds;
        (y0..y1)
            .flat_map(|y| (x0..x1).map(move |x| (y * 550 + x) * 3))
            .filter(|&offset| image[offset..offset + 3] == [50, 120, 230])
            .count()
    };

    for (passenger, (row, col)) in LANDMARKS.iter().copied().enumerate() {
        let center_x = 135 + 70 * col;
        let center_y = 35 + 70 * row;
        let taxi_bounds = (center_x - 20, center_y - 15, center_x + 21, center_y + 16);
        let cell_bounds = (center_x - 34, center_y - 34, center_x + 35, center_y + 35);
        let waiting = rgb(TaxiState::new(row, col, passenger, (passenger + 1) % 4));
        let aboard = rgb(TaxiState::new(row, col, 4, (passenger + 1) % 4));
        let waiting_outside_taxi =
            count_blue(&waiting, cell_bounds) - count_blue(&waiting, taxi_bounds);
        let aboard_inside_taxi = count_blue(&aboard, taxi_bounds);
        let aboard_outside_taxi =
            count_blue(&aboard, cell_bounds) - count_blue(&aboard, taxi_bounds);

        assert!(
            waiting_outside_taxi >= 20,
            "waiting passenger marker must occupy visible pixels outside the taxi at landmark {passenger}, got {waiting_outside_taxi}"
        );
        assert_eq!(
            count_blue(&waiting, taxi_bounds),
            0,
            "waiting marker must stay outside the taxi at landmark {passenger}"
        );
        assert!(
            aboard_inside_taxi >= 20,
            "aboard marker must occupy visible pixels inside the taxi at landmark {passenger}, got {aboard_inside_taxi}"
        );
        assert_eq!(
            aboard_outside_taxi, 0,
            "aboard marker must stay inside the taxi at landmark {passenger}"
        );
    }
}
