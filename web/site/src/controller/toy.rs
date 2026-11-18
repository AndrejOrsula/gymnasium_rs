//! Parametric hand-written policies for the native toy-text environments.
//!
//! The grid policies plan against the fixed maps and the configured slip estimate. They are
//! compact baselines, not optimal policies for every stochastic setting.

use std::array;

use super::Parameter;

const TAXI: &[Parameter] = &[Parameter {
    name: "vertical_cost",
    label: "Vertical route cost",
    description: "Relative cost of north and south moves when choosing a road route.",
    default: 1.0,
    min: 0.5,
    max: 2.0,
    step: 0.05,
}];

const BLACKJACK: &[Parameter] = &[
    Parameter {
        name: "hard_stand_total",
        label: "Hard stand total",
        description: "Stand on a hard hand at this total or higher; 12–16 also stand against weak upcards.",
        default: 17.0,
        min: 12.0,
        max: 20.0,
        step: 1.0,
    },
    Parameter {
        name: "dealer_weak_limit",
        label: "Weak dealer upcard limit",
        description: "Treat dealer upcards at or below this value as weak for hard 12–16 hands.",
        default: 6.0,
        min: 2.0,
        max: 10.0,
        step: 1.0,
    },
    Parameter {
        name: "soft_stand_total",
        label: "Soft stand total",
        description: "Stand on a usable-ace hand at this total or higher; soft 18 follows dealer strength.",
        default: 19.0,
        min: 18.0,
        max: 21.0,
        step: 1.0,
    },
];

const GRID_WORLD: &[Parameter] = &[
    Parameter {
        name: "slip_estimate",
        label: "Slip estimate",
        description: "Expected probability that a move slips to either perpendicular direction.",
        default: 0.0,
        min: 0.0,
        max: 1.0,
        step: 0.05,
    },
    Parameter {
        name: "hazard_aversion",
        label: "Hazard aversion",
        description: "Extra route cost for entering a hazard; higher values favor safer paths.",
        default: 8.0,
        min: 0.0,
        max: 20.0,
        step: 0.5,
    },
];

const GRID_CELLS: [u8; 25] = *b"S...#.#..H...#.#..H.....G";
const TAXI_LOCATIONS: [(usize, usize); 4] = [(0, 0), (0, 4), (4, 0), (4, 3)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToyEnv {
    Taxi,
    Blackjack,
    GridWorld,
}

/// Fixed-map decisions prepared once when a heuristic configuration changes.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Prepared {
    env: ToyEnv,
    values: [f32; 3],
    taxi: [[u8; 25]; 4],
    grid_world: [u8; 25],
}

pub(super) fn schema(env: &str) -> Option<&'static [Parameter]> {
    match env {
        "taxi" => Some(TAXI),
        "blackjack" => Some(BLACKJACK),
        "gridworld" => Some(GRID_WORLD),
        _ => None,
    }
}

/// Build all fixed-map decisions after the complete settings vector passes validation.
pub(super) fn prepare(env: &str, values: &[f32]) -> Option<Prepared> {
    let parameters = schema(env)?;
    if values.len() != parameters.len()
        || values.iter().zip(parameters).any(|(&value, parameter)| {
            !value.is_finite() || value < parameter.min || value > parameter.max
        })
    {
        return None;
    }
    let kind = match env {
        "taxi" => ToyEnv::Taxi,
        "blackjack" => ToyEnv::Blackjack,
        "gridworld" => ToyEnv::GridWorld,
        _ => return None,
    };
    let mut prepared = Prepared {
        env: kind,
        values: [0.0; 3],
        taxi: [[0; 25]; 4],
        grid_world: [0; 25],
    };
    prepared.values[..values.len()].copy_from_slice(values);
    match kind {
        ToyEnv::Taxi => {
            for (target, &(row, col)) in TAXI_LOCATIONS.iter().enumerate() {
                prepared.taxi[target] = taxi_route(row * 5 + col, values[0]);
            }
        }
        ToyEnv::Blackjack => {}
        ToyEnv::GridWorld => {
            prepared.grid_world = grid_policy(values[0], values[1]);
        }
    }
    Some(prepared)
}

/// Write one action for a validated parameter vector. False leaves `action` empty.
#[must_use]
pub(super) fn act(env: &str, obs: &[f32], values: &[f32], action: &mut Vec<f32>) -> bool {
    let Some(prepared) = prepare(env, values) else {
        action.clear();
        return false;
    };
    act_prepared(env, obs, &prepared, action)
}

/// Write an action using a precomputed plan. No planning or allocation occurs here.
#[must_use]
pub(super) fn act_prepared(
    env: &str,
    obs: &[f32],
    prepared: &Prepared,
    action: &mut Vec<f32>,
) -> bool {
    action.clear();
    let Some(kind) = env_kind(env) else {
        return false;
    };
    if prepared.env != kind || obs.iter().any(|value| !value.is_finite()) {
        return false;
    }

    let selected = match kind {
        ToyEnv::Taxi => {
            let [row, col, passenger, destination] = obs else {
                return false;
            };
            if !integral_in(*row, 0.0, 4.0)
                || !integral_in(*col, 0.0, 4.0)
                || !integral_in(*passenger, 0.0, 4.0)
                || !integral_in(*destination, 0.0, 3.0)
            {
                return false;
            }
            let (row, col, passenger, destination) = (
                *row as usize,
                *col as usize,
                *passenger as usize,
                *destination as usize,
            );
            let target = if passenger == 4 {
                destination
            } else {
                passenger
            };
            if (row, col) == TAXI_LOCATIONS[target] {
                if passenger == 4 { 5 } else { 4 }
            } else {
                usize::from(prepared.taxi[target][row * 5 + col])
            }
        }
        ToyEnv::Blackjack => {
            let [sum, upcard, usable] = obs else {
                return false;
            };
            if !integral_in(*sum, 4.0, 32.0)
                || !integral_in(*upcard, 1.0, 10.0)
                || decode_boolean(*usable).is_none()
            {
                return false;
            }
            blackjack_action(
                *sum as u8,
                *upcard as u8,
                decode_boolean(*usable).unwrap_or(false),
                &prepared.values,
            )
        }
        ToyEnv::GridWorld => {
            let Some(position) = decode_grid(obs) else {
                return false;
            };
            usize::from(prepared.grid_world[position])
        }
    };
    action.push(selected as f32);
    true
}

fn env_kind(env: &str) -> Option<ToyEnv> {
    match env {
        "taxi" => Some(ToyEnv::Taxi),
        "blackjack" => Some(ToyEnv::Blackjack),
        "gridworld" => Some(ToyEnv::GridWorld),
        _ => None,
    }
}

fn integral_in(value: f32, min: f32, max: f32) -> bool {
    value.is_finite() && (min..=max).contains(&value) && value.fract() == 0.0
}

fn encoded_zero(value: f32) -> bool {
    value.to_bits().trailing_zeros() >= 31
}

fn encoded_one(value: f32) -> bool {
    value.to_bits() == 1.0_f32.to_bits()
}

fn decode_boolean(value: f32) -> Option<bool> {
    if encoded_zero(value) {
        Some(false)
    } else if encoded_one(value) {
        Some(true)
    } else {
        None
    }
}

fn grid_policy(slip: f32, hazard_cost: f32) -> [u8; 25] {
    let mut value = [40.0_f32; 25];
    value[24] = 0.0;
    for _ in 0..160 {
        let previous = value;
        for state in 0..25 {
            if matches!(GRID_CELLS[state], b'H' | b'G') {
                value[state] = 0.0;
                continue;
            }
            value[state] = (0..4)
                .map(|intended| {
                    let [left, right] = perpendiculars(intended);
                    let cost = |direction| {
                        let next = grid_move(state, direction);
                        1.0 + if GRID_CELLS[next] == b'H' {
                            hazard_cost
                        } else if GRID_CELLS[next] == b'G' {
                            0.0
                        } else {
                            previous[next]
                        }
                    };
                    (1.0 - slip) * cost(intended) + 0.5 * slip * (cost(left) + cost(right))
                })
                .fold(f32::INFINITY, f32::min);
        }
    }
    array::from_fn(|position| {
        best_stochastic_action(
            position,
            slip,
            &value,
            grid_move,
            &GRID_CELLS,
            hazard_cost,
            24,
        ) as u8
    })
}

fn best_stochastic_action(
    position: usize,
    slip: f32,
    value: &[f32],
    movement: fn(usize, usize) -> usize,
    cells: &[u8],
    terminal_cost: f32,
    goal: usize,
) -> usize {
    if position == goal || cells[position] == b'H' {
        return 0;
    }
    let mut best_expected = f32::INFINITY;
    let mut best_action = 0;
    for intended in 0..4 {
        let [left, right] = perpendiculars(intended);
        let cost = |direction| {
            let next = movement(position, direction);
            1.0 + if cells[next] == b'H' {
                terminal_cost
            } else if next == goal {
                0.0
            } else {
                value[next]
            }
        };
        let expected = (1.0 - slip) * cost(intended) + 0.5 * slip * (cost(left) + cost(right));
        if expected < best_expected {
            best_expected = expected;
            best_action = intended;
        }
    }
    best_action
}

fn grid_move(position: usize, action: usize) -> usize {
    let row = position / 5;
    let col = position % 5;
    let (row, col) = match action {
        0 => (row.saturating_sub(1), col),
        1 => (row, (col + 1).min(4)),
        2 => ((row + 1).min(4), col),
        3 => (row, col.saturating_sub(1)),
        _ => (row, col),
    };
    let next = row * 5 + col;
    if GRID_CELLS[next] == b'#' {
        position
    } else {
        next
    }
}

/// Both moves at right angles to `action`. The planner weighs them equally, so their order does
/// not matter; the pairs hold for every map's action encoding.
fn perpendiculars(action: usize) -> [usize; 2] {
    match action {
        0 | 2 => [1, 3],
        1 | 3 => [0, 2],
        _ => [action, action],
    }
}

fn decode_grid(obs: &[f32]) -> Option<usize> {
    if obs.len() != 125 {
        return None;
    }
    for (plane, kind) in [(0, b'#'), (1, b'H'), (2, b'G'), (3, b'S')] {
        for (index, cell) in GRID_CELLS.iter().enumerate() {
            let value = obs[plane * 25 + index];
            if (value.is_finite() && encoded_one(value)) != (*cell == kind)
                || !(encoded_zero(value) || encoded_one(value))
            {
                return None;
            }
        }
    }
    let mut agent = None;
    for (index, &value) in obs[100..].iter().enumerate() {
        if encoded_one(value) {
            if agent.replace(index).is_some() || GRID_CELLS[index] == b'#' {
                return None;
            }
        } else if !encoded_zero(value) {
            return None;
        }
    }
    agent
}

fn taxi_route(target: usize, vertical_cost: f32) -> [u8; 25] {
    let mut distance = [f32::INFINITY; 25];
    let mut used = [false; 25];
    distance[target] = 0.0;
    for _ in 0..25 {
        let Some(node) = (0..25)
            .filter(|&i| !used[i])
            .min_by(|&a, &b| distance[a].total_cmp(&distance[b]))
        else {
            break;
        };
        used[node] = true;
        for direction in 0..4 {
            if let Some(next) = taxi_neighbor(node, direction) {
                let edge = if direction < 2 { vertical_cost } else { 1.0 };
                distance[next] = distance[next].min(distance[node] + edge);
            }
        }
    }
    array::from_fn(|current| {
        let route_direction = (0..4)
            .filter_map(|direction| taxi_neighbor(current, direction).map(|next| (direction, next)))
            .min_by(|(a_dir, a_next), (b_dir, b_next)| {
                distance[*a_next]
                    .total_cmp(&distance[*b_next])
                    .then_with(|| a_dir.cmp(b_dir))
            })
            .map_or(0, |(direction, _)| direction);
        (match route_direction {
            0 => 1, // native Taxi action 1 moves north
            1 => 0, // native Taxi action 0 moves south
            action => action,
        }) as u8
    })
}

// Internal route directions: 0 north, 1 south, 2 east, 3 west.
fn taxi_neighbor(position: usize, direction: usize) -> Option<usize> {
    let row = position / 5;
    let col = position % 5;
    match direction {
        0 if row > 0 => Some(position - 5),
        1 if row < 4 => Some(position + 5),
        2 if col < 4 && taxi_east_open(row, col) => Some(position + 1),
        3 if col > 0 && taxi_east_open(row, col - 1) => Some(position - 1),
        _ => None,
    }
}

fn taxi_east_open(row: usize, col: usize) -> bool {
    match row {
        0 | 1 => col != 1,
        2 => true,
        3 | 4 => col == 1 || col == 3,
        _ => false,
    }
}

fn blackjack_action(sum: u8, upcard: u8, usable_ace: bool, values: &[f32]) -> usize {
    let [hard_stand, weak_limit, soft_stand] = [values[0], values[1], values[2]];
    if usable_ace {
        usize::from(!(f32::from(sum) >= soft_stand || sum == 18 && upcard <= 8))
    } else {
        usize::from(
            !(f32::from(sum) >= hard_stand
                || (12..=16).contains(&sum) && f32::from(upcard) <= weak_limit),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gymnasium::Env;
    use gymnasium::envs::{GridWorldConfig, GridWorldEnv, GridWorldParams};

    fn grid_observation(position: usize) -> [f32; 125] {
        let mut obs = [0.0; 125];
        for (index, &cell) in GRID_CELLS.iter().enumerate() {
            obs[index] = f32::from(cell == b'#');
            obs[25 + index] = f32::from(cell == b'H');
            obs[50 + index] = f32::from(cell == b'G');
            obs[75 + index] = f32::from(cell == b'S');
        }
        obs[100 + position] = 1.0;
        obs
    }

    fn choose(env: &str, obs: &[f32], values: &[f32]) -> Option<usize> {
        let mut action = Vec::new();
        act(env, obs, values, &mut action).then(|| action[0] as usize)
    }

    fn choose_prepared(env: &str, obs: &[f32], prepared: &Prepared) -> Option<usize> {
        let mut action = Vec::new();
        act_prepared(env, obs, prepared, &mut action).then(|| action[0] as usize)
    }

    #[test]
    fn grid_routes_avoid_known_hazards_and_walls() {
        let grid_values = [0.0, 8.0];
        for (start, &tile) in GRID_CELLS.iter().enumerate() {
            if matches!(tile, b'#' | b'H' | b'G') {
                continue;
            }
            let action = choose("gridworld", &grid_observation(start), &grid_values)
                .expect("valid GridWorld observation has an action");
            let next = grid_move(start, action);
            assert_ne!(GRID_CELLS[next], b'#', "GridWorld {start} -> {next}");
            assert_ne!(GRID_CELLS[next], b'H', "GridWorld {start} -> {next}");
        }
    }

    #[test]
    fn grid_world_default_transitions_reach_goal_without_hazards() {
        let mut world = GridWorldEnv::new(GridWorldConfig {
            params: GridWorldParams::default(),
            ..Default::default()
        })
        .expect("construct the default GridWorld");
        let prepared =
            prepare("gridworld", &[0.0, 8.0]).expect("default GridWorld settings prepare a plan");
        let mut observation = world
            .reset()
            .expect("reset the default GridWorld")
            .observation;
        for _ in 0..100 {
            let action = choose_prepared(
                "gridworld",
                observation
                    .as_slice()
                    .expect("GridWorld observation is contiguous"),
                &prepared,
            )
            .expect("valid native GridWorld observation");
            let action = GridWorldEnv::action(action).expect("chosen GridWorld action is valid");
            let step = world.step(action).expect("default GridWorld step succeeds");
            observation = step.observation;
            if step.terminated {
                assert!(encoded_one(step.reward));
                return;
            }
        }
        panic!("GridWorld default route did not reach the goal");
    }

    #[test]
    fn taxi_steps_are_legal_and_pickup_delivery_are_exact() {
        let values = [1.0];
        let mut state = [0.0, 1.0, 1.0, 2.0];
        let mut picked_up = false;
        let mut delivered = false;
        for _ in 0..80 {
            let action = choose("taxi", &state, &values).expect("valid Taxi state has an action");
            let (row, col, passenger, destination) = (
                state[0] as usize,
                state[1] as usize,
                state[2] as usize,
                state[3] as usize,
            );
            match action {
                0 => state[0] = (row + 1).min(4) as f32,
                1 => state[0] = row.saturating_sub(1) as f32,
                2 => {
                    assert!(col < 4 && taxi_east_open(row, col));
                    state[1] = (col + 1) as f32;
                }
                3 => {
                    assert!(col > 0 && taxi_east_open(row, col - 1));
                    state[1] = (col - 1) as f32;
                }
                4 => {
                    assert!(passenger < 4 && TAXI_LOCATIONS[passenger] == (row, col));
                    state[2] = 4.0;
                    picked_up = true;
                }
                5 => {
                    assert_eq!(passenger, 4);
                    assert_eq!(TAXI_LOCATIONS[destination], (row, col));
                    delivered = true;
                    break;
                }
                _ => unreachable!(),
            }
        }
        assert!(picked_up && delivered);
    }

    #[test]
    fn taxi_policy_delivers_from_every_valid_native_state() {
        let prepared = prepare("taxi", &[1.0]).expect("default Taxi settings prepare a plan");
        for start_row in 0..5 {
            for start_col in 0..5 {
                for start_passenger in 0..5 {
                    for start_destination in 0..4 {
                        let mut state = [
                            start_row as f32,
                            start_col as f32,
                            start_passenger as f32,
                            start_destination as f32,
                        ];
                        let mut picked_up = start_passenger == 4;
                        let mut delivered = false;
                        for _ in 0..80 {
                            let action = choose_prepared("taxi", &state, &prepared)
                                .expect("valid Taxi state has an action");
                            let (row, col, passenger, destination) = (
                                state[0] as usize,
                                state[1] as usize,
                                state[2] as usize,
                                state[3] as usize,
                            );
                            match action {
                                0 => state[0] = (row + 1).min(4) as f32,
                                1 => state[0] = row.saturating_sub(1) as f32,
                                2 => {
                                    assert!(col < 4 && taxi_east_open(row, col));
                                    state[1] = (col + 1) as f32;
                                }
                                3 => {
                                    assert!(col > 0 && taxi_east_open(row, col - 1));
                                    state[1] = (col - 1) as f32;
                                }
                                4 => {
                                    assert!(
                                        passenger < 4 && TAXI_LOCATIONS[passenger] == (row, col)
                                    );
                                    state[2] = 4.0;
                                    picked_up = true;
                                }
                                5 => {
                                    assert_eq!(passenger, 4);
                                    assert_eq!(TAXI_LOCATIONS[destination], (row, col));
                                    delivered = true;
                                    break;
                                }
                                _ => unreachable!(),
                            }
                        }
                        assert!(
                            picked_up && delivered,
                            "Taxi start ({start_row}, {start_col}, {start_passenger}, {start_destination}) did not deliver"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn blackjack_uses_hard_soft_and_dealer_information() {
        let values = [17.0, 6.0, 19.0];
        assert_eq!(choose("blackjack", &[16.0, 6.0, 0.0], &values), Some(0));
        assert_eq!(choose("blackjack", &[16.0, 10.0, 0.0], &values), Some(1));
        assert_eq!(choose("blackjack", &[18.0, 10.0, 1.0], &values), Some(1));
        assert_eq!(choose("blackjack", &[18.0, 6.0, 1.0], &values), Some(0));
        assert_eq!(choose("blackjack", &[20.0, 10.0, 0.0], &values), Some(0));
    }

    #[test]
    fn parameters_change_decisions_and_invalid_inputs_are_rejected() {
        let state = [0.0, 0.0, 1.0, 2.0];
        assert_ne!(
            choose("taxi", &state, &[0.5]),
            choose("taxi", &state, &[2.0]),
            "vertical movement cost should change a tied road route"
        );
        assert_ne!(
            choose("blackjack", &[16.0, 10.0, 0.0], &[17.0, 6.0, 19.0]),
            choose("blackjack", &[16.0, 10.0, 0.0], &[16.0, 6.0, 19.0])
        );
        assert_ne!(
            choose("blackjack", &[14.0, 8.0, 0.0], &[17.0, 6.0, 19.0]),
            choose("blackjack", &[14.0, 8.0, 0.0], &[17.0, 8.0, 19.0]),
            "weak-dealer limit should change a hard 14 decision"
        );
        assert_ne!(
            choose("blackjack", &[19.0, 10.0, 1.0], &[17.0, 6.0, 18.0]),
            choose("blackjack", &[19.0, 10.0, 1.0], &[17.0, 6.0, 20.0]),
            "soft stand total should change a soft 19 decision"
        );
        let grid_no_slip =
            prepare("gridworld", &[0.0, 8.0]).expect("no-slip GridWorld settings prepare a plan");
        let grid_full_slip =
            prepare("gridworld", &[1.0, 8.0]).expect("full-slip GridWorld settings prepare a plan");
        assert!(
            (0..25)
                .filter(|&cell| !matches!(GRID_CELLS[cell], b'#' | b'H' | b'G'))
                .any(
                    |cell| choose_prepared("gridworld", &grid_observation(cell), &grid_no_slip)
                        != choose_prepared("gridworld", &grid_observation(cell), &grid_full_slip)
                )
        );
        let grid_no_hazard_cost = prepare("gridworld", &[0.0, 0.0])
            .expect("zero-hazard-cost GridWorld settings prepare a plan");
        let grid_high_hazard_cost = prepare("gridworld", &[0.0, 20.0])
            .expect("high-hazard-cost GridWorld settings prepare a plan");
        assert!(
            (0..25)
                .filter(|&cell| !matches!(GRID_CELLS[cell], b'#' | b'H' | b'G'))
                .any(|cell| choose_prepared(
                    "gridworld",
                    &grid_observation(cell),
                    &grid_no_hazard_cost
                ) != choose_prepared(
                    "gridworld",
                    &grid_observation(cell),
                    &grid_high_hazard_cost
                ))
        );
        assert!(choose("gridworld", &[0.0; 125], &[0.0, 8.0]).is_none());
        assert!(choose("taxi", &[5.0, 0.0, 1.0, 1.0], &[1.0]).is_none());
        assert!(choose("blackjack", &[33.0, 10.0, 0.0], &[17.0, 6.0, 19.0]).is_none());
        assert!(choose("taxi", &state, &[f32::NAN]).is_none());
        assert!(choose("unknown", &[], &[]).is_none());
    }

    #[test]
    fn prepared_tables_match_fresh_policy_actions() {
        let cases: [(&str, &[f32], &[f32]); 3] = [
            ("taxi", &[2.0, 2.0, 4.0, 3.0], &[1.0]),
            ("blackjack", &[18.0, 9.0, 1.0], &[17.0, 6.0, 19.0]),
            ("gridworld", &grid_observation(7), &[0.2, 8.0]),
        ];
        for (env, observation, values) in cases {
            let prepared = prepare(env, values).expect("valid parameters prepare a policy table");
            let mut fresh = Vec::new();
            let mut cached = Vec::new();
            assert!(act(env, observation, values, &mut fresh));
            assert!(act_prepared(env, observation, &prepared, &mut cached));
            assert_eq!(cached, fresh, "prepared policy for {env}");
        }
    }
}
