//! The three maze rows through their public step, driven by a breadth-first solver over the
//! published wall function: every goal is reachable, pays what the row documents, and the
//! raycast view shows the goal's colour on the way.

use std::collections::VecDeque;

use gymnasium_core::Env;
use gymnasium_envs::device_tasks::maze::{self, TILES, wall};
use gymnasium_envs::{
    MazeBeaconConfig, MazeBeaconEnv, MazeBeaconParams, MazeBeaconState, MazeKeysConfig,
    MazeKeysEnv, MazeKeysParams, MazeKeysState, MazeRecallConfig, MazeRecallEnv, MazeRecallState,
};

use super::values;

#[test]
fn pinned_positions_off_the_map_are_refused() {
    for slot in [maze::X, maze::Y] {
        let mut state = MazeBeaconState::spawned(1);
        state.values[slot] = f32::MAX;
        let refused = MazeBeaconEnv::new(MazeBeaconConfig::default().with_initial_state(state))
            .and_then(|mut env| env.reset().map(|_| ()));
        assert!(refused.is_err(), "slot {slot}");
    }
}

const FORWARD: usize = 0;
const LEFT: usize = 1;
const RIGHT: usize = 2;

/// The tile path from `from` to `to` over open tiles, both ends included.
fn path(key: u32, from: (i32, i32), to: (i32, i32)) -> Vec<(i32, i32)> {
    let index = |(x, y): (i32, i32)| (y * TILES + x) as usize;
    let mut parent = vec![None; (TILES * TILES) as usize];
    let mut queue = VecDeque::from([from]);
    parent[index(from)] = Some(from);
    while let Some(tile) = queue.pop_front() {
        if tile == to {
            break;
        }
        let (x, y) = tile;
        for next in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
            if !wall(key, next.0, next.1) && parent[index(next)].is_none() {
                parent[index(next)] = Some(tile);
                queue.push_back(next);
            }
        }
    }
    let mut route = vec![to];
    while *route.last().expect("non-empty") != from {
        let last = *route.last().expect("non-empty");
        route.push(parent[index(last)].expect("a perfect maze connects every tile"));
    }
    route.reverse();
    route
}

/// The action that steers a pose `(x, y, heading)` towards the centre of `tile`.
fn steer([x, y, heading]: [f32; 3], tile: (i32, i32), turn: f32) -> usize {
    let target = (tile.0 as f32 + 0.5 - x).atan2(tile.1 as f32 + 0.5 - y);
    // `atan2(dx, dy)` measures from +y; convert to the heading convention (from +x).
    let target = std::f32::consts::FRAC_PI_2 - target;
    let mut error = target - heading;
    while error > std::f32::consts::PI {
        error -= std::f32::consts::TAU;
    }
    while error < -std::f32::consts::PI {
        error += std::f32::consts::TAU;
    }
    if error > 0.5 * turn {
        LEFT
    } else if error < -0.5 * turn {
        RIGHT
    } else {
        FORWARD
    }
}

fn cell_tile(cell: (i32, i32)) -> (i32, i32) {
    (2 * cell.0 + 1, 2 * cell.1 + 1)
}

/// Drive an environment along BFS routes to each tile of `goals` in turn; return the rewards
/// collected and whether the episode terminated, plus whether any frame showed a pixel of
/// colour `seen` (`[r, g, b]` lower bounds on the dominant channel, upper bounds on the others).
fn solve<E>(
    env: &mut E,
    key: u32,
    state_of: impl Fn(&E) -> [f32; 3],
    goals: &[(i32, i32)],
    turn: f32,
    action: impl Fn(usize) -> E::ActionTensorLike,
) -> (Vec<f32>, bool, Vec<Vec<f32>>)
where
    E: Env<RewardType = f32, TensorLike = gymnasium_envs::Observation>,
{
    let mut rewards = Vec::new();
    let mut frames = Vec::new();
    for &goal in goals {
        let pose = state_of(env);
        let start = (pose[0].floor() as i32, pose[1].floor() as i32);
        let route = path(key, start, goal);
        let mut waypoint = 1.min(route.len() - 1);
        for _ in 0..2_000 {
            let pose = state_of(env);
            let here = (pose[0].floor() as i32, pose[1].floor() as i32);
            if here == goal {
                break;
            }
            if let Some(position) = route.iter().position(|tile| *tile == here) {
                waypoint = (position + 1).min(route.len() - 1);
            }
            let step = env
                .step(action(steer(pose, route[waypoint], turn)))
                .expect("step");
            rewards.push(step.reward);
            frames.push(values(&step.observation));
            if step.terminated {
                return (rewards, true, frames);
            }
        }
    }
    (rewards, false, frames)
}

fn pose(values: &[f32]) -> [f32; 3] {
    [values[maze::X], values[maze::Y], values[maze::HEADING]]
}

fn shows(frames: &[Vec<f32>], colour: [f32; 3]) -> bool {
    let plane = maze::VIEW * maze::VIEW;
    frames.iter().any(|frame| {
        (0..plane).any(|p| {
            let rgb = [frame[p], frame[plane + p], frame[2 * plane + p]];
            // Distance fog scales the colour; compare its direction.
            let norm = rgb.iter().map(|c| c * c).sum::<f32>().sqrt().max(1e-6);
            let want = colour.iter().map(|c| c * c).sum::<f32>().sqrt();
            rgb.iter()
                .zip(colour)
                .all(|(got, want_c)| (got / norm - want_c / want).abs() < 0.05)
                && norm > 0.2
        })
    })
}

#[test]
fn the_solver_reaches_every_beacon_and_sees_it_glow() {
    let params = MazeBeaconParams::default();
    for key in [1_u32, 99, 4_242, 0xBEEF, 7_777_777] {
        let mut env = MazeBeaconEnv::new(
            MazeBeaconConfig::default().with_initial_state(MazeBeaconState::spawned(key)),
        )
        .expect("maze");
        env.reset().expect("reset");
        let [_, beacon, _] = maze::layout(key);
        let (rewards, done, frames) = solve(
            &mut env,
            key,
            |env| pose(&env.state().expect("state").values),
            &[cell_tile(beacon)],
            params.turn_angle as f32,
            |a| MazeBeaconEnv::action(vec![a]).expect("action"),
        );
        assert!(done, "key {key}: the beacon was not reached");
        let last = *rewards.last().expect("steps");
        assert!((last - (1.0 - params.step_cost as f32)).abs() < 1e-6);
        assert!(
            rewards[..rewards.len() - 1]
                .iter()
                .all(|r| (*r + params.step_cost as f32).abs() < 1e-6)
        );
        assert!(
            shows(&frames, [0.2, 0.9, 0.3]),
            "key {key}: the beacon never came into view"
        );
    }
}

#[test]
fn the_exit_opens_only_with_the_key() {
    let params = MazeKeysParams::default();
    for key in [5_u32, 31_337, 0xFACE] {
        let config = || MazeKeysConfig::default().with_initial_state(MazeKeysState::spawned(key));
        let [_, key_cell, exit] = maze::layout(key);
        let action = |a| MazeKeysEnv::action(vec![a]).expect("action");
        let state_of = |env: &MazeKeysEnv| pose(&env.state().expect("state").values);
        // Straight to the exit, when that route misses the key: it stays locked.
        let start = cell_tile(maze::layout(key)[0]);
        if !path(key, start, cell_tile(exit)).contains(&cell_tile(key_cell)) {
            let mut env = MazeKeysEnv::new(config()).expect("maze");
            env.reset().expect("reset");
            let (_, done, _) = solve(
                &mut env,
                key,
                state_of,
                &[cell_tile(exit)],
                params.turn_angle as f32,
                action,
            );
            let [x, y, _] = state_of(&env);
            assert_eq!(
                (x.floor() as i32, y.floor() as i32),
                cell_tile(exit),
                "key {key}: the solver never reached the exit"
            );
            assert!(!done, "key {key}: the locked exit ended the episode");
            assert!(env.state().expect("state").values[maze::FLAG] < 0.5);
        }
        // Key first, then the exit.
        let mut env = MazeKeysEnv::new(config()).expect("maze");
        env.reset().expect("reset");
        let (rewards, done, frames) = solve(
            &mut env,
            key,
            state_of,
            &[cell_tile(key_cell), cell_tile(exit)],
            params.turn_angle as f32,
            action,
        );
        assert!(done, "key {key}: the exit was not reached");
        let bonus: f32 = rewards.iter().map(|r| r + params.step_cost as f32).sum();
        assert!(
            (bonus - (params.key_reward as f32 + 1.0)).abs() < 1e-4,
            "{bonus}"
        );
        assert!(shows(&frames, [0.95, 0.85, 0.1]) || shows(&frames, [0.9, 0.2, 0.2]));
    }
}

#[test]
fn the_cue_names_the_paying_goal() {
    for key in [2_u32, 3, 8, 13, 21, 34] {
        let config =
            || MazeRecallConfig::default().with_initial_state(MazeRecallState::spawned(key));
        let [_, a, b] = maze::layout(key);
        let mut env = MazeRecallEnv::new(config()).expect("maze");
        let first = values(&env.reset().expect("reset").observation);
        let cue = env.state().expect("state").values[maze::CUE];
        // The bar across the view's top shows the cue's colour at the start.
        let plane = maze::VIEW * maze::VIEW;
        let (red, blue) = (first[0], first[2 * plane]);
        assert_eq!(cue < 0.5, red > blue, "key {key}");
        let (named, other) = if cue < 0.5 { (a, b) } else { (b, a) };
        let start = cell_tile(maze::layout(key)[0]);
        for (goal, avoid, expected) in [(named, other, 1.0_f32), (other, named, -1.0)] {
            // Placement keeps each goal off the way to the other.
            assert!(!path(key, start, cell_tile(goal)).contains(&cell_tile(avoid)));
            let mut env = MazeRecallEnv::new(config()).expect("maze");
            env.reset().expect("reset");
            let (rewards, done, _) = solve(
                &mut env,
                key,
                |env| pose(&env.state().expect("state").values),
                &[cell_tile(goal)],
                0.261_799_4,
                |a| MazeRecallEnv::action(vec![a]).expect("action"),
            );
            assert!(done);
            assert!((rewards.last().expect("steps") - (expected - 0.01)).abs() < 1e-6);
        }
    }
}

#[test]
fn no_special_cell_lies_on_the_way_from_the_start_to_the_other() {
    for key in (0_u32..400).map(|k| k.wrapping_mul(2_654_435_761)) {
        let [start, a, b] = maze::layout(key);
        let start = cell_tile(start);
        assert!(
            !path(key, start, cell_tile(a)).contains(&cell_tile(b)),
            "key {key}"
        );
        assert!(
            !path(key, start, cell_tile(b)).contains(&cell_tile(a)),
            "key {key}"
        );
    }
}

#[test]
fn a_pinned_half_flag_counts_as_no_key_as_it_does_on_the_device() {
    let key = 5_u32;
    let [_, key_cell, _] = maze::layout(key);
    let (tile_x, tile_y) = cell_tile(key_cell);
    let mut state = MazeKeysState::spawned(key);
    state.values[maze::X] = tile_x as f32 + 0.5;
    state.values[maze::Y] = tile_y as f32 + 0.5;
    state.values[maze::FLAG] = 0.5;
    let mut env =
        MazeKeysEnv::new(MazeKeysConfig::default().with_initial_state(state)).expect("maze");
    env.reset().expect("reset");
    env.step(MazeKeysEnv::action(vec![LEFT]).expect("action"))
        .expect("step");
    let flag = env.state().expect("state").values[maze::FLAG];
    assert!(flag > 0.5, "the key was not collected: {flag}");
}
