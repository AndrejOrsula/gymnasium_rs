//! The swarm rows against laws that hold whatever the implementation: free flight without drag
//! or command, equivariance under relabelling the agents, invariance under translating a
//! periodic flock, rewards recomputed from the published state, and threaded host batches that
//! reproduce serial catalog vectors bit for bit.

use std::collections::BTreeMap;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::{
    Env, InfoValue, ResetOptions, VectorAutoResetMode, VectorEnv, VectorResetOptions,
};
use gymnasium_envs::{
    FLOCKING_AGENTS, FlockingConfig, FlockingEnv, FlockingParams, FlockingState, NativeEnvCatalog,
    NativeVectorEnvConfig, TARGET_TRACKING_AGENTS, TARGET_TRACKING_TARGETS, TargetTrackingConfig,
    TargetTrackingEnv, TargetTrackingParams,
};

use super::Mix;

const AGENTS: usize = FLOCKING_AGENTS;
const FEATURES: usize = 34;

fn flock_fields(state: &FlockingState, order: &[usize]) -> Vec<f64> {
    order
        .iter()
        .flat_map(|agent| {
            [
                state.x[*agent],
                state.y[*agent],
                state.vx[*agent],
                state.vy[*agent],
            ]
        })
        .map(f64::from)
        .collect()
}

fn commands(mix: &mut Mix, agents: usize) -> Vec<f32> {
    (0..2 * agents).map(|_| 1.5 * mix.signed()).collect()
}

#[test]
fn a_flock_without_drag_or_command_flies_straight_and_wraps() {
    let params = FlockingParams {
        drag: 0.0,
        ..FlockingParams::default()
    };
    let mut env = FlockingEnv::new(FlockingConfig::default().with_seed(3).with_params(params))
        .expect("environment");
    env.reset().expect("reset");
    let start = env.state().expect("state");
    let steps = 40;
    for _ in 0..steps {
        let step = env
            .step(FlockingEnv::action(vec![0.0; 2 * AGENTS]).expect("action"))
            .expect("step");
        let rewards = match step.info.get("agent_rewards") {
            Some(InfoValue::List(items)) => items.len(),
            other => panic!("agent rewards missing: {other:?}"),
        };
        assert_eq!(rewards, AGENTS);
    }
    let end = env.state().expect("state");
    let extent = params.arena_size;
    for agent in 0..AGENTS {
        assert_eq!(end.vx[agent], start.vx[agent]);
        assert_eq!(end.vy[agent], start.vy[agent]);
        for (from, to, velocity) in [
            (start.x[agent], end.x[agent], start.vx[agent]),
            (start.y[agent], end.y[agent], start.vy[agent]),
        ] {
            let travelled = f64::from(velocity) * 0.1 * f64::from(steps);
            let expected = (f64::from(from) + travelled).rem_euclid(extent);
            let gap = (f64::from(to) - expected).abs();
            assert!(
                gap.min(extent - gap) < 1.0e-4,
                "agent {agent}: {to} vs {expected}"
            );
        }
    }
}

#[test]
fn relabelling_the_flock_permutes_its_observation_rows_and_rewards() {
    let mut env = FlockingEnv::new(FlockingConfig::default().with_seed(9)).expect("environment");
    env.reset().expect("reset");
    let state = env.state().expect("state");
    let mut mix = Mix(4);
    let permutation: Vec<usize> = {
        let mut order: Vec<usize> = (0..AGENTS).collect();
        for index in (1..AGENTS).rev() {
            order.swap(index, mix.below(index + 1));
        }
        order
    };
    let identity: Vec<usize> = (0..AGENTS).collect();
    let action = commands(&mut mix, AGENTS);
    let permuted_action: Vec<f32> = permutation
        .iter()
        .flat_map(|agent| [action[2 * agent], action[2 * agent + 1]])
        .collect();
    let run = |order: &[usize], action: Vec<f32>| {
        let mut env = FlockingEnv::new(FlockingConfig::default()).expect("environment");
        env.reset_with(ResetOptions::new().with_initial_state(flock_fields(&state, order)))
            .expect("pinned reset");
        let step = env
            .step(FlockingEnv::action(action).expect("action"))
            .expect("step");
        (
            super::values(&step.observation),
            env.state().expect("state").rewards,
            step.reward,
        )
    };
    let (observation, rewards, reward) = run(&identity, action);
    let (permuted_observation, permuted_rewards, permuted_reward) =
        run(&permutation, permuted_action);
    for (slot, agent) in permutation.iter().enumerate() {
        let row = &observation[agent * FEATURES..(agent + 1) * FEATURES];
        let permuted_row = &permuted_observation[slot * FEATURES..(slot + 1) * FEATURES];
        for (a, b) in row.iter().zip(permuted_row) {
            assert!(
                (a - b).abs() < 1.0e-5,
                "agent {agent}: {row:?} vs {permuted_row:?}"
            );
        }
        assert!((rewards[*agent] - permuted_rewards[slot]).abs() < 1.0e-5);
    }
    assert!((reward - permuted_reward).abs() < 1.0e-5);
}

#[test]
fn translating_a_periodic_flock_leaves_its_rewards_and_neighbourhoods_unchanged() {
    let mut env = FlockingEnv::new(FlockingConfig::default().with_seed(21)).expect("environment");
    env.reset().expect("reset");
    let state = env.state().expect("state");
    let extent = FlockingParams::default().arena_size as f32;
    let mut shifted = state;
    for agent in 0..AGENTS {
        shifted.x[agent] = (state.x[agent] + 3.25).rem_euclid(extent);
        shifted.y[agent] = (state.y[agent] + 7.5).rem_euclid(extent);
        if shifted.x[agent] >= extent {
            shifted.x[agent] = 0.0;
        }
        if shifted.y[agent] >= extent {
            shifted.y[agent] = 0.0;
        }
    }
    let order: Vec<usize> = (0..AGENTS).collect();
    let mut mix = Mix(8);
    let action = commands(&mut mix, AGENTS);
    let run = |state: &FlockingState| {
        let mut env = FlockingEnv::new(FlockingConfig::default()).expect("environment");
        env.reset_with(ResetOptions::new().with_initial_state(flock_fields(state, &order)))
            .expect("pinned reset");
        let step = env
            .step(FlockingEnv::action(action.clone()).expect("action"))
            .expect("step");
        (
            super::values(&step.observation),
            env.state().expect("state").rewards,
        )
    };
    let (observation, rewards) = run(&state);
    let (shifted_observation, shifted_rewards) = run(&shifted);
    for agent in 0..AGENTS {
        assert!(
            (rewards[agent] - shifted_rewards[agent]).abs() < 1.0e-4,
            "agent {agent}"
        );
        // Everything but the absolute position is relative.
        let row = &observation[agent * FEATURES + 2..(agent + 1) * FEATURES];
        let shifted_row = &shifted_observation[agent * FEATURES + 2..(agent + 1) * FEATURES];
        for (a, b) in row.iter().zip(shifted_row) {
            assert!(
                (a - b).abs() < 1.0e-3,
                "agent {agent}: {row:?} vs {shifted_row:?}"
            );
        }
    }
}

#[test]
fn target_tracking_rewards_recompute_from_the_published_state() {
    let params = TargetTrackingParams::default();
    let mut env =
        TargetTrackingEnv::new(TargetTrackingConfig::default().with_seed(5)).expect("environment");
    env.reset().expect("reset");
    let mut mix = Mix(2);
    for _ in 0..200 {
        let action = commands(&mut mix, TARGET_TRACKING_AGENTS);
        let step = env
            .step(TargetTrackingEnv::action(action.clone()).expect("action"))
            .expect("step");
        let state = env.state().expect("state");
        // Coverage: every target within `tracking_radius` of some tracker.
        let covered = (0..TARGET_TRACKING_TARGETS)
            .filter(|target| {
                (0..TARGET_TRACKING_AGENTS).any(|agent| {
                    let dx = f64::from(state.target_x[*target]) - f64::from(state.x[agent]);
                    let dy = f64::from(state.target_y[*target]) - f64::from(state.y[agent]);
                    dx.hypot(dy) <= params.tracking_radius
                })
            })
            .count();
        let coverage = covered as f64 / TARGET_TRACKING_TARGETS as f64;
        assert!((super::float_of(&step.info, "coverage") - coverage).abs() < 1.0e-9);
        let mut total = 0.0;
        for agent in 0..TARGET_TRACKING_AGENTS {
            let crowd = (0..TARGET_TRACKING_AGENTS)
                .filter(|other| {
                    *other != agent && {
                        let dx = f64::from(state.x[*other]) - f64::from(state.x[agent]);
                        let dy = f64::from(state.y[*other]) - f64::from(state.y[agent]);
                        dx.hypot(dy) < params.collision_distance
                    }
                })
                .count() as f64;
            let (cx, cy) = (
                f64::from(action[2 * agent].clamp(-1.0, 1.0)),
                f64::from(action[2 * agent + 1].clamp(-1.0, 1.0)),
            );
            let expected = coverage
                - params.collision_penalty * crowd
                - params.control_cost * (cx * cx + cy * cy);
            assert!(
                (f64::from(state.rewards[agent]) - expected).abs() < 1.0e-5,
                "tracker {agent}"
            );
            total += expected;
        }
        assert!((f64::from(step.reward) - total / TARGET_TRACKING_AGENTS as f64).abs() < 1.0e-5);
        for value in super::values(&step.observation) {
            assert!((-1.0..=1.0).contains(&value));
        }
    }
}

/// A threaded host batch against the serial sync catalog vector, bit for bit.
fn batch_matches_vector(id: &str, lanes: usize, steps: usize) {
    batch_matches_vector_with_options(id, BTreeMap::new(), lanes, steps);
}

fn batch_matches_vector_with_options(
    id: &str,
    options: BTreeMap<String, String>,
    lanes: usize,
    steps: usize,
) {
    let catalog = NativeEnvCatalog::new().expect("catalog");
    let config = NativeVectorEnvConfig::new(id, lanes)
        .with_options(options.clone())
        .with_seed(31)
        .with_auto_reset_mode(VectorAutoResetMode::NextStep);
    let mut batch = catalog.make_batch(config.clone()).expect("batch");
    batch.reset().expect("batch reset");
    let shape = catalog
        .descriptor_with_options(id, &options)
        .expect("descriptor")
        .action_schema()
        .shape()
        .to_vec();
    let per_lane: usize = shape.iter().product();
    let mut mix = Mix(lanes as u64);
    if let Some(domain) = catalog
        .descriptor_with_options(id, &options)
        .expect("descriptor")
        .action_schema()
        .discrete_domain()
    {
        let mut vector = catalog.make_discrete_vector(config).expect("vector");
        let reset = vector.reset(VectorResetOptions::new()).expect("reset");
        assert_eq!(
            reset.observations.as_slice().expect("slice"),
            batch.observations()
        );
        for _ in 0..steps {
            let actions: Vec<usize> = (0..lanes).map(|_| mix.below(domain.n())).collect();
            let tensor = TensorLike::from_shape_vec(&[lanes, 1], actions.clone()).expect("tensor");
            let step = vector.step(tensor).expect("vector step");
            batch.step_discrete(&actions).expect("batch step");
            assert_eq!(
                step.observations.as_slice().expect("slice"),
                batch.observations()
            );
            assert_eq!(step.rewards.as_slice(), batch.rewards());
        }
    } else {
        let mut vector = catalog.make_continuous_vector(config).expect("vector");
        let reset = vector.reset(VectorResetOptions::new()).expect("reset");
        assert_eq!(
            reset.observations.as_slice().expect("slice"),
            batch.observations()
        );
        let mut tensor_shape = vec![lanes];
        tensor_shape.extend(&shape);
        for _ in 0..steps {
            let actions: Vec<f32> = (0..lanes * per_lane).map(|_| mix.signed()).collect();
            let tensor =
                TensorLike::from_shape_vec(&tensor_shape, actions.clone()).expect("tensor");
            let step = vector.step(tensor).expect("vector step");
            batch.step_continuous(&actions).expect("batch step");
            assert_eq!(
                step.observations.as_slice().expect("slice"),
                batch.observations()
            );
            assert_eq!(step.rewards.as_slice(), batch.rewards());
        }
    }
}

#[test]
fn threaded_host_batches_reproduce_serial_vectors_bit_for_bit() {
    // Lane counts large enough that the batch splits its dynamics across worker threads.
    batch_matches_vector("rs/swarm/flocking", 64, 12);
    batch_matches_vector("rs/swarm/target_tracking", 96, 12);
    batch_matches_vector("rs/board_games/four_in_a_row", 256, 30);
    batch_matches_vector("rs/board_games/reversi", 256, 30);
    batch_matches_vector("rs/combinatorial/tsp", 4096, 25);
    batch_matches_vector("rs/combinatorial/knapsack", 2048, 25);
    batch_matches_vector("rs/board_games/block_tower", 64, 30);
    batch_matches_vector("rs/arcade/volleyball", 4096, 40);
    batch_matches_vector("rs/arcade/air_hockey", 4096, 40);
    batch_matches_vector("rs/arcade/paddle_ball", 4096, 40);
    // The device-task rows cost far more per lane, so far fewer lanes split.
    batch_matches_vector_with_options(
        "rs/maze/maze",
        BTreeMap::from([("task".into(), "beacon".into())]),
        256,
        12,
    );
    batch_matches_vector_with_options(
        "rs/maze/maze",
        BTreeMap::from([("task".into(), "keys".into())]),
        256,
        12,
    );
    batch_matches_vector_with_options(
        "rs/maze/maze",
        BTreeMap::from([("task".into(), "recall".into())]),
        256,
        12,
    );
    batch_matches_vector("rs/fields/fluid_herding", 64, 6);
    batch_matches_vector("rs/fields/wildfire", 128, 10);
    batch_matches_vector("rs/fields/pattern_sculpting", 64, 6);
    batch_matches_vector("rs/fields/cell_garden", 256, 12);
    batch_matches_vector("rs/fields/echo_locate", 64, 6);
    batch_matches_vector("rs/swarm/shepherd", 256, 10);
    batch_matches_vector_with_options(
        "rs/physics/lander",
        BTreeMap::from([("dynamics".into(), "hidden".into())]),
        8192,
        40,
    );
}
