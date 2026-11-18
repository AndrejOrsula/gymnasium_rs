//! The episode conventions every native row shares, checked through the catalog's erased doors
//! so a new row is covered the moment it registers:
//!
//! - in-space random play stays inside the published reward range;
//! - a native task's terminal state absorbs: a step after `terminated` pays `0`, reports
//!   `terminated` again and returns the terminal observation (rows with a Gymnasium or DeepMind
//!   Control reference reproduce the reference instead);
//! - invalid discrete and non-finite continuous actions are refused, finite out-of-range
//!   continuous actions are admitted (clipped), and a step before the first reset is refused.
#![cfg(feature = "ndarray")]

use std::collections::{BTreeMap, BTreeSet};

use gymnasium_core::EnvIdentity;
use gymnasium_envs::{
    NativeEnvCatalog, NativeEnvConfig, NativeFamilyAction, NativeSpaceSchema, Observation,
};
use rand::SeedableRng;
use rand::rngs::StdRng;

/// Rows that reproduce a reference implementation's behaviour, including what it does after
/// termination (Gymnasium keeps integrating CartPole and the articulated bodies).
const REFERENCE_ROWS: &[&str] = &[
    "rs/classic_control/acrobot",
    "rs/classic_control/cart_pole",
    "rs/classic_control/mountain_car",
    "rs/classic_control/pendulum",
];

fn is_reference(id: &str, options: &BTreeMap<String, String>) -> bool {
    if options
        .get("dynamics")
        .is_some_and(|value| value == "hidden")
    {
        return false;
    }
    REFERENCE_ROWS.contains(&id)
        || id.starts_with("rs/control_suite/")
        || (id.starts_with("rs/physics/")
            && id != "rs/physics/reacher"
            && id != "rs/physics/pusher")
}

/// Native rows whose random play terminates quickly enough to check absorption here.
type RequiredIdentity = (&'static str, &'static [(&'static str, &'static str)]);
const MUST_ABSORB: &[RequiredIdentity] = &[
    ("rs/board_games/block_tower", &[]),
    ("rs/board_games/four_in_a_row", &[]),
    ("rs/board_games/reversi", &[]),
    ("rs/classic_control/ball_beam", &[]),
    ("rs/classic_control/flappy", &[]),
    ("rs/classic_control/furuta_pendulum", &[]),
    ("rs/classic_control/quadrotor_2d", &[]),
    ("rs/combinatorial/knapsack", &[]),
    ("rs/combinatorial/tsp", &[]),
    ("rs/fields/wildfire", &[]),
    (
        "rs/physics/lander",
        &[("action", "continuous"), ("dynamics", "hidden")],
    ),
    ("rs/toy_text/blackjack", &[]),
    ("rs/toy_text/grid_world", &[("map", "grid_world")]),
    ("rs/toy_text/grid_world", &[("map", "frozen_lake")]),
];

fn values(observation: &Observation) -> Vec<f32> {
    observation.iter().copied().collect()
}

#[test]
fn random_play_stays_inside_every_published_reward_range() {
    let catalog = NativeEnvCatalog::new().expect("catalog");
    for identity in catalog.registry().identities() {
        let variant = catalog
            .resolve(identity.id(), identity.options())
            .expect("registered identity");
        let descriptor = catalog
            .descriptor_with_options(variant.row_id(), variant.options())
            .expect("every host variant has a descriptor");

        let id = descriptor.id().to_string();
        let Some(range) = descriptor.spec().reward_range() else {
            continue;
        };
        let mut env = catalog
            .make_family(
                NativeEnvConfig::new(id.clone())
                    .with_options(variant.options().clone())
                    .with_seed(5),
            )
            .expect("make");
        env.reset().expect("reset");
        let mut rng = StdRng::seed_from_u64(9);
        for step in 0..300 {
            let result = env.step_sampled(&mut rng).expect("step");
            let reward = f64::from(result.reward);
            if let Some(min) = range.min {
                assert!(
                    reward >= min - 1e-6 * (1.0 + min.abs()),
                    "{id} step {step}: reward {reward} below {min}"
                );
            }
            if let Some(max) = range.max {
                assert!(
                    reward <= max + 1e-6 * (1.0 + max.abs()),
                    "{id} step {step}: reward {reward} above {max}"
                );
            }
            if result.terminated || result.truncated {
                env.reset().expect("reset");
            }
        }
    }
}

#[test]
fn native_terminal_states_absorb() {
    let catalog = NativeEnvCatalog::new().expect("catalog");
    let mut checked = BTreeSet::new();
    for identity in catalog.registry().identities() {
        let variant = catalog
            .resolve(identity.id(), identity.options())
            .expect("registered identity");
        let descriptor = catalog
            .descriptor_with_options(variant.row_id(), variant.options())
            .expect("every host variant has a descriptor");

        let id = descriptor.id().to_string();
        if is_reference(&id, variant.options()) {
            continue;
        }
        let mut env = catalog
            .make_family(
                NativeEnvConfig::new(id.clone())
                    .with_options(variant.options().clone())
                    .with_seed(3)
                    .without_time_limit(),
            )
            .expect("make");
        env.reset().expect("reset");
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..2_000 {
            let result = env.step_sampled(&mut rng).expect("step");
            if !result.terminated {
                continue;
            }
            let terminal = values(&result.observation);
            for extra in 0..3 {
                let after = env.step_sampled(&mut rng).expect("step after the end");
                assert_eq!(after.reward, 0.0, "{id}: extra step {extra} paid a reward");
                assert!(
                    after.terminated,
                    "{id}: extra step {extra} left the terminal state"
                );
                assert!(!after.truncated, "{id}: extra step {extra} truncated");
                assert_eq!(
                    values(&after.observation),
                    terminal,
                    "{id}: extra step {extra} moved the terminal state"
                );
            }
            checked.insert(descriptor.identity().clone());
            break;
        }
    }
    let missing: Vec<_> = MUST_ABSORB
        .iter()
        .filter(|(id, options)| {
            let identity = EnvIdentity::new(
                *id,
                options
                    .iter()
                    .map(|(name, value)| ((*name).into(), (*value).into()))
                    .collect(),
            );
            !checked.contains(&identity)
        })
        .collect();
    assert!(
        missing.is_empty(),
        "never reached a terminal state: {missing:?}"
    );
}

#[test]
fn every_row_admits_actions_the_same_way() {
    let catalog = NativeEnvCatalog::new().expect("catalog");
    for identity in catalog.registry().identities() {
        let variant = catalog
            .resolve(identity.id(), identity.options())
            .expect("registered identity");
        let descriptor = catalog
            .descriptor_with_options(variant.row_id(), variant.options())
            .expect("every host variant has a descriptor");

        let id = descriptor.id().to_string();
        let make = || {
            catalog
                .make_family(
                    NativeEnvConfig::new(id.clone())
                        .with_options(variant.options().clone())
                        .with_seed(1),
                )
                .expect("make")
        };
        // A step before the first reset is refused.
        let mut fresh = make();
        assert!(
            fresh.step_sampled(&mut StdRng::seed_from_u64(1)).is_err(),
            "{id}: a step before reset was accepted"
        );
        let (refused, admitted) = match descriptor.action_schema() {
            NativeSpaceSchema::Discrete { n, start, .. } => (
                vec![NativeFamilyAction::Discrete(start + n)],
                vec![NativeFamilyAction::Discrete(start)],
            ),
            NativeSpaceSchema::Box { shape, .. } => {
                let len: usize = shape.iter().product();
                (
                    vec![
                        NativeFamilyAction::Continuous(vec![f32::NAN; len]),
                        NativeFamilyAction::Continuous(vec![f32::INFINITY; len]),
                    ],
                    vec![NativeFamilyAction::Continuous(vec![5.0; len])],
                )
            }
            other => panic!("{id}: unexpected action schema {other:?}"),
        };
        for action in refused {
            let mut env = make();
            env.reset().expect("reset");
            assert!(
                env.step_action(action.clone()).is_err(),
                "{id}: {action:?} was admitted"
            );
        }
        for action in admitted {
            let mut env = make();
            env.reset().expect("reset");
            let result = env.step_action(action.clone());
            assert!(result.is_ok(), "{id}: {action:?} was refused: {result:?}");
        }
    }
}
