//! The published action mask: the observation's tail and `info["action_mask"]` agree on every
//! reset and step, an episode ends exactly when the mask empties, a masked action forfeits
//! without moving the state, and the steps after an episode ends are absorbing.

use gymnasium_core::{Env, InfoValue};
use gymnasium_envs::{NativeEnvCatalog, NativeEnvConfig};

use super::Mix;

/// `(id, actions, observation length, declared reward range)`.
const ROWS: [(&str, usize, usize, (f32, f32)); 5] = [
    ("rs/board_games/four_in_a_row", 7, 91, (-1.0, 1.0)),
    ("rs/board_games/reversi", 65, 193, (-1.0, 1.0)),
    ("rs/combinatorial/tsp", 20, 100, (-40.0, 0.0)),
    ("rs/combinatorial/knapsack", 30, 122, (-1.0, 1.0)),
    ("rs/board_games/block_tower", 108, 505, (-1.0, 1.0)),
];

fn tail(observation: &[f32], actions: usize) -> Vec<bool> {
    observation[observation.len() - actions..]
        .iter()
        .map(|value| match value {
            0.0 => false,
            1.0 => true,
            other => panic!("mask value {other}"),
        })
        .collect()
}

#[test]
fn the_observation_tail_and_info_publish_the_same_mask_until_it_empties() {
    let catalog = NativeEnvCatalog::new().expect("catalog");
    for (id, actions, length, (low, high)) in ROWS {
        for seed in 0..12 {
            let mut env = catalog
                .make(NativeEnvConfig::new(id).with_seed(seed))
                .expect("environment");
            let reset = env.reset().expect("reset");
            let observation = super::values(&reset.observation);
            assert_eq!(observation.len(), length, "{id}");
            let mut mask = tail(&observation, actions);
            assert_eq!(mask, super::mask_of(&reset.info), "{id} seed {seed} reset");
            assert!(
                mask.iter().any(|legal| *legal),
                "{id} starts with a legal action"
            );
            let mut mix = Mix(seed);
            loop {
                let action = mix.legal(&mask);
                let step = env
                    .step(env.discrete_action(action).expect("action"))
                    .expect("step");
                assert!(
                    (low..=high).contains(&step.reward),
                    "{id} seed {seed}: reward {} outside the declared range",
                    step.reward
                );
                assert!(step.info.get("illegal_action").is_none(), "{id}");
                let observation = super::values(&step.observation);
                mask = tail(&observation, actions);
                assert_eq!(mask, super::mask_of(&step.info), "{id} seed {seed} step");
                assert_eq!(
                    step.terminated,
                    !mask.iter().any(|legal| *legal),
                    "{id} seed {seed}: termination is the empty mask"
                );
                if step.terminated || step.truncated {
                    assert!(step.terminated, "{id} ends by its rules within the limit");
                    break;
                }
            }
        }
    }
}

#[test]
fn a_masked_action_forfeits_without_moving_and_the_episode_then_absorbs() {
    let catalog = NativeEnvCatalog::new().expect("catalog");
    for (id, actions, _, _) in ROWS {
        let mut env = catalog
            .make(NativeEnvConfig::new(id).with_seed(3))
            .expect("environment");
        let mut observation = super::values(&env.reset().expect("reset").observation);
        let mut mix = Mix(17);
        // Play legal moves until the mask forbids something, starting over if a game ends first.
        let illegal = loop {
            let mask = tail(&observation, actions);
            if let Some(illegal) = (0..actions).find(|a| !mask[*a]) {
                break illegal;
            }
            let step = env
                .step(env.discrete_action(mix.legal(&mask)).expect("action"))
                .expect("step");
            observation = super::values(&step.observation);
            if step.terminated || step.truncated {
                observation = super::values(&env.reset().expect("reset").observation);
            }
        };
        let forfeit = env
            .step(env.discrete_action(illegal).expect("action"))
            .expect("a masked action is not an error");
        assert!(forfeit.terminated, "{id} forfeit terminates");
        assert!(forfeit.reward < 0.0, "{id} forfeit pays a penalty");
        assert_eq!(
            forfeit.info.get("illegal_action"),
            Some(&InfoValue::Bool(true)),
            "{id}"
        );
        assert_eq!(
            super::values(&forfeit.observation),
            observation,
            "{id} unmoved"
        );
        for action in [0, actions - 1] {
            let after = env
                .step(env.discrete_action(action).expect("action"))
                .expect("absorbing step");
            assert!(after.terminated, "{id}");
            assert_eq!(after.reward, 0.0, "{id}");
            assert!(after.info.get("illegal_action").is_none(), "{id}");
            assert_eq!(super::values(&after.observation), observation, "{id}");
        }
        // Out-of-range actions stay errors and change nothing.
        assert!(
            env.step(env.discrete_action(actions).expect("action"))
                .is_err()
        );
        let after = env
            .step(env.discrete_action(0).expect("action"))
            .expect("absorbing step");
        assert_eq!(
            super::values(&after.observation),
            observation,
            "{id} after a refusal"
        );
    }
}
