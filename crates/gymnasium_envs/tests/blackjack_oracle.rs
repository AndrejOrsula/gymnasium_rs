#![cfg(feature = "ndarray")]

use std::collections::BTreeMap;

use gymnasium_core::{Env, InfoValue, ParameterizedEnv, RenderMode, RenderOutput, ResetOptions};
use gymnasium_envs::{BlackjackConfig, BlackjackEnv, BlackjackParams, BlackjackState};
use rand::{RngExt, SeedableRng, rngs::StdRng};

fn state(
    player_sum: u8,
    player_usable_ace: bool,
    player_natural: bool,
    dealer_sum: u8,
    dealer_usable_ace: bool,
    dealer_natural: bool,
    dealer_upcard: u8,
) -> BlackjackState {
    BlackjackState::new(
        player_sum,
        player_usable_ace,
        player_natural,
        dealer_sum,
        dealer_usable_ace,
        dealer_natural,
        dealer_upcard,
    )
}

fn pinned(state: BlackjackState, seed: u64, params: BlackjackParams) -> BlackjackEnv {
    BlackjackEnv::new(
        BlackjackConfig::default()
            .with_seed(seed)
            .with_initial_state(state)
            .with_params(params),
    )
    .expect("fixture state is valid")
}

fn reference_card(seed: u64) -> u8 {
    // Independent replacement-deck oracle: ranks 1..=13, with face cards valued at 10.
    let mut rng = StdRng::seed_from_u64(seed);
    rng.random_range(1..=13).min(10)
}

fn seed_drawing(predicate: impl Fn(u8) -> bool) -> (u64, u8) {
    (0..10_000)
        .map(|seed| (seed, reference_card(seed)))
        .find(|(_, card)| predicate(*card))
        .expect("bounded seed range contains a matching deck draw")
}

fn step(env: &mut BlackjackEnv, action: usize) -> gymnasium_core::StepReturn<BlackjackEnv> {
    env.step(BlackjackEnv::action(action).expect("valid action encoding"))
        .expect("valid Blackjack transition")
}

#[test]
fn hit_promotes_and_demotes_aces_using_replacement_deck_cards() {
    let (ace_seed, ace) = seed_drawing(|card| card == 1);
    let mut promotion = pinned(
        state(10, false, false, 17, false, false, 10),
        ace_seed,
        BlackjackParams::default(),
    );
    promotion.reset().unwrap();
    let promoted = step(&mut promotion, 1);
    assert_eq!(ace, 1);
    assert_eq!(
        promoted.observation.as_slice().expect("array observation"),
        &[21.0, 10.0, 1.0]
    );
    assert_eq!(promotion.state().unwrap().player_sum, 21);
    assert!(promotion.state().unwrap().player_usable_ace);
    assert!(!promotion.state().unwrap().player_natural);
    assert!(!promoted.terminated);

    let (demotion_seed, card) = seed_drawing(|card| (2..=10).contains(&card));
    let mut demotion = pinned(
        state(20, true, false, 17, false, false, 10),
        demotion_seed,
        BlackjackParams::default(),
    );
    demotion.reset().unwrap();
    let demoted = step(&mut demotion, 1);
    assert_eq!(demoted.observation[0], f32::from(10 + card));
    assert_eq!(demoted.observation[2], 0.0);
    assert_eq!(demotion.state().unwrap().player_sum, 10 + card);
    assert!(!demotion.state().unwrap().player_usable_ace);
    assert!(!demoted.terminated);
}

#[test]
fn stick_stops_on_soft_seventeen_and_scores_known_outcomes() {
    let cases = [
        (state(20, false, false, 17, false, false, 10), 1.0),
        (state(16, false, false, 17, false, false, 10), -1.0),
        (state(18, false, false, 18, false, false, 10), 0.0),
        (state(18, false, false, 17, true, false, 1), 1.0),
    ];
    for (latent, expected_reward) in cases {
        let mut env = pinned(latent, 31, BlackjackParams::default());
        env.reset().unwrap();
        let result = step(&mut env, 0);
        assert!(result.terminated);
        assert!(!result.truncated);
        assert_eq!(result.reward, expected_reward);
        assert_eq!(env.state().unwrap().dealer_sum, latent.dealer_sum);
    }
}

#[test]
fn natural_and_sutton_barto_rules_have_their_documented_precedence() {
    let player_natural = state(21, true, true, 20, false, false, 10);
    for (params, expected) in [
        (BlackjackParams::default(), 1.0),
        (
            BlackjackParams {
                natural: true,
                sab: false,
            },
            1.5,
        ),
        (
            BlackjackParams {
                natural: true,
                sab: true,
            },
            1.0,
        ),
    ] {
        let mut env = pinned(player_natural, 3, params);
        env.reset().unwrap();
        assert_eq!(step(&mut env, 0).reward, expected);
    }

    let both_natural = state(21, true, true, 21, true, true, 1);
    for params in [
        BlackjackParams {
            natural: true,
            sab: false,
        },
        BlackjackParams {
            natural: true,
            sab: true,
        },
    ] {
        let mut env = pinned(both_natural, 4, params);
        env.reset().unwrap();
        assert_eq!(step(&mut env, 0).reward, 0.0);
    }
}

#[test]
fn hitting_to_twenty_one_does_not_retroactively_make_a_natural() {
    let (seed, card) = seed_drawing(|card| card == 1);
    let mut env = pinned(
        state(20, false, false, 17, false, false, 10),
        seed,
        BlackjackParams {
            natural: true,
            sab: false,
        },
    );
    env.reset().unwrap();
    let hit = step(&mut env, 1);
    assert_eq!(card, 1);
    assert_eq!(hit.observation[0], 21.0);
    assert!(!env.state().unwrap().player_natural);
    assert_eq!(step(&mut env, 0).reward, 1.0);
}

#[test]
fn hit_bust_ends_with_a_loss() {
    let (seed, card) = seed_drawing(|card| card >= 10);
    let mut env = pinned(
        state(12, false, false, 17, false, false, 10),
        seed,
        BlackjackParams::default(),
    );
    env.reset().unwrap();
    let result = step(&mut env, 1);
    assert_eq!(result.observation[0], f32::from(12 + card));
    assert!(result.terminated);
    assert!(!result.truncated);
    assert_eq!(result.reward, -1.0);
}

#[test]
fn seeded_twins_replay_the_same_actions_and_transitions() {
    let mut left = BlackjackEnv::new(BlackjackConfig::default().with_seed(0xB1AC_2026)).unwrap();
    let mut right = BlackjackEnv::new(BlackjackConfig::default().with_seed(0xB1AC_2026)).unwrap();
    assert_eq!(
        left.reset().unwrap().observation,
        right.reset().unwrap().observation
    );
    for action in [1, 1, 0] {
        let left_step = step(&mut left, action);
        let right_step = step(&mut right, action);
        assert_eq!(left_step.observation, right_step.observation);
        assert_eq!(left_step.reward, right_step.reward);
        assert_eq!(left_step.terminated, right_step.terminated);
        assert_eq!(left_step.truncated, right_step.truncated);
        if left_step.terminated || left_step.truncated {
            break;
        }
    }
}

#[test]
fn observation_and_render_never_expose_the_dealers_hidden_total() {
    let public = |dealer_sum| state(20, false, false, dealer_sum, false, false, 10);
    let mut low = BlackjackEnv::new(
        BlackjackConfig::default()
            .with_render_mode(RenderMode::Text)
            .with_initial_state(public(17)),
    )
    .unwrap();
    let mut high = BlackjackEnv::new(
        BlackjackConfig::default()
            .with_render_mode(RenderMode::Text)
            .with_initial_state(public(20)),
    )
    .unwrap();
    let low_obs = low.reset().unwrap().observation;
    let high_obs = high.reset().unwrap().observation;
    assert_eq!(low_obs, high_obs);
    let RenderOutput::Text(low_text) = low.render().unwrap() else {
        panic!("text rendering mode returns text");
    };
    let RenderOutput::Text(high_text) = high.render().unwrap() else {
        panic!("text rendering mode returns text");
    };
    assert_eq!(low_text, high_text);

    let mut low_scene = BlackjackEnv::new(
        BlackjackConfig::default()
            .with_render_mode(RenderMode::Scene)
            .with_initial_state(public(17)),
    )
    .unwrap();
    let mut high_scene = BlackjackEnv::new(
        BlackjackConfig::default()
            .with_render_mode(RenderMode::Scene)
            .with_initial_state(public(20)),
    )
    .unwrap();
    low_scene.reset().unwrap();
    high_scene.reset().unwrap();
    assert_eq!(
        low_scene.render().unwrap().as_scene(),
        high_scene.render().unwrap().as_scene()
    );
}

#[test]
fn usable_ace_indicator_rasterizes_with_the_player_hand() {
    let mut env = BlackjackEnv::new(
        BlackjackConfig::default()
            .with_render_mode(RenderMode::Scene)
            .with_initial_state(state(20, true, false, 17, false, false, 10)),
    )
    .unwrap();
    env.reset().unwrap();
    let RenderOutput::Scene(scene) = env.render().unwrap() else {
        panic!("scene mode returns a scene");
    };
    let gymnasium_core::RenderFrame::RgbArray {
        data,
        width,
        height,
    } = scene.rasterize(600, 500, [0, 0, 0]).unwrap()
    else {
        panic!("scene rasterization returns RGB pixels");
    };
    let pixel = |x: usize, y: usize| {
        let index = (y * width + x) * 3;
        &data[index..index + 3]
    };
    assert_eq!((width, height), (600, 500));
    assert_eq!(pixel(300, 440), &[190, 45, 45]);
    assert_eq!(pixel(216, 155), &[255, 255, 255]);

    if let Some(path) = std::env::var_os("BLACKJACK_SCENE_CAPTURE") {
        let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
        ppm.extend_from_slice(&data);
        std::fs::write(path, ppm).expect("write requested private CPU raster capture");
    }
}

#[test]
fn invalid_latent_states_reject_flags_sums_and_non_integral_values() {
    let mut env = BlackjackEnv::new(BlackjackConfig::default().with_seed(90)).unwrap();
    env.reset().unwrap();
    let invalid_states = [
        vec![20.0, 0.0, 1.0, 17.0, 0.0, 0.0, 10.0], // false natural flag
        vec![3.0, 0.0, 0.0, 17.0, 0.0, 0.0, 10.0],  // unrealizable sum
        vec![20.0, 0.5, 0.0, 17.0, 0.0, 0.0, 10.0], // non-boolean flag
        vec![20.5, 0.0, 0.0, 17.0, 0.0, 0.0, 10.0], // fractional sum
        vec![20.0, 0.0, 0.0, 17.0, 0.0, 0.0, f64::NAN], // non-finite card
    ];
    for invalid in invalid_states {
        assert!(
            env.reset_with(ResetOptions::new().with_initial_state(invalid))
                .is_err()
        );
    }
}

#[test]
fn invalid_reset_options_preserve_state_parameters_and_rng() {
    let cfg = BlackjackConfig::default().with_seed(0x5151);
    let mut actual = BlackjackEnv::new(cfg.clone()).unwrap();
    let mut control = BlackjackEnv::new(cfg).unwrap();
    let first = actual.reset().unwrap();
    assert_eq!(first.observation, control.reset().unwrap().observation);
    let before = actual.state();
    let params_before = *actual.params();

    let params = BTreeMap::from([("natural".to_owned(), InfoValue::Bool(true))]);
    let invalid = state(32, false, false, 17, false, false, 10);
    assert!(
        actual
            .reset_with(
                ResetOptions::new()
                    .with_seed(999)
                    .with_params(params)
                    .with_initial_state([
                        f64::from(invalid.player_sum),
                        0.0,
                        0.0,
                        f64::from(invalid.dealer_sum),
                        0.0,
                        0.0,
                        f64::from(invalid.dealer_upcard),
                    ]),
            )
            .is_err()
    );
    assert_eq!(actual.state(), before);
    assert_eq!(*actual.params(), params_before);
    assert_eq!(
        actual.reset().unwrap().observation,
        control.reset().unwrap().observation
    );
}

#[test]
fn invalid_action_preserves_state_and_random_stream() {
    let initial = state(12, false, false, 17, false, false, 10);
    let mut actual = pinned(initial, 0xA11C, BlackjackParams::default());
    let mut control = pinned(initial, 0xA11C, BlackjackParams::default());
    actual.reset().unwrap();
    control.reset().unwrap();
    let before = actual.state();

    let invalid = ndarray::ArrayD::from_elem(ndarray::IxDyn(&[1]), 2_usize);
    assert!(actual.step(invalid).is_err());
    assert_eq!(actual.state(), before);
    let actual_step = step(&mut actual, 1);
    let control_step = step(&mut control, 1);
    assert_eq!(actual_step.observation, control_step.observation);
    assert_eq!(actual_step.reward, control_step.reward);
    assert_eq!(actual_step.terminated, control_step.terminated);
}
