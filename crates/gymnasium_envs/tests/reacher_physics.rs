//! Independent geometry and physics checks for the two-link Rapier Reacher.
#![cfg(feature = "rapier")]

use gymnasium_core::{
    Env, InfoValue, ParameterizedEnv, Primitive, RenderFrame, RenderMode, RenderOutput,
    ResetOptions,
};
use gymnasium_envs::physics::reacher;
use gymnasium_envs::{
    ContinuousAction, NativeEnvCatalog, NativeEnvConfig, Observation, ReacherConfig, ReacherEnv,
    ReacherParams, ReacherState,
};
use std::collections::BTreeMap;
use std::f32::consts::PI as F32_PI;
use std::f64::consts::PI;

const HALF_LINK: f64 = 0.25;

fn configured(state: ReacherState) -> ReacherConfig {
    ReacherConfig {
        initial_state: Some(state),
        params: ReacherParams {
            goal_radius: 0.75,
            ..ReacherParams::default()
        },
        ..ReacherConfig::default()
    }
}

fn values(observation: &Observation) -> &[f32] {
    observation
        .as_slice_memory_order()
        .expect("contiguous observation access must succeed")
}

fn reversed_action(shoulder: f32, elbow: f32) -> ContinuousAction {
    let action = ndarray::arr1(&[elbow, shoulder]).slice_move(ndarray::s![..;-1]);
    assert_eq!(action.as_slice_memory_order(), Some(&[elbow, shoulder][..]));
    assert_eq!(action[[0]], shoulder);
    action.into_dyn()
}

fn strided_action(shoulder: f32, elbow: f32) -> ContinuousAction {
    ndarray::arr1(&[shoulder, 99.0, elbow])
        .slice_move(ndarray::s![..;2])
        .into_dyn()
}

fn tip(q1: f64, q2: f64) -> (f64, f64) {
    (
        2.0 * HALF_LINK * q1.cos() + 2.0 * HALF_LINK * (q1 + q2).cos(),
        2.0 * HALF_LINK * q1.sin() + 2.0 * HALF_LINK * (q1 + q2).sin(),
    )
}

#[test]
fn pinned_angles_match_independent_two_link_forward_geometry_and_observation_layout() {
    let q1 = 0.7_f64;
    let q2 = -1.1_f64;
    let state = ReacherState::new(q1, q2, 0.0, 0.0, 0.1, -0.2);
    let mut env =
        ReacherEnv::new(configured(state)).expect("environment construction must succeed");
    let observation = env
        .reset()
        .expect("environment reset must succeed")
        .observation;
    let observed = values(&observation);

    assert_eq!(observed.len(), 14);
    assert!(observed.iter().all(|value| value.is_finite()));
    let expected_link1 = (HALF_LINK * q1.cos(), HALF_LINK * q1.sin());
    let expected_link2 = (
        0.5 * q1.cos() + HALF_LINK * (q1 + q2).cos(),
        0.5 * q1.sin() + HALF_LINK * (q1 + q2).sin(),
    );
    for (actual, expected) in [
        (observed[0], expected_link1.0),
        (observed[1], expected_link1.1),
        (observed[2], q1),
        (observed[6], expected_link2.0),
        (observed[7], expected_link2.1),
        (observed[8], q1 + q2),
        (observed[12], 0.1),
        (observed[13], -0.2),
    ] {
        assert!(
            (f64::from(actual) - expected).abs() < 2.0e-6,
            "observation component {actual} differs from expected {expected}"
        );
    }
    assert!(observed[3..6].iter().all(|value| *value == 0.0));
    assert!(observed[9..12].iter().all(|value| *value == 0.0));
}

#[test]
fn reset_centers_have_velocity_from_joint_rates_and_clear_prior_action() {
    let q1 = 0.7_f64;
    let q2 = -1.1_f64;
    let shoulder_rate = 0.6_f64;
    let elbow_rate = -0.35_f64;
    let state = ReacherState::new(q1, q2, shoulder_rate, elbow_rate, 0.1, -0.2);
    let mut env =
        ReacherEnv::new(configured(state)).expect("environment construction must succeed");
    env.reset().expect("environment reset must succeed");
    env.step(ReacherEnv::action(1.0, -1.0).expect("action construction must succeed"))
        .expect("environment step must succeed");

    let reset = env.reset().expect("environment reset must succeed");
    let observed = values(&reset.observation);
    let q2_world = q1 + q2;
    let elbow_rate_world = shoulder_rate + elbow_rate;
    let expected = [
        -HALF_LINK * shoulder_rate * q1.sin(),
        HALF_LINK * shoulder_rate * q1.cos(),
        shoulder_rate,
        -2.0 * HALF_LINK * shoulder_rate * q1.sin() - HALF_LINK * elbow_rate_world * q2_world.sin(),
        2.0 * HALF_LINK * shoulder_rate * q1.cos() + HALF_LINK * elbow_rate_world * q2_world.cos(),
        elbow_rate_world,
    ];
    for (actual, expected) in [
        (observed[3], expected[0]),
        (observed[4], expected[1]),
        (observed[5], expected[2]),
        (observed[9], expected[3]),
        (observed[10], expected[4]),
        (observed[11], expected[5]),
    ] {
        assert!(
            (f64::from(actual) - expected).abs() < 2.0e-6,
            "observation component {actual} differs from expected {expected}"
        );
    }
}

#[test]
fn reset_with_preserves_configured_pin_until_a_request_overrides_it() {
    let pinned = ReacherState::new(0.2, -0.4, 0.1, 0.2, 0.1, -0.2);
    let requested = ReacherState::new(-0.4, 0.7, -0.3, 0.4, -0.2, 0.1);
    let mut env =
        ReacherEnv::new(configured(pinned)).expect("environment construction must succeed");

    env.reset().expect("environment reset must succeed");
    assert_eq!(env.state(), Some(pinned));
    env.reset_with(ResetOptions::new())
        .expect("environment reset must succeed");
    assert_eq!(env.state(), Some(pinned));
    env.reset_with(ResetOptions::new().with_seed(17))
        .expect("seeded reset must succeed");
    assert_eq!(env.state(), Some(pinned));
    env.reset_with(ResetOptions::new().with_initial_state(vec![
        requested.shoulder_angle,
        requested.elbow_angle,
        requested.shoulder_velocity,
        requested.elbow_velocity,
        requested.target_x,
        requested.target_y,
    ]))
    .expect("reset to the requested initial state must succeed");
    assert_eq!(env.state(), Some(requested));
    env.reset().expect("environment reset must succeed");
    assert_eq!(env.state(), Some(pinned));
}

#[test]
fn solver_keeps_the_shoulder_anchor_and_elbow_connection_within_tolerance() {
    let state = ReacherState::new(0.4, -0.8, 0.0, 0.0, 0.0, 0.0);
    let mut env =
        ReacherEnv::new(configured(state)).expect("environment construction must succeed");
    env.reset().expect("environment reset must succeed");

    for index in 0..180 {
        let action = match index % 4 {
            0 => [1.0, -1.0],
            1 => [-1.0, 0.5],
            2 => [0.25, 1.0],
            _ => [-0.5, -0.25],
        };
        let step = env
            .step(
                ReacherEnv::action(action[0], action[1]).expect("action construction must succeed"),
            )
            .expect("environment step must succeed");
        let observation = values(&step.observation);
        let (x1, y1, q1) = (
            f64::from(observation[0]),
            f64::from(observation[1]),
            f64::from(observation[2]),
        );
        let (x2, y2, q2) = (
            f64::from(observation[6]),
            f64::from(observation[7]),
            f64::from(observation[8]),
        );

        let shoulder_error = (x1 - HALF_LINK * q1.cos()).hypot(y1 - HALF_LINK * q1.sin());
        let elbow_error = (x1 + HALF_LINK * q1.cos() - x2 + HALF_LINK * q2.cos())
            .hypot(y1 + HALF_LINK * q1.sin() - y2 + HALF_LINK * q2.sin());
        assert!(
            shoulder_error < 2.0e-3,
            "shoulder residual {shoulder_error}"
        );
        assert!(elbow_error < 2.0e-3, "elbow residual {elbow_error}");
    }
}

#[test]
fn joint_actions_have_their_signed_effect_and_elbow_action_has_opposite_reaction() {
    let state = ReacherState::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let mut shoulder =
        ReacherEnv::new(configured(state)).expect("environment construction must succeed");
    let mut elbow =
        ReacherEnv::new(configured(state)).expect("environment construction must succeed");
    shoulder.reset().expect("environment reset must succeed");
    elbow.reset().expect("environment reset must succeed");

    let shoulder_step = shoulder
        .step(ReacherEnv::action(0.5, 0.0).expect("action construction must succeed"))
        .expect("environment step must succeed");
    let elbow_step = elbow
        .step(ReacherEnv::action(0.0, 0.5).expect("action construction must succeed"))
        .expect("environment step must succeed");
    let shoulder_values = values(&shoulder_step.observation);
    let elbow_values = values(&elbow_step.observation);

    assert!(
        shoulder_values[5] > 0.0,
        "positive shoulder torque must accelerate shoulder positively"
    );
    let shoulder_elbow_rate = elbow_values[11] - elbow_values[5];
    assert!(
        shoulder_elbow_rate > 0.0,
        "positive elbow torque must accelerate relative elbow positively"
    );
    assert!(
        elbow_values[5] < 0.0,
        "elbow torque must produce an opposite shoulder reaction"
    );
    assert!(
        elbow_values[11] > 0.0,
        "elbow link must accelerate in the applied direction"
    );
}

#[test]
fn reversed_contiguous_actions_keep_logical_joint_order_and_clip_cost() {
    let initial = ReacherState::new(0.1, -0.2, 0.0, 0.0, 0.1, -0.1);
    let mut reversed =
        ReacherEnv::new(configured(initial)).expect("environment construction must succeed");
    let mut standard =
        ReacherEnv::new(configured(initial)).expect("environment construction must succeed");
    reversed.reset().expect("environment reset must succeed");
    standard.reset().expect("environment reset must succeed");

    let reversed_step = reversed
        .step(reversed_action(2.0, -3.0))
        .expect("environment step must succeed");
    let standard_step = standard
        .step(ReacherEnv::action(1.0, -1.0).expect("action construction must succeed"))
        .expect("environment step must succeed");
    assert_eq!(reversed_step.observation, standard_step.observation);
    assert_eq!(reversed_step.reward, standard_step.reward);
    assert!(reversed_step.reward.is_finite());
    assert!(!reversed_step.terminated && !reversed_step.truncated);
}

#[test]
fn noncontiguous_actions_are_rejected_without_changing_state() {
    let initial = ReacherState::new(0.1, -0.2, 0.0, 0.0, 0.1, -0.1);
    let mut env =
        ReacherEnv::new(configured(initial)).expect("environment construction must succeed");
    env.reset().expect("environment reset must succeed");
    let before = env.state();
    let action = strided_action(0.2, -0.3);
    assert!(action.as_slice_memory_order().is_none());
    assert!(env.step(action).is_err());
    assert_eq!(env.state(), before);
}

#[test]
fn zero_action_is_stationary_and_a_target_hit_has_zero_reward_without_termination() {
    let state = ReacherState::new(0.2, -0.4, 0.0, 0.0, 0.1, 0.0);
    let mut env =
        ReacherEnv::new(configured(state)).expect("environment construction must succeed");
    let initial = env
        .reset()
        .expect("environment reset must succeed")
        .observation;
    let next = env
        .step(ReacherEnv::action(0.0, 0.0).expect("action construction must succeed"))
        .expect("environment step must succeed");
    for (before, after) in values(&initial).iter().zip(values(&next.observation)) {
        assert!((before - after).abs() < 1.0e-7);
    }
    assert!(!next.terminated && !next.truncated);

    let hit_state = ReacherState::new(0.0, PI, 0.0, 0.0, 0.0, 0.0);
    let mut hit =
        ReacherEnv::new(configured(hit_state)).expect("environment construction must succeed");
    hit.reset().expect("environment reset must succeed");
    let result = hit
        .step(ReacherEnv::action(0.0, 0.0).expect("action construction must succeed"))
        .expect("environment step must succeed");
    assert!(
        result.reward.abs() < 1.0e-7,
        "exact target hit reward {}",
        result.reward
    );
    assert!(!result.terminated && !result.truncated);
}

#[test]
fn reward_matches_analytic_tip_distance_and_effort_without_success_termination() {
    let q1 = 0.6_f64;
    let q2 = -0.9_f64;
    let (tip_x, tip_y) = tip(q1, q2);
    let target = (0.1_f64, -0.05_f64);
    let state = ReacherState::new(q1, q2, 0.0, 0.0, target.0, target.1);
    let mut env =
        ReacherEnv::new(configured(state)).expect("environment construction must succeed");
    env.reset().expect("environment reset must succeed");

    let result = env
        .step(ReacherEnv::action(0.0, 0.0).expect("action construction must succeed"))
        .expect("environment step must succeed");
    let expected = -((tip_x - target.0).hypot(tip_y - target.1)) as f32;
    assert!((result.reward - expected).abs() < 2.0e-6);
    assert!(!result.terminated && !result.truncated);
}

#[test]
fn seeded_resets_and_action_sequences_replay_exactly() {
    let mut first = ReacherEnv::new(ReacherConfig::default().with_seed(73))
        .expect("seeded environment construction must succeed");
    let mut replay = ReacherEnv::new(ReacherConfig::default().with_seed(73))
        .expect("seeded environment construction must succeed");
    assert_eq!(
        first
            .reset()
            .expect("environment reset must succeed")
            .observation,
        replay
            .reset()
            .expect("environment reset must succeed")
            .observation
    );

    for action in [[0.25, -0.5], [-0.75, 0.1], [1.0, 1.0], [0.0, -1.0]] {
        let a = first
            .step(
                ReacherEnv::action(action[0], action[1]).expect("action construction must succeed"),
            )
            .expect("environment step must succeed");
        let b = replay
            .step(
                ReacherEnv::action(action[0], action[1]).expect("action construction must succeed"),
            )
            .expect("environment step must succeed");
        assert_eq!(a.observation, b.observation);
        assert_eq!(a.reward, b.reward);
        assert_eq!(a.terminated, b.terminated);
        assert_eq!(a.truncated, b.truncated);
    }

    let a = first
        .reset_with(ResetOptions::new().with_seed(991))
        .expect("seeded reset must succeed");
    let b = replay
        .reset_with(ResetOptions::new().with_seed(991))
        .expect("seeded reset must succeed");
    assert_eq!(a.observation, b.observation);
}

#[test]
fn full_extension_scene_preserves_the_tip_and_live_scene_matches_stateless_replay() {
    let state = ReacherState::new(0.0, 0.0, 0.0, 0.0, -0.5, 0.25);
    let mut env = ReacherEnv::new(ReacherConfig {
        render_mode: RenderMode::Scene,
        initial_state: Some(state),
        params: ReacherParams {
            goal_radius: 0.75,
            ..ReacherParams::default()
        },
        ..ReacherConfig::default()
    })
    .expect("environment construction must succeed");
    let observation = env
        .reset()
        .expect("environment reset must succeed")
        .observation;
    let live = match env.render().expect("render readback must succeed") {
        RenderOutput::Scene(scene) => scene,
        other => panic!("scene render returned {other:?}"),
    };
    let replay = reacher::scene_from_observation(values(&observation), None)
        .expect("scene reconstruction from observation must succeed");
    assert_eq!(live, replay);

    let Primitive::Circle {
        x: tip_x,
        y: tip_y,
        color: [230, 140, 40, 255],
        ..
    } = live
        .primitives
        .last()
        .expect("last rendered primitive must succeed")
    else {
        panic!("the final scene primitive must mark the physical tip");
    };
    assert!((*tip_x - 0.9).abs() < 1.0e-6);
    assert!(tip_y.abs() < 1.0e-6);

    let RenderFrame::RgbArray { data, width, .. } = live
        .rasterize(500, 500, [0, 0, 0])
        .expect("frame rasterization must succeed")
    else {
        panic!("scene rasterizer must return RGB pixels");
    };
    let pixel = |x: usize, y: usize| {
        let start = (y * width + x) * 3;
        &data[start..start + 3]
    };
    assert_eq!(pixel(475, 250), &[230, 140, 40]);

    let mut invalid = values(&observation).to_vec();
    invalid[0] = 2.01;
    assert!(reacher::scene_from_observation(&invalid, None).is_none());
    invalid = values(&observation).to_vec();
    invalid[12] = 0.751;
    assert!(reacher::scene_from_observation(&invalid, None).is_none());
}

#[test]
fn scene_link_strokes_keep_world_length_and_analytic_endpoints() {
    const SCENE_SCALE: f64 = 0.9;
    let cases = [(0.0_f64, 0.0_f64), (0.7_f64, -1.1_f64)];

    for (q1, q2) in cases {
        let state = ReacherState::new(q1, q2, 0.0, 0.0, 0.0, 0.0);
        let mut env = ReacherEnv::new(ReacherConfig {
            render_mode: RenderMode::Scene,
            initial_state: Some(state),
            params: ReacherParams {
                goal_radius: 0.75,
                ..ReacherParams::default()
            },
            ..ReacherConfig::default()
        })
        .expect("environment construction must succeed");
        env.reset().expect("environment reset must succeed");
        let scene = match env.render().expect("render readback must succeed") {
            RenderOutput::Scene(scene) => scene,
            other => panic!("scene render returned {other:?}"),
        };
        let links: Vec<_> = scene
            .primitives
            .iter()
            .filter_map(|primitive| match primitive {
                Primitive::Line { x1, y1, x2, y2, .. } => Some((*x1, *y1, *x2, *y2)),
                _ => None,
            })
            .collect();
        assert_eq!(links.len(), 2);

        let shoulder = (2.0 * HALF_LINK * q1.cos(), 2.0 * HALF_LINK * q1.sin());
        let tip = (
            shoulder.0 + 2.0 * HALF_LINK * (q1 + q2).cos(),
            shoulder.1 + 2.0 * HALF_LINK * (q1 + q2).sin(),
        );
        let expected = [((0.0, 0.0), shoulder), (shoulder, tip)];
        for (actual, (start, end)) in links.into_iter().zip(expected) {
            let expected = (
                start.0 * SCENE_SCALE,
                start.1 * SCENE_SCALE,
                end.0 * SCENE_SCALE,
                end.1 * SCENE_SCALE,
            );
            for (actual, expected) in [
                (actual.0, expected.0),
                (actual.1, expected.1),
                (actual.2, expected.2),
                (actual.3, expected.3),
            ] {
                assert!(
                    (f64::from(actual) - expected).abs() < 1.0e-6,
                    "link endpoint {actual} differs from expected {expected} for angles ({q1}, {q2})"
                );
            }
            let length = f64::from(actual.2 - actual.0).hypot(f64::from(actual.3 - actual.1));
            assert!(
                (length - 0.45).abs() < 1.0e-6,
                "link stroke length {length}"
            );
        }
    }
}

#[test]
fn sustained_actions_keep_observations_finite_and_within_physical_bounds() {
    let state = ReacherState::new(0.1, -0.2, 0.0, 0.0, 0.0, 0.0);
    let mut env =
        ReacherEnv::new(configured(state)).expect("environment construction must succeed");
    env.reset().expect("environment reset must succeed");

    for index in 0..400 {
        let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
        let step = env
            .step(ReacherEnv::action(sign, -sign).expect("action construction must succeed"))
            .expect("environment step must succeed");
        let observation = values(&step.observation);
        assert!(observation.iter().all(|value| value.is_finite()));
        for offset in [0, 6] {
            assert!(observation[offset].hypot(observation[offset + 1]) < 0.8);
            assert!(observation[offset + 3].abs() < 1_000.0);
            assert!(observation[offset + 4].abs() < 1_000.0);
            assert!(observation[offset + 5].abs() < 1_000.0);
            assert!(observation[offset + 2].abs() <= F32_PI + 1.0e-6);
        }
        assert!(observation[12].hypot(observation[13]) <= 0.75 + 1.0e-6);
        assert!(step.reward.is_finite());
    }
}

#[test]
fn rejected_actions_and_resets_preserve_state_solver_and_rng() {
    let mut env = ReacherEnv::new(ReacherConfig::default().with_seed(307))
        .expect("seeded environment construction must succeed");
    let mut control = ReacherEnv::new(ReacherConfig::default().with_seed(307))
        .expect("seeded environment construction must succeed");
    env.reset().expect("environment reset must succeed");
    control.reset().expect("environment reset must succeed");

    let before = env.state();
    assert!(
        env.step(ReacherEnv::action(f32::NAN, 0.0).expect("action construction must succeed"))
            .is_err()
    );
    assert_eq!(env.state(), before);
    assert!(
        env.reset_with(
            ResetOptions::new()
                .with_seed(88_001)
                .with_initial_state(vec![0.0; 5]),
        )
        .is_err()
    );
    assert_eq!(env.state(), before);

    let next_env = env
        .step(ReacherEnv::action(0.3, -0.2).expect("action construction must succeed"))
        .expect("environment step must succeed");
    let next_control = control
        .step(ReacherEnv::action(0.3, -0.2).expect("action construction must succeed"))
        .expect("environment step must succeed");
    assert_eq!(next_env.observation, next_control.observation);
    assert_eq!(next_env.reward, next_control.reward);

    // An invalid seeded reset must not replace the live RNG used by the next unseeded reset.
    assert!(
        env.reset_with(
            ResetOptions::new()
                .with_seed(123_456)
                .with_initial_state(vec![0.0; 5]),
        )
        .is_err()
    );
    let after_rejected_reset = env
        .reset()
        .expect("environment reset must succeed")
        .observation;
    let expected = control
        .reset()
        .expect("environment reset must succeed")
        .observation;
    assert_eq!(after_rejected_reset, expected);
}

#[test]
fn dynamic_params_accept_a_reachable_fast_state_without_rebuilding_it() {
    let mut reset_guard =
        ReacherEnv::new(ReacherConfig::default()).expect("environment construction must succeed");
    reset_guard.reset().expect("environment reset must succeed");
    assert!(
        reset_guard
            .reset_with(
                ResetOptions::new().with_initial_state(vec![0.0, 0.0, 10.01, 0.0, 0.0, 0.0]),
            )
            .is_err()
    );

    let config = ReacherConfig {
        initial_state: Some(ReacherState::new(0.1, -0.2, 0.0, 0.0, 0.2, 0.0)),
        params: ReacherParams {
            max_torque: 10.0,
            joint_damping: 0.0,
            ..ReacherParams::default()
        },
        ..ReacherConfig::default()
    };
    let mut env = ReacherEnv::new(config.clone())
        .expect("environment construction from cloned config must succeed");
    let mut control = ReacherEnv::new(config).expect("environment construction must succeed");
    env.reset().expect("environment reset must succeed");
    control.reset().expect("environment reset must succeed");

    for _ in 0..200 {
        env.step(ReacherEnv::action(1.0, -1.0).expect("action construction must succeed"))
            .expect("environment step must succeed");
        control
            .step(ReacherEnv::action(1.0, -1.0).expect("action construction must succeed"))
            .expect("environment step must succeed");
    }
    let state_before = env.state().expect("state readback must succeed");
    assert!(state_before.shoulder_velocity.abs() > 10.0);
    assert!(state_before.elbow_velocity.abs() > 10.0);

    let params_before = *env.params();
    let invalid = ReacherParams {
        goal_radius: 0.1,
        ..params_before
    };
    assert!(env.set_params(invalid).is_err());
    assert_eq!(env.params(), &params_before);
    assert_eq!(env.state(), Some(state_before));
    let env_next = env
        .step(ReacherEnv::action(0.25, -0.5).expect("action construction must succeed"))
        .expect("environment step must succeed");
    let control_next = control
        .step(ReacherEnv::action(0.25, -0.5).expect("action construction must succeed"))
        .expect("environment step must succeed");
    assert_eq!(env_next.observation, control_next.observation);

    let replacement = ReacherParams {
        max_torque: 9.0,
        joint_damping: 0.1,
        ..*env.params()
    };
    let state_before = env.state();
    env.set_params(replacement)
        .expect("parameter update must succeed");
    control
        .set_params(replacement)
        .expect("parameter update must succeed");
    assert_eq!(env.params(), &replacement);
    assert_eq!(env.state(), state_before);
    let env_next = env
        .step(ReacherEnv::action(-0.5, 0.75).expect("action construction must succeed"))
        .expect("environment step must succeed");
    let control_next = control
        .step(ReacherEnv::action(-0.5, 0.75).expect("action construction must succeed"))
        .expect("environment step must succeed");
    assert_eq!(env_next.observation, control_next.observation);
}

#[test]
fn catalog_wrapped_reacher_rejects_live_target_radius_without_poisoning_state() {
    let catalog = NativeEnvCatalog::new().expect("environment construction must succeed");
    let make = || {
        catalog
            .make_continuous(
                NativeEnvConfig::new("rs/physics/reacher")
                    .with_seed(91)
                    .without_time_limit(),
            )
            .expect("catalog construction without a time limit must succeed")
    };
    let mut env = make();
    let mut control = make();
    let reset_options =
        || ResetOptions::new().with_initial_state(vec![0.1, -0.2, 0.0, 0.0, 0.2, 0.0]);
    env.reset_with(reset_options())
        .expect("configured reset must succeed");
    control
        .reset_with(reset_options())
        .expect("configured reset must succeed");

    let params_before = env.params_map();
    let invalid = BTreeMap::from([("goal_radius".to_owned(), InfoValue::F64(0.1))]);
    assert!(env.set_params_map(&invalid).is_err());
    assert_eq!(env.params_map(), params_before);

    let action = env
        .continuous_action_values(vec![0.75, -0.5])
        .expect("continuous action construction must succeed");
    let control_action = control
        .continuous_action_values(vec![0.75, -0.5])
        .expect("continuous action construction must succeed");
    let after_rejection = env.step(action).expect("environment step must succeed");
    let control_step = control
        .step(control_action)
        .expect("environment step must succeed");
    assert_eq!(after_rejection.observation, control_step.observation);
    assert_eq!(after_rejection.reward, control_step.reward);
}
