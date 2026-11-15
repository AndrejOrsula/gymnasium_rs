//! Integration tests for the Pusher physics environment.
#![cfg(feature = "rapier")]

use gymnasium_core::{
    Env, EnvParams, GymnasiumResult, IS_SUCCESS_KEY, InfoValue, ParameterizedEnv, ResetOptions,
    Space,
};
use gymnasium_envs::physics::{PusherConfig, PusherEnv, PusherParams, PusherState};

fn state(values: [f64; 10]) -> PusherState {
    PusherState::new(values)
}

fn action(x: f32, y: f32) -> GymnasiumResult<<PusherEnv as Env>::ActionTensorLike> {
    PusherEnv::action(x, y)
}

fn reversed_action(x: f32, y: f32) -> <PusherEnv as Env>::ActionTensorLike {
    let action = ndarray::arr1(&[y, x]).slice_move(ndarray::s![..;-1]);
    assert_eq!(action.as_slice_memory_order(), Some(&[y, x][..]));
    assert_eq!(action[[0]], x);
    action.into_dyn()
}

fn strided_action(x: f32, y: f32) -> <PusherEnv as Env>::ActionTensorLike {
    ndarray::arr1(&[x, 99.0, y])
        .slice_move(ndarray::s![..;2])
        .into_dyn()
}

fn close(left: f64, right: f64, tolerance: f64) {
    assert!(
        (left - right).abs() <= tolerance,
        "{left} differs from {right} by more than {tolerance}"
    );
}

fn assert_observation_is_finite_and_in_space(
    env: &PusherEnv,
    observation: &<PusherEnv as Env>::TensorLike,
) {
    let values = observation.as_slice().expect("observation is contiguous");
    assert_eq!(values.len(), 10);
    assert!(values.iter().all(|value| value.is_finite()), "{values:?}");
    assert!(env.observation_space().contains(observation), "{values:?}");
}

fn endpoint_params() -> Vec<(usize, PusherParams)> {
    (0..32)
        .map(|bits| {
            let endpoints = [
                (0.1, 20.0),
                (0.1, 20.0),
                (0.1, 100.0),
                (0.0, 20.0),
                (0.1, 1.5),
            ];
            let values = endpoints
                .into_iter()
                .enumerate()
                .map(
                    |(index, (low, high))| {
                        if bits & (1 << index) == 0 { low } else { high }
                    },
                )
                .collect::<Vec<_>>();
            (
                bits,
                PusherParams::from_values(&values).expect("valid parameter values"),
            )
        })
        .collect()
}

fn run_wall_scenario(
    bits: usize,
    params: PusherParams,
    label: &str,
    initial: PusherState,
    actions: &[(f32, f32)],
    max_steps: usize,
    failures: &mut Vec<String>,
) -> usize {
    const WALL_CENTER_LIMIT: f64 = 4.55;
    let config = || PusherConfig {
        params,
        seed: Some(0x5055_5348 + bits as u64),
        initial_state: Some(initial),
        ..PusherConfig::default()
    };
    let mut left = PusherEnv::new(config()).expect("environment construction succeeds");
    let mut right = PusherEnv::new(config()).expect("environment construction succeeds");
    let left_reset = left.reset().expect("environment reset succeeds");
    let right_reset = right.reset().expect("environment reset succeeds");
    assert_eq!(left_reset.observation, right_reset.observation);
    assert_observation_is_finite_and_in_space(&left, &left_reset.observation);

    let mut scenario_failed = false;
    let mut steps = 0;
    for step in 0..max_steps {
        let (x, y) = actions[step % actions.len()];
        let left_step = left
            .step(action(x, y).expect("valid action construction succeeds"))
            .expect("environment step succeeds");
        let right_step = right
            .step(action(x, y).expect("valid action construction succeeds"))
            .expect("environment step succeeds");
        assert_eq!(left_step.observation, right_step.observation);
        assert_eq!(left_step.reward, right_step.reward);
        assert_eq!(left_step.terminated, right_step.terminated);
        assert_eq!(left_step.truncated, right_step.truncated);
        assert_eq!(left.state(), right.state());
        assert_observation_is_finite_and_in_space(&left, &left_step.observation);
        assert!(left_step.reward.is_finite());

        let state = left.state().expect("environment state is available");
        for (name, value) in [
            ("pusher_x", state.pusher_x),
            ("pusher_y", state.pusher_y),
            ("puck_x", state.puck_x),
            ("puck_y", state.puck_y),
        ] {
            if value.abs() > WALL_CENTER_LIMIT && !scenario_failed {
                failures.push(format!(
                    "{label} endpoint vector {bits} step {step}: {name}={value}"
                ));
                scenario_failed = true;
            }
        }
        steps += 1;
        if left_step.terminated || left_step.truncated {
            break;
        }
    }
    steps
}

#[test]
fn puck_stays_at_rest_without_contact_and_moves_after_contact() {
    let mut separated = PusherEnv::new(
        PusherConfig::default()
            .with_initial_state(state([-1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 3.0, 2.0])),
    )
    .expect("environment construction succeeds");
    separated.reset().expect("environment reset succeeds");
    for _ in 0..20 {
        separated
            .step(action(0.0, 1.0).expect("valid action construction succeeds"))
            .expect("environment step succeeds");
    }
    let separated_state = separated.state().expect("environment state is available");
    close(separated_state.puck_x, 1.0, 1.0e-12);
    close(separated_state.puck_y, -1.0, 1.0e-12);
    close(separated_state.puck_vx, 0.0, 1.0e-12);
    close(separated_state.puck_vy, 0.0, 1.0e-12);

    // Initial clearance obeys the documented 0.72 m minimum center distance. The 0.02 m
    // gap beyond the two 0.35 m radii makes contact a consequence of force and solver motion.
    let mut contacting = PusherEnv::new(
        PusherConfig::default()
            .with_initial_state(state([-0.36, 0.0, 0.0, 0.0, 0.36, 0.0, 0.0, 0.0, 3.0, 2.0])),
    )
    .expect("environment construction succeeds");
    contacting.reset().expect("environment reset succeeds");
    let mut motion_transferred = false;
    for _ in 0..20 {
        contacting
            .step(action(1.0, 0.0).expect("valid action construction succeeds"))
            .expect("environment step succeeds");
        if contacting
            .state()
            .expect("environment state is available")
            .puck_vx
            > 0.01
        {
            motion_transferred = true;
            break;
        }
    }
    assert!(motion_transferred, "pusher did not transfer motion to puck");
}

#[test]
fn applied_force_is_limited_to_its_physics_substep_and_coasts_after_release() {
    let initial = state([-2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 2.0]);
    let params = PusherParams {
        damping: 0.0,
        ..PusherParams::default()
    };
    let mut env = PusherEnv::new(PusherConfig {
        params,
        initial_state: Some(initial),
        ..PusherConfig::default()
    })
    .expect("environment construction succeeds");
    env.reset().expect("environment reset succeeds");

    env.step(action(1.0, 0.0).expect("valid action construction succeeds"))
        .expect("environment step succeeds");
    let after_pulse = env.state().expect("environment state is available");
    close(
        after_pulse.pusher_vx,
        params.thrust / params.pusher_mass * 0.02,
        1.0e-12,
    );

    env.step(action(0.0, 0.0).expect("valid action construction succeeds"))
        .expect("environment step succeeds");
    let after_coast = env.state().expect("environment state is available");
    close(after_coast.pusher_vx, after_pulse.pusher_vx, 1.0e-12);
}

#[test]
fn same_parameter_write_preserves_contact_solver_trajectory() {
    let initial = state([-0.36, 0.0, 0.0, 0.0, 0.36, 0.0, 0.0, 0.0, 3.0, 2.0]);
    let mut untouched = PusherEnv::new(PusherConfig::default().with_initial_state(initial))
        .expect("environment construction succeeds");
    let mut written = PusherEnv::new(PusherConfig::default().with_initial_state(initial))
        .expect("environment construction succeeds");
    untouched.reset().expect("environment reset succeeds");
    written.reset().expect("environment reset succeeds");

    let action = action(1.0, 0.0).expect("valid action construction succeeds");
    let mut contact_observed = false;
    for _ in 0..20 {
        let left = untouched
            .step(action.clone())
            .expect("environment step succeeds");
        let right = written
            .step(action.clone())
            .expect("environment step succeeds");
        assert_eq!(left.observation, right.observation);
        if untouched
            .state()
            .expect("environment state is available")
            .puck_vx
            > 0.01
        {
            contact_observed = true;
            break;
        }
    }
    assert!(contact_observed, "pusher did not transfer motion to puck");

    written
        .set_params(*written.params())
        .expect("parameter update succeeds");
    let before_invalid_write = written.state();
    assert!(
        written
            .set_params(PusherParams {
                pusher_mass: f64::NAN,
                ..*written.params()
            })
            .is_err()
    );
    assert_eq!(written.state(), before_invalid_write);
    let expected = untouched
        .step(action.clone())
        .expect("environment step succeeds");
    let actual = written.step(action).expect("environment step succeeds");
    assert_eq!(actual.observation, expected.observation);
    assert_eq!(actual.reward, expected.reward);
    assert_eq!(written.state(), untouched.state());
}

#[test]
fn live_mass_and_damping_writes_apply_without_resetting_state() {
    let initial = state([-1.0, 0.0, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0, 2.0]);
    let mut changed = PusherEnv::new(PusherConfig::default().with_initial_state(initial))
        .expect("environment construction succeeds");
    let mut baseline = PusherEnv::new(PusherConfig::default().with_initial_state(initial))
        .expect("environment construction succeeds");
    changed.reset().expect("environment reset succeeds");
    baseline.reset().expect("environment reset succeeds");

    let new_params = PusherParams {
        pusher_mass: 2.0,
        puck_mass: 3.0,
        damping: 1.6,
        ..PusherParams::default()
    };
    let before = changed.state();
    changed
        .set_params(new_params)
        .expect("parameter update succeeds");
    assert_eq!(changed.state(), before);
    assert_eq!(*changed.params(), new_params);

    changed
        .step(action(1.0, 0.0).expect("valid action construction succeeds"))
        .expect("environment step succeeds");
    baseline
        .step(action(1.0, 0.0).expect("valid action construction succeeds"))
        .expect("environment step succeeds");
    assert_ne!(changed.state(), baseline.state());
}

#[test]
fn arena_walls_contain_bodies_without_large_single_step_jumps() {
    const ARENA_HALF: f64 = 5.0;
    const WALL_HALF_THICKNESS: f64 = 0.12;
    const BODY_RADIUS: f64 = 0.35;
    const WALL_WIDTH: f64 = 2.0 * WALL_HALF_THICKNESS;
    // Allow 2 cm of solver contact penetration beyond the geometric center limit.
    const WALL_PENETRATION_TOLERANCE: f64 = 0.02;
    let params = PusherParams {
        pusher_mass: 20.0,
        ..PusherParams::default()
    };
    let mut env = PusherEnv::new(PusherConfig {
        params,
        initial_state: Some(state([3.9, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 2.0])),
        ..PusherConfig::default()
    })
    .expect("environment construction succeeds");
    let mut previous = env.reset().expect("environment reset succeeds").observation;
    let mut reached_right_wall = false;
    for _ in 0..300 {
        let current = env
            .step(action(1.0, 0.0).expect("valid action construction succeeds"))
            .expect("environment step succeeds")
            .observation;
        assert_observation_is_finite_and_in_space(&env, &current);
        let before = previous.as_slice().expect("observation is contiguous");
        let after = current.as_slice().expect("observation is contiguous");
        for position_index in [0, 1, 4, 5] {
            let geometric_center_limit = ARENA_HALF - WALL_HALF_THICKNESS - BODY_RADIUS;
            assert!(
                f64::from(after[position_index]).abs()
                    <= geometric_center_limit + WALL_PENETRATION_TOLERANCE,
                "position index {position_index}: {}",
                after[position_index]
            );
            // Positional contact correction can move farther than force integration predicts.
            // A body's center cannot cross the full 0.24 m wall thickness in one env step
            // without tunneling through the collider.
            let observed_displacement =
                f64::from(after[position_index] - before[position_index]).abs();
            assert!(
                observed_displacement < WALL_WIDTH,
                "position index {position_index} moved {observed_displacement} m, enough to cross the {WALL_WIDTH} m wall"
            );
        }
        reached_right_wall |= after[0] > 4.45;
        previous = current;
    }
    assert!(reached_right_wall, "pusher never reached the right wall");
}

#[test]
fn accepted_mass_and_thrust_corners_keep_bodies_inside_wall_faces() {
    const WALL_CENTER_LIMIT: f64 = 5.0 - 0.12 - 0.35 + 0.02;
    let corners = [
        (
            PusherParams {
                pusher_mass: 20.0,
                puck_mass: 0.1,
                thrust: 100.0,
                damping: 0.0,
                success_radius: 0.1,
            },
            54,
        ),
        (
            PusherParams {
                pusher_mass: 0.1,
                puck_mass: 0.1,
                thrust: 100.0,
                damping: 0.0,
                success_radius: 0.1,
            },
            21,
        ),
    ];
    let initial = state([-4.5, -4.5, -2.0, -2.0, -3.35, -3.35, -2.0, -2.0, 4.5, 4.5]);
    let actions = [
        (1.0, 1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (-1.0, -1.0),
        (0.0, 0.0),
    ];
    for (params, steps) in corners {
        let mut env = PusherEnv::new(PusherConfig {
            params,
            initial_state: Some(initial),
            ..PusherConfig::default()
        })
        .expect("environment construction succeeds");
        env.reset().expect("environment reset succeeds");
        for step in 0..steps {
            let (x, y) = actions[step % actions.len()];
            env.step(action(x, y).expect("valid action construction succeeds"))
                .expect("environment step succeeds");
            let current = env.state().expect("environment state is available");
            for (name, position) in [
                ("pusher_x", current.pusher_x),
                ("pusher_y", current.pusher_y),
                ("puck_x", current.puck_x),
                ("puck_y", current.puck_y),
            ] {
                assert!(
                    position.abs() <= WALL_CENTER_LIMIT,
                    "params {params:?} step {step}: {name} penetrated wall face to {position}"
                );
            }
        }
    }
}

#[test]
fn parameter_endpoint_wall_sweep_stays_within_physical_wall_center_bound() {
    let collision_drive = [(1.0, 0.0), (1.0, 0.2), (1.0, -0.2), (1.0, 0.0)];
    let corner_impacts = [
        (1.0, 1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (-1.0, -1.0),
        (0.0, 0.0),
    ];
    let x_wall_drive = [(1.0, 0.0)];
    let y_wall_drive = [(0.0, 1.0)];
    let mut failures = Vec::new();
    let mut case_count = 0;
    let mut decision_count = 0;

    for (bits, params) in endpoint_params() {
        let collision = state([-3.0, 0.0, 1.5, 0.0, -2.2, 0.0, 0.0, 0.0, 4.5, 0.0]);
        decision_count += run_wall_scenario(
            bits,
            params,
            "collision_drive",
            collision,
            &collision_drive,
            300,
            &mut failures,
        );
        case_count += 1;

        let corner = state([-4.5, -4.5, -2.0, -2.0, -3.35, -3.35, -2.0, -2.0, 4.5, 4.5]);
        decision_count += run_wall_scenario(
            bits,
            params,
            "corner_impact",
            corner,
            &corner_impacts,
            60,
            &mut failures,
        );
        case_count += 1;

        let x_wall = state([4.5, 0.0, 2.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 2.0]);
        decision_count += run_wall_scenario(
            bits,
            params,
            "x_wall_drive",
            x_wall,
            &x_wall_drive,
            30,
            &mut failures,
        );
        case_count += 1;

        let y_wall = state([0.0, 4.5, 0.0, 2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 2.0]);
        decision_count += run_wall_scenario(
            bits,
            params,
            "y_wall_drive",
            y_wall,
            &y_wall_drive,
            30,
            &mut failures,
        );
        case_count += 1;
    }

    assert_eq!(case_count, 128, "32 endpoint vectors x four scenarios");
    assert!(decision_count <= case_count * 300);
    assert!(
        failures.is_empty(),
        "{} scenarios exceeded the physical 4.55 wall-center bound: {failures:?}",
        failures.len()
    );
}

#[test]
fn entering_goal_terminates_reports_success_and_uses_goal_distance_reward() {
    let mut env = PusherEnv::new(
        PusherConfig::default()
            .with_initial_state(state([-2.0, 2.0, 0.0, 0.0, 0.46, 0.0, -2.0, 0.0, 0.0, 0.0])),
    )
    .expect("environment construction succeeds");
    env.reset().expect("environment reset succeeds");
    let output = env
        .step(action(0.0, 0.0).expect("valid action construction succeeds"))
        .expect("environment step succeeds");
    let after = env.state().expect("environment state is available");
    let goal_distance = (after.puck_x - after.target_x).hypot(after.puck_y - after.target_y);
    let approach_distance = (after.pusher_x - after.puck_x).hypot(after.pusher_y - after.puck_y);
    assert!(goal_distance <= PusherParams::default().success_radius);
    assert!(output.terminated);
    assert!(!output.truncated);
    assert_eq!(
        output.info.get(IS_SUCCESS_KEY),
        Some(&InfoValue::Bool(true))
    );
    close(
        f64::from(output.reward),
        -goal_distance - 0.08 * approach_distance + 5.0,
        2.0e-6,
    );
}

#[test]
fn actions_clip_at_normalized_bounds_and_seeded_rollouts_replay() {
    let initial = state([-1.0, -0.5, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 3.0, 2.0]);
    let mut clipped = PusherEnv::new(PusherConfig::default().with_initial_state(initial))
        .expect("environment construction succeeds");
    let mut boundary = PusherEnv::new(PusherConfig::default().with_initial_state(initial))
        .expect("environment construction succeeds");
    clipped.reset().expect("environment reset succeeds");
    boundary.reset().expect("environment reset succeeds");
    for (outside, at_boundary) in [((2.0, -3.0), (1.0, -1.0)); 5] {
        let left = clipped
            .step(action(outside.0, outside.1).expect("valid action construction succeeds"))
            .expect("environment step succeeds");
        let right = boundary
            .step(action(at_boundary.0, at_boundary.1).expect("valid action construction succeeds"))
            .expect("environment step succeeds");
        assert_eq!(left.observation, right.observation);
        assert_eq!(left.reward, right.reward);
        assert_eq!(left.terminated, right.terminated);
    }

    let actions = [(0.4, 0.1), (0.0, -0.8), (1.0, 0.0), (-0.3, 0.6)];
    let mut left = PusherEnv::new(PusherConfig::default().with_seed(0x5055_5348))
        .expect("environment construction succeeds");
    let mut right = PusherEnv::new(PusherConfig::default().with_seed(0x5055_5348))
        .expect("environment construction succeeds");
    assert_eq!(
        left.reset()
            .expect("environment reset succeeds")
            .observation,
        right
            .reset()
            .expect("environment reset succeeds")
            .observation
    );
    for (x, y) in actions.into_iter().cycle().take(200) {
        let left_step = left
            .step(action(x, y).expect("valid action construction succeeds"))
            .expect("environment step succeeds");
        let right_step = right
            .step(action(x, y).expect("valid action construction succeeds"))
            .expect("environment step succeeds");
        assert_eq!(left_step.observation, right_step.observation);
        assert_eq!(left_step.reward, right_step.reward);
        assert_eq!(left_step.terminated, right_step.terminated);
        assert_eq!(left.state(), right.state());
    }
}

#[test]
fn reset_with_preserves_configured_pin_until_a_request_overrides_it() {
    let pinned = state([-1.0, -0.5, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 3.0, 2.0]);
    let requested = state([-1.5, 0.5, 0.0, 0.0, 0.5, -0.5, 0.0, 0.0, 3.0, -2.0]);
    let mut env = PusherEnv::new(PusherConfig::default().with_initial_state(pinned))
        .expect("environment construction succeeds");

    env.reset().expect("environment reset succeeds");
    assert_eq!(env.state(), Some(pinned));
    env.reset_with(ResetOptions::new())
        .expect("environment reset with options succeeds");
    assert_eq!(env.state(), Some(pinned));
    env.reset_with(ResetOptions::new().with_seed(17))
        .expect("environment reset with options succeeds");
    assert_eq!(env.state(), Some(pinned));
    env.reset_with(ResetOptions::new().with_initial_state(vec![
        requested.pusher_x,
        requested.pusher_y,
        requested.pusher_vx,
        requested.pusher_vy,
        requested.puck_x,
        requested.puck_y,
        requested.puck_vx,
        requested.puck_vy,
        requested.target_x,
        requested.target_y,
    ]))
    .expect("environment reset with options succeeds");
    assert_eq!(env.state(), Some(requested));
    env.reset().expect("environment reset succeeds");
    assert_eq!(env.state(), Some(pinned));
}

#[test]
fn reversed_contiguous_actions_keep_logical_axis_order_and_clip_cost() {
    let initial = state([-1.0, -0.5, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 3.0, 2.0]);
    let mut reversed = PusherEnv::new(PusherConfig::default().with_initial_state(initial))
        .expect("environment construction succeeds");
    let mut standard = PusherEnv::new(PusherConfig::default().with_initial_state(initial))
        .expect("environment construction succeeds");
    reversed.reset().expect("environment reset succeeds");
    standard.reset().expect("environment reset succeeds");

    let reversed_step = reversed
        .step(reversed_action(2.0, -3.0))
        .expect("environment step succeeds");
    let standard_step = standard
        .step(action(1.0, -1.0).expect("valid action construction succeeds"))
        .expect("environment step succeeds");
    assert_eq!(reversed_step.observation, standard_step.observation);
    assert_eq!(reversed_step.reward, standard_step.reward);
    assert!(reversed_step.reward.is_finite());
    assert_eq!(reversed_step.terminated, standard_step.terminated);
}

#[test]
fn noncontiguous_actions_are_rejected_without_changing_state() {
    let initial = state([-1.0, -0.5, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 3.0, 2.0]);
    let mut env = PusherEnv::new(PusherConfig::default().with_initial_state(initial))
        .expect("environment construction succeeds");
    env.reset().expect("environment reset succeeds");
    let before = env.state();
    let action = strided_action(0.2, -0.3);
    assert!(action.as_slice_memory_order().is_none());
    assert!(env.step(action).is_err());
    assert_eq!(env.state(), before);
}

#[test]
fn invalid_actions_and_resets_preserve_state_and_future_random_reset() {
    let mut tested = PusherEnv::new(PusherConfig::default().with_seed(0x494e_5641))
        .expect("environment construction succeeds");
    let mut control = PusherEnv::new(PusherConfig::default().with_seed(0x494e_5641))
        .expect("environment construction succeeds");
    assert_eq!(
        tested
            .reset()
            .expect("environment reset succeeds")
            .observation,
        control
            .reset()
            .expect("environment reset succeeds")
            .observation
    );
    let before = tested.state();
    assert!(
        tested
            .step(action(f32::NAN, 0.0).expect("valid action construction succeeds"))
            .is_err()
    );
    assert_eq!(tested.state(), before);
    assert!(
        tested
            .step(action(f32::INFINITY, 0.0).expect("valid action construction succeeds"))
            .is_err()
    );
    assert_eq!(tested.state(), before);

    let invalid_initial_state = [0.0; 10];
    assert!(
        tested
            .reset_with(ResetOptions::new().with_initial_state(invalid_initial_state.to_vec()))
            .is_err()
    );
    assert_eq!(tested.state(), before);

    let tested_next = tested.reset().expect("environment reset succeeds");
    let control_next = control.reset().expect("environment reset succeeds");
    assert_eq!(tested_next.observation, control_next.observation);
}

#[test]
fn long_valid_rollout_keeps_f32_box_observations_finite() {
    let mut env = PusherEnv::new(PusherConfig::default().with_seed(0xb0_0ded))
        .expect("environment construction succeeds");
    let mut observation = env.reset().expect("environment reset succeeds").observation;
    assert_observation_is_finite_and_in_space(&env, &observation);
    for index in 0..1_000 {
        let x = if index % 80 < 40 { 0.7 } else { -0.7 };
        let y = if index % 120 < 60 { -0.3 } else { 0.3 };
        let output = env
            .step(action(x, y).expect("valid action construction succeeds"))
            .expect("environment step succeeds");
        observation = output.observation;
        assert_observation_is_finite_and_in_space(&env, &observation);
        assert!(output.reward.is_finite());
    }
}
