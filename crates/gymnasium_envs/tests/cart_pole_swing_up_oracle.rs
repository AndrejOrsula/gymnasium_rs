#![cfg(feature = "ndarray")]

//! Independent mechanics and reward checks for native CartPoleSwingUp.

use std::f64::consts::PI;

use gymnasium_core::{
    Env, EnvParams, GymnasiumError, ParameterizedEnv, Primitive, RenderFrame, RenderMode,
    ResetOptions, Scene, Space,
};
use gymnasium_envs::{
    CartPoleSwingUpConfig, CartPoleSwingUpEnv, CartPoleSwingUpParams, CartPoleSwingUpState,
    ContinuousAction,
};
use ndarray::{ArrayD, IxDyn};
use std::path::PathBuf;

fn config(state: CartPoleSwingUpState) -> CartPoleSwingUpConfig {
    CartPoleSwingUpConfig::default().with_initial_state(state)
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, tol={tolerance:.3e}"
    );
}

// Solve the two rigid-body equations as a 2x2 mass matrix. This is deliberately
// independent of the environment's scalar acceleration rearrangement.
fn acceleration(
    params: &CartPoleSwingUpParams,
    state: CartPoleSwingUpState,
    force: f64,
) -> (f64, f64) {
    let m = params.mass_pole;
    let l = params.length;
    let ml = m * l;
    let inertia = 4.0 * m * l * l / 3.0;
    let sin = state.theta.sin();
    let cos = state.theta.cos();
    let cart_rhs = force + ml * sin * state.theta_dot.powi(2);
    let pole_rhs = m * params.gravity * l * sin;
    let cart_mass = params.mass_cart + m;
    let coupling = ml * cos;
    let determinant = cart_mass * inertia - coupling * coupling;
    let x_ddot = (inertia * cart_rhs - coupling * pole_rhs) / determinant;
    let theta_ddot = (cart_mass * pole_rhs - coupling * cart_rhs) / determinant;
    (x_ddot, theta_ddot)
}

#[derive(Clone, Copy)]
struct Derivative([f64; 4]);

fn derivative(params: &CartPoleSwingUpParams, state: [f64; 4], force: f64) -> Derivative {
    let physical = CartPoleSwingUpState::new(state[0], state[1], state[2], state[3]);
    let (x_ddot, theta_ddot) = acceleration(params, physical, force);
    Derivative([state[1], x_ddot, state[3], theta_ddot])
}

fn refined_rk4(
    params: &CartPoleSwingUpParams,
    initial: CartPoleSwingUpState,
    force: f64,
    steps: usize,
) -> [f64; 4] {
    let h = params.dt / steps as f64;
    let mut value = [initial.x, initial.x_dot, initial.theta, initial.theta_dot];
    for _ in 0..steps {
        let k1 = derivative(params, value, force).0;
        let shifted = |base: [f64; 4], slope: [f64; 4], scale: f64| {
            std::array::from_fn(|i| base[i] + scale * slope[i])
        };
        let k2 = derivative(params, shifted(value, k1, h / 2.0), force).0;
        let k3 = derivative(params, shifted(value, k2, h / 2.0), force).0;
        let k4 = derivative(params, shifted(value, k3, h), force).0;
        for i in 0..4 {
            value[i] += h * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
        }
    }
    value
}

#[test]
fn dynamics_match_independently_solved_equations_under_step_refinement() {
    let params = CartPoleSwingUpParams::default();
    let start = CartPoleSwingUpState::new(0.2, -0.4, 0.7, 1.2);
    let control = 0.35_f32;
    let mut env = CartPoleSwingUpEnv::new(config(start))
        .expect("construct the configured CartPoleSwingUp fixture");
    env.reset().expect("reset the CartPoleSwingUp fixture");
    env.step(CartPoleSwingUpEnv::action(control).expect("encode the CartPoleSwingUp control"))
        .expect("execute the CartPoleSwingUp test transition");

    // The implementation integrates with four RK4 substeps. A 1024-substep
    // independent mass-matrix solution is the converged reference for dt=0.02.
    let expected = refined_rk4(&params, start, f64::from(control) * params.force_mag, 1024);
    let actual = env.state().expect("read the CartPoleSwingUp state");
    for (label, actual, expected) in [
        ("x", actual.x, expected[0]),
        ("x_dot", actual.x_dot, expected[1]),
        ("theta", actual.theta, expected[2]),
        ("theta_dot", actual.theta_dot, expected[3]),
    ] {
        assert_close(actual, expected, 2.0e-8, label);
    }
    let coarse = refined_rk4(&params, start, f64::from(control) * params.force_mag, 32);
    let finer = refined_rk4(&params, start, f64::from(control) * params.force_mag, 64);
    let fine_error: f64 = finer.iter().zip(expected).map(|(a, b)| (a - b).abs()).sum();
    let coarse_error: f64 = coarse
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(fine_error < coarse_error, "RK4 refinement must converge");
}

#[test]
fn hanging_rest_is_stationary_under_zero_action() {
    let start = CartPoleSwingUpState::new(0.0, 0.0, PI, 0.0);
    let mut env = CartPoleSwingUpEnv::new(config(start))
        .expect("construct the configured CartPoleSwingUp fixture");
    env.reset().expect("reset the CartPoleSwingUp fixture");
    for _ in 0..20 {
        env.step(CartPoleSwingUpEnv::action(0.0).expect("encode the zero CartPoleSwingUp force"))
            .expect("execute the CartPoleSwingUp test transition");
    }
    let state = env.state().expect("read the CartPoleSwingUp state");
    assert_close(state.x, 0.0, 1.0e-12, "hanging x");
    assert_close(state.x_dot, 0.0, 1.0e-12, "hanging x_dot");
    assert_close(state.theta.abs(), PI, 1.0e-12, "hanging angle");
    assert_close(state.theta_dot, 0.0, 1.0e-12, "hanging theta_dot");
}

#[test]
fn mirrored_state_and_action_produce_mirrored_transition_and_equal_reward() {
    let left = CartPoleSwingUpState::new(0.3, -0.4, 0.7, -1.2);
    let right = CartPoleSwingUpState::new(-left.x, -left.x_dot, -left.theta, -left.theta_dot);
    let mut a =
        CartPoleSwingUpEnv::new(config(left)).expect("construct the CartPoleSwingUp test fixture");
    let mut b =
        CartPoleSwingUpEnv::new(config(right)).expect("construct the CartPoleSwingUp test fixture");
    a.reset().expect("reset the left CartPoleSwingUp fixture");
    b.reset().expect("reset the right CartPoleSwingUp fixture");
    let force = 0.45;
    let sa = a
        .step(CartPoleSwingUpEnv::action(force).expect("encode the CartPoleSwingUp force"))
        .expect("execute the CartPoleSwingUp test transition");
    let sb = b
        .step(
            CartPoleSwingUpEnv::action(-force).expect("encode the opposite CartPoleSwingUp force"),
        )
        .expect("execute the CartPoleSwingUp test transition");
    let aa = a.state().expect("read the left CartPoleSwingUp state");
    let bb = b.state().expect("read the right CartPoleSwingUp state");
    for (x, y, label) in [
        (aa.x, -bb.x, "x"),
        (aa.x_dot, -bb.x_dot, "x_dot"),
        (aa.theta, -bb.theta, "theta"),
        (aa.theta_dot, -bb.theta_dot, "theta_dot"),
    ] {
        assert_close(x, y, 2.0e-12, label);
    }
    assert_eq!(sa.reward, sb.reward);
    assert_eq!(sa.terminated, sb.terminated);
}

#[test]
fn angle_observation_is_periodic_at_the_canonical_boundary() {
    let mut negative =
        CartPoleSwingUpEnv::new(config(CartPoleSwingUpState::new(0.0, 0.0, -PI, 0.2)))
            .expect("construct the CartPoleSwingUp test fixture");
    let mut positive =
        CartPoleSwingUpEnv::new(config(CartPoleSwingUpState::new(0.0, 0.0, PI, 0.2)))
            .expect("construct the CartPoleSwingUp test fixture");
    let a = negative.reset().expect("reset the negative-angle fixture");
    let b = positive.reset().expect("reset the positive-angle fixture");
    assert_eq!(a.observation.shape(), &[5]);
    assert_eq!(b.observation.shape(), &[5]);
    for (a, b) in a.observation.iter().zip(b.observation.iter()) {
        assert_close(f64::from(*a), f64::from(*b), 1.0e-6, "periodic observation");
    }
}

#[test]
fn reward_uses_pre_step_state_and_effort_and_track_exit_terminates() {
    let params = CartPoleSwingUpParams::default();
    let start = CartPoleSwingUpState::new(0.6, -0.7, 0.8, 1.1);
    let control = 0.4_f32;
    let mut env = CartPoleSwingUpEnv::new(config(start))
        .expect("construct the configured CartPoleSwingUp fixture");
    env.reset().expect("reset the CartPoleSwingUp fixture");
    let result = env
        .step(CartPoleSwingUpEnv::action(control).expect("encode the CartPoleSwingUp control"))
        .expect("execute the CartPoleSwingUp test transition");
    let u = f64::from(control);
    let expected_reward = (start.theta.cos()
        - 0.1 * (start.x / params.x_threshold).powi(2)
        - 0.01 * start.x_dot.powi(2)
        - 0.001 * start.theta_dot.powi(2)
        - 0.001 * u.powi(2)) as f32;
    assert_eq!(result.reward, expected_reward);
    assert!(!result.terminated);
    assert!(!result.truncated);

    let edge = CartPoleSwingUpState::new(2.39, 10.0, 0.0, 0.0);
    let mut env = CartPoleSwingUpEnv::new(config(edge))
        .expect("construct the terminal CartPoleSwingUp fixture");
    env.reset().expect("reset the CartPoleSwingUp fixture");
    let terminal = env
        .step(CartPoleSwingUpEnv::action(1.0).expect("encode the terminal CartPoleSwingUp force"))
        .expect("execute the CartPoleSwingUp test transition");
    assert!(
        terminal.terminated,
        "crossing the track threshold terminates"
    );
    assert!(!terminal.truncated);
    assert!(env.observation_space().contains(&terminal.observation));
}

#[test]
fn every_declared_parameter_endpoint_rolls_out_with_finite_in_space_observations() {
    let schema = CartPoleSwingUpParams::schema();
    let defaults = CartPoleSwingUpParams::default().to_values();
    for (index, field) in schema.fields().iter().enumerate() {
        for value in [field.domain.0, field.domain.1] {
            let mut values = defaults.clone();
            values[index] = value;
            let params =
                CartPoleSwingUpParams::from_values_checked(&values).unwrap_or_else(|error| {
                    panic!(
                        "declared endpoint {}={value} must be a valid parameter set: {error}",
                        field.name
                    )
                });
            assert!(params.to_values().iter().all(|v| v.is_finite()));
            let start = CartPoleSwingUpState::new(0.0, 0.0, PI, 0.0);
            let mut env = CartPoleSwingUpEnv::new(config(start).with_params(params))
                .unwrap_or_else(|error| panic!("construct at {}={value}: {error}", field.name));
            let reset = env.reset().expect("reset the CartPoleSwingUp fixture");
            assert!(env.observation_space().contains(&reset.observation));
            for action in [-1.0, 0.25, 1.0] {
                let step = env
                    .step(
                        CartPoleSwingUpEnv::action(action)
                            .expect("encode the CartPoleSwingUp test action"),
                    )
                    .expect("execute the CartPoleSwingUp test transition");
                assert!(step.observation.iter().all(|v| v.is_finite()));
                assert!(env.observation_space().contains(&step.observation));
                if step.terminated {
                    break;
                }
            }
        }
    }
}

#[test]
fn invalid_actions_and_reset_candidates_are_atomic() {
    let config = config(CartPoleSwingUpState::new(0.1, 0.2, 0.6, -0.3)).with_seed(19);
    let mut tested = CartPoleSwingUpEnv::new(config.clone())
        .expect("construct the tested CartPoleSwingUp environment");
    let mut control = CartPoleSwingUpEnv::new(config)
        .expect("construct the configured CartPoleSwingUp environment");
    tested
        .reset()
        .expect("reset the CartPoleSwingUp test fixture");
    control
        .reset()
        .expect("reset the CartPoleSwingUp test fixture");
    let before_state = tested.state();
    let before_params = *tested.params();

    for action in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let malformed: ContinuousAction =
            CartPoleSwingUpEnv::action(action).expect("encode the CartPoleSwingUp test action");
        assert!(matches!(
            tested.step(malformed),
            Err(GymnasiumError::ValueError(_))
        ));
        assert_eq!(tested.state(), before_state);
    }
    for action in [
        ArrayD::from_shape_vec(IxDyn(&[]), vec![0.0])
            .expect("construct the malformed action tensor fixture"),
        ArrayD::from_shape_vec(IxDyn(&[2]), vec![0.0, 0.0])
            .expect("construct the malformed action tensor fixture"),
    ] {
        assert!(tested.step(action).is_err());
        assert_eq!(tested.state(), before_state);
    }

    for bad in [
        vec![0.0, 0.0, 4.0, 0.0],
        vec![0.0, f64::NAN, 0.0, 0.0],
        vec![0.0, 0.0, 0.0],
    ] {
        assert!(
            tested
                .reset_with(ResetOptions::new().with_initial_state(bad))
                .is_err()
        );
        assert_eq!(tested.state(), before_state);
        assert_eq!(*tested.params(), before_params);
    }

    let actual = tested
        .step(CartPoleSwingUpEnv::action(0.2).expect("encode the CartPoleSwingUp test action"))
        .expect("execute the CartPoleSwingUp test transition");
    let expected = control
        .step(CartPoleSwingUpEnv::action(0.2).expect("encode the CartPoleSwingUp test action"))
        .expect("execute the CartPoleSwingUp test transition");
    assert_eq!(actual.observation, expected.observation);
    assert_eq!(actual.reward, expected.reward);
    assert_eq!(actual.terminated, expected.terminated);
    assert_eq!(actual.truncated, expected.truncated);
    assert_eq!(tested.state(), control.state());
}

#[test]
fn reset_and_rollout_observations_match_the_five_component_space() {
    let mut env = CartPoleSwingUpEnv::new(CartPoleSwingUpConfig::default().with_seed(7))
        .expect("construct the CartPoleSwingUp test fixture");
    let reset = env.reset().expect("reset the CartPoleSwingUp fixture");
    assert_eq!(reset.observation.shape(), &[5]);
    assert!(env.observation_space().contains(&reset.observation));
    for (index, action) in [0.0, 0.2, -0.4, 1.0, 0.0].into_iter().enumerate() {
        let step = env
            .step(
                CartPoleSwingUpEnv::action(action).expect("encode the CartPoleSwingUp test action"),
            )
            .expect("execute the CartPoleSwingUp test transition");
        assert_eq!(step.observation.shape(), &[5]);
        assert!(
            env.observation_space().contains(&step.observation),
            "step {index}"
        );
        assert!(step.observation.iter().all(|v| v.is_finite()));
        assert!(step.reward.is_finite());
    }
}

#[test]
fn edge_scene_keeps_cart_and_horizontal_pole_inside_cpu_raster_and_replays_exactly() {
    let params = CartPoleSwingUpParams {
        length: 1.0,
        ..CartPoleSwingUpParams::default()
    };

    for x in [-params.x_threshold, params.x_threshold] {
        let state = CartPoleSwingUpState::new(x, 0.0, std::f64::consts::FRAC_PI_2, 0.0);
        let mut config = config(state).with_params(params);
        config.render_mode = RenderMode::Scene;
        let mut env = CartPoleSwingUpEnv::new(config)
            .expect("construct the configured CartPoleSwingUp environment");
        let reset = env.reset().expect("reset the CartPoleSwingUp fixture");
        let rendered = env
            .render()
            .expect("render the scene-mode CartPoleSwingUp environment");
        let scene = rendered.as_scene().expect("scene render mode");
        let replayed = gymnasium_envs::scene_from_obs_with_params(
            "rs/classic_control/cart_pole_swing_up",
            reset
                .observation
                .as_slice()
                .expect("read the contiguous CartPoleSwingUp observation row"),
            &params.to_values(),
        )
        .expect("valid trig replay");
        assert_eq!(scene, &replayed, "render and replay scene at x={x}");

        let frame = scene
            .rasterize(600, 400, [0, 0, 0])
            .expect("rasterize the CartPoleSwingUp scene");
        let RenderFrame::RgbArray {
            data,
            width,
            height,
        } = frame
        else {
            panic!("CPU scene capture must produce RGB");
        };
        if let Some(directory) = std::env::var_os("SWINGUP_CAPTURE_DIR") {
            let directory = PathBuf::from(directory);
            std::fs::create_dir_all(&directory)
                .expect("create the requested CartPoleSwingUp capture directory");
            let side = if x.is_sign_negative() {
                "left"
            } else {
                "right"
            };
            let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
            ppm.extend_from_slice(&data);
            std::fs::write(directory.join(format!("swingup-edge-{side}.ppm")), ppm)
                .expect("write the requested CartPoleSwingUp scene capture");
        }
        let pixels = data.as_chunks::<3>().0.iter().collect::<Vec<_>>();
        let bounds_for = |color: [u8; 4]| {
            let positions = pixels
                .iter()
                .enumerate()
                .filter_map(|(index, pixel)| (pixel[..] == color[..3]).then_some(index))
                .collect::<Vec<_>>();
            assert!(!positions.is_empty(), "visible color {color:?} at x={x}");
            let min_x = positions
                .iter()
                .map(|index| index % width)
                .min()
                .expect("find the minimum pixel coordinate of a visible scene component");
            let max_x = positions
                .iter()
                .map(|index| index % width)
                .max()
                .expect("find the maximum pixel coordinate of a visible scene component");
            let min_y = positions
                .iter()
                .map(|index| index / width)
                .min()
                .expect("find the minimum pixel coordinate of a visible scene component");
            let max_y = positions
                .iter()
                .map(|index| index / width)
                .max()
                .expect("find the maximum pixel coordinate of a visible scene component");
            (min_x, max_x, min_y, max_y)
        };
        let cart = bounds_for([70, 130, 220, 255]);
        let pole = bounds_for([230, 140, 40, 255]);
        for (label, bounds) in [("cart", cart), ("pole", pole)] {
            assert!(
                bounds.0 > 0 && bounds.1 + 1 < width,
                "{label} clipped: {bounds:?}"
            );
            assert!(
                bounds.2 > 0 && bounds.3 + 1 < height,
                "{label} clipped: {bounds:?}"
            );
        }
        assert!(scene.primitives.iter().any(|primitive| matches!(
            primitive,
            Primitive::Line {
                color: [230, 140, 40, 255],
                ..
            }
        )));
    }
}

#[test]
fn scene_camera_contains_first_terminal_and_accepted_position_endpoints() {
    fn assert_visible(scene: &Scene, capture_name: &str, width: usize, height: usize) {
        let RenderFrame::RgbArray {
            data,
            width: frame_width,
            height: frame_height,
        } = scene
            .rasterize(width, height, [0, 0, 0])
            .expect("rasterize the CartPoleSwingUp scene")
        else {
            panic!("CPU scene capture must produce RGB");
        };
        if let Some(directory) = std::env::var_os("SWINGUP_CAPTURE_DIR") {
            let directory = PathBuf::from(directory);
            std::fs::create_dir_all(&directory)
                .expect("create the requested CartPoleSwingUp capture directory");
            let mut ppm = format!("P6\n{frame_width} {frame_height}\n255\n").into_bytes();
            ppm.extend_from_slice(&data);
            std::fs::write(directory.join(capture_name), ppm)
                .expect("write the requested CartPoleSwingUp scene capture");
        }
        let pixels = data.as_chunks::<3>().0.iter().collect::<Vec<_>>();
        for (label, color) in [
            ("cart", [70, 130, 220]),
            ("pole", [230, 140, 40]),
            ("track", [120, 120, 120]),
        ] {
            let positions = pixels
                .iter()
                .enumerate()
                .filter_map(|(index, pixel)| (pixel[..] == color[..]).then_some(index))
                .collect::<Vec<_>>();
            assert!(!positions.is_empty(), "visible {label} in {capture_name}");
            let min_x = positions
                .iter()
                .map(|index| index % frame_width)
                .min()
                .expect("find the minimum pixel coordinate of a visible scene component");
            let max_x = positions
                .iter()
                .map(|index| index % frame_width)
                .max()
                .expect("find the maximum pixel coordinate of a visible scene component");
            let min_y = positions
                .iter()
                .map(|index| index / frame_width)
                .min()
                .expect("find the minimum pixel coordinate of a visible scene component");
            let max_y = positions
                .iter()
                .map(|index| index / frame_width)
                .max()
                .expect("find the maximum pixel coordinate of a visible scene component");
            assert!(
                min_x > 0 && max_x + 1 < frame_width && min_y > 0 && max_y + 1 < frame_height,
                "{label} stroke or body clipped in {capture_name}: bounds=({min_x}, {max_x}, {min_y}, {max_y}), frame=({frame_width}, {frame_height})"
            );
        }
    }

    let default = CartPoleSwingUpParams::default();
    let start = CartPoleSwingUpState::new(2.4, 10.0, std::f64::consts::FRAC_PI_2, 0.0);
    let mut env = CartPoleSwingUpEnv::new(config(start))
        .expect("construct the configured CartPoleSwingUp fixture");
    let reset = env.reset().expect("reset the CartPoleSwingUp fixture");
    let terminal = env
        .step(CartPoleSwingUpEnv::action(1.0).expect("encode the terminal CartPoleSwingUp force"))
        .expect("execute the CartPoleSwingUp test transition");
    assert!(
        terminal.terminated,
        "fixture must be the first terminal step"
    );
    assert!(terminal.observation[0] > default.x_threshold as f32);
    let terminal_scene = gymnasium_envs::scene_from_obs_with_params(
        "rs/classic_control/cart_pole_swing_up",
        terminal
            .observation
            .as_slice()
            .expect("read the contiguous CartPoleSwingUp observation row"),
        &default.to_values(),
    )
    .expect("first terminal observation replays");
    assert_visible(
        &terminal_scene,
        "swingup-camera-v2-first-terminal.ppm",
        600,
        400,
    );
    assert!(reset.observation[0] <= default.x_threshold as f32);

    let endpoint_params = CartPoleSwingUpParams {
        x_threshold: 5.0,
        length: 1.0,
        ..default
    };
    for (side, x) in [
        ("left", -2.0 * endpoint_params.x_threshold as f32),
        ("right", 2.0 * endpoint_params.x_threshold as f32),
    ] {
        let sin = if x.is_sign_negative() { -1.0 } else { 1.0 };
        let scene = gymnasium_envs::scene_from_obs_with_params(
            "rs/classic_control/cart_pole_swing_up",
            &[x, 0.0, 0.0, sin, 0.0],
            &endpoint_params.to_values(),
        )
        .expect("accepted endpoint observation replays");
        assert_visible(
            &scene,
            &format!("swingup-camera-v2-endpoint-{side}.ppm"),
            600,
            400,
        );
    }

    // The default schema's accepted position endpoints must fit too, not just its first
    // terminating transition. Point the pole outward at both cart limits.
    for (side, x) in [
        ("left", -2.0 * default.x_threshold as f32),
        ("right", 2.0 * default.x_threshold as f32),
    ] {
        let sin = if x.is_sign_negative() { -1.0 } else { 1.0 };
        let scene = gymnasium_envs::scene_from_obs_with_params(
            "rs/classic_control/cart_pole_swing_up",
            &[x, 0.0, 0.0, sin, 0.0],
            &default.to_values(),
        )
        .expect("default accepted endpoint observation replays");
        assert_visible(
            &scene,
            &format!("swingup-camera-v2-default-endpoint-{side}.ppm"),
            600,
            400,
        );
    }

    // At a wide viewport matching the scene aspect, the current fixed normalized pole
    // stroke can extend beyond the vertical frame despite ample horizontal room.
    for (direction, cos) in [("up", 1.0), ("down", -1.0)] {
        let scene = gymnasium_envs::scene_from_obs_with_params(
            "rs/classic_control/cart_pole_swing_up",
            &[10.0, 0.0, cos, 0.0, 0.0],
            &endpoint_params.to_values(),
        )
        .expect("accepted vertical endpoint observation replays");
        assert_visible(
            &scene,
            &format!("swingup-camera-v2-wide-{direction}.ppm"),
            600,
            54,
        );
    }
}

#[test]
fn stateless_scene_rejects_nonunit_trig_and_out_of_bounds_replay_rows() {
    for observation in [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.5, 0.0],
        [0.0, 0.0, 1.0, 0.01, 0.0],
        [4.81, 0.0, 1.0, 0.0, 0.0],
        [0.0, 10.01, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 15.01],
    ] {
        assert!(
            gymnasium_envs::scene_from_obs("cart_pole_swing_up", &observation).is_none(),
            "malformed or out-of-bounds row must be rejected: {observation:?}"
        );
    }
    // f32-rounded cosine/sine from a valid angle remains within the decoder tolerance.
    let theta = 1.234_f32;
    assert!(
        gymnasium_envs::scene_from_obs(
            "cart_pole_swing_up",
            &[0.0, 0.0, theta.cos(), theta.sin(), 0.0]
        )
        .is_some()
    );
}
