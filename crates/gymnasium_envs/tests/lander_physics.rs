#![cfg(feature = "rapier")]

use std::collections::BTreeMap;

use gymnasium_core::{
    Env, InfoValue, ParameterizedEnv, Primitive, RenderFrame, RenderMode, RenderOutput,
    ResetOptions, Scene,
};
use gymnasium_envs::physics::lander::{
    LANDER_MAX_EPISODE_STEPS, LanderConfig, LanderContinuousConfig, LanderContinuousEnv, LanderEnv,
    LanderParams, LanderState, scene_from_observation,
};

fn close(a: f32, b: f32, tolerance: f32) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} differs from {b} by more than {tolerance}"
    );
}

fn potential(state: LanderState) -> f64 {
    state.x.abs() * 1.5
        + state.height.max(0.0)
        + state.angle.abs() * 1.5
        + (state.vx * state.vx + state.vy * state.vy).sqrt() * 0.25
        + state.omega.abs() * 0.1
}

fn observation_values(state: LanderState) -> [f32; 9] {
    [
        state.x as f32,
        state.height as f32,
        state.vx as f32,
        state.vy as f32,
        state.angle.sin() as f32,
        state.angle.cos() as f32,
        state.omega as f32,
        0.0,
        0.0,
    ]
}

fn raster_pixel(frame: &RenderFrame, x: usize, y: usize) -> [u8; 3] {
    let RenderFrame::RgbArray {
        data,
        width,
        height,
    } = frame
    else {
        panic!("scene rasterization must produce RGB pixels");
    };
    assert!(x < *width && y < *height);
    let offset = (y * width + x) * 3;
    [data[offset], data[offset + 1], data[offset + 2]]
}

fn polygon(scene: &Scene, index: usize) -> &[(f32, f32)] {
    let Primitive::Polygon { points, .. } = &scene.primitives[index] else {
        panic!("primitive {index} must be a polygon");
    };
    points
}

fn assert_lander_scene_visible_and_scaled(scene: &Scene, state_x: f32, state_height: f32) {
    assert_eq!(scene.aspect_ratio, 1.5);
    for index in 2..=4 {
        for &(x, y) in polygon(scene, index) {
            assert!(
                (-1.0..=1.0).contains(&x) && (-1.0..=1.0).contains(&y),
                "craft primitive {index} point ({x}, {y}) is outside the scene"
            );
        }
    }

    let hull = polygon(scene, 2);
    // Hull points 0 and 1 are the same physical 0.5-unit edge at every angle.
    // Undo normalized-space aspect scaling before comparing the pad to that edge.
    let hull_edge = ((scene.aspect_ratio * (hull[1].0 - hull[0].0)).powi(2)
        + (hull[1].1 - hull[0].1).powi(2))
    .sqrt();
    let Primitive::Rect {
        x: ground_x,
        y: ground_y,
        width: ground_width,
        height: ground_height,
        ..
    } = &scene.primitives[0]
    else {
        panic!("ground must be a rectangle");
    };
    close(*ground_x, 0.0, 1e-6);
    close(*ground_width, 2.0, 1e-6);
    let Primitive::Rect {
        x: pad_x,
        y: pad_y,
        width: pad_width,
        height: pad_height,
        ..
    } = &scene.primitives[1]
    else {
        panic!("landing pad must be a rectangle");
    };
    close(scene.aspect_ratio * pad_width / hull_edge, 4.8, 2e-4);
    // The hull edge is 0.5 world units; ground and pad thickness is 0.1.
    close(pad_height / hull_edge, 0.2, 2e-4);
    close(*ground_height, *pad_height, 1e-6);
    for (x, y, width, height) in [
        (*ground_x, *ground_y, *ground_width, *ground_height),
        (*pad_x, *pad_y, *pad_width, *pad_height),
    ] {
        assert!(x - width * 0.5 >= -1.0 && x + width * 0.5 <= 1.0);
        assert!(y - height * 0.5 >= -1.0 && y + height * 0.5 <= 1.0);
    }
    let hull_center_x = hull.iter().map(|point| point.0).sum::<f32>() / hull.len() as f32;
    let expected_pad_x = hull_center_x - state_x * hull_edge * (4.0 / 3.0);
    close(*pad_x, expected_pad_x, 2e-4);
    let hull_center_y = hull.iter().map(|point| point.1).sum::<f32>() / hull.len() as f32;
    let expected_pad_y = hull_center_y - (state_height + 0.58) * hull_edge * 2.0;
    close(*pad_y, expected_pad_y, 2e-4);
}

fn scene_from_render(output: RenderOutput) -> Scene {
    let RenderOutput::Scene(scene) = output else {
        panic!("Lander scene render must return a scene");
    };
    scene
}

#[test]
fn lander_scene_matches_rapier_hull_and_foot_geometry_at_zero_angle() {
    let mut observation = observation_values(LanderState::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
    observation[7..9].copy_from_slice(&[1.0, 1.0]);
    let scene = scene_from_observation(&observation, None).expect("valid lander scene");

    assert_eq!(scene.aspect_ratio, 1.5);
    let hull = polygon(&scene, 2);
    let expected_hull = [
        (-0.25 / 6.0, (0.53 - 0.35 - 3.5) / 4.0),
        (0.25 / 6.0, (0.53 - 0.35 - 3.5) / 4.0),
        (0.25 / 6.0, (0.53 + 0.35 - 3.5) / 4.0),
        (-0.25 / 6.0, (0.53 + 0.35 - 3.5) / 4.0),
    ];
    for (actual, expected) in hull.iter().zip(expected_hull) {
        close(actual.0, expected.0, 1e-6);
        close(actual.1, expected.1, 1e-6);
    }

    for (index, center_x) in [(3, -0.28), (4, 0.28)] {
        let foot = polygon(&scene, index);
        close(foot.len() as f32, 24.0, 0.0);
        let center = (
            foot.iter().map(|point| point.0).sum::<f32>() / foot.len() as f32,
            foot.iter().map(|point| point.1).sum::<f32>() / foot.len() as f32,
        );
        close(center.0, center_x / 6.0, 1e-6);
        close(center.1, (0.53 - 0.45 - 3.5) / 4.0, 1e-6);
    }

    let frame = scene
        .rasterize(600, 400, [0, 0, 0])
        .expect("rasterize succeeds");
    assert_eq!(raster_pixel(&frame, 300, 378), [58, 176, 112]);
    assert_eq!(raster_pixel(&frame, 286, 371), [55, 180, 100]);
    assert_eq!(raster_pixel(&frame, 314, 371), [55, 180, 100]);
}

#[test]
fn tilted_contact_scene_rotates_foot_center_before_projection_and_rasterizes_contact() {
    let angle: f32 = 0.3;
    let height = 0.08 + 0.28 * angle.sin() + 0.45 * angle.cos() - 0.53;
    let mut observation = observation_values(LanderState::new(
        0.0,
        f64::from(height),
        0.0,
        0.0,
        f64::from(angle),
        0.0,
    ));
    observation[7] = 1.0;
    let scene = scene_from_observation(&observation, None).expect("valid tilted scene");

    let left_foot = polygon(&scene, 3);
    let left_center = (
        left_foot.iter().map(|point| point.0).sum::<f32>() / left_foot.len() as f32,
        left_foot.iter().map(|point| point.1).sum::<f32>() / left_foot.len() as f32,
    );
    let body_y = height + 0.53;
    let physical_center_x = -0.28 * angle.cos() + 0.45 * angle.sin();
    let physical_center_y = body_y - 0.28 * angle.sin() - 0.45 * angle.cos();
    close(left_center.0, physical_center_x / 6.0, 2e-6);
    close(left_center.1, (physical_center_y - 3.5) / 4.0, 2e-6);
    for (index, offset_x) in [(3, -0.28_f32), (4, 0.28_f32)] {
        let foot = polygon(&scene, index);
        assert_eq!(foot.len(), 24);
        for (vertex, actual) in foot.iter().enumerate() {
            let local_angle = std::f32::consts::TAU * vertex as f32 / 24.0;
            let dx = offset_x + 0.08 * local_angle.cos();
            let dy = -0.45 + 0.08 * local_angle.sin();
            let world_x = dx * angle.cos() - dy * angle.sin();
            let world_y = height + 0.53 + dx * angle.sin() + dy * angle.cos();
            close(actual.0, world_x / 6.0, 2e-6);
            close(actual.1, (world_y - 3.5) / 4.0, 2e-6);
        }
    }
    let bottom = left_foot
        .iter()
        .map(|point| point.1)
        .fold(f32::INFINITY, f32::min);
    close(bottom, (-3.5) / 4.0, 0.001);

    let frame = scene
        .rasterize(600, 400, [0, 0, 0])
        .expect("rasterize succeeds");
    let contact_pixel = ((left_center.0 + 1.0) * 300.0).round() as usize;
    let contact_row = ((1.0 - left_center.1) * 200.0).round() as usize;
    assert_eq!(
        raster_pixel(&frame, contact_pixel, contact_row),
        [55, 180, 100]
    );
}

#[test]
fn lander_scene_rejects_nonbinary_contacts_and_invalid_angle_encodings() {
    let valid = observation_values(LanderState::new(0.0, 1.0, 0.0, 0.0, 0.0, 0.0));
    for contact in [0.25, 0.5, 0.75, 1.5] {
        let mut malformed = valid;
        malformed[7] = contact;
        assert!(scene_from_observation(&malformed, None).is_none());
    }
    for (sin, cos) in [(0.0, 0.0), (0.0, 0.99), (0.8, 0.8)] {
        let mut malformed = valid;
        malformed[4] = sin;
        malformed[5] = cos;
        assert!(scene_from_observation(&malformed, None).is_none());
    }

    let mut valid_terminal = valid;
    valid_terminal[7..9].copy_from_slice(&[1.0, 1.0]);
    assert!(scene_from_observation(&valid_terminal, None).is_some());
}

#[test]
fn lander_scene_rejects_finite_observations_that_overflow_camera_geometry() {
    let extreme = f64::from(f32::MAX);
    for (x, height) in [
        (extreme, 2.0),
        (-extreme, 2.0),
        (0.0, extreme),
        (0.0, -extreme),
        (extreme, extreme),
        (-extreme, -extreme),
        (extreme, -extreme),
        (-extreme, extreme),
    ] {
        let observation = observation_values(LanderState::new(x, height, 0.0, 0.0, 0.0, 0.0));
        assert!(observation.iter().all(|value| value.is_finite()));
        assert!(
            scene_from_observation(&observation, None).is_none(),
            "finite observation ({x}, {height}) must not produce nonfinite scene geometry"
        );
    }
}

#[test]
fn lander_scene_keeps_rotated_reset_and_ascent_geometry_visible_at_one_scale() {
    for angle in [
        -std::f64::consts::PI,
        -std::f64::consts::FRAC_PI_2,
        0.0,
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::PI,
    ] {
        let state = LanderState::new(0.0, 15.0, 0.0, 0.0, angle, 0.0);
        let scene = scene_from_observation(&observation_values(state), None)
            .expect("finite Lander state has a scene");
        assert_lander_scene_visible_and_scaled(&scene, state.x as f32, state.height as f32);
    }
    for x in [-5.0, 5.0] {
        for angle in [-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2] {
            let state = LanderState::new(x, 0.0, 0.0, 0.0, angle, 0.0);
            let scene = scene_from_observation(&observation_values(state), None)
                .expect("finite Lander state has a scene");
            assert_lander_scene_visible_and_scaled(&scene, state.x as f32, state.height as f32);
        }
    }
    for state in [
        LanderState::new(-5.9, 2.0, 0.0, 0.0, 0.0, 0.0),
        LanderState::new(5.9, 2.0, 0.0, 0.0, 0.0, 0.0),
        LanderState::new(0.0, -1.0, 0.0, 0.0, 0.0, 0.0),
    ] {
        let scene = scene_from_observation(&observation_values(state), None)
            .expect("finite Lander state has a scene");
        assert_lander_scene_visible_and_scaled(&scene, state.x as f32, state.height as f32);
    }
    for state in [
        LanderState::new(0.0, 12.1324, 0.0, 0.0, 0.0, 0.0),
        LanderState::new(0.0, 20.25, 0.0, 0.0, 0.0, 0.0),
    ] {
        let scene = scene_from_observation(&observation_values(state), None)
            .expect("finite Lander state has a scene");
        assert_lander_scene_visible_and_scaled(&scene, state.x as f32, state.height as f32);
    }
}

#[test]
fn both_lander_wrappers_render_their_high_reset_state_inside_the_scene() {
    for angle in [-std::f64::consts::PI, std::f64::consts::PI] {
        let initial = LanderState::new(0.0, 15.0, 0.0, 0.0, angle, 0.0);
        let mut discrete = LanderEnv::new(LanderConfig {
            render_mode: RenderMode::Scene,
            ..LanderConfig::default().with_initial_state(initial)
        })
        .expect("environment construction with initial state succeeds");
        discrete.reset().expect("reset succeeds");
        assert_lander_scene_visible_and_scaled(
            &scene_from_render(discrete.render().expect("render succeeds")),
            initial.x as f32,
            initial.height as f32,
        );

        let mut continuous = LanderContinuousEnv::new(LanderContinuousConfig {
            render_mode: RenderMode::Scene,
            ..LanderContinuousConfig::default().with_initial_state(initial)
        })
        .expect("environment construction with initial state succeeds");
        continuous.reset().expect("reset succeeds");
        assert_lander_scene_visible_and_scaled(
            &scene_from_render(continuous.render().expect("render succeeds")),
            initial.x as f32,
            initial.height as f32,
        );
    }
}

#[test]
fn actual_terminal_ascent_pose_remains_inside_the_rendered_scene() {
    let mut env = LanderContinuousEnv::new(LanderContinuousConfig {
        render_mode: RenderMode::Scene,
        ..LanderContinuousConfig::default()
            .with_initial_state(LanderState::new(0.0, 5.0, 0.0, 0.0, 0.0, 0.0))
    })
    .expect("environment construction succeeds");
    env.reset().expect("reset succeeds");
    let mut terminal = None;
    for _ in 0..LANDER_MAX_EPISODE_STEPS {
        let step = env
            .step(LanderContinuousEnv::action(1.0, 0.0).expect("action succeeds"))
            .expect("step succeeds");
        if step.terminated || step.truncated {
            terminal = Some(step);
            break;
        }
    }
    let terminal = terminal.expect("main-engine ascent reaches its episode boundary");
    assert!(terminal.terminated);
    assert_eq!(
        terminal.info.get("termination_reason"),
        Some(&InfoValue::String("out_of_bounds".into()))
    );
    assert!(
        terminal.observation[1] > 7.5,
        "ascent must exceed the old camera"
    );
    assert_lander_scene_visible_and_scaled(
        &scene_from_render(env.render().expect("render succeeds")),
        env.state().expect("state succeeds").x as f32,
        env.state().expect("state succeeds").height as f32,
    );
}

#[test]
fn horizontal_terminal_overshoot_keeps_the_craft_and_pad_in_frame() {
    let initial = LanderState::new(5.0, 2.0, 10.0, 0.0, std::f64::consts::FRAC_PI_2, 0.0);
    let mut env = LanderContinuousEnv::new(LanderContinuousConfig {
        params: LanderParams {
            dt: 0.05,
            ..LanderParams::default()
        },
        render_mode: RenderMode::Scene,
        ..LanderContinuousConfig::default().with_initial_state(initial)
    })
    .expect("environment construction with initial state succeeds");
    env.reset().expect("reset succeeds");
    let terminal = env
        .step(LanderContinuousEnv::action(0.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    assert!(terminal.terminated);
    assert_eq!(
        terminal.info.get("termination_reason"),
        Some(&InfoValue::String("out_of_bounds".into()))
    );
    assert!(env.state().expect("state succeeds").x > 5.0);
    assert_lander_scene_visible_and_scaled(
        &scene_from_render(env.render().expect("render succeeds")),
        env.state().expect("state succeeds").x as f32,
        env.state().expect("state succeeds").height as f32,
    );
}

#[test]
fn coast_falls_and_main_thrust_accelerates_upward_for_both_action_apis() {
    let initial = LanderState::new(0.0, 5.0, 0.0, 0.0, 0.0, 0.0);
    let mut coast = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
        .expect("environment construction with initial state succeeds");
    let mut thrust = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
        .expect("environment construction with initial state succeeds");
    coast.reset().expect("reset succeeds");
    thrust.reset().expect("reset succeeds");
    let down = coast
        .step(LanderEnv::action(0).expect("action succeeds"))
        .expect("step succeeds");
    let up = thrust
        .step(LanderEnv::action(2).expect("action succeeds"))
        .expect("step succeeds");
    assert!(down.observation[1] < initial.height as f32);
    assert!(up.observation[1] > initial.height as f32);
    assert!(up.observation[1] > down.observation[1]);

    let mut coast =
        LanderContinuousEnv::new(LanderContinuousConfig::default().with_initial_state(initial))
            .expect("environment construction with initial state succeeds");
    let mut thrust =
        LanderContinuousEnv::new(LanderContinuousConfig::default().with_initial_state(initial))
            .expect("environment construction with initial state succeeds");
    coast.reset().expect("reset succeeds");
    thrust.reset().expect("reset succeeds");
    let down = coast
        .step(LanderContinuousEnv::action(0.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    let up = thrust
        .step(LanderContinuousEnv::action(1.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    assert!(down.observation[1] < initial.height as f32);
    assert!(up.observation[1] > initial.height as f32);
    assert!(up.observation[1] > down.observation[1]);
}

#[test]
fn constant_thrust_integrates_known_mass_and_coast_uses_only_gravity() {
    // Rapier's density-derived hull mass is its 0.5 x 0.7 area plus the two
    // low-density feet. Force must act for one decision interval, not compound
    // once more for every solver substep.
    let mass = 0.5 * 0.7 + 2.0 * std::f64::consts::PI * 0.08_f64.powi(2) * 0.01;
    let params = LanderParams::default();
    let dt = params.dt;
    let initial = LanderState::new(0.0, 5.0, 0.0, 0.0, 0.0, 0.0);
    let config = LanderContinuousConfig {
        params,
        ..LanderContinuousConfig::default().with_initial_state(initial)
    };

    let mut coast = LanderContinuousEnv::new(config.clone()).expect("continuous Lander constructs");
    coast.reset().expect("reset succeeds");
    coast
        .step(LanderContinuousEnv::action(0.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    let coast_vy = coast.state().expect("state succeeds").vy;
    let gravity_delta = -params.gravity * dt;
    assert!(
        (coast_vy - gravity_delta).abs() < 2e-4,
        "coast vy {coast_vy} should match one decision of gravity {gravity_delta}"
    );

    let mut thrust = LanderContinuousEnv::new(config).expect("continuous Lander constructs");
    thrust.reset().expect("reset succeeds");
    thrust
        .step(LanderContinuousEnv::action(1.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    let thrust_vy = thrust.state().expect("state succeeds").vy;
    let expected_delta = (params.main_thrust / mass - params.gravity) * dt;
    assert!(
        (thrust_vy - expected_delta).abs() < 5e-4,
        "thrust vy {thrust_vy} should match one decision at mass {mass}: {expected_delta}"
    );

    thrust
        .step(LanderContinuousEnv::action(0.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    let released_vy = thrust.state().expect("state succeeds").vy;
    assert!(
        released_vy < thrust_vy,
        "released throttle should coast under gravity: {thrust_vy} -> {released_vy}"
    );
}

#[test]
fn released_torque_does_not_continue_accelerating_rotation() {
    let initial = LanderState::new(0.0, 5.0, 0.0, 0.0, 0.0, 0.0);
    let mut env = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
        .expect("environment construction with initial state succeeds");
    env.reset().expect("reset succeeds");
    env.step(LanderEnv::action(1).expect("action succeeds"))
        .expect("step succeeds");
    let applied_omega = env.state().expect("state succeeds").omega;
    env.step(LanderEnv::action(0).expect("action succeeds"))
        .expect("step succeeds");
    let released_omega = env.state().expect("state succeeds").omega;
    assert!(applied_omega < 0.0);
    assert!(
        released_omega.abs() < applied_omega.abs(),
        "released torque should only damp rotation: {applied_omega} -> {released_omega}"
    );
}

#[test]
fn opposite_side_controls_produce_mirrored_rotation() {
    let initial = LanderState::new(0.0, 5.0, 0.0, 0.0, 0.0, 0.0);
    let mut left = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
        .expect("environment construction with initial state succeeds");
    let mut right = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
        .expect("environment construction with initial state succeeds");
    left.reset().expect("reset succeeds");
    right.reset().expect("reset succeeds");
    left.step(LanderEnv::action(1).expect("action succeeds"))
        .expect("step succeeds");
    right
        .step(LanderEnv::action(3).expect("action succeeds"))
        .expect("step succeeds");
    let left = left.state().expect("state succeeds");
    let right = right.state().expect("state succeeds");
    assert!(left.angle < 0.0 && right.angle > 0.0);
    assert!(left.omega < 0.0 && right.omega > 0.0);
    close(left.angle as f32, -(right.angle as f32), 1e-6);
    close(left.omega as f32, -(right.omega as f32), 1e-6);
}

#[test]
fn discrete_and_continuous_controls_share_physics_transitions() {
    let initial = LanderState::new(0.3, 5.0, -0.2, 0.1, 0.12, -0.03);
    for (discrete_action, throttle, torque) in
        [(0, 0.0, 0.0), (1, 0.0, -1.0), (2, 1.0, 0.0), (3, 0.0, 1.0)]
    {
        let mut discrete = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
            .expect("environment construction with initial state succeeds");
        let mut continuous =
            LanderContinuousEnv::new(LanderContinuousConfig::default().with_initial_state(initial))
                .expect("environment construction with initial state succeeds");
        discrete.reset().expect("reset succeeds");
        continuous.reset().expect("reset succeeds");
        let a = discrete
            .step(LanderEnv::action(discrete_action).expect("action succeeds"))
            .expect("step succeeds");
        let b = continuous
            .step(LanderContinuousEnv::action(throttle, torque).expect("action succeeds"))
            .expect("step succeeds");
        assert_eq!(a.observation, b.observation, "action {discrete_action}");
        close(a.reward, b.reward, 1e-6);
        assert_eq!(a.terminated, b.terminated);
    }
}

#[test]
fn touchdown_reports_both_real_foot_contacts_and_success() {
    let initial = LanderState::new(0.0, 0.001, 0.0, 0.0, 0.0, 0.0);
    let mut env = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
        .expect("environment construction with initial state succeeds");
    let reset = env.reset().expect("reset succeeds");
    assert_eq!(
        &reset.observation.as_slice().expect("as_slice succeeds")[7..9],
        &[0.0, 0.0]
    );

    let mut landed = None;
    for _ in 0..4 {
        let step = env
            .step(LanderEnv::action(0).expect("action succeeds"))
            .expect("step succeeds");
        if step.terminated {
            landed = Some(step);
            break;
        }
    }
    let landed = landed.expect("low-speed, centered lander should settle on the pad");
    assert_eq!(
        landed.info.get("left_contact"),
        Some(&InfoValue::Bool(true))
    );
    assert_eq!(
        landed.info.get("right_contact"),
        Some(&InfoValue::Bool(true))
    );
    assert_eq!(landed.info.get("is_success"), Some(&InfoValue::Bool(true)));
    assert!(landed.observation[7] > 0.5 && landed.observation[8] > 0.5);
    assert!(env.state().expect("state succeeds").height >= -0.01);
}

#[test]
fn hard_dual_foot_touchdown_is_an_impact() {
    let initial = LanderState::new(0.0, 0.1, 0.0, -10.0, 0.0, 0.0);
    let mut env = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
        .expect("environment construction with initial state succeeds");
    env.reset().expect("reset succeeds");
    let step = env
        .step(LanderEnv::action(0).expect("action succeeds"))
        .expect("step succeeds");
    assert!(step.terminated);
    assert_eq!(
        step.info.get("termination_reason"),
        Some(&InfoValue::String("impact".into()))
    );
    assert_eq!(step.info.get("is_success"), None);
    assert!(step.reward < -50.0);
}

#[test]
fn hard_single_foot_touchdown_is_an_impact() {
    let initial = LanderState::new(0.0, 0.02, 0.0, -3.0, 0.1, 0.0);
    let mut env = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
        .expect("environment construction with initial state succeeds");
    let reset = env.reset().expect("reset succeeds");
    assert_eq!(
        &reset.observation.as_slice().expect("as_slice succeeds")[7..9],
        &[0.0, 0.0]
    );
    let step = env
        .step(LanderEnv::action(0).expect("action succeeds"))
        .expect("step succeeds");
    assert!(step.terminated);
    assert_eq!(
        step.info.get("termination_reason"),
        Some(&InfoValue::String("impact".into()))
    );
    assert_eq!(step.info.get("is_success"), None);
}

#[test]
fn touchdown_speed_threshold_is_inclusive() {
    for dt in [0.005, LanderParams::default().dt, 0.05] {
        let params = LanderParams {
            dt,
            ..LanderParams::default()
        };
        let mut at_limit = LanderEnv::new(LanderConfig {
            params,
            ..LanderConfig::default()
                .with_initial_state(LanderState::new(0.0, 0.0, 0.0, -2.0, 0.0, 0.0))
        })
        .expect("environment construction succeeds");
        let reset = at_limit.reset().expect("reset succeeds");
        assert_eq!(
            &reset.observation.as_slice().expect("as_slice succeeds")[7..9],
            &[0.0, 0.0]
        );
        let mut landed = at_limit
            .step(LanderEnv::action(0).expect("action succeeds"))
            .expect("step succeeds");
        assert_eq!(
            landed.info.get("left_contact"),
            Some(&InfoValue::Bool(true))
        );
        assert_eq!(
            landed.info.get("right_contact"),
            Some(&InfoValue::Bool(true))
        );
        for _ in 0..3 {
            if landed.terminated {
                break;
            }
            landed = at_limit
                .step(LanderEnv::action(0).expect("action succeeds"))
                .expect("step succeeds");
        }
        assert!(landed.terminated, "dt {dt}");
        assert_eq!(
            landed.info.get("is_success"),
            Some(&InfoValue::Bool(true)),
            "dt {dt}"
        );

        let mut above_limit = LanderEnv::new(LanderConfig {
            params,
            ..LanderConfig::default()
                .with_initial_state(LanderState::new(0.0, 0.0, 0.0, -2.0001, 0.0, 0.0))
        })
        .expect("environment construction succeeds");
        above_limit.reset().expect("reset succeeds");
        let crashed = above_limit
            .step(LanderEnv::action(0).expect("action succeeds"))
            .expect("step succeeds");
        assert!(crashed.terminated, "dt {dt}");
        assert_eq!(
            crashed.info.get("termination_reason"),
            Some(&InfoValue::String("impact".into())),
            "dt {dt}"
        );
    }
}

#[test]
fn continuous_hard_touchdown_matches_discrete_crash() {
    let initial = LanderState::new(0.0, 0.1, 0.0, -10.0, 0.0, 0.0);
    let mut discrete = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
        .expect("environment construction with initial state succeeds");
    let mut continuous =
        LanderContinuousEnv::new(LanderContinuousConfig::default().with_initial_state(initial))
            .expect("environment construction with initial state succeeds");
    discrete.reset().expect("reset succeeds");
    continuous.reset().expect("reset succeeds");
    let discrete = discrete
        .step(LanderEnv::action(0).expect("action succeeds"))
        .expect("step succeeds");
    let continuous = continuous
        .step(LanderContinuousEnv::action(0.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    assert_eq!(discrete.observation, continuous.observation);
    assert_eq!(discrete.reward, continuous.reward);
    assert_eq!(discrete.terminated, continuous.terminated);
    assert_eq!(
        discrete.info.get("termination_reason"),
        Some(&InfoValue::String("impact".into()))
    );
    assert_eq!(
        continuous.info.get("termination_reason"),
        Some(&InfoValue::String("impact".into()))
    );
}

#[test]
fn continuous_touchdown_threshold_matches_discrete_across_dt_values() {
    for dt in [0.005, LanderParams::default().dt, 0.05] {
        for (downward_speed, expected_reason) in [(2.0, "landed"), (2.0001, "impact")] {
            let initial = LanderState::new(0.0, 0.0, 0.0, -downward_speed, 0.0, 0.0);
            let params = LanderParams {
                dt,
                ..LanderParams::default()
            };
            let mut discrete = LanderEnv::new(LanderConfig {
                params,
                ..LanderConfig::default().with_initial_state(initial)
            })
            .expect("environment construction with initial state succeeds");
            let mut continuous = LanderContinuousEnv::new(LanderContinuousConfig {
                params,
                ..LanderContinuousConfig::default().with_initial_state(initial)
            })
            .expect("environment construction with initial state succeeds");
            let discrete_reset = discrete.reset().expect("reset succeeds");
            let continuous_reset = continuous.reset().expect("reset succeeds");
            assert_eq!(discrete_reset.observation, continuous_reset.observation);

            let mut terminal = false;
            for _ in 0..8 {
                let discrete_step = discrete
                    .step(LanderEnv::action(0).expect("action succeeds"))
                    .expect("step succeeds");
                let continuous_step = continuous
                    .step(LanderContinuousEnv::action(0.0, 0.0).expect("action succeeds"))
                    .expect("step succeeds");
                assert_eq!(
                    discrete_step.observation, continuous_step.observation,
                    "dt {dt}, speed {downward_speed}"
                );
                assert_eq!(
                    discrete_step.reward, continuous_step.reward,
                    "dt {dt}, speed {downward_speed}"
                );
                assert_eq!(
                    discrete_step.terminated, continuous_step.terminated,
                    "dt {dt}, speed {downward_speed}"
                );
                assert_eq!(
                    discrete_step.truncated, continuous_step.truncated,
                    "dt {dt}, speed {downward_speed}"
                );
                assert_eq!(
                    discrete_step.info, continuous_step.info,
                    "dt {dt}, speed {downward_speed}"
                );
                assert_eq!(
                    discrete_step.info.get("termination_reason"),
                    continuous_step.info.get("termination_reason"),
                    "dt {dt}, speed {downward_speed}"
                );
                if discrete_step.terminated || discrete_step.truncated {
                    assert!(discrete_step.terminated, "dt {dt}, speed {downward_speed}");
                    assert!(!discrete_step.truncated, "dt {dt}, speed {downward_speed}");
                    assert_eq!(
                        discrete_step.info.get("termination_reason"),
                        Some(&InfoValue::String(expected_reason.into())),
                        "dt {dt}, speed {downward_speed}"
                    );
                    if expected_reason == "landed" {
                        assert_eq!(
                            discrete_step.info.get("left_contact"),
                            Some(&InfoValue::Bool(true))
                        );
                        assert_eq!(
                            discrete_step.info.get("right_contact"),
                            Some(&InfoValue::Bool(true))
                        );
                        assert_eq!(
                            discrete_step.info.get("is_success"),
                            Some(&InfoValue::Bool(true))
                        );
                    } else {
                        assert_eq!(
                            discrete_step.info.get("left_contact"),
                            Some(&InfoValue::Bool(true))
                        );
                        assert_eq!(
                            discrete_step.info.get("right_contact"),
                            Some(&InfoValue::Bool(true))
                        );
                        assert_eq!(discrete_step.info.get("is_success"), None);
                    }
                    terminal = true;
                    break;
                }
            }
            assert!(
                terminal,
                "dt {dt}, speed {downward_speed}: bounded episode did not terminate"
            );
        }
    }
}

#[test]
fn default_seed_zero_coast_crashes_on_fast_touchdown() {
    let mut env = LanderEnv::new(LanderConfig::default().with_seed(0))
        .expect("environment construction succeeds");
    env.reset().expect("reset succeeds");
    for _ in 0..LANDER_MAX_EPISODE_STEPS {
        let step = env
            .step(LanderEnv::action(0).expect("action succeeds"))
            .expect("step succeeds");
        if step.terminated {
            assert_eq!(
                step.info.get("termination_reason"),
                Some(&InfoValue::String("impact".into()))
            );
            assert_eq!(step.info.get("is_success"), None);
            return;
        }
    }
    panic!("seed 0 coast should terminate at touchdown");
}

#[test]
fn exiting_arena_terminates_as_out_of_bounds_crash() {
    let initial = LanderState::new(4.99, 5.0, 10.0, 0.0, 0.0, 0.0);
    let mut env =
        LanderContinuousEnv::new(LanderContinuousConfig::default().with_initial_state(initial))
            .expect("environment construction with initial state succeeds");
    env.reset().expect("reset succeeds");
    let step = env
        .step(LanderContinuousEnv::action(0.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    assert!(step.terminated);
    assert_eq!(
        step.info.get("termination_reason"),
        Some(&InfoValue::String("out_of_bounds".into()))
    );
    assert!(step.reward < -50.0);
}

#[test]
fn hull_ground_impact_terminates_as_crash() {
    let initial = LanderState::new(0.0, 0.1, 0.0, -8.0, 0.6, 0.0);
    let mut env = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
        .expect("environment construction with initial state succeeds");
    env.reset().expect("reset succeeds");
    let step = env
        .step(LanderEnv::action(0).expect("action succeeds"))
        .expect("step succeeds");
    assert!(step.terminated);
    assert_eq!(
        step.info.get("termination_reason"),
        Some(&InfoValue::String("impact".into()))
    );
    assert_eq!(step.info.get("is_success"), None);
    assert!(step.reward < -50.0);
}

#[test]
fn reset_clears_contacts_and_seeded_episodes_replay() {
    let seed = 817;
    let mut a = LanderContinuousEnv::new(LanderContinuousConfig::default().with_seed(seed))
        .expect("environment construction succeeds");
    let mut b = LanderContinuousEnv::new(LanderContinuousConfig::default().with_seed(seed))
        .expect("environment construction succeeds");
    let initial_a = a.reset().expect("reset succeeds");
    let initial_b = b.reset().expect("reset succeeds");
    assert_eq!(initial_a.observation, initial_b.observation);
    for action in [(0.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
        let a_step = a
            .step(LanderContinuousEnv::action(action.0, action.1).expect("action succeeds"))
            .expect("step succeeds");
        let b_step = b
            .step(LanderContinuousEnv::action(action.0, action.1).expect("action succeeds"))
            .expect("step succeeds");
        assert_eq!(a_step.observation, b_step.observation);
        assert_eq!(a_step.reward, b_step.reward);
        assert_eq!(a_step.terminated, b_step.terminated);
    }

    let on_pad = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let reset = a
        .reset_with(ResetOptions::default().with_initial_state(on_pad.to_vec()))
        .expect("on-pad reset succeeds");
    assert_eq!(
        &reset.observation.as_slice().expect("as_slice succeeds")[7..9],
        &[0.0, 0.0]
    );
    let contact = a
        .step(LanderContinuousEnv::action(0.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    assert_eq!(
        contact.info.get("left_contact"),
        Some(&InfoValue::Bool(true))
    );
    assert_eq!(
        contact.info.get("right_contact"),
        Some(&InfoValue::Bool(true))
    );

    let airborne = [0.0, 3.0, 0.0, 0.0, 0.0, 0.0];
    let reset = a
        .reset_with(ResetOptions::default().with_initial_state(airborne.to_vec()))
        .expect("airborne reset succeeds");
    assert_eq!(
        &reset.observation.as_slice().expect("as_slice succeeds")[7..9],
        &[0.0, 0.0]
    );
}

#[test]
fn thrust_fuel_and_reward_charge_match_control_effort() {
    let initial = LanderState::new(0.0, 5.0, 0.0, 0.0, 0.0, 0.0);
    let mut env =
        LanderContinuousEnv::new(LanderContinuousConfig::default().with_initial_state(initial))
            .expect("environment construction with initial state succeeds");
    env.reset().expect("reset succeeds");
    let step = env
        .step(LanderContinuousEnv::action(1.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    let after = env.state().expect("state succeeds");
    let expected_fuel = env.params().main_thrust * env.params().dt;
    assert_eq!(
        step.info.get("fuel_used"),
        Some(&InfoValue::F64(expected_fuel))
    );
    let expected_reward = potential(initial) - potential(after) - 0.03;
    close(step.reward, expected_reward as f32, 2e-6);
}

#[test]
fn static_dt_replacement_is_rejected_atomically_for_both_action_families() {
    let initial = LanderState::new(0.3, 5.0, -0.2, 0.1, 0.12, -0.03);
    for dt in [0.005, 0.05] {
        let mut discrete = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
            .expect("environment construction with initial state succeeds");
        let mut discrete_control =
            LanderEnv::new(LanderConfig::default().with_initial_state(initial))
                .expect("environment construction with initial state succeeds");
        discrete.reset().expect("reset succeeds");
        discrete_control.reset().expect("reset succeeds");
        let dynamic = LanderParams {
            gravity: 8.0,
            ..LanderParams::default()
        };
        discrete.set_params(dynamic).expect("set_params succeeds");
        discrete_control
            .set_params(dynamic)
            .expect("set_params succeeds");
        let before_params = *discrete.params();
        let before_state = discrete.state();
        let before_fps = discrete.render_fps();
        assert!(
            discrete
                .set_params(LanderParams {
                    dt,
                    ..before_params
                })
                .is_err()
        );
        assert_eq!(*discrete.params(), before_params);
        assert_eq!(discrete.state(), before_state);
        assert_eq!(discrete.render_fps(), before_fps);
        let actual = discrete
            .step(LanderEnv::action(2).expect("action succeeds"))
            .expect("step succeeds");
        let expected = discrete_control
            .step(LanderEnv::action(2).expect("action succeeds"))
            .expect("step succeeds");
        assert_eq!(actual.observation, expected.observation);
        assert_eq!(actual.reward, expected.reward);
        assert_eq!(actual.terminated, expected.terminated);

        let mut continuous =
            LanderContinuousEnv::new(LanderContinuousConfig::default().with_initial_state(initial))
                .expect("environment construction with initial state succeeds");
        let mut continuous_control =
            LanderContinuousEnv::new(LanderContinuousConfig::default().with_initial_state(initial))
                .expect("environment construction with initial state succeeds");
        continuous.reset().expect("reset succeeds");
        continuous_control.reset().expect("reset succeeds");
        continuous.set_params(dynamic).expect("set_params succeeds");
        continuous_control
            .set_params(dynamic)
            .expect("set_params succeeds");
        let before_params = *continuous.params();
        let before_state = continuous.state();
        let before_fps = continuous.render_fps();
        assert!(
            continuous
                .set_params(LanderParams {
                    dt,
                    ..before_params
                })
                .is_err()
        );
        assert_eq!(*continuous.params(), before_params);
        assert_eq!(continuous.state(), before_state);
        assert_eq!(continuous.render_fps(), before_fps);
        let actual = continuous
            .step(LanderContinuousEnv::action(1.0, 0.0).expect("action succeeds"))
            .expect("step succeeds");
        let expected = continuous_control
            .step(LanderContinuousEnv::action(1.0, 0.0).expect("action succeeds"))
            .expect("step succeeds");
        assert_eq!(actual.observation, expected.observation);
        assert_eq!(actual.reward, expected.reward);
        assert_eq!(actual.terminated, expected.terminated);
    }
}

#[test]
fn reset_rejects_static_dt_override_without_changing_the_live_environment() {
    let mut env = LanderEnv::new(LanderConfig::default()).expect("Lander constructs");
    env.reset().expect("reset succeeds");
    let before_params = *env.params();
    let before_state = env.state();
    let before_fps = env.render_fps();
    assert!(
        env.reset_with(
            ResetOptions::default()
                .with_params(BTreeMap::from([("dt".to_owned(), InfoValue::F64(0.01),)])),
        )
        .is_err()
    );
    assert_eq!(*env.params(), before_params);
    assert_eq!(env.state(), before_state);
    assert_eq!(env.render_fps(), before_fps);
}

#[test]
fn configured_initial_state_wins_for_plain_and_empty_resets_until_overridden() {
    let configured = LanderState::new(0.4, 5.0, 0.2, 0.1, 0.05, 0.02);
    let requested = LanderState::new(-0.6, 4.0, -0.1, 0.0, -0.08, -0.03);

    let mut discrete = LanderEnv::new(
        LanderConfig::default()
            .with_seed(21)
            .with_initial_state(configured),
    )
    .expect("environment construction with initial state succeeds");
    let reset = discrete.reset().expect("reset succeeds");
    assert_eq!(
        reset.observation.as_slice().expect("as_slice succeeds"),
        &observation_values(configured)
    );
    let reset = discrete
        .reset_with(ResetOptions::default())
        .expect("reset with default options succeeds");
    assert_eq!(
        reset.observation.as_slice().expect("as_slice succeeds"),
        &observation_values(configured)
    );
    let reset = discrete
        .reset_with(ResetOptions::default().with_seed(88))
        .expect("seeded reset succeeds");
    assert_eq!(
        reset.observation.as_slice().expect("as_slice succeeds"),
        &observation_values(configured)
    );
    let reset = discrete
        .reset_with(ResetOptions::default().with_initial_state(vec![
            requested.x,
            requested.height,
            requested.vx,
            requested.vy,
            requested.angle,
            requested.omega,
        ]))
        .expect("reset with requested initial state succeeds");
    assert_eq!(
        reset.observation.as_slice().expect("as_slice succeeds"),
        &observation_values(requested)
    );
    let reset = discrete.reset().expect("reset succeeds");
    assert_eq!(
        reset.observation.as_slice().expect("as_slice succeeds"),
        &observation_values(configured)
    );

    let mut continuous = LanderContinuousEnv::new(
        LanderContinuousConfig::default()
            .with_seed(21)
            .with_initial_state(configured),
    )
    .expect("environment construction with initial state succeeds");
    let reset = continuous.reset().expect("reset succeeds");
    assert_eq!(
        reset.observation.as_slice().expect("as_slice succeeds"),
        &observation_values(configured)
    );
    let reset = continuous
        .reset_with(ResetOptions::default())
        .expect("reset with default options succeeds");
    assert_eq!(
        reset.observation.as_slice().expect("as_slice succeeds"),
        &observation_values(configured)
    );
    let reset = continuous
        .reset_with(ResetOptions::default().with_seed(88))
        .expect("seeded reset succeeds");
    assert_eq!(
        reset.observation.as_slice().expect("as_slice succeeds"),
        &observation_values(configured)
    );
    let reset = continuous
        .reset_with(ResetOptions::default().with_initial_state(vec![
            requested.x,
            requested.height,
            requested.vx,
            requested.vy,
            requested.angle,
            requested.omega,
        ]))
        .expect("reset with requested initial state succeeds");
    assert_eq!(
        reset.observation.as_slice().expect("as_slice succeeds"),
        &observation_values(requested)
    );
    let reset = continuous.reset().expect("reset succeeds");
    assert_eq!(
        reset.observation.as_slice().expect("as_slice succeeds"),
        &observation_values(configured)
    );
}

#[test]
fn invalid_actions_and_resets_leave_state_parameters_and_rng_unchanged() {
    let mut env = LanderContinuousEnv::new(LanderContinuousConfig::default().with_seed(91))
        .expect("environment construction succeeds");
    env.reset().expect("reset succeeds");
    let before_state = env.state();
    let before_params = *env.params();
    assert!(
        env.step(LanderContinuousEnv::action(f32::NAN, 0.0).expect("action succeeds"))
            .is_err()
    );
    assert_eq!(env.state(), before_state);

    let bad_reset = ResetOptions::default()
        .with_seed(1234)
        .with_params(BTreeMap::from([(
            "gravity".to_owned(),
            InfoValue::F64(8.0),
        )]))
        .with_initial_state([0.0, f64::NAN, 0.0, 0.0, 0.0, 0.0]);
    assert!(env.reset_with(bad_reset).is_err());
    assert_eq!(env.state(), before_state);
    assert_eq!(*env.params(), before_params);

    let mut control = LanderContinuousEnv::new(LanderContinuousConfig::default().with_seed(91))
        .expect("environment construction succeeds");
    control.reset().expect("reset succeeds");
    let after_failed_reset = env.reset().expect("reset succeeds");
    let expected = control.reset().expect("reset succeeds");
    assert_eq!(after_failed_reset.observation, expected.observation);

    let mut discrete = LanderEnv::new(LanderConfig::default().with_seed(19))
        .expect("environment construction succeeds");
    discrete.reset().expect("reset succeeds");
    let before = discrete.state();
    assert!(
        discrete
            .step(LanderEnv::action(4).expect("action succeeds"))
            .is_err()
    );
    assert_eq!(discrete.state(), before);
}
