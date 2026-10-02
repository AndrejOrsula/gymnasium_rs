//! The visual owner: one source for every drawing range, and a picture that follows parameters.
//!
//! Two properties are worth pinning and neither is visible from a scene's coordinates alone.
//! First, the stateless name-and-observation door draws the PUBLISHED environment, because it has
//! no environment to ask; that door's output must not move when an environment somewhere else is
//! retargeted. Second, an environment's own `render()` draws ITSELF, so changing a dynamic field
//! that has a visual meaning must change the picture. A renderer holding its own copy of a
//! constant would pass the first and fail the second, silently.

use gymnasium_core::{
    Env, ParameterizedEnv, Primitive, RenderMode, RenderOutput, ResetOptions, Scene,
};
use gymnasium_envs::scene_from_obs;
use gymnasium_envs::{
    AcrobotConfig, AcrobotEnv, CartPoleConfig, CartPoleEnv, MountainCarConfig, MountainCarEnv,
    PendulumConfig, PendulumEnv, PointMassConfig, PointMassEnv,
};

fn scene_of(output: RenderOutput) -> Scene {
    match output {
        RenderOutput::Scene(scene) => scene,
        other => panic!("expected a scene, got {other:?}"),
    }
}

fn text_of(output: RenderOutput) -> String {
    match output {
        RenderOutput::Text(text) => text,
        other => panic!("expected text, got {other:?}"),
    }
}

/// Coordinates of every primitive, in order. Two scenes are the same picture exactly when these
/// agree, which is what the byte-stability gate means for a scene.
fn coordinates(scene: &Scene) -> Vec<f32> {
    let mut values = vec![scene.aspect_ratio];
    for primitive in &scene.primitives {
        match primitive {
            Primitive::Line { x1, y1, x2, y2, .. } => values.extend([*x1, *y1, *x2, *y2]),
            Primitive::Circle { x, y, radius, .. } => values.extend([*x, *y, *radius]),
            Primitive::Rect {
                x,
                y,
                width,
                height,
                ..
            } => values.extend([*x, *y, *width, *height]),
            Primitive::Polygon { points, .. } => {
                for (x, y) in points {
                    values.extend([*x, *y]);
                }
            }
        }
    }
    values
}

/// A default environment's own picture equals the stateless door's picture of the same
/// observation. This is what "one owner" means: the two doors differ only in where the
/// parameters come from, and at the defaults they come to the same thing.
#[test]
fn a_default_environments_own_scene_equals_the_stateless_door() {
    let mut env = CartPoleEnv::new(
        CartPoleConfig::default()
            .with_seed(11)
            .with_render_mode(RenderMode::Scene),
    )
    .unwrap();
    let reset = env.reset_with(ResetOptions::new().with_seed(11)).unwrap();
    let observation = reset.observation.as_slice().unwrap().to_vec();

    let own = scene_of(env.render().unwrap());
    let stateless = scene_from_obs("rs/classic_control/cart_pole", &observation)
        .expect("the stateless door knows CartPole");
    assert_eq!(coordinates(&own), coordinates(&stateless));
}

/// Changing a dynamic field with a visual meaning changes the environment's own picture, and
/// leaves the stateless door's picture of the published environment alone.
#[test]
fn a_dynamic_field_moves_the_environments_own_picture_and_not_the_published_one() {
    let scene_for = |length: f64| -> (Vec<f32>, Vec<f32>) {
        let mut params = *CartPoleEnv::new(CartPoleConfig::default())
            .unwrap()
            .params();
        params.length = length;
        let mut env = CartPoleEnv::new(
            CartPoleConfig::default()
                .with_seed(11)
                .with_render_mode(RenderMode::Scene)
                .with_params(params),
        )
        .unwrap();
        let reset = env.reset_with(ResetOptions::new().with_seed(11)).unwrap();
        let observation = reset.observation.as_slice().unwrap().to_vec();
        (
            coordinates(&scene_of(env.render().unwrap())),
            coordinates(
                &scene_from_obs("rs/classic_control/cart_pole", &observation)
                    .expect("the stateless door knows CartPole"),
            ),
        )
    };

    let (own_default, published_default) = scene_for(0.5);
    let (own_long, published_long) = scene_for(0.9);

    assert_ne!(
        own_default, own_long,
        "a longer pole must be drawn longer by the environment that simulates it"
    );
    assert_eq!(
        published_default, published_long,
        "the stateless door draws the published environment and must not move"
    );
}

/// Moving MountainCar's goal moves the flag in that environment's own picture. The goal is the
/// curriculum knob, so a picture that kept drawing the published goal would mislead exactly the
/// loop that changed it.
#[test]
fn moving_the_mountain_car_goal_moves_the_flag() {
    let flag_x = |goal: f64| -> f32 {
        let mut params = *MountainCarEnv::new(MountainCarConfig::default())
            .unwrap()
            .params();
        params.goal_position = goal;
        let mut env = MountainCarEnv::new(
            MountainCarConfig::default()
                .with_seed(4)
                .with_render_mode(RenderMode::Scene)
                .with_params(params),
        )
        .unwrap();
        env.reset_with(ResetOptions::new().with_seed(4)).unwrap();
        // Primitive 1 is the goal flag: a vertical line at the goal.
        match scene_of(env.render().unwrap()).primitives[1] {
            Primitive::Line { x1, .. } => x1,
            ref other => panic!("expected the goal flag line, got {other:?}"),
        }
    };
    assert!(flag_x(0.5) > flag_x(-0.5));
}

/// The two strips that shipped before the visual owner existed are byte-stable published output.
#[test]
fn the_published_glyph_strips_are_unchanged() {
    let mut cart_pole = CartPoleEnv::new(
        CartPoleConfig::default()
            .with_seed(11)
            .with_render_mode(RenderMode::Text),
    )
    .unwrap();
    cart_pole
        .reset_with(
            ResetOptions::new().with_info(std::collections::BTreeMap::from([(
                "initial_state".to_string(),
                gymnasium_core::InfoValue::List(vec![
                    gymnasium_core::InfoValue::F64(0.0),
                    gymnasium_core::InfoValue::F64(0.0),
                    gymnasium_core::InfoValue::F64(0.0),
                    gymnasium_core::InfoValue::F64(0.0),
                ]),
            )])),
        )
        .unwrap();
    let text = text_of(cart_pole.render().unwrap());
    let strip = text.lines().nth(1).expect("CartPole draws a track strip");
    assert_eq!(strip.chars().count(), 33);
    assert_eq!(strip, "----------------C----------------");

    let mut mountain_car = MountainCarEnv::new(
        MountainCarConfig::default()
            .with_seed(4)
            .with_render_mode(RenderMode::Text),
    )
    .unwrap();
    mountain_car
        .reset_with(
            ResetOptions::new().with_info(std::collections::BTreeMap::from([(
                "initial_state".to_string(),
                gymnasium_core::InfoValue::List(vec![
                    gymnasium_core::InfoValue::F64(-1.2),
                    gymnasium_core::InfoValue::F64(0.0),
                ]),
            )])),
        )
        .unwrap();
    let text = text_of(mountain_car.render().unwrap());
    let strip = text.lines().nth(1).expect("MountainCar draws a hill strip");
    assert_eq!(strip.chars().count(), 41);
    assert!(
        strip.starts_with('C'),
        "the car sits at the left wall: {strip}"
    );
    assert_eq!(strip.matches('G').count(), 1, "the goal is marked once");
}

/// Gymnasium rotates the rod counterclockwise by `theta` from upright, so a positive angle puts
/// the bob left of the pivot, in the scene and in the text strip alike.
#[test]
fn a_positive_pendulum_angle_puts_the_bob_on_the_left() {
    let mut pendulum = PendulumEnv::new(
        PendulumConfig::default()
            .with_seed(7)
            .with_render_mode(RenderMode::Scene),
    )
    .unwrap();
    pendulum
        .reset_with(
            ResetOptions::new().with_info(std::collections::BTreeMap::from([(
                "initial_state".to_string(),
                gymnasium_core::InfoValue::List(vec![
                    gymnasium_core::InfoValue::F64(0.5),
                    gymnasium_core::InfoValue::F64(0.0),
                ]),
            )])),
        )
        .unwrap();
    let scene = scene_of(pendulum.render().unwrap());
    let Some(Primitive::Line { x2, y2, .. }) = scene.primitives.first() else {
        panic!("the rod is the first primitive: {scene:?}");
    };
    assert!(*x2 < 0.0 && *y2 > 0.0, "tip at ({x2}, {y2})");

    let text = text_of(
        PendulumEnv::new(
            PendulumConfig::default()
                .with_seed(7)
                .with_render_mode(RenderMode::Text),
        )
        .and_then(|mut env| {
            env.reset_with(
                ResetOptions::new().with_info(std::collections::BTreeMap::from([(
                    "initial_state".to_string(),
                    gymnasium_core::InfoValue::List(vec![
                        gymnasium_core::InfoValue::F64(0.5),
                        gymnasium_core::InfoValue::F64(0.0),
                    ]),
                )])),
            )?;
            env.render()
        })
        .unwrap(),
    );
    let strip = text.lines().nth(1).unwrap();
    let bob = strip.find('O').unwrap();
    assert!(bob < strip.len() / 2, "{strip}");
}

/// The three glyph strips, pinned so they stay byte-stable. Each keeps
/// the labelled first line above it, so a reader who wants numbers still has them.
#[test]
fn the_new_glyph_strips_are_pinned() {
    let mut pendulum = PendulumEnv::new(
        PendulumConfig::default()
            .with_seed(7)
            .with_render_mode(RenderMode::Text),
    )
    .unwrap();
    pendulum
        .reset_with(
            ResetOptions::new().with_info(std::collections::BTreeMap::from([(
                "initial_state".to_string(),
                gymnasium_core::InfoValue::List(vec![
                    gymnasium_core::InfoValue::F64(0.0),
                    gymnasium_core::InfoValue::F64(0.0),
                ]),
            )])),
        )
        .unwrap();
    let text = text_of(pendulum.render().unwrap());
    let mut lines = text.lines();
    assert!(lines.next().unwrap().starts_with("Pendulum theta="));
    assert_eq!(lines.next().unwrap(), "................O................");

    let mut acrobot = AcrobotEnv::new(
        AcrobotConfig::default()
            .with_seed(7)
            .with_render_mode(RenderMode::Text),
    )
    .unwrap();
    acrobot
        .reset_with(
            ResetOptions::new().with_info(std::collections::BTreeMap::from([(
                "initial_state".to_string(),
                gymnasium_core::InfoValue::List(vec![
                    gymnasium_core::InfoValue::F64(0.0),
                    gymnasium_core::InfoValue::F64(0.0),
                    gymnasium_core::InfoValue::F64(0.0),
                    gymnasium_core::InfoValue::F64(0.0),
                ]),
            )])),
        )
        .unwrap();
    let text = text_of(acrobot.render().unwrap());
    let mut lines = text.lines();
    assert!(lines.next().unwrap().starts_with("Acrobot theta1="));
    // Hanging straight down is the lowest the end effector goes: the far left of the strip.
    assert_eq!(lines.next().unwrap(), "E................................");

    let mut point_mass = PointMassEnv::new(
        PointMassConfig::default()
            .with_seed(7)
            .with_render_mode(RenderMode::Text),
    )
    .unwrap();
    point_mass
        .reset_with(
            ResetOptions::new().with_info(std::collections::BTreeMap::from([(
                "initial_state".to_string(),
                gymnasium_core::InfoValue::List(vec![
                    gymnasium_core::InfoValue::F64(0.0),
                    gymnasium_core::InfoValue::F64(0.0),
                    gymnasium_core::InfoValue::F64(0.0),
                    gymnasium_core::InfoValue::F64(0.0),
                ]),
            )])),
        )
        .unwrap();
    let text = text_of(point_mass.render().unwrap());
    let mut lines = text.lines();
    assert!(lines.next().unwrap().starts_with("PointMass x="));
    // The body sits on the goal, and the body wins the collision.
    assert_eq!(lines.next().unwrap(), "................o................");
}
