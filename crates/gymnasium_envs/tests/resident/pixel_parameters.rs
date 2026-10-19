//! Independent CartPole and Flappy witnesses for the resident parameter ABI.
//!
//! These tests deliberately calculate the expected f32 transition or reset value outside the
//! environment implementation.  A default-only trajectory cannot distinguish a parameter row
//! from a baked kernel literal; a changed field plus an independent oracle can.

use super::Rt;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::{CubeClBuffer, EnvParams};
use gymnasium_envs::classic_control::cart_pole_params::{
    CART_POLE_PARAM_COUNT, CartPoleParams, IDX_FORCE_MAG, IDX_GRAVITY, IDX_LENGTH, IDX_MASS_CART,
    IDX_MASS_POLE, IDX_RESET_HIGH, IDX_RESET_LOW, IDX_SUTTON_BARTO_REWARD, IDX_TAU,
    IDX_THETA_THRESHOLD_RADIANS, IDX_X_THRESHOLD,
};
use gymnasium_envs::classic_control::flappy_params::{
    FLAPPY_PARAM_COUNT, FlappyParams, IDX_FLAP_VELOCITY, IDX_GAP_DRAW_LOW, IDX_GAP_DRAW_SPAN,
    IDX_GAP_HALF_HEIGHT, IDX_GRAVITY as FLAPPY_IDX_GRAVITY, IDX_SCROLL_SPEED,
};
use gymnasium_envs::{DeviceStep, ResidentCartPole, ResidentFlappy, ResidentPixelEnv};

type Dev = <Rt as Runtime>::Device;
type Lease = CubeClBuffer<Rt>;
type CartPole = ResidentCartPole<Rt>;
type Flappy = ResidentFlappy<Rt>;

fn device() -> Dev {
    Dev::default()
}

fn client() -> Client {
    Rt::client(&device())
}

fn read_f32(handle: Handle) -> Vec<f32> {
    f32::from_bytes(&client().read_one_unchecked(handle)).to_vec()
}

fn read_u32(handle: Handle) -> Vec<u32> {
    u32::from_bytes(&client().read_one_unchecked(handle)).to_vec()
}

fn read_buffer(buffer: Lease) -> Vec<f32> {
    read_f32(buffer.into_handle())
}

fn read_step(step: &DeviceStep<Rt>) -> StepSnapshot {
    let signals = read_signals(step);
    StepSnapshot {
        observation: read_buffer(step.observation_buffer().expect("step observation")),
        reward: signals.reward,
        terminated: signals.terminated,
        first: signals.first,
    }
}

fn read_signals(step: &DeviceStep<Rt>) -> Signals {
    Signals {
        reward: read_buffer(step.reward_buffer().expect("step reward")),
        terminated: read_u32(
            step.terminated_buffer()
                .expect("step terminated")
                .into_handle(),
        ),
        first: read_u32(step.first_buffer().expect("step first").into_handle()),
    }
}

#[derive(Debug)]
struct Signals {
    reward: Vec<f32>,
    terminated: Vec<u32>,
    first: Vec<u32>,
}

#[derive(Debug)]
struct StepSnapshot {
    observation: Vec<f32>,
    reward: Vec<f32>,
    terminated: Vec<u32>,
    first: Vec<u32>,
}

fn assert_close(actual: &[f32], expected: &[f32], epsilon: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= epsilon,
            "{label}[{index}]: got {got}, want {want}"
        );
    }
}

fn fold_seed(seed: u64) -> u32 {
    (seed as u32) ^ ((seed >> 32) as u32).wrapping_mul(0x9E37_79B9)
}

fn hash_draw(counter: u32, low: f32, span: f32) -> f32 {
    let mut h = counter;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    let masked = h & 0x00FF_FFFF;
    low + (masked as f32 / 16_777_216.0) * span
}

fn cart_reset_reference(params: CartPoleParams, seed: u64, lane: u32) -> [f32; 4] {
    let base = fold_seed(seed) ^ lane.wrapping_mul(2_654_435_761);
    let low = params.reset_low as f32;
    let span = (params.reset_high - params.reset_low) as f32;
    [
        hash_draw(base ^ 1, low, span),
        hash_draw(base ^ 2, low, span),
        hash_draw(base ^ 3, low, span),
        hash_draw(base ^ 4, low, span),
    ]
}

fn flappy_reset_reference(params: FlappyParams, seed: u64, lane: u32) -> [f32; 4] {
    let base = fold_seed(seed) ^ lane.wrapping_mul(2_654_435_761);
    [
        8.0,
        0.0,
        16.0,
        hash_draw(
            base ^ 5,
            params.gap_draw_low as f32,
            params.gap_draw_span as f32,
        ),
    ]
}

fn cart_step_reference(params: CartPoleParams, state: [f32; 4], action: u32) -> [f32; 4] {
    let gravity = params.gravity as f32;
    let mass_cart = params.mass_cart as f32;
    let mass_pole = params.mass_pole as f32;
    let length = params.length as f32;
    let force_mag = params.force_mag as f32;
    let tau = params.tau as f32;
    let force = if action == 1 { force_mag } else { -force_mag };
    let costheta = state[2].cos();
    let sintheta = state[2].sin();
    let total_mass = mass_cart + mass_pole;
    let polemass_length = mass_pole * length;
    let temp = (force + polemass_length * state[3] * state[3] * sintheta) / total_mass;
    let thetaacc = (gravity * sintheta - costheta * temp)
        / (length * (4.0 / 3.0 - mass_pole * costheta * costheta / total_mass));
    let xacc = temp - polemass_length * thetaacc * costheta / total_mass;
    [
        state[0] + tau * state[1],
        state[1] + tau * xacc,
        state[2] + tau * state[3],
        state[3] + tau * thetaacc,
    ]
}

#[allow(
    clippy::manual_range_contains,
    reason = "ordered comparisons preserve the kernel oracle's NaN behavior"
)]
fn flappy_step_reference(params: FlappyParams, state: [f32; 4], action: u32) -> ([f32; 4], u32) {
    let vy = if action == 1 {
        params.flap_velocity as f32
    } else {
        state[1] + params.gravity as f32
    };
    let ny = state[0] + vy;
    let npx = state[2] - params.scroll_speed as f32;
    let rpx = if npx < 0.0 { 16.0 } else { npx };
    let in_x = (rpx - 4.0).abs() < 1.5;
    let outside_gap = ny < state[3] - params.gap_half_height as f32
        || ny > state[3] + params.gap_half_height as f32;
    // Ordered comparisons intentionally leave NaN unclassified, matching the kernel.
    let outside_world = ny < 0.0 || ny > 16.0;
    let crashed = (in_x && outside_gap) || outside_world;
    ([ny, vy, rpx, state[3]], u32::from(crashed))
}

fn cart_env(params: CartPoleParams, seed: u64, lanes: usize) -> CartPole {
    CartPole::try_new_with_params_on(lanes, seed, params, device()).expect("resident CartPole")
}

fn flappy_env(params: FlappyParams, seed: u64, lanes: usize) -> Flappy {
    Flappy::try_new_with_params_on(lanes, seed, params, device()).expect("resident Flappy")
}

fn cart_reset_obs(params: CartPoleParams, seed: u64) -> Vec<f32> {
    let mut env = cart_env(params, seed, 1);
    env.try_reset_device().expect("CartPole reset");
    read_buffer(env.obs_packed_buffer().expect("CartPole observation"))
}

#[test]
fn cartpole_and_flappy_owner_rows_match_schema_order_and_f32_transport() {
    let cart = CartPoleParams {
        gravity: 7.25,
        mass_cart: 1.75,
        mass_pole: 0.35,
        length: 0.8,
        force_mag: 17.0,
        reset_low: -0.12,
        reset_high: 0.18,
        sutton_barto_reward: true,
        tau: CartPoleParams::defaults().tau,
        x_threshold: CartPoleParams::defaults().x_threshold,
        theta_threshold_radians: CartPoleParams::defaults().theta_threshold_radians,
    };
    let cart_values = cart.to_values();
    assert_eq!(cart_values.len(), CART_POLE_PARAM_COUNT);
    assert_eq!(
        CartPoleParams::schema().fields().len(),
        CART_POLE_PARAM_COUNT
    );
    for (index, name) in [
        "gravity",
        "mass_cart",
        "mass_pole",
        "length",
        "force_mag",
        "reset_low",
        "reset_high",
        "sutton_barto_reward",
        "tau",
        "x_threshold",
        "theta_threshold_radians",
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(CartPoleParams::schema().fields()[index].name, name);
    }
    assert_eq!(IDX_GRAVITY, 0);
    assert_eq!(IDX_MASS_CART, 1);
    assert_eq!(IDX_MASS_POLE, 2);
    assert_eq!(IDX_LENGTH, 3);
    assert_eq!(IDX_FORCE_MAG, 4);
    assert_eq!(IDX_RESET_LOW, 5);
    assert_eq!(IDX_RESET_HIGH, 6);
    assert_eq!(IDX_SUTTON_BARTO_REWARD, 7);
    assert_eq!(IDX_TAU, 8);
    assert_eq!(IDX_X_THRESHOLD, 9);
    assert_eq!(IDX_THETA_THRESHOLD_RADIANS, 10);
    assert_eq!(
        cart.to_f32_values(),
        cart_values
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>()
    );

    let flappy = FlappyParams {
        gravity: 1.25,
        flap_velocity: -3.75,
        scroll_speed: 2.5,
        gap_half_height: 2.25,
        gap_draw_low: 5.0,
        gap_draw_span: 7.0,
    };
    let flappy_values = flappy.to_values();
    assert_eq!(flappy_values.len(), FLAPPY_PARAM_COUNT);
    assert_eq!(FlappyParams::schema().fields().len(), FLAPPY_PARAM_COUNT);
    for (index, name) in [
        "gravity",
        "flap_velocity",
        "scroll_speed",
        "gap_half_height",
        "gap_draw_low",
        "gap_draw_span",
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(FlappyParams::schema().fields()[index].name, name);
    }
    assert_eq!(FLAPPY_IDX_GRAVITY, 0);
    assert_eq!(IDX_FLAP_VELOCITY, 1);
    assert_eq!(IDX_SCROLL_SPEED, 2);
    assert_eq!(IDX_GAP_HALF_HEIGHT, 3);
    assert_eq!(IDX_GAP_DRAW_LOW, 4);
    assert_eq!(IDX_GAP_DRAW_SPAN, 5);
    assert_eq!(
        flappy.to_f32_values(),
        flappy_values
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>()
    );
}

#[test]
fn cartpole_static_fields_are_rejected_at_construction_and_setter() {
    let defaults = CartPoleParams::defaults();
    for (label, changed) in [
        (
            "tau",
            CartPoleParams {
                tau: 0.03,
                ..defaults
            },
        ),
        (
            "x_threshold",
            CartPoleParams {
                x_threshold: 3.0,
                ..defaults
            },
        ),
        (
            "theta_threshold_radians",
            CartPoleParams {
                theta_threshold_radians: 0.3,
                ..defaults
            },
        ),
    ] {
        let error = match CartPole::try_new_with_params_on(1, 7, changed, device()) {
            Ok(_) => {
                panic!("{label}: changed static CartPole field must be refused at construction")
            }
            Err(error) => error.to_string(),
        };
        assert!(error.contains("static"), "{label}: {error}");

        let mut env = cart_env(defaults, 7, 1);
        let error = env
            .set_params(changed)
            .expect_err("changed static CartPole field must be refused by setter")
            .to_string();
        assert!(error.contains("static"), "{label}: {error}");
        env.try_reset_device()
            .expect("refused setter leaves env usable");
    }
}

#[test]
fn cartpole_dynamic_physics_fields_match_an_independent_f32_step() {
    let mut defaults = CartPoleParams::defaults();
    // A narrow nonzero reset range gives a deterministic, non-degenerate angle and velocity while
    // remaining inside both published failure thresholds.
    defaults.reset_low = 0.1;
    defaults.reset_high = 0.101;
    let fields = [
        (
            "gravity",
            CartPoleParams {
                gravity: 17.0,
                ..defaults
            },
        ),
        (
            "mass_cart",
            CartPoleParams {
                mass_cart: 2.5,
                ..defaults
            },
        ),
        (
            "mass_pole",
            CartPoleParams {
                mass_pole: 0.35,
                ..defaults
            },
        ),
        (
            "length",
            CartPoleParams {
                length: 0.8,
                ..defaults
            },
        ),
        (
            "force_mag",
            CartPoleParams {
                force_mag: 17.0,
                ..defaults
            },
        ),
    ];

    for (label, params) in fields {
        let mut env = cart_env(params, 101, 1);
        env.try_reset_device().expect("CartPole reset");
        let state = read_buffer(env.obs_packed_buffer().expect("CartPole reset state"));
        let state: [f32; 4] = state.try_into().expect("one CartPole lane");
        let step = env.step_host_actions(&[1]).expect("CartPole live step");
        let signals = read_signals(&step);
        let actual = read_buffer(env.obs_packed_buffer().expect("CartPole live state"));
        let expected = cart_step_reference(params, state, 1);
        assert_close(
            &actual,
            &expected,
            3.0e-5,
            &format!("CartPole {label} physics"),
        );
        assert_eq!(
            signals.terminated,
            vec![0],
            "CartPole {label} should remain live"
        );
        assert_eq!(signals.reward, vec![1.0], "CartPole {label} reward");
        assert_eq!(signals.first, vec![0], "CartPole {label} first");
    }
}

#[test]
fn cartpole_reset_low_and_high_match_the_independent_hash_oracle() {
    let defaults = CartPoleParams::defaults();
    let seed = 31337;
    for (label, params) in [
        (
            "reset_low",
            CartPoleParams {
                reset_low: -0.12,
                ..defaults
            },
        ),
        (
            "reset_high",
            CartPoleParams {
                reset_high: 0.12,
                ..defaults
            },
        ),
    ] {
        let actual = cart_reset_obs(params, seed);
        let expected = cart_reset_reference(params, seed, 0);
        assert_close(
            &actual,
            &expected,
            2.0e-6,
            &format!("CartPole {label} reset"),
        );
    }
}

#[test]
fn cartpole_sutton_barto_reward_field_changes_terminal_reward() {
    let common = CartPoleParams {
        reset_low: 0.2,
        reset_high: 0.201,
        force_mag: 1_000.0,
        ..CartPoleParams::defaults()
    };
    let mut ordinary = cart_env(common, 77, 1);
    let mut sutton = cart_env(
        CartPoleParams {
            sutton_barto_reward: true,
            ..common
        },
        77,
        1,
    );
    ordinary.try_reset_device().expect("ordinary reset");
    sutton.try_reset_device().expect("Sutton-Barto reset");
    let first_ordinary = read_step(&ordinary.step_host_actions(&[1]).expect("ordinary step"));
    let first_sutton = read_step(&sutton.step_host_actions(&[1]).expect("Sutton-Barto step"));
    assert_eq!(first_ordinary.terminated, vec![0]);
    assert_eq!(first_sutton.terminated, vec![0]);
    let second_ordinary = read_step(&ordinary.step_host_actions(&[1]).expect("ordinary step"));
    let second_sutton = read_step(&sutton.step_host_actions(&[1]).expect("Sutton-Barto step"));
    assert_eq!(second_ordinary.terminated, vec![1]);
    assert_eq!(second_sutton.terminated, vec![1]);
    assert_eq!(second_ordinary.reward, vec![1.0]);
    assert_eq!(second_sutton.reward, vec![-1.0]);
}

#[test]
fn flappy_dynamic_physics_fields_match_an_independent_f32_step() {
    let mut defaults = FlappyParams::defaults();
    // Pin the gap so every expected first live transition is away from a collision and has a
    // known gap centre.  Zero span is valid and keeps this test about the selected field.
    defaults.gap_draw_low = 8.0;
    defaults.gap_draw_span = 0.0;
    let fields = [
        (
            "gravity",
            0,
            FlappyParams {
                gravity: 1.25,
                ..defaults
            },
        ),
        (
            "flap_velocity",
            1,
            FlappyParams {
                flap_velocity: -4.0,
                ..defaults
            },
        ),
        (
            "scroll_speed",
            0,
            FlappyParams {
                scroll_speed: 4.0,
                ..defaults
            },
        ),
    ];
    for (label, action, params) in fields {
        let mut env = flappy_env(params, 202, 1);
        env.try_reset_device().expect("Flappy reset");
        let step = env.step_host_actions(&[action]).expect("Flappy live step");
        let snapshot = read_step(&step);
        let (expected_state, expected_terminated) =
            flappy_step_reference(params, [8.0, 0.0, 16.0, 8.0], action);
        assert_close(
            &snapshot.observation,
            &flappy_pixels(expected_state, params.gap_half_height as f32),
            0.0,
            &format!("Flappy {label} physics"),
        );
        assert_eq!(
            snapshot.terminated,
            vec![expected_terminated],
            "Flappy {label} should remain live"
        );
        assert_eq!(snapshot.reward, vec![1.0], "Flappy {label} reward");
        assert_eq!(snapshot.first, vec![0], "Flappy {label} first");
    }
}

#[test]
fn flappy_gap_draw_low_and_span_match_the_independent_hash_oracle() {
    let defaults = FlappyParams::defaults();
    let seed = 4242;
    for (label, params) in [
        (
            "gap_draw_low",
            FlappyParams {
                gap_draw_low: 6.0,
                ..defaults
            },
        ),
        (
            "gap_draw_span",
            FlappyParams {
                gap_draw_span: 6.0,
                ..defaults
            },
        ),
    ] {
        let expected = flappy_reset_reference(params, seed, 0);
        let mut env = flappy_env(params, seed, 1);
        env.try_reset_device().expect("Flappy reset");
        // A first no-op live transition carries the reset state into the pixel output.  The
        // render oracle below also checks that the lane's reset gap reaches the renderer.
        let step = env.step_host_actions(&[0]).expect("Flappy live step");
        let actual = read_step(&step);
        let (expected_state, expected_terminated) = flappy_step_reference(params, expected, 0);
        assert_eq!(
            actual.observation,
            flappy_pixels(expected_state, params.gap_half_height as f32),
            "{label}: reset gap must reach the pixel renderer"
        );
        assert_eq!(
            actual.terminated,
            vec![expected_terminated],
            "{label}: reset state must be live"
        );
    }
}

#[test]
fn flappy_gap_half_height_controls_collision_and_matches_the_pixel_oracle() {
    let common = FlappyParams {
        gravity: 0.5,
        scroll_speed: 12.5,
        gap_draw_low: 8.0,
        gap_draw_span: 0.0,
        ..FlappyParams::defaults()
    };
    let mut narrow = flappy_env(
        FlappyParams {
            gap_half_height: 0.1,
            ..common
        },
        919,
        1,
    );
    let mut wide = flappy_env(
        FlappyParams {
            gap_half_height: 2.0,
            ..common
        },
        919,
        1,
    );
    narrow.try_reset_device().expect("narrow Flappy reset");
    wide.try_reset_device().expect("wide Flappy reset");
    let narrow_step = narrow.step_host_actions(&[0]).expect("narrow Flappy step");
    let wide_step = wide.step_host_actions(&[0]).expect("wide Flappy step");
    let narrow_snapshot = read_step(&narrow_step);
    let wide_snapshot = read_step(&wide_step);
    let expected_state = [8.5, 0.5, 3.5, 8.0];
    assert_eq!(
        narrow_snapshot.observation,
        flappy_pixels(expected_state, 0.1),
        "narrow state render"
    );
    assert_eq!(
        wide_snapshot.observation,
        flappy_pixels(expected_state, 2.0),
        "wide state render"
    );
    assert_eq!(
        narrow_snapshot.terminated,
        vec![1],
        "narrow gap must collide"
    );
    assert_eq!(
        wide_snapshot.terminated,
        vec![0],
        "wide gap must clear the pipe"
    );

    let narrow_pixels = read_buffer(narrow.render_packed_buffer().expect("narrow render"));
    let wide_pixels = read_buffer(wide.render_packed_buffer().expect("wide render"));
    assert_eq!(narrow_pixels, flappy_pixels([8.5, 0.5, 3.5, 8.0], 0.1));
    assert_eq!(wide_pixels, flappy_pixels([8.5, 0.5, 3.5, 8.0], 2.0));
    assert_ne!(
        narrow_pixels, wide_pixels,
        "gap height must reach the renderer"
    );
}

fn flappy_pixels(state: [f32; 4], gap_half_height: f32) -> Vec<f32> {
    let mut pixels = Vec::with_capacity(16 * 16);
    for row in 0..16 {
        for col in 0..16 {
            let bird = (col as f32 - 4.0).abs() < 1.5 && (row as f32 - state[0]).abs() < 1.5;
            let in_gap = row as f32 >= state[3] - gap_half_height
                && row as f32 <= state[3] + gap_half_height;
            let pipe = (col as f32 - state[2]).abs() < 1.5 && !in_gap;
            pixels.push(if bird || pipe { 1.0 } else { 0.0 });
        }
    }
    pixels
}

#[test]
fn batched_cartpole_update_is_lane_local_and_retains_the_old_observation_lease() {
    const LANES: usize = 3;
    let defaults = CartPoleParams::defaults();
    let mut env = cart_env(defaults, 700, LANES);
    env.try_reset_device().expect("CartPole reset");
    let retained_step = env.step_host_actions(&[1; LANES]).expect("CartPole step");
    let retained = retained_step
        .observation_buffer()
        .expect("retained observation");
    let retained_values = read_buffer(retained.clone());

    let changed = CartPoleParams {
        gravity: 30.0,
        ..defaults
    };
    let changed_again = CartPoleParams {
        force_mag: 17.0,
        ..defaults
    };
    env.set_lanes_params(&[(1, changed), (2, changed_again)])
        .expect("selected CartPole lane update");

    let mut control = cart_env(defaults, 700, LANES);
    control.try_reset_device().expect("control CartPole reset");
    let _ = control
        .step_host_actions(&[1; LANES])
        .expect("control first step");
    let _ = env.step_host_actions(&[1; LANES]).expect("updated step");
    let actual = read_buffer(env.obs_packed_buffer().expect("updated CartPole state"));
    let _ = control
        .step_host_actions(&[1; LANES])
        .expect("control step");
    let expected = read_buffer(control.obs_packed_buffer().expect("control CartPole state"));
    assert_eq!(actual[0..4], expected[0..4]);
    assert_ne!(actual[4..8], expected[4..8]);
    assert_ne!(actual[8..12], expected[8..12]);
    assert_eq!(
        read_buffer(retained),
        retained_values,
        "old lease contents changed"
    );
}

#[test]
fn batched_flappy_update_is_lane_local_and_retains_the_old_observation_lease() {
    const LANES: usize = 3;
    let defaults = FlappyParams::defaults();
    let mut env = flappy_env(defaults, 701, LANES);
    env.try_reset_device().expect("Flappy reset");
    let retained_step = env.step_host_actions(&[0; LANES]).expect("Flappy step");
    let retained = retained_step
        .observation_buffer()
        .expect("retained observation");
    let retained_values = read_buffer(retained.clone());

    let changed = FlappyParams {
        gravity: 1.5,
        ..defaults
    };
    let changed_again = FlappyParams {
        gravity: 2.0,
        ..defaults
    };
    env.set_lanes_params(&[(1, changed), (2, changed_again)])
        .expect("selected Flappy lane update");

    let mut control = flappy_env(defaults, 701, LANES);
    control.try_reset_device().expect("control Flappy reset");
    let _ = control
        .step_host_actions(&[0; LANES])
        .expect("control first step");
    let actual = read_step(&env.step_host_actions(&[0; LANES]).expect("updated step"));
    let expected = read_step(
        &control
            .step_host_actions(&[0; LANES])
            .expect("control step"),
    );
    let lane_pixels = Flappy::RENDER_C * Flappy::RENDER_H * Flappy::RENDER_W;
    assert_eq!(
        actual.observation[0..lane_pixels],
        expected.observation[0..lane_pixels]
    );
    assert_ne!(
        actual.observation[lane_pixels..2 * lane_pixels],
        expected.observation[lane_pixels..2 * lane_pixels]
    );
    assert_ne!(
        actual.observation[2 * lane_pixels..3 * lane_pixels],
        expected.observation[2 * lane_pixels..3 * lane_pixels]
    );
    assert_eq!(
        read_buffer(retained),
        retained_values,
        "old lease contents changed"
    );
}

#[test]
fn cartpole_late_batch_failures_are_atomic_for_static_domain_index_and_duplicate() {
    let defaults = CartPoleParams::defaults();
    let candidate = CartPoleParams {
        gravity: 30.0,
        ..defaults
    };
    let cases = [
        (
            "static",
            vec![
                (1, candidate),
                (
                    2,
                    CartPoleParams {
                        tau: 0.03,
                        ..defaults
                    },
                ),
            ],
        ),
        (
            "domain",
            vec![
                (1, candidate),
                (
                    2,
                    CartPoleParams {
                        gravity: -1.0,
                        ..defaults
                    },
                ),
            ],
        ),
        ("index", vec![(1, candidate), (3, defaults)]),
        ("duplicate", vec![(1, candidate), (1, defaults)]),
    ];
    for (label, updates) in cases {
        let mut env = cart_env(defaults, 710, 3);
        let mut control = cart_env(defaults, 710, 3);
        env.try_reset_device().expect("CartPole reset");
        control.try_reset_device().expect("control reset");
        let error = env
            .set_lanes_params(&updates)
            .expect_err("late-invalid CartPole batch must be rejected")
            .to_string();
        let marker = match label {
            "static" => "static",
            "domain" => "outside",
            "index" => "out of range",
            "duplicate" => "duplicate",
            _ => unreachable!("unexpected CartPole batch case"),
        };
        assert!(
            error.contains(marker),
            "{label}: expected {marker}, got {error}"
        );
        let actual = read_step(&env.step_host_actions(&[1, 1, 1]).expect("post-error step"));
        let expected = read_step(
            &control
                .step_host_actions(&[1, 1, 1])
                .expect("control post-error step"),
        );
        assert_eq!(
            actual.observation, expected.observation,
            "{label}: state changed"
        );
        assert_eq!(actual.reward, expected.reward, "{label}: reward changed");
        assert_eq!(
            actual.terminated, expected.terminated,
            "{label}: termination changed"
        );
    }
}

#[test]
fn flappy_late_batch_failures_are_atomic_for_cross_field_index_and_duplicate() {
    let defaults = FlappyParams::defaults();
    let candidate = FlappyParams {
        gravity: 1.5,
        ..defaults
    };
    let invalid_cross_field = FlappyParams {
        gap_draw_low: 12.0,
        gap_draw_span: 5.0,
        ..defaults
    };
    let cases = [
        (
            "cross-field",
            vec![(1, candidate), (2, invalid_cross_field)],
        ),
        ("index", vec![(1, candidate), (3, defaults)]),
        ("duplicate", vec![(1, candidate), (1, defaults)]),
    ];
    for (label, updates) in cases {
        let mut env = flappy_env(defaults, 711, 3);
        let mut control = flappy_env(defaults, 711, 3);
        env.try_reset_device().expect("Flappy reset");
        control.try_reset_device().expect("control reset");
        let error = env
            .set_lanes_params(&updates)
            .expect_err("late-invalid Flappy batch must be rejected")
            .to_string();
        let marker = match label {
            "cross-field" => "outside",
            "index" => "out of range",
            "duplicate" => "duplicate",
            _ => unreachable!("unexpected Flappy batch case"),
        };
        assert!(
            error.contains(marker),
            "{label}: expected {marker}, got {error}"
        );
        let actual = read_step(&env.step_host_actions(&[0, 0, 0]).expect("post-error step"));
        let expected = read_step(
            &control
                .step_host_actions(&[0, 0, 0])
                .expect("control post-error step"),
        );
        assert_eq!(
            actual.observation, expected.observation,
            "{label}: state changed"
        );
        assert_eq!(actual.reward, expected.reward, "{label}: reward changed");
        assert_eq!(
            actual.terminated, expected.terminated,
            "{label}: termination changed"
        );
    }
}
