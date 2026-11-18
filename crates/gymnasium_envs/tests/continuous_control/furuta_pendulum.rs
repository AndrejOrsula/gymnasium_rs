//! Independent mechanics and controllability checks for native FurutaPendulum.

use std::array;
use std::f64::consts::PI;

use gymnasium_core::{Env, EnvParams, Space};
use gymnasium_envs::{
    FURUTA_PENDULUM_MAX_EPISODE_STEPS, FurutaPendulumConfig, FurutaPendulumEnv,
    FurutaPendulumParams, FurutaPendulumState,
};

use super::lqr;
use super::lqr::Matrix;

fn env_at(params: FurutaPendulumParams, state: FurutaPendulumState) -> FurutaPendulumEnv {
    let mut env = FurutaPendulumEnv::new(
        FurutaPendulumConfig::default()
            .with_params(params)
            .with_initial_state(state),
    )
    .expect("valid FurutaPendulum fixture");
    env.reset().expect("reset FurutaPendulum fixture");
    env
}

fn step(env: &mut FurutaPendulumEnv, voltage: f32) -> FurutaPendulumState {
    env.step(FurutaPendulumEnv::action(voltage).expect("action"))
        .expect("step");
    env.state().expect("state after step")
}

type Vec3 = [f64; 3];

/// World position of the point a distance `s` along the pendulum from its hinge.
fn pendulum_point(r: f64, s: f64, theta: f64, alpha: f64) -> Vec3 {
    let radial = [theta.cos(), theta.sin(), 0.0];
    let tangent = [-theta.sin(), theta.cos(), 0.0];
    [
        r * radial[0] + s * alpha.sin() * tangent[0],
        r * radial[1] + s * alpha.sin() * tangent[1],
        s * alpha.cos(),
    ]
}

/// Energy and vertical angular momentum of both rods, by midpoint quadrature over 400 elements
/// per rod with each element's velocity from central differences of its position. Nothing here
/// uses the environment's mass matrix.
fn invariants(params: &FurutaPendulumParams, s: FurutaPendulumState) -> (f64, f64) {
    const ELEMENTS: usize = 400;
    const H: f64 = 1.0e-6;
    let r = params.arm_length;
    let mut kinetic = 0.0;
    let mut potential = 0.0;
    let mut momentum = 0.0;
    let arm_element = params.arm_mass / ELEMENTS as f64;
    let pendulum_element = params.pendulum_mass / ELEMENTS as f64;
    for index in 0..ELEMENTS {
        let fraction = (index as f64 + 0.5) / ELEMENTS as f64;
        // Arm element: a point at radius `fraction * r` turning at theta_dot.
        let radius = fraction * r;
        let speed = radius * s.theta_dot;
        kinetic += 0.5 * arm_element * speed * speed;
        momentum += arm_element * radius * radius * s.theta_dot;
        // Pendulum element.
        let along = fraction * params.pendulum_length;
        let position = pendulum_point(r, along, s.theta, s.alpha);
        let d_theta = |sign: f64| pendulum_point(r, along, s.theta + sign * H, s.alpha);
        let d_alpha = |sign: f64| pendulum_point(r, along, s.theta, s.alpha + sign * H);
        let (theta_plus, theta_minus) = (d_theta(1.0), d_theta(-1.0));
        let (alpha_plus, alpha_minus) = (d_alpha(1.0), d_alpha(-1.0));
        let velocity: Vec3 = array::from_fn(|axis| {
            (theta_plus[axis] - theta_minus[axis]) / (2.0 * H) * s.theta_dot
                + (alpha_plus[axis] - alpha_minus[axis]) / (2.0 * H) * s.alpha_dot
        });
        kinetic += 0.5 * pendulum_element * velocity.iter().map(|v| v * v).sum::<f64>();
        potential += pendulum_element * params.gravity * position[2];
        momentum += pendulum_element * (position[0] * velocity[1] - position[1] * velocity[0]);
    }
    (kinetic + potential, momentum)
}

fn lossless() -> FurutaPendulumParams {
    FurutaPendulumParams {
        arm_damping: 0.0,
        pendulum_damping: 0.0,
        // The smallest admitted motor constant at the largest resistance leaves back-EMF damping
        // of k^2 / R = 5e-8 N m s.
        motor_constant: 0.001,
        motor_resistance: 20.0,
        arm_angle_limit: 3.0,
        ..FurutaPendulumParams::default()
    }
}

/// Without friction the only external torque about the motor axis is the unpowered motor's
/// back-EMF, `-(k^2 / R) theta_dot`, so vertical angular momentum changes by exactly
/// `-(k^2 / R) * (theta - theta_0)` and energy by `-(k^2 / R) * integral(theta_dot^2 dt)`.
#[test]
fn unpowered_motion_balances_energy_and_vertical_angular_momentum_against_back_emf() {
    let params = lossless();
    let back_emf = params.motor_constant * params.motor_constant / params.motor_resistance;
    let start = FurutaPendulumState::new(0.0, 2.0, 1.5, -1.0);
    let mut env = env_at(params, start);
    let (energy_0, momentum_0) = invariants(&params, start);
    let mut state = start;
    let mut dissipated = 0.0;
    // Sixty decisions keep the arm inside its limit: a terminated episode absorbs and would
    // stop integrating.
    for _ in 0..60 {
        let previous = state;
        state = step(&mut env, 0.0);
        assert!(
            state.theta.abs() < params.arm_angle_limit,
            "the arm left its limit"
        );
        // Trapezoidal estimate of the back-EMF work over one decision interval.
        dissipated +=
            back_emf * 0.5 * (previous.theta_dot.powi(2) + state.theta_dot.powi(2)) * params.dt;
    }
    let (energy, momentum) = invariants(&params, state);
    let expected_momentum = momentum_0 - back_emf * (state.theta - start.theta);
    assert!(
        (momentum - expected_momentum).abs() <= 5.0e-6 * momentum_0.abs(),
        "momentum {momentum} vs balance {expected_momentum}"
    );
    assert!(
        (energy - (energy_0 - dissipated)).abs() <= 2.0e-7,
        "energy {energy} vs balance {}",
        energy_0 - dissipated
    );
    assert!(dissipated > 0.0);
}

#[test]
fn unpowered_motor_and_friction_only_dissipate_energy() {
    let params = FurutaPendulumParams {
        arm_angle_limit: 3.0,
        ..FurutaPendulumParams::default()
    };
    let start = FurutaPendulumState::new(0.0, 1.0, 3.0, -2.0);
    let mut env = env_at(params, start);
    let (mut previous, _) = invariants(&params, start);
    for index in 0..200 {
        let (energy, _) = invariants(&params, step(&mut env, 0.0));
        assert!(
            energy <= previous + 1.0e-9,
            "step {index}: energy rose from {previous} to {energy}"
        );
        previous = energy;
    }
}

#[test]
fn mirrored_state_and_action_produce_mirrored_transition() {
    let params = FurutaPendulumParams::default();
    let start = FurutaPendulumState::new(0.4, 2.5, -1.0, 3.0);
    let mirror = FurutaPendulumState::new(-0.4, -2.5, 1.0, -3.0);
    let mut a = env_at(params, start);
    let mut b = env_at(params, mirror);
    let ra = a
        .step(FurutaPendulumEnv::action(0.8).expect("action"))
        .expect("step");
    let rb = b
        .step(FurutaPendulumEnv::action(-0.8).expect("action"))
        .expect("step");
    let (sa, sb) = (a.state().expect("state"), b.state().expect("state"));
    for (lhs, rhs) in [
        (sa.theta, sb.theta),
        (sa.alpha, sb.alpha),
        (sa.theta_dot, sb.theta_dot),
        (sa.alpha_dot, sb.alpha_dot),
    ] {
        assert!((lhs + rhs).abs() <= 1.0e-12, "{lhs} vs {rhs}");
    }
    assert_eq!(ra.reward, rb.reward);
}

fn wrapped(alpha: f64) -> f64 {
    (alpha + PI).rem_euclid(2.0 * PI) - PI
}

fn upright_lqr(params: FurutaPendulumParams) -> Matrix {
    let one_step = |x: &[f64], u: &[f64]| {
        let mut probe = env_at(params, FurutaPendulumState::new(x[0], x[1], x[2], x[3]));
        let s = step(&mut probe, u[0] as f32);
        vec![s.theta, wrapped(s.alpha), s.theta_dot, s.alpha_dot]
    };
    let (a, b) = lqr::linearize(&one_step, &[0.0; 4], &[0.0], 1.0e-6);
    lqr::gain(&a, &b, &[5.0, 50.0, 0.1, 0.5], &[1.0])
}

/// An LQR designed on the linearized public step holds every probed near-upright state upright
/// for a whole registered episode, inside the arm limit and the declared voltage.
#[test]
fn lqr_on_the_linearized_step_stabilizes_the_catch_region() {
    let params = FurutaPendulumParams::default();
    let k = upright_lqr(params);
    for theta in [-0.5, 0.0, 0.5] {
        for alpha in [-0.2, 0.0, 0.2] {
            for alpha_dot in [-1.0, 0.0, 1.0] {
                let start = FurutaPendulumState::new(theta, alpha, 0.0, alpha_dot);
                let mut env = env_at(params, start);
                for index in 0..FURUTA_PENDULUM_MAX_EPISODE_STEPS {
                    let s = env.state().expect("state");
                    let u = lqr::control(
                        &k,
                        &[s.theta, wrapped(s.alpha), s.theta_dot, s.alpha_dot],
                        &[0.0; 4],
                        &[0.0],
                    );
                    let result = env
                        .step(FurutaPendulumEnv::action(u[0]).expect("action"))
                        .expect("step");
                    assert!(!result.terminated, "{start:?}: arm limit at step {index}");
                }
                let s = env.state().expect("final state");
                assert!(
                    wrapped(s.alpha).abs() < 1.0e-3 && s.theta.abs() < 1.0e-2,
                    "{start:?} ended at {s:?}"
                );
            }
        }
    }
}

/// A bounded energy pump (Astrom and Furuta 2000) with proportional arm centering hands over to
/// the upright LQR. The controller is hand-tuned, decides at the environment's 50 Hz and is not
/// optimal: the bar is that it swings up and holds the pendulum on most probed hanging resets
/// (14 of 16 when written) and never drives the arm past its limit.
#[test]
fn energy_swing_up_then_lqr_catch_swings_up_most_resets_inside_the_arm_limit() {
    const PUMP_GAIN: f64 = 300.0;
    const PUMP_LIMIT: f64 = 0.7;
    const ARM_CENTERING: f64 = 1.0;
    const CATCH: f64 = 0.25;
    const RELEASE: f64 = 0.8;
    let params = FurutaPendulumParams::default();
    let k = upright_lqr(params);
    let inertia = params.pendulum_mass * params.pendulum_length.powi(2) / 3.0;
    let weight = params.pendulum_mass * params.gravity * 0.5 * params.pendulum_length;
    let mut successes = 0;
    for seed in 0..16 {
        let mut env = FurutaPendulumEnv::new(FurutaPendulumConfig::default().with_seed(seed))
            .expect("seeded FurutaPendulum");
        env.reset().expect("reset");
        let mut balancing = false;
        let mut upright_steps = 0;
        for index in 0..FURUTA_PENDULUM_MAX_EPISODE_STEPS {
            let s = env.state().expect("state");
            let alpha = wrapped(s.alpha);
            balancing = alpha.abs() < if balancing { RELEASE } else { CATCH };
            let u = if balancing {
                lqr::control(
                    &k,
                    &[s.theta, alpha, s.theta_dot, s.alpha_dot],
                    &[0.0; 4],
                    &[0.0],
                )[0]
            } else {
                // Pendulum energy relative to upright; pumping drives it toward zero.
                let energy =
                    0.5 * inertia * s.alpha_dot * s.alpha_dot + weight * (alpha.cos() - 1.0);
                let pump = (PUMP_GAIN * energy * (s.alpha_dot * alpha.cos()).signum())
                    .clamp(-PUMP_LIMIT, PUMP_LIMIT);
                (pump - ARM_CENTERING * s.theta).clamp(-1.0, 1.0) as f32
            };
            let result = env
                .step(FurutaPendulumEnv::action(u).expect("action"))
                .expect("step");
            assert!(env.observation_space().contains(&result.observation));
            assert!(
                !result.terminated,
                "seed {seed}: arm left its limit at step {index}"
            );
            if wrapped(env.state().expect("state").alpha).abs() < 0.1 {
                upright_steps += 1;
            } else {
                upright_steps = 0;
            }
        }
        if upright_steps >= 150 {
            successes += 1;
        }
    }
    assert!(
        successes >= 12,
        "only {successes} of 16 resets swung up and held"
    );
}

#[test]
fn every_declared_parameter_endpoint_rolls_out_with_finite_in_space_observations() {
    let schema = FurutaPendulumParams::schema();
    let defaults = FurutaPendulumParams::default().to_values();
    for (index, field) in schema.fields().iter().enumerate() {
        for endpoint in [field.domain.0, field.domain.1] {
            let mut values = defaults.clone();
            values[index] = endpoint;
            let params = FurutaPendulumParams::from_values_checked(&values)
                .unwrap_or_else(|error| panic!("{} = {endpoint}: {error}", field.name));
            let mut env = FurutaPendulumEnv::new(
                FurutaPendulumConfig::default()
                    .with_params(params)
                    .with_seed(5),
            )
            .expect("endpoint environment");
            let reset = env.reset().expect("endpoint reset");
            assert!(env.observation_space().contains(&reset.observation));
            for step_index in 0..300 {
                let voltage = if step_index % 13 < 6 { 1.0 } else { -1.0 };
                let result = env
                    .step(FurutaPendulumEnv::action(voltage).expect("action"))
                    .expect("endpoint step");
                assert!(
                    env.observation_space().contains(&result.observation),
                    "{} = {endpoint}: step {step_index} left the observation space",
                    field.name
                );
                assert!(result.reward.is_finite());
                if result.terminated {
                    env.reset().expect("endpoint re-reset");
                }
            }
        }
    }
}

#[test]
fn every_corner_of_the_inertia_damping_and_motor_ranges_integrates() {
    // Single endpoints are safe; combinations of extremes (a light short arm on a strong,
    // low-resistance motor) make the back-EMF damping stiff, so the substep count must adapt.
    let corner_fields = [
        "arm_mass",
        "arm_length",
        "pendulum_mass",
        "pendulum_length",
        "arm_damping",
        "pendulum_damping",
        "motor_resistance",
        "motor_constant",
    ];
    let schema = FurutaPendulumParams::schema();
    let defaults = FurutaPendulumParams::default().to_values();
    for corner in 0..(1u32 << corner_fields.len()) {
        let mut values = defaults.clone();
        for (bit, name) in corner_fields.iter().enumerate() {
            let (index, field) = schema
                .fields()
                .iter()
                .enumerate()
                .find(|(_, field)| field.name == *name)
                .unwrap_or_else(|| panic!("{name} is a parameter"));
            values[index] = if corner & (1 << bit) == 0 {
                field.domain.0
            } else {
                field.domain.1
            };
        }
        let params = FurutaPendulumParams::from_values_checked(&values).expect("corner params");
        let mut env = FurutaPendulumEnv::new(
            FurutaPendulumConfig::default()
                .with_params(params)
                .with_seed(1),
        )
        .expect("corner environment");
        env.reset().expect("corner reset");
        for step_index in 0..40 {
            let voltage = if step_index % 7 < 3 { 1.0 } else { -1.0 };
            let result = env
                .step(FurutaPendulumEnv::action(voltage).expect("action"))
                .unwrap_or_else(|error| panic!("corner {corner:#010b}: {error}"));
            assert!(env.observation_space().contains(&result.observation));
            if result.terminated {
                env.reset().expect("corner re-reset");
            }
        }
    }
}
