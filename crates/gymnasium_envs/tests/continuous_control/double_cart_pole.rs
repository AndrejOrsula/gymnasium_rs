//! Independent mechanics, symmetry and controllability checks for native DoubleCartPole.

use std::f64::consts::PI;

use gymnasium_core::{Env, EnvParams, ResetOptions, Space};
use gymnasium_envs::{
    DoubleCartPoleConfig, DoubleCartPoleEnv, DoubleCartPoleParams, DoubleCartPoleState,
};

use super::lqr;

fn env_at(params: DoubleCartPoleParams, state: DoubleCartPoleState) -> DoubleCartPoleEnv {
    let mut env = DoubleCartPoleEnv::new(
        DoubleCartPoleConfig::default()
            .with_params(params)
            .with_initial_state(state),
    )
    .expect("valid DoubleCartPole fixture");
    env.reset().expect("reset DoubleCartPole fixture");
    env
}

fn step(env: &mut DoubleCartPoleEnv, force: f32) -> DoubleCartPoleState {
    env.step(DoubleCartPoleEnv::action(force).expect("action"))
        .expect("step");
    env.state().expect("state after step")
}

/// Total mechanical energy and horizontal momentum, computed from the rods' center-of-mass
/// kinematics rather than from the environment's mass-matrix coefficients.
fn invariants(params: &DoubleCartPoleParams, s: DoubleCartPoleState) -> (f64, f64) {
    let (big_l1, big_l2) = (params.length_1, params.length_2);
    let (m0, m1, m2) = (params.mass_cart, params.mass_pole_1, params.mass_pole_2);
    let v1 = (
        s.x_dot + 0.5 * big_l1 * s.theta_1.cos() * s.theta_1_dot,
        -0.5 * big_l1 * s.theta_1.sin() * s.theta_1_dot,
    );
    let v2 = (
        s.x_dot
            + big_l1 * s.theta_1.cos() * s.theta_1_dot
            + 0.5 * big_l2 * s.theta_2.cos() * s.theta_2_dot,
        -big_l1 * s.theta_1.sin() * s.theta_1_dot - 0.5 * big_l2 * s.theta_2.sin() * s.theta_2_dot,
    );
    let rod = |m: f64, l: f64, omega: f64| 0.5 * (m * l * l / 12.0) * omega * omega;
    let kinetic = 0.5 * m0 * s.x_dot * s.x_dot
        + 0.5 * m1 * (v1.0 * v1.0 + v1.1 * v1.1)
        + 0.5 * m2 * (v2.0 * v2.0 + v2.1 * v2.1)
        + rod(m1, big_l1, s.theta_1_dot)
        + rod(m2, big_l2, s.theta_2_dot);
    let height_1 = 0.5 * big_l1 * s.theta_1.cos();
    let height_2 = big_l1 * s.theta_1.cos() + 0.5 * big_l2 * s.theta_2.cos();
    let potential = params.gravity * (m1 * height_1 + m2 * height_2);
    let momentum = m0 * s.x_dot + m1 * v1.0 + m2 * v2.0;
    (kinetic + potential, momentum)
}

#[test]
fn unforced_motion_conserves_energy_and_horizontal_momentum() {
    let params = DoubleCartPoleParams {
        mass_pole_1: 0.3,
        mass_pole_2: 0.2,
        length_1: 0.6,
        length_2: 0.4,
        ..DoubleCartPoleParams::default()
    };
    // A swinging pair near the hanging rest stays well inside every speed clamp.
    let start = DoubleCartPoleState::new(0.0, 0.2, PI - 0.4, -(PI - 0.6), 0.5, -0.8);
    let mut env = env_at(params, start);
    let (energy_0, momentum_0) = invariants(&params, start);
    let mut state = start;
    for _ in 0..200 {
        state = step(&mut env, 0.0);
    }
    let (energy, momentum) = invariants(&params, state);
    assert!(
        (energy - energy_0).abs() <= 1.0e-6 * energy_0.abs().max(1.0),
        "energy drifted from {energy_0} to {energy}"
    );
    // Momentum depends on cos(theta) * theta_dot, so it is not a linear invariant that RK4 keeps
    // exactly; the bound is the integrator's local-error scale over 200 steps.
    assert!(
        (momentum - momentum_0).abs() <= 1.0e-7,
        "momentum drifted from {momentum_0} to {momentum}"
    );
}

#[test]
fn applied_force_changes_momentum_by_its_impulse() {
    let params = DoubleCartPoleParams::default();
    let start = DoubleCartPoleState::new(0.0, 0.0, 0.1, -0.05, 0.0, 0.0);
    let mut env = env_at(params, start);
    let (_, momentum_0) = invariants(&params, start);
    let state = step(&mut env, 0.5);
    let (_, momentum) = invariants(&params, state);
    let impulse = 0.5 * params.force_mag * params.dt;
    assert!((momentum - momentum_0 - impulse).abs() <= 1.0e-9);
}

#[test]
fn mirrored_state_and_action_produce_mirrored_transition_and_equal_reward() {
    let params = DoubleCartPoleParams::default();
    let start = DoubleCartPoleState::new(0.3, -0.4, 0.12, -0.07, 0.6, -0.9);
    let mirror = DoubleCartPoleState::new(
        -start.x,
        -start.x_dot,
        -start.theta_1,
        -start.theta_2,
        -start.theta_1_dot,
        -start.theta_2_dot,
    );
    let mut a = env_at(params, start);
    let mut b = env_at(params, mirror);
    let ra = a
        .step(DoubleCartPoleEnv::action(0.7).expect("action"))
        .expect("step");
    let rb = b
        .step(DoubleCartPoleEnv::action(-0.7).expect("action"))
        .expect("step");
    let (sa, sb) = (a.state().expect("state"), b.state().expect("state"));
    for (lhs, rhs) in [
        (sa.x, sb.x),
        (sa.x_dot, sb.x_dot),
        (sa.theta_1, sb.theta_1),
        (sa.theta_2, sb.theta_2),
        (sa.theta_1_dot, sb.theta_1_dot),
        (sa.theta_2_dot, sb.theta_2_dot),
    ] {
        assert!((lhs + rhs).abs() <= 1.0e-12, "{lhs} vs {rhs}");
    }
    assert_eq!(ra.reward, rb.reward);
}

fn as_vector(s: DoubleCartPoleState) -> Vec<f64> {
    vec![
        s.x,
        s.x_dot,
        s.theta_1,
        s.theta_2,
        s.theta_1_dot,
        s.theta_2_dot,
    ]
}

/// An LQR designed on the finite-difference linearization of the public step balances both poles
/// from every probed reset for the whole registered episode within the declared force limit.
#[test]
fn lqr_on_the_linearized_step_balances_every_probed_reset_for_a_full_episode() {
    let params = DoubleCartPoleParams::default();
    let one_step = |x: &[f64], u: &[f64]| {
        let state = DoubleCartPoleState::new(x[0], x[1], x[2], x[3], x[4], x[5]);
        let mut env = env_at(params, state);
        // The probe actions stay far inside the [-1, 1] clip, and f32 resolves them near zero.
        as_vector(step(&mut env, u[0] as f32))
    };
    let x0 = vec![0.0; 6];
    let (a, b) = lqr::linearize(&one_step, &x0, &[0.0], 1.0e-6);
    let k = lqr::gain(&a, &b, &[1.0, 0.1, 50.0, 50.0, 1.0, 1.0], &[1.0]);
    for seed in 0..8 {
        let mut env = DoubleCartPoleEnv::new(DoubleCartPoleConfig::default().with_seed(seed))
            .expect("seeded DoubleCartPole");
        env.reset().expect("reset");
        let mut total = 0.0_f32;
        for index in 0..gymnasium_envs::DOUBLE_CART_POLE_MAX_EPISODE_STEPS {
            let state = env.state().expect("state");
            let u = lqr::control(&k, &as_vector(state), &x0, &[0.0]);
            let result = env
                .step(DoubleCartPoleEnv::action(u[0]).expect("action"))
                .expect("step");
            assert!(
                env.observation_space().contains(&result.observation),
                "seed {seed} step {index}: observation left its declared space"
            );
            assert!(!result.terminated, "seed {seed} fell at step {index}");
            total += result.reward;
        }
        assert!(total > 495.0, "seed {seed} return {total}");
        let state = env.state().expect("final state");
        assert!(state.theta_1.abs() < 1.0e-2 && state.theta_2.abs() < 1.0e-2);
    }
}

#[test]
fn every_declared_parameter_endpoint_rolls_out_with_finite_in_space_observations() {
    let schema = DoubleCartPoleParams::schema();
    let defaults = DoubleCartPoleParams::default().to_values();
    for (index, field) in schema.fields().iter().enumerate() {
        for endpoint in [field.domain.0, field.domain.1] {
            let mut values = defaults.clone();
            values[index] = endpoint;
            let params = DoubleCartPoleParams::from_values_checked(&values)
                .unwrap_or_else(|error| panic!("{} = {endpoint}: {error}", field.name));
            let mut env = DoubleCartPoleEnv::new(
                DoubleCartPoleConfig::default()
                    .with_params(params)
                    .with_seed(5),
            )
            .expect("endpoint environment");
            let reset = env.reset().expect("endpoint reset");
            assert!(env.observation_space().contains(&reset.observation));
            for step_index in 0..300 {
                let force = if step_index % 7 < 3 { 1.0 } else { -1.0 };
                let result = env
                    .step(DoubleCartPoleEnv::action(force).expect("action"))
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
fn reset_options_pin_state_and_params_atomically() {
    let mut env = DoubleCartPoleEnv::new(DoubleCartPoleConfig::default().with_seed(3))
        .expect("DoubleCartPole");
    env.reset().expect("reset");
    let pinned = vec![0.5, -0.2, 0.1, -0.1, 0.3, -0.3];
    env.reset_with(ResetOptions::default().with_initial_state(pinned.clone()))
        .expect("pinned reset");
    assert_eq!(as_vector(env.state().expect("state")), pinned);
    let before = env.state();
    let refused = ResetOptions::default().with_initial_state(vec![9.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert!(env.reset_with(refused).is_err());
    assert_eq!(env.state(), before);
}
