//! Independent mechanics, reward and controllability checks for the Control Suite cartpole.

use gymnasium_core::{Env, Space};
use gymnasium_envs::{
    CARTPOLE_SWINGUP_MAX_EPISODE_STEPS, CartpoleSwingupConfig, CartpoleSwingupEnv,
    CartpoleSwingupParams, CartpoleSwingupState,
};

use super::lqr;

fn env_at(params: CartpoleSwingupParams, state: CartpoleSwingupState) -> CartpoleSwingupEnv {
    let mut env = CartpoleSwingupEnv::new(
        CartpoleSwingupConfig::default()
            .with_params(params)
            .with_initial_state(state),
    )
    .expect("valid fixture");
    env.reset().expect("reset");
    env
}

fn step(env: &mut CartpoleSwingupEnv, u: f32) -> CartpoleSwingupState {
    env.step(CartpoleSwingupEnv::action(u).expect("action"))
        .expect("step");
    env.state().expect("state")
}

/// Moment of a solid capsule (radius `r`, segment length `h`, mass `m`) about its center,
/// across its axis: a cylinder plus two hemispheres sharing the mass by volume (the
/// hemispheres' moment by the parallel-axis theorem from their own centroid, `3 r / 8` out).
fn capsule_moment(m: f64, r: f64, h: f64) -> f64 {
    use std::f64::consts::PI;

    let (cylinder, sphere) = (PI * r * r * h, 4.0 / 3.0 * PI * r * r * r);
    let (mc, ms) = (
        m * cylinder / (cylinder + sphere),
        m * sphere / (cylinder + sphere),
    );
    let hemisphere_centroid = 3.0 * r / 8.0;
    let hemisphere_own = 0.4 * r * r - hemisphere_centroid * hemisphere_centroid;
    let hemisphere_offset = h / 2.0 + hemisphere_centroid;
    mc * (3.0 * r * r + h * h) / 12.0
        + ms * (hemisphere_own + hemisphere_offset * hemisphere_offset)
}

/// Cart and capsule-pole (radius 0.045) energy from the pole's center-of-mass kinematics.
fn energy(p: &CartpoleSwingupParams, s: CartpoleSwingupState) -> f64 {
    let l = 0.5 * p.pole_length;
    let vx = s.x_dot + l * s.theta.cos() * s.theta_dot;
    let vz = -l * s.theta.sin() * s.theta_dot;
    let rod = capsule_moment(p.mass_pole, 0.045, p.pole_length);
    0.5 * p.mass_cart * s.x_dot.powi(2)
        + 0.5 * p.mass_pole * (vx * vx + vz * vz)
        + 0.5 * rod * s.theta_dot.powi(2)
        + p.mass_pole * p.gravity * l * s.theta.cos()
}

#[test]
fn undamped_unforced_motion_conserves_energy() {
    let params = CartpoleSwingupParams {
        slider_damping: 0.0,
        hinge_damping: 0.0,
        ..CartpoleSwingupParams::default()
    };
    let start = CartpoleSwingupState::new(0.0, 2.5, 0.3, 1.0);
    let mut env = env_at(params, start);
    let mut state = start;
    for _ in 0..500 {
        state = step(&mut env, 0.0);
    }
    assert!((energy(&params, state) - energy(&params, start)).abs() < 1.0e-8);
}

/// The suite's reward, recomputed from the published observation and the action.
fn suite_reward(obs: &[f32], u: f64) -> f64 {
    let gaussian = |x: f64, margin: f64| {
        let scale = (-2.0 * 0.1_f64.ln()).sqrt();
        (-0.5 * (x / margin * scale).powi(2)).exp()
    };
    let quadratic = |x: f64| if x.abs() < 1.0 { 1.0 - x * x } else { 0.0 };
    let upright = f64::midpoint(f64::from(obs[1]), 1.0);
    let centered = f64::midpoint(1.0, gaussian(f64::from(obs[0]), 2.0));
    let small_control = (4.0 + quadratic(u)) / 5.0;
    let small_velocity = f64::midpoint(1.0, gaussian(f64::from(obs[4]), 5.0));
    upright * small_control * small_velocity * centered
}

#[test]
fn reward_matches_the_suite_formula_of_the_post_step_observation() {
    let mut env =
        CartpoleSwingupEnv::new(CartpoleSwingupConfig::default().with_seed(2)).expect("env");
    env.reset().expect("reset");
    for index in 0..200 {
        let u = ((index as f32) * 0.21).sin();
        let result = env
            .step(CartpoleSwingupEnv::action(u).expect("action"))
            .expect("step");
        let obs = result.observation.as_slice().expect("obs");
        let expected = suite_reward(obs, f64::from(u));
        assert!(
            (f64::from(result.reward) - expected).abs() < 1.0e-5,
            "step {index}"
        );
        assert!(env.observation_space().contains(&result.observation));
    }
}

#[test]
fn lqr_on_the_linearized_step_holds_the_pole_upright_for_an_episode() {
    let params = CartpoleSwingupParams::default();
    let one_step = |x: &[f64], u: &[f64]| {
        let mut probe = env_at(params, CartpoleSwingupState::new(x[0], x[1], x[2], x[3]));
        let s = step(&mut probe, u[0] as f32);
        vec![s.x, s.theta, s.x_dot, s.theta_dot]
    };
    let (a, b) = lqr::linearize(&one_step, &[0.0; 4], &[0.0], 1.0e-6);
    let k = lqr::gain(&a, &b, &[1.0, 50.0, 0.1, 1.0], &[1.0]);
    for (x, theta) in [(0.0, 0.2), (0.5, -0.15), (-0.5, 0.1)] {
        let mut env = env_at(params, CartpoleSwingupState::new(x, theta, 0.0, 0.0));
        let mut late = 0.0;
        for index in 0..CARTPOLE_SWINGUP_MAX_EPISODE_STEPS {
            let s = env.state().expect("state");
            let u = lqr::control(&k, &[s.x, s.theta, s.x_dot, s.theta_dot], &[0.0; 4], &[0.0]);
            let result = env
                .step(CartpoleSwingupEnv::action(u[0]).expect("action"))
                .expect("step");
            if index >= CARTPOLE_SWINGUP_MAX_EPISODE_STEPS - 100 {
                late += f64::from(result.reward);
            }
        }
        let s = env.state().expect("final state");
        assert!(
            s.theta.abs() < 1.0e-3,
            "start ({x}, {theta}) ended at {s:?}"
        );
        assert!(
            late > 99.0,
            "upright and centered should score near 1, got {late}"
        );
    }
}
