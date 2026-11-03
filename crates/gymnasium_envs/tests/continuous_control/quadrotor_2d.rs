//! Closed-form motion, symmetry and controllability checks for native Quadrotor2D.

use gymnasium_core::{Env, EnvParams, Space};
use gymnasium_envs::{
    QUADROTOR_2D_MAX_EPISODE_STEPS, Quadrotor2DConfig, Quadrotor2DEnv, Quadrotor2DParams,
    Quadrotor2DState,
};

use super::lqr;

fn env_at(params: Quadrotor2DParams, state: Quadrotor2DState) -> Quadrotor2DEnv {
    let mut env = Quadrotor2DEnv::new(
        Quadrotor2DConfig::default()
            .with_params(params)
            .with_initial_state(state),
    )
    .expect("valid Quadrotor2D fixture");
    env.reset().expect("reset Quadrotor2D fixture");
    env
}

fn step(env: &mut Quadrotor2DEnv, left: f32, right: f32) -> Quadrotor2DState {
    env.step(Quadrotor2DEnv::action(left, right).expect("action"))
        .expect("step");
    env.state().expect("state after step")
}

fn dragless() -> Quadrotor2DParams {
    Quadrotor2DParams {
        drag: 0.0,
        ..Quadrotor2DParams::default()
    }
}

/// With both rotors off and no drag the vehicle is ballistic: RK4 integrates the quadratic
/// trajectory exactly, so the published states match the closed form to rounding.
#[test]
fn rotors_off_follow_the_closed_form_ballistic_trajectory() {
    let params = dragless();
    let start = Quadrotor2DState::new(-0.5, 2.0, 0.1, 0.7, 1.5, 0.4, 0.0, 1.0);
    let mut env = env_at(params, start);
    for index in 1..=20 {
        let state = step(&mut env, -1.0, -1.0);
        let t = index as f64 * params.dt;
        assert!((state.x - (start.x + start.x_dot * t)).abs() < 1.0e-12);
        assert!(
            (state.z - (start.z + start.z_dot * t - 0.5 * params.gravity * t * t)).abs() < 1.0e-12
        );
        assert!((state.z_dot - (start.z_dot - params.gravity * t)).abs() < 1.0e-12);
        assert!((state.phi - (start.phi + start.phi_dot * t)).abs() < 1.0e-12);
        assert_eq!(state.x_dot, start.x_dot);
        assert_eq!(state.phi_dot, start.phi_dot);
    }
}

/// One rotor at full thrust and the other off is a constant torque `arm * T_max`, so pitch
/// follows `phi_ddot * t^2 / 2` exactly.
#[test]
fn single_rotor_thrust_spins_up_at_the_closed_form_angular_acceleration() {
    let params = dragless();
    let start = Quadrotor2DState::new(0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5);
    let mut env = env_at(params, start);
    let phi_ddot = params.arm_length * params.max_rotor_thrust() / params.inertia;
    for index in 1..=3 {
        let state = step(&mut env, -1.0, 1.0);
        let t = index as f64 * params.dt;
        assert!((state.phi - 0.5 * phi_ddot * t * t).abs() < 1.0e-12);
        assert!((state.phi_dot - phi_ddot * t).abs() < 1.0e-12);
    }
}

#[test]
fn drag_decays_horizontal_coasting_exponentially() {
    // With phi == 0 and hover thrust, horizontal motion is x_ddot = -c x_dot / m.
    let params = Quadrotor2DParams {
        drag: 0.5,
        ..Quadrotor2DParams::default()
    };
    let start = Quadrotor2DState::new(0.0, 1.5, 0.0, 2.0, 0.0, 0.0, 0.0, 1.5);
    let mut env = env_at(params, start);
    let mut state = start;
    for _ in 0..25 {
        state = step(&mut env, 0.0, 0.0);
    }
    let t = 25.0 * params.dt;
    let rate = params.drag / params.mass;
    let expected = start.x_dot * (-rate * t).exp();
    assert!((state.x_dot - expected).abs() < 1.0e-8);
    assert!((state.x - start.x_dot / rate * (1.0 - (-rate * t).exp())).abs() < 1.0e-8);
    assert!(state.z == start.z && state.phi == 0.0);
}

#[test]
fn mirrored_state_and_swapped_rotors_produce_mirrored_transition() {
    let params = Quadrotor2DParams::default();
    let start = Quadrotor2DState::new(0.4, 1.2, 0.2, -0.5, 0.3, 1.0, -0.6, 2.0);
    let mirror = Quadrotor2DState::new(-0.4, 1.2, -0.2, 0.5, 0.3, -1.0, 0.6, 2.0);
    let mut a = env_at(params, start);
    let mut b = env_at(params, mirror);
    let ra = a
        .step(Quadrotor2DEnv::action(0.3, -0.1).expect("action"))
        .expect("step");
    let rb = b
        .step(Quadrotor2DEnv::action(-0.1, 0.3).expect("action"))
        .expect("step");
    let (sa, sb) = (a.state().expect("state"), b.state().expect("state"));
    for (lhs, rhs) in [
        (sa.x, -sb.x),
        (sa.z, sb.z),
        (sa.phi, -sb.phi),
        (sa.x_dot, -sb.x_dot),
        (sa.z_dot, sb.z_dot),
        (sa.phi_dot, -sb.phi_dot),
    ] {
        assert!((lhs - rhs).abs() <= 1.0e-12, "{lhs} vs {rhs}");
    }
    assert_eq!(ra.reward, rb.reward);
}

/// An LQR designed on the linearized public step around hover at each episode's target flies the
/// vehicle there from every probed reset and holds it, without leaving the arena. A reference
/// governor bounds the position error the linear design sees.
#[test]
fn lqr_on_the_linearized_step_flies_every_probed_reset_to_its_target() {
    let params = Quadrotor2DParams::default();
    for seed in 0..8 {
        let mut env = Quadrotor2DEnv::new(Quadrotor2DConfig::default().with_seed(seed))
            .expect("seeded Quadrotor2D");
        env.reset().expect("reset");
        let start = env.state().expect("state");
        let (target_x, target_z) = (start.target_x, start.target_z);
        let one_step = |x: &[f64], u: &[f64]| {
            let state =
                Quadrotor2DState::new(x[0], x[1], x[2], x[3], x[4], x[5], target_x, target_z);
            let s = step(&mut env_at(params, state), u[0] as f32, u[1] as f32);
            vec![s.x, s.z, s.phi, s.x_dot, s.z_dot, s.phi_dot]
        };
        let x0 = [target_x, target_z, 0.0, 0.0, 0.0, 0.0];
        let (a, b) = lqr::linearize(&one_step, &x0, &[0.0, 0.0], 1.0e-6);
        let k = lqr::gain(&a, &b, &[10.0, 10.0, 1.0, 1.0, 1.0, 0.1], &[1.0, 1.0]);
        let mut settled = 0.0_f32;
        for index in 0..QUADROTOR_2D_MAX_EPISODE_STEPS {
            let s = env.state().expect("state");
            // A reference governor: the linear design is valid near hover, so the position
            // error it sees is bounded to half a meter while the vehicle is far away.
            let (dx, dz) = (s.x - target_x, s.z - target_z);
            let shrink = (0.5 / dx.hypot(dz)).min(1.0);
            let u = lqr::control(
                &k,
                &[
                    target_x + shrink * dx,
                    target_z + shrink * dz,
                    s.phi,
                    s.x_dot,
                    s.z_dot,
                    s.phi_dot,
                ],
                &x0,
                &[0.0, 0.0],
            );
            let result = env
                .step(Quadrotor2DEnv::action(u[0], u[1]).expect("action"))
                .expect("step");
            assert!(env.observation_space().contains(&result.observation));
            assert!(
                !result.terminated,
                "seed {seed}: left the arena at step {index}"
            );
            if index >= QUADROTOR_2D_MAX_EPISODE_STEPS - 100 {
                settled += result.reward;
            }
        }
        let distance = env.state().expect("final state").target_distance();
        assert!(distance < 1.0e-3, "seed {seed}: {distance} m from target");
        assert!(
            settled > 99.0,
            "seed {seed}: final 100-step return {settled}"
        );
    }
}

#[test]
fn every_declared_parameter_endpoint_rolls_out_with_finite_in_space_observations() {
    let schema = Quadrotor2DParams::schema();
    let defaults = Quadrotor2DParams::default().to_values();
    for (index, field) in schema.fields().iter().enumerate() {
        for endpoint in [field.domain.0, field.domain.1] {
            let mut values = defaults.clone();
            values[index] = endpoint;
            let params = Quadrotor2DParams::from_values_checked(&values)
                .unwrap_or_else(|error| panic!("{} = {endpoint}: {error}", field.name));
            let mut env = Quadrotor2DEnv::new(
                Quadrotor2DConfig::default()
                    .with_params(params)
                    .with_seed(5),
            )
            .expect("endpoint environment");
            let reset = env.reset().expect("endpoint reset");
            assert!(env.observation_space().contains(&reset.observation));
            for step_index in 0..300_u32 {
                let phase = (step_index % 17) as f32 / 8.0 - 1.0;
                let result = env
                    .step(Quadrotor2DEnv::action(phase, -phase).expect("action"))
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
