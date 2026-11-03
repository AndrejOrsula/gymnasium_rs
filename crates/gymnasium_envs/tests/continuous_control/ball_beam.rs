//! Independent mechanics, symmetry and controllability checks for native BallBeam.

use gymnasium_core::{Env, EnvParams, Space};
use gymnasium_envs::{
    BALL_BEAM_MAX_EPISODE_STEPS, BallBeamConfig, BallBeamEnv, BallBeamParams, BallBeamState,
};

use super::lqr;

fn env_at(params: BallBeamParams, state: BallBeamState) -> BallBeamEnv {
    let mut env = BallBeamEnv::new(
        BallBeamConfig::default()
            .with_params(params)
            .with_initial_state(state),
    )
    .expect("valid BallBeam fixture");
    env.reset().expect("reset BallBeam fixture");
    env
}

fn step(env: &mut BallBeamEnv, torque: f32) -> BallBeamState {
    env.step(BallBeamEnv::action(torque).expect("action"))
        .expect("step");
    env.state().expect("state after step")
}

/// Rolling-ball and beam energy from the kinematics: the ball's translation along and with the
/// beam, its rolling spin (2/5 m R^2 at spin rate r_dot / R), the beam's rotation and the ball's
/// height above the pivot.
fn energy(params: &BallBeamParams, s: BallBeamState) -> f64 {
    let m = params.ball_mass;
    let translation = 0.5 * m * (s.r_dot * s.r_dot + (s.r * s.alpha_dot).powi(2));
    let spin = 0.5 * (2.0 / 5.0) * m * s.r_dot * s.r_dot;
    let beam = 0.5 * params.beam_inertia * s.alpha_dot * s.alpha_dot;
    let potential = m * params.gravity * s.r * s.alpha.sin();
    translation + spin + beam + potential
}

#[test]
fn unforced_undamped_motion_conserves_energy_away_from_the_stops() {
    let params = BallBeamParams {
        beam_damping: 0.0,
        ..BallBeamParams::default()
    };
    let start = BallBeamState::new(0.2, 0.1, 0.05, 0.3, 0.0);
    let mut env = env_at(params, start);
    let energy_0 = energy(&params, start);
    let mut state = start;
    for _ in 0..10 {
        state = step(&mut env, 0.0);
    }
    assert!(
        state.alpha.abs() < params.max_beam_angle,
        "fixture must stay off the stops"
    );
    assert!(
        (energy(&params, state) - energy_0).abs() <= 1.0e-10,
        "energy drifted from {energy_0} to {}",
        energy(&params, state)
    );
}

#[test]
fn holding_torque_balances_the_ball_weight_on_a_level_beam() {
    let params = BallBeamParams::default();
    let r = 0.25;
    let hold = (params.ball_mass * params.gravity * r / params.max_torque) as f32;
    let mut env = env_at(params, BallBeamState::new(r, 0.0, 0.0, 0.0, r));
    for _ in 0..50 {
        let state = step(&mut env, hold);
        // Only the f32 rounding of the holding command remains.
        assert!((state.r - r).abs() < 1.0e-6 && state.alpha.abs() < 1.0e-6);
    }
}

#[test]
fn mirrored_state_and_action_produce_mirrored_transition_and_equal_reward() {
    let params = BallBeamParams::default();
    let start = BallBeamState::new(0.15, -0.3, 0.1, -0.4, 0.2);
    let mirror = BallBeamState::new(-0.15, 0.3, -0.1, 0.4, -0.2);
    let mut a = env_at(params, start);
    let mut b = env_at(params, mirror);
    let ra = a
        .step(BallBeamEnv::action(0.6).expect("action"))
        .expect("step");
    let rb = b
        .step(BallBeamEnv::action(-0.6).expect("action"))
        .expect("step");
    let (sa, sb) = (a.state().expect("state"), b.state().expect("state"));
    for (lhs, rhs) in [
        (sa.r, sb.r),
        (sa.r_dot, sb.r_dot),
        (sa.alpha, sb.alpha),
        (sa.alpha_dot, sb.alpha_dot),
        (sa.target, sb.target),
    ] {
        assert!((lhs + rhs).abs() <= 1.0e-12, "{lhs} vs {rhs}");
    }
    assert_eq!(ra.reward, rb.reward);
}

/// An LQR designed on the linearized public step around each episode's target regulates the ball
/// onto it from every probed reset without the ball leaving the beam.
#[test]
fn lqr_on_the_linearized_step_settles_every_probed_reset_on_its_target() {
    let params = BallBeamParams::default();
    for seed in 0..8 {
        let mut env =
            BallBeamEnv::new(BallBeamConfig::default().with_seed(seed)).expect("seeded BallBeam");
        env.reset().expect("reset");
        let target = env.state().expect("state").target;
        let hold = params.ball_mass * params.gravity * target / params.max_torque;
        let one_step = |x: &[f64], u: &[f64]| {
            let mut probe = env_at(params, BallBeamState::new(x[0], x[1], x[2], x[3], target));
            let s = step(&mut probe, u[0] as f32);
            vec![s.r, s.r_dot, s.alpha, s.alpha_dot]
        };
        let x0 = [target, 0.0, 0.0, 0.0];
        let (a, b) = lqr::linearize(&one_step, &x0, &[hold], 1.0e-6);
        let k = lqr::gain(&a, &b, &[100.0, 1.0, 1.0, 0.1], &[1.0]);
        let mut total = 0.0_f32;
        for index in 0..BALL_BEAM_MAX_EPISODE_STEPS {
            let s = env.state().expect("state");
            let u = lqr::control(&k, &[s.r, s.r_dot, s.alpha, s.alpha_dot], &x0, &[hold]);
            let result = env
                .step(BallBeamEnv::action(u[0]).expect("action"))
                .expect("step");
            assert!(env.observation_space().contains(&result.observation));
            assert!(!result.terminated, "seed {seed}: ball fell at step {index}");
            total += result.reward;
        }
        let s = env.state().expect("final state");
        assert!(
            (s.r - target).abs() < 5.0e-3,
            "seed {seed}: ball at {} for target {target}",
            s.r
        );
        assert!(total > 450.0, "seed {seed} return {total}");
    }
}

#[test]
fn every_declared_parameter_endpoint_rolls_out_with_finite_in_space_observations() {
    let schema = BallBeamParams::schema();
    let defaults = BallBeamParams::default().to_values();
    for (index, field) in schema.fields().iter().enumerate() {
        for endpoint in [field.domain.0, field.domain.1] {
            let mut values = defaults.clone();
            values[index] = endpoint;
            let params = BallBeamParams::from_values_checked(&values)
                .unwrap_or_else(|error| panic!("{} = {endpoint}: {error}", field.name));
            let mut env =
                BallBeamEnv::new(BallBeamConfig::default().with_params(params).with_seed(5))
                    .expect("endpoint environment");
            let reset = env.reset().expect("endpoint reset");
            assert!(env.observation_space().contains(&reset.observation));
            for step_index in 0..300 {
                let torque = if step_index % 11 < 5 { 1.0 } else { -1.0 };
                let result = env
                    .step(BallBeamEnv::action(torque).expect("action"))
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
