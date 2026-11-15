//! Gymnasium locomotion semantics: reward decomposition, health, termination and motion.

use gymnasium_core::{Env, Info, InfoValue};
use gymnasium_envs::{
    HalfCheetahConfig, HalfCheetahEnv, HalfCheetahParams, HalfCheetahState, HopperConfig,
    HopperEnv, HopperState, Walker2dConfig, Walker2dEnv, Walker2dParams,
};
use std::f64::consts::PI;

fn info(info: &Info, key: &str) -> f64 {
    match info.get(key) {
        Some(InfoValue::F64(value)) => *value,
        other => panic!("{key}: {other:?}"),
    }
}

fn gait(nu: usize, step: usize) -> Vec<f32> {
    (0..nu)
        .map(|j| (2.0 * PI * 2.0 * step as f64 * 0.05 + j as f64 * 1.3).sin() as f32 * 0.8)
        .collect()
}

#[test]
fn half_cheetah_reward_is_forward_velocity_less_control_cost_and_a_gait_runs_forward() {
    let params = HalfCheetahParams::default();
    let mut env = HalfCheetahEnv::new(HalfCheetahConfig::default().with_seed(1)).expect("env");
    env.reset().expect("reset");
    let mut total = 0.0;
    for step in 0..400 {
        let before = env.state().expect("state").qpos[0];
        let action = gait(6, step);
        let result = env
            .step(HalfCheetahEnv::action(&action).expect("action"))
            .expect("step");
        let after = env.state().expect("state").qpos[0];
        let velocity = (after - before) / HalfCheetahEnv::dt();
        let control: f64 = action.iter().map(|a| f64::from(*a).powi(2)).sum();
        let expected = params.forward_reward_weight * velocity - params.ctrl_cost_weight * control;
        assert!(
            (f64::from(result.reward) - expected).abs() < 1.0e-4,
            "step {step}"
        );
        assert!((info(&result.info, "x_velocity") - velocity).abs() < 1.0e-9);
        assert!((info(&result.info, "x_position") - after).abs() < 1.0e-12);
        let parts = info(&result.info, "reward_run") + info(&result.info, "reward_ctrl");
        assert!((parts - f64::from(result.reward)).abs() < 1.0e-4);
        assert!(!result.terminated);
        total += f64::from(result.reward);
    }
    assert!(
        total > 100.0,
        "a 2 Hz gait should run forward, return {total}"
    );
    assert!(env.state().expect("state").qpos[0] > 2.0);
}

#[test]
fn hopper_and_walker_fall_under_zero_action_and_terminate_only_when_unhealthy() {
    let mut hopper = HopperEnv::new(HopperConfig::default().with_seed(1)).expect("hopper");
    hopper.reset().expect("reset");
    let mut fell = None;
    for step in 0..1000 {
        let result = hopper
            .step(HopperEnv::action(&[0.0; 3]).expect("action"))
            .expect("step");
        let state = hopper.state().expect("state");
        let healthy = state.qpos[1] > 0.7
            && state.qpos[2].abs() < 0.2
            && state.qpos[2..]
                .iter()
                .chain(&state.qvel)
                .all(|v| v.abs() < 100.0);
        assert_eq!(result.terminated, !healthy, "step {step}");
        assert_eq!(info(&result.info, "reward_survive"), 1.0);
        if result.terminated {
            fell = Some(step);
            break;
        }
    }
    assert!(fell.is_some(), "a zero-torque hopper must fall");

    let params = Walker2dParams {
        terminate_when_unhealthy: false,
        ..Walker2dParams::default()
    };
    let mut walker = Walker2dEnv::new(Walker2dConfig::default().with_params(params).with_seed(1))
        .expect("walker");
    walker.reset().expect("reset");
    let mut unhealthy_steps = 0;
    for _ in 0..300 {
        let result = walker
            .step(Walker2dEnv::action(&[0.0; 6]).expect("action"))
            .expect("step");
        assert!(!result.terminated);
        let survive = info(&result.info, "reward_survive");
        let state = walker.state().expect("state");
        let healthy = state.qpos[1] > 0.8 && state.qpos[1] < 2.0 && state.qpos[2].abs() < 1.0;
        assert_eq!(survive, if healthy { 1.0 } else { 0.0 });
        if !healthy {
            unhealthy_steps += 1;
        }
    }
    assert!(unhealthy_steps > 0, "a zero-torque walker must fall");
}

#[test]
fn a_pinned_unhealthy_hopper_terminates_on_its_first_step() {
    let low = HopperState::new([0.0, 0.5, 0.0, 0.0, 0.0, 0.0], [0.0; 6]);
    let mut env = HopperEnv::new(HopperConfig::default().with_initial_state(low)).expect("env");
    env.reset().expect("reset");
    let result = env
        .step(HopperEnv::action(&[0.0; 3]).expect("action"))
        .expect("step");
    assert!(result.terminated);
}

#[test]
fn hopper_observation_clips_velocities_to_ten() {
    let fast = HopperState::new(
        [0.0, 1.25, 0.0, 0.0, 0.0, 0.0],
        [50.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    let mut env = HopperEnv::new(HopperConfig::default().with_initial_state(fast)).expect("env");
    let reset = env.reset().expect("reset");
    let obs = reset.observation.as_slice().expect("contiguous");
    assert_eq!(obs.len(), 11);
    assert_eq!(obs[5], 10.0);
    assert!(env.state().expect("state").qvel[0] > 10.0);
}

#[test]
fn joint_ranges_refuse_pinned_states_outside_them() {
    let bent = HalfCheetahState::new([0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0; 9]);
    assert!(HalfCheetahEnv::new(HalfCheetahConfig::default().with_initial_state(bent)).is_err());
}
