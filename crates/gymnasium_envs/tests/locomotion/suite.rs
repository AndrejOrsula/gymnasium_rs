//! Control Suite semantics: each reward recomputed independently from what the step publishes.

use gymnasium_core::{Env, InfoValue};
use gymnasium_envs::{FingerSpinConfig, FingerSpinEnv, FingerSpinState};
use std::f64::consts::PI;

fn info(result: &gymnasium_core::Info, key: &str) -> f64 {
    match result.get(key) {
        Some(InfoValue::F64(value)) => *value,
        other => panic!("{key}: {other:?}"),
    }
}

#[test]
fn a_spun_spinner_is_rewarded_until_damping_slows_it() {
    let spun = FingerSpinState::new([-1.5, 0.0, 0.0], [0.0, 0.0, -25.0]);
    let mut env =
        FingerSpinEnv::new(FingerSpinConfig::default().with_initial_state(spun)).expect("env");
    env.reset().expect("reset");
    let mut rewards = Vec::new();
    for _ in 0..100 {
        let result = env
            .step(FingerSpinEnv::action(&[0.0, 0.0]).expect("action"))
            .expect("step");
        let velocity = info(&result.info, "hinge_velocity");
        assert_eq!(result.reward, if velocity <= -15.0 { 1.0 } else { 0.0 });
        rewards.push(result.reward);
    }
    assert_eq!(rewards[0], 1.0, "a 25 rad/s spin starts rewarded");
    assert_eq!(
        *rewards.last().expect("rewards"),
        0.0,
        "damping must slow the spinner"
    );
}

#[test]
fn flicking_the_finger_spins_the_spinner_and_touch_reads_the_contacts() {
    let mut env = FingerSpinEnv::new(FingerSpinConfig::default().with_seed(3)).expect("env");
    env.reset().expect("reset");
    let (mut total, mut touched) = (0.0, false);
    for step in 0..1000 {
        // A full-strength 1 Hz stroke, the distal joint leading the proximal by half a radian.
        let phase = 2.0 * PI * step as f64 * 0.02;
        let (a, b) = (phase.sin() as f32, (phase - 0.5).sin() as f32);
        let result = env
            .step(FingerSpinEnv::action(&[a, b]).expect("action"))
            .expect("step");
        let obs = result.observation.as_slice().expect("obs");
        assert!(obs[7] >= 0.0 && obs[8] >= 0.0);
        touched |= obs[7] > 0.0 || obs[8] > 0.0;
        total += result.reward;
    }
    assert!(touched, "the flicking finger must touch the spinner");
    assert!(
        total >= 5.0,
        "an open-loop 1 Hz flick should earn spin reward, got {total}"
    );
}
