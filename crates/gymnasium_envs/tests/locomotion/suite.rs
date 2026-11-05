//! Control Suite semantics: each reward recomputed independently from what the step publishes.

use gymnasium_core::{Env, InfoValue};
use gymnasium_envs::*;

fn info(result: &gymnasium_core::Info, key: &str) -> f64 {
    match result.get(key) {
        Some(InfoValue::F64(value)) => *value,
        other => panic!("{key}: {other:?}"),
    }
}

/// `dm_control.utils.rewards.tolerance`, written independently of the crate's.
fn tolerance(x: f64, lower: f64, upper: f64, margin: f64, sigmoid: &str, vam: f64) -> f64 {
    if x >= lower && x <= upper {
        return 1.0;
    }
    let d = if x < lower { lower - x } else { x - upper } / margin;
    match sigmoid {
        "gaussian" => {
            let scale = (-2.0 * vam.ln()).sqrt();
            (-0.5 * (d * scale).powi(2)).exp()
        }
        "linear" => {
            let scaled = d * (1.0 - vam);
            if scaled.abs() < 1.0 {
                1.0 - scaled
            } else {
                0.0
            }
        }
        _ => unreachable!(),
    }
}

#[test]
fn cheetah_run_reward_is_center_of_mass_speed_over_run_speed_clipped() {
    let mut env = CheetahRunEnv::new(CheetahRunConfig::default().with_seed(3)).expect("env");
    env.reset().expect("reset");
    let mut moved = 0.0;
    for step in 0..300 {
        let action: Vec<f32> = (0..6)
            .map(|j| ((step as f32) * 0.126 + j as f32 * 1.3).sin() * 0.8)
            .collect();
        let result = env
            .step(CheetahRunEnv::action(&action).expect("action"))
            .expect("step");
        let speed = info(&result.info, "speed");
        let expected = (speed / 10.0).clamp(0.0, 1.0);
        assert!(
            (f64::from(result.reward) - expected).abs() < 1.0e-6,
            "step {step}"
        );
        moved += speed * CheetahRunEnv::dt();
    }
    assert!(
        moved.abs() > 0.1,
        "the cheetah should move under a gait, moved {moved}"
    );
}

#[test]
fn walker_rewards_recompute_from_height_orientation_and_speed() {
    for (move_speed, run) in [(1.0, false), (8.0, true)] {
        let rewards: Vec<(f32, Vec<f32>, f64)> = if run {
            let mut env = WalkerRunEnv::new(WalkerRunConfig::default().with_seed(4)).expect("env");
            env.reset().expect("reset");
            (0..60)
                .map(|step| {
                    let a = [((step as f32) * 0.3).sin(); 6];
                    let r = env
                        .step(WalkerRunEnv::action(&a).expect("action"))
                        .expect("step");
                    (
                        r.reward,
                        r.observation.as_slice().expect("obs").to_vec(),
                        info(&r.info, "speed"),
                    )
                })
                .collect()
        } else {
            let mut env =
                WalkerWalkEnv::new(WalkerWalkConfig::default().with_seed(4)).expect("env");
            env.reset().expect("reset");
            (0..60)
                .map(|step| {
                    let a = [((step as f32) * 0.3).sin(); 6];
                    let r = env
                        .step(WalkerWalkEnv::action(&a).expect("action"))
                        .expect("step");
                    (
                        r.reward,
                        r.observation.as_slice().expect("obs").to_vec(),
                        info(&r.info, "speed"),
                    )
                })
                .collect()
        };
        for (step, (reward, obs, speed)) in rewards.iter().enumerate() {
            assert_eq!(obs.len(), 24);
            let height = f64::from(obs[14]);
            let upright = f64::midpoint(1.0, f64::from(obs[0]));
            let standing = tolerance(height, 1.2, f64::INFINITY, 0.6, "gaussian", 0.1);
            let stand = (3.0 * standing + upright) / 4.0;
            let moving = tolerance(
                *speed,
                move_speed,
                f64::INFINITY,
                move_speed / 2.0,
                "linear",
                0.5,
            );
            let expected = stand * (5.0 * moving + 1.0) / 6.0;
            assert!(
                (f64::from(*reward) - expected).abs() < 1.0e-5,
                "run={run} step {step}: {reward} vs {expected}"
            );
            for body in 0..7 {
                let (xx, xz) = (obs[2 * body], obs[2 * body + 1]);
                assert!((xx.hypot(xz) - 1.0).abs() < 1.0e-5);
            }
        }
    }
}

#[test]
fn an_upright_still_walker_earns_the_stand_only_reward() {
    let upright = WalkerState::new([0.0; 9], [0.0; 9]);
    let mut env =
        WalkerWalkEnv::new(WalkerWalkConfig::default().with_initial_state(upright)).expect("env");
    env.reset().expect("reset");
    let result = env
        .step(WalkerWalkEnv::action(&[0.0; 6]).expect("action"))
        .expect("step");
    // Standing at 1.3 m >= 1.2 and upright: stand = 1; at rest the move term is 0.
    assert!(
        (f64::from(result.reward) - 1.0 / 6.0).abs() < 1.0e-3,
        "{}",
        result.reward
    );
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
        let phase = 2.0 * std::f64::consts::PI * step as f64 * 0.02;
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

#[test]
fn an_upright_hopper_stands_on_its_touching_foot_and_hopping_needs_speed() {
    // Upright with the knee at its least bend, at rest just above the ground.
    let upright =
        HopperSuiteState::new([0.0, 0.0, 0.0, 0.0, 0.0, 5f64.to_radians(), 0.0], [0.0; 7]);
    let mut env =
        HopperStandEnv::new(HopperStandConfig::default().with_initial_state(upright)).expect("env");
    let first = env.reset().expect("reset").observation;
    assert_eq!(first.as_slice().expect("obs").len(), 15);
    let mut touched = false;
    for _ in 0..25 {
        let result = env
            .step(HopperStandEnv::action(&[0.0; 4]).expect("action"))
            .expect("step");
        let obs = result.observation.as_slice().expect("obs").to_vec();
        assert!(obs[13] >= 0.0 && obs[14] >= 0.0);
        touched |= obs[13] > 0.0 || obs[14] > 0.0;
        let height = info(&result.info, "height");
        let standing = if (0.6..=2.0).contains(&height) {
            1.0
        } else {
            0.0
        };
        // Zero control: small_control = 1, so the reward is the standing indicator.
        assert!((f64::from(result.reward) - standing).abs() < 1.0e-6);
        assert!(!result.terminated);
    }
    assert!(touched, "the resting foot must read its ground contact");
    let pushed = env
        .step(HopperStandEnv::action(&[1.0, -1.0, 0.0, 0.0]).expect("action"))
        .expect("step");
    let standing = f64::from(u8::from(info(&pushed.info, "height") >= 0.6));
    // Two of four controls at full scale: small_control = 0.5.
    assert!(
        (f64::from(pushed.reward) - standing * 0.9).abs() < 1.0e-6,
        "{}",
        pushed.reward
    );

    // Hopping pays the linear speed term, halved at a standstill (margin 1, value 0.5 there).
    let mut hop =
        HopperHopEnv::new(HopperHopConfig::default().with_initial_state(upright)).expect("env");
    hop.reset().expect("reset");
    for _ in 0..10 {
        let result = hop
            .step(HopperHopEnv::action(&[0.0; 4]).expect("action"))
            .expect("step");
        let (height, speed) = (info(&result.info, "height"), info(&result.info, "speed"));
        let standing = if (0.6..=2.0).contains(&height) {
            1.0
        } else {
            0.0
        };
        let hopping = if speed >= 2.0 {
            1.0
        } else {
            (1.0 - (2.0 - speed) * 0.5).max(0.0)
        };
        assert!((f64::from(result.reward) - standing * hopping).abs() < 1.0e-6);
    }
    // Random resets randomize the pitch and every limited hinge, as the suite does.
    let mut env = HopperStandEnv::new(HopperStandConfig::default().with_seed(9)).expect("env");
    let mut pitches = Vec::new();
    for _ in 0..10 {
        env.reset().expect("reset");
        let state = env.state().expect("state");
        assert!((-30f64.to_radians()..=30f64.to_radians()).contains(&state.qpos[3]));
        pitches.push(state.qpos[2]);
    }
    assert!(pitches.iter().any(|p| p.abs() > 1.0), "{pitches:?}");
}
