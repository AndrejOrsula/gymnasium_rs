//! The analytic-chain rows: Gymnasium Swimmer and the Control Suite acrobot. Each test drives a
//! row with a scripted or feedback controller and checks the reward and termination rules
//! against values recomputed from the published observation.

use gymnasium_core::{Env, Info, InfoValue};
use gymnasium_envs::{
    AcrobotSwingupConfig, AcrobotSwingupEnv, AcrobotSwingupState, ContinuousAction,
    FingerSpinConfig, FingerSpinEnv, SwimmerConfig, SwimmerEnv, SwimmerState,
};
use std::f64::consts::{FRAC_PI_2, PI};

fn info(info: &Info, key: &str) -> f64 {
    match info.get(key) {
        Some(InfoValue::F64(value)) => *value,
        other => panic!("{key}: {other:?}"),
    }
}

fn obs(result: &ContinuousAction) -> Vec<f64> {
    result
        .as_slice()
        .expect("contiguous")
        .iter()
        .map(|v| f64::from(*v))
        .collect()
}

#[test]
fn a_travelling_wave_swims_and_its_mirror_swims_the_other_way() {
    let swim = |phase: f64| {
        let state = SwimmerState::new([0.0; 5], [0.0; 5]);
        let mut env =
            SwimmerEnv::new(SwimmerConfig::default().with_initial_state(state)).expect("env");
        env.reset().expect("reset");
        let mut total = 0.0;
        for step in 0..500 {
            let t = step as f64 * SwimmerEnv::dt();
            let w = 2.0 * PI * 0.5 * t;
            let action = [w.sin() as f32, (w + phase).sin() as f32];
            let result = env
                .step(SwimmerEnv::action(&action).expect("action"))
                .expect("step");
            let control = 1.0e-4 * action.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>();
            let expected = info(&result.info, "x_velocity") - control;
            assert!((f64::from(result.reward) - expected).abs() < 1.0e-4);
            total += f64::from(result.reward);
        }
        (env.state().expect("state").qpos[0], total)
    };
    let (forward, forward_return) = swim(-FRAC_PI_2);
    let (backward, _) = swim(FRAC_PI_2);
    eprintln!("swimmer: {forward} m (return {forward_return}) vs {backward} m");
    assert!(forward.abs() > 0.5, "the wave should propel: {forward}");
    assert!(forward * backward < 0.0, "mirrored waves swim apart");
}

#[test]
fn acrobot_rewards_the_tip_on_target() {
    let up = AcrobotSwingupState::new([0.0, 0.0], [0.0, 0.0]);
    let mut smooth = AcrobotSwingupEnv::new(AcrobotSwingupConfig::default().with_initial_state(up))
        .expect("env");
    let reset = obs(&smooth.reset().expect("reset").observation);
    assert_eq!(reset, vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
    let result = smooth
        .step(AcrobotSwingupEnv::action(&[0.0]).expect("action"))
        .expect("step");
    assert!(result.reward > 0.99, "upright reaches the target");

    let down = AcrobotSwingupState::new([PI, 0.0], [0.0, 0.0]);
    let mut smooth =
        AcrobotSwingupEnv::new(AcrobotSwingupConfig::default().with_initial_state(down))
            .expect("env");
    smooth.reset().expect("reset");
    for step in 0..300 {
        let a = ((step as f64) * 0.05).sin() as f32;
        let s = smooth
            .step(AcrobotSwingupEnv::action(&[a]).expect("action"))
            .expect("step");
        assert!(s.reward > 0.0 && s.reward <= 1.0);
        // Hanging, the tip is 4 m from the target: the Gaussian margin's tail.
        if step == 0 {
            assert!(s.reward < 1.0e-3, "{}", s.reward);
        }
    }
}

/// A per-row step-cost probe for sizing `LANE_STEP_NS` by hand. It asserts nothing and its
/// numbers are smoke: run with `--ignored` in a release build.
#[test]
#[ignore = "timing smoke for sizing LANE_STEP_NS; not a check"]
fn articulated_row_step_cost_smoke() {
    use std::time::Instant;

    fn time<E: Env<ActionTensorLike = ContinuousAction>>(
        name: &str,
        mut env: E,
        action: ContinuousAction,
    ) {
        env.reset().expect("reset");
        let start = Instant::now();
        for _ in 0..2000 {
            let result = env.step(action.clone()).expect("step");
            if result.terminated {
                env.reset().expect("reset");
            }
        }
        eprintln!("{name}: {} ns/step", start.elapsed().as_nanos() / 2000);
    }
    time(
        "swimmer",
        SwimmerEnv::new(SwimmerConfig::default()).expect("env"),
        SwimmerEnv::action(&[0.5, -0.5]).expect("action"),
    );
    time(
        "acrobot",
        AcrobotSwingupEnv::new(AcrobotSwingupConfig::default()).expect("env"),
        AcrobotSwingupEnv::action(&[0.5]).expect("action"),
    );
    time(
        "finger_spin",
        FingerSpinEnv::new(FingerSpinConfig::default()).expect("env"),
        FingerSpinEnv::action(&[0.5; 2]).expect("action"),
    );
}
