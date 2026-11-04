//! Ant, Humanoid and HumanoidStandup semantics: reward decomposition, health, action bounds and
//! the quaternion.

use gymnasium_core::{Env, Info, InfoValue, Space};
use gymnasium_envs::*;

fn info(info: &Info, key: &str) -> f64 {
    match info.get(key) {
        Some(InfoValue::F64(value)) => *value,
        other => panic!("{key}: {other:?}"),
    }
}

fn gait(nu: usize, bound: f32, step: usize) -> Vec<f32> {
    (0..nu)
        .map(|j| bound * ((step as f32) * 0.3 + j as f32 * 1.1).sin())
        .collect()
}

#[test]
fn ant_reward_is_survival_plus_torso_progress_less_control_and_a_gait_stays_healthy() {
    let params = AntParams::default();
    let mut env = AntEnv::new(AntConfig::default().with_seed(1)).expect("env");
    env.reset().expect("reset");
    for step in 0..200 {
        let before = env.state().expect("state").qpos[0];
        let action = gait(8, 1.0, step);
        let result = env
            .step(AntEnv::action(&action).expect("action"))
            .expect("step");
        let after = env.state().expect("state").qpos[0];
        let velocity = (after - before) / AntEnv::dt();
        let control =
            params.ctrl_cost_weight * action.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>();
        let expected = params.healthy_reward + params.forward_reward_weight * velocity - control;
        assert!(
            (f64::from(result.reward) - expected).abs() < 1.0e-4,
            "step {step}"
        );
        assert!((info(&result.info, "x_velocity") - velocity).abs() < 1.0e-9);
        assert!(
            !result.terminated,
            "an Ant gait should stay healthy, fell at {step}"
        );
        assert!(env.observation_space().contains(&result.observation));
    }
}

#[test]
fn ant_and_humanoid_terminate_when_the_torso_leaves_the_healthy_band() {
    let mut low = [0.0; 15];
    low[2] = 0.1;
    low[3] = 1.0;
    let mut env =
        AntEnv::new(AntConfig::default().with_initial_state(AntState::new(low, [0.0; 14])))
            .expect("env");
    env.reset().expect("reset");
    assert!(
        env.step(AntEnv::action(&[0.0; 8]).expect("action"))
            .expect("step")
            .terminated
    );

    let mut humanoid = HumanoidEnv::new(HumanoidConfig::default().with_seed(2)).expect("humanoid");
    humanoid.reset().expect("reset");
    let mut fell = None;
    for step in 0..400 {
        let result = humanoid
            .step(HumanoidEnv::action(&[0.0; 17]).expect("action"))
            .expect("step");
        let z = humanoid.state().expect("state").qpos[2];
        // Gymnasium's Humanoid is healthy strictly inside (1, 2).
        assert_eq!(result.terminated, !(z > 1.0 && z < 2.0), "step {step}");
        if result.terminated {
            fell = Some(step);
            break;
        }
    }
    assert!(fell.is_some(), "an unactuated humanoid must fall");
}

#[test]
fn humanoid_prices_the_action_as_given_and_rewards_center_of_mass_progress() {
    let params = HumanoidParams::default();
    let mut env = HumanoidEnv::new(HumanoidConfig::default().with_seed(3)).expect("env");
    assert_eq!(env.action_dim(), 17);
    env.reset().expect("reset");
    let result = env
        .step(HumanoidEnv::action(&[1.0; 17]).expect("action"))
        .expect("step");
    // The actuators see the action clipped to 0.4; the cost prices it as given, as Gymnasium
    // prices `data.ctrl`.
    let control = params.ctrl_cost_weight * 17.0;
    assert!((info(&result.info, "reward_quadctrl") + control).abs() < 1.0e-6);
    let parts = info(&result.info, "reward_linvel")
        + info(&result.info, "reward_alive")
        + info(&result.info, "reward_quadctrl");
    assert!((parts - f64::from(result.reward)).abs() < 1.0e-4);
    assert!(
        (info(&result.info, "reward_linvel")
            - params.forward_reward_weight * info(&result.info, "x_velocity"))
        .abs()
            < 1.0e-9
    );
    assert_eq!(
        info(&result.info, "forward_reward"),
        info(&result.info, "reward_linvel")
    );
}

#[test]
fn pinned_states_need_a_unit_quaternion() {
    let mut qpos = [0.0; 15];
    qpos[2] = 0.75;
    qpos[3] = 0.5;
    assert!(
        AntEnv::new(AntConfig::default().with_initial_state(AntState::new(qpos, [0.0; 14])))
            .is_err()
    );
    qpos[3] = 1.0;
    assert!(
        AntEnv::new(AntConfig::default().with_initial_state(AntState::new(qpos, [0.0; 14])))
            .is_ok()
    );
}

#[test]
fn the_published_quaternion_stays_unit_and_continuous_through_a_tumble() {
    let mut qvel = [0.0; 14];
    qvel[3] = 6.0;
    qvel[4] = 4.0;
    let mut qpos = [0.0; 15];
    qpos[2] = 3.0;
    qpos[3] = 1.0;
    let params = AntParams {
        terminate_when_unhealthy: false,
        ..AntParams::default()
    };
    let mut env = AntEnv::new(
        AntConfig::default()
            .with_params(params)
            .with_initial_state(AntState::new(qpos, qvel)),
    )
    .expect("env");
    env.reset().expect("reset");
    let mut previous = env.state().expect("state").qpos;
    for _ in 0..40 {
        env.step(AntEnv::action(&[0.0; 8]).expect("action"))
            .expect("step");
        let q = env.state().expect("state").qpos;
        let norm: f64 = q[3..7].iter().map(|v| v * v).sum();
        assert!((norm - 1.0).abs() < 1.0e-9);
        let continuity: f64 = q[3..7]
            .iter()
            .zip(&previous[3..7])
            .map(|(a, b)| a * b)
            .sum();
        assert!(continuity > 0.0, "the quaternion flipped hemisphere");
        previous = q;
    }
}

#[test]
fn humanoid_standup_starts_lying_stays_stable_and_pays_for_torso_height() {
    let params = HumanoidStandupParams::default();
    let mut env =
        HumanoidStandupEnv::new(HumanoidStandupConfig::default().with_seed(3)).expect("env");
    env.reset().expect("reset");
    let start = env.state().expect("state").qpos;
    assert!((start[2] - 0.105).abs() < 0.02, "lying start: {start:?}");
    // `humanoidstandup.xml` lays the body out on its back, so the root starts unrotated.
    assert!((start[3] - 1.0).abs() < 0.02, "unrotated root: {start:?}");
    let mut heights = Vec::new();
    for step in 0..300 {
        let action = gait(17, 0.4, step);
        let result = env
            .step(HumanoidStandupEnv::action(&action).expect("action"))
            .expect("step");
        assert!(!result.terminated, "stand-up never terminates");
        let qpos = env.state().expect("state").qpos;
        let control =
            params.ctrl_cost_weight * action.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>();
        let expected = qpos[2] / 0.003 - control + 1.0;
        assert!(
            (f64::from(result.reward) - expected).abs() < 1.0e-2,
            "step {step}: {} vs {expected}",
            result.reward
        );
        assert!((info(&result.info, "reward_linup") - qpos[2] / 0.003).abs() < 1.0e-9);
        assert!(env.observation_space().contains(&result.observation));
        heights.push(qpos[2]);
    }
    let highest = heights.iter().copied().fold(f64::MIN, f64::max);
    eprintln!("standup torso height range up to {highest}");
    assert!(
        highest < 0.8,
        "random flailing should not stand it up: {highest}"
    );
    assert!(
        heights.iter().all(|z| *z > 0.0),
        "the body stays on the ground"
    );
}
