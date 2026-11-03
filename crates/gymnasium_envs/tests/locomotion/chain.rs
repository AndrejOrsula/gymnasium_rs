//! The analytic-chain rows: Gymnasium InvertedPendulum, InvertedDoublePendulum and Swimmer, and
//! the Control Suite pendulum, acrobot, reacher and point-mass tasks. Each test drives a row with
//! a scripted or feedback controller and checks the reward and termination rules against values
//! recomputed from the published observation.

use gymnasium_core::{Env, Info, InfoValue};
use gymnasium_envs::*;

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
fn inverted_pendulum_falls_without_control_and_a_state_feedback_balances_it() {
    let mut env =
        InvertedPendulumEnv::new(InvertedPendulumConfig::default().with_seed(4)).expect("env");
    env.reset().expect("reset");
    let mut fell = None;
    for step in 0..500 {
        let result = env
            .step(InvertedPendulumEnv::action(&[0.0]).expect("action"))
            .expect("step");
        assert_eq!(result.reward, 1.0);
        if result.terminated {
            fell = Some(step);
            assert!(obs(&result.observation)[1].abs() > 0.2);
            break;
        }
    }
    assert!(fell.is_some(), "an uncontrolled pole should fall");

    let mut env =
        InvertedPendulumEnv::new(InvertedPendulumConfig::default().with_seed(4)).expect("env");
    let mut o = obs(&env.reset().expect("reset").observation);
    for step in 0..1000 {
        let (x, theta, v, omega) = (o[0], o[1], o[2], o[3]);
        let u = (1.0 * x + 12.0 * theta + 1.5 * v + 2.0 * omega).clamp(-3.0, 3.0);
        let result = env
            .step(InvertedPendulumEnv::action(&[u as f32]).expect("action"))
            .expect("step");
        assert!(!result.terminated, "fell at step {step}: {o:?}");
        o = obs(&result.observation);
    }
    assert!(o[0].abs() < 0.5 && o[1].abs() < 0.05, "drifted: {o:?}");
}

#[test]
fn inverted_double_pendulum_reward_and_observation_follow_the_tip() {
    let state = InvertedDoublePendulumState::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let mut env = InvertedDoublePendulumEnv::new(
        InvertedDoublePendulumConfig::default().with_initial_state(state),
    )
    .expect("env");
    let reset = obs(&env.reset().expect("reset").observation);
    assert_eq!(reset.len(), 11);
    assert_eq!(&reset[..5], &[0.0, 0.0, 0.0, 1.0, 1.0]);
    assert!(reset[8..].iter().all(|f| *f == 0.0), "no limit is active");
    let result = env
        .step(InvertedDoublePendulumEnv::action(&[0.0]).expect("action"))
        .expect("step");
    // Upright and nearly still: the tip is 1.2 m up, so the distance penalty is (1.2 - 2)^2.
    let tip = info(&result.info, "tip_height");
    assert!((tip - 1.2).abs() < 1.0e-6);
    let expected =
        10.0 - info(&result.info, "distance_penalty") - info(&result.info, "velocity_penalty");
    assert!((f64::from(result.reward) - expected).abs() < 1.0e-4);
    assert!((f64::from(result.reward) - (10.0 - 0.64)).abs() < 1.0e-3);

    // Tilted, it falls and the episode ends once the tip is 1 m up or lower.
    let tilted = InvertedDoublePendulumState::new([0.0, 0.3, -0.2], [0.0, 0.0, 0.0]);
    let mut env = InvertedDoublePendulumEnv::new(
        InvertedDoublePendulumConfig::default().with_initial_state(tilted),
    )
    .expect("env");
    env.reset().expect("reset");
    let mut ended = false;
    for _ in 0..200 {
        let result = env
            .step(InvertedDoublePendulumEnv::action(&[0.0]).expect("action"))
            .expect("step");
        if result.terminated {
            assert!(info(&result.info, "tip_height") <= 1.0);
            ended = true;
            break;
        }
    }
    assert!(ended, "the double pendulum should fall");

    // A cart driven into its limit shows the limit force in the constraint entry.
    let near_limit = InvertedDoublePendulumState::new([0.97, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let mut env = InvertedDoublePendulumEnv::new(
        InvertedDoublePendulumConfig::default().with_initial_state(near_limit),
    )
    .expect("env");
    env.reset().expect("reset");
    let mut saw_limit = false;
    for _ in 0..4 {
        let result = env
            .step(InvertedDoublePendulumEnv::action(&[0.2]).expect("action"))
            .expect("step");
        let o = obs(&result.observation);
        assert!(o[0] < 1.02, "the slider limit held: {o:?}");
        saw_limit |= o[8] < -1.0;
        if result.terminated {
            break;
        }
    }
    assert!(saw_limit, "the slider limit force should appear");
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
            let w = 2.0 * std::f64::consts::PI * 0.5 * t;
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
    let (forward, forward_return) = swim(-std::f64::consts::FRAC_PI_2);
    let (backward, _) = swim(std::f64::consts::FRAC_PI_2);
    eprintln!("swimmer: {forward} m (return {forward_return}) vs {backward} m");
    assert!(forward.abs() > 0.5, "the wave should propel: {forward}");
    assert!(forward * backward < 0.0, "mirrored waves swim apart");
}

#[test]
fn pendulum_pumping_swings_up_and_earns_the_upright_reward() {
    let state = PendulumSwingupState::new([std::f64::consts::PI], [0.1]);
    let mut env =
        PendulumSwingupEnv::new(PendulumSwingupConfig::default().with_initial_state(state))
            .expect("env");
    let mut o = obs(&env.reset().expect("reset").observation);
    let mut rewarded = 0;
    for _ in 0..1000 {
        let (cos, sin, omega) = (o[0], o[1], o[2]);
        let u = if cos > 0.85 {
            -(8.0 * sin.atan2(cos) + 1.0 * omega)
        } else {
            // Pump energy: push along the motion.
            omega.signum()
        };
        let result = env
            .step(PendulumSwingupEnv::action(&[u.clamp(-1.0, 1.0) as f32]).expect("action"))
            .expect("step");
        o = obs(&result.observation);
        let upright = o[0] >= 30.0_f64.to_radians().cos() - 1.0e-6;
        assert_eq!(result.reward, if upright { 1.0 } else { 0.0 }, "{o:?}");
        rewarded += usize::from(result.reward == 1.0);
    }
    eprintln!("pendulum upright steps: {rewarded}");
    assert!(
        rewarded > 150,
        "swing-up and balance earned {rewarded} steps"
    );
}

#[test]
fn acrobot_rewards_the_tip_on_target_and_its_sparse_twin_is_a_step() {
    let up = AcrobotSwingupState::new([0.0, 0.0], [0.0, 0.0]);
    let mut smooth = AcrobotSwingupEnv::new(AcrobotSwingupConfig::default().with_initial_state(up))
        .expect("env");
    let reset = obs(&smooth.reset().expect("reset").observation);
    assert_eq!(reset, vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
    let result = smooth
        .step(AcrobotSwingupEnv::action(&[0.0]).expect("action"))
        .expect("step");
    assert!(result.reward > 0.99, "upright reaches the target");

    let down = AcrobotSwingupState::new([std::f64::consts::PI, 0.0], [0.0, 0.0]);
    let mut smooth =
        AcrobotSwingupEnv::new(AcrobotSwingupConfig::default().with_initial_state(down))
            .expect("env");
    smooth.reset().expect("reset");
    let mut sparse = AcrobotSwingupSparseEnv::new(
        AcrobotSwingupSparseConfig::default().with_initial_state(down),
    )
    .expect("env");
    sparse.reset().expect("reset");
    for step in 0..300 {
        let a = ((step as f64) * 0.05).sin() as f32;
        let s = smooth
            .step(AcrobotSwingupEnv::action(&[a]).expect("action"))
            .expect("step");
        let p = sparse
            .step(AcrobotSwingupSparseEnv::action(&[a]).expect("action"))
            .expect("step");
        assert_eq!(obs(&s.observation), obs(&p.observation), "same dynamics");
        let distance = info(&s.info, "to_target");
        let inside = distance <= 0.2;
        assert_eq!(p.reward, if inside { 1.0 } else { 0.0 });
        assert!(s.reward > 0.0 && s.reward <= 1.0);
        // Hanging, the tip is 4 m from the target: the Gaussian margin's tail.
        if step == 0 {
            assert!(s.reward < 1.0e-3, "{}", s.reward);
        }
    }
}

/// Joint targets placing the reacher fingertip (both links 0.12 m) at `(x, y)`.
fn reacher_ik(x: f64, y: f64) -> (f64, f64) {
    let l = 0.12;
    let d2 = (x * x + y * y).min((2.0 * l) * (2.0 * l) * 0.999);
    let wrist = ((d2 - 2.0 * l * l) / (2.0 * l * l)).clamp(-1.0, 1.0).acos();
    let shoulder = y.atan2(x) - (l * wrist.sin()).atan2(l + l * wrist.cos());
    (shoulder, wrist)
}

macro_rules! reach {
    ($env:ident, $config:ident, $radii:expr, $threshold:expr) => {{
        let mut env = $env::new($config::default().with_seed(7)).expect("env");
        let mut o = obs(&env.reset().expect("reset").observation);
        let state = env.state().expect("state").qpos;
        let (shoulder_goal, wrist_goal) = reacher_ik(state[2], state[3]);
        let wrap = |a: f64| {
            (a + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI) - std::f64::consts::PI
        };
        let mut rewarded = 0;
        for _ in 0..1000 {
            let u = [
                (4.0 * wrap(shoulder_goal - o[0]) - 0.4 * o[4]).clamp(-1.0, 1.0) as f32,
                (4.0 * wrap(wrist_goal - o[1]) - 0.4 * o[5]).clamp(-1.0, 1.0) as f32,
            ];
            let result = env.step($env::action(&u).expect("action")).expect("step");
            o = obs(&result.observation);
            let distance = o[2].hypot(o[3]);
            assert_eq!(result.reward, if distance <= $radii { 1.0 } else { 0.0 });
            assert!((info(&result.info, "finger_to_target_dist") - distance).abs() < 1.0e-6);
            rewarded += usize::from(result.reward == 1.0);
        }
        eprintln!("{}: {rewarded} rewarded steps", stringify!($env));
        assert!(rewarded > $threshold, "{}: {rewarded}", stringify!($env));
    }};
}

#[test]
fn reacher_joint_feedback_reaches_the_target_and_the_hard_target_is_smaller() {
    reach!(ReacherEasyEnv, ReacherEasyConfig, 0.06, 500);
    reach!(ReacherHardEnv, ReacherHardConfig, 0.025, 300);
}

#[test]
fn point_mass_feedback_settles_on_the_target_and_reward_prices_control() {
    let mut env = PointMassEasyEnv::new(PointMassEasyConfig::default().with_seed(2)).expect("env");
    let mut o = obs(&env.reset().expect("reset").observation);
    assert!(o[0].abs() <= 0.29 && o[1].abs() <= 0.29);
    let mut last = 0.0;
    for _ in 0..1000 {
        let u = [
            (-40.0 * o[0] - 5.0 * o[2]).clamp(-1.0, 1.0) as f32,
            (-40.0 * o[1] - 5.0 * o[3]).clamp(-1.0, 1.0) as f32,
        ];
        let result = env
            .step(PointMassEasyEnv::action(&u).expect("action"))
            .expect("step");
        o = obs(&result.observation);
        last = f64::from(result.reward);
    }
    eprintln!("point mass settled at {o:?}, reward {last}");
    assert!(o[0].hypot(o[1]) < 0.015, "{o:?}");
    assert!(last > 0.79, "on target with little control: {last}");
    // Full control on the target costs a fifth of the reward.
    let still = PointMassEasyState::new([0.0, 0.0], [0.0, 0.0]);
    let mut env = PointMassEasyEnv::new(PointMassEasyConfig::default().with_initial_state(still))
        .expect("env");
    env.reset().expect("reset");
    let pushed = env
        .step(PointMassEasyEnv::action(&[1.0, -1.0]).expect("action"))
        .expect("step");
    assert!(
        (f64::from(pushed.reward) - 0.8).abs() < 1.0e-3,
        "{}",
        pushed.reward
    );
}

#[test]
fn chain_rows_step_cheaply() {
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
        "inverted_pendulum",
        InvertedPendulumEnv::new(InvertedPendulumConfig::default()).expect("env"),
        InvertedPendulumEnv::action(&[0.0]).expect("action"),
    );
    time(
        "inverted_double_pendulum",
        InvertedDoublePendulumEnv::new(InvertedDoublePendulumConfig::default()).expect("env"),
        InvertedDoublePendulumEnv::action(&[0.0]).expect("action"),
    );
    time(
        "swimmer",
        SwimmerEnv::new(SwimmerConfig::default()).expect("env"),
        SwimmerEnv::action(&[0.5, -0.5]).expect("action"),
    );
    time(
        "pendulum",
        PendulumSwingupEnv::new(PendulumSwingupConfig::default()).expect("env"),
        PendulumSwingupEnv::action(&[0.5]).expect("action"),
    );
    time(
        "acrobot",
        AcrobotSwingupEnv::new(AcrobotSwingupConfig::default()).expect("env"),
        AcrobotSwingupEnv::action(&[0.5]).expect("action"),
    );
    time(
        "reacher",
        ReacherEasyEnv::new(ReacherEasyConfig::default()).expect("env"),
        ReacherEasyEnv::action(&[0.5, 0.5]).expect("action"),
    );
    time(
        "point_mass",
        PointMassEasyEnv::new(PointMassEasyConfig::default()).expect("env"),
        PointMassEasyEnv::action(&[0.5, 0.5]).expect("action"),
    );
}
