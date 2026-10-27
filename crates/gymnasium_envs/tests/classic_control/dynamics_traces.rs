//! Per-env dynamics contracts: golden traces minted from Gymnasium's reference
//! equations plus live Python Gymnasium parity smokes (skipped only when the
//! interpreter is absent and the explicit opt-out is set).

use gymnasium_core::{Env, RenderMode};
use gymnasium_envs::{
    AcrobotConfig, AcrobotEnv, AcrobotState, CartPoleConfig, CartPoleEnv, CartPoleState,
    MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS, MOUNTAIN_CAR_MAX_EPISODE_STEPS, MountainCarConfig,
    MountainCarContinuousConfig, MountainCarContinuousEnv, MountainCarContinuousState,
    MountainCarEnv, MountainCarState, PendulumConfig, PendulumEnv, PendulumState, PointMassConfig,
    PointMassEnv, PointMassState,
};
use ndarray::{Array, ArrayD, Axis, IxDyn};

use crate::support;

#[test]
fn cart_pole_trace_matches_gymnasium_equations() {
    let mut env = CartPoleEnv::new(
        CartPoleConfig::default()
            .with_initial_state(CartPoleState::new(0.0, 0.0, 0.05, 0.0))
            .with_render_mode(RenderMode::Text),
    )
    .unwrap();

    let reset = env.reset().unwrap();
    support::assert_observation_close(&reset.observation, &[0.0, 0.0, 0.05, 0.0]);

    let step = env.step(CartPoleEnv::action(1).unwrap()).unwrap();
    assert_eq!(step.reward, 1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    support::assert_close(state.x, 0.0);
    support::assert_close(state.x_dot, 0.194370546605301);
    support::assert_close(state.theta, 0.05);
    support::assert_close(state.theta_dot, -0.2764975752871551);

    let step = env.step(CartPoleEnv::action(0).unwrap()).unwrap();
    assert_eq!(step.reward, 1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    support::assert_close(state.x, 0.0038874109321060204);
    support::assert_close(state.x_dot, -0.0014277685738404988);
    support::assert_close(state.theta, 0.0444700484942569);
    support::assert_close(state.theta_dot, 0.031526727883519345);

    env.render().unwrap();
}

#[test]
fn mountain_car_trace_matches_gymnasium_equations() {
    let mut env = MountainCarEnv::new(
        MountainCarConfig::default()
            .with_initial_state(MountainCarState::new(-0.5, 0.0))
            .with_render_mode(RenderMode::Text),
    )
    .unwrap();

    let reset = env.reset().unwrap();
    support::assert_observation_close(&reset.observation, &[-0.5, 0.0]);

    let step = env.step(MountainCarEnv::action(2).unwrap()).unwrap();
    assert_eq!(step.reward, -1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    support::assert_close(state.position, -0.49917684300416926);
    support::assert_close(state.velocity, 0.0008231569958307428);

    env.step(MountainCarEnv::action(1).unwrap()).unwrap();
    let state = env.state().unwrap();
    support::assert_close(state.position, -0.49853668667935325);
    support::assert_close(state.velocity, 0.0006401563248160245);

    env.step(MountainCarEnv::action(0).unwrap()).unwrap();
    let state = env.state().unwrap();
    support::assert_close(state.position, -0.4990843189772845);
    support::assert_close(state.velocity, -0.0005476322979312693);

    env.render().unwrap();
}

#[test]
fn cart_pole_trace_matches_python_gymnasium() {
    let Some(trace) = support::python_gymnasium_trace(
        "CartPole-v1",
        &[0.0, 0.0, 0.05, 0.0],
        &support::TraceActions::Discrete(&[1, 0]),
    )
    .unwrap() else {
        return;
    };

    let mut env = CartPoleEnv::new(
        CartPoleConfig::default().with_initial_state(CartPoleState::new(0.0, 0.0, 0.05, 0.0)),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    support::assert_observation_close(&reset.observation, trace.reset_observation());

    for (action, expected_step) in [1, 0].into_iter().zip(trace.steps()) {
        let step = env.step(CartPoleEnv::action(action).unwrap()).unwrap();
        support::assert_observation_close(&step.observation, expected_step.observation());
        assert_eq!(step.reward, expected_step.reward() as f32);
        assert_eq!(step.terminated, expected_step.terminated());
        assert_eq!(step.truncated, expected_step.truncated());
    }
}

#[test]
fn mountain_car_trace_matches_python_gymnasium() {
    let Some(trace) = support::python_gymnasium_trace(
        "MountainCar-v0",
        &[-0.5, 0.0],
        &support::TraceActions::Discrete(&[2, 1, 0]),
    )
    .unwrap() else {
        return;
    };

    let mut env = MountainCarEnv::new(
        MountainCarConfig::default().with_initial_state(MountainCarState::new(-0.5, 0.0)),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    support::assert_observation_close(&reset.observation, trace.reset_observation());

    for (action, expected_step) in [2, 1, 0].into_iter().zip(trace.steps()) {
        let step = env.step(MountainCarEnv::action(action).unwrap()).unwrap();
        support::assert_observation_close(&step.observation, expected_step.observation());
        assert_eq!(step.reward, expected_step.reward() as f32);
        assert_eq!(step.terminated, expected_step.terminated());
        assert_eq!(step.truncated, expected_step.truncated());
    }
}

#[test]
fn acrobot_trace_matches_gymnasium_equations() {
    // Golden values minted from Gymnasium 1.3.0's Acrobot-v1 (float64 state,
    // initial state set directly and stepped with actions [0, 2, 1, 2]).
    let mut env = AcrobotEnv::new(
        AcrobotConfig::default()
            .with_initial_state(AcrobotState::new(0.1, -0.2, 0.3, -0.1))
            .with_render_mode(RenderMode::Text),
    )
    .unwrap();

    let reset = env.reset().unwrap();
    support::assert_observation_close(
        &reset.observation,
        &[
            0.995_004_165_278_025_8,
            0.099_833_416_646_828_15,
            0.980_066_577_841_241_6,
            -0.198_669_330_795_061_22,
            0.3,
            -0.1,
        ],
    );

    // action 0 -> torque -1.0
    let step = env.step(AcrobotEnv::action(0).unwrap()).unwrap();
    assert_eq!(step.reward, -1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    support::assert_close(state.theta1, 0.154_788_489_311_135_23);
    support::assert_close(state.theta2, -0.221_739_079_796_511_3);
    support::assert_close(state.dtheta1, 0.236_329_011_462_607);
    support::assert_close(state.dtheta2, -0.105_700_298_817_933_68);

    // action 2 -> torque +1.0
    let step = env.step(AcrobotEnv::action(2).unwrap()).unwrap();
    assert_eq!(step.reward, -1.0);
    let state = env.state().unwrap();
    support::assert_close(state.theta1, 0.164_132_169_602_724_86);
    support::assert_close(state.theta2, -0.170_013_242_476_457_24);
    support::assert_close(state.dtheta1, -0.143_130_751_927_691_42);
    support::assert_close(state.dtheta2, 0.615_345_708_406_286_3);

    // action 1 -> torque 0.0
    let step = env.step(AcrobotEnv::action(1).unwrap()).unwrap();
    assert_eq!(step.reward, -1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    support::assert_close(state.theta1, 0.114_380_948_959_115_91);
    support::assert_close(state.theta2, -0.019_532_127_907_636_032);
    support::assert_close(state.dtheta1, -0.339_374_073_219_954_3);
    support::assert_close(state.dtheta2, 0.855_679_935_722_006_3);

    // action 2 -> torque +1.0
    let step = env.step(AcrobotEnv::action(2).unwrap()).unwrap();
    assert_eq!(step.reward, -1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    support::assert_close(state.theta1, 0.023_022_015_633_677_853);
    support::assert_close(state.theta2, 0.190_019_752_670_727_46);
    support::assert_close(state.dtheta1, -0.548_175_334_464_791_9);
    support::assert_close(state.dtheta2, 1.187_443_711_339_282);

    env.render().unwrap();
}

/// Gymnasium's `**2` on Python floats and numpy scalars is a libm `pow` call, which rounds
/// differently from `x * x` for some inputs. From this state the two disagree in the last bit
/// of the second joint velocity after one step; the expected state was minted from Gymnasium
/// 1.3.0's `AcrobotEnv.step`.
#[test]
fn acrobot_dynamics_square_like_the_reference_bit_for_bit() {
    let mut env = AcrobotEnv::new(
        AcrobotConfig::default().with_initial_state(AcrobotState::new(
            2.6250910980189737,
            -0.5491858564297045,
            10.135997565307541,
            -18.341510886586985,
        )),
    )
    .unwrap();
    env.reset().unwrap();
    env.step(AcrobotEnv::action(2).unwrap()).unwrap();

    let state = env.state().unwrap();
    assert_eq!(
        [state.theta1, state.theta2, state.dtheta1, state.dtheta2],
        [
            -1.7615101372158524,
            2.701209269063475,
            9.441534924844753,
            -14.239308687697761,
        ]
    );
}

#[test]
fn acrobot_trace_matches_python_gymnasium() {
    let actions = [0_usize, 2, 1, 2];
    let Some(trace) = support::python_gymnasium_trace(
        "Acrobot-v1",
        &[0.1, -0.2, 0.3, -0.1],
        &support::TraceActions::Discrete(&actions),
    )
    .unwrap() else {
        return;
    };

    let mut env = AcrobotEnv::new(
        AcrobotConfig::default().with_initial_state(AcrobotState::new(0.1, -0.2, 0.3, -0.1)),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    support::assert_observation_close(&reset.observation, trace.reset_observation());

    for (action, expected_step) in actions.into_iter().zip(trace.steps()) {
        let step = env.step(AcrobotEnv::action(action).unwrap()).unwrap();
        support::assert_observation_close(&step.observation, expected_step.observation());
        assert_eq!(step.reward, expected_step.reward() as f32);
        assert_eq!(step.terminated, expected_step.terminated());
        assert_eq!(step.truncated, expected_step.truncated());
    }
}

#[test]
fn pendulum_trace_matches_gymnasium_equations() {
    // Golden values minted from Gymnasium 1.3.0's Pendulum-v1 (float64 state,
    // initial state set directly, stepped with f32 action arrays). The reward
    // is asserted via `as f32` equality: the Rust env reproduces the reference
    // float64 cost bit-for-bit (including the f32-squared torque term), so the
    // f32 cast of both sides must agree exactly.
    let mut env = PendulumEnv::new(
        PendulumConfig::default()
            .with_initial_state(PendulumState::new(0.3, -0.5))
            .with_render_mode(RenderMode::Text),
    )
    .unwrap();

    let reset = env.reset().unwrap();
    support::assert_observation_close(
        &reset.observation,
        &[0.955_336_489_125_606, 0.295_520_206_661_339_57, -0.5],
    );

    let expected = [
        // (action, theta, thetadot, reward)
        (
            0.5,
            0.289_832_007_749_800_2,
            -0.203_359_845_003_995_34,
            -0.115_250_000_011_874_27,
        ),
        (
            -2.0,
            0.275_381_187_131_814_9,
            -0.289_016_412_359_705_6,
            -0.092_138_115_562_275_1,
        ),
        (
            2.0,
            0.286_127_133_313_311_7,
            0.214_918_923_629_935_3,
            -0.088_187_847_077_444_95,
        ),
        (
            0.0,
            0.307_457_039_710_651_2,
            0.426_598_127_946_790_1,
            -0.086_487_750_791_518_55,
        ),
    ];
    for (action, theta, thetadot, reward) in expected {
        let step = env.step(PendulumEnv::action(action).unwrap()).unwrap();
        assert_eq!(step.reward, reward as f32);
        assert!(!step.terminated);
        assert!(!step.truncated);
        let state = env.state().unwrap();
        support::assert_close(state.theta, theta);
        support::assert_close(state.thetadot, thetadot);
    }

    // Second trace: exercises the +8 velocity clip, the accumulating
    // (unwrapped) state angle, and angle normalization in the cost.
    let mut env = PendulumEnv::new(
        PendulumConfig::default().with_initial_state(PendulumState::new(3.0, 7.9)),
    )
    .unwrap();
    env.reset().unwrap();

    let expected = [
        (2.0, 3.4, 8.0, -15.245_000_000_189_99),
        (2.0, 3.8, 8.0, -14.716_757_515_726_233),
        (
            -2.0,
            4.162_055_329_089_648,
            7.241_106_581_792_961,
            -12.570_209_269_982_566,
        ),
        (
            1.5,
            4.503_397_530_204_082,
            6.826_844_022_288_685,
            -9.744_804_836_976_332,
        ),
    ];
    for (action, theta, thetadot, reward) in expected {
        let step = env.step(PendulumEnv::action(action).unwrap()).unwrap();
        assert_eq!(step.reward, reward as f32);
        assert!(!step.terminated);
        let state = env.state().unwrap();
        support::assert_close(state.theta, theta);
        support::assert_close(state.thetadot, thetadot);
    }

    // Third trace: NON-dyadic torques (not exactly representable in f32). This
    // is what pins the f32 dynamics precision — numpy computes the torque term
    // `3.0 / (m * l**2) * u` with `u` still float32, so promoting the torque to
    // f64 before that multiply diverges by ~1e-9, which the 1e-12 assert_close
    // below catches. The dyadic-torque traces above cannot exercise this.
    let mut env = PendulumEnv::new(
        PendulumConfig::default().with_initial_state(PendulumState::new(0.3, -0.5)),
    )
    .unwrap();
    env.reset().unwrap();

    let expected = [
        (
            0.1,
            0.286_832_007_779_602_55,
            -0.263_359_844_407_948_9,
            -0.115_010_000_001_566_28,
        ),
        (
            -0.3,
            0.282_023_331_198_838_3,
            -0.096_173_531_615_284_36,
            -0.089_298_441_460_176_32,
        ),
        (
            0.7,
            0.292_900_889_942_446,
            0.217_551_174_872_153_64,
            -0.080_952_094_164_636_68,
        ),
    ];
    for (action, theta, thetadot, reward) in expected {
        let step = env.step(PendulumEnv::action(action).unwrap()).unwrap();
        assert_eq!(step.reward, reward as f32);
        assert!(!step.terminated);
        let state = env.state().unwrap();
        support::assert_close(state.theta, theta);
        support::assert_close(state.thetadot, thetadot);
    }

    env.render().unwrap();
}

#[test]
fn pendulum_trace_matches_python_gymnasium() {
    let actions = [1.5, -0.5, 2.0, -2.0];
    let Some(trace) = support::python_gymnasium_trace(
        "Pendulum-v1",
        &[-1.2, 0.7],
        &support::TraceActions::Continuous(&actions),
    )
    .unwrap() else {
        return;
    };

    let mut env = PendulumEnv::new(
        PendulumConfig::default().with_initial_state(PendulumState::new(-1.2, 0.7)),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    support::assert_observation_close(&reset.observation, trace.reset_observation());

    for (action, expected_step) in actions.into_iter().zip(trace.steps()) {
        let step = env
            .step(PendulumEnv::action(action as f32).unwrap())
            .unwrap();
        support::assert_observation_close(&step.observation, expected_step.observation());
        assert_eq!(step.reward, expected_step.reward() as f32);
        assert_eq!(step.terminated, expected_step.terminated());
        assert_eq!(step.truncated, expected_step.truncated());
    }
}

#[test]
fn mountain_car_continuous_trace_matches_gymnasium_equations() {
    // Golden f64 values from the reference dynamics (minted independently, cross-
    // checked against Gymnasium 1.3.0's MountainCarContinuous-v0 at f32 tolerance
    // by the parity test below). The env carries f64 state like the discrete
    // MountainCar, where Gymnasium stores float32 state for this env (see
    // `MountainCarContinuousState`); the observation is the f32 cast.

    // Trace A: out-of-bounds forces. The dynamics see the CLIPPED force (+-1),
    // but the reward penalty `-0.1 * a^2` uses the RAW action — so a=2.0 gives the
    // same motion as a=1.0 yet a bigger penalty.
    let mut env = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default()
            .with_initial_state(MountainCarContinuousState::new(-0.5, 0.0))
            .with_render_mode(RenderMode::Text),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    support::assert_observation_close(&reset.observation, &[-0.5, 0.0]);

    let expected = [
        // (action, position, velocity, reward)
        (
            2.0,
            -0.498_676_843_004_169_26,
            0.001_323_156_995_830_742_8,
            -0.4,
        ),
        (
            -3.0,
            -0.499_040_426_411_806_85,
            -0.000_363_583_407_637_571_7,
            -0.9,
        ),
        (
            1.0,
            -0.498_088_030_854_773_4,
            0.000_952_395_557_033_458_1,
            -0.1,
        ),
        (
            0.5,
            -0.496_576_779_161_636_3,
            0.001_511_251_693_137_068_5,
            -0.025,
        ),
    ];
    for (action, position, velocity, reward) in expected {
        let step = env
            .step(MountainCarContinuousEnv::action(action).unwrap())
            .unwrap();
        assert_eq!(step.reward, reward as f32);
        assert!(!step.terminated);
        assert!(!step.truncated);
        let state = env.state().unwrap();
        support::assert_close(state.position, position);
        support::assert_close(state.velocity, velocity);
    }
    env.render().unwrap();

    // Trace B: crossing the goal (position >= 0.45, velocity >= 0) TERMINATES and
    // pays the one-off +100 (minus the action penalty): 100 - 0.1 = 99.9.
    let mut env = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default()
            .with_initial_state(MountainCarContinuousState::new(0.44, 0.05)),
    )
    .unwrap();
    env.reset().unwrap();
    let step = env
        .step(MountainCarContinuousEnv::action(1.0).unwrap())
        .unwrap();
    assert_eq!(step.reward, 99.9_f32);
    assert!(step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    support::assert_close(state.position, 0.490_879_561_370_869_1);
    support::assert_close(state.velocity, 0.050_879_561_370_869_075);

    // Trace C: at the left wall the position clamps to -1.2 and a still-negative
    // velocity is zeroed (the inelastic stop).
    let mut env = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default()
            .with_initial_state(MountainCarContinuousState::new(-1.19, -0.06)),
    )
    .unwrap();
    env.reset().unwrap();
    let step = env
        .step(MountainCarContinuousEnv::action(-1.0).unwrap())
        .unwrap();
    assert_eq!(step.reward, (-0.1_f32));
    assert!(!step.terminated);
    let state = env.state().unwrap();
    support::assert_close(state.position, -1.2);
    support::assert_close(state.velocity, 0.0);
}

#[test]
fn mountain_car_continuous_trace_matches_python_gymnasium() {
    let actions = [1.0, -0.5, 0.8, -1.0];
    let Some(trace) = support::python_gymnasium_trace(
        "MountainCarContinuous-v0",
        &[-0.5, 0.0],
        &support::TraceActions::Continuous(&actions),
    )
    .unwrap() else {
        return;
    };

    let mut env = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default()
            .with_initial_state(MountainCarContinuousState::new(-0.5, 0.0)),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    support::assert_observation_close(&reset.observation, trace.reset_observation());

    for (action, expected_step) in actions.into_iter().zip(trace.steps()) {
        let step = env
            .step(MountainCarContinuousEnv::action(action as f32).unwrap())
            .unwrap();
        support::assert_observation_close(&step.observation, expected_step.observation());
        assert_eq!(step.reward, expected_step.reward() as f32);
        assert_eq!(step.terminated, expected_step.terminated());
        assert_eq!(step.truncated, expected_step.truncated());
    }
}

#[test]
fn point_mass_trace_matches_reference_equations() {
    // Golden f64 values minted from this env's OWN documented dynamics (PointMass is original
    // to this repository — there is no Python Gymnasium counterpart, so there is no parity
    // smoke; these traces plus the config/checker/registry suites are its whole pin).
    //
    // Trace A: mixed in/out-of-bounds thrusts from a pinned state. The dynamics see the
    // per-dimension CLIPPED thrust (dim 0 into [-1, 1], dim 1 into [-2, 2]) while the
    // `-0.05*|a|^2` penalty uses the RAW action — so a=(3, 0) moves like (1, 0) but pays the
    // raw 0.45 penalty. Rewards score the POST-step position and are always <= 0.
    let mut env = PointMassEnv::new(
        PointMassConfig::default()
            .with_initial_state(PointMassState::new(2.0, -1.0, 0.0, 0.0))
            .with_render_mode(RenderMode::Text),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    support::assert_observation_close(&reset.observation, &[2.0, -1.0, 0.0, 0.0]);

    let expected = [
        // (action, x, y, vx, vy, reward)
        (
            (1.0, -2.0),
            2.002_5,
            -1.005,
            0.05,
            -0.1,
            -2.490_542_624_008_746_5,
        ),
        (
            (0.5, 0.25),
            2.006_237_5,
            -1.009_35,
            0.074_750_000_000_000_01,
            -0.087_000_000_000_000_01,
            -2.261_460_329_873_107_5,
        ),
        (
            (3.0, 0.0),
            2.012_456_312_5,
            -1.013_678_25,
            0.124_376_25,
            -0.086_565,
            -2.703_336_194_233_821,
        ),
        (
            (-1.0, 2.0),
            2.016_144_030_937_5,
            -1.012_984_858_75,
            0.073_754_368_750_000_01,
            0.013_867_825_000_000_002,
            -2.506_318_921_948_24,
        ),
    ];
    for ((ax, ay), x, y, vx, vy, reward) in expected {
        let step = env.step(PointMassEnv::action(ax, ay).unwrap()).unwrap();
        assert_eq!(step.reward, reward as f32);
        assert!(step.reward <= 0.0, "PointMass reward is dense and <= 0");
        assert!(!step.terminated, "PointMass never terminates");
        assert!(!step.truncated);
        let state = env.state().unwrap();
        support::assert_close(state.x, x);
        support::assert_close(state.y, y);
        support::assert_close(state.vx, vx);
        support::assert_close(state.vy, vy);
    }
    env.render().unwrap();

    // Trace B: hitting the +x wall clamps the position to the arena bound and zeroes the
    // outward velocity COMPONENT (the y axis is untouched).
    let mut env = PointMassEnv::new(
        PointMassConfig::default().with_initial_state(PointMassState::new(2.99, 0.0, 4.9, 0.0)),
    )
    .unwrap();
    env.reset().unwrap();
    let step = env.step(PointMassEnv::action(0.0, 0.0).unwrap()).unwrap();
    assert_eq!(step.reward, -3.0_f32);
    let state = env.state().unwrap();
    support::assert_close(state.x, 3.0);
    support::assert_close(state.vx, 0.0);
    support::assert_close(state.y, 0.0);
    support::assert_close(state.vy, 0.0);

    // Trace C: the per-component velocity clamp (+-5) engages before the position update.
    let mut env = PointMassEnv::new(
        PointMassConfig::default().with_initial_state(PointMassState::new(0.0, 0.0, 4.99, 0.0)),
    )
    .unwrap();
    env.reset().unwrap();
    env.step(PointMassEnv::action(1.0, 0.0).unwrap()).unwrap();
    let state = env.state().unwrap();
    support::assert_close(state.vx, 5.0);
    support::assert_close(state.x, 0.25);
}

#[test]
fn point_mass_reads_a_reversed_stride_action_in_logical_order() {
    // A reversed view is contiguous in memory but its memory order is [ay, ax]; the thrust must
    // still be read as [ax, ay].
    let run = |action: ArrayD<f32>| {
        let mut env = PointMassEnv::new(
            PointMassConfig::default().with_initial_state(PointMassState::new(0.0, 0.0, 0.0, 0.0)),
        )
        .unwrap();
        env.reset().unwrap();
        env.step(action).unwrap();
        env.state().unwrap()
    };
    let mut reversed = PointMassEnv::action(-0.5, 1.0).unwrap();
    reversed.invert_axis(Axis(0));
    assert_eq!(reversed.iter().copied().collect::<Vec<_>>(), [1.0, -0.5]);
    assert_eq!(run(reversed), run(PointMassEnv::action(1.0, -0.5).unwrap()));
}

#[test]
fn point_mass_seeded_resets_draw_the_outer_ring_deterministically() {
    // Same seed => identical reset draw and identical trajectory (the seeded StdRng contract
    // every classic-control env shares).
    let run = |seed: u64| {
        let mut env = PointMassEnv::new(PointMassConfig::default().with_seed(seed)).unwrap();
        env.reset().unwrap();
        let mut trace = vec![env.state().unwrap()];
        for i in 0..20 {
            let ax = if i % 2 == 0 { 0.75 } else { -0.75 };
            env.step(PointMassEnv::action(ax, -1.5).unwrap()).unwrap();
            trace.push(env.state().unwrap());
        }
        trace
    };
    assert_eq!(run(7), run(7), "same seed must reproduce bit-for-bit");
    assert_ne!(run(7), run(8), "different seeds must diverge");

    // Reset distribution sanity: every draw lands in the outer ring |p| in [1.5, 2.5) with
    // zero velocity, and the reset angles actually spread around the ring.
    let mut env = PointMassEnv::new(PointMassConfig::default().with_seed(42)).unwrap();
    let (mut seen_negative_x, mut seen_negative_y) = (false, false);
    for _ in 0..64 {
        env.reset().unwrap();
        let state = env.state().unwrap();
        let radius = (state.x * state.x + state.y * state.y).sqrt();
        assert!(
            (1.5..2.5).contains(&radius),
            "reset radius {radius} must lie in the [1.5, 2.5) ring"
        );
        assert_eq!(state.vx, 0.0);
        assert_eq!(state.vy, 0.0);
        seen_negative_x |= state.x < 0.0;
        seen_negative_y |= state.y < 0.0;
    }
    assert!(
        seen_negative_x && seen_negative_y,
        "64 ring draws must cover more than one quadrant"
    );
}

/// Exact parity for one step against Python Gymnasium: observation within the suite's 1e-6, the
/// f32 reward bit-equal to Python's float64 reward narrowed to f32, and both flags equal.
fn assert_step_matches_python(
    step_number: usize,
    observation: &Array<f32, IxDyn>,
    reward: f32,
    terminated: bool,
    truncated: bool,
    expected: &support::PythonGymnasiumStep,
) {
    support::assert_observation_close(observation, expected.observation());
    assert_eq!(
        reward,
        expected.reward() as f32,
        "reward at step {step_number}"
    );
    assert_eq!(
        terminated,
        expected.terminated(),
        "terminated at step {step_number}"
    );
    assert_eq!(
        truncated,
        expected.truncated(),
        "truncated at step {step_number}"
    );
}

/// 1-based index of the first terminating step in a Python trace.
fn first_python_termination(trace: &support::PythonGymnasiumTrace) -> Option<usize> {
    trace
        .steps()
        .iter()
        .position(support::PythonGymnasiumStep::terminated)
        .map(|index| index + 1)
}

/// CartPole driven past its angle limit and stepped twice more, in both reward regimes. Python
/// keeps integrating after termination (it only warns), keeps reporting `terminated`, and pays
/// 1.0 on the terminating step then 0.0 (default) or -1.0 from the terminating step on
/// (`sutton_barto_reward=True`).
#[test]
fn cart_pole_termination_and_post_termination_steps_match_python_gymnasium() {
    // Pushing the cart right swings the pole left, past -12 degrees on step 11.
    const TERMINATION_STEP: usize = 11;
    let actions = [1_usize; TERMINATION_STEP + 2];
    for sutton_barto_reward in [false, true] {
        let Some(trace) = support::python_gymnasium_trace_with_kwargs(
            "CartPole-v1",
            &[(
                "sutton_barto_reward",
                support::TraceKwarg::Bool(sutton_barto_reward),
            )],
            &[0.0, 0.0, 0.05, 0.0],
            &support::TraceActions::Discrete(&actions),
        )
        .unwrap() else {
            return;
        };
        assert_eq!(first_python_termination(&trace), Some(TERMINATION_STEP));

        let mut env = CartPoleEnv::new(
            CartPoleConfig::default()
                .with_sutton_barto_reward(sutton_barto_reward)
                .with_initial_state(CartPoleState::new(0.0, 0.0, 0.05, 0.0)),
        )
        .unwrap();
        let reset = env.reset().unwrap();
        support::assert_observation_close(&reset.observation, trace.reset_observation());

        for (index, (action, expected)) in actions.into_iter().zip(trace.steps()).enumerate() {
            let step_number = index + 1;
            let step = env.step(CartPoleEnv::action(action).unwrap()).unwrap();
            assert_step_matches_python(
                step_number,
                &step.observation,
                step.reward,
                step.terminated,
                step.truncated,
                expected,
            );
            // Pin the regime itself so a kwarg dropped on BOTH sides cannot pass.
            let expected_reward = match (sutton_barto_reward, step_number.cmp(&TERMINATION_STEP)) {
                (false, std::cmp::Ordering::Less | std::cmp::Ordering::Equal) => 1.0,
                (false, std::cmp::Ordering::Greater) | (true, std::cmp::Ordering::Less) => 0.0,
                (true, _) => -1.0,
            };
            assert_eq!(
                step.reward, expected_reward,
                "sutton_barto_reward={sutton_barto_reward} reward at step {step_number}"
            );
            assert_eq!(step.terminated, step_number >= TERMINATION_STEP);
        }
    }
}

/// MountainCar with `goal_velocity=0.055`, energy-pumped from rest. The car reaches the goal
/// position at step 124 moving slower than 0.055 (where the default goal velocity would have
/// terminated), pins against the right wall, and terminates only once its velocity reaches the
/// configured goal on step 129.
#[test]
fn mountain_car_goal_velocity_trace_matches_python_gymnasium() {
    const GOAL_VELOCITY: f64 = 0.055;
    const TERMINATION_STEP: usize = 129;
    let mut env = MountainCarEnv::new(
        MountainCarConfig::default()
            .with_goal_velocity(GOAL_VELOCITY)
            .with_initial_state(MountainCarState::new(-0.5, 0.0)),
    )
    .unwrap();
    let reset = env.reset().unwrap();

    let mut actions = Vec::new();
    let mut steps = Vec::new();
    let mut passed_default_goal = false;
    while actions.len() < MOUNTAIN_CAR_MAX_EPISODE_STEPS as usize {
        let before = env.state().unwrap();
        let action = if before.velocity >= 0.0 { 2 } else { 0 };
        let step = env.step(MountainCarEnv::action(action).unwrap()).unwrap();
        let after = env.state().unwrap();
        passed_default_goal |= !step.terminated && after.position >= 0.5 && after.velocity >= 0.0;
        actions.push(action);
        let terminated = step.terminated;
        steps.push(step);
        if terminated {
            break;
        }
    }
    assert_eq!(actions.len(), TERMINATION_STEP);
    assert!(
        steps
            .last()
            .expect("termination trace contains at least one step")
            .terminated
    );
    assert!(
        passed_default_goal,
        "the trace must pass a state the default goal velocity would have terminated on"
    );

    let Some(trace) = support::python_gymnasium_trace_with_kwargs(
        "MountainCar-v0",
        &[("goal_velocity", support::TraceKwarg::Float(GOAL_VELOCITY))],
        &[-0.5, 0.0],
        &support::TraceActions::Discrete(&actions),
    )
    .unwrap() else {
        return;
    };
    assert_eq!(first_python_termination(&trace), Some(TERMINATION_STEP));
    support::assert_observation_close(&reset.observation, trace.reset_observation());
    for (index, (step, expected)) in steps.iter().zip(trace.steps()).enumerate() {
        assert_step_matches_python(
            index + 1,
            &step.observation,
            step.reward,
            step.terminated,
            step.truncated,
            expected,
        );
    }
}

/// MountainCarContinuous with `goal_velocity=0.053` and out-of-bounds forces. The dynamics see
/// the force clipped into [-1, 1] while the `-0.1 * a^2` penalty uses the raw action; the car
/// passes the goal position at step 3 below the configured goal velocity (the default would
/// have terminated there) and terminates on step 6, paying `100 - 0.1 * 2.5^2`.
#[test]
fn mountain_car_continuous_goal_velocity_and_out_of_bounds_actions_match_python_gymnasium() {
    const GOAL_VELOCITY: f64 = 0.053;
    const TERMINATION_STEP: usize = 6;
    let actions = [1.5, -3.0, 1.5, 1.5, 1.5, 2.5];
    let Some(trace) = support::python_gymnasium_trace_with_kwargs(
        "MountainCarContinuous-v0",
        &[("goal_velocity", support::TraceKwarg::Float(GOAL_VELOCITY))],
        &[0.35, 0.05],
        &support::TraceActions::Continuous(&actions),
    )
    .unwrap() else {
        return;
    };
    assert_eq!(first_python_termination(&trace), Some(TERMINATION_STEP));

    let mut env = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default()
            .with_goal_velocity(GOAL_VELOCITY)
            .with_initial_state(MountainCarContinuousState::new(0.35, 0.05)),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    support::assert_observation_close(&reset.observation, trace.reset_observation());

    let mut passed_default_goal = false;
    for (index, (action, expected)) in actions.into_iter().zip(trace.steps()).enumerate() {
        let step_number = index + 1;
        let raw = action as f32;
        let step = env
            .step(MountainCarContinuousEnv::action(raw).unwrap())
            .unwrap();
        assert_step_matches_python(
            step_number,
            &step.observation,
            step.reward,
            step.terminated,
            step.truncated,
            expected,
        );
        // The penalty is on the RAW action, not the clipped force.
        let bonus = if step.terminated { 100.0 } else { 0.0 };
        assert_eq!(
            step.reward,
            (bonus - f64::from(raw) * f64::from(raw) * 0.1) as f32
        );
        let state = env.state().unwrap();
        passed_default_goal |= !step.terminated && state.position >= 0.45 && state.velocity >= 0.0;
    }
    assert!(
        passed_default_goal,
        "the trace must pass a state the default goal velocity would have terminated on"
    );

    // The dynamics see only the clipped force: replaying the clipped actions reproduces every
    // observation and flag bit-for-bit.
    let mut clipped = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default()
            .with_goal_velocity(GOAL_VELOCITY)
            .with_initial_state(MountainCarContinuousState::new(0.35, 0.05)),
    )
    .unwrap();
    clipped.reset().unwrap();
    let mut env = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default()
            .with_goal_velocity(GOAL_VELOCITY)
            .with_initial_state(MountainCarContinuousState::new(0.35, 0.05)),
    )
    .unwrap();
    env.reset().unwrap();
    for action in actions {
        let raw = env
            .step(MountainCarContinuousEnv::action(action as f32).unwrap())
            .unwrap();
        let clip = clipped
            .step(MountainCarContinuousEnv::action(action.clamp(-1.0, 1.0) as f32).unwrap())
            .unwrap();
        assert_eq!(raw.observation, clip.observation);
        assert_eq!(raw.terminated, clip.terminated);
    }
}

/// Pendulum with `g=5.0` and out-of-bounds torques. Gymnasium clips the torque into [-2, 2] for
/// both the dynamics and the cost, so the out-of-bounds steps match a clipped replay exactly.
#[test]
fn pendulum_gravity_and_out_of_bounds_torques_match_python_gymnasium() {
    const GRAVITY: f64 = 5.0;
    let actions = [3.5, -2.5, 1.0, -0.7, 2.0];
    let Some(trace) = support::python_gymnasium_trace_with_kwargs(
        "Pendulum-v1",
        &[("g", support::TraceKwarg::Float(GRAVITY))],
        &[2.0, -1.0],
        &support::TraceActions::Continuous(&actions),
    )
    .unwrap() else {
        return;
    };

    let config = PendulumConfig::default()
        .with_gravity(GRAVITY)
        .with_initial_state(PendulumState::new(2.0, -1.0));
    let mut env = PendulumEnv::new(config.clone()).unwrap();
    let mut clipped = PendulumEnv::new(config).unwrap();
    let reset = env.reset().unwrap();
    clipped.reset().unwrap();
    support::assert_observation_close(&reset.observation, trace.reset_observation());

    for (index, (action, expected)) in actions.into_iter().zip(trace.steps()).enumerate() {
        let step = env
            .step(PendulumEnv::action(action as f32).unwrap())
            .unwrap();
        assert_step_matches_python(
            index + 1,
            &step.observation,
            step.reward,
            step.terminated,
            step.truncated,
            expected,
        );
        let clip = clipped
            .step(PendulumEnv::action(action.clamp(-2.0, 2.0) as f32).unwrap())
            .unwrap();
        assert_eq!(step.observation, clip.observation);
        assert_eq!(step.reward, clip.reward);
    }

    // The configured gravity must matter on this trace: default gravity diverges from Python.
    let mut default_gravity = PendulumEnv::new(
        PendulumConfig::default().with_initial_state(PendulumState::new(2.0, -1.0)),
    )
    .unwrap();
    default_gravity.reset().unwrap();
    let step = default_gravity
        .step(PendulumEnv::action(actions[0] as f32).unwrap())
        .unwrap();
    let diverged = step
        .observation
        .iter()
        .zip(trace.steps()[0].observation())
        .any(|(actual, expected)| (f64::from(*actual) - expected).abs() > 1.0e-3);
    assert!(
        diverged,
        "g=5.0 must change the first step against default gravity"
    );
}

/// Long MountainCarContinuous run: a weak energy-pumping policy (`force = +-0.2` by the sign of
/// the velocity) from rest at -0.5 terminates on step 371, well inside the 999-step limit.
///
/// This trace does NOT hold the suite's 1e-6 observation tolerance, and that is not a tolerance
/// bug: Rust keeps MountainCarContinuous state in f64, while Gymnasium stores `np.float32` state
/// after every step (and under NumPy 2 steps in float32) and groups the velocity update as
/// `v + (force * power - 0.0025 * cos(3p))`. This is the preserved f32-state difference. The
/// drift is bounded at 1e-4 (observed maximum on this trace: 2.6e-6; survey over 300 episodes:
/// 5.4e-5), while termination must happen on the same step with identical flags on every step.
/// If a change makes the termination step or a flag differ, report it rather than loosening this
/// test.
#[test]
fn mountain_car_continuous_long_energy_pumping_run_matches_python_gymnasium_within_f32_state_drift()
{
    const TERMINATION_STEP: usize = 371;
    const F32_STATE_DRIFT_BOUND: f64 = 1.0e-4;
    let mut env = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default()
            .with_initial_state(MountainCarContinuousState::new(-0.5, 0.0)),
    )
    .unwrap();
    let reset = env.reset().unwrap();

    let mut actions = Vec::new();
    let mut steps = Vec::new();
    while actions.len() < MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS as usize {
        let force: f64 = if env.state().unwrap().velocity >= 0.0 {
            0.2
        } else {
            -0.2
        };
        let step = env
            .step(MountainCarContinuousEnv::action(force as f32).unwrap())
            .unwrap();
        actions.push(force);
        let terminated = step.terminated;
        steps.push(step);
        if terminated {
            break;
        }
    }
    assert_eq!(actions.len(), TERMINATION_STEP);
    assert!(
        steps
            .last()
            .expect("termination trace contains at least one step")
            .terminated
    );

    let Some(trace) = support::python_gymnasium_trace(
        "MountainCarContinuous-v0",
        &[-0.5, 0.0],
        &support::TraceActions::Continuous(&actions),
    )
    .unwrap() else {
        return;
    };
    assert_eq!(first_python_termination(&trace), Some(TERMINATION_STEP));
    support::assert_observation_close(&reset.observation, trace.reset_observation());

    let mut max_drift = 0.0_f64;
    for (index, (step, expected)) in steps.iter().zip(trace.steps()).enumerate() {
        let step_number = index + 1;
        assert_eq!(
            step.terminated,
            expected.terminated(),
            "terminated at step {step_number}"
        );
        assert_eq!(
            step.truncated,
            expected.truncated(),
            "truncated at step {step_number}"
        );
        let observation = step.observation.as_slice_memory_order().unwrap();
        assert_eq!(observation.len(), expected.observation().len());
        for (actual, expected) in observation.iter().zip(expected.observation()) {
            let drift = (f64::from(*actual) - expected).abs();
            assert!(
                drift <= F32_STATE_DRIFT_BOUND,
                "observation drift {drift} at step {step_number} exceeds the f32-state bound"
            );
            max_drift = max_drift.max(drift);
        }
        let reward_difference = (f64::from(step.reward) - expected.reward()).abs();
        assert!(
            reward_difference <= F32_STATE_DRIFT_BOUND,
            "reward difference {reward_difference} at step {step_number}"
        );
    }
    eprintln!("MountainCarContinuous long-run max observation drift: {max_drift:e}");
}
