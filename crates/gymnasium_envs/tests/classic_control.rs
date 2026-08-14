#![cfg(feature = "ndarray")]

#[cfg(feature = "dataset")]
use gymnasium_core::VectorWorkerStepKind;
use gymnasium_core::{
    check_env, CheckOptions, Env, EnvExt, EnvironmentOperation, GymnasiumError, InfoValue,
    MutationDisposition, Registry, RenderMode, RenderOutput, ResetOptions, RewardSemantics, Space,
    TensorLike, VectorEnv, VectorResetOptions,
};
use gymnasium_envs::{
    classic_control::register_all, AcrobotConfig, AcrobotEnv, AcrobotState, CartPoleConfig,
    CartPoleEnv, CartPoleState, MountainCarConfig, MountainCarContinuousConfig,
    MountainCarContinuousEnv, MountainCarContinuousState, MountainCarEnv, MountainCarState,
    NativeActionKind, NativeEnvCatalog, NativeEnvConfig, NativeEnvKind, NativeTextPreview,
    NativeTextPreviewConfig, NativeVectorEnvConfig, PendulumConfig, PendulumEnv, PendulumState,
    ACROBOT_ID, ACROBOT_MAX_EPISODE_STEPS, CART_POLE_ID, CART_POLE_MAX_EPISODE_STEPS,
    MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS, MOUNTAIN_CAR_ID,
    MOUNTAIN_CAR_MAX_EPISODE_STEPS, PENDULUM_ID, PENDULUM_MAX_EPISODE_STEPS,
};
#[cfg(feature = "dataset")]
use gymnasium_envs::{NativeRolloutConfig, NativeRolloutRecorder, NativeVectorRolloutConfig};
use std::{collections::BTreeMap, num::NonZeroU32, time::Duration};

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1.0e-12,
        "expected {expected}, got {actual}",
    );
}

fn assert_observation_close(observation: &ndarray::Array<f32, ndarray::IxDyn>, expected: &[f64]) {
    let values = observation
        .as_slice_memory_order()
        .expect("contiguous observation");
    assert_eq!(values.len(), expected.len());
    for (actual, expected) in values.iter().zip(expected.iter()) {
        assert!(
            (f64::from(*actual) - expected).abs() < 1.0e-6,
            "expected {expected}, got {actual}",
        );
    }
}

fn reset_info_options() -> ResetOptions {
    ResetOptions::new()
        .with_seed(999)
        .with_info(BTreeMap::from([(
            "unsupported".to_string(),
            InfoValue::U64(1),
        )]))
}

fn assert_unsupported_reset_info(error: GymnasiumError) {
    match error {
        GymnasiumError::UnsupportedResetOptions {
            seed_requested,
            info_keys,
        } => {
            assert!(seed_requested);
            assert_eq!(info_keys, vec!["unsupported"]);
        }
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Reset,
            disposition: MutationDisposition::ProviderUnknown,
            source,
        } => assert_unsupported_reset_info(*source),
        error => panic!("expected unsupported reset info error, got {error:?}"),
    }
}

fn assert_opaque_render_lifecycle_error(error: GymnasiumError) {
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Render,
            disposition: MutationDisposition::ProviderUnknown,
            source,
        } => assert!(matches!(*source, GymnasiumError::EnvLifecycleError(_))),
        error => panic!("expected opaque render lifecycle error, got {error:?}"),
    }
}

fn assert_reset_info_rejected<T>(result: Result<T, GymnasiumError>) {
    match result {
        Ok(_) => panic!("reset unexpectedly accepted unsupported info"),
        Err(error) => assert_unsupported_reset_info(error),
    }
}

#[derive(Debug)]
struct PythonGymnasiumTrace {
    reset_observation: Vec<f64>,
    steps: Vec<PythonGymnasiumStep>,
}

impl PythonGymnasiumTrace {
    fn reset_observation(&self) -> &[f64] {
        &self.reset_observation
    }

    fn steps(&self) -> &[PythonGymnasiumStep] {
        &self.steps
    }
}

#[derive(Debug)]
struct PythonGymnasiumStep {
    observation: Vec<f64>,
    reward: f64,
    terminated: bool,
    truncated: bool,
}

impl PythonGymnasiumStep {
    fn observation(&self) -> &[f64] {
        &self.observation
    }

    fn reward(&self) -> f64 {
        self.reward
    }

    fn terminated(&self) -> bool {
        self.terminated
    }

    fn truncated(&self) -> bool {
        self.truncated
    }
}

/// Actions to drive a Python parity trace with: discrete envs take an integer
/// per step, continuous envs a scalar f64 that Python re-encodes as the env's
/// f32 action array.
enum TraceActions<'a> {
    Discrete(&'a [usize]),
    Continuous(&'a [f64]),
}

impl TraceActions<'_> {
    fn kind(&self) -> &'static str {
        match self {
            Self::Discrete(_) => "discrete",
            Self::Continuous(_) => "continuous",
        }
    }

    fn encode(&self) -> String {
        match self {
            Self::Discrete(actions) => actions
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
            Self::Continuous(actions) => actions
                .iter()
                .map(f64::to_string)
                .collect::<Vec<_>>()
                .join(","),
        }
    }
}

fn python_gymnasium_trace(
    env_id: &str,
    initial_state: &[f64],
    actions: &TraceActions<'_>,
) -> Result<Option<PythonGymnasiumTrace>, String> {
    let initial_state = initial_state
        .iter()
        .map(f64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let output = match std::process::Command::new("python3")
        .arg("-c")
        .arg(PYTHON_GYMNASIUM_TRACE_SCRIPT)
        .arg(env_id)
        .arg(&initial_state)
        .arg(actions.encode())
        .arg(actions.kind())
        .output()
    {
        Ok(output) => output,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("failed to run python3: {err}")),
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stdout.starts_with("SKIP ") {
        eprintln!("{}", stdout.trim());
        return Ok(None);
    }

    if !output.status.success() {
        return Err(format!(
            "Python Gymnasium trace for {env_id} failed with status {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status.code(),
        ));
    }

    parse_python_gymnasium_trace(&stdout)
}

fn parse_python_gymnasium_trace(stdout: &str) -> Result<Option<PythonGymnasiumTrace>, String> {
    let mut reset_observation: Option<Vec<f64>> = None;
    let mut steps = Vec::new();

    for line in stdout.lines().filter(|line| !line.trim().is_empty()) {
        let fields = line.split_whitespace().collect::<Vec<_>>();
        match fields.as_slice() {
            ["reset", values @ ..] => {
                reset_observation = Some(parse_f64_fields(values)?);
            }
            ["step", reward, terminated, truncated, values @ ..] => {
                let observation = parse_f64_fields(values)?;
                // Internal consistency: every observation is as wide as the reset
                // observation (the env's true observation width). This replaces a
                // caller-supplied length constant that had to be kept in sync by
                // hand at every call site.
                let Some(reset) = &reset_observation else {
                    return Err("Python trace emitted a step before its reset".to_string());
                };
                if observation.len() != reset.len() {
                    return Err(format!(
                        "Python step observation has length {}, expected {} (reset width)",
                        observation.len(),
                        reset.len(),
                    ));
                }
                steps.push(PythonGymnasiumStep {
                    observation,
                    reward: reward
                        .parse()
                        .map_err(|err| format!("invalid Python reward '{reward}': {err}"))?,
                    terminated: parse_python_bool_flag(terminated)?,
                    truncated: parse_python_bool_flag(truncated)?,
                });
            }
            _ => return Err(format!("unexpected Python trace line: {line}")),
        }
    }

    let Some(reset_observation) = reset_observation else {
        return Err("Python trace did not include a reset observation".to_string());
    };

    Ok(Some(PythonGymnasiumTrace {
        reset_observation,
        steps,
    }))
}

fn parse_f64_fields(fields: &[&str]) -> Result<Vec<f64>, String> {
    fields
        .iter()
        .map(|field| {
            field
                .parse()
                .map_err(|err| format!("invalid Python float '{field}': {err}"))
        })
        .collect()
}

fn parse_python_bool_flag(field: &str) -> Result<bool, String> {
    match field {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(format!("invalid Python bool flag '{field}'")),
    }
}

const PYTHON_GYMNASIUM_TRACE_SCRIPT: &str = r#"
import sys

try:
    import gymnasium as gym
    import numpy as np
except Exception as exc:
    print(f"SKIP Python Gymnasium parity smoke unavailable: {exc}")
    raise SystemExit(0)

env_id = sys.argv[1]
initial_state = np.array([float(value) for value in sys.argv[2].split(",")], dtype=np.float64)
if sys.argv[4] == "continuous":
    # Re-encode each scalar as the env's action array with its native f32 dtype.
    actions = [
        np.array([float(value)], dtype=np.float32)
        for value in sys.argv[3].split(",")
        if value
    ]
else:
    actions = [int(value) for value in sys.argv[3].split(",") if value]

env = gym.make(env_id)
try:
    env.reset(seed=0)
    u = env.unwrapped
    u.state = initial_state.copy()

    def observation_of():
        # Some envs have a state that differs from the observation (angles are
        # trig-encoded), so derive the observation explicitly rather than
        # printing the raw state. Acrobot calls the hook `_get_ob`, Pendulum
        # `_get_obs`; envs whose state IS the observation (CartPole, MountainCar)
        # have neither and fall through to the raw state.
        if hasattr(u, "_get_ob"):
            obs = np.asarray(u._get_ob(), dtype=np.float64)
        elif hasattr(u, "_get_obs"):
            obs = np.asarray(u._get_obs(), dtype=np.float64)
        else:
            obs = np.asarray(u.state, dtype=np.float64)
        # Guard the raw-state fallback: if the result does not match the declared
        # observation width, a Gymnasium hook was likely renamed and we silently
        # printed the wrong thing. Fail loudly instead.
        expected = int(np.prod(env.observation_space.shape))
        if obs.shape[0] != expected:
            raise SystemExit(
                f"observation width {obs.shape[0]} != observation_space {expected}; "
                "a Gymnasium observation hook may have been renamed"
            )
        return obs

    print("reset " + " ".join(str(float(value)) for value in observation_of()))
    for action in actions:
        observation, reward, terminated, truncated, _info = env.step(action)
        values = " ".join(str(float(value)) for value in observation)
        print(f"step {float(reward)} {int(terminated)} {int(truncated)} {values}")
finally:
    env.close()
"#;

#[test]
fn cart_pole_trace_matches_gymnasium_equations() {
    let mut env = CartPoleEnv::new(
        CartPoleConfig::default()
            .with_initial_state(CartPoleState::new(0.0, 0.0, 0.05, 0.0))
            .with_render_mode(gymnasium_core::RenderMode::Text),
    )
    .unwrap();

    let reset = env.reset().unwrap();
    assert_observation_close(&reset.observation, &[0.0, 0.0, 0.05, 0.0]);

    let step = env.step(CartPoleEnv::action(1).unwrap()).unwrap();
    assert_eq!(step.reward, 1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    assert_close(state.x, 0.0);
    assert_close(state.x_dot, 0.194370546605301);
    assert_close(state.theta, 0.05);
    assert_close(state.theta_dot, -0.2764975752871551);

    let step = env.step(CartPoleEnv::action(0).unwrap()).unwrap();
    assert_eq!(step.reward, 1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    assert_close(state.x, 0.0038874109321060204);
    assert_close(state.x_dot, -0.0014277685738404988);
    assert_close(state.theta, 0.0444700484942569);
    assert_close(state.theta_dot, 0.031526727883519345);

    env.render().unwrap();
}

#[test]
fn mountain_car_trace_matches_gymnasium_equations() {
    let mut env = MountainCarEnv::new(
        MountainCarConfig::default()
            .with_initial_state(MountainCarState::new(-0.5, 0.0))
            .with_render_mode(gymnasium_core::RenderMode::Text),
    )
    .unwrap();

    let reset = env.reset().unwrap();
    assert_observation_close(&reset.observation, &[-0.5, 0.0]);

    let step = env.step(MountainCarEnv::action(2).unwrap()).unwrap();
    assert_eq!(step.reward, -1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    assert_close(state.position, -0.49917684300416926);
    assert_close(state.velocity, 0.0008231569958307428);

    env.step(MountainCarEnv::action(1).unwrap()).unwrap();
    let state = env.state().unwrap();
    assert_close(state.position, -0.49853668667935325);
    assert_close(state.velocity, 0.0006401563248160245);

    env.step(MountainCarEnv::action(0).unwrap()).unwrap();
    let state = env.state().unwrap();
    assert_close(state.position, -0.4990843189772845);
    assert_close(state.velocity, -0.0005476322979312693);

    env.render().unwrap();
}

#[test]
fn cart_pole_trace_matches_python_gymnasium_when_available() {
    let Some(trace) = python_gymnasium_trace(
        "CartPole-v1",
        &[0.0, 0.0, 0.05, 0.0],
        &TraceActions::Discrete(&[1, 0]),
    )
    .unwrap() else {
        return;
    };

    let mut env = CartPoleEnv::new(
        CartPoleConfig::default().with_initial_state(CartPoleState::new(0.0, 0.0, 0.05, 0.0)),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    assert_observation_close(&reset.observation, trace.reset_observation());

    for (action, expected_step) in [1, 0].into_iter().zip(trace.steps()) {
        let step = env.step(CartPoleEnv::action(action).unwrap()).unwrap();
        assert_observation_close(&step.observation, expected_step.observation());
        assert_eq!(step.reward, expected_step.reward() as f32);
        assert_eq!(step.terminated, expected_step.terminated());
        assert_eq!(step.truncated, expected_step.truncated());
    }
}

#[test]
fn mountain_car_trace_matches_python_gymnasium_when_available() {
    let Some(trace) = python_gymnasium_trace(
        "MountainCar-v0",
        &[-0.5, 0.0],
        &TraceActions::Discrete(&[2, 1, 0]),
    )
    .unwrap() else {
        return;
    };

    let mut env = MountainCarEnv::new(
        MountainCarConfig::default().with_initial_state(MountainCarState::new(-0.5, 0.0)),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    assert_observation_close(&reset.observation, trace.reset_observation());

    for (action, expected_step) in [2, 1, 0].into_iter().zip(trace.steps()) {
        let step = env.step(MountainCarEnv::action(action).unwrap()).unwrap();
        assert_observation_close(&step.observation, expected_step.observation());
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
            .with_render_mode(gymnasium_core::RenderMode::Text),
    )
    .unwrap();

    let reset = env.reset().unwrap();
    assert_observation_close(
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
    assert_close(state.theta1, 0.154_788_489_311_135_23);
    assert_close(state.theta2, -0.221_739_079_796_511_3);
    assert_close(state.dtheta1, 0.236_329_011_462_607);
    assert_close(state.dtheta2, -0.105_700_298_817_933_68);

    // action 2 -> torque +1.0
    let step = env.step(AcrobotEnv::action(2).unwrap()).unwrap();
    assert_eq!(step.reward, -1.0);
    let state = env.state().unwrap();
    assert_close(state.theta1, 0.164_132_169_602_724_86);
    assert_close(state.theta2, -0.170_013_242_476_457_24);
    assert_close(state.dtheta1, -0.143_130_751_927_691_42);
    assert_close(state.dtheta2, 0.615_345_708_406_286_3);

    // action 1 -> torque 0.0
    let step = env.step(AcrobotEnv::action(1).unwrap()).unwrap();
    assert_eq!(step.reward, -1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    assert_close(state.theta1, 0.114_380_948_959_115_91);
    assert_close(state.theta2, -0.019_532_127_907_636_032);
    assert_close(state.dtheta1, -0.339_374_073_219_954_3);
    assert_close(state.dtheta2, 0.855_679_935_722_006_3);

    // action 2 -> torque +1.0
    let step = env.step(AcrobotEnv::action(2).unwrap()).unwrap();
    assert_eq!(step.reward, -1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    let state = env.state().unwrap();
    assert_close(state.theta1, 0.023_022_015_633_677_853);
    assert_close(state.theta2, 0.190_019_752_670_727_46);
    assert_close(state.dtheta1, -0.548_175_334_464_791_9);
    assert_close(state.dtheta2, 1.187_443_711_339_282);

    env.render().unwrap();
}

#[test]
fn acrobot_trace_matches_python_gymnasium_when_available() {
    let actions = [0_usize, 2, 1, 2];
    let Some(trace) = python_gymnasium_trace(
        "Acrobot-v1",
        &[0.1, -0.2, 0.3, -0.1],
        &TraceActions::Discrete(&actions),
    )
    .unwrap() else {
        return;
    };

    let mut env = AcrobotEnv::new(
        AcrobotConfig::default().with_initial_state(AcrobotState::new(0.1, -0.2, 0.3, -0.1)),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    assert_observation_close(&reset.observation, trace.reset_observation());

    for (action, expected_step) in actions.into_iter().zip(trace.steps()) {
        let step = env.step(AcrobotEnv::action(action).unwrap()).unwrap();
        assert_observation_close(&step.observation, expected_step.observation());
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
            .with_render_mode(gymnasium_core::RenderMode::Text),
    )
    .unwrap();

    let reset = env.reset().unwrap();
    assert_observation_close(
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
        assert_close(state.theta, theta);
        assert_close(state.thetadot, thetadot);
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
        assert_close(state.theta, theta);
        assert_close(state.thetadot, thetadot);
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
        assert_close(state.theta, theta);
        assert_close(state.thetadot, thetadot);
    }

    env.render().unwrap();
}

#[test]
fn pendulum_trace_matches_python_gymnasium_when_available() {
    let actions = [1.5, -0.5, 2.0, -2.0];
    let Some(trace) = python_gymnasium_trace(
        "Pendulum-v1",
        &[-1.2, 0.7],
        &TraceActions::Continuous(&actions),
    )
    .unwrap() else {
        return;
    };

    let mut env = PendulumEnv::new(
        PendulumConfig::default().with_initial_state(PendulumState::new(-1.2, 0.7)),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    assert_observation_close(&reset.observation, trace.reset_observation());

    for (action, expected_step) in actions.into_iter().zip(trace.steps()) {
        let step = env
            .step(PendulumEnv::action(action as f32).unwrap())
            .unwrap();
        assert_observation_close(&step.observation, expected_step.observation());
        assert_eq!(step.reward, expected_step.reward() as f32);
        assert_eq!(step.terminated, expected_step.terminated());
        assert_eq!(step.truncated, expected_step.truncated());
    }
}

#[test]
fn pendulum_catalog_descriptor_and_typed_factories_are_truthful() {
    let catalog = NativeEnvCatalog::new().unwrap();
    assert!(catalog.ids().contains(&PENDULUM_ID));
    assert!(NativeEnvKind::all().all(|kind| kind.id() != PENDULUM_ID));
    assert_eq!(
        catalog.descriptor(PENDULUM_ID).unwrap().action_kind(),
        NativeActionKind::Continuous
    );
    assert!(catalog.kind(PENDULUM_ID).is_err());
    assert!(matches!(
        catalog.make(NativeEnvConfig::new(PENDULUM_ID)),
        Err(GymnasiumError::UnsupportedEnvironmentCapability {
            ref environment_id,
            capability: "discrete-action scalar construction",
        }) if environment_id == PENDULUM_ID
    ));

    let mut env = catalog
        .make_continuous(NativeEnvConfig::new(PENDULUM_ID).with_seed(7))
        .unwrap();
    let reset = env.reset().unwrap();
    assert_eq!(reset.observation.shape(), &[3]);
    let step = env.step(env.continuous_action(0.0).unwrap()).unwrap();
    assert!(!step.terminated);

    let mut vector = catalog
        .make_continuous_vector(NativeVectorEnvConfig::new(PENDULUM_ID, 2).with_seed(11))
        .unwrap();
    let reset = vector.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(reset.observations.shape(), &[2, 3]);
    let actions = <gymnasium_envs::ContinuousAction as TensorLike<f32>>::from_shape_vec(
        &[2, 1],
        vec![0.0, 0.5],
    )
    .unwrap();
    assert_eq!(vector.step(actions).unwrap().rewards.len(), 2);
}

#[test]
fn mountaincarcontinuous_trace_matches_gymnasium_equations() {
    // Golden f64 values from the reference dynamics (minted independently, cross-
    // checked against Gymnasium 1.3.0's MountainCarContinuous-v0 at f32 tolerance
    // by the parity test below). The env carries f64 state like the discrete
    // MountainCar; the observation is the f32 cast.

    // Trace A: out-of-bounds forces. The dynamics see the CLIPPED force (+-1),
    // but the reward penalty `-0.1 * a^2` uses the RAW action — so a=2.0 gives the
    // same motion as a=1.0 yet a bigger penalty.
    let mut env = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default()
            .with_initial_state(MountainCarContinuousState::new(-0.5, 0.0))
            .with_render_mode(gymnasium_core::RenderMode::Text),
    )
    .unwrap();
    let reset = env.reset().unwrap();
    assert_observation_close(&reset.observation, &[-0.5, 0.0]);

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
        assert_close(state.position, position);
        assert_close(state.velocity, velocity);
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
    assert_close(state.position, 0.490_879_561_370_869_1);
    assert_close(state.velocity, 0.050_879_561_370_869_075);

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
    assert_close(state.position, -1.2);
    assert_close(state.velocity, 0.0);
}

#[test]
fn mountaincarcontinuous_trace_matches_python_gymnasium_when_available() {
    let actions = [1.0, -0.5, 0.8, -1.0];
    let Some(trace) = python_gymnasium_trace(
        "MountainCarContinuous-v0",
        &[-0.5, 0.0],
        &TraceActions::Continuous(&actions),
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
    assert_observation_close(&reset.observation, trace.reset_observation());

    for (action, expected_step) in actions.into_iter().zip(trace.steps()) {
        let step = env
            .step(MountainCarContinuousEnv::action(action as f32).unwrap())
            .unwrap();
        assert_observation_close(&step.observation, expected_step.observation());
        assert_eq!(step.reward, expected_step.reward() as f32);
        assert_eq!(step.terminated, expected_step.terminated());
        assert_eq!(step.truncated, expected_step.truncated());
    }
}

#[test]
fn mountaincarcontinuous_catalog_descriptor_and_typed_factories_are_truthful() {
    let catalog = NativeEnvCatalog::new().unwrap();
    assert!(catalog.ids().contains(&MOUNTAIN_CAR_CONTINUOUS_ID));
    assert!(NativeEnvKind::all().all(|kind| kind.id() != MOUNTAIN_CAR_CONTINUOUS_ID));
    assert_eq!(
        catalog
            .descriptor(MOUNTAIN_CAR_CONTINUOUS_ID)
            .unwrap()
            .action_kind(),
        NativeActionKind::Continuous
    );
    assert!(catalog.kind(MOUNTAIN_CAR_CONTINUOUS_ID).is_err());
    assert!(catalog
        .make(NativeEnvConfig::new(MOUNTAIN_CAR_CONTINUOUS_ID))
        .is_err());

    let mut env = catalog
        .make_continuous(NativeEnvConfig::new(MOUNTAIN_CAR_CONTINUOUS_ID).with_seed(7))
        .unwrap();
    env.reset().unwrap();
    let step = env.step(env.continuous_action(0.0).unwrap()).unwrap();
    assert!(!step.terminated);
}

#[test]
fn continuous_envs_reject_nonfinite_actions_without_mutating_state() {
    let mut pendulum = PendulumEnv::new(PendulumConfig::default().with_seed(7)).unwrap();
    pendulum.reset().unwrap();
    let pendulum_state = pendulum.state().unwrap();
    let error = match pendulum.step(PendulumEnv::action(f32::NAN).unwrap()) {
        Ok(_) => panic!("Pendulum accepted a NaN action"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("must be finite"));
    assert_eq!(pendulum.state().unwrap(), pendulum_state);

    let mut mountain_car =
        MountainCarContinuousEnv::new(MountainCarContinuousConfig::default().with_seed(11))
            .unwrap();
    mountain_car.reset().unwrap();
    let mountain_car_state = mountain_car.state().unwrap();
    let error = match mountain_car.step(MountainCarContinuousEnv::action(f32::INFINITY).unwrap()) {
        Ok(_) => panic!("MountainCarContinuous accepted an infinite action"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("must be finite"));
    assert_eq!(mountain_car.state().unwrap(), mountain_car_state);
}

#[test]
fn native_config_validation_rejects_invalid_values_before_construction() {
    // Non-finite reset bounds previously survived construction and panicked inside
    // reset()'s random_range; they must fail at the owning interface, Env::new.
    assert!(CartPoleEnv::new(CartPoleConfig::default().with_reset_bounds(f64::NAN, 0.05)).is_err());
    assert!(
        CartPoleEnv::new(CartPoleConfig::default().with_reset_bounds(-0.05, f64::INFINITY))
            .is_err()
    );
    assert!(MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default().with_reset_bounds(f64::NAN, -0.4)
    )
    .is_err());

    // The reset draw feeds state fields directly, so the range must stay inside the
    // state domain that the declared observation space bounds.
    assert!(CartPoleEnv::new(CartPoleConfig::default().with_reset_bounds(-1.0, 1.0)).is_err());
    assert!(
        MountainCarEnv::new(MountainCarConfig::default().with_reset_bounds(-2.0, -1.9)).is_err()
    );

    // Non-finite scalar parameters are rejected.
    assert!(
        MountainCarEnv::new(MountainCarConfig::default().with_goal_velocity(f64::NAN)).is_err()
    );
    assert!(MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default().with_goal_velocity(f64::INFINITY)
    )
    .is_err());
    assert!(PendulumEnv::new(PendulumConfig::default().with_gravity(f64::NAN)).is_err());
    assert!(PendulumEnv::new(PendulumConfig::default().with_gravity(f64::INFINITY)).is_err());

    // Initial states must be finite and inside the state domain the observation
    // space declares, so that every accepted configuration resets in-space.
    assert!(CartPoleEnv::new(
        CartPoleConfig::default().with_initial_state(CartPoleState::new(f64::NAN, 0.0, 0.0, 0.0))
    )
    .is_err());
    assert!(CartPoleEnv::new(
        CartPoleConfig::default().with_initial_state(CartPoleState::new(10.0, 0.0, 0.0, 0.0))
    )
    .is_err());
    assert!(MountainCarEnv::new(
        MountainCarConfig::default().with_initial_state(MountainCarState::new(2.0, 0.0))
    )
    .is_err());
    assert!(MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default()
            .with_initial_state(MountainCarContinuousState::new(-0.5, 1.0))
    )
    .is_err());
    assert!(PendulumEnv::new(
        PendulumConfig::default().with_initial_state(PendulumState::new(0.0, 100.0))
    )
    .is_err());
    assert!(AcrobotEnv::new(
        AcrobotConfig::default().with_initial_state(AcrobotState::new(0.0, 0.0, 100.0, 0.0))
    )
    .is_err());
    assert!(AcrobotEnv::new(
        AcrobotConfig::default().with_initial_state(AcrobotState::new(
            f64::INFINITY,
            0.0,
            0.0,
            0.0
        ))
    )
    .is_err());
}

#[test]
fn accepted_configs_reset_inside_the_declared_observation_space() {
    // Wide-but-in-domain reset bounds stay accepted and reset in-space.
    let mut mountain_car = MountainCarEnv::new(
        MountainCarConfig::default()
            .with_seed(3)
            .with_reset_bounds(-1.2, 0.6),
    )
    .unwrap();
    let reset = mountain_car.reset().unwrap();
    assert!(mountain_car
        .observation_space()
        .contains(&reset.observation));

    // Edge-of-domain initial states stay accepted and reset in-space.
    let mut cart_pole = CartPoleEnv::new(
        CartPoleConfig::default().with_initial_state(CartPoleState::new(4.7, 12.0, 0.0, 0.0)),
    )
    .unwrap();
    let reset = cart_pole.reset().unwrap();
    assert!(cart_pole.observation_space().contains(&reset.observation));

    // Pendulum's angle deliberately stays unbounded (the observation trig-encodes
    // it), so a large finite theta remains a valid initial state.
    let mut pendulum = PendulumEnv::new(
        PendulumConfig::default().with_initial_state(PendulumState::new(123.0, -8.0)),
    )
    .unwrap();
    let reset = pendulum.reset().unwrap();
    assert!(pendulum.observation_space().contains(&reset.observation));
}

#[test]
fn cart_pole_reward_range_covers_both_reward_configurations() {
    let spec = CartPoleEnv::spec().unwrap();
    let range = spec.reward_range().unwrap();
    let (min, max) = (range.min.unwrap(), range.max.unwrap());

    // The default regime emits 0.0/1.0 while the Sutton–Barto regime emits
    // -1.0/0.0; the declared metadata range must bound every accepted
    // configuration, not only the default one.
    for sutton_barto in [false, true] {
        let mut env = CartPoleEnv::new(
            CartPoleConfig::default()
                .with_sutton_barto_reward(sutton_barto)
                .with_initial_state(CartPoleState::new(2.39, 10.0, 0.0, 0.0)),
        )
        .unwrap();
        env.reset().unwrap();
        let step = env.step(CartPoleEnv::action(1).unwrap()).unwrap();
        assert!(
            step.terminated,
            "the crafted initial state terminates in one step"
        );
        let reward = f64::from(step.reward);
        assert!(
            reward >= min && reward <= max,
            "reward {reward} (sutton_barto = {sutton_barto}) must lie inside the declared \
             range ({min}, {max})"
        );
    }
}

#[test]
fn registry_specs_register_aliases_and_time_limits() {
    let mut registry = Registry::new();
    register_all(&mut registry).unwrap();

    assert!(registry.contains(CART_POLE_ID));
    assert!(registry.contains("rs/classic_control/cartpole"));
    assert!(registry.contains(MOUNTAIN_CAR_ID));
    assert!(registry.contains("rs/classic_control/mountaincar"));
    assert!(registry.contains(MOUNTAIN_CAR_CONTINUOUS_ID));
    assert!(registry.contains("rs/classic_control/mountaincarcontinuous"));
    assert!(registry.contains(ACROBOT_ID));
    assert!(registry.contains(PENDULUM_ID));
    assert_eq!(
        registry.spec(ACROBOT_ID).unwrap().max_episode_steps(),
        Some(ACROBOT_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry.spec(CART_POLE_ID).unwrap().max_episode_steps(),
        Some(CART_POLE_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry.spec(MOUNTAIN_CAR_ID).unwrap().max_episode_steps(),
        Some(MOUNTAIN_CAR_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry.spec(PENDULUM_ID).unwrap().max_episode_steps(),
        Some(PENDULUM_MAX_EPISODE_STEPS),
    );
    assert_eq!(
        registry
            .spec(MOUNTAIN_CAR_CONTINUOUS_ID)
            .unwrap()
            .max_episode_steps(),
        Some(MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS),
    );
    for env_id in [
        ACROBOT_ID,
        CART_POLE_ID,
        MOUNTAIN_CAR_ID,
        MOUNTAIN_CAR_CONTINUOUS_ID,
        PENDULUM_ID,
    ] {
        let spec = registry.spec(env_id).unwrap();
        assert_eq!(spec.action_repeat(), Some(NonZeroU32::MIN));
        assert_eq!(spec.reward_semantics(), Some(RewardSemantics::Event));
    }
    assert_eq!(
        registry.spec(CART_POLE_ID).unwrap().decision_interval(),
        Some(Duration::from_millis(20)),
    );
    assert_eq!(
        registry.spec(ACROBOT_ID).unwrap().decision_interval(),
        Some(Duration::from_millis(200)),
    );
    assert_eq!(
        registry.spec(PENDULUM_ID).unwrap().decision_interval(),
        Some(Duration::from_millis(50)),
    );
    assert_eq!(
        registry.spec(MOUNTAIN_CAR_ID).unwrap().decision_interval(),
        None,
    );
    assert_eq!(
        registry
            .spec(MOUNTAIN_CAR_CONTINUOUS_ID)
            .unwrap()
            .decision_interval(),
        None,
    );

    let mut env = registry
        .make::<MountainCarEnv>(
            MOUNTAIN_CAR_ID,
            MountainCarConfig::default().with_initial_state(MountainCarState::new(-0.5, 0.0)),
        )
        .unwrap();
    env.reset().unwrap();

    for step_index in 1..=MOUNTAIN_CAR_MAX_EPISODE_STEPS {
        let step = env.step(MountainCarEnv::action(1).unwrap()).unwrap();
        assert_eq!(step.truncated, step_index == MOUNTAIN_CAR_MAX_EPISODE_STEPS);
    }

    // Pendulum never terminates, so the registry's TimeLimit wrapper is the
    // only episode boundary — it must truncate at exactly 200 steps.
    let mut env = registry
        .make::<PendulumEnv>(
            PENDULUM_ID,
            PendulumConfig::default().with_initial_state(PendulumState::new(0.0, 0.0)),
        )
        .unwrap();
    env.reset().unwrap();

    for step_index in 1..=PENDULUM_MAX_EPISODE_STEPS {
        let step = env.step(PendulumEnv::action(0.0).unwrap()).unwrap();
        assert!(!step.terminated);
        assert_eq!(step.truncated, step_index == PENDULUM_MAX_EPISODE_STEPS);
    }
}

#[test]
fn checked_envs_pass_strict_checker() {
    let mut cart_pole = CartPoleEnv::new(CartPoleConfig::default().with_seed(7))
        .unwrap()
        .checked();
    let report = check_env(&mut cart_pole, CheckOptions::strict().with_seed(1)).unwrap();
    assert!(report.is_ok());

    let mut mountain_car = MountainCarEnv::new(MountainCarConfig::default().with_seed(7))
        .unwrap()
        .checked();
    let report = check_env(&mut mountain_car, CheckOptions::strict().with_seed(2)).unwrap();
    assert!(report.is_ok());

    let mut acrobot = AcrobotEnv::new(AcrobotConfig::default().with_seed(7))
        .unwrap()
        .checked();
    let report = check_env(&mut acrobot, CheckOptions::strict().with_seed(3)).unwrap();
    assert!(report.is_ok());

    let mut pendulum = PendulumEnv::new(PendulumConfig::default().with_seed(7))
        .unwrap()
        .checked();
    let report = check_env(&mut pendulum, CheckOptions::strict().with_seed(4)).unwrap();
    assert!(report.is_ok());

    let mut mountain_car_continuous =
        MountainCarContinuousEnv::new(MountainCarContinuousConfig::default().with_seed(7))
            .unwrap()
            .checked();
    let report = check_env(
        &mut mountain_car_continuous,
        CheckOptions::strict().with_seed(5),
    )
    .unwrap();
    assert!(report.is_ok());
}

macro_rules! native_scalar_reset_policy_test {
    ($test_name:ident, $env:ty, $config:ty) => {
        #[test]
        fn $test_name() {
            let mut env = <$env>::new(<$config>::default().with_seed(7)).unwrap();
            env.reset().unwrap();
            let before = env.state();

            assert_reset_info_rejected(env.reset_with(reset_info_options()));
            assert_eq!(env.state(), before, "rejected reset must not mutate state");

            let mut expected = <$env>::new(<$config>::default().with_seed(7)).unwrap();
            expected.reset().unwrap();
            expected.reset().unwrap();
            env.reset().unwrap();
            assert_eq!(
                env.state(),
                expected.state(),
                "rejected reset must not reseed or advance the RNG"
            );

            let mut seeded = <$env>::new(<$config>::default().with_seed(42)).unwrap();
            seeded.reset().unwrap();
            env.reset_with(ResetOptions::new().with_seed(42)).unwrap();
            assert_eq!(
                env.state(),
                seeded.state(),
                "native scalar reset must continue to support one-shot seeds"
            );
        }
    };
}

native_scalar_reset_policy_test!(
    acrobot_reset_with_info_rejects_before_mutation_and_seed_still_works,
    AcrobotEnv,
    AcrobotConfig
);
native_scalar_reset_policy_test!(
    cart_pole_reset_with_info_rejects_before_mutation_and_seed_still_works,
    CartPoleEnv,
    CartPoleConfig
);
native_scalar_reset_policy_test!(
    mountain_car_reset_with_info_rejects_before_mutation_and_seed_still_works,
    MountainCarEnv,
    MountainCarConfig
);
native_scalar_reset_policy_test!(
    mountain_car_continuous_reset_with_info_rejects_before_mutation_and_seed_still_works,
    MountainCarContinuousEnv,
    MountainCarContinuousConfig
);
native_scalar_reset_policy_test!(
    pendulum_reset_with_info_rejects_before_mutation_and_seed_still_works,
    PendulumEnv,
    PendulumConfig
);

#[test]
fn erased_discrete_reset_with_matches_concrete_variants() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let options = ResetOptions::new().with_seed(42);

    for env_id in [CART_POLE_ID, MOUNTAIN_CAR_ID, ACROBOT_ID] {
        let expected = match env_id {
            CART_POLE_ID => {
                let mut env = CartPoleEnv::new(CartPoleConfig::default().with_seed(7)).unwrap();
                assert_reset_info_rejected(env.reset_with(reset_info_options()));
                env.reset_with(options.clone()).unwrap().observation
            }
            MOUNTAIN_CAR_ID => {
                let mut env =
                    MountainCarEnv::new(MountainCarConfig::default().with_seed(7)).unwrap();
                assert_reset_info_rejected(env.reset_with(reset_info_options()));
                env.reset_with(options.clone()).unwrap().observation
            }
            ACROBOT_ID => {
                let mut env = AcrobotEnv::new(AcrobotConfig::default().with_seed(7)).unwrap();
                assert_reset_info_rejected(env.reset_with(reset_info_options()));
                env.reset_with(options.clone()).unwrap().observation
            }
            _ => unreachable!("unexpected discrete environment {env_id}"),
        };

        let mut erased = catalog
            .make_discrete(NativeEnvConfig::new(env_id).with_seed(7))
            .unwrap();
        assert_reset_info_rejected(erased.reset_with(reset_info_options()));
        let actual = erased.reset_with(options.clone()).unwrap().observation;
        assert_eq!(actual, expected, "reset parity failed for {env_id}");
    }
}

#[test]
fn erased_continuous_reset_with_matches_concrete_variants() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let options = ResetOptions::new().with_seed(42);

    for env_id in [PENDULUM_ID, MOUNTAIN_CAR_CONTINUOUS_ID] {
        let expected = match env_id {
            PENDULUM_ID => {
                let mut env = PendulumEnv::new(PendulumConfig::default().with_seed(7)).unwrap();
                assert_reset_info_rejected(env.reset_with(reset_info_options()));
                env.reset_with(options.clone()).unwrap().observation
            }
            MOUNTAIN_CAR_CONTINUOUS_ID => {
                let mut env = MountainCarContinuousEnv::new(
                    MountainCarContinuousConfig::default().with_seed(7),
                )
                .unwrap();
                assert_reset_info_rejected(env.reset_with(reset_info_options()));
                env.reset_with(options.clone()).unwrap().observation
            }
            _ => unreachable!("unexpected continuous environment {env_id}"),
        };

        let mut erased = catalog
            .make_continuous(NativeEnvConfig::new(env_id).with_seed(7))
            .unwrap();
        assert_reset_info_rejected(erased.reset_with(reset_info_options()));
        let actual = erased.reset_with(options.clone()).unwrap().observation;
        assert_eq!(actual, expected, "reset parity failed for {env_id}");
    }
}

#[test]
fn cart_pole_reset_with_seed_reproduces_construction_time_seed_trajectory() {
    let mut baseline = CartPoleEnv::new(CartPoleConfig::default().with_seed(42)).unwrap();
    baseline.reset().unwrap();
    let baseline_state = baseline.state().unwrap();

    let mut reused = CartPoleEnv::new(CartPoleConfig::default().with_seed(999)).unwrap();
    reused.reset().unwrap();
    assert_ne!(
        reused.state().unwrap(),
        baseline_state,
        "sanity check: different construction-time seeds must diverge"
    );

    reused
        .reset_with(ResetOptions::new().with_seed(42))
        .unwrap();
    assert_eq!(
        reused.state().unwrap(),
        baseline_state,
        "reset_with(seed=42) must reproduce the initial state of EnvConfig::seed(42)"
    );

    // Physics is deterministic given a matching initial state, so identical actions from here
    // must reproduce an identical trajectory on both envs.
    let actions: Vec<usize> = (0..50).map(|t| usize::from(t % 2 == 0)).collect();
    for &action in &actions {
        let step_baseline = baseline.step(CartPoleEnv::action(action).unwrap()).unwrap();
        let step_reused = reused.step(CartPoleEnv::action(action).unwrap()).unwrap();
        assert_eq!(step_baseline.reward, step_reused.reward);
        assert_eq!(step_baseline.terminated, step_reused.terminated);
        assert_eq!(step_baseline.truncated, step_reused.truncated);
        assert_eq!(baseline.state(), reused.state());
        if step_baseline.terminated || step_baseline.truncated {
            break;
        }
    }
}

#[test]
fn checked_env_reset_with_forwards_options_to_inner_env() {
    let mut baseline = CartPoleEnv::new(CartPoleConfig::default().with_seed(42)).unwrap();
    baseline.reset().unwrap();
    let baseline_state = baseline.state().unwrap();

    let mut checked = CartPoleEnv::new(CartPoleConfig::default().with_seed(999))
        .unwrap()
        .checked();
    checked.reset().unwrap();
    assert_ne!(
        checked.inner().state().unwrap(),
        baseline_state,
        "sanity check: different construction-time seeds must diverge"
    );

    // If `CheckedEnv` relied on the `Env::reset_with` default (`let _ = options; self.reset()`),
    // this would silently drop the seed and the inner state would stay wherever the previous
    // reset left it, not reproduce `baseline_state`.
    checked
        .reset_with(ResetOptions::new().with_seed(42))
        .unwrap();
    assert_eq!(
        checked.inner().state().unwrap(),
        baseline_state,
        "CheckedEnv::reset_with must forward options to the inner env instead of dropping them"
    );
}

#[test]
fn cart_pole_render_fps_matches_tau() {
    let env = CartPoleEnv::new(CartPoleConfig::default()).unwrap();
    // TAU = 0.02s per step, so the natural playback rate is 1 / 0.02 = 50 fps.
    assert_eq!(env.render_fps(), Some(50));
}

#[test]
fn pendulum_render_fps_matches_dt() {
    let env = PendulumEnv::new(PendulumConfig::default()).unwrap();
    // DT = 0.05s per step, so the natural playback rate is 1 / 0.05 = 20 fps.
    assert_eq!(env.render_fps(), Some(20));
}

#[test]
fn acrobot_render_fps_matches_dt() {
    let env = AcrobotEnv::new(AcrobotConfig::default()).unwrap();
    // DT = 0.2s per step, so the natural playback rate is 1 / 0.2 = 5 fps.
    assert_eq!(env.render_fps(), Some(5));
}

#[test]
fn mountain_car_render_fps_matches_gymnasium_metadata() {
    let env = MountainCarEnv::new(MountainCarConfig::default()).unwrap();
    assert_eq!(env.render_fps(), Some(30));

    let env = MountainCarContinuousEnv::new(MountainCarContinuousConfig::default()).unwrap();
    assert_eq!(env.render_fps(), Some(30));
}

#[test]
fn native_catalog_render_fps_dispatches_through_the_wrapped_env() {
    let catalog = NativeEnvCatalog::new().unwrap();

    for (env_id, expected) in [
        (CART_POLE_ID, Some(50)),
        (MOUNTAIN_CAR_ID, Some(30)),
        (ACROBOT_ID, Some(5)),
    ] {
        let mut scalar = catalog.make(NativeEnvConfig::new(env_id)).unwrap();
        assert_eq!(scalar.render_fps(), expected, "scalar {env_id}");
        scalar.close().unwrap();

        let mut vector = catalog
            .make_vector(NativeVectorEnvConfig::new(env_id, 2))
            .unwrap();
        assert_eq!(vector.render_fps(), expected, "vector {env_id}");
        vector.close().unwrap();
    }
}

#[test]
fn native_catalog_resolves_aliases_and_builds_type_erased_scalar_envs() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let native_kinds = NativeEnvKind::all().collect::<Vec<_>>();
    assert_eq!(
        native_kinds,
        vec![
            NativeEnvKind::CartPole,
            NativeEnvKind::MountainCar,
            NativeEnvKind::Acrobot,
        ],
    );
    for kind in native_kinds {
        assert_eq!(catalog.kind(kind.id()).unwrap(), kind);
    }

    assert_eq!(
        catalog.kind("rs/classic_control/cartpole").unwrap(),
        NativeEnvKind::CartPole,
    );
    assert_eq!(
        catalog.spec("rs/classic_control/cartpole").unwrap().id(),
        CART_POLE_ID,
    );

    let mut env = catalog
        .make(
            NativeEnvConfig::new("rs/classic_control/cartpole")
                .with_seed(7)
                .with_render_mode(RenderMode::Text),
        )
        .unwrap();
    assert_eq!(env.env_id(), CART_POLE_ID);
    assert_eq!(env.action_space().end(), 2);
    assert_eq!(env.observation_space().shape(), &[4]);

    let reset = env.reset().unwrap();
    assert_eq!(reset.observation.shape(), &[4]);

    let step = env.step(env.discrete_action(1).unwrap()).unwrap();
    assert_eq!(step.observation.shape(), &[4]);
    assert_eq!(step.reward, 1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);

    let text = env.render_text().unwrap();
    assert!(text.contains("CartPole x="), "{text}");
    env.close().unwrap();
}

#[test]
fn native_catalog_scene_mode_is_typed_for_all_classic_control_envs() {
    let catalog = NativeEnvCatalog::new().unwrap();

    for env_id in catalog.discrete_ids() {
        assert!(catalog
            .spec(env_id)
            .unwrap()
            .render_modes()
            .contains(&RenderMode::Scene));
        let mut env = catalog
            .make(
                NativeEnvConfig::new(env_id)
                    .with_seed(7)
                    .with_render_mode(RenderMode::Scene),
            )
            .unwrap();
        assert_opaque_render_lifecycle_error(env.render().unwrap_err());
        env.reset().unwrap();
        let RenderOutput::Scene(scene) = env.render().unwrap() else {
            panic!("{env_id} must return typed scene output");
        };
        assert!(!scene.primitives.is_empty(), "{env_id}");
        assert!(scene.aspect_ratio.is_finite(), "{env_id}");
        env.close().unwrap();
    }

    for env_id in catalog.continuous_ids() {
        assert!(catalog
            .spec(env_id)
            .unwrap()
            .render_modes()
            .contains(&RenderMode::Scene));
        let mut env = catalog
            .make_continuous(
                NativeEnvConfig::new(env_id)
                    .with_seed(7)
                    .with_render_mode(RenderMode::Scene),
            )
            .unwrap();
        assert_opaque_render_lifecycle_error(env.render().unwrap_err());
        env.reset().unwrap();
        let RenderOutput::Scene(scene) = env.render().unwrap() else {
            panic!("{env_id} must return typed scene output");
        };
        assert!(!scene.primitives.is_empty(), "{env_id}");
        assert!(scene.aspect_ratio.is_finite(), "{env_id}");
        env.close().unwrap();
    }
}

#[test]
fn native_catalog_vector_scene_mode_returns_one_typed_scene_per_worker() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let worker_count = 2;

    for env_id in catalog.discrete_ids() {
        let mut env = catalog
            .make_vector(
                NativeVectorEnvConfig::new(env_id, worker_count)
                    .with_seed(7)
                    .with_render_mode(RenderMode::Scene),
            )
            .unwrap();
        env.reset(VectorResetOptions::new()).unwrap();
        let outputs = env.render().unwrap();
        assert_eq!(outputs.len(), worker_count, "{env_id}");
        assert!(
            outputs
                .iter()
                .all(|output| matches!(output, RenderOutput::Scene(scene) if !scene.primitives.is_empty())),
            "{env_id}"
        );
        env.close().unwrap();
    }

    for env_id in catalog.continuous_ids() {
        let mut env = catalog
            .make_continuous_vector(
                NativeVectorEnvConfig::new(env_id, worker_count)
                    .with_seed(7)
                    .with_render_mode(RenderMode::Scene),
            )
            .unwrap();
        env.reset(VectorResetOptions::new()).unwrap();
        let outputs = env.render().unwrap();
        assert_eq!(outputs.len(), worker_count, "{env_id}");
        assert!(
            outputs
                .iter()
                .all(|output| matches!(output, RenderOutput::Scene(scene) if !scene.primitives.is_empty())),
            "{env_id}"
        );
        env.close().unwrap();
    }
}

#[test]
fn render_text_is_a_capability_error_for_non_text_output_without_mutating_state() {
    let catalog = NativeEnvCatalog::new().unwrap();

    // Scalar discrete env constructed without any render output.
    let mut env = catalog
        .make(NativeEnvConfig::new(CART_POLE_ID).with_seed(7))
        .unwrap();
    env.reset().unwrap();
    let error = env.render_text().unwrap_err();
    match &error {
        GymnasiumError::UnsupportedEnvironmentCapability {
            environment_id,
            capability,
        } => {
            assert_eq!(environment_id, CART_POLE_ID);
            assert!(capability.contains("'none'"), "{capability}");
            assert!(
                capability.contains("no environment state was mutated"),
                "{capability}"
            );
        }
        other => panic!("expected a capability error, got {other:?}"),
    }
    // The failed conversion must not have touched environment state.
    let step = env.step(env.discrete_action(0).unwrap()).unwrap();
    assert_eq!(step.observation.shape(), &[4]);
    env.close().unwrap();

    // Scalar discrete env holding a typed scene: the scene must not be
    // silently flattened into empty text.
    let mut env = catalog
        .make(
            NativeEnvConfig::new(CART_POLE_ID)
                .with_seed(7)
                .with_render_mode(RenderMode::Scene),
        )
        .unwrap();
    env.reset().unwrap();
    let error = env.render_text().unwrap_err();
    assert!(
        matches!(
            &error,
            GymnasiumError::UnsupportedEnvironmentCapability { capability, .. }
                if capability.contains("'scene'")
        ),
        "{error:?}"
    );
    assert!(matches!(env.render().unwrap(), RenderOutput::Scene(_)));
    env.close().unwrap();

    // Scalar continuous env without render output.
    let mut env = catalog
        .make_continuous(NativeEnvConfig::new(PENDULUM_ID).with_seed(7))
        .unwrap();
    env.reset().unwrap();
    let error = env.render_text().unwrap_err();
    assert!(
        matches!(
            &error,
            GymnasiumError::UnsupportedEnvironmentCapability { environment_id, .. }
                if environment_id == PENDULUM_ID
        ),
        "{error:?}"
    );
    env.close().unwrap();

    // Vector env without render output: per-worker conversion fails the same way.
    let mut env = catalog
        .make_vector(NativeVectorEnvConfig::new(CART_POLE_ID, 2).with_seed(7))
        .unwrap();
    env.reset(VectorResetOptions::new()).unwrap();
    let error = env.render_texts().unwrap_err();
    assert!(
        matches!(
            &error,
            GymnasiumError::UnsupportedEnvironmentCapability { environment_id, .. }
                if environment_id == CART_POLE_ID
        ),
        "{error:?}"
    );
    env.close().unwrap();
}

#[test]
fn undeclared_render_modes_are_rejected_before_construction_with_exact_diagnostics() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let Err(error) =
        catalog.make(NativeEnvConfig::new(CART_POLE_ID).with_render_mode(RenderMode::Image))
    else {
        panic!("undeclared scalar render mode must fail before construction");
    };
    match &error {
        GymnasiumError::InvalidConfigError(message) => {
            assert!(message.contains(CART_POLE_ID), "{message}");
            assert!(
                message.contains("does not support render mode 'rgb_array'"),
                "{message}"
            );
            assert!(
                message.contains("supported render modes: none, ansi, human, scene"),
                "{message}"
            );
            assert!(
                message.contains("no environment was constructed"),
                "{message}"
            );
        }
        other => panic!("expected a pre-construction config error, got {other:?}"),
    }

    let Err(error) = catalog.make_continuous(
        NativeEnvConfig::new(PENDULUM_ID)
            .with_render_mode(RenderMode::Other("holographic".to_string())),
    ) else {
        panic!("undeclared continuous render mode must fail before construction");
    };
    assert!(
        matches!(
            &error,
            GymnasiumError::InvalidConfigError(message)
                if message.contains("'holographic'") && message.contains(PENDULUM_ID)
        ),
        "{error:?}"
    );

    let Err(error) = catalog.make_vector(
        NativeVectorEnvConfig::new(CART_POLE_ID, 2).with_render_mode(RenderMode::Image),
    ) else {
        panic!("undeclared vector render mode must fail before construction");
    };
    assert!(matches!(error, GymnasiumError::InvalidConfigError(_)));
    let Err(error) = catalog.make_continuous_vector(
        NativeVectorEnvConfig::new(PENDULUM_ID, 2).with_render_mode(RenderMode::Image),
    ) else {
        panic!("undeclared continuous vector render mode must fail before construction");
    };
    assert!(matches!(error, GymnasiumError::InvalidConfigError(_)));

    // The Python-parity 'ansi' alias of the declared text mode keeps working.
    let mut env = catalog
        .make(
            NativeEnvConfig::new(CART_POLE_ID)
                .with_seed(7)
                .with_render_mode(RenderMode::Other("ansi".to_string())),
        )
        .unwrap();
    env.reset().unwrap();
    let text = env.render_text().unwrap();
    assert!(text.contains("CartPole x="), "{text}");
    env.close().unwrap();
}

#[test]
fn declared_render_modes_construct_for_every_catalog_environment_family() {
    let catalog = NativeEnvCatalog::new().unwrap();

    for descriptor in catalog.descriptors().unwrap() {
        let env_id = descriptor.id().to_string();
        let declared = descriptor.spec().render_modes().to_vec();
        assert!(!declared.is_empty(), "{env_id}");

        for mode in &declared {
            let scalar_cfg = NativeEnvConfig::new(&env_id)
                .with_seed(3)
                .with_render_mode(mode.clone());
            let vector_cfg = NativeVectorEnvConfig::new(&env_id, 1)
                .with_seed(3)
                .with_render_mode(mode.clone());
            match descriptor.action_kind() {
                NativeActionKind::Discrete => {
                    let mut env = catalog.make(scalar_cfg).unwrap_or_else(|error| {
                        panic!("{env_id} declared mode '{mode}' must construct: {error}")
                    });
                    env.close().unwrap();
                    let mut env = catalog.make_vector(vector_cfg).unwrap_or_else(|error| {
                        panic!("{env_id} declared mode '{mode}' must construct a vector: {error}")
                    });
                    env.close().unwrap();
                }
                NativeActionKind::Continuous => {
                    let mut env = catalog.make_continuous(scalar_cfg).unwrap_or_else(|error| {
                        panic!("{env_id} declared mode '{mode}' must construct: {error}")
                    });
                    env.close().unwrap();
                    let mut env =
                        catalog
                            .make_continuous_vector(vector_cfg)
                            .unwrap_or_else(|error| {
                                panic!(
                                    "{env_id} declared mode '{mode}' must construct a vector: \
                                     {error}"
                                )
                            });
                    env.close().unwrap();
                }
                other => panic!("unexpected action family {other:?}"),
            }
        }

        // The undeclared image mode is rejected before construction for every
        // environment, through the family the descriptor names.
        let image_cfg = NativeEnvConfig::new(&env_id).with_render_mode(RenderMode::Image);
        let error = match descriptor.action_kind() {
            NativeActionKind::Discrete => catalog.make(image_cfg).err(),
            NativeActionKind::Continuous => catalog.make_continuous(image_cfg).err(),
            other => panic!("unexpected action family {other:?}"),
        };
        assert!(
            matches!(error, Some(GymnasiumError::InvalidConfigError(_))),
            "{env_id}"
        );
    }
}

#[test]
fn catalog_owns_native_namespace_ids_and_every_resolved_alias() {
    let catalog = NativeEnvCatalog::new().unwrap();

    assert_eq!(NativeEnvCatalog::ID_NAMESPACE, "rs/");
    for id in catalog.ids() {
        assert!(catalog.owns_env_id(id), "{id}");
    }
    for (alias, _) in catalog.aliases() {
        assert!(catalog.owns_env_id(alias), "{alias}");
    }

    // Unresolved IDs in the native namespace stay native-owned so their
    // diagnostics name the native registry.
    assert!(catalog.owns_env_id("rs/never_registered"));
    assert!(catalog.spec("rs/never_registered").is_err());

    // Foreign provider IDs are not claimed.
    assert!(!catalog.owns_env_id("CartPole-v1"));
    assert!(!catalog.owns_env_id(""));
}

#[test]
fn native_catalog_descriptors_cover_every_registered_action_family() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let descriptors = catalog.descriptors().unwrap();
    assert_eq!(descriptors.len(), 5);
    assert_eq!(catalog.ids().len(), descriptors.len());
    assert_eq!(catalog.discrete_ids().len(), 3);
    assert_eq!(catalog.continuous_ids().len(), 2);
    assert_eq!(
        descriptors
            .iter()
            .filter(|descriptor| descriptor.action_kind() == NativeActionKind::Discrete)
            .count(),
        3
    );
    assert_eq!(
        descriptors
            .iter()
            .filter(|descriptor| descriptor.action_kind() == NativeActionKind::Continuous)
            .count(),
        2
    );
    for descriptor in descriptors {
        assert_eq!(
            catalog.spec(descriptor.id()).unwrap().id(),
            descriptor.spec().id()
        );
    }
}

#[test]
fn native_catalog_builds_vector_envs_and_text_frames_without_callers_matching_env_ids() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let mut env = catalog
        .make_vector(
            NativeVectorEnvConfig::new("rs/classic_control/mountaincar", 3)
                .with_seed(11)
                .with_render_mode(RenderMode::Text),
        )
        .unwrap();

    assert_eq!(env.env_id(), MOUNTAIN_CAR_ID);
    assert_eq!(env.num_envs(), 3);
    assert_eq!(env.action_space().end(), 3);
    assert_eq!(env.observation_space().shape(), &[2]);

    let reset = env.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(reset.observations.shape(), &[3, 2]);

    let action =
        <gymnasium_envs::classic_control::DiscreteAction as TensorLike<usize>>::from_shape_vec(
            &[3, 1],
            vec![0_usize, 1, 2],
        )
        .unwrap();
    let step = env.step(action).unwrap();
    assert_eq!(step.observations.shape(), &[3, 2]);
    assert_eq!(step.rewards, vec![-1.0; 3]);

    let frames = catalog
        .text_frames("rs/classic_control/mountaincar", 3, 17)
        .unwrap();
    assert_eq!(frames.len(), 3);
    assert!(
        frames
            .iter()
            .all(|frame: &String| frame.contains("MountainCar position=")),
        "{frames:?}"
    );
}

#[test]
fn native_text_preview_builds_titled_focused_frames_without_cli_assembly() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let preview = NativeTextPreview::render(
        &catalog,
        NativeTextPreviewConfig::new("rs/classic_control/mountaincar")
            .with_count(3)
            .with_seed(17)
            .with_focus(Some(1)),
    )
    .unwrap();

    assert_eq!(preview.spec().id(), MOUNTAIN_CAR_ID);
    let frames = preview.frames();
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].title(), "rs/classic_control/mountain_car #0");
    assert_eq!(frames[1].title(), "rs/classic_control/mountain_car #1");
    assert_eq!(frames[2].title(), "rs/classic_control/mountain_car #2");
    assert!(!frames[0].focused());
    assert!(frames[1].focused());
    assert!(!frames[2].focused());
    assert!(frames
        .iter()
        .all(|frame| frame.text().contains("MountainCar position=")),);
}

#[test]
fn native_text_preview_rejects_focus_outside_grid() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let err = NativeTextPreview::render(
        &catalog,
        NativeTextPreviewConfig::new("rs/classic_control/cart_pole")
            .with_count(2)
            .with_focus(Some(2)),
    )
    .unwrap_err();

    let message = err.to_string();
    assert!(message.contains("focus 2"), "{message}");
    assert!(message.contains("2 tile"), "{message}");
}

#[test]
#[cfg(feature = "dataset")]
fn native_rollout_recorder_captures_scalar_and_vector_rollouts_as_dedicated_seam() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    let scalar = recorder
        .record_rollout(
            NativeRolloutConfig::new("rs/classic_control/cartpole", 2)
                .with_seed(4)
                .with_render_mode(RenderMode::Text)
                .with_metadata_name("native_recorder_scalar")
                .with_tag("source", "native_rollout_recorder_test"),
        )
        .unwrap();
    assert_eq!(scalar.spec().id(), CART_POLE_ID);
    assert_eq!(scalar.steps().len(), 2);
    assert_eq!(
        scalar.trajectory_batch().metadata().name(),
        "native_recorder_scalar"
    );

    let vector = recorder
        .record_vector_rollout(
            NativeVectorRolloutConfig::new("rs/classic_control/cartpole", 2, 2)
                .with_seed(8)
                .with_render_mode(RenderMode::Text)
                .with_metadata_name("native_recorder_vector")
                .with_tag("source", "native_rollout_recorder_test"),
        )
        .unwrap();
    assert_eq!(vector.spec().id(), CART_POLE_ID);
    assert_eq!(vector.num_envs(), 2);
    assert_eq!(vector.steps().len(), 2);
    assert_eq!(
        vector.trajectory_batch().metadata().name(),
        "native_recorder_vector"
    );
}

#[test]
#[cfg(feature = "dataset")]
fn native_vector_rollout_steps_expose_worker_step_semantics_for_summaries() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    let rollout = recorder
        .record_vector_rollout(
            NativeVectorRolloutConfig::new("rs/classic_control/cartpole", 2, 1).with_seed(8),
        )
        .unwrap();

    let step = &rollout.steps()[0];
    assert_eq!(step.worker_steps().len(), 2);
    assert_eq!(step.worker_steps()[0].worker_index(), 0);
    assert_eq!(step.worker_steps()[1].worker_index(), 1);
    assert!(step
        .worker_steps()
        .iter()
        .all(|worker| worker.kind() == VectorWorkerStepKind::Transition));
}

#[test]
#[cfg(feature = "dataset")]
fn native_dataset_smokes_cover_every_catalog_env() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    for kind in NativeEnvKind::all() {
        let scalar = recorder
            .record_rollout(
                NativeRolloutConfig::new(kind.id(), 2)
                    .with_seed(13)
                    .with_render_mode(RenderMode::Text)
                    .with_metadata_name(format!("{}_scalar_dataset_smoke", kind.id()))
                    .with_tag("source", "catalog_wide_dataset_smoke"),
            )
            .unwrap();
        assert_eq!(scalar.spec().id(), kind.id());
        assert_eq!(scalar.steps().len(), 2);
        assert_eq!(scalar.trajectory_batch().metadata().env_id(), kind.id());
        assert_eq!(scalar.trajectory_batch().len(), 1);
        assert_eq!(
            scalar.trajectory_batch().episodes()[0].transitions().len(),
            2,
        );

        let vector = recorder
            .record_vector_rollout(
                NativeVectorRolloutConfig::new(kind.id(), 2, 2)
                    .with_seed(17)
                    .with_render_mode(RenderMode::Text)
                    .with_metadata_name(format!("{}_vector_dataset_smoke", kind.id()))
                    .with_tag("source", "catalog_wide_dataset_smoke"),
            )
            .unwrap();
        assert_eq!(vector.spec().id(), kind.id());
        assert_eq!(vector.num_envs(), 2);
        assert_eq!(vector.steps().len(), 2);
        assert_eq!(vector.trajectory_batch().metadata().env_id(), kind.id());
        assert_eq!(vector.trajectory_batch().len(), 2);
        assert!(vector
            .trajectory_batch()
            .episodes()
            .iter()
            .all(|episode| episode.transitions().len() == 2),);
    }
}

#[test]
#[cfg(feature = "dataset")]
fn native_catalog_records_scalar_rollouts_without_callers_matching_env_ids() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let rollout = catalog
        .record_rollout(
            NativeRolloutConfig::new("rs/classic_control/cartpole", 2)
                .with_seed(4)
                .with_render_mode(RenderMode::Text)
                .with_metadata_name("native_catalog_rollout")
                .with_tag("source", "native_catalog_test"),
        )
        .unwrap();

    assert_eq!(rollout.spec().id(), CART_POLE_ID);
    assert_eq!(rollout.reset_observation().shape(), &[4]);
    assert_eq!(rollout.steps().len(), 2);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.observation().shape() == [4]),);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.render_text().contains("CartPole x=")),);

    let batch = rollout.into_trajectory_batch();
    assert_eq!(batch.metadata().name(), "native_catalog_rollout");
    assert_eq!(batch.metadata().env_id(), CART_POLE_ID);
    assert_eq!(
        batch.metadata().tags().get("source").unwrap(),
        "native_catalog_test",
    );
    assert_eq!(batch.len(), 1);
    assert_eq!(batch.episodes()[0].transitions().len(), 2);
}

#[test]
#[cfg(feature = "dataset")]
fn native_catalog_records_vector_rollouts_without_callers_matching_env_ids() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let rollout = catalog
        .record_vector_rollout(
            NativeVectorRolloutConfig::new("rs/classic_control/cartpole", 2, 3)
                .with_seed(8)
                .with_render_mode(RenderMode::Text)
                .with_metadata_name("native_catalog_vector_rollout")
                .with_tag("source", "native_catalog_vector_test"),
        )
        .unwrap();

    assert_eq!(rollout.spec().id(), CART_POLE_ID);
    assert_eq!(rollout.num_envs(), 2);
    assert_eq!(rollout.reset_observations().shape(), &[2, 4]);
    assert_eq!(rollout.reset_render_texts().len(), 2);
    assert!(rollout
        .reset_render_texts()
        .iter()
        .all(|text| text.contains("CartPole x=")),);
    assert_eq!(rollout.steps().len(), 3);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.actions().shape() == [2, 1]),);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.observations().shape() == [2, 4]),);
    assert!(rollout.steps().iter().all(|step| step.rewards().len() == 2),);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.render_texts().len() == 2),);

    let batch = rollout.into_trajectory_batch();
    assert_eq!(batch.metadata().name(), "native_catalog_vector_rollout");
    assert_eq!(batch.metadata().env_id(), CART_POLE_ID);
    assert_eq!(
        batch.metadata().tags().get("source").unwrap(),
        "native_catalog_vector_test",
    );
    assert_eq!(batch.len(), 2);
    assert!(batch
        .episodes()
        .iter()
        .all(|episode| episode.transitions().len() == 3),);
}

#[test]
#[cfg(feature = "dataset")]
fn rollout_summaries_capture_render_text_only_under_text_producing_modes() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    let scalar_for = |render_mode: RenderMode| {
        recorder
            .record_rollout(
                NativeRolloutConfig::new(CART_POLE_ID, 2)
                    .with_seed(4)
                    .with_render_mode(render_mode),
            )
            .unwrap()
    };

    // Text-producing modes capture per-step frames.
    for mode in [RenderMode::Text, RenderMode::Human] {
        let rollout = scalar_for(mode.clone());
        assert!(
            rollout.reset_render_text().contains("CartPole x="),
            "mode {mode}: {:?}",
            rollout.reset_render_text()
        );
        assert!(
            rollout
                .steps()
                .iter()
                .all(|step| step.render_text().contains("CartPole x=")),
            "mode {mode}"
        );
    }

    // Non-text modes record no frames instead of failing or flattening typed
    // output, and the recorded trajectory is byte-identical across modes.
    let text = scalar_for(RenderMode::Text);
    for mode in [RenderMode::None, RenderMode::Scene] {
        let rollout = scalar_for(mode.clone());
        assert!(rollout.reset_render_text().is_empty(), "mode {mode}");
        assert!(
            rollout
                .steps()
                .iter()
                .all(|step| step.render_text().is_empty()),
            "mode {mode}"
        );
        assert_eq!(
            rollout.trajectory_batch(),
            text.trajectory_batch(),
            "mode {mode}"
        );
    }

    let vector_for = |render_mode: RenderMode| {
        recorder
            .record_vector_rollout(
                NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 2)
                    .with_seed(8)
                    .with_render_mode(render_mode),
            )
            .unwrap()
    };

    let text = vector_for(RenderMode::Text);
    assert!(text
        .reset_render_texts()
        .iter()
        .all(|frame| frame.contains("CartPole x=")));
    for mode in [RenderMode::None, RenderMode::Scene] {
        let rollout = vector_for(mode.clone());
        // Per-worker shape is preserved even when no frame is captured.
        assert_eq!(rollout.reset_render_texts().len(), 2, "mode {mode}");
        assert!(
            rollout.reset_render_texts().iter().all(String::is_empty),
            "mode {mode}"
        );
        assert!(
            rollout.steps().iter().all(|step| {
                step.render_texts().len() == 2 && step.render_texts().iter().all(String::is_empty)
            }),
            "mode {mode}"
        );
        assert_eq!(
            rollout.trajectory_batch(),
            text.trajectory_batch(),
            "mode {mode}"
        );
    }
}
