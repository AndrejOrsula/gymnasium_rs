//! Shared support for the classic-control suite: assertion helpers, reset-info
//! fixtures, and the Python Gymnasium parity harness (trace runner + parsers +
//! `PythonGymnasium*` types), including parser regression checks.

use ndarray::{Array, IxDyn};
use std::process::Command;
use std::{env, io};

use gymnasium_core::{
    EnvironmentOperation, GymnasiumError, InfoValue, MutationDisposition, ResetOptions,
};
use std::collections::BTreeMap;

pub(crate) fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1.0e-12,
        "expected {expected}, got {actual}",
    );
}

pub(crate) fn assert_observation_close(observation: &Array<f32, IxDyn>, expected: &[f64]) {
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

pub(crate) fn reset_info_options() -> ResetOptions {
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

pub(crate) fn assert_opaque_render_lifecycle_error(error: GymnasiumError) {
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Render,
            disposition: MutationDisposition::ProviderUnknown,
            source,
        } => assert!(matches!(*source, GymnasiumError::EnvLifecycleError(_))),
        error => panic!("expected opaque render lifecycle error, got {error:?}"),
    }
}

pub(crate) fn assert_reset_info_rejected<T>(result: Result<T, GymnasiumError>) {
    match result {
        Ok(_) => panic!("reset unexpectedly accepted unsupported info"),
        Err(error) => assert_unsupported_reset_info(error),
    }
}

#[derive(Debug)]
pub(crate) struct PythonGymnasiumTrace {
    reset_observation: Vec<f64>,
    steps: Vec<PythonGymnasiumStep>,
}

impl PythonGymnasiumTrace {
    pub(crate) fn reset_observation(&self) -> &[f64] {
        &self.reset_observation
    }

    pub(crate) fn steps(&self) -> &[PythonGymnasiumStep] {
        &self.steps
    }
}

#[derive(Debug)]
pub(crate) struct PythonGymnasiumStep {
    observation: Vec<f64>,
    reward: f64,
    terminated: bool,
    truncated: bool,
}

impl PythonGymnasiumStep {
    pub(crate) fn observation(&self) -> &[f64] {
        &self.observation
    }

    pub(crate) fn reward(&self) -> f64 {
        self.reward
    }

    pub(crate) fn terminated(&self) -> bool {
        self.terminated
    }

    pub(crate) fn truncated(&self) -> bool {
        self.truncated
    }
}

/// Actions to drive a Python parity trace with: discrete envs take an integer
/// per step, continuous envs a scalar f64 that Python re-encodes as the env's
/// f32 action array.
pub(crate) enum TraceActions<'actions> {
    Discrete(&'actions [usize]),
    Continuous(&'actions [f64]),
}

impl TraceActions<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Discrete(actions) => actions.len(),
            Self::Continuous(actions) => actions.len(),
        }
    }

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

/// Opt-out for the Python Gymnasium parity traces. Set it only when `python3` is genuinely
/// unavailable; every parity assertion below is inert while it is set.
const SKIP_PYTHON_PARITY_VAR: &str = "GYMNASIUM_RS_SKIP_PYTHON_PARITY";

/// One constructor keyword argument for a Python parity trace, forwarded to
/// `gym.make(env_id, **kwargs)` (for example `sutton_barto_reward`, `goal_velocity` or `g`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum TraceKwarg {
    Bool(bool),
    Float(f64),
}

/// Encodes constructor keyword arguments as the JSON object the trace script decodes.
///
/// Keys must be plain Python identifiers (so no JSON escaping is needed) and unique; floats must
/// be finite (JSON has no NaN or infinity) and use Rust's shortest round-trip form, which keeps a
/// float a float on the Python side (`5.0`, not `5`).
fn encode_trace_kwargs(kwargs: &[(&str, TraceKwarg)]) -> Result<String, String> {
    let mut fields = Vec::with_capacity(kwargs.len());
    for (index, (key, value)) in kwargs.iter().enumerate() {
        let identifier = key
            .chars()
            .next()
            .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
            && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !identifier {
            return Err(format!(
                "Python trace kwarg '{key}' is not a plain Python identifier"
            ));
        }
        if kwargs[..index].iter().any(|(earlier, _)| earlier == key) {
            return Err(format!("Python trace kwarg '{key}' is repeated"));
        }
        let value = match value {
            TraceKwarg::Bool(value) => value.to_string(),
            TraceKwarg::Float(value) if value.is_finite() => format!("{value:?}"),
            TraceKwarg::Float(value) => {
                return Err(format!(
                    "Python trace kwarg '{key}' must be finite, got {value}"
                ));
            }
        };
        fields.push(format!("\"{key}\": {value}"));
    }
    Ok(format!("{{{}}}", fields.join(", ")))
}

/// [`python_gymnasium_trace_with_kwargs`] with the env's default constructor arguments.
pub(crate) fn python_gymnasium_trace(
    env_id: &str,
    initial_state: &[f64],
    actions: &TraceActions<'_>,
) -> Result<Option<PythonGymnasiumTrace>, String> {
    python_gymnasium_trace_with_kwargs(env_id, &[], initial_state, actions)
}

/// Runs `gym.make(env_id, **kwargs)` in Python Gymnasium, pins its state to `initial_state`,
/// steps `actions` and returns the reset observation and every step's observation, reward and
/// flags. Steps past termination are forwarded as-is (Gymnasium only warns).
pub(crate) fn python_gymnasium_trace_with_kwargs(
    env_id: &str,
    kwargs: &[(&str, TraceKwarg)],
    initial_state: &[f64],
    actions: &TraceActions<'_>,
) -> Result<Option<PythonGymnasiumTrace>, String> {
    let kwargs = encode_trace_kwargs(kwargs)?;
    let initial_state = initial_state
        .iter()
        .map(f64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let output = match Command::new("python3")
        .arg("-c")
        .arg(PYTHON_GYMNASIUM_TRACE_SCRIPT)
        .arg(env_id)
        .arg(&initial_state)
        .arg(actions.encode())
        .arg(actions.kind())
        .arg(&kwargs)
        .output()
    {
        Ok(output) => output,
        // A missing interpreter is the one condition under which parity genuinely cannot
        // be checked. Skipping silently would let every parity test pass while verifying
        // nothing, so the skip has to be asked for: an optional job may skip only with an
        // explicit reason, and the opt-out is that reason.
        // Without it this is a hard failure, so a `python3` that disappears from CI cannot
        // quietly delete this coverage.
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return if env::var_os(SKIP_PYTHON_PARITY_VAR).is_some() {
                Ok(None)
            } else {
                Err(format!(
                    "python3 was not found, so Python Gymnasium parity for {env_id} could not \
                     be verified. Install python3 with the Gymnasium version this repository \
                     pins, or set {SKIP_PYTHON_PARITY_VAR}=1 to skip these parity tests \
                     deliberately."
                ))
            };
        }
        Err(err) => return Err(format!("failed to run python3: {err}")),
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    if !output.status.success() {
        return Err(format!(
            "Python Gymnasium trace for {env_id} failed with status {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status.code(),
        ));
    }

    parse_python_gymnasium_trace(&stdout, actions.len())
}

fn parse_python_gymnasium_trace(
    stdout: &str,
    expected_steps: usize,
) -> Result<Option<PythonGymnasiumTrace>, String> {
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

    if steps.len() != expected_steps {
        return Err(format!(
            "Python trace emitted {} steps, expected {expected_steps} from the requested actions",
            steps.len(),
        ));
    }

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
import json
import sys

import gymnasium as gym
import numpy as np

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

# Constructor keyword arguments, e.g. {"sutton_barto_reward": true}; absent means defaults.
kwargs = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
if not isinstance(kwargs, dict):
    raise SystemExit(f"constructor kwargs must be a JSON object, got {kwargs!r}")

env = gym.make(env_id, **kwargs)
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

#[cfg(test)]
mod tests {
    use super::TraceKwarg;

    #[test]
    fn python_trace_kwargs_encode_as_a_json_object() {
        assert_eq!(super::encode_trace_kwargs(&[]).unwrap(), "{}");
        assert_eq!(
            super::encode_trace_kwargs(&[
                ("sutton_barto_reward", TraceKwarg::Bool(true)),
                ("g", TraceKwarg::Float(5.0)),
                ("goal_velocity", TraceKwarg::Float(0.055)),
            ])
            .unwrap(),
            r#"{"sutton_barto_reward": true, "g": 5.0, "goal_velocity": 0.055}"#,
        );
        assert!(super::encode_trace_kwargs(&[("g", TraceKwarg::Float(f64::NAN))]).is_err());
        assert!(super::encode_trace_kwargs(&[("bad\"key", TraceKwarg::Bool(true))]).is_err());
        assert!(super::encode_trace_kwargs(&[("1g", TraceKwarg::Bool(true))]).is_err());
        assert!(
            super::encode_trace_kwargs(&[
                ("g", TraceKwarg::Float(1.0)),
                ("g", TraceKwarg::Float(2.0))
            ])
            .is_err()
        );
    }

    #[test]
    fn python_trace_parser_requires_exact_requested_step_count() {
        let output = "reset 0\nstep 0 0 0 1\n";

        assert!(super::parse_python_gymnasium_trace(output, 0).is_err());
        assert!(super::parse_python_gymnasium_trace(output, 1).is_ok());
    }
}
