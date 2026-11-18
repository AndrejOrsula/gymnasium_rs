//! Python/Gymnasium environment routing: check/rollout against Python envs and the python-feature gate.

#[cfg(feature = "python")]
use std::fs;

#[test]
#[cfg(feature = "python")]
fn check_runs_against_python_continuous_env_when_python_feature_is_enabled() {
    if !crate::python_gymnasium_available() {
        eprintln!(
            "Skipping Python CLI check smoke: python3 absent and GYMNASIUM_RS_SKIP_PYTHON_PARITY is set"
        );
        return;
    }

    let output = crate::gymnasium(&["check", "MountainCarContinuous-v0", "--seed", "3"]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let stdout = crate::stdout(&output);
    assert!(
        stdout.contains("env_id: MountainCarContinuous-v0"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("check: issues-found"), "stdout: {stdout}");
    assert!(stdout.contains("issues:"), "stdout: {stdout}");
}

#[test]
#[cfg(feature = "python")]
fn check_runs_against_python_discrete_env_when_python_feature_is_enabled() {
    if !crate::python_gymnasium_available() {
        eprintln!(
            "Skipping Python CLI check smoke: python3 absent and GYMNASIUM_RS_SKIP_PYTHON_PARITY is set"
        );
        return;
    }

    let output = crate::gymnasium(&["check", "CartPole-v1", "--seed", "3"]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let stdout = crate::stdout(&output);
    assert!(stdout.contains("env_id: CartPole-v1"), "stdout: {stdout}");
    assert!(stdout.contains("check: issues-found"), "stdout: {stdout}");
    assert!(stdout.contains("issues:"), "stdout: {stdout}");
}

#[test]
#[cfg(feature = "python")]
fn check_closes_the_constructed_python_environment_once() {
    if !crate::python_gymnasium_available() {
        eprintln!(
            "Skipping Python CLI cleanup smoke: python3 absent and GYMNASIUM_RS_SKIP_PYTHON_PARITY is set"
        );
        return;
    }

    let module_name = crate::unique_python_module_name("gymnasium_cli_close_tracked");
    let module_dir = crate::write_python_module(
        &module_name,
        r#"
import gymnasium as gym
import numpy as np
import os
from gymnasium import spaces

class CloseTrackedEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, render_mode=None):
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        return np.array([0.0], dtype=np.float32), 0.0, False, False, {}

    def close(self):
        with open(os.environ["GYMNASIUM_RS_CLOSE_MARKER"], "a", encoding="utf-8") as marker:
            marker.write("closed\n")

gym.register(
    id="CloseTracked-v0",
    entry_point=CloseTrackedEnv,
    disable_env_checker=True,
)
"#,
    );
    let marker = module_dir.path().join("closed.txt");
    let env_id = format!("{module_name}:CloseTracked-v0");

    let output = crate::gymnasium_with_pythonpath_and_env(
        &["check", &env_id, "--seed", "3"],
        module_dir.path(),
        "GYMNASIUM_RS_CLOSE_MARKER",
        &marker,
    );
    let close_calls = fs::read_to_string(&marker).unwrap_or_default();

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    assert_eq!(close_calls, "closed\n");
}

#[test]
#[cfg(feature = "python")]
fn check_reports_python_observation_space_errors_without_action_fallback() {
    if !crate::python_gymnasium_available() {
        eprintln!(
            "Skipping Python CLI diagnostic smoke: python3 absent and GYMNASIUM_RS_SKIP_PYTHON_PARITY is set"
        );
        return;
    }

    let module_name = crate::unique_python_module_name("gymnasium_cli_bad_observation");
    let module_dir = crate::write_python_module(
        &module_name,
        r#"
import gymnasium as gym
import numpy as np
from gymnasium import spaces

class BadObservationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, render_mode=None):
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.MultiDiscrete([2, 3])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return [0, 0], {}

    def step(self, action):
        return [0, 0], 0.0, False, False, {}

gym.register(
    id="BadObservation-v0",
    entry_point=BadObservationEnv,
    disable_env_checker=True,
)
"#,
    );
    let env_id = format!("{module_name}:BadObservation-v0");

    let output =
        crate::gymnasium_with_pythonpath(&["check", &env_id, "--seed", "3"], module_dir.path());

    assert!(
        !output.status.success(),
        "stdout: {}",
        crate::stdout(&output)
    );
    let stderr = crate::stderr(&output);
    assert!(stderr.contains("observation_space"), "stderr: {stderr}");
    assert!(
        stderr.contains("MultiDiscrete Python spaces need typed integer action support"),
        "stderr: {stderr}"
    );
    assert!(
        !stderr.contains("PythonMultiDiscreteActionEnv requires a MultiDiscrete action space"),
        "stderr should not hide the observation-space error behind action fallback: {stderr}"
    );
}

#[test]
#[cfg(feature = "python")]
fn rollout_runs_against_python_continuous_env_when_python_feature_is_enabled() {
    if !crate::python_gymnasium_available() {
        eprintln!(
            "Skipping Python CLI rollout smoke: python3 absent and GYMNASIUM_RS_SKIP_PYTHON_PARITY is set"
        );
        return;
    }

    let output = crate::gymnasium(&[
        "rollout",
        "MountainCarContinuous-v0",
        "--steps",
        "2",
        "--seed",
        "3",
    ]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let stdout = crate::stdout(&output);
    assert!(
        stdout.contains("env_id: MountainCarContinuous-v0"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("reset: shape=[2]"), "stdout: {stdout}");
    assert!(stdout.contains("step=1"), "stdout: {stdout}");
}

#[test]
#[cfg(feature = "python")]
fn rollout_runs_against_python_discrete_env_when_python_feature_is_enabled() {
    if !crate::python_gymnasium_available() {
        eprintln!(
            "Skipping Python CLI rollout smoke: python3 absent and GYMNASIUM_RS_SKIP_PYTHON_PARITY is set"
        );
        return;
    }

    let output = crate::gymnasium(&["rollout", "CartPole-v1", "--steps", "1"]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let stdout = crate::stdout(&output);
    assert!(stdout.contains("env_id: CartPole-v1"), "stdout: {stdout}");
    assert!(stdout.contains("reset: shape=[4]"), "stdout: {stdout}");
    assert!(stdout.contains("step=1"), "stdout: {stdout}");
}

#[test]
#[cfg(feature = "python")]
fn rollout_escapes_python_render_controls_and_preserves_lf() {
    if !crate::python_gymnasium_available() {
        eprintln!(
            "Skipping Python CLI hostile-render smoke: python3 absent and GYMNASIUM_RS_SKIP_PYTHON_PARITY is set"
        );
        return;
    }

    let module_name = crate::unique_python_module_name("gymnasium_cli_hostile_render");
    let module_dir = crate::write_python_module(
        &module_name,
        r#"
import gymnasium as gym
import numpy as np
from gymnasium import spaces

class HostileRenderEnv(gym.Env):
    metadata = {"render_modes": ["text"]}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        return np.array([0.0], dtype=np.float32), 0.0, False, False, {}

    def render(self):
        return "frame\nnext\r\u001b[31mred\u0085"

gym.register(
    id="HostileRender-v0",
    entry_point=HostileRenderEnv,
    disable_env_checker=True,
)
"#,
    );
    let env_id = format!("{module_name}:HostileRender-v0");

    let output = crate::gymnasium_with_pythonpath(
        &[
            "rollout",
            &env_id,
            "--render-mode",
            "text",
            "--steps",
            "1",
            "--seed",
            "3",
        ],
        module_dir.path(),
    );

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let stdout = crate::stdout(&output);
    assert!(
        stdout.contains("frame\nnext\\r\\u{1b}[31mred\\u{85}"),
        "render text must preserve LF and escape unsafe controls: {stdout:?}"
    );
    assert!(
        stdout
            .chars()
            .all(|character| character == '\n' || !character.is_control()),
        "render output contains a terminal control: {stdout:?}"
    );
}

#[test]
#[cfg(not(feature = "python"))]
fn python_ids_have_explicit_unsupported_diagnostic() {
    let output = crate::gymnasium(&["rollout", "CartPole-v1", "--steps", "1"]);

    assert!(
        !output.status.success(),
        "stdout: {}",
        crate::stdout(&output)
    );
    assert!(
        crate::stderr(&output).contains("Python/Gymnasium environment IDs like 'CartPole-v1' require rebuilding the CLI with the python feature"),
        "stderr: {}",
        crate::stderr(&output)
    );
}
