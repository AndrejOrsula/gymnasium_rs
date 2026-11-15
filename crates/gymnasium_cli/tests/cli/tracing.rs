//! Tracing/stdout-protocol policy: telemetry is opt-in on stderr and never alters the stdout command protocol or fatal-error visibility.

#[cfg(any(feature = "envs", feature = "python"))]
use crate::{gymnasium_command, stderr, stdout};
#[cfg(feature = "python")]
use crate::{python_gymnasium_available, unique_python_module_name, write_python_module};

#[test]
#[cfg(feature = "envs")]
fn tracing_is_opt_in_and_never_changes_stdout_protocol() {
    let plain = gymnasium_command()
        .arg("list")
        .env_remove("RUST_LOG")
        .output()
        .expect("failed to run gymnasium CLI without tracing");
    let traced = gymnasium_command()
        .arg("list")
        .env("RUST_LOG", "gymnasium=debug")
        .output()
        .expect("failed to run gymnasium CLI with tracing");

    assert!(plain.status.success(), "stderr: {}", stderr(&plain));
    assert!(traced.status.success(), "stderr: {}", stderr(&traced));
    assert_eq!(plain.stdout, traced.stdout);
    assert!(plain.stderr.is_empty(), "stderr: {}", stderr(&plain));

    let telemetry = stderr(&traced);
    assert!(
        telemetry.contains("gymnasium.cli.command"),
        "stderr: {telemetry}"
    );
    assert!(
        telemetry.contains("command=\"list\""),
        "stderr: {telemetry}"
    );
    assert!(
        telemetry.contains("initialized native environment catalog"),
        "stderr: {telemetry}"
    );

    // Telemetry schema: the command lifecycle span carries one run ID for the
    // whole invocation plus the telemetry schema version, on stderr only.
    let run_ids: Vec<&str> = cli_run_ids(&telemetry);
    assert!(
        !run_ids.is_empty(),
        "traced stderr must carry run_id= on the command span: {telemetry}"
    );
    for run_id in &run_ids {
        assert_eq!(run_id.len(), 32, "run ID must be 32 hex digits: {run_id}");
        assert!(
            run_id
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "run ID must be lowercase hex: {run_id}"
        );
        assert_eq!(
            *run_id, run_ids[0],
            "one CLI invocation must reuse one run ID: {telemetry}"
        );
    }
    assert!(
        telemetry.contains("telemetry_schema=3"),
        "traced stderr must carry the schema version: {telemetry}"
    );
    assert!(
        !stdout(&traced).contains("run_id"),
        "run correlation must never leak into the stdout protocol"
    );
}

/// Extracts every `run_id=<token>` value from formatted stderr telemetry.
#[cfg(feature = "envs")]
fn cli_run_ids(telemetry: &str) -> Vec<&str> {
    telemetry
        .match_indices("run_id=")
        .map(|(start, key)| {
            let value = &telemetry[start + key.len()..];
            let end = value
                .find(|c: char| !c.is_ascii_hexdigit())
                .unwrap_or(value.len());
            &value[..end]
        })
        .collect()
}

#[test]
#[cfg(feature = "envs")]
fn fatal_error_remains_visible_when_tracing_is_disabled() {
    let output = gymnasium_command()
        .args(["check", "rs/does-not-exist"])
        .env("RUST_LOG", "off")
        .output()
        .expect("failed to run gymnasium CLI with tracing disabled");

    assert!(!output.status.success());
    assert!(output.stdout.is_empty(), "stdout: {}", stdout(&output));
    let diagnostic = stderr(&output);
    assert!(diagnostic.starts_with("error: "), "stderr: {diagnostic}");
    assert!(
        diagnostic.contains("rs/does-not-exist"),
        "stderr: {diagnostic}"
    );
    assert!(
        !diagnostic.contains("command failed"),
        "stderr: {diagnostic}"
    );
}

#[test]
#[cfg(feature = "python")]
fn python_close_failure_remains_visible_when_tracing_is_disabled() {
    use std::env;
    use std::iter;

    if !python_gymnasium_available() {
        eprintln!(
            "Skipping Python CLI cleanup regression: python3 absent and GYMNASIUM_RS_SKIP_PYTHON_PARITY is set"
        );
        return;
    }

    let module_name = unique_python_module_name("gymnasium_cli_close_failure");
    let module_dir = write_python_module(
        &module_name,
        r#"
import gymnasium as gym
import numpy as np
from gymnasium import spaces

class CloseFailureEnv(gym.Env):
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
        raise RuntimeError("injected close failure")

gym.register(
    id="CloseFailure-v0",
    entry_point=CloseFailureEnv,
    disable_env_checker=True,
)
"#,
    );
    let env_id = format!("{module_name}:CloseFailure-v0");
    let python_path = env::join_paths(
        iter::once(module_dir.path().to_path_buf()).chain(
            env::var_os("PYTHONPATH")
                .into_iter()
                .flat_map(|paths| env::split_paths(&paths).collect::<Vec<_>>()),
        ),
    )
    .expect("failed to build PYTHONPATH");

    let output = gymnasium_command()
        .args(["rollout", &env_id, "--steps", "0", "--seed", "3"])
        .env("PYTHONPATH", python_path)
        .env("RUST_LOG", "off")
        .output()
        .expect("failed to run gymnasium CLI with tracing disabled");

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    let diagnostic = stderr(&output);
    assert!(diagnostic.starts_with("error: "), "stderr: {diagnostic}");
    assert!(
        diagnostic.contains("injected close failure"),
        "stderr: {diagnostic}"
    );
    assert!(
        !diagnostic.contains("command failed"),
        "stderr: {diagnostic}"
    );
}
