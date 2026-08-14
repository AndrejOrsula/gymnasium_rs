#[cfg(all(feature = "envs", feature = "ratatui"))]
use portable_pty::{
    native_pty_system, Child, CommandBuilder, ExitStatus as PtyExitStatus, MasterPty, PtySize,
};
#[cfg(all(feature = "envs", feature = "ratatui"))]
use sha2::{Digest, Sha256};
use std::process::{Command, Output};
#[cfg(all(feature = "envs", feature = "ratatui"))]
use std::time::{Duration, Instant};
#[cfg(all(feature = "envs", feature = "ratatui"))]
use std::{
    io::{Read, Write},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::JoinHandle,
};

fn gymnasium(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gymnasium"))
        .args(args)
        .output()
        .expect("failed to run gymnasium CLI")
}

#[cfg(feature = "python")]
fn gymnasium_with_pythonpath(args: &[&str], python_path: &std::path::Path) -> Output {
    let paths = std::iter::once(python_path.to_path_buf())
        .chain(
            std::env::var_os("PYTHONPATH")
                .into_iter()
                .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>()),
        )
        .collect::<Vec<_>>();
    let python_path = std::env::join_paths(paths).expect("failed to build PYTHONPATH");

    Command::new(env!("CARGO_BIN_EXE_gymnasium"))
        .args(args)
        .env("PYTHONPATH", python_path)
        .output()
        .expect("failed to run gymnasium CLI")
}

#[cfg(feature = "python")]
fn gymnasium_with_pythonpath_and_env(
    args: &[&str],
    python_path: &std::path::Path,
    key: &str,
    value: &std::path::Path,
) -> Output {
    let paths = std::iter::once(python_path.to_path_buf())
        .chain(
            std::env::var_os("PYTHONPATH")
                .into_iter()
                .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>()),
        )
        .collect::<Vec<_>>();
    let python_path = std::env::join_paths(paths).expect("failed to build PYTHONPATH");

    Command::new(env!("CARGO_BIN_EXE_gymnasium"))
        .args(args)
        .env("PYTHONPATH", python_path)
        .env(key, value)
        .output()
        .expect("failed to run gymnasium CLI")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
#[cfg(feature = "envs")]
fn tracing_is_opt_in_and_never_changes_stdout_protocol() {
    let plain = Command::new(env!("CARGO_BIN_EXE_gymnasium"))
        .arg("list")
        .env_remove("RUST_LOG")
        .output()
        .expect("failed to run gymnasium CLI without tracing");
    let traced = Command::new(env!("CARGO_BIN_EXE_gymnasium"))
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
        telemetry.contains("telemetry_schema=1"),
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
    let output = Command::new(env!("CARGO_BIN_EXE_gymnasium"))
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
fn help_lists_smoke_commands() {
    let output = gymnasium(&["--help"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("check"), "stdout: {stdout}");
    assert!(stdout.contains("rollout"), "stdout: {stdout}");
    assert!(stdout.contains("watch"), "stdout: {stdout}");
}

#[test]
fn watch_help_lists_deterministic_format_overrides() {
    let output = gymnasium(&["watch", "--help"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let help = stdout(&output);
    assert!(help.contains("--format"), "stdout: {help}");
    for format in ["trajectory", "metrics", "arrow"] {
        assert!(help.contains(format), "missing {format} in stdout: {help}");
    }
    assert!(!help.contains("--follow"), "stdout: {help}");
}

#[test]
fn view_help_describes_live_mode_and_nonzero_fallback_fps() {
    let output = gymnasium(&["view", "--help"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let help = stdout(&output);
    assert!(help.contains("live terminal viewer"), "stdout: {help}");
    assert!(help.contains("--fallback-fps"), "stdout: {help}");
    assert!(help.contains("[default: 20]"), "stdout: {help}");

    let zero = gymnasium(&[
        "view",
        "rs/classic_control/mountain_car",
        "--fallback-fps",
        "0",
    ]);
    assert!(!zero.status.success(), "stdout: {}", stdout(&zero));
}

#[test]
#[cfg(feature = "envs")]
fn check_runs_against_native_cart_pole() {
    let output = gymnasium(&["check", "rs/classic_control/cart_pole", "--seed", "1"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("env_id: rs/classic_control/cart_pole"));
    assert!(stdout.contains("check: ok"));
    assert!(stdout.contains("issues: 0"));

    let strict = gymnasium(&[
        "check",
        "rs/classic_control/cart_pole",
        "--seed",
        "1",
        "--strict",
    ]);
    assert!(strict.status.success(), "stderr: {}", stderr(&strict));
}

#[test]
#[cfg(feature = "envs")]
fn native_discovery_check_and_rollout_include_continuous_action_envs() {
    let listed = gymnasium(&["list"]);
    assert!(listed.status.success(), "stderr: {}", stderr(&listed));
    let listed = stdout(&listed);
    assert!(
        listed.contains("rs/classic_control/pendulum"),
        "stdout: {listed}"
    );
    assert!(
        listed.contains("rs/classic_control/mountain_car_continuous"),
        "stdout: {listed}"
    );

    let checked = gymnasium(&["check", "rs/classic_control/pendulum", "--seed", "1"]);
    assert!(checked.status.success(), "stderr: {}", stderr(&checked));
    assert!(stdout(&checked).contains("check: ok"));

    let rollout = gymnasium(&[
        "rollout",
        "rs/classic_control/mountain_car_continuous",
        "--steps",
        "2",
        "--seed",
        "2",
    ]);
    assert!(rollout.status.success(), "stderr: {}", stderr(&rollout));
    let rollout = stdout(&rollout);
    assert!(rollout.contains("reset: shape=[2]"), "stdout: {rollout}");
    assert!(rollout.contains("step=1"), "stdout: {rollout}");
}

#[test]
#[cfg(feature = "envs")]
fn rollout_runs_against_native_alias() {
    let output = gymnasium(&[
        "rollout",
        "rs/classic_control/mountaincar",
        "--steps",
        "2",
        "--seed",
        "2",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("env_id: rs/classic_control/mountain_car"));
    assert!(stdout.contains("reset: shape=[2]"));
    assert!(stdout.contains("step=1"));
}

#[test]
#[cfg(feature = "envs")]
fn rollout_rejects_undeclared_render_modes_before_construction() {
    let output = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        "--render-mode",
        "rgb_array",
    ]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    // Failing before construction means no rollout output was produced.
    assert!(output.stdout.is_empty(), "stdout: {}", stdout(&output));
    let diagnostic = stderr(&output);
    assert!(
        diagnostic.contains("does not support render mode 'rgb_array'"),
        "stderr: {diagnostic}"
    );
    assert!(
        diagnostic.contains("no environment was constructed"),
        "stderr: {diagnostic}"
    );
}

#[test]
#[cfg(feature = "python")]
fn check_runs_against_python_continuous_env_when_python_feature_is_enabled() {
    if !python_gymnasium_available() {
        eprintln!("Skipping Python CLI check smoke because Python Gymnasium is not installed");
        return;
    }

    let output = gymnasium(&["check", "MountainCarContinuous-v0", "--seed", "3"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("env_id: MountainCarContinuous-v0"));
    assert!(stdout.contains("check: issues-found"));
    assert!(stdout.contains("issues:"));
}

#[test]
#[cfg(feature = "python")]
fn check_runs_against_python_discrete_env_when_python_feature_is_enabled() {
    if !python_gymnasium_available() {
        eprintln!("Skipping Python CLI check smoke because Python Gymnasium is not installed");
        return;
    }

    let output = gymnasium(&["check", "CartPole-v1", "--seed", "3"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("env_id: CartPole-v1"));
    assert!(stdout.contains("check: issues-found"));
    assert!(stdout.contains("issues:"));
}

#[test]
#[cfg(feature = "python")]
fn check_closes_the_constructed_python_environment_once() {
    if !python_gymnasium_available() {
        eprintln!("Skipping Python CLI cleanup smoke because Python Gymnasium is not installed");
        return;
    }

    let module_name = unique_python_module_name("gymnasium_cli_close_tracked");
    let module_dir = write_python_module(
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
    let marker = module_dir.join("closed.txt");
    let env_id = format!("{module_name}:CloseTracked-v0");

    let output = gymnasium_with_pythonpath_and_env(
        &["check", &env_id, "--seed", "3"],
        &module_dir,
        "GYMNASIUM_RS_CLOSE_MARKER",
        &marker,
    );
    let close_calls = std::fs::read_to_string(&marker).unwrap_or_default();
    std::fs::remove_dir_all(module_dir).unwrap();

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert_eq!(close_calls, "closed\n");
}

#[test]
#[cfg(feature = "python")]
fn check_reports_python_observation_space_errors_without_action_fallback() {
    if !python_gymnasium_available() {
        eprintln!("Skipping Python CLI diagnostic smoke because Python Gymnasium is not installed");
        return;
    }

    let module_name = unique_python_module_name("gymnasium_cli_bad_observation");
    let module_dir = write_python_module(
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

    let output = gymnasium_with_pythonpath(&["check", &env_id, "--seed", "3"], &module_dir);

    std::fs::remove_dir_all(module_dir).unwrap();
    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    let stderr = stderr(&output);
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
    if !python_gymnasium_available() {
        eprintln!("Skipping Python CLI rollout smoke because Python Gymnasium is not installed");
        return;
    }

    let output = gymnasium(&[
        "rollout",
        "MountainCarContinuous-v0",
        "--steps",
        "2",
        "--seed",
        "3",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("env_id: MountainCarContinuous-v0"));
    assert!(stdout.contains("reset: shape=[2]"));
    assert!(stdout.contains("step=1"));
}

#[test]
#[cfg(feature = "python")]
fn rollout_runs_against_python_discrete_env_when_python_feature_is_enabled() {
    if !python_gymnasium_available() {
        eprintln!("Skipping Python CLI rollout smoke because Python Gymnasium is not installed");
        return;
    }

    let output = gymnasium(&["rollout", "CartPole-v1", "--steps", "1"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("env_id: CartPole-v1"));
    assert!(stdout.contains("reset: shape=[4]"));
    assert!(stdout.contains("step=1"));
}

#[test]
#[cfg(not(feature = "python"))]
fn python_ids_have_explicit_unsupported_diagnostic() {
    let output = gymnasium(&["rollout", "CartPole-v1", "--steps", "1"]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    assert!(
        stderr(&output).contains("Python/Gymnasium environment IDs like 'CartPole-v1' require rebuilding the CLI with the python feature"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
#[cfg(not(feature = "envs"))]
fn native_commands_report_missing_envs_feature() {
    let output = gymnasium(&["check", "rs/classic_control/cart_pole"]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    assert!(
        stderr(&output).contains("rebuild the CLI with the envs feature"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
#[cfg(not(feature = "dataset"))]
fn recording_paths_require_dataset_feature() {
    let record = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--record",
        "rollout.jsonl",
    ]);
    assert!(!record.status.success(), "stdout: {}", stdout(&record));
    assert!(
        stderr(&record).contains("trajectory recording"),
        "stderr: {}",
        stderr(&record)
    );

    let arrow = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--arrow",
        "rollout.arrow",
    ]);
    assert!(!arrow.status.success(), "stdout: {}", stdout(&arrow));
    assert!(
        stderr(&arrow).contains("Arrow export"),
        "stderr: {}",
        stderr(&arrow)
    );
}

#[test]
#[cfg(feature = "dataset")]
fn record_writes_jsonl_dataset() {
    let path = temp_path("gymnasium-rollout", "jsonl");
    let output = gymnasium(&[
        "record",
        "rs/classic_control/cart_pole",
        path.to_str().unwrap(),
        "--steps",
        "2",
        "--seed",
        "4",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(
        stdout(&output).contains("recorded:"),
        "stdout: {}",
        stdout(&output)
    );
    let contents = std::fs::read_to_string(&path).unwrap();
    assert!(contents.contains("\"type\":\"metadata\""));
    assert!(contents.contains("\"type\":\"episode\""));
    assert!(contents.contains("gymnasium_cli_rollout"));
    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(all(feature = "envs", feature = "dataset"))]
fn record_vector_output_reports_worker_step_semantics() {
    let path = temp_path("gymnasium-vector-rollout", "jsonl");
    let output = gymnasium(&[
        "record",
        "rs/classic_control/cart_pole",
        path.to_str().unwrap(),
        "--num-envs",
        "2",
        "--steps",
        "1",
        "--seed",
        "8",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(
        stdout.contains("worker_steps=[0:transition, 1:transition]"),
        "stdout: {stdout}",
    );
    assert!(
        !stdout.contains("auto_reset="),
        "stdout still exposes raw vector autoreset mask: {stdout}",
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(feature = "arrow")]
fn rollout_writes_arrow_ipc_dataset() {
    let path = temp_path("gymnasium-rollout", "arrow");
    let output = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "2",
        "--seed",
        "4",
        "--arrow",
        path.to_str().unwrap(),
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(
        stdout(&output).contains("arrow:"),
        "stdout: {}",
        stdout(&output)
    );
    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.starts_with(b"ARROW1"));
    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(feature = "arrow")]
fn rollout_rejects_aliasing_jsonl_and_arrow_paths_before_file_io() {
    let path = temp_path("gymnasium-rollout-alias", "data");
    std::fs::write(&path, b"existing destination").unwrap();
    let output = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        "--record",
        path.to_str().unwrap(),
        "--arrow",
        path.to_str().unwrap(),
    ]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    let diagnostic = stderr(&output);
    assert!(diagnostic.contains("alias"), "stderr: {diagnostic}");
    assert!(
        diagnostic.contains("published paths: []"),
        "stderr: {diagnostic}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), b"existing destination");
    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(feature = "arrow")]
fn dataset_inspect_reports_arrow_ipc_summary() {
    let path = temp_path("gymnasium-rollout-inspect", "arrow");
    let rollout = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "2",
        "--seed",
        "4",
        "--arrow",
        path.to_str().unwrap(),
    ]);
    assert!(rollout.status.success(), "stderr: {}", stderr(&rollout));

    let inspect = gymnasium(&["dataset", "inspect", path.to_str().unwrap()]);

    assert!(inspect.status.success(), "stderr: {}", stderr(&inspect));
    let stdout = stdout(&inspect);
    assert!(stdout.contains("format: arrow_ipc"), "stdout: {stdout}");
    assert!(stdout.contains("schema: experimental"), "stdout: {stdout}");
    assert!(
        stdout.contains("env_id: rs/classic_control/cart_pole"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("batches: 1"), "stdout: {stdout}");
    assert!(stdout.contains("rows: 3"), "stdout: {stdout}");
    assert!(stdout.contains("reset_rows: 1"), "stdout: {stdout}");
    assert!(stdout.contains("transition_rows: 2"), "stdout: {stdout}");

    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(feature = "arrow")]
fn dataset_inspect_rejects_non_gymnasium_arrow_ipc_files() {
    let path = temp_path("gymnasium-invalid-arrow-inspect", "arrow");
    std::fs::write(&path, b"not an arrow file").unwrap();

    let inspect = gymnasium(&["dataset", "inspect", path.to_str().unwrap()]);

    assert!(!inspect.status.success(), "stdout: {}", stdout(&inspect));
    assert!(
        stderr(&inspect).contains("gymnasium_rs.arrow_schema"),
        "stderr: {}",
        stderr(&inspect)
    );

    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(not(feature = "arrow"))]
fn dataset_inspect_requires_arrow_feature() {
    let inspect = gymnasium(&["dataset", "inspect", "rollout.arrow"]);

    assert!(!inspect.status.success(), "stdout: {}", stdout(&inspect));
    assert!(
        stderr(&inspect).contains("requires rebuilding the CLI with the arrow feature"),
        "stderr: {}",
        stderr(&inspect)
    );
}

#[test]
#[cfg(not(all(feature = "dataset", feature = "ratatui")))]
fn watch_requires_precise_dataset_and_ratatui_features() {
    let output = gymnasium(&["watch", "artifact.jsonl"]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    let error = stderr(&output);
    assert!(error.contains("offline watch"), "stderr: {error}");
    #[cfg(not(feature = "dataset"))]
    assert!(error.contains("dataset"), "stderr: {error}");
    #[cfg(not(feature = "ratatui"))]
    assert!(error.contains("ratatui"), "stderr: {error}");
}

#[test]
#[cfg(all(feature = "dataset", feature = "ratatui"))]
fn watch_rejects_ambiguous_and_unknown_fixtures_before_terminal_setup() {
    for (fixture, expected) in [
        ("watch_ambiguous.jsonl", "ambiguous watch format at line 1"),
        ("watch_unknown.jsonl", "unknown watch format at line 1"),
    ] {
        let output = gymnasium(&["watch", fixture_path(fixture).to_str().unwrap()]);
        assert!(!output.status.success(), "stdout: {}", stdout(&output));
        let error = stderr(&output);
        assert!(error.contains(expected), "stderr: {error}");
        assert!(
            error.contains("--format trajectory|metrics|arrow"),
            "stderr: {error}"
        );
        assert!(
            !error.contains("interactive terminal viewing"),
            "format errors must precede terminal setup: {error}"
        );
    }
}

#[test]
#[cfg(all(feature = "dataset", feature = "ratatui"))]
fn watch_rejects_invalid_trajectory_scenes_before_terminal_setup() {
    for (fixture, expected_fragments) in [
        (
            "watch_unknown_env.jsonl",
            &[
                "batch 0 episode 0 reset",
                "env ID 'rs/classic_control/not_real'",
                "cannot reconstruct a supported scene",
            ][..],
        ),
        (
            "watch_non_numeric_observation.jsonl",
            &[
                "batch 0 episode 0 transition 0",
                "observation value 2 is not numeric",
            ][..],
        ),
        (
            "watch_wrong_observation_shape.jsonl",
            &["line 2", "observation shape"][..],
        ),
    ] {
        let output = gymnasium(&[
            "watch",
            fixture_path(fixture).to_str().unwrap(),
            "--format",
            "trajectory",
        ]);
        assert!(!output.status.success(), "stdout: {}", stdout(&output));
        let error = stderr(&output);
        for expected in expected_fragments {
            assert!(error.contains(expected), "stderr: {error}");
        }
        assert!(
            !error.contains("interactive terminal viewing"),
            "trajectory load errors must precede terminal setup: {error}"
        );
    }
}

#[test]
#[cfg(all(feature = "dataset", feature = "ratatui", feature = "arrow"))]
fn watch_arrow_is_summary_only_without_replay_affordances() {
    let path = temp_path("gymnasium-watch-arrow", "jsonl");
    let rollout = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "2",
        "--seed",
        "4",
        "--arrow",
        path.to_str().unwrap(),
    ]);
    assert!(rollout.status.success(), "stderr: {}", stderr(&rollout));

    let watch = gymnasium(&["watch", path.to_str().unwrap()]);

    assert!(watch.status.success(), "stderr: {}", stderr(&watch));
    let output = stdout(&watch);
    assert!(
        output.contains("watch mode: Arrow summary-only"),
        "stdout: {output}"
    );
    assert!(output.contains("format: arrow_ipc"), "stdout: {output}");
    assert!(output.contains("rows: 3"), "stdout: {output}");
    assert!(!output.contains("[.] step"), "stdout: {output}");
    assert!(!output.contains("scrub"), "stdout: {output}");

    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(all(feature = "dataset", feature = "ratatui", not(feature = "arrow")))]
fn watch_arrow_override_requires_arrow_feature_before_opening_the_path() {
    let output = gymnasium(&["watch", "missing.arrow", "--format", "arrow"]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    assert!(
        stderr(&output).contains("requires rebuilding the CLI with the arrow feature"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
#[cfg(not(all(feature = "envs", feature = "ratatui")))]
fn view_path_is_explicitly_unavailable_without_ratatui() {
    let view = gymnasium(&["view", "rs/classic_control/cart_pole"]);
    assert!(!view.status.success(), "stdout: {}", stdout(&view));
    let error = stderr(&view);
    assert!(
        error.contains("headless terminal rendering"),
        "stderr: {error}"
    );
    #[cfg(feature = "envs")]
    assert!(
        error.contains("missing ratatui feature(s)") && !error.contains("missing envs"),
        "stderr: {error}"
    );
    #[cfg(not(feature = "envs"))]
    assert!(
        error.contains("missing envs and ratatui feature(s)"),
        "stderr: {error}"
    );

    let interactive = gymnasium(&["view", "rs/classic_control/cart_pole", "--interactive"]);
    assert!(
        !interactive.status.success(),
        "stdout: {}",
        stdout(&interactive)
    );
    assert!(
        stderr(&interactive).contains("interactive terminal viewing"),
        "stderr: {}",
        stderr(&interactive)
    );
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn view_renders_headless_ratatui_grid() {
    let output = gymnasium(&[
        "view",
        "rs/classic_control/cart_pole",
        "--count",
        "4",
        "--focus",
        "1",
        "--width",
        "80",
        "--height",
        "16",
        "--seed",
        "3",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let output = stdout(&output);
    assert_eq!(
        format!("{:x}", Sha256::digest(output.as_bytes())),
        "92cbdfb931cb5f826640814c8f135edd743437497113ab18d44d2a910ab37368"
    );
    assert_eq!(output, include_str!("fixtures/view_cart_pole_4x80x16.txt"));
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn vector_view_requires_interactive_mode_before_environment_construction() {
    let output = gymnasium(&[
        "view",
        "rs/classic_control/cart_pole",
        "--vec",
        "--count",
        "4",
    ]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    assert!(
        stderr(&output).contains(
            "view --vec requires --interactive; headless vector viewing is not supported"
        ),
        "stderr: {}",
        stderr(&output)
    );
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
const ALT_ENTER: &[u8] = b"\x1b[?1049h";
#[cfg(all(feature = "envs", feature = "ratatui"))]
const ALT_LEAVE: &[u8] = b"\x1b[?1049l";
#[cfg(all(feature = "envs", feature = "ratatui"))]
const CURSOR_HIDE: &[u8] = b"\x1b[?25l";
#[cfg(all(feature = "envs", feature = "ratatui"))]
const CURSOR_SHOW: &[u8] = b"\x1b[?25h";
#[cfg(all(feature = "envs", feature = "ratatui"))]
const CAPTURE_LIMIT: usize = 8 * 1024 * 1024;
#[cfg(all(feature = "envs", feature = "ratatui"))]
const WAIT_TIMEOUT: Duration = Duration::from_secs(8);
#[cfg(all(feature = "envs", feature = "ratatui"))]
const QUIET_PERIOD: Duration = Duration::from_millis(75);
#[cfg(all(feature = "envs", feature = "ratatui"))]
const PTY_SIZE_A: PtySize = PtySize {
    rows: 30,
    cols: 160,
    pixel_width: 0,
    pixel_height: 0,
};
#[cfg(all(feature = "envs", feature = "ratatui"))]
const PTY_SIZE_B: PtySize = PtySize {
    rows: 31,
    cols: 161,
    pixel_width: 0,
    pixel_height: 0,
};

#[cfg(all(feature = "envs", feature = "ratatui"))]
#[derive(Default)]
struct CaptureState {
    bytes: Vec<u8>,
    eof: bool,
    error: Option<String>,
    overflowed: bool,
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
#[derive(Default)]
struct Capture {
    state: Mutex<CaptureState>,
    changed: Condvar,
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
impl Capture {
    fn lock(&self) -> MutexGuard<'_, CaptureState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn mark(&self) -> usize {
        self.lock().bytes.len()
    }

    fn snapshot(&self) -> Vec<u8> {
        self.lock().bytes.clone()
    }

    fn record(&self, chunk: &[u8]) {
        let mut state = self.lock();
        let remaining = CAPTURE_LIMIT.saturating_sub(state.bytes.len());
        state
            .bytes
            .extend_from_slice(&chunk[..chunk.len().min(remaining)]);
        if chunk.len() > remaining {
            state.overflowed = true;
        }
        drop(state);
        self.changed.notify_all();
    }

    fn finish_eof(&self) {
        self.lock().eof = true;
        self.changed.notify_all();
    }

    fn finish_error(&self, error: impl Into<String>) {
        self.lock().error = Some(error.into());
        self.changed.notify_all();
    }

    fn wait_from(&self, start: usize, needle: &[u8], timeout: Duration) -> Vec<u8> {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            assert!(
                start <= state.bytes.len(),
                "capture mark {start} exceeds length {}; {}",
                state.bytes.len(),
                capture_diagnostic(&state)
            );
            if contains_bytes(&state.bytes[start..], needle) {
                return state.bytes[start..].to_vec();
            }
            capture_must_continue(&state, "waiting for PTY output");
            let now = Instant::now();
            assert!(
                now < deadline,
                "timed out after {timeout:?} waiting for {}; {}",
                escape_bytes(needle),
                capture_diagnostic(&state)
            );
            let remaining = deadline.saturating_duration_since(now);
            let waited = self.changed.wait_timeout(state, remaining);
            let (next, _) = waited.unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
        }
    }

    fn wait_for_growth(&self, start: usize, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            if state.bytes.len() > start {
                return;
            }
            capture_must_continue(&state, "waiting for PTY output growth");
            let now = Instant::now();
            assert!(
                now < deadline,
                "timed out after {timeout:?} waiting for output growth from {start}; {}",
                capture_diagnostic(&state)
            );
            let waited = self
                .changed
                .wait_timeout(state, deadline.saturating_duration_since(now));
            let (next, _) = waited.unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
        }
    }

    fn wait_quiet(&self, quiet: Duration, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut quiet_deadline = Instant::now() + quiet;
        let mut state = self.lock();
        let mut observed_len = state.bytes.len();
        loop {
            capture_must_continue(&state, "waiting for PTY output to become quiet");
            let now = Instant::now();
            if now >= quiet_deadline {
                return;
            }
            assert!(
                now < deadline,
                "timed out after {timeout:?} waiting for {quiet:?} of output quiet; {}",
                capture_diagnostic(&state)
            );
            let wait_for = quiet_deadline
                .saturating_duration_since(now)
                .min(deadline.saturating_duration_since(now));
            let waited = self.changed.wait_timeout(state, wait_for);
            let (next, _) = waited.unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
            if state.bytes.len() != observed_len {
                observed_len = state.bytes.len();
                quiet_deadline = Instant::now() + quiet;
            }
        }
    }

    fn wait_for_eof(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut state = self.lock();
        loop {
            assert!(
                !state.overflowed,
                "PTY capture overflowed before EOF; {}",
                capture_diagnostic(&state)
            );
            if let Some(error) = &state.error {
                panic!(
                    "PTY reader failed before EOF: {error}; {}",
                    capture_diagnostic(&state)
                );
            }
            if state.eof {
                return;
            }
            let now = Instant::now();
            assert!(
                now < deadline,
                "timed out after {timeout:?} waiting for PTY EOF; {}",
                capture_diagnostic(&state)
            );
            let waited = self
                .changed
                .wait_timeout(state, deadline.saturating_duration_since(now));
            let (next, _) = waited.unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
        }
    }
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn capture_must_continue(state: &CaptureState, context: &str) {
    assert!(
        !state.overflowed,
        "PTY capture overflowed while {context}; {}",
        capture_diagnostic(state)
    );
    if let Some(error) = &state.error {
        panic!(
            "PTY reader failed while {context}: {error}; {}",
            capture_diagnostic(state)
        );
    }
    assert!(
        !state.eof,
        "PTY reached EOF while {context}; {}",
        capture_diagnostic(state)
    );
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn capture_diagnostic(state: &CaptureState) -> String {
    let start = state.bytes.len().saturating_sub(4096);
    format!(
        "len={} eof={} overflow={} error={:?} tail={}",
        state.bytes.len(),
        state.eof,
        state.overflowed,
        state.error,
        escape_bytes(&state.bytes[start..])
    )
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn escape_bytes(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .flat_map(char::escape_default)
        .collect()
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    needle.is_empty()
        || haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn drain_pty(mut reader: Box<dyn Read + Send>, capture: Arc<Capture>) {
    let mut chunk = [0_u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => {
                capture.finish_eof();
                return;
            }
            Ok(count) => capture.record(&chunk[..count]),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) if pty_close_is_eof(&error) => {
                capture.finish_eof();
                return;
            }
            Err(error) => {
                capture.finish_error(error.to_string());
                return;
            }
        }
    }
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn pty_close_is_eof(error: &std::io::Error) -> bool {
    if matches!(
        error.kind(),
        std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::BrokenPipe
    ) {
        return true;
    }
    #[cfg(unix)]
    {
        // Unix PTY masters conventionally report EIO after the final slave closes.
        error.raw_os_error() == Some(5)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
#[cfg(unix)]
type TermiosAssertion = Box<dyn Fn(&dyn MasterPty)>;

#[cfg(all(feature = "envs", feature = "ratatui"))]
struct PtyHarness {
    master: Option<Box<dyn MasterPty + Send>>,
    writer: Option<Box<dyn Write + Send>>,
    child: Option<Box<dyn Child + Send + Sync>>,
    capture: Arc<Capture>,
    reader: Option<JoinHandle<()>>,
    use_size_a: bool,
    #[cfg(unix)]
    assert_termios: TermiosAssertion,
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
impl PtyHarness {
    fn spawn(args: &[&str], failure_stage: Option<&str>) -> Self {
        let pair = native_pty_system()
            .openpty(PTY_SIZE_A)
            .expect("failed to create PTY");
        #[cfg(unix)]
        let initial_termios = pair
            .master
            .get_termios()
            .expect("PTY should expose termios before child spawn");
        let reader = pair
            .master
            .try_clone_reader()
            .expect("failed to clone PTY reader");

        let mut command = CommandBuilder::new(env!("CARGO_BIN_EXE_gymnasium"));
        command.args(args);
        command.env("TERM", "xterm-256color");
        command.env_remove("GYMNASIUM_TUI_TEST_FAIL_AT");
        if let Some(stage) = failure_stage {
            command.env("GYMNASIUM_TUI_TEST_FAIL_AT", stage);
        }
        let child = pair
            .slave
            .spawn_command(command)
            .expect("failed to spawn gymnasium under PTY");
        drop(pair.slave);
        let writer = pair
            .master
            .take_writer()
            .expect("failed to take PTY writer");

        let capture = Arc::new(Capture::default());
        let reader_capture = Arc::clone(&capture);
        let reader = std::thread::spawn(move || drain_pty(reader, reader_capture));
        #[cfg(unix)]
        let assert_termios: TermiosAssertion = Box::new(move |master| {
            let restored = master
                .get_termios()
                .expect("PTY should expose termios after child exit");
            assert_eq!(
                restored, initial_termios,
                "child must restore exact PTY termios state"
            );
        });

        Self {
            master: Some(pair.master),
            writer: Some(writer),
            child: Some(child),
            capture,
            reader: Some(reader),
            use_size_a: false,
            #[cfg(unix)]
            assert_termios,
        }
    }

    fn send(&mut self, input: &[u8]) {
        let writer = self.writer.as_mut().expect("PTY writer is available");
        writer.write_all(input).expect("failed to write PTY input");
        writer.flush().expect("failed to flush PTY input");
    }

    fn resize_and_capture(&mut self, needle: &[u8]) -> Vec<u8> {
        let size = if self.use_size_a {
            PTY_SIZE_A
        } else {
            PTY_SIZE_B
        };
        self.use_size_a = !self.use_size_a;
        let mark = self.capture.mark();
        let master = self.master.as_ref().expect("PTY master is available");
        master.resize(size).expect("failed to resize PTY");
        assert_eq!(
            master.get_size().expect("failed to query PTY size"),
            size,
            "PTY resize must be observable before waiting for redraw"
        );
        self.capture.wait_from(mark, needle, WAIT_TIMEOUT)
    }

    fn wait_for_child_exit(&mut self, timeout: Duration) -> PtyExitStatus {
        let deadline = Instant::now() + timeout;
        loop {
            let result = self
                .child
                .as_mut()
                .expect("PTY child is available")
                .try_wait();
            match result {
                Ok(Some(status)) => {
                    self.child.take();
                    return status;
                }
                Ok(None) => {}
                Err(error) => panic!(
                    "failed to poll PTY child: {error}; {}",
                    capture_diagnostic(&self.capture.lock())
                ),
            }
            if Instant::now() >= deadline {
                let child = self.child.as_mut().expect("PTY child is available");
                let kill_error = child.kill().err();
                let reap_result = child.wait();
                self.child.take();
                panic!(
                    "PTY child did not exit within {timeout:?}; kill={kill_error:?}; \
                     reap={reap_result:?}; {}",
                    capture_diagnostic(&self.capture.lock())
                );
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn finish(&mut self) -> PtyExitStatus {
        let status = self.wait_for_child_exit(WAIT_TIMEOUT);
        #[cfg(unix)]
        (self.assert_termios)(
            self.master
                .as_deref()
                .expect("PTY master remains open for termios comparison"),
        );
        self.writer.take();
        self.master.take();
        self.capture.wait_for_eof(WAIT_TIMEOUT);
        self.reader
            .take()
            .expect("PTY reader thread is available")
            .join()
            .expect("PTY reader thread panicked");
        status
    }
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
impl Drop for PtyHarness {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let running = child.try_wait().ok().flatten().is_none();
            if running {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
        self.child.take();
        self.writer.take();
        self.master.take();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn count_bytes(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() {
        return 0;
    }
    haystack
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn first_byte_offset(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn last_byte_offset(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .rposition(|window| window == needle)
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn assert_terminal_sequences(output: &[u8], active: bool) {
    let expected_alternate = usize::from(active);
    for (label, sequence) in [
        ("alternate enter", ALT_ENTER),
        ("alternate leave", ALT_LEAVE),
    ] {
        assert_eq!(
            count_bytes(output, sequence),
            expected_alternate,
            "{label} count mismatch; output={}",
            escape_bytes(output)
        );
    }
    if !active {
        assert_eq!(
            count_bytes(output, CURSOR_HIDE),
            0,
            "unexpected cursor hide; output={}",
            escape_bytes(output)
        );
        assert_eq!(
            count_bytes(output, CURSOR_SHOW),
            0,
            "unexpected cursor show; output={}",
            escape_bytes(output)
        );
        return;
    }

    let enter = first_byte_offset(output, ALT_ENTER).expect("alternate enter should exist");
    let first_hide = first_byte_offset(output, CURSOR_HIDE).expect("cursor hide should exist");
    let last_hide = last_byte_offset(output, CURSOR_HIDE).expect("cursor hide should exist");
    let first_show = first_byte_offset(output, CURSOR_SHOW).expect("cursor show should exist");
    let leave = last_byte_offset(output, ALT_LEAVE).expect("alternate leave should exist");
    assert!(
        enter < first_hide && last_hide < first_show && first_show < leave,
        "terminal lifecycle must enter, finish hiding, show, then leave; output={}",
        escape_bytes(output)
    );
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn parse_worker_steps(frame: &[u8], expected_count: usize) -> Vec<u64> {
    let mut steps = Vec::new();
    let mut cursor = 0;
    while let Some(offset) = frame[cursor..]
        .windows(b"step=".len())
        .position(|window| window == b"step=")
    {
        let digits_start = cursor + offset + b"step=".len();
        let digits_end = frame[digits_start..]
            .iter()
            .position(|byte| !byte.is_ascii_digit())
            .map_or(frame.len(), |length| digits_start + length);
        if digits_end > digits_start {
            let value = std::str::from_utf8(&frame[digits_start..digits_end])
                .expect("step value should be UTF-8 digits")
                .parse()
                .expect("step value should fit u64");
            steps.push(value);
        }
        cursor = digits_end.max(digits_start + 1);
    }
    assert_eq!(
        steps.len(),
        expected_count,
        "expected {expected_count} worker steps, got {steps:?}; frame={}",
        escape_bytes(frame)
    );
    steps
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn interactive_scalar_view_supports_pause_single_step_resize_and_tile_lifecycle_under_pty() {
    let mut harness = PtyHarness::spawn(
        &[
            "view",
            "rs/classic_control/mountain_car",
            "--interactive",
            "--count",
            "2",
            "--seed",
            "41",
        ],
        None,
    );
    let capture = Arc::clone(&harness.capture);
    capture.wait_from(0, ALT_ENTER, WAIT_TIMEOUT);
    capture.wait_from(0, b"running mode=scalar tiles=2 speed=1.00x", WAIT_TIMEOUT);

    let pause_mark = capture.mark();
    harness.send(b" ");
    capture.wait_for_growth(pause_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let baseline_frame = harness.resize_and_capture(b"paused mode=scalar tiles=2 speed=1.00x");
    let baseline_steps = parse_worker_steps(&baseline_frame, 2);

    let step_mark = capture.mark();
    harness.send(b".");
    capture.wait_for_growth(step_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let stepped_frame = harness.resize_and_capture(b"paused mode=scalar tiles=2 speed=1.00x");
    let stepped = parse_worker_steps(&stepped_frame, 2);
    assert_eq!(
        stepped,
        baseline_steps
            .iter()
            .map(|step| step + 1)
            .collect::<Vec<_>>()
    );

    let add_mark = capture.mark();
    harness.send(b"+");
    capture.wait_for_growth(add_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let added = harness.resize_and_capture(b"paused mode=scalar tiles=3 speed=1.00x");
    assert!(
        contains_bytes(&added, b"paused mode=scalar tiles=3 speed=1.00x"),
        "missing scalar add footer: {}",
        escape_bytes(&added)
    );

    let remove_mark = capture.mark();
    harness.send(b"-");
    capture.wait_for_growth(remove_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let removed = harness.resize_and_capture(b"paused mode=scalar tiles=2 speed=1.00x");
    assert_eq!(parse_worker_steps(&removed, 2), stepped);

    harness.send(b"q");
    let status = harness.finish();
    let output = capture.snapshot();
    assert!(status.success(), "scalar PTY child status: {status}");
    assert_terminal_sequences(&output, true);
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn interactive_vector_view_keeps_fixed_width_diagnostic_under_pty() {
    let mut harness = PtyHarness::spawn(
        &[
            "view",
            "rs/classic_control/mountain_car",
            "--interactive",
            "--vec",
            "--count",
            "2",
            "--seed",
            "43",
        ],
        None,
    );
    let capture = Arc::clone(&harness.capture);
    capture.wait_from(0, ALT_ENTER, WAIT_TIMEOUT);
    capture.wait_from(0, b"running mode=vector tiles=2 speed=1.00x", WAIT_TIMEOUT);

    let pause_mark = capture.mark();
    harness.send(b" ");
    capture.wait_for_growth(pause_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let paused = harness.resize_and_capture(b"paused mode=vector tiles=2 speed=1.00x");
    assert!(
        !contains_bytes(&paused, b"diagnostic="),
        "vector diagnostic should start clear: {}",
        escape_bytes(&paused)
    );
    const DIAGNOSTIC: &[u8] =
        b"diagnostic=vector width fixed at 2; restart with --count to change it";
    let add_mark = capture.mark();
    harness.send(b"+");
    capture.wait_for_growth(add_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let added = harness.resize_and_capture(DIAGNOSTIC);
    assert!(
        contains_bytes(&added, b"paused mode=vector tiles=2 speed=1.00x"),
        "vector width changed after add: {}",
        escape_bytes(&added)
    );

    let remove_mark = capture.mark();
    harness.send(b"-");
    capture.wait_for_growth(remove_mark, WAIT_TIMEOUT);
    capture.wait_quiet(QUIET_PERIOD, WAIT_TIMEOUT);
    let frame = harness.resize_and_capture(DIAGNOSTIC);
    assert!(
        contains_bytes(&frame, b"paused mode=vector tiles=2 speed=1.00x"),
        "vector width changed unexpectedly: {}",
        escape_bytes(&frame)
    );

    harness.send(b"q");
    let status = harness.finish();
    let output = capture.snapshot();
    assert!(status.success(), "vector PTY child status: {status}");
    assert_terminal_sequences(&output, true);
}

#[test]
#[cfg(all(debug_assertions, feature = "envs", feature = "ratatui"))]
fn interactive_view_failure_and_panic_stages_restore_terminal_under_pty() {
    struct Case {
        stage: &'static str,
        terminal_active: bool,
        expect_footer: bool,
        expect_panic: bool,
    }
    let cases = [
        Case {
            stage: "after_raw",
            terminal_active: false,
            expect_footer: false,
            expect_panic: false,
        },
        Case {
            stage: "after_alternate",
            terminal_active: true,
            expect_footer: false,
            expect_panic: false,
        },
        Case {
            stage: "after_terminal",
            terminal_active: true,
            expect_footer: false,
            expect_panic: false,
        },
        Case {
            stage: "after_first_draw",
            terminal_active: true,
            expect_footer: true,
            expect_panic: false,
        },
        Case {
            stage: "panic_after_first_draw",
            terminal_active: true,
            expect_footer: true,
            expect_panic: true,
        },
    ];

    for case in cases {
        let mut harness = PtyHarness::spawn(
            &[
                "view",
                "rs/classic_control/mountain_car",
                "--interactive",
                "--count",
                "2",
                "--seed",
                "47",
            ],
            Some(case.stage),
        );
        let capture = Arc::clone(&harness.capture);
        let status = harness.finish();
        let output = capture.snapshot();

        assert!(
            !status.success(),
            "injected stage {} unexpectedly succeeded",
            case.stage
        );
        let expected = if case.expect_panic {
            format!("injected terminal panic at {}", case.stage)
        } else {
            format!("injected terminal failure at {}", case.stage)
        };
        assert!(
            contains_bytes(&output, expected.as_bytes()),
            "missing injected-stage error {expected:?}: {}",
            escape_bytes(&output)
        );
        assert_eq!(
            contains_bytes(&output, b"running mode=scalar tiles=2 speed=1.00x"),
            case.expect_footer,
            "unexpected footer state for stage {}: {}",
            case.stage,
            escape_bytes(&output)
        );
        assert_terminal_sequences(&output, case.terminal_active);
    }
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn unsupported_continuous_view_fails_before_terminal_setup_under_pty() {
    let mut harness = PtyHarness::spawn(
        &["view", "rs/classic_control/pendulum", "--interactive"],
        None,
    );
    let capture = Arc::clone(&harness.capture);
    let status = harness.finish();
    let output = capture.snapshot();

    assert!(!status.success(), "unsupported PTY child status: {status}");
    assert!(
        contains_bytes(&output, b"rs/classic_control/pendulum"),
        "unsupported ID missing from diagnostic: {}",
        escape_bytes(&output)
    );
    assert_terminal_sequences(&output, false);
}

#[cfg(any(feature = "dataset", feature = "arrow"))]
fn temp_path(prefix: &str, extension: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "{prefix}-{}-{nanos}.{extension}",
        std::process::id()
    ))
}

#[cfg(all(feature = "dataset", feature = "ratatui"))]
fn fixture_path(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

#[cfg(feature = "python")]
fn python_gymnasium_available() -> bool {
    Command::new("python3")
        .arg("-c")
        .arg("import gymnasium")
        .status()
        .is_ok_and(|status| status.success())
}

#[cfg(feature = "python")]
fn unique_python_module_name(prefix: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("{prefix}_{}_{}", std::process::id(), nanos)
}

#[cfg(feature = "python")]
fn write_python_module(module_name: &str, source: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(module_name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(format!("{module_name}.py")), source).unwrap();
    dir
}
