use std::process::{Command, Output};
#[cfg(all(feature = "envs", feature = "ratatui"))]
use std::time::{Duration, Instant};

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

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn help_lists_smoke_commands() {
    let output = gymnasium(&["--help"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("check"), "stdout: {stdout}");
    assert!(stdout.contains("rollout"), "stdout: {stdout}");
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
#[cfg(not(all(feature = "envs", feature = "ratatui")))]
fn view_path_is_explicitly_unavailable_without_ratatui() {
    let view = gymnasium(&["view", "rs/classic_control/cart_pole"]);
    assert!(!view.status.success(), "stdout: {}", stdout(&view));
    assert!(
        stderr(&view).contains("interactive terminal viewing"),
        "stderr: {}",
        stderr(&view)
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
    let stdout = stdout(&output);
    assert!(stdout.contains("rs/classic_control/cart_pole #0"));
    assert!(stdout.contains("CartPole x="));
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn interactive_view_exits_after_quit_key_under_pty() {
    use portable_pty::{native_pty_system, CommandBuilder, PtySize};
    use std::io::Write;

    let pty_system = native_pty_system();
    let pair = pty_system
        .openpty(PtySize {
            rows: 16,
            cols: 80,
            pixel_width: 0,
            pixel_height: 0,
        })
        .expect("failed to create PTY");
    let mut command = CommandBuilder::new(env!("CARGO_BIN_EXE_gymnasium"));
    command.args([
        "view",
        "rs/classic_control/cart_pole",
        "--interactive",
        "--count",
        "2",
        "--seed",
        "3",
    ]);
    let mut child = pair
        .slave
        .spawn_command(command)
        .expect("failed to spawn gymnasium under PTY");

    let mut writer = pair
        .master
        .take_writer()
        .expect("failed to open PTY writer");
    writer.write_all(b"q").expect("failed to send quit key");
    writer.flush().expect("failed to flush quit key");

    let status = wait_for_child_exit(&mut child, Duration::from_secs(5));
    assert!(status.success(), "interactive view exit status: {status}");
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn wait_for_child_exit(
    child: &mut Box<dyn portable_pty::Child + Send + Sync>,
    timeout: Duration,
) -> portable_pty::ExitStatus {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(status) = child.try_wait().expect("failed to poll child process") {
            return status;
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    child
        .kill()
        .expect("failed to kill timed-out interactive view");
    panic!("interactive view did not exit within {timeout:?}");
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
