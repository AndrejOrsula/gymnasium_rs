use std::process::{Command, Output};

fn gymnasium(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gymnasium"))
        .args(args)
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
#[cfg(feature = "envs")]
fn python_ids_have_explicit_unsupported_diagnostic() {
    let output = gymnasium(&["rollout", "CartPole-v1", "--steps", "1"]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    assert!(
        stderr(&output).contains("Python/Gymnasium environment IDs like 'CartPole-v1'"),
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
