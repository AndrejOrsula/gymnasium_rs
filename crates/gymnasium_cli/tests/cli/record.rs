//! Record command output: JSONL datasets, vector worker-step semantics, and the dataset-feature gate.

#[cfg(feature = "dataset")]
use crate::temp_path;
use crate::{gymnasium, stderr, stdout};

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
