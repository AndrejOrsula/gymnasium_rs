//! Dataset inspect command: Arrow IPC summaries, foreign-file rejection, and the arrow-feature gate.

#[cfg(feature = "arrow")]
use crate::temp_path;
use crate::{gymnasium, stderr, stdout};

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
