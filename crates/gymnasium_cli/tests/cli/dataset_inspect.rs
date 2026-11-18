//! Dataset inspect command: Arrow IPC summaries, foreign-file rejection, and the arrow-feature gate.

#[cfg(feature = "arrow")]
use gymnasium::{DatasetMetadata, TrajectoryBatch};
#[cfg(feature = "arrow")]
use std::fs;

#[test]
#[cfg(feature = "arrow")]
fn dataset_inspect_reports_arrow_ipc_summary() {
    let path = crate::temp_path("gymnasium-rollout-inspect", "arrow");
    let rollout = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "2",
        "--seed",
        "4",
        "--arrow",
        path.to_str()
            .expect("generated temporary path must be UTF-8"),
    ]);
    assert!(
        rollout.status.success(),
        "stderr: {}",
        crate::stderr(&rollout)
    );

    let inspect = crate::gymnasium(&[
        "dataset",
        "inspect",
        path.to_str()
            .expect("generated temporary path must be UTF-8"),
    ]);

    assert!(
        inspect.status.success(),
        "stderr: {}",
        crate::stderr(&inspect)
    );
    let stdout = crate::stdout(&inspect);
    assert!(stdout.contains("format: arrow_ipc"), "stdout: {stdout}");
    assert!(stdout.contains("schema: experimental"), "stdout: {stdout}");
    assert!(
        // A recording names the implementation the row's default resolves to.
        stdout.contains("env_id: rs/classic_control/cart_pole"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("batches: 1"), "stdout: {stdout}");
    assert!(stdout.contains("rows: 3"), "stdout: {stdout}");
    assert!(stdout.contains("reset_rows: 1"), "stdout: {stdout}");
    assert!(stdout.contains("transition_rows: 2"), "stdout: {stdout}");

    fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(feature = "arrow")]
fn dataset_inspect_escapes_untrusted_path_and_metadata_but_json_stays_original() {
    let path = crate::temp_path("gymnasium-inspect-controls", "arrow");
    let metadata =
        DatasetMetadata::new("dataset\nname", "rs/test\u{85}").with_tag("info\u{7f}", "value\r\t");
    let batch = TrajectoryBatch::<f32, usize, f32>::new(metadata.clone(), Vec::new());
    batch
        .write_arrow_ipc(&path)
        .expect("failed to write Arrow IPC fixture");

    let encoded = serde_json::to_string(&metadata).expect("failed to serialize dataset metadata");
    let decoded: DatasetMetadata =
        serde_json::from_str(&encoded).expect("failed to deserialize dataset metadata");
    assert_eq!(
        decoded, metadata,
        "structured metadata must retain controls"
    );

    let inspect = crate::gymnasium(&[
        "dataset",
        "inspect",
        path.to_str()
            .expect("generated temporary path must be UTF-8"),
    ]);

    assert!(
        inspect.status.success(),
        "stderr: {}",
        crate::stderr(&inspect)
    );
    let inspect_stdout = crate::stdout(&inspect);
    assert!(
        inspect_stdout.contains(r"dataset_name: dataset\nname"),
        "metadata newline must be visible: {inspect_stdout}"
    );
    assert!(
        inspect_stdout.contains(r"env_id: rs/test\u{85}"),
        "metadata C1 must be visible: {inspect_stdout}"
    );
    assert!(
        inspect_stdout
            .lines()
            .flat_map(str::chars)
            .all(|character| !character.is_control()),
        "human metadata output must contain no terminal controls: {inspect_stdout:?}"
    );

    let traced = crate::gymnasium_command()
        .args([
            "dataset",
            "inspect",
            path.to_str()
                .expect("generated temporary path must be UTF-8"),
        ])
        .env("RUST_LOG", "gymnasium=debug")
        .output()
        .expect("failed to inspect hostile metadata with tracing enabled");
    assert!(
        traced.status.success(),
        "stderr: {}",
        crate::stderr(&traced)
    );
    assert_eq!(traced.stdout, inspect.stdout);
    let telemetry = crate::stderr(&traced);
    assert!(
        !telemetry.contains("env_id="),
        "arbitrary dataset IDs must stay out of telemetry fields: {telemetry:?}"
    );
    assert!(
        telemetry
            .lines()
            .flat_map(str::chars)
            .all(|character| !character.is_control()),
        "human telemetry must contain no terminal controls: {telemetry:?}"
    );

    let hostile_path = crate::temp_path("gymnasium-inspect-\u{1b}", "arrow");
    let missing = crate::gymnasium(&[
        "dataset",
        "inspect",
        hostile_path
            .to_str()
            .expect("generated temporary path must be UTF-8"),
    ]);
    assert!(
        !missing.status.success(),
        "stdout: {}",
        crate::stdout(&missing)
    );
    let stderr = crate::stderr(&missing);
    assert!(
        stderr.contains(r"\u{1b}"),
        "path ESC must be visible: {stderr}"
    );
    assert!(
        stderr
            .lines()
            .flat_map(str::chars)
            .all(|character| !character.is_control()),
        "human path error must contain no terminal controls: {stderr:?}"
    );

    fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(feature = "arrow")]
fn dataset_inspect_rejects_non_gymnasium_arrow_ipc_files() {
    let path = crate::temp_path("gymnasium-invalid-arrow-inspect", "arrow");
    fs::write(&path, b"not an arrow file").expect("failed to write dataset fixture");

    let inspect = crate::gymnasium(&[
        "dataset",
        "inspect",
        path.to_str()
            .expect("generated temporary path must be UTF-8"),
    ]);

    assert!(
        !inspect.status.success(),
        "stdout: {}",
        crate::stdout(&inspect)
    );
    assert!(
        crate::stderr(&inspect).contains("gymnasium_rs.arrow_schema"),
        "stderr: {}",
        crate::stderr(&inspect)
    );

    fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(not(feature = "arrow"))]
fn dataset_inspect_requires_arrow_feature() {
    let inspect = crate::gymnasium(&["dataset", "inspect", "rollout.arrow"]);

    assert!(
        !inspect.status.success(),
        "stdout: {}",
        crate::stdout(&inspect)
    );
    assert!(
        crate::stderr(&inspect).contains("requires rebuilding the CLI with the arrow feature"),
        "stderr: {}",
        crate::stderr(&inspect)
    );
}
