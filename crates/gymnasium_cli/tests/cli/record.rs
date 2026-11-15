//! Record command output: JSONL datasets, vector worker-step semantics, and the dataset-feature gate.

#[cfg(feature = "dataset")]
use crate::temp_path;
use crate::{gymnasium, stderr, stdout};
#[cfg(feature = "dataset")]
use std::fs;
#[cfg(all(unix, feature = "envs"))]
use std::process::Output;

#[test]
#[cfg(not(feature = "dataset"))]
fn recording_paths_require_dataset_feature() {
    let record = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--record",
        "rollout-\u{1b}.jsonl",
    ]);
    assert!(!record.status.success(), "stdout: {}", stdout(&record));
    assert!(
        stderr(&record)
            .lines()
            .flat_map(str::chars)
            .all(|character| !character.is_control()),
        "stderr contains a terminal control: {:?}",
        stderr(&record)
    );
    assert!(
        stderr(&record).contains("trajectory recording"),
        "stderr: {}",
        stderr(&record)
    );

    let arrow = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--arrow",
        "rollout-\u{85}.arrow",
    ]);
    assert!(!arrow.status.success(), "stdout: {}", stdout(&arrow));
    assert!(
        stderr(&arrow)
            .lines()
            .flat_map(str::chars)
            .all(|character| !character.is_control()),
        "stderr contains a terminal control: {:?}",
        stderr(&arrow)
    );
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
        "--option",
        "action=discrete",
        path.to_str().expect("temporary dataset path must be UTF-8"),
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
    #[cfg(feature = "envs")]
    {
        let stdout = stdout(&output);
        assert!(stdout.contains("reset: shape=[4]"), "stdout: {stdout}");
        assert!(stdout.contains("step=1 reward="), "stdout: {stdout}");
        assert!(stdout.contains("observation=shape=[4]"), "stdout: {stdout}");
    }
    let contents = fs::read_to_string(&path).expect("failed to read recorded dataset");
    assert!(contents.contains("\"type\":\"metadata\""), "{contents}");
    assert!(contents.contains("\"type\":\"episode\""), "{contents}");
    assert!(contents.contains("gymnasium_cli_rollout"), "{contents}");
    fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(all(feature = "dataset", feature = "envs"))]
fn record_accepts_rgb_array_without_changing_jsonl_or_text_output() {
    let path = temp_path("gymnasium-record-rgb", "jsonl");
    let output = gymnasium(&[
        "record",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        path.to_str().expect("temporary dataset path must be UTF-8"),
        "--steps",
        "1",
        "--render-mode",
        "rgb_array",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("reset: shape=[4]"), "stdout: {text}");
    assert!(text.contains("step=1 reward="), "stdout: {text}");
    assert!(text.contains("recorded:"), "stdout: {text}");
    let contents = fs::read_to_string(&path).expect("failed to read recorded dataset");
    assert!(contents.contains("\"type\":\"metadata\""), "{contents}");
    assert!(contents.contains("\"type\":\"episode\""), "{contents}");
    assert!(contents.contains("gymnasium_cli_rollout"), "{contents}");
    fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(all(feature = "dataset", unix))]
fn record_output_escapes_path_controls() {
    let path = temp_path("gymnasium-record-\u{1b}\n", "jsonl");
    let output = gymnasium(&[
        "record",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        path.to_str().expect("temporary dataset path must be UTF-8"),
        "--steps",
        "0",
        "--seed",
        "4",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("recorded: ") && stdout.contains(r"\u{1b}"));
    assert!(
        stdout
            .lines()
            .flat_map(str::chars)
            .all(|character| !character.is_control()),
        "stdout contains a terminal control: {stdout:?}"
    );
    fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(all(feature = "envs", feature = "dataset"))]
fn record_vector_output_reports_worker_step_semantics() {
    let path = temp_path("gymnasium-vector-rollout", "jsonl");
    let output = gymnasium(&[
        "record",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        path.to_str().expect("temporary dataset path must be UTF-8"),
        "--num-envs",
        "2",
        "--steps",
        "1",
        "--seed",
        "8",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("num_envs: 2"), "stdout: {stdout}");
    assert!(
        stdout.contains("auto_reset_mode: next_step"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("reset: shape=[2, 4]"), "stdout: {stdout}");
    assert!(stdout.contains("rewards=["), "stdout: {stdout}");
    assert!(stdout.contains("terminations=["), "stdout: {stdout}");
    assert!(
        stdout.contains("observations=shape=[2, 4]"),
        "stdout: {stdout}"
    );
    assert!(
        stdout.contains("worker_steps=[0:transition, 1:transition]"),
        "stdout: {stdout}",
    );
    assert!(
        !stdout.contains("auto_reset="),
        "stdout still exposes raw vector autoreset mask: {stdout}",
    );
    fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(all(feature = "envs", feature = "dataset"))]
fn record_uses_bounded_streaming_and_does_not_publish_on_active_limit() {
    let path = temp_path("gymnasium-bounded-rollout", "jsonl");
    let output = gymnasium(&[
        "record",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        path.to_str().expect("temporary dataset path must be UTF-8"),
        "--steps",
        "2",
        "--seed",
        "4",
        "--max-active-episode-transitions",
        "1",
    ]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    let stderr = stderr(&output);
    assert!(stderr.contains("Active episode"), "stderr: {stderr}");
    assert!(stderr.contains("worker index None"), "stderr: {stderr}");
    assert!(
        stderr.contains("writer finalization was not attempted"),
        "stderr: {stderr}"
    );
    assert!(
        !stdout(&output).contains("recorded:"),
        "stdout: {}",
        stdout(&output)
    );
    assert!(
        !path.exists(),
        "failed bounded recording must not publish {}",
        path.display()
    );
}

#[test]
#[cfg(all(feature = "envs", feature = "dataset"))]
fn record_undeclared_render_mode_fails_before_writer_or_stdout() {
    let path = temp_path("gymnasium-invalid-render", "jsonl");
    let output = gymnasium(&[
        "record",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        path.to_str().expect("temporary dataset path must be UTF-8"),
        "--steps",
        "1",
        "--render-mode",
        "holographic",
    ]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    assert!(stdout(&output).is_empty(), "stdout: {}", stdout(&output));
    assert!(
        stderr(&output).contains("does not support render mode"),
        "stderr: {}",
        stderr(&output)
    );
    assert!(
        !path.exists(),
        "invalid render mode opened {:?}",
        path.path()
    );
}

#[test]
#[cfg(all(feature = "envs", feature = "dataset"))]
fn every_catalog_environment_records_scalar_and_vector_rollouts() {
    // The catalog's own list is the source of truth, so a row added later is covered without
    // touching this test. Both action families must record: the continuous rows were the last
    // place a capability said "discrete-only".
    let listing = gymnasium(&["list"]);
    assert!(listing.status.success(), "stderr: {}", stderr(&listing));
    let ids = stdout(&listing)
        .lines()
        .map(str::trim)
        // A row marked resident-only would ship no host implementation and so not record here;
        // the catalog closure test covers that disposition.
        .filter(|line| line.starts_with("rs/") && !line.contains("[resident-only]"))
        .map(|line| {
            line.split_whitespace()
                .next()
                .expect("a listed row starts with its id")
                .to_string()
        })
        .collect::<Vec<_>>();
    assert!(
        !ids.is_empty(),
        "catalog listing was empty: {}",
        stdout(&listing)
    );

    for id in ids {
        let slug = id.replace('/', "-");

        let scalar_path = temp_path(&format!("gymnasium-record-scalar-{slug}"), "jsonl");
        let scalar = gymnasium(&[
            "record",
            &id,
            scalar_path
                .to_str()
                .expect("temporary dataset path must be UTF-8"),
            "--steps",
            "3",
        ]);
        assert!(
            scalar.status.success(),
            "scalar recording failed for {id}: {}",
            stderr(&scalar)
        );
        assert!(
            scalar_path.exists(),
            "scalar recording wrote nothing for {id}"
        );
        let scalar_contents =
            fs::read_to_string(&scalar_path).expect("failed to read recorded dataset");
        assert!(
            !scalar_contents.trim().is_empty(),
            "scalar recording is empty for {id}"
        );
        let _ = fs::remove_file(&scalar_path);

        let vector_path = temp_path(&format!("gymnasium-record-vector-{slug}"), "jsonl");
        let vector = gymnasium(&[
            "record",
            &id,
            vector_path
                .to_str()
                .expect("temporary dataset path must be UTF-8"),
            "--steps",
            "3",
            "--num-envs",
            "2",
        ]);
        assert!(
            vector.status.success(),
            "vector recording failed for {id}: {}",
            stderr(&vector)
        );
        assert!(
            vector_path.exists(),
            "vector recording wrote nothing for {id}"
        );
        let _ = fs::remove_file(&vector_path);
    }
}

/// Runs the CLI with its stdout already closed by the reader, as `gymnasium ... | head -0`
/// leaves it.
#[cfg(all(unix, feature = "envs"))]
fn gymnasium_into_closed_pipe(args: &[&str]) -> Output {
    use std::io;

    let (reader, writer) = io::pipe().expect("pipe");
    drop(reader);
    crate::gymnasium_command()
        .args(args)
        .stdout(writer)
        .output()
        .expect("failed to run gymnasium CLI")
}

#[test]
#[cfg(all(unix, feature = "envs"))]
fn a_closed_stdout_reader_is_not_a_failure() {
    let listed = gymnasium_into_closed_pipe(&["list"]);
    assert!(listed.status.success(), "stderr: {}", stderr(&listed));
    assert!(
        !stderr(&listed).contains("panicked"),
        "stderr: {}",
        stderr(&listed)
    );
}

#[test]
#[cfg(all(unix, feature = "envs", feature = "dataset"))]
fn record_publishes_its_dataset_when_the_stdout_reader_is_gone() {
    let path = temp_path("gymnasium-closed-stdout", "jsonl");
    let output = gymnasium_into_closed_pipe(&[
        "record",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        path.to_str().expect("temporary dataset path must be UTF-8"),
        "--steps",
        "2",
        "--seed",
        "4",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let contents = fs::read_to_string(&path).expect("failed to read recorded dataset");
    assert!(contents.contains("\"type\":\"episode\""), "{contents}");
    fs::remove_file(&path).expect("failed to remove temporary dataset");
}
