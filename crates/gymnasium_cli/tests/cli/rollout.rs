//! Rollout command semantics: alias routing, render-mode validation, and Arrow publication.

#[cfg(feature = "arrow")]
use crate::temp_path;
#[cfg(any(feature = "envs", feature = "arrow"))]
use crate::{gymnasium, stderr, stdout};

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
        "holographic",
    ]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    // Failing before construction means no rollout output was produced.
    assert!(output.stdout.is_empty(), "stdout: {}", stdout(&output));
    let diagnostic = stderr(&output);
    assert!(
        diagnostic.contains("does not support render mode 'holographic'"),
        "stderr: {diagnostic}"
    );
    assert!(
        diagnostic.contains("no environment was constructed"),
        "stderr: {diagnostic}"
    );
}

#[test]
#[cfg(feature = "envs")]
fn rollout_accepts_rgb_render_mode() {
    let output = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        "--render-mode",
        "rgb_array",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(
        stdout(&output).contains("step=1"),
        "stdout: {}",
        stdout(&output)
    );
}

#[test]
#[cfg(feature = "envs")]
fn rollout_rejects_chunking_without_recording_output() {
    assert_recording_option_requires_output("--chunk-episodes");
}

#[test]
#[cfg(feature = "envs")]
fn rollout_rejects_transition_bound_without_recording_output() {
    assert_recording_option_requires_output("--max-active-episode-transitions");
}

#[test]
#[cfg(feature = "envs")]
fn rollout_rejects_byte_bound_without_recording_output() {
    assert_recording_option_requires_output("--max-active-episode-bytes");
}

#[cfg(feature = "envs")]
fn assert_recording_option_requires_output(option: &'static str) {
    let output = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        option,
        "1",
    ]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    assert!(output.stdout.is_empty(), "stdout: {}", stdout(&output));
    assert!(
        stderr(&output).contains("rollout recording options require --record or --arrow"),
        "stderr: {}",
        stderr(&output)
    );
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
        path.to_str().expect("temporary dataset path must be UTF-8"),
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(
        stdout(&output).contains("arrow:"),
        "stdout: {}",
        stdout(&output)
    );
    let bytes = std::fs::read(&path).expect("failed to read recorded dataset");
    assert!(bytes.starts_with(b"ARROW1"));
    std::fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(feature = "arrow")]
fn rollout_writes_both_recording_outputs_with_default_bounds() {
    let jsonl_path = temp_path("gymnasium-rollout-both", "jsonl");
    let arrow_path = temp_path("gymnasium-rollout-both", "arrow");
    let output = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        "--record",
        jsonl_path
            .to_str()
            .expect("temporary dataset path must be UTF-8"),
        "--arrow",
        arrow_path
            .to_str()
            .expect("temporary dataset path must be UTF-8"),
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("recorded:"), "stdout: {stdout}");
    assert!(stdout.contains("arrow:"), "stdout: {stdout}");
    assert!(jsonl_path.exists());
    assert!(arrow_path.exists());
    assert!(
        std::fs::read_to_string(&jsonl_path)
            .expect("failed to read recorded dataset")
            .contains("\"type\":\"metadata\"")
    );
    assert!(
        std::fs::read(&arrow_path)
            .expect("failed to read recorded dataset")
            .starts_with(b"ARROW1")
    );
    std::fs::remove_file(jsonl_path).expect("failed to remove temporary dataset");
    std::fs::remove_file(arrow_path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(feature = "arrow")]
fn rollout_rejects_aliasing_jsonl_and_arrow_paths_before_file_io() {
    let path = temp_path("gymnasium-rollout-alias", "data");
    std::fs::write(&path, b"existing destination").expect("failed to write dataset fixture");
    let output = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        "--record",
        path.to_str().expect("temporary dataset path must be UTF-8"),
        "--arrow",
        path.to_str().expect("temporary dataset path must be UTF-8"),
    ]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    let diagnostic = stderr(&output);
    assert!(diagnostic.contains("alias"), "stderr: {diagnostic}");
    assert!(
        diagnostic.contains("published paths: []"),
        "stderr: {diagnostic}"
    );
    assert_eq!(
        std::fs::read(&path).expect("failed to read recorded dataset"),
        b"existing destination"
    );
    std::fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(all(feature = "arrow", unix))]
fn rollout_rejects_normalized_aliasing_paths_before_file_io() {
    let path = temp_path("gymnasium-rollout-normalized-alias", "data");
    std::fs::write(&path, b"existing destination").expect("failed to write dataset fixture");
    let alternate = path
        .parent()
        .expect("temporary destination must have a parent directory")
        .join(".")
        .join(
            path.file_name()
                .expect("temporary destination must have a file name"),
        );
    let output = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        "--record",
        path.to_str().expect("temporary dataset path must be UTF-8"),
        "--arrow",
        alternate
            .to_str()
            .expect("temporary dataset path must be UTF-8"),
    ]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    let diagnostic = stderr(&output);
    assert!(diagnostic.contains("alias"), "stderr: {diagnostic}");
    assert!(
        diagnostic.contains("published paths: []"),
        "stderr: {diagnostic}"
    );
    assert_eq!(
        std::fs::read(&path).expect("failed to read recorded dataset"),
        b"existing destination"
    );
    std::fs::remove_file(path).expect("failed to remove temporary dataset");
}
