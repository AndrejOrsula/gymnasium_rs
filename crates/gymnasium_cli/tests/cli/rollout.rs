//! Rollout command semantics: alias routing, render-mode validation, and Arrow publication.

#[cfg(feature = "arrow")]
use std::fs;

#[test]
#[cfg(feature = "envs")]
fn rollout_runs_against_native_alias() {
    let output = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/mountaincar",
        "--steps",
        "2",
        "--seed",
        "2",
    ]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let stdout = crate::stdout(&output);
    assert!(stdout.contains("env_id: rs/classic_control/mountain_car"));
    assert!(stdout.contains("reset: shape=[2]"));
    assert!(stdout.contains("step=1"));
}

#[test]
#[cfg(feature = "envs")]
fn rollout_rejects_undeclared_render_modes_before_construction() {
    let output = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        "--render-mode",
        "holographic",
    ]);

    assert!(
        !output.status.success(),
        "stdout: {}",
        crate::stdout(&output)
    );
    // Failing before construction means no rollout output was produced.
    assert!(
        output.stdout.is_empty(),
        "stdout: {}",
        crate::stdout(&output)
    );
    let diagnostic = crate::stderr(&output);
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
    let output = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        "--render-mode",
        "rgb_array",
    ]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    assert!(
        crate::stdout(&output).contains("step=1"),
        "stdout: {}",
        crate::stdout(&output)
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
    let output = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        option,
        "1",
    ]);

    assert!(
        !output.status.success(),
        "stdout: {}",
        crate::stdout(&output)
    );
    assert!(
        output.stdout.is_empty(),
        "stdout: {}",
        crate::stdout(&output)
    );
    assert!(
        crate::stderr(&output).contains("rollout recording options require --record or --arrow"),
        "stderr: {}",
        crate::stderr(&output)
    );
}

#[test]
#[cfg(feature = "arrow")]
fn rollout_writes_arrow_ipc_dataset() {
    let path = crate::temp_path("gymnasium-rollout", "arrow");
    let output = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "2",
        "--seed",
        "4",
        "--arrow",
        path.to_str().expect("temporary dataset path must be UTF-8"),
    ]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    assert!(
        crate::stdout(&output).contains("arrow:"),
        "stdout: {}",
        crate::stdout(&output)
    );
    let bytes = fs::read(&path).expect("failed to read recorded dataset");
    assert!(bytes.starts_with(b"ARROW1"));
    fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(feature = "arrow")]
fn rollout_writes_both_recording_outputs_with_default_bounds() {
    let jsonl_path = crate::temp_path("gymnasium-rollout-both", "jsonl");
    let arrow_path = crate::temp_path("gymnasium-rollout-both", "arrow");
    let output = crate::gymnasium(&[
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

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let stdout = crate::stdout(&output);
    assert!(stdout.contains("recorded:"), "stdout: {stdout}");
    assert!(stdout.contains("arrow:"), "stdout: {stdout}");
    assert!(jsonl_path.exists());
    assert!(arrow_path.exists());
    assert!(
        fs::read_to_string(&jsonl_path)
            .expect("failed to read recorded dataset")
            .contains("\"type\":\"metadata\"")
    );
    assert!(
        fs::read(&arrow_path)
            .expect("failed to read recorded dataset")
            .starts_with(b"ARROW1")
    );
    fs::remove_file(jsonl_path).expect("failed to remove temporary dataset");
    fs::remove_file(arrow_path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(feature = "arrow")]
fn rollout_rejects_aliasing_jsonl_and_arrow_paths_before_file_io() {
    let path = crate::temp_path("gymnasium-rollout-alias", "data");
    fs::write(&path, b"existing destination").expect("failed to write dataset fixture");
    let output = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "1",
        "--record",
        path.to_str().expect("temporary dataset path must be UTF-8"),
        "--arrow",
        path.to_str().expect("temporary dataset path must be UTF-8"),
    ]);

    assert!(
        !output.status.success(),
        "stdout: {}",
        crate::stdout(&output)
    );
    let diagnostic = crate::stderr(&output);
    assert!(diagnostic.contains("alias"), "stderr: {diagnostic}");
    assert!(
        diagnostic.contains("published paths: []"),
        "stderr: {diagnostic}"
    );
    assert_eq!(
        fs::read(&path).expect("failed to read recorded dataset"),
        b"existing destination"
    );
    fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(all(feature = "arrow", unix))]
fn rollout_rejects_normalized_aliasing_paths_before_file_io() {
    let path = crate::temp_path("gymnasium-rollout-normalized-alias", "data");
    fs::write(&path, b"existing destination").expect("failed to write dataset fixture");
    let alternate = path
        .parent()
        .expect("temporary destination must have a parent directory")
        .join(".")
        .join(
            path.file_name()
                .expect("temporary destination must have a file name"),
        );
    let output = crate::gymnasium(&[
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

    assert!(
        !output.status.success(),
        "stdout: {}",
        crate::stdout(&output)
    );
    let diagnostic = crate::stderr(&output);
    assert!(diagnostic.contains("alias"), "stderr: {diagnostic}");
    assert!(
        diagnostic.contains("published paths: []"),
        "stderr: {diagnostic}"
    );
    assert_eq!(
        fs::read(&path).expect("failed to read recorded dataset"),
        b"existing destination"
    );
    fs::remove_file(path).expect("failed to remove temporary dataset");
}
