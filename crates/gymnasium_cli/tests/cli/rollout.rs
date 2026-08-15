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
