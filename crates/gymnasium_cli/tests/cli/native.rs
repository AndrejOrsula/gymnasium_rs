//! Native env command routing: list discovery, check, and the envs-feature gate.

use crate::{gymnasium, stderr, stdout};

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
fn native_discovery_check_and_rollout_cover_catalog_continuous_action_envs() {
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
    assert!(
        listed.contains("rs/classic_control/point_mass"),
        "stdout: {listed}"
    );

    let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
    for env_id in catalog.continuous_ids() {
        let checked = gymnasium(&["check", env_id, "--seed", "1"]);
        assert!(
            checked.status.success(),
            "{env_id} stderr: {}",
            stderr(&checked)
        );
        assert!(
            stdout(&checked).contains("check: ok"),
            "{env_id}: {}",
            stdout(&checked)
        );

        let rollout = gymnasium(&["rollout", env_id, "--steps", "2", "--seed", "2"]);
        assert!(
            rollout.status.success(),
            "{env_id} stderr: {}",
            stderr(&rollout)
        );
        let rollout = stdout(&rollout);
        let expected_shape = match env_id {
            "rs/classic_control/pendulum" => "[3]",
            "rs/classic_control/mountain_car_continuous" => "[2]",
            "rs/classic_control/point_mass" => "[4]",
            other => panic!("unhandled catalog continuous env {other}"),
        };
        assert!(
            rollout.contains(&format!("reset: shape={expected_shape}")),
            "{env_id} stdout: {rollout}"
        );
        assert!(rollout.contains("step=1"), "{env_id} stdout: {rollout}");
    }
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

/// `list` names every environment the crate ships and marks the ones it cannot build here.
///
/// A bare ID in this listing is a promise that the row constructs; the marker is what keeps that
/// promise true while still telling an operator that the environment exists.
#[test]
#[cfg(feature = "envs")]
fn list_marks_resident_only_rows_and_leaves_host_rows_bare() {
    let listed = gymnasium(&["list"]);
    assert!(listed.status.success(), "stderr: {}", stderr(&listed));
    let listed = stdout(&listed);

    assert!(
        listed.contains("rs/classic_control/flappy [resident-only]"),
        "stdout: {listed}"
    );

    let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
    for id in catalog.ids() {
        let line = listed
            .lines()
            .find(|line| line.split_whitespace().next() == Some(id))
            .unwrap_or_else(|| panic!("{id} missing from list: {listed}"));
        assert_eq!(line.trim(), id, "a host-constructible row must list bare");
    }

    // The marked row must genuinely refuse construction through the CLI.
    let checked = gymnasium(&["check", "rs/classic_control/flappy", "--seed", "1"]);
    assert!(!checked.status.success(), "stdout: {}", stdout(&checked));
}
