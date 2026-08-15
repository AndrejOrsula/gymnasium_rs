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
fn native_discovery_check_and_rollout_include_continuous_action_envs() {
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

    let checked = gymnasium(&["check", "rs/classic_control/pendulum", "--seed", "1"]);
    assert!(checked.status.success(), "stderr: {}", stderr(&checked));
    assert!(stdout(&checked).contains("check: ok"));

    let rollout = gymnasium(&[
        "rollout",
        "rs/classic_control/mountain_car_continuous",
        "--steps",
        "2",
        "--seed",
        "2",
    ]);
    assert!(rollout.status.success(), "stderr: {}", stderr(&rollout));
    let rollout = stdout(&rollout);
    assert!(rollout.contains("reset: shape=[2]"), "stdout: {rollout}");
    assert!(rollout.contains("step=1"), "stdout: {rollout}");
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
