//! Top-level CLI help surface: the smoke-command listing.

use crate::{gymnasium, stderr, stdout};

#[test]
fn help_lists_smoke_commands() {
    let output = gymnasium(&["--help"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("check"), "stdout: {stdout}");
    assert!(stdout.contains("rollout"), "stdout: {stdout}");
    assert!(stdout.contains("watch"), "stdout: {stdout}");
}

#[test]
fn help_documents_native_action_family_boundaries() {
    let rollout = gymnasium(&["rollout", "--help"]);
    assert!(rollout.status.success(), "stderr: {}", stderr(&rollout));
    let rollout_help = stdout(&rollout);
    assert!(
        rollout_help.contains("Unrecorded rollouts support both action families"),
        "stdout: {rollout_help}"
    );
    assert!(
        rollout_help.contains("--record/--arrow are discrete-only"),
        "stdout: {rollout_help}"
    );

    for command in ["record", "view"] {
        let output = gymnasium(&[command, "--help"]);
        assert!(output.status.success(), "stderr: {}", stderr(&output));
        assert!(
            stdout(&output).contains("discrete-action catalog environments only"),
            "{command} help should state its native capability boundary: {}",
            stdout(&output)
        );
    }
}

#[test]
fn help_documents_active_recording_limits() {
    let rollout = gymnasium(&["rollout", "--help"]);
    let record = gymnasium(&["record", "--help"]);
    for output in [&rollout, &record] {
        assert!(output.status.success(), "stderr: {}", stderr(output));
        let help = stdout(output);
        assert!(help.contains("--chunk-episodes"), "stdout: {help}");
        assert!(help.contains("[default: 64]"), "stdout: {help}");
        assert!(help.contains("[default: 4096]"), "stdout: {help}");
        assert!(help.contains("[default: 67108864]"), "stdout: {help}");
    }
    assert!(
        stdout(&rollout).contains("--max-active-episode-transitions"),
        "rollout stdout: {}",
        stdout(&rollout)
    );
    assert!(
        stdout(&record).contains("--max-episode-transitions"),
        "record stdout: {}",
        stdout(&record)
    );
}
