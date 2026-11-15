//! Top-level CLI help surface: the smoke-command listing.

use crate::{gymnasium, stderr, stdout};
#[cfg(target_os = "linux")]
use std::fs::OpenOptions;
#[cfg(target_os = "linux")]
use std::process::Stdio;

#[test]
fn help_lists_smoke_commands() {
    let output = gymnasium(&["--help"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let stdout = stdout(&output);
    assert!(stdout.contains("check"), "stdout: {stdout}");
    assert!(stdout.contains("rollout"), "stdout: {stdout}");
    assert!(stdout.contains("watch"), "stdout: {stdout}");
}

#[cfg(target_os = "linux")]
#[test]
fn help_that_cannot_be_written_is_a_failure() {
    let full = OpenOptions::new()
        .write(true)
        .open("/dev/full")
        .expect("/dev/full");
    let status = crate::gymnasium_command()
        .arg("--help")
        .stdout(full)
        .stderr(Stdio::null())
        .status()
        .expect("gymnasium");

    assert!(!status.success(), "{status}");
}

#[test]
fn help_documents_native_action_family_boundaries() {
    let rollout = gymnasium(&["rollout", "--help"]);
    assert!(rollout.status.success(), "stderr: {}", stderr(&rollout));
    let rollout_help = stdout(&rollout);
    assert!(
        rollout_help.contains("Recorded and unrecorded rollouts support both action families"),
        "stdout: {rollout_help}"
    );

    let record = gymnasium(&["record", "--help"]);
    assert!(record.status.success(), "stderr: {}", stderr(&record));
    assert!(
        stdout(&record).contains("both action families"),
        "record help should state its native capability boundary: {}",
        stdout(&record)
    );

    let view = gymnasium(&["view", "--help"]);
    assert!(view.status.success(), "stderr: {}", stderr(&view));
    assert!(
        stdout(&view).contains("both native action families"),
        "view help should state that both action families are viewable: {}",
        stdout(&view)
    );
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
