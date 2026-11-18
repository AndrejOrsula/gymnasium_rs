//! Top-level CLI help surface: the smoke-command listing.

#[cfg(target_os = "linux")]
use std::fs::OpenOptions;
#[cfg(target_os = "linux")]
use std::process::Stdio;

#[test]
fn help_lists_smoke_commands() {
    let output = crate::gymnasium(&["--help"]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let stdout = crate::stdout(&output);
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
    let rollout = crate::gymnasium(&["rollout", "--help"]);
    assert!(
        rollout.status.success(),
        "stderr: {}",
        crate::stderr(&rollout)
    );
    let rollout_help = crate::stdout(&rollout);
    assert!(
        rollout_help.contains("Recorded and unrecorded rollouts support both action families"),
        "stdout: {rollout_help}"
    );

    let record = crate::gymnasium(&["record", "--help"]);
    assert!(
        record.status.success(),
        "stderr: {}",
        crate::stderr(&record)
    );
    assert!(
        crate::stdout(&record).contains("both action families"),
        "record help should state its native capability boundary: {}",
        crate::stdout(&record)
    );

    let view = crate::gymnasium(&["view", "--help"]);
    assert!(view.status.success(), "stderr: {}", crate::stderr(&view));
    assert!(
        crate::stdout(&view).contains("both native action families"),
        "view help should state that both action families are viewable: {}",
        crate::stdout(&view)
    );
}

#[test]
fn help_documents_active_recording_limits() {
    let rollout = crate::gymnasium(&["rollout", "--help"]);
    let record = crate::gymnasium(&["record", "--help"]);
    for output in [&rollout, &record] {
        assert!(output.status.success(), "stderr: {}", crate::stderr(output));
        let help = crate::stdout(output);
        assert!(help.contains("--chunk-episodes"), "stdout: {help}");
        assert!(help.contains("[default: 64]"), "stdout: {help}");
        assert!(help.contains("[default: 4096]"), "stdout: {help}");
        assert!(help.contains("[default: 67108864]"), "stdout: {help}");
    }
    assert!(
        crate::stdout(&rollout).contains("--max-active-episode-transitions"),
        "rollout stdout: {}",
        crate::stdout(&rollout)
    );
    assert!(
        crate::stdout(&record).contains("--max-episode-transitions"),
        "record stdout: {}",
        crate::stdout(&record)
    );
}
