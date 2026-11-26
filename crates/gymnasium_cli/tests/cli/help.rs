//! Top-level help: available commands and help output errors.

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
    let check = crate::command_help("check");
    assert!(check.contains("Python environments") && check.contains("`python`"));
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
    for command in ["list", "rollout", "record", "view"] {
        let help = crate::command_help(command).to_ascii_lowercase();
        assert!(
            help.contains("discrete") && help.contains("continuous"),
            "{command} help must describe both supported action types: {help}"
        );
    }
}

#[test]
fn help_documents_active_recording_limits() {
    for (command, max_transitions) in [
        ("rollout", "--max-active-episode-transitions"),
        ("record", "--max-episode-transitions"),
    ] {
        let help = crate::command_help(command);
        assert!(help.contains("--chunk-episodes"), "stdout: {help}");
        assert!(help.contains("[default: 64]"), "stdout: {help}");
        assert!(help.contains("[default: 4096]"), "stdout: {help}");
        assert!(help.contains("[default: 67108864]"), "stdout: {help}");
        assert!(help.contains(max_transitions), "stdout: {help}");
        if command == "rollout" {
            assert!(help.contains("--record") && help.contains("`dataset`"));
            assert!(help.contains("--arrow") && help.contains("`arrow`"));
        }
    }
}
