//! Tracing/stdout-protocol policy: telemetry is opt-in on stderr and never alters the stdout command protocol or fatal-error visibility.

#[cfg(feature = "envs")]
use std::process::Command;

#[cfg(feature = "envs")]
use crate::{stderr, stdout};

#[test]
#[cfg(feature = "envs")]
fn tracing_is_opt_in_and_never_changes_stdout_protocol() {
    let plain = Command::new(env!("CARGO_BIN_EXE_gymnasium"))
        .arg("list")
        .env_remove("RUST_LOG")
        .output()
        .expect("failed to run gymnasium CLI without tracing");
    let traced = Command::new(env!("CARGO_BIN_EXE_gymnasium"))
        .arg("list")
        .env("RUST_LOG", "gymnasium=debug")
        .output()
        .expect("failed to run gymnasium CLI with tracing");

    assert!(plain.status.success(), "stderr: {}", stderr(&plain));
    assert!(traced.status.success(), "stderr: {}", stderr(&traced));
    assert_eq!(plain.stdout, traced.stdout);
    assert!(plain.stderr.is_empty(), "stderr: {}", stderr(&plain));

    let telemetry = stderr(&traced);
    assert!(
        telemetry.contains("gymnasium.cli.command"),
        "stderr: {telemetry}"
    );
    assert!(
        telemetry.contains("command=\"list\""),
        "stderr: {telemetry}"
    );
    assert!(
        telemetry.contains("initialized native environment catalog"),
        "stderr: {telemetry}"
    );

    // Telemetry schema: the command lifecycle span carries one run ID for the
    // whole invocation plus the telemetry schema version, on stderr only.
    let run_ids: Vec<&str> = cli_run_ids(&telemetry);
    assert!(
        !run_ids.is_empty(),
        "traced stderr must carry run_id= on the command span: {telemetry}"
    );
    for run_id in &run_ids {
        assert_eq!(run_id.len(), 32, "run ID must be 32 hex digits: {run_id}");
        assert!(
            run_id
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "run ID must be lowercase hex: {run_id}"
        );
        assert_eq!(
            *run_id, run_ids[0],
            "one CLI invocation must reuse one run ID: {telemetry}"
        );
    }
    assert!(
        telemetry.contains("telemetry_schema=1"),
        "traced stderr must carry the schema version: {telemetry}"
    );
    assert!(
        !stdout(&traced).contains("run_id"),
        "run correlation must never leak into the stdout protocol"
    );
}

/// Extracts every `run_id=<token>` value from formatted stderr telemetry.
#[cfg(feature = "envs")]
fn cli_run_ids(telemetry: &str) -> Vec<&str> {
    telemetry
        .match_indices("run_id=")
        .map(|(start, key)| {
            let value = &telemetry[start + key.len()..];
            let end = value
                .find(|c: char| !c.is_ascii_hexdigit())
                .unwrap_or(value.len());
            &value[..end]
        })
        .collect()
}

#[test]
#[cfg(feature = "envs")]
fn fatal_error_remains_visible_when_tracing_is_disabled() {
    let output = Command::new(env!("CARGO_BIN_EXE_gymnasium"))
        .args(["check", "rs/does-not-exist"])
        .env("RUST_LOG", "off")
        .output()
        .expect("failed to run gymnasium CLI with tracing disabled");

    assert!(!output.status.success());
    assert!(output.stdout.is_empty(), "stdout: {}", stdout(&output));
    let diagnostic = stderr(&output);
    assert!(diagnostic.starts_with("error: "), "stderr: {diagnostic}");
    assert!(
        diagnostic.contains("rs/does-not-exist"),
        "stderr: {diagnostic}"
    );
    assert!(
        !diagnostic.contains("command failed"),
        "stderr: {diagnostic}"
    );
}
