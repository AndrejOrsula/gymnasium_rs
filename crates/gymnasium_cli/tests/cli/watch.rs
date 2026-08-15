//! Watch command policy: deterministic format detection/overrides, pre-terminal validation, and feature gates.

#[cfg(all(feature = "dataset", feature = "ratatui"))]
use crate::fixture_path;
#[cfg(all(feature = "dataset", feature = "ratatui", feature = "arrow"))]
use crate::temp_path;
use crate::{gymnasium, stderr, stdout};

#[test]
fn watch_help_lists_deterministic_format_overrides() {
    let output = gymnasium(&["watch", "--help"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let help = stdout(&output);
    assert!(help.contains("--format"), "stdout: {help}");
    for format in ["trajectory", "metrics", "arrow"] {
        assert!(help.contains(format), "missing {format} in stdout: {help}");
    }
    assert!(!help.contains("--follow"), "stdout: {help}");
}

#[test]
#[cfg(not(all(feature = "dataset", feature = "ratatui")))]
fn watch_requires_precise_dataset_and_ratatui_features() {
    let output = gymnasium(&["watch", "artifact.jsonl"]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    let error = stderr(&output);
    assert!(error.contains("offline watch"), "stderr: {error}");
    #[cfg(not(feature = "dataset"))]
    assert!(error.contains("dataset"), "stderr: {error}");
    #[cfg(not(feature = "ratatui"))]
    assert!(error.contains("ratatui"), "stderr: {error}");
}

#[test]
#[cfg(all(feature = "dataset", feature = "ratatui"))]
fn watch_rejects_ambiguous_and_unknown_fixtures_before_terminal_setup() {
    for (fixture, expected) in [
        ("watch_ambiguous.jsonl", "ambiguous watch format at line 1"),
        ("watch_unknown.jsonl", "unknown watch format at line 1"),
    ] {
        let output = gymnasium(&["watch", fixture_path(fixture).to_str().unwrap()]);
        assert!(!output.status.success(), "stdout: {}", stdout(&output));
        let error = stderr(&output);
        assert!(error.contains(expected), "stderr: {error}");
        assert!(
            error.contains("--format trajectory|metrics|arrow"),
            "stderr: {error}"
        );
        assert!(
            !error.contains("interactive terminal viewing"),
            "format errors must precede terminal setup: {error}"
        );
    }
}

#[test]
#[cfg(all(feature = "dataset", feature = "ratatui"))]
fn watch_rejects_invalid_trajectory_scenes_before_terminal_setup() {
    for (fixture, expected_fragments) in [
        (
            "watch_unknown_env.jsonl",
            &[
                "batch 0 episode 0 reset",
                "env ID 'rs/classic_control/not_real'",
                "cannot reconstruct a supported scene",
            ][..],
        ),
        (
            "watch_non_numeric_observation.jsonl",
            &[
                "batch 0 episode 0 transition 0",
                "observation value 2 is not numeric",
            ][..],
        ),
        (
            "watch_wrong_observation_shape.jsonl",
            &["line 2", "observation shape"][..],
        ),
    ] {
        let output = gymnasium(&[
            "watch",
            fixture_path(fixture).to_str().unwrap(),
            "--format",
            "trajectory",
        ]);
        assert!(!output.status.success(), "stdout: {}", stdout(&output));
        let error = stderr(&output);
        for expected in expected_fragments {
            assert!(error.contains(expected), "stderr: {error}");
        }
        assert!(
            !error.contains("interactive terminal viewing"),
            "trajectory load errors must precede terminal setup: {error}"
        );
    }
}

#[test]
#[cfg(all(feature = "dataset", feature = "ratatui", feature = "arrow"))]
fn watch_arrow_is_summary_only_without_replay_affordances() {
    let path = temp_path("gymnasium-watch-arrow", "jsonl");
    let rollout = gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "2",
        "--seed",
        "4",
        "--arrow",
        path.to_str().unwrap(),
    ]);
    assert!(rollout.status.success(), "stderr: {}", stderr(&rollout));

    let watch = gymnasium(&["watch", path.to_str().unwrap()]);

    assert!(watch.status.success(), "stderr: {}", stderr(&watch));
    let output = stdout(&watch);
    assert!(
        output.contains("watch mode: Arrow summary-only"),
        "stdout: {output}"
    );
    assert!(output.contains("format: arrow_ipc"), "stdout: {output}");
    assert!(output.contains("rows: 3"), "stdout: {output}");
    assert!(!output.contains("[.] step"), "stdout: {output}");
    assert!(!output.contains("scrub"), "stdout: {output}");

    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(all(feature = "dataset", feature = "ratatui", not(feature = "arrow")))]
fn watch_arrow_override_requires_arrow_feature_before_opening_the_path() {
    let output = gymnasium(&["watch", "missing.arrow", "--format", "arrow"]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    assert!(
        stderr(&output).contains("requires rebuilding the CLI with the arrow feature"),
        "stderr: {}",
        stderr(&output)
    );
}
