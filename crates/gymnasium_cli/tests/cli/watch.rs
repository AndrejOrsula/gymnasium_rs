//! Watch command policy: deterministic format detection/overrides, pre-terminal validation, and feature gates.

#[cfg(all(feature = "dataset", feature = "ratatui"))]
use std::fs;

#[test]
fn watch_help_lists_deterministic_format_overrides() {
    let output = crate::gymnasium(&["watch", "--help"]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let help = crate::stdout(&output);
    assert!(help.contains("--format"), "stdout: {help}");
    for format in ["trajectory", "metrics", "arrow"] {
        assert!(help.contains(format), "missing {format} in stdout: {help}");
    }
    assert!(!help.contains("--follow"), "stdout: {help}");
}

#[test]
fn watch_help_lists_the_view_picture_switches() {
    let output = crate::gymnasium(&["watch", "--help"]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let help = crate::stdout(&output);
    for option in ["--render <RENDER>", "--pixels <PIXELS>", "--color <COLOR>"] {
        assert!(help.contains(option), "missing {option} in stdout: {help}");
    }
    assert!(
        help.contains("half-block, braille, ascii"),
        "stdout: {help}"
    );
    assert!(help.contains("ansi16, mono"), "stdout: {help}");
}

#[test]
fn watch_help_lists_finite_admission_limits_and_defaults() {
    let output = crate::gymnasium(&["watch", "--help"]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let help = crate::stdout(&output);
    for (option, default) in [
        ("--max-record-bytes", "[default: 1048576]"),
        ("--max-total-bytes", "[default: 268435456]"),
        ("--max-records", "[default: 1000000]"),
        ("--max-episodes", "[default: 100000]"),
        ("--max-batches", "[default: 100000]"),
        ("--max-rows", "[default: 10000000]"),
        ("--max-transitions-per-episode", "[default: 4096]"),
        ("--max-json-depth", "[default: 64]"),
        ("--max-json-elements", "[default: 1000000]"),
        ("--max-tensor-elements", "[default: 1000000]"),
        ("--max-string-bytes", "[default: 1048576]"),
        ("--max-cache-bytes", "[default: 8388608]"),
        ("--max-indexed-frames", "[default: 10000000]"),
        ("--max-series", "[default: 256]"),
        ("--max-values-per-row", "[default: 256]"),
        ("--max-points-per-series", "[default: 100000]"),
        ("--max-total-points", "[default: 1000000]"),
    ] {
        assert!(help.contains(option), "missing {option} in stdout: {help}");
        assert!(
            help.contains(default),
            "missing {default} in stdout: {help}"
        );
    }
    assert!(
        help.contains("logical JSON bytes"),
        "cache semantics missing: {help}"
    );
    assert!(
        help.contains("not a process-memory limit"),
        "cache scope missing: {help}"
    );
    for alias in [
        "--max-row-bytes",
        "--max-indexed-records",
        "--max-indexed-episodes",
        "--max-indexed-rows",
        "--max-active-bytes",
        "--max-frames",
        "--max-series-points",
    ] {
        assert!(help.contains(alias), "missing {alias} in stdout: {help}");
    }
    assert!(!help.contains("--follow"), "stdout: {help}");
}

#[test]
#[cfg(not(all(feature = "dataset", feature = "ratatui")))]
fn watch_requires_precise_dataset_and_ratatui_features() {
    let output = crate::gymnasium(&["watch", "artifact.jsonl"]);

    assert!(
        !output.status.success(),
        "stdout: {}",
        crate::stdout(&output)
    );
    let error = crate::stderr(&output);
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
        let output = crate::gymnasium(&[
            "watch",
            crate::fixture_path(fixture)
                .to_str()
                .expect("temporary watch path must be UTF-8"),
        ]);
        assert!(
            !output.status.success(),
            "stdout: {}",
            crate::stdout(&output)
        );
        let error = crate::stderr(&output);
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
        let output = crate::gymnasium(&[
            "watch",
            crate::fixture_path(fixture)
                .to_str()
                .expect("temporary watch path must be UTF-8"),
            "--format",
            "trajectory",
        ]);
        assert!(
            !output.status.success(),
            "stdout: {}",
            crate::stdout(&output)
        );
        let error = crate::stderr(&output);
        for expected in expected_fragments {
            assert!(error.contains(expected), "stderr: {error}");
        }
        assert!(
            !error.contains("interactive terminal viewing"),
            "trajectory load errors must precede terminal setup: {error}"
        );
    }
}

/// Host Flappy observes a `[1, 16, 16]` pixel frame rather than a state row, so every recorded
/// frame must still reconstruct a scene. Without a terminal, watch indexes and reconstructs the
/// whole recording and only then stops at the terminal gate, so reaching that gate proves load.
#[test]
#[cfg(all(feature = "dataset", feature = "ratatui"))]
fn watch_reconstructs_host_flappy_pixel_frames_before_terminal_setup() {
    let path = crate::temp_path("gymnasium-watch-flappy", "jsonl");
    let record = crate::gymnasium(&[
        "record",
        "rs/classic_control/flappy",
        path.to_str().expect("temporary watch path must be UTF-8"),
        "--steps",
        "24",
        "--seed",
        "5",
    ]);
    assert!(
        record.status.success(),
        "stderr: {}",
        crate::stderr(&record)
    );
    let recorded = crate::stdout(&record);
    assert!(
        recorded.contains("reset: shape=[1, 16, 16]"),
        "stdout: {recorded}"
    );
    let contents = fs::read_to_string(&path).expect("failed to read recorded dataset");
    assert!(
        contents.contains("rs/classic_control/flappy"),
        "recording lacks the env ID: {contents}"
    );

    let watch = crate::gymnasium(&[
        "watch",
        path.to_str().expect("temporary watch path must be UTF-8"),
        "--format",
        "trajectory",
    ]);
    fs::remove_file(&path).expect("failed to remove temporary watch dataset");

    assert!(!watch.status.success(), "stdout: {}", crate::stdout(&watch));
    let error = crate::stderr(&watch);
    assert!(
        !error.contains("cannot reconstruct a supported scene"),
        "stderr: {error}"
    );
    assert!(
        error.contains("interactive terminal viewing"),
        "watch must load the recording and stop only at the terminal gate: {error}"
    );
}

#[test]
#[cfg(all(feature = "dataset", feature = "ratatui", feature = "arrow"))]
fn watch_arrow_is_summary_only_without_replay_affordances() {
    let path = crate::temp_path("gymnasium-watch-arrow", "jsonl");
    let rollout = crate::gymnasium(&[
        "rollout",
        "rs/classic_control/cart_pole",
        "--steps",
        "2",
        "--seed",
        "4",
        "--arrow",
        path.to_str().expect("temporary watch path must be UTF-8"),
    ]);
    assert!(
        rollout.status.success(),
        "stderr: {}",
        crate::stderr(&rollout)
    );

    let watch = crate::gymnasium(&[
        "watch",
        path.to_str().expect("temporary watch path must be UTF-8"),
    ]);
    let inspect = crate::gymnasium(&[
        "dataset",
        "inspect",
        path.to_str().expect("temporary watch path must be UTF-8"),
    ]);

    assert!(watch.status.success(), "stderr: {}", crate::stderr(&watch));
    assert!(
        inspect.status.success(),
        "stderr: {}",
        crate::stderr(&inspect)
    );
    let output = crate::stdout(&watch);
    let inspect_output = crate::stdout(&inspect);
    assert!(
        output.contains("watch mode: Arrow summary-only"),
        "stdout: {output}"
    );
    assert_eq!(
        output.strip_prefix("watch mode: Arrow summary-only\n"),
        Some(inspect_output.as_str()),
        "watch and dataset inspect must share exact Arrow summary output"
    );
    assert!(output.contains("format: arrow_ipc"), "stdout: {output}");
    assert!(output.contains("rows: 3"), "stdout: {output}");
    assert!(!output.contains("[.] step"), "stdout: {output}");
    assert!(!output.contains("scrub"), "stdout: {output}");

    fs::remove_file(path).expect("failed to remove temporary dataset");
}

#[test]
#[cfg(all(feature = "dataset", feature = "ratatui", not(feature = "arrow")))]
fn watch_arrow_override_requires_arrow_feature_before_opening_the_path() {
    let output = crate::gymnasium(&["watch", "missing.arrow", "--format", "arrow"]);

    assert!(
        !output.status.success(),
        "stdout: {}",
        crate::stdout(&output)
    );
    assert!(
        crate::stderr(&output).contains("requires rebuilding the CLI with the arrow feature"),
        "stderr: {}",
        crate::stderr(&output)
    );
}
