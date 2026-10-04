//! View command surface: help text, headless grid rendering, and envs/ratatui feature gating.

#[cfg(all(feature = "envs", feature = "ratatui"))]
use sha2::{Digest, Sha256};

use crate::{gymnasium, stderr, stdout};

#[test]
fn view_help_describes_live_mode_and_nonzero_fallback_fps() {
    let output = gymnasium(&["view", "--help"]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let help = stdout(&output);
    assert!(help.contains("live terminal viewer"), "stdout: {help}");
    assert!(help.contains("--fallback-fps"), "stdout: {help}");
    assert!(help.contains("[default: 20]"), "stdout: {help}");

    let zero = gymnasium(&[
        "view",
        "rs/classic_control/mountain_car",
        "--fallback-fps",
        "0",
    ]);
    assert!(!zero.status.success(), "stdout: {}", stdout(&zero));
}

#[test]
#[cfg(not(all(feature = "envs", feature = "ratatui")))]
fn view_path_is_explicitly_unavailable_without_ratatui() {
    let view = gymnasium(&["view", "rs/classic_control/cart_pole"]);
    assert!(!view.status.success(), "stdout: {}", stdout(&view));
    let error = stderr(&view);
    assert!(
        error.contains("headless terminal rendering"),
        "stderr: {error}"
    );
    #[cfg(feature = "envs")]
    assert!(
        error.contains("missing ratatui feature(s)") && !error.contains("missing envs"),
        "stderr: {error}"
    );
    #[cfg(not(feature = "envs"))]
    assert!(
        error.contains("missing envs and ratatui feature(s)"),
        "stderr: {error}"
    );

    let interactive = gymnasium(&["view", "rs/classic_control/cart_pole", "--interactive"]);
    assert!(
        !interactive.status.success(),
        "stdout: {}",
        stdout(&interactive)
    );
    assert!(
        stderr(&interactive).contains("interactive terminal viewing"),
        "stderr: {}",
        stderr(&interactive)
    );
}

#[test]
#[cfg(not(all(feature = "envs", feature = "ratatui")))]
fn view_feature_gate_escapes_env_id_controls() {
    let output = gymnasium(&["view", "rs/test-\u{1b}"]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    let error = stderr(&output);
    assert!(error.contains(r"\u{1b}"), "ESC must be visible: {error:?}");
    assert!(
        error
            .lines()
            .flat_map(str::chars)
            .all(|character| !character.is_control()),
        "stderr contains a terminal control: {error:?}"
    );
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn view_renders_headless_ratatui_grid() {
    let output = gymnasium(&[
        "view",
        "rs/classic_control/cart_pole",
        "--count",
        "4",
        "--focus",
        "1",
        "--width",
        "80",
        "--height",
        "16",
        "--seed",
        "3",
    ]);

    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let output = stdout(&output);
    // sha2 0.11 returns a digest that no longer implements `LowerHex`, so format the
    // bytes directly. This produces the same lowercase, unseparated, two-digits-per-byte
    // string the previous `{:x}` did, which is why the pinned digest below is unchanged —
    // the assertion still proves the bump did not alter the hash.
    let digest = Sha256::digest(output.as_bytes());
    let digest_hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_eq!(
        digest_hex,
        "92cbdfb931cb5f826640814c8f135edd743437497113ab18d44d2a910ab37368"
    );
    assert_eq!(
        output,
        include_str!("../fixtures/view_cart_pole_4x80x16.txt")
    );
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn view_renders_headless_grid_for_every_catalog_family() {
    let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
    for descriptor in catalog.host_descriptors().unwrap() {
        let id = descriptor.id();
        // Wide enough that the longest catalog title fits one of two tiles.
        let output = gymnasium(&[
            "view", id, "--count", "2", "--width", "140", "--height", "12", "--seed", "3",
        ]);
        assert!(
            output.status.success(),
            "{id} headless view failed: {}",
            stderr(&output)
        );
        let text = stdout(&output);
        assert!(text.contains(&format!("{id} #0")), "{id}: {text}");
        assert!(text.contains(&format!("{id} #1")), "{id}: {text}");
    }
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn vector_view_requires_interactive_mode_before_environment_construction() {
    let output = gymnasium(&[
        "view",
        "rs/classic_control/cart_pole",
        "--vec",
        "--count",
        "4",
    ]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    assert!(
        stderr(&output).contains(
            "view --vec requires --interactive; headless vector viewing is not supported"
        ),
        "stderr: {}",
        stderr(&output)
    );
}

/// `view --resident` renders a deterministic headless grid of device lanes.
#[test]
#[cfg(all(feature = "envs", feature = "ratatui", feature = "cubecl-wgpu"))]
fn headless_resident_view_renders_one_tile_per_device_lane() {
    let output = gymnasium(&[
        "view",
        "rs/classic_control/pendulum",
        "--resident",
        "--count",
        "2",
        "--width",
        "60",
        "--height",
        "14",
        "--seed",
        "5",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let rendered = stdout(&output);
    assert_eq!(
        rendered.matches("rs/classic_control/pendulum").count(),
        2,
        "one titled tile per lane: {rendered}"
    );

    // Flappy's device twin is viewable too; it was the resident-only row the flag was built for.
    let resident_only = gymnasium(&[
        "view",
        "rs/classic_control/flappy",
        "--resident",
        "--count",
        "1",
        "--width",
        "40",
        "--height",
        "12",
    ]);
    assert!(
        resident_only.status.success(),
        "stderr: {}",
        stderr(&resident_only)
    );
    assert!(stdout(&resident_only).contains("rs/classic_control/flappy"));
}

/// Both new discrete resident twins draw state-space scenes.
#[test]
#[cfg(all(feature = "envs", feature = "ratatui", feature = "cubecl-wgpu"))]
fn resident_view_draws_new_discrete_twins() {
    for id in [
        "rs/classic_control/acrobot",
        "rs/classic_control/mountain_car",
    ] {
        let output = gymnasium(&[
            "view",
            id,
            "--resident",
            "--count",
            "1",
            "--width",
            "60",
            "--height",
            "14",
        ]);
        assert!(output.status.success(), "{id}: stderr: {}", stderr(&output));
        assert!(stdout(&output).contains(id));
    }
}

/// Without the feature, `--resident` says what to rebuild instead of pretending.
#[test]
#[cfg(all(feature = "envs", feature = "ratatui", not(feature = "cubecl-wgpu")))]
fn resident_view_without_the_feature_names_the_missing_feature() {
    let output = gymnasium(&["view", "rs/classic_control/cart_pole", "--resident"]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("cubecl-wgpu"),
        "stderr: {}",
        stderr(&output)
    );
}

/// `--vec` and `--resident` are refused together rather than one silently winning.
#[test]
#[cfg(all(feature = "envs", feature = "ratatui", feature = "cubecl-wgpu"))]
fn resident_view_refuses_the_vector_flag() {
    let output = gymnasium(&[
        "view",
        "rs/classic_control/pendulum",
        "--resident",
        "--vec",
        "--interactive",
    ]);
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("--vec does not apply"),
        "stderr: {}",
        stderr(&output)
    );
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn view_refuses_extents_it_cannot_allocate() {
    // Each would otherwise reach an allocation sized by the argument: a capacity-overflow panic
    // for the tile count and an out-of-memory abort for the headless buffer.
    for (flag, value) in [
        ("--count", "18446744073709551615"),
        ("--width", "65535"),
        ("--height", "65535"),
    ] {
        let output = gymnasium(&["view", "rs/classic_control/cart_pole", flag, value]);
        assert_eq!(output.status.code(), Some(1), "{flag}: {}", stderr(&output));
        assert!(
            stderr(&output).contains("at most 1024"),
            "{flag}: {}",
            stderr(&output)
        );
    }
}
