//! View command surface: help text, headless grid rendering, and envs/ratatui feature gating.

#[cfg(all(feature = "envs", feature = "ratatui"))]
use sha2::{Digest, Sha256};

#[cfg(all(feature = "envs", feature = "ratatui"))]
use gymnasium::envs::NativeEnvCatalog;

#[test]
fn view_help_describes_live_mode_and_nonzero_fallback_fps() {
    let output = crate::gymnasium(&["view", "--help"]);

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let help = crate::stdout(&output);
    assert!(help.contains("live terminal viewer"), "stdout: {help}");
    assert!(help.contains("--fallback-fps"), "stdout: {help}");
    assert!(help.contains("[default: 20]"), "stdout: {help}");
    for flag in ["--render", "--pixels", "--color", "--runtime"] {
        assert!(help.contains(flag), "view help missing {flag}: {help}");
    }

    let zero = crate::gymnasium(&[
        "view",
        "rs/classic_control/mountain_car",
        "--fallback-fps",
        "0",
    ]);
    assert!(!zero.status.success(), "stdout: {}", crate::stdout(&zero));
}

#[test]
#[cfg(feature = "envs")]
fn view_options_reject_invalid_value_enum_options() {
    for (flag, value) in [
        ("--render", "pixels"),
        ("--pixels", "pixels"),
        ("--color", "pixels"),
        ("--runtime", "pixels"),
    ] {
        let output = crate::gymnasium(&["view", "rs/classic_control/cart_pole", flag, value]);
        assert!(!output.status.success(), "{flag} accepted {value}");
        assert!(
            crate::stderr(&output).contains("possible values"),
            "{flag} did not report valid values: {}",
            crate::stderr(&output)
        );
    }
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn runtime_requires_resident_mode() {
    let output = crate::gymnasium(&["view", "rs/classic_control/cart_pole", "--runtime", "cpu"]);
    assert!(!output.status.success());
    assert!(
        crate::stderr(&output).contains("view --runtime requires --resident"),
        "stderr: {}",
        crate::stderr(&output)
    );
}

#[test]
#[cfg(not(all(feature = "envs", feature = "ratatui")))]
fn view_path_is_explicitly_unavailable_without_ratatui() {
    let view = crate::gymnasium(&["view", "rs/classic_control/cart_pole"]);
    assert!(!view.status.success(), "stdout: {}", crate::stdout(&view));
    let error = crate::stderr(&view);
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

    let interactive = crate::gymnasium(&["view", "rs/classic_control/cart_pole", "--interactive"]);
    assert!(
        !interactive.status.success(),
        "stdout: {}",
        crate::stdout(&interactive)
    );
    assert!(
        crate::stderr(&interactive).contains("interactive terminal viewing"),
        "stderr: {}",
        crate::stderr(&interactive)
    );
}

#[test]
#[cfg(not(all(feature = "envs", feature = "ratatui")))]
fn view_feature_gate_escapes_env_id_controls() {
    let output = crate::gymnasium(&["view", "rs/test-\u{1b}"]);

    assert!(
        !output.status.success(),
        "stdout: {}",
        crate::stdout(&output)
    );
    let error = crate::stderr(&output);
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
    use std::fmt::Write as _;

    let output = crate::gymnasium(&[
        "view",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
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

    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let output = crate::stdout(&output);
    // sha2 0.11 returns a digest that no longer implements `LowerHex`, so format the
    // bytes directly. This produces the same lowercase, unseparated, two-digits-per-byte
    // string the previous `{:x}` did, which is why the pinned digest below is unchanged —
    // the assertion still proves the bump did not alter the hash.
    let digest = Sha256::digest(output.as_bytes());
    let digest_hex = digest.iter().fold(String::new(), |mut hex, byte| {
        write!(hex, "{byte:02x}").expect("failed to format snapshot digest");
        hex
    });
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
    let catalog = NativeEnvCatalog::new().expect("native environment catalog should construct");
    for descriptor in catalog
        .host_descriptors()
        .expect("failed to load native host descriptors")
    {
        let id = descriptor.id();
        // Wide enough that the longest catalog title fits one of two tiles.
        let output = crate::gymnasium(&[
            "view", id, "--count", "2", "--width", "140", "--height", "12", "--seed", "3",
        ]);
        assert!(
            output.status.success(),
            "{id} headless view failed: {}",
            crate::stderr(&output)
        );
        let text = crate::stdout(&output);
        assert!(text.contains(&format!("{id} #0")), "{id}: {text}");
        assert!(text.contains(&format!("{id} #1")), "{id}: {text}");
    }
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn view_pixel_modes_are_deterministic_and_change_rendering() {
    let args = [
        "view",
        "rs/classic_control/cart_pole",
        "--width",
        "60",
        "--height",
        "14",
        "--seed",
        "8",
    ];
    let default_a = crate::gymnasium(&args);
    let default_b = crate::gymnasium(&args);
    assert!(default_a.status.success(), "{}", crate::stderr(&default_a));
    assert_eq!(crate::stdout(&default_a), crate::stdout(&default_b));

    let mut rendered_modes = Vec::new();
    for mode in ["auto", "half-block", "braille", "ascii"] {
        let mode_args = [
            "view",
            "rs/classic_control/cart_pole",
            "--render",
            "rgb",
            "--width",
            "60",
            "--height",
            "14",
            "--seed",
            "8",
            "--pixels",
            mode,
            "--color",
            "truecolor",
        ];
        let first = crate::gymnasium(&mode_args);
        let second = crate::gymnasium(&mode_args);
        assert!(first.status.success(), "{mode}: {}", crate::stderr(&first));
        assert!(
            second.status.success(),
            "{mode}: {}",
            crate::stderr(&second)
        );
        assert_eq!(
            crate::stdout(&first),
            crate::stdout(&second),
            "{mode} must be deterministic"
        );
        rendered_modes.push((mode, crate::stdout(&first)));
    }
    // Auto uses half-block when color is available. The other encoders produce distinct cells.
    assert_eq!(rendered_modes[0].1, rendered_modes[1].1);
    assert_ne!(rendered_modes[1].1, rendered_modes[2].1);
    assert_ne!(rendered_modes[2].1, rendered_modes[3].1);

    let ascii = crate::gymnasium(&[
        "view",
        "rs/classic_control/cart_pole",
        "--render",
        "rgb",
        "--width",
        "60",
        "--height",
        "14",
        "--seed",
        "8",
        "--pixels",
        "ascii",
        "--color",
        "mono",
    ]);
    assert!(ascii.status.success(), "{}", crate::stderr(&ascii));
    let ramp = " .:-=+*#%@";
    let ascii_stdout = crate::stdout(&ascii);
    let ascii_lines = ascii_stdout.lines().filter(|line| line.starts_with('│'));
    for line in ascii_lines {
        for cell_content in line.trim_matches('│').split("││") {
            assert!(
                cell_content
                    .chars()
                    .all(|character| ramp.contains(character)),
                "unexpected character in ASCII tile: {cell_content:?}"
            );
        }
    }
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn any_explicit_presentation_flag_selects_picture_tiles() {
    let base = [
        "view",
        "rs/classic_control/cart_pole",
        "--count",
        "1",
        "--width",
        "40",
        "--height",
        "12",
        "--seed",
        "3",
    ];
    let run = |extra: &[&str]| {
        let mut args = base.to_vec();
        args.extend_from_slice(extra);
        let output = crate::gymnasium(&args);
        assert!(
            output.status.success(),
            "stderr: {}",
            crate::stderr(&output)
        );
        crate::stdout(&output)
    };
    let text = run(&[]);
    // Explicit auto values still opt into picture tiles, like any other value.
    for extra in [
        &["--pixels", "auto"][..],
        &["--color", "auto"],
        &["--color", "mono"],
    ] {
        assert_ne!(run(extra), text, "{extra:?}");
    }
    assert_eq!(run(&["--pixels", "auto"]), run(&["--color", "auto"]));
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn rgb_render_mode_is_deterministic_for_headless_view() {
    let args = [
        "view",
        "rs/classic_control/cart_pole",
        "--render",
        "rgb",
        "--pixels",
        "ascii",
        "--color",
        "mono",
        "--width",
        "60",
        "--height",
        "14",
        "--seed",
        "8",
    ];
    let first = crate::gymnasium(&args);
    let second = crate::gymnasium(&args);
    let scene = crate::gymnasium(&[
        "view",
        "rs/classic_control/cart_pole",
        "--pixels",
        "ascii",
        "--color",
        "mono",
        "--width",
        "60",
        "--height",
        "14",
        "--seed",
        "8",
    ]);
    assert!(first.status.success(), "{}", crate::stderr(&first));
    assert!(scene.status.success(), "{}", crate::stderr(&scene));
    assert_eq!(crate::stdout(&first), crate::stdout(&second));
    assert_ne!(crate::stdout(&first), crate::stdout(&scene));
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui"))]
fn vector_view_requires_interactive_mode_before_environment_construction() {
    let output = crate::gymnasium(&[
        "view",
        "rs/classic_control/cart_pole",
        "--vec",
        "--count",
        "4",
    ]);

    assert!(
        !output.status.success(),
        "stdout: {}",
        crate::stdout(&output)
    );
    assert!(
        crate::stderr(&output).contains(
            "view --vec requires --interactive; headless vector viewing is not supported"
        ),
        "stderr: {}",
        crate::stderr(&output)
    );
}

/// `view --resident` renders a deterministic headless grid of device lanes.
#[test]
#[cfg(all(feature = "envs", feature = "ratatui", feature = "cubecl-wgpu"))]
fn headless_resident_view_renders_one_tile_per_device_lane() {
    let output = crate::gymnasium(&[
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
    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
    let rendered = crate::stdout(&output);
    assert_eq!(
        rendered.matches("rs/classic_control/pendulum").count(),
        2,
        "one titled tile per lane: {rendered}"
    );

    // Flappy's device twin is viewable too; it was the resident-only row the flag was built for.
    let resident_only = crate::gymnasium(&[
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
        crate::stderr(&resident_only)
    );
    assert!(crate::stdout(&resident_only).contains("rs/classic_control/flappy"));
}

/// Both new discrete resident twins draw state-space scenes.
#[test]
#[cfg(all(feature = "envs", feature = "ratatui", feature = "cubecl-wgpu"))]
fn resident_view_draws_new_discrete_twins() {
    for id in [
        "rs/classic_control/acrobot",
        "rs/classic_control/mountain_car",
    ] {
        // The resident twins are the Gymnasium (discrete) forms of these rows.
        let output = crate::gymnasium(&[
            "view",
            id,
            "--option",
            "action=discrete",
            "--resident",
            "--count",
            "1",
            "--width",
            "60",
            "--height",
            "14",
        ]);
        assert!(
            output.status.success(),
            "{id}: stderr: {}",
            crate::stderr(&output)
        );
        assert!(crate::stdout(&output).contains(id));
    }
}

/// Without the feature, `--resident` says what to rebuild instead of pretending.
#[test]
#[cfg(all(
    feature = "envs",
    feature = "ratatui",
    not(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))
))]
fn resident_view_without_the_feature_names_the_missing_feature() {
    let output = crate::gymnasium(&["view", "rs/classic_control/cart_pole", "--resident"]);
    assert!(!output.status.success());
    assert!(
        crate::stderr(&output).contains("cubecl-wgpu"),
        "stderr: {}",
        crate::stderr(&output)
    );
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui", not(feature = "cubecl-cpu")))]
fn resident_cpu_runtime_without_feature_names_cubecl_cpu() {
    let output = crate::gymnasium(&[
        "view",
        "rs/classic_control/cart_pole",
        "--resident",
        "--runtime",
        "cpu",
    ]);
    assert!(!output.status.success());
    assert!(
        crate::stderr(&output).contains("cubecl-cpu"),
        "stderr: {}",
        crate::stderr(&output)
    );
}

#[test]
#[cfg(all(
    feature = "envs",
    feature = "ratatui",
    feature = "cubecl-cpu",
    not(feature = "cubecl-wgpu")
))]
fn resident_wgpu_runtime_without_feature_names_cubecl_wgpu() {
    let output = crate::gymnasium(&[
        "view",
        "rs/classic_control/cart_pole",
        "--resident",
        "--runtime",
        "wgpu",
    ]);
    assert!(!output.status.success());
    assert!(
        crate::stderr(&output).contains("cubecl-wgpu"),
        "stderr: {}",
        crate::stderr(&output)
    );
}

#[test]
#[cfg(all(feature = "envs", feature = "ratatui", feature = "cubecl-cpu"))]
fn headless_cpu_resident_view_covers_pixel_and_scene_rows() {
    for (id, render) in [
        ("rs/classic_control/cart_pole", "scene"),
        ("rs/classic_control/acrobot", "rgb"),
    ] {
        let output = crate::gymnasium(&[
            "view",
            id,
            "--option",
            "action=discrete",
            "--resident",
            "--runtime",
            "cpu",
            "--render",
            render,
            "--pixels",
            "ascii",
            "--color",
            "mono",
            "--count",
            "1",
            "--width",
            "60",
            "--height",
            "14",
            "--seed",
            "5",
        ]);
        assert!(
            output.status.success(),
            "{id}: stderr: {}",
            crate::stderr(&output)
        );
        assert!(crate::stdout(&output).contains(id));
    }

    // Flappy shows its pixel frame unless scenes are requested explicitly.
    let flappy = |render: &[&str]| {
        let mut args = vec![
            "view",
            "rs/classic_control/flappy",
            "--resident",
            "--runtime",
            "cpu",
            "--count",
            "1",
            "--width",
            "60",
            "--height",
            "14",
            "--seed",
            "5",
        ];
        args.extend_from_slice(render);
        let output = crate::gymnasium(&args);
        assert!(
            output.status.success(),
            "stderr: {}",
            crate::stderr(&output)
        );
        crate::stdout(&output)
    };
    let frame = flappy(&[]);
    assert_eq!(flappy(&["--render", "rgb"]), frame);
    assert_ne!(flappy(&["--render", "scene"]), frame);
}

#[test]
#[cfg(all(
    feature = "envs",
    feature = "ratatui",
    feature = "cubecl-wgpu",
    feature = "cubecl-cpu"
))]
fn resident_runtime_explicit_cpu_is_available_in_dual_runtime_build() {
    let output = crate::gymnasium(&[
        "view",
        "rs/classic_control/cart_pole",
        "--option",
        "action=discrete",
        "--resident",
        "--runtime",
        "cpu",
        "--count",
        "1",
        "--width",
        "40",
        "--height",
        "12",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        crate::stderr(&output)
    );
}

/// `--vec` and `--resident` are refused together rather than one silently winning.
#[test]
#[cfg(all(feature = "envs", feature = "ratatui", feature = "cubecl-wgpu"))]
fn resident_view_refuses_the_vector_flag() {
    let output = crate::gymnasium(&[
        "view",
        "rs/classic_control/pendulum",
        "--resident",
        "--vec",
        "--interactive",
    ]);
    assert!(!output.status.success());
    assert!(
        crate::stderr(&output).contains("--vec does not apply"),
        "stderr: {}",
        crate::stderr(&output)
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
        let output = crate::gymnasium(&["view", "rs/classic_control/cart_pole", flag, value]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{flag}: {}",
            crate::stderr(&output)
        );
        assert!(
            crate::stderr(&output).contains("at most 1024"),
            "{flag}: {}",
            crate::stderr(&output)
        );
    }
}
