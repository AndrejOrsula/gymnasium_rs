//! Owned policy: toolchain floors and dependency/action pin families stay
//! consistent across the workspace manifest, CI workflows, Docker, and
//! pre-commit configuration.

use crate::{docker_arg, quoted_value, workspace_root};

#[test]
fn docker_defaults_follow_workspace_release_policy() {
    let root = workspace_root();
    let cargo_toml = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let workflow = std::fs::read_to_string(root.join(".github/workflows/rust.yml")).unwrap();
    let dockerfile = std::fs::read_to_string(root.join("Dockerfile")).unwrap();

    let rust_version = quoted_value(&cargo_toml, "rust-version");
    let ci_msrv = quoted_value(&workflow, "MSRV");
    let ci_python = quoted_value(&workflow, "PYTHON_VERSION");
    let ci_gymnasium = quoted_value(&workflow, "GYMNASIUM_VERSION");
    let rust_image = docker_arg(&dockerfile, "RUST_IMAGE");
    let python_image = docker_arg(&dockerfile, "PYTHON_IMAGE");

    assert_eq!(
        rust_version, ci_msrv,
        "workspace and GitHub Actions Rust floors should agree"
    );
    assert!(
        rust_image.starts_with(&format!("rust:{rust_version}.0-bookworm@sha256:")),
        "pinned Docker Rust image should match the workspace/CI Rust floor: {rust_image}"
    );
    assert!(
        python_image.starts_with(&format!("python:{ci_python}.")),
        "pinned Docker Python image should match the GitHub Actions Python line: {python_image}"
    );
    assert_eq!(
        docker_arg(&dockerfile, "GYMNASIUM_VERSION"),
        ci_gymnasium,
        "Docker Gymnasium default should match the GitHub Actions Python smoke"
    );
}

#[test]
fn remote_ci_tooling_matches_current_dependency_floor() {
    let root = workspace_root();
    let cargo_toml = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let rust_workflow = std::fs::read_to_string(root.join(".github/workflows/rust.yml")).unwrap();
    let dockerfile = std::fs::read_to_string(root.join("Dockerfile")).unwrap();
    let deny_toml =
        std::fs::read_to_string(root.join("deny.toml")).expect("deny.toml should exist");
    let pyproject =
        std::fs::read_to_string(root.join("pyproject.toml")).expect("pyproject.toml should exist");
    let pre_commit = std::fs::read_to_string(root.join(".pre-commit-config.yaml"))
        .expect("pre-commit config should exist");

    for required in [
        "rust-version = \"1.92\"",
        "burn = { version = \"0.21.0\"",
        "burn-ndarray = { version = \"0.21.0\"",
        "cubecl = { version = \"0.10.0\"",
    ] {
        assert!(
            cargo_toml.contains(required),
            "workspace manifest should encode the current Rust floor and Burn line: {required}"
        );
    }
    assert!(
        rust_workflow.contains("MSRV: \"1.92\""),
        "GitHub Actions MSRV should satisfy Burn/CubeCL's Rust floor"
    );
    assert!(
        rust_workflow.contains("command: check advisories bans licenses sources")
            && rust_workflow.contains("arguments: --all-features"),
        "cargo-deny CI should audit advisories and all optional backend dependency licenses"
    );
    assert!(
        dockerfile.contains("ARG RUST_IMAGE=\"rust:1.92.0-bookworm@sha256:"),
        "Docker release build should satisfy Burn/CubeCL's Rust floor"
    );
    assert!(
        pre_commit.contains("additional_dependencies: [\"setuptools<82\"]"),
        "beautysh should install setuptools so pkg_resources is available"
    );
    assert!(
        pre_commit.contains("\"crate,ratatui,ot,ser,bu,ths,implementors\""),
        "codespell should ignore domain terms plus the code identifiers and rustdoc convention added 2026-08-17"
    );
    assert!(
        pre_commit.contains("exclude: (Cargo\\.lock|\\.snap$)"),
        "codespell must not spell-edit rendered TUI snapshot fixtures"
    );
    for required in [
        "[tool.isort]",
        "known_third_party = [\"gymnasium\", \"numpy\", \"pytest\"]",
        "known_first_party = [\"gymnasium_rs\"]",
    ] {
        assert!(
            pyproject.contains(required),
            "isort should not infer import sections from Rust crate directories: {required}"
        );
    }
    assert!(
        deny_toml.contains("unmaintained = \"all\""),
        "cargo-deny expects an unmaintained advisory scope, not the old lint level"
    );
    for license in ["\"CC0-1.0\"", "\"Zlib\""] {
        assert!(
            deny_toml.contains(license),
            "cargo-deny should allow all-features Burn transitive license: {license}"
        );
    }
    for removed_key in [
        "unmaintained = \"warn\"",
        "notice =",
        "unsound =",
        "vulnerability =",
        "allow-osi-fsf-free",
        "copyleft =",
        "unlicensed =",
        "private = { ignore = true }",
    ] {
        assert!(
            !deny_toml.contains(removed_key),
            "cargo-deny config should not keep removed 0.18 key: {removed_key}"
        );
    }
    assert!(
        deny_toml.contains("[graph]") && deny_toml.contains("[licenses.private]"),
        "cargo-deny config should use 0.18 graph and private-license sections"
    );
}

#[test]
fn pre_commit_dependency_hooks_require_the_committed_lockfile() {
    let root = workspace_root();
    let pre_commit = std::fs::read_to_string(root.join(".pre-commit-config.yaml"))
        .expect("pre-commit config should exist");

    for hook in [
        "cargo-clippy",
        "cargo-check",
        "cargo-test",
        "cargo-test-doc",
        "cargo-doc",
        "cargo-miri-test",
        "cargo-miri-run",
    ] {
        let marker = format!("      - id: {hook}");
        let hook_block = pre_commit
            .split_once(&marker)
            .map(|(_, rest)| rest)
            .and_then(|rest| rest.split_once("\n      - id:"))
            .map_or_else(
                || panic!("pre-commit config should define the {hook} hook"),
                |(block, _)| block,
            );
        assert!(
            hook_block.contains("\"--locked\"")
                || (hook == "cargo-test"
                    && hook_block.contains("cargo_test_hook.py")
                    && hook_block.contains("\"--locked\"")),
            "pre-commit {hook} hook must require the committed Cargo.lock"
        );
    }

    let cargo_update = pre_commit
        .split_once("      - id: cargo-update")
        .and_then(|(_, rest)| rest.split_once("\n      - id:"))
        .map(|(block, _)| block)
        .expect("pre-commit config should retain the intentional cargo-update hook");
    assert!(
        !cargo_update.contains("--locked"),
        "cargo-update must remain the intentional lockfile-updating exception"
    );
}

#[test]
fn deny_graph_targets_cover_documented_release_wheels() {
    let root = workspace_root();
    let deny_toml =
        std::fs::read_to_string(root.join("deny.toml")).expect("deny.toml should exist");
    let python_workflow =
        std::fs::read_to_string(root.join(".github/workflows/python.yml")).unwrap();
    let graph = deny_toml
        .split_once("[graph]\n")
        .expect("deny.toml should define graph targets")
        .1
        .split_once("\n\n# Considered")
        .expect("deny.toml graph section should end before policy sections")
        .0;
    let configured: Vec<&str> = graph
        .lines()
        .filter_map(|line| {
            let (_, value) = line.split_once("triple = \"")?;
            Some(value.split_once('\"')?.0)
        })
        .collect();
    let expected = [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "x86_64-unknown-linux-gnu",
        "x86_64-unknown-linux-musl",
    ];
    assert_eq!(
        configured, expected,
        "deny graph targets must stay explicit and ordered with the supported target set"
    );

    for (workflow_marker, target) in [
        ("--target linux-x86_64", "x86_64-unknown-linux-gnu"),
        ("--target windows-x86_64", "x86_64-pc-windows-msvc"),
        ("smoke_target: macos-x86_64", "x86_64-apple-darwin"),
        ("smoke_target: macos-aarch64", "aarch64-apple-darwin"),
    ] {
        assert!(
            python_workflow.contains(workflow_marker),
            "Python release workflow should retain the documented wheel target: {workflow_marker}"
        );
        assert!(
            configured.contains(&target),
            "deny graph should include the wheel target {target}"
        );
    }
}

#[test]
fn python_bridge_dependencies_track_current_pair() {
    let root = workspace_root();
    let cargo_toml = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();

    assert!(
        cargo_toml.contains("pyo3 = { version = \"0.29.0\""),
        "workspace PyO3 dependency should track the current release-gate line"
    );
    assert!(
        cargo_toml.contains("numpy = { version = \"0.29.0\""),
        "workspace Rust NumPy dependency should track the current PyO3-compatible release line"
    );
}

#[test]
fn arrow_dependencies_track_current_release_line() {
    let root = workspace_root();
    let cargo_toml = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();

    for package in ["arrow-array", "arrow-ipc", "arrow-schema"] {
        let expected = format!("{package} = {{ version = \"59.0.0\"");
        assert!(
            cargo_toml.contains(&expected),
            "workspace {package} dependency should track the current Arrow release line"
        );
    }
}
