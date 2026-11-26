//! Owned policy: toolchain floors and dependency/action pin families stay
//! consistent across the workspace manifest, CI workflows, Docker, and
//! pre-commit configuration.

use std::fs;

fn assert_workflow_runs_on_default_branch(name: &str, workflow: &str) {
    assert!(
        workflow.contains("push:") && workflow.contains("branches:"),
        "{name} workflow should list its push branches explicitly"
    );
    assert!(
        workflow.lines().any(|line| line.trim() == "- dev"),
        "{name} workflow should run on the repository default branch `dev`"
    );
    assert!(
        workflow.lines().any(|line| line.trim() == "pull_request:"),
        "{name} workflow should retain pull request checks"
    );
}

#[test]
fn docker_defaults_follow_workspace_release_policy() {
    let root = crate::workspace_root();
    let cargo_toml =
        fs::read_to_string(root.join("Cargo.toml")).expect("Cargo.toml should be readable");
    let workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let dockerfile =
        fs::read_to_string(root.join("Dockerfile")).expect("Dockerfile should be readable");

    let rust_version = crate::quoted_value(&cargo_toml, "rust-version");
    let ci_msrv = crate::quoted_value(&workflow, "MSRV");
    let ci_python = crate::quoted_value(&workflow, "PYTHON_VERSION");
    let ci_gymnasium = crate::quoted_value(&workflow, "GYMNASIUM_VERSION");
    let rust_image = crate::docker_arg(&dockerfile, "RUST_IMAGE");
    let python_image = crate::docker_arg(&dockerfile, "PYTHON_IMAGE");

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
        crate::docker_arg(&dockerfile, "GYMNASIUM_VERSION"),
        ci_gymnasium,
        "Docker Gymnasium default should match the GitHub Actions Python package test"
    );
}

#[test]
fn github_action_pins_track_current_release_gate_lines() {
    let root = crate::workspace_root();
    let rust_workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let python_workflow = fs::read_to_string(root.join(".github/workflows/python.yml"))
        .expect(".github/workflows/python.yml should be readable");
    let pre_commit_workflow = fs::read_to_string(root.join(".github/workflows/pre-commit.yml"))
        .expect(".github/workflows/pre-commit.yml should be readable");
    let docker_workflow = fs::read_to_string(root.join(".github/workflows/docker.yml"))
        .expect(".github/workflows/docker.yml should be readable");
    let dependabot_workflow = fs::read_to_string(root.join(".github/workflows/dependabot.yml"))
        .expect(".github/workflows/dependabot.yml should be readable");

    let setup_python_pins = [&rust_workflow, &python_workflow, &pre_commit_workflow]
        .into_iter()
        .map(|workflow| {
            workflow
                .matches("actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0")
                .count()
        })
        .sum::<usize>();
    assert_eq!(
        setup_python_pins, 9,
        "all Python setup steps should use the current major version"
    );

    for workflow in [&rust_workflow, &python_workflow, &pre_commit_workflow] {
        assert!(
            !workflow.contains("actions/setup-python@v6"),
            "stale setup-python v6 pins should not remain in checked-in workflows"
        );
    }
    assert!(
        python_workflow.contains("dtolnay/rust-toolchain@39008827e6b4319a349e9a42dfc90579dd25f1ca"),
        "Python Rust-dependent jobs should use the repository's pinned stable toolchain action"
    );
    for (name, workflow) in [
        ("Rust", &rust_workflow),
        ("Python", &python_workflow),
        ("pre-commit", &pre_commit_workflow),
    ] {
        assert_workflow_runs_on_default_branch(name, workflow);
    }
    assert!(
        docker_workflow.contains("  push:\n    branches:\n      - main"),
        "Docker workflow should build on pushes to the release branch `main`"
    );
    assert!(
        docker_workflow.contains("  release:\n    types: [published]"),
        "Docker workflow should build for published releases"
    );
    assert!(
        docker_workflow.contains("  workflow_dispatch:"),
        "Docker workflow should support manual builds"
    );

    assert!(
        docker_workflow
            .contains("docker/build-push-action@c3c9e263c25d99ce0380d002d59b67737d91b0dc # v7.4.0",),
        "Docker workflow should use the current build-push-action major"
    );
    assert!(
        !docker_workflow.contains("docker/build-push-action@v6"),
        "stale docker/build-push-action v6 pin should not remain"
    );

    let workflows = [
        rust_workflow.as_str(),
        python_workflow.as_str(),
        pre_commit_workflow.as_str(),
        docker_workflow.as_str(),
        dependabot_workflow.as_str(),
    ];
    for workflow in workflows {
        for line in workflow.lines().filter(|line| line.contains("uses:")) {
            let reference = line
                .split_once('@')
                .and_then(|(_, value)| value.split_whitespace().next())
                .expect("workflow action should have an @ reference");
            assert_eq!(
                reference.len(),
                40,
                "workflow actions must use immutable commit refs: {line}"
            );
            assert!(
                reference.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "workflow action ref must be a hexadecimal commit: {line}"
            );
        }
    }
}

#[test]
fn remote_ci_tooling_matches_current_dependency_floor() {
    let root = crate::workspace_root();
    let cargo_toml =
        fs::read_to_string(root.join("Cargo.toml")).expect("Cargo.toml should be readable");
    let rust_workflow = fs::read_to_string(root.join(".github/workflows/rust.yml"))
        .expect(".github/workflows/rust.yml should be readable");
    let dockerfile =
        fs::read_to_string(root.join("Dockerfile")).expect("Dockerfile should be readable");
    let deny_toml = fs::read_to_string(root.join("deny.toml")).expect("deny.toml should exist");
    let pyproject =
        fs::read_to_string(root.join("pyproject.toml")).expect("pyproject.toml should exist");
    let pre_commit = fs::read_to_string(root.join(".pre-commit-config.yaml"))
        .expect("pre-commit config should exist");

    for required in [
        "rust-version = \"1.95\"",
        "burn = { version = \"0.22.1\"",
        "cubecl = { version = \"0.11.4\"",
    ] {
        assert!(
            cargo_toml.contains(required),
            "workspace manifest should encode the current Rust floor and Burn line: {required}"
        );
    }
    assert!(
        rust_workflow.contains("MSRV: \"1.95\""),
        "GitHub Actions MSRV should satisfy Burn/CubeCL's Rust floor"
    );
    assert!(
        rust_workflow
            .contains("cargo deny --all-features --locked check advisories bans licenses sources"),
        "cargo-deny CI should audit advisories and all optional backend dependency licenses"
    );
    assert!(
        dockerfile.contains("ARG RUST_IMAGE=\"rust:1.95.0-bookworm@sha256:"),
        "Docker release build should satisfy Burn/CubeCL's Rust floor"
    );
    assert!(
        pre_commit.contains(
            "\"crate,ratatui,ot,ser,bu,ths,implementors,reacher,disjointness,tru,fals,statics\""
        ),
        "codespell should ignore domain terms, code identifiers, the rustdoc convention and the truncated JSON literals in scan fixtures"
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
    let root = crate::workspace_root();
    let pre_commit = fs::read_to_string(root.join(".pre-commit-config.yaml"))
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
    let root = crate::workspace_root();
    let deny_toml = fs::read_to_string(root.join("deny.toml")).expect("deny.toml should exist");
    let python_workflow = fs::read_to_string(root.join(".github/workflows/python.yml"))
        .expect(".github/workflows/python.yml should be readable");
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
    let root = crate::workspace_root();
    let cargo_toml =
        fs::read_to_string(root.join("Cargo.toml")).expect("Cargo.toml should be readable");

    assert!(
        cargo_toml.contains("pyo3 = { version = \"0.30.1\""),
        "workspace PyO3 dependency should track the current compatible version"
    );
    assert!(
        cargo_toml.contains("numpy = { version = \"0.30.0\""),
        "workspace Rust NumPy dependency should track the current PyO3-compatible release line"
    );
}

#[test]
fn arrow_dependencies_preserve_recording_compatibility() {
    let root = crate::workspace_root();
    let cargo_toml =
        fs::read_to_string(root.join("Cargo.toml")).expect("Cargo.toml should be readable");

    for (package, version) in [
        ("arrow-array", "60.2.0"),
        ("arrow-ipc", "=60.0.0"),
        ("arrow-schema", "60.2.0"),
    ] {
        let expected = format!("{package} = {{ version = \"{version}\"");
        assert!(
            cargo_toml.contains(&expected),
            "workspace {package} dependency should use the qualified version {version}"
        );
    }
}
