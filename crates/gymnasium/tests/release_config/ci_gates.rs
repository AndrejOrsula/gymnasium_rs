//! Owned policy: CI workflow gate composition — supported feature profiles,
//! publish ordering, provenance provisioning, and the Docker truth table.

use crate::workspace_root;

#[test]
fn rust_ci_checks_gymnasium_tui_supported_profiles() {
    let root = workspace_root();
    let workflow = std::fs::read_to_string(root.join(".github/workflows/rust.yml")).unwrap();

    for required in [
        "TUI_LIB_PACKAGE_NAME: gymnasium_tui",
        "cargo check -p ${{ env.TUI_LIB_PACKAGE_NAME }} --all-targets --verbose",
        "cargo check -p ${{ env.TUI_LIB_PACKAGE_NAME }} --no-default-features --all-targets --verbose",
        "cargo check -p ${{ env.TUI_LIB_PACKAGE_NAME }} --no-default-features --features runner --all-targets --verbose",
        "cargo check -p ${{ env.TUI_LIB_PACKAGE_NAME }} --no-default-features --features graphics --all-targets --verbose",
        "cargo test -p ${{ env.CORE_LIB_PACKAGE_NAME }} --no-default-features --features dataset --lib jsonl_reader --verbose",
        "cargo test -p gymnasium_cli --no-default-features --features ratatui,dataset watch --verbose",
        "cargo test -p gymnasium_cli --no-default-features --features ratatui,dataset,arrow watch --verbose",
        "cargo test -p gymnasium_cli --no-default-features --features dataset watch_requires_precise --verbose",
        "cargo test -p gymnasium_cli --no-default-features --features ratatui watch_requires_precise --verbose",
    ] {
        assert!(
            workflow.contains(required),
            "Rust CI should check each supported gymnasium_tui profile: {required}"
        );
    }
}

#[test]
fn publish_job_publishes_crates_in_dependency_order() {
    let root = workspace_root();
    let workflow = std::fs::read_to_string(root.join(".github/workflows/rust.yml")).unwrap();
    let propagation_script =
        std::fs::read_to_string(root.join(".github/scripts/wait-for-crate.sh"))
            .expect("registry propagation script should exist");

    assert!(
        workflow.contains("Publish crate (envs library)"),
        "publish job should publish gymnasium_envs before the gymnasium facade crate"
    );
    assert!(
        workflow.contains("--package ${{ env.ENVS_LIB_PACKAGE_NAME }}"),
        "publish job should publish gymnasium_envs via ENVS_LIB_PACKAGE_NAME"
    );

    // crates.io requires every path/version dependency to already be published,
    // so the publish steps must run in dependency order: sys, core, envs, gymnasium
    // (facade), tui, cli.
    let publish_order = [
        "--package ${{ env.SYS_LIB_PACKAGE_NAME }}",
        "--package ${{ env.CORE_LIB_PACKAGE_NAME }}",
        "--package ${{ env.ENVS_LIB_PACKAGE_NAME }}",
        "--package ${{ env.LIB_PACKAGE_NAME }}",
        "--package ${{ env.TUI_LIB_PACKAGE_NAME }}",
        "--package ${{ env.CLI_PACKAGE_NAME }}",
    ];

    let indices: Vec<usize> = publish_order
        .iter()
        .map(|needle| {
            workflow
                .find(needle)
                .unwrap_or_else(|| panic!("publish job should contain a step publishing {needle}"))
        })
        .collect();

    assert!(
        indices.windows(2).all(|pair| pair[0] < pair[1]),
        "publish steps should run in dependency order sys, core, envs, gymnasium, tui, cli: {indices:?}"
    );

    assert!(
        !workflow.contains("cargo publish --no-verify"),
        "release publication must retain Cargo's package verification"
    );
    for pair in publish_order.windows(2) {
        let current_package = pair[0]
            .strip_prefix("--package ")
            .expect("publish assertion should start with --package");
        let wait = format!("wait-for-crate.sh \"{current_package}\"");
        let wait_index = workflow
            .find(&wait)
            .unwrap_or_else(|| panic!("publish job should wait for {current_package}"));
        let current_index = workflow.find(pair[0]).unwrap();
        let next_index = workflow.find(pair[1]).unwrap();
        assert!(
            current_index < wait_index && wait_index < next_index,
            "publish job must wait for {current_package} before publishing {}",
            pair[1]
        );
    }

    for required in [
        "cargo metadata --no-deps --format-version 1",
        "cargo info \"${crate_name}@${crate_version}\" --registry crates-io",
        "attempts=\"${2:-30}\"",
        "delay_seconds=\"${3:-10}\"",
        "did not propagate",
        "exit 1",
    ] {
        assert!(
            propagation_script.contains(required),
            "registry propagation script should contain {required}"
        );
    }
}

#[test]
fn rust_ci_provisions_the_pinned_generator_and_requests_the_provenance_gate() {
    let root = workspace_root();
    let workflow = std::fs::read_to_string(root.join(".github/workflows/rust.yml")).unwrap();

    for required in [
        "crates/gymnasium_sys/generated/pyo3_bindgen_commit.txt",
        "repository: AndrejOrsula/pyo3_bindgen",
        "ref: ${{ steps.generator_pin.outputs.revision }}",
        "PYO3_BINDGEN_MANIFEST_DIR: ${{ github.workspace }}/pyo3_bindgen_pinned/Cargo.toml",
        "GYMNASIUM_RS_CHECK_GENERATED_SYS=1 cargo test -p ${{ env.SYS_LIB_PACKAGE_NAME }} --features python",
        "--example generate_registration --features python -- --check",
    ] {
        assert!(
            workflow.contains(required),
            "rust CI must provision the pinned pyo3_bindgen generator and run the unified \
             provenance gate against it (missing inputs fail, nothing skips): {required}"
        );
    }

    // The gate is its own job rather than trailing steps in the toolchain matrix, so one
    // expected provenance failure no longer reds every toolchain job and those jobs stay
    // eligible as required status checks. The release must still wait for it, or
    // publishing would stop requiring the generated bindings to be current.
    assert!(
        workflow.contains("\n  provenance:"),
        "the provenance gate should be its own job, not steps inside the toolchain matrix"
    );
    let publish = workflow
        .split_once("\n  publish:")
        .expect("rust CI should define a publish job")
        .1;
    for required in ["- cargo", "- deny", "- provenance"] {
        assert!(
            publish.contains(required),
            "the publish job must wait for the `{required}` job so a release cannot skip it"
        );
    }
}

#[test]
fn rust_ci_runs_the_declared_gymnasium_py_feature_profiles() {
    let root = workspace_root();
    let workflow = std::fs::read_to_string(root.join(".github/workflows/rust.yml")).unwrap();
    for required in [
        "cargo test -p ${{ env.PYTHON_PACKAGE_NAME }} --features python --all-targets",
        "cargo test -p ${{ env.PYTHON_PACKAGE_NAME }} --no-default-features --features envs --all-targets",
    ] {
        assert!(
            workflow.contains(required),
            "rust CI must run the declared gymnasium_py feature profiles, including the \
             standalone `envs` implication proof: {required}"
        );
    }
}

#[test]
fn docker_ci_runs_the_image_resolution_truth_table() {
    let root = workspace_root();
    let workflow = std::fs::read_to_string(root.join(".github/workflows/docker.yml")).unwrap();
    assert!(
        workflow.contains("bash .docker/test_image_resolution.bash"),
        "Docker CI must exercise the local-or-remote image-resolution truth table"
    );
    let run_script = std::fs::read_to_string(root.join(".docker/run.bash")).unwrap();
    assert!(
        run_script.contains("source \"${SCRIPT_DIR}/image_resolution.bash\"")
            && run_script.contains("resolve_image_name"),
        ".docker/run.bash must resolve images through the tested policy function"
    );
}
