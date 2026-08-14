use std::path::PathBuf;

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .ancestors()
        .find(|candidate| {
            std::fs::read_to_string(candidate.join("Cargo.toml"))
                .is_ok_and(|manifest| manifest.lines().any(|line| line.trim() == "[workspace]"))
        })
        .expect("gymnasium_cli should live inside a Cargo workspace")
        .to_owned()
}

#[test]
fn workspace_packages_live_under_crates_directory() {
    let root = workspace_root();
    let workspace_manifest = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();

    for package in [
        "gymnasium",
        "gymnasium_cli",
        "gymnasium_core",
        "gymnasium_envs",
        "gymnasium_py",
        "gymnasium_sys",
        "gymnasium_tui",
    ] {
        let member = format!("crates/{package}");
        assert!(
            root.join(&member).join("Cargo.toml").is_file(),
            "{package} should live at {member}"
        );
        assert!(
            !root.join(package).exists(),
            "{package} should not remain at the workspace root"
        );
        assert!(
            workspace_manifest
                .lines()
                .any(|line| line.trim() == format!("\"{member}\",")),
            "{member} should be an explicit workspace member"
        );
    }

    assert!(
        root.join("crates/README.md").is_file(),
        "crates directory should document package responsibilities"
    );
}

fn quoted_value(contents: &str, key: &str) -> String {
    let cargo_prefix = format!("{key} = \"");
    let yaml_prefix = format!("{key}: \"");
    contents
        .lines()
        .find_map(|line| {
            let line = line.trim();
            let value = line
                .strip_prefix(&cargo_prefix)
                .or_else(|| line.strip_prefix(&yaml_prefix))?;
            Some(value.trim_end_matches('"').to_owned())
        })
        .unwrap_or_else(|| panic!("{key} should be configured"))
}

fn docker_arg(contents: &str, key: &str) -> String {
    let prefix = format!("ARG {key}=\"");
    contents
        .lines()
        .find_map(|line| {
            let value = line.trim().strip_prefix(&prefix)?;
            Some(value.trim_end_matches('"').to_owned())
        })
        .unwrap_or_else(|| panic!("{key} should be configured"))
}

fn normalize_whitespace(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn docker_defaults_follow_workspace_release_policy() {
    let root = workspace_root();
    let cargo_toml = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let workflow = std::fs::read_to_string(root.join(".github/workflows/rust.yml")).unwrap();
    let dockerfile = std::fs::read_to_string(root.join("Dockerfile")).unwrap();

    let rust_version = quoted_value(&cargo_toml, "rust-version");
    let ci_msrv = quoted_value(&workflow, "MSRV");
    let ci_gymnasium = quoted_value(&workflow, "GYMNASIUM_VERSION");

    assert_eq!(
        docker_arg(&dockerfile, "RUST_VERSION"),
        rust_version,
        "Docker MSRV should match the workspace rust-version"
    );
    assert_eq!(
        docker_arg(&dockerfile, "RUST_VERSION"),
        ci_msrv,
        "Docker MSRV should match the GitHub Actions release gate"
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
        dockerfile.contains("ARG RUST_VERSION=\"1.92\""),
        "Docker release build should satisfy Burn/CubeCL's Rust floor"
    );
    assert!(
        pre_commit.contains("additional_dependencies: [\"setuptools<82\"]"),
        "beautysh should install setuptools so pkg_resources is available"
    );
    assert!(
        pre_commit.contains("\"crate,ratatui,ot\""),
        "codespell should ignore crate, ratatui, and OT domain terms"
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
fn crate_descriptions_are_publish_specific() {
    let root = workspace_root();

    for (manifest, description) in [
        (
            "crates/gymnasium_core/Cargo.toml",
            "Core environment, space, vector, dataset, and backend APIs for gymnasium_rs",
        ),
        (
            "crates/gymnasium_envs/Cargo.toml",
            "Native Rust environments for gymnasium_rs",
        ),
        (
            "crates/gymnasium_sys/Cargo.toml",
            "Generated PyO3 bindings for selected Gymnasium registration APIs",
        ),
        (
            "crates/gymnasium_tui/Cargo.toml",
            "Ratatui widgets and terminal runners for gymnasium_rs",
        ),
        (
            "crates/gymnasium_cli/Cargo.toml",
            "Command-line tools for gymnasium_rs environments and datasets",
        ),
        (
            "crates/gymnasium_py/Cargo.toml",
            "Python extension module for Rust-backed gymnasium_rs environments",
        ),
    ] {
        let contents = std::fs::read_to_string(root.join(manifest)).expect("manifest should exist");
        let expected = format!("description = \"{description}\"");
        assert!(
            contents.contains(&expected),
            "{manifest} should use a publish-specific description"
        );
    }
}

#[test]
fn gymnasium_tui_manifest_matches_supported_feature_policy() {
    let root = workspace_root();
    let cargo_toml = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let tui_manifest = std::fs::read_to_string(root.join("crates/gymnasium_tui/Cargo.toml"))
        .expect("gymnasium_tui manifest should exist");

    assert!(
        cargo_toml
            .lines()
            .any(|line| line.trim() == "\"crates/gymnasium_tui\","),
        "gymnasium_tui should be an explicit workspace member"
    );
    for required in [
        "gymnasium_tui = { path = \"crates/gymnasium_tui\", version = \"0.1.0\", default-features = false }",
        "image = { version = \"0.25\", default-features = false }",
        "ratatui-core = { version = \"0.1\" }",
        "ratatui-image = { version = \"11\", default-features = false }",
        "ratatui-widgets = { version = \"0.3\" }",
        "insta = { version = \"1.48.0\" }",
    ] {
        assert!(
            cargo_toml.contains(required),
            "workspace manifest should configure gymnasium_tui dependency policy: {required}"
        );
    }

    for required in [
        "name = \"gymnasium_tui\"",
        "description = \"Ratatui widgets and terminal runners for gymnasium_rs\"",
        "license.workspace = true",
        "rust-version.workspace = true",
        "gymnasium = { workspace = true, default-features = false }",
        "image.workspace = true",
        "ratatui = { workspace = true, optional = true, features = [\"crossterm\"] }",
        "ratatui-core = { workspace = true }",
        "ratatui-image = { workspace = true, optional = true, features = [\"crossterm\"] }",
        "ratatui-widgets = { workspace = true }",
        "thiserror = { workspace = true }",
        "insta = { workspace = true }",
        "default = [\"envs\"]",
        "envs = [\"gymnasium/envs\"]",
        "graphics = [\"runner\", \"dep:ratatui-image\"]",
        "runner = [\"dep:ratatui\"]",
        "[package.metadata.docs.rs]",
        "all-features = true",
    ] {
        assert!(
            tui_manifest.contains(required),
            "gymnasium_tui manifest should encode package/dependency/feature policy: {required}"
        );
    }
}

#[test]
fn cli_owns_optional_tui_routing_and_legacy_ratatui_surfaces_are_removed() {
    let root = workspace_root();
    let workspace_manifest = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let cli_manifest =
        std::fs::read_to_string(root.join("crates/gymnasium_cli/Cargo.toml")).unwrap();

    for required in [
        "gymnasium_tui = { workspace = true, optional = true, default-features = false }",
        "ratatui = [\"envs\", \"dep:gymnasium_tui\", \"gymnasium_tui/envs\", \"gymnasium_tui/runner\"]",
        "serde_json = { workspace = true, optional = true }",
        "dataset = [\"envs\", \"dep:serde\", \"dep:serde_json\", \"gymnasium/dataset\"]",
        "sha2 = { workspace = true }",
    ] {
        assert!(
            cli_manifest.contains(required),
            "CLI manifest should encode atomic TUI routing: {required}"
        );
    }
    assert!(
        !cli_manifest.contains(
            "ratatui = { workspace = true, optional = true, features = [\"crossterm\"] }"
        ),
        "CLI should not depend directly on Ratatui"
    );
    assert!(
        workspace_manifest.contains("sha2 = { version = \"0.10.9\" }"),
        "workspace should own the CLI fixture hash dependency version"
    );

    for manifest in [
        "crates/gymnasium_core/Cargo.toml",
        "crates/gymnasium_envs/Cargo.toml",
        "crates/gymnasium/Cargo.toml",
    ] {
        let contents = std::fs::read_to_string(root.join(manifest)).unwrap();
        assert!(
            !contents.contains("ratatui"),
            "{manifest} must not retain legacy Ratatui dependencies or features"
        );
    }

    let envs_lib = std::fs::read_to_string(root.join("crates/gymnasium_envs/src/lib.rs")).unwrap();
    assert!(
        !envs_lib.contains("pub mod ratatui"),
        "gymnasium_envs must not export the removed Ratatui module"
    );
    assert!(
        !root.join("crates/gymnasium_envs/src/ratatui.rs").exists(),
        "legacy gymnasium_envs Ratatui module must be deleted"
    );
}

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
fn python_project_metadata_matches_release_target() {
    let root = workspace_root();
    let pyproject =
        std::fs::read_to_string(root.join("pyproject.toml")).expect("pyproject.toml should exist");
    let cargo_toml = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();

    assert_eq!(
        quoted_value(&cargo_toml, "version"),
        "0.1.0",
        "workspace package version should match the 0.1 release target"
    );
    assert!(
        pyproject.contains("name = \"gymnasium_rs\""),
        "Python package name should match the import/package release target"
    );
    assert!(
        pyproject.contains("dynamic = [\"version\"]"),
        "pyproject.toml should declare that the wheel version is provided by Cargo metadata"
    );
    assert!(
        pyproject.contains("requires-python = \">=3.10\""),
        "Python package should keep the documented CPython support floor"
    );
    assert!(
        pyproject.contains("dependencies = [\"gymnasium>=1.3.0,<2.0\"]"),
        "Python package should keep the current Gymnasium compatibility bound"
    );
    assert!(
        pyproject.contains("manifest-path = \"crates/gymnasium_py/Cargo.toml\""),
        "maturin should build the gymnasium_py extension crate"
    );
    assert!(
        pyproject.contains("features = [\"python\", \"envs\", \"pyo3/extension-module\"]"),
        "maturin should build the Python package with envs and extension-module features"
    );
    assert!(
        pyproject.contains("python-source = \"crates/gymnasium_py/python\""),
        "maturin should include the checked-in Python package sources"
    );
    assert!(
        pyproject.contains("\"Topic :: Scientific/Engineering :: Artificial Intelligence\""),
        "pyproject.toml classifiers should use the PyPI-required `Topic ::` prefix"
    );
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

#[test]
fn readme_documents_python_backend_selection() {
    let root = workspace_root();
    let readme = std::fs::read_to_string(root.join("README.md")).expect("README.md should exist");
    let readme = normalize_whitespace(&readme);

    for required in [
        "PythonEnv",
        "PythonDiscreteActionEnv",
        "Box action",
        "Discrete action",
        "without the Rust NumPy feature",
        "NumPy array tensors",
    ] {
        assert!(
            readme.contains(required),
            "README backend section should document {required}"
        );
    }
}

#[test]
fn generated_gymnasium_pin_matches_ci_and_docker_inputs() {
    let root = workspace_root();
    let pin = std::fs::read_to_string(
        root.join("crates/gymnasium_sys/generated/gymnasium_package_version.txt"),
    )
    .expect("the committed Gymnasium generation pin should exist")
    .trim()
    .to_string();
    assert!(
        !pin.is_empty(),
        "the committed Gymnasium generation pin should not be empty"
    );

    let workflow = std::fs::read_to_string(root.join(".github/workflows/rust.yml")).unwrap();
    let dockerfile = std::fs::read_to_string(root.join("Dockerfile")).unwrap();
    assert_eq!(
        quoted_value(&workflow, "GYMNASIUM_VERSION"),
        pin,
        "CI must install exactly the committed Gymnasium generation pin (generation-time \
         provenance is exact-pin; the pyproject.toml range is a separate runtime claim)"
    );
    assert_eq!(
        docker_arg(&dockerfile, "GYMNASIUM_VERSION"),
        pin,
        "the Docker image must install exactly the committed Gymnasium generation pin"
    );
}

#[test]
fn generated_sys_directory_contains_only_generator_owned_artifacts() {
    let root = workspace_root();
    let generated = root.join("crates/gymnasium_sys/generated");
    let mut actual = std::fs::read_dir(&generated)
        .expect("gymnasium_sys generated directory should exist")
        .map(|entry| {
            entry
                .expect("generated directory entry should be readable")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect::<Vec<_>>();
    actual.sort();

    assert_eq!(
        actual,
        vec![
            "gymnasium_envs_registration.report.json",
            "gymnasium_envs_registration.rs",
            "gymnasium_package_version.txt",
            "pyo3_bindgen_commit.txt",
        ],
        "hand-maintained documentation belongs outside the generated artifact directory"
    );
    assert!(
        root.join("crates/gymnasium_sys/README.md").is_file(),
        "gymnasium_sys generation documentation should remain crate-local"
    );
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
