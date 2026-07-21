use std::path::PathBuf;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("gymnasium_cli should live under the workspace root")
        .to_owned()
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
        rust_workflow.contains("command: check bans licenses sources")
            && rust_workflow.contains("arguments: --all-features"),
        "cargo-deny CI should audit all optional backend dependency licenses"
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
        "cargo-deny 0.18 expects an unmaintained advisory scope, not the old lint level"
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
            "gymnasium_core/Cargo.toml",
            "Core environment, space, vector, dataset, and backend APIs for gymnasium_rs",
        ),
        (
            "gymnasium_envs/Cargo.toml",
            "Native Rust environments for gymnasium_rs",
        ),
        (
            "gymnasium_sys/Cargo.toml",
            "Generated PyO3 bindings for selected Gymnasium registration APIs",
        ),
        (
            "gymnasium_cli/Cargo.toml",
            "Command-line tools for gymnasium_rs environments and datasets",
        ),
        (
            "gymnasium_py/Cargo.toml",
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
        pyproject.contains("manifest-path = \"gymnasium_py/Cargo.toml\""),
        "maturin should build the gymnasium_py extension crate"
    );
    assert!(
        pyproject.contains("features = [\"python\", \"envs\", \"pyo3/extension-module\"]"),
        "maturin should build the Python package with envs and extension-module features"
    );
    assert!(
        pyproject.contains("python-source = \"gymnasium_py/python\""),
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
    // (facade), cli.
    let publish_order = [
        "--package ${{ env.SYS_LIB_PACKAGE_NAME }}",
        "--package ${{ env.CORE_LIB_PACKAGE_NAME }}",
        "--package ${{ env.ENVS_LIB_PACKAGE_NAME }}",
        "--package ${{ env.LIB_PACKAGE_NAME }}",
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
        "publish steps should run in dependency order sys, core, envs, gymnasium, cli: {indices:?}"
    );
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
