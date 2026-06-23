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
            "gymnasium_derive/Cargo.toml",
            "Procedural derive macros for gymnasium_rs traits",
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
