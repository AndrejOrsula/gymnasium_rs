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
