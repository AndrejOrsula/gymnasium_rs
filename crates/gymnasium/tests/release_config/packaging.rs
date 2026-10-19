//! Owned policy: workspace layout, per-crate manifest/publish metadata, and
//! Python package metadata match the release target.

use crate::{quoted_value, workspace_root};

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
        root.join("README.md").is_file(),
        "workspace README should document package responsibilities"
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
        "default = []",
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
        workspace_manifest.contains("sha2 = { version = \"0.11.0\" }"),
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
        pyproject.contains("requires = [\"maturin>=1.13.1,<2.0\"]"),
        "the build backend floor should include maturin 1.13.1's abi3 wheel-tag fix"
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
        pyproject.contains("\"gymnasium>=1.3.0,<2.0\""),
        "Python package should keep the current Gymnasium compatibility bound"
    );
    assert!(
        pyproject.contains("\"numpy>=2.0\""),
        "Python package should declare the NumPy 2 floor that CI and Docker exercise"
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
fn source_artifacts_exclude_repository_policy_tests() {
    let root = workspace_root();
    let facade_manifest =
        std::fs::read_to_string(root.join("crates/gymnasium/Cargo.toml")).unwrap();
    let pyproject = std::fs::read_to_string(root.join("pyproject.toml")).unwrap();

    assert!(
        facade_manifest.contains("exclude = [\"tests/release_config/**\"]"),
        "published gymnasium package should omit the repository-only release-policy suite"
    );
    assert!(
        pyproject.contains("\"crates/gymnasium/tests/release_config/**\""),
        "Git sdist should omit the repository-only release-policy suite"
    );
    for excluded in [
        "\".devcontainer/**\"",
        "\".docker/**\"",
        "\".github/workflows/**\"",
        "\"web/**\"",
    ] {
        assert!(
            pyproject.contains(excluded),
            "Git sdist should omit repository-only content matching {excluded}"
        );
    }
}

#[test]
fn manifest_versions_match_release_target() {
    let root = workspace_root();
    let cargo_toml = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let readme = std::fs::read_to_string(root.join("README.md")).expect("README.md should exist");

    let release_version = "0.1.0";

    assert_eq!(
        quoted_value(&cargo_toml, "version"),
        release_version,
        "workspace package version should match the 0.1 release target"
    );

    for package in [
        "gymnasium",
        "gymnasium_core",
        "gymnasium_envs",
        "gymnasium_sys",
    ] {
        let dependency_version =
            format!("{package} = {{ path = \"crates/{package}\", version = \"{release_version}\"");
        assert!(
            cargo_toml.contains(&dependency_version),
            "workspace dependency {package} should require {release_version}"
        );
    }

    assert!(
        readme.contains("gymnasium = \"0.1\""),
        "README install snippet should match the 0.1 release line"
    );
}

/// Returns the lines of one `[section]` of a manifest, up to the next section header.
fn manifest_section<'a>(manifest: &'a str, header: &str) -> Vec<&'a str> {
    manifest
        .lines()
        .skip_while(|line| line.trim() != header)
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .collect()
}

#[test]
fn docs_rs_builds_every_feature_except_the_network_fetching_cubecl_cpu() {
    let root = workspace_root();
    for package in ["gymnasium", "gymnasium_core", "gymnasium_envs"] {
        let manifest =
            std::fs::read_to_string(root.join("crates").join(package).join("Cargo.toml")).unwrap();
        let mut declared: Vec<&str> = manifest_section(&manifest, "[features]")
            .into_iter()
            .filter_map(|line| line.split_once(" = [").map(|(name, _)| name.trim()))
            .filter(|name| !name.starts_with('#') && *name != "default" && *name != "cubecl-cpu")
            .collect();
        let docs_rs = manifest_section(&manifest, "[package.metadata.docs.rs]");
        assert!(
            !docs_rs
                .iter()
                .any(|line| line.trim() == "all-features = true"),
            "{package}: docs.rs builds offline, so all-features would fetch the cubecl-cpu LLVM bundle"
        );
        let features = docs_rs
            .iter()
            .find_map(|line| line.strip_prefix("features = "))
            .unwrap_or_else(|| panic!("{package}: docs.rs metadata should list its features"));
        let mut listed: Vec<&str> = features
            .trim_matches(|c| c == '[' || c == ']')
            .split(',')
            .map(|name| name.trim().trim_matches('"'))
            .filter(|name| !name.is_empty())
            .collect();
        declared.sort_unstable();
        listed.sort_unstable();
        assert_eq!(
            listed, declared,
            "{package}: docs.rs should document every feature except cubecl-cpu"
        );
    }
}

#[test]
fn docker_image_builds_every_feature_except_the_network_fetching_cubecl_cpu() {
    let root = workspace_root();
    let workspace_manifest = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let mut declared = Vec::new();
    for member in workspace_manifest
        .lines()
        .filter_map(|line| line.trim().strip_prefix('"')?.strip_suffix("\","))
        .filter(|member| member.starts_with("crates/"))
    {
        let manifest = std::fs::read_to_string(root.join(member).join("Cargo.toml")).unwrap();
        let package = manifest_section(&manifest, "[package]")
            .into_iter()
            .find_map(|line| Some(line.strip_prefix("name = \"")?.trim_end_matches('"')))
            .unwrap_or_else(|| panic!("{member}: manifest should name its package"));
        declared.extend(
            manifest_section(&manifest, "[features]")
                .into_iter()
                .filter_map(|line| line.split_once(" = [").map(|(name, _)| name.trim()))
                .filter(|name| {
                    !name.starts_with('#') && *name != "default" && *name != "cubecl-cpu"
                })
                .map(|name| format!("{package}/{name}")),
        );
    }
    assert!(
        !declared.is_empty(),
        "workspace members should declare features"
    );

    let dockerfile = std::fs::read_to_string(root.join("Dockerfile")).unwrap();
    let joined = dockerfile.replace("\\\n", " ");
    let build = joined
        .lines()
        .find(|line| line.starts_with("RUN cargo build "))
        .expect("Dockerfile should build the workspace with cargo");
    assert!(
        !build.contains("--all-features") && !build.contains("cubecl-cpu"),
        "the image build must not fetch the cubecl-cpu LLVM bundle: {build}"
    );
    let mut listed = Vec::new();
    let mut arguments = build.split_whitespace();
    while let Some(argument) = arguments.next() {
        if argument == "--features" {
            let features = arguments.next().expect("--features should take a list");
            listed.extend(features.split(',').map(str::to_owned));
        }
    }
    declared.sort_unstable();
    listed.sort_unstable();
    assert_eq!(
        listed, declared,
        "the image should build every workspace feature except cubecl-cpu, once each"
    );
}
