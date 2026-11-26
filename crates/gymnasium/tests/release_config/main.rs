//! Workspace release checks for manifests, toolchains, CI, docs, and generated bindings.
//! Cargo has no workspace test target, so the facade hosts these `std`-only tests.
//!
//! Run with `cargo test -p gymnasium --test release_config`.

use std::fs;
use std::path::PathBuf;

mod ci_gates;
mod generated_sys;
mod packaging;
mod toolchain;

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .ancestors()
        .find(|candidate| {
            fs::read_to_string(candidate.join("Cargo.toml"))
                .is_ok_and(|manifest| manifest.lines().any(|line| line.trim() == "[workspace]"))
        })
        .expect("gymnasium should live inside a Cargo workspace")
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
