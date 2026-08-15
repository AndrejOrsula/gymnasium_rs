//! Repository/release policy verification.
//!
//! This suite audits WORKSPACE-level release policy (layout, manifests, toolchain
//! pins, CI gates, release documents, generated-binding artifacts). It lives in the
//! `gymnasium` facade crate deliberately: repository policy is a property of the
//! released workspace product — the facade is its namesake crate — and the suite is
//! pure `std` (no dev-dependencies), so policy verification no longer rebuilds the
//! CLI adapter stack it previously lived in (`gymnasium_cli/tests/release_config.rs`)
//! and is not coupled to any adapter crate's surface. Cargo has no workspace-level
//! test target and adding a crate/xtask for this is out of policy, so the facade is
//! the least-wrong single owner.
//!
//! Private seam map (one module per owned policy):
//! - `packaging` — workspace layout, per-crate manifest/publish metadata, and
//!   Python package metadata.
//! - `toolchain` — toolchain floors and dependency/action pin families across
//!   Cargo/CI/Docker/pre-commit.
//! - `ci_gates` — CI workflow gate composition (profiles, publish order,
//!   provenance provisioning, Docker truth table).
//! - `release_docs` — release checklist/notes/README boundary wording.
//! - `generated_sys` — generated `gymnasium_sys` artifact directory and pin
//!   consistency.
//!
//! Run with `cargo test -p gymnasium --test release_config`.

use std::path::PathBuf;

mod ci_gates;
mod generated_sys;
mod packaging;
mod release_docs;
mod toolchain;

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .ancestors()
        .find(|candidate| {
            std::fs::read_to_string(candidate.join("Cargo.toml"))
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

fn normalize_whitespace(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}
