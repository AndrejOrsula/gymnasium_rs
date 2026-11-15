//! Stages the generated Gymnasium registration bindings and package-version pin for compilation.

use std::path::{Path, PathBuf};
use std::{env, fs};

const GENERATED_DIR: &str = "generated";
const REGISTRATION_BINDINGS: &str = "gymnasium_envs_registration.rs";
const PACKAGE_VERSION: &str = "gymnasium_package_version.txt";

fn main() {
    let manifest_dir = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR should be set by Cargo"),
    );
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR should be set by Cargo"));

    copy_generated_artifact(
        &manifest_dir.join(GENERATED_DIR).join(REGISTRATION_BINDINGS),
        &out_dir.join(REGISTRATION_BINDINGS),
    );
    stage_version_artifact(
        &manifest_dir.join(GENERATED_DIR).join(PACKAGE_VERSION),
        &out_dir.join(PACKAGE_VERSION),
    );
}

/// Stages the pinned Gymnasium version with surrounding whitespace removed.
/// Repository hooks force a trailing newline onto the committed file, but the
/// embedded constant must be the bare version string.
fn stage_version_artifact(source: &Path, destination: &Path) {
    println!("cargo:rerun-if-changed={}", source.display());
    let text = fs::read_to_string(source).unwrap_or_else(|error| {
        panic!(
            "failed to read generated Gymnasium binding artifact '{}': {error}",
            source.display()
        )
    });
    fs::write(destination, text.trim()).unwrap_or_else(|error| {
        panic!(
            "failed to stage generated Gymnasium binding artifact '{}': {error}",
            destination.display()
        )
    });
}

fn copy_generated_artifact(source: &Path, destination: &Path) {
    println!("cargo:rerun-if-changed={}", source.display());
    let bytes = fs::read(source).unwrap_or_else(|error| {
        panic!(
            "failed to read generated Gymnasium binding artifact '{}': {error}",
            source.display()
        )
    });
    fs::write(destination, bytes).unwrap_or_else(|error| {
        panic!(
            "failed to stage generated Gymnasium binding artifact '{}': {error}",
            destination.display()
        )
    });
}
