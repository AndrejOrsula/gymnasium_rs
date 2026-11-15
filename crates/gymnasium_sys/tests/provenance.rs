//! Failure-injection coverage for the unified provenance gate.
//!
//! Every missing or unattributable provenance input must be a hard failure.
//! These tests pin the fail-instead-of-skip contract without requiring
//! Python, Gymnasium, or a generator build.

// The shared module is compiled per target; each target uses a subset.
#[allow(
    dead_code,
    reason = "the shared module is compiled per target and each target uses a subset"
)]
#[path = "../examples/generate_registration/provenance.rs"]
mod provenance;

use provenance::{GeneratorLocation, ProvenanceInputs};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn fresh(label: &str) -> Self {
        let path = env::temp_dir().join(format!(
            "gymnasium_sys_provenance_{label}_{}",
            process::id()
        ));
        if path.exists() {
            fs::remove_dir_all(&path).expect("stale test directory should be removable");
        }
        fs::create_dir_all(&path).expect("test directory should be creatable");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn inputs_with(dir: &Path, generator: GeneratorLocation) -> ProvenanceInputs {
    ProvenanceInputs {
        committed_bindings: dir.join("bindings.rs"),
        committed_report: dir.join("report.json"),
        gymnasium_version_pin: dir.join("gymnasium_package_version.txt"),
        generator_revision_pin: dir.join("pyo3_bindgen_commit.txt"),
        generator,
    }
}

fn git(dir: &Path, args: &[&str]) {
    let output = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=gymnasium_sys provenance test",
            "-c",
            "user.email=provenance@example.invalid",
        ])
        .args(args)
        .output()
        .expect("git should be runnable in tests");
    assert!(
        output.status.success(),
        "git {args:?} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn missing_generator_revision_pin_fails_instead_of_skipping() {
    let dir = TestDir::fresh("missing_pin");
    let inputs = inputs_with(
        dir.path(),
        GeneratorLocation::Checkout {
            manifest_path: dir.path().join("Cargo.toml"),
        },
    );

    let error = provenance::check(&inputs)
        .expect_err("a missing generator-revision pin must fail the provenance check")
        .to_string();
    assert!(
        error.contains("missing required provenance input")
            && error.contains("pyo3_bindgen generator revision"),
        "error should name the missing revision pin, got: {error}"
    );
}

#[test]
fn unattributed_generator_binary_fails_instead_of_skipping() {
    let dir = TestDir::fresh("unattributed_binary");
    fs::write(dir.path().join("pyo3_bindgen_commit.txt"), "0123abcd\n")
        .expect("write the generator revision pin");
    let inputs = inputs_with(
        dir.path(),
        GeneratorLocation::PinnedBinary {
            binary: PathBuf::from("/usr/bin/true"),
            declared_revision: None,
        },
    );

    let error = provenance::check(&inputs)
        .expect_err("an unattributed generator binary must fail the provenance check")
        .to_string();
    assert!(
        error.contains("PYO3_BINDGEN_BIN_REVISION"),
        "error should require the declared binary revision, got: {error}"
    );
}

#[test]
fn unresolvable_generator_checkout_fails_instead_of_skipping() {
    let dir = TestDir::fresh("unresolvable_checkout");
    fs::write(dir.path().join("pyo3_bindgen_commit.txt"), "0123abcd\n")
        .expect("write the generator revision pin");
    let inputs = inputs_with(
        dir.path(),
        GeneratorLocation::Checkout {
            manifest_path: dir.path().join("no_such_checkout/Cargo.toml"),
        },
    );

    let error = provenance::check(&inputs)
        .expect_err("an unresolvable generator checkout must fail the provenance check")
        .to_string();
    assert!(
        error.contains("could not resolve the pyo3_bindgen generator revision")
            || error.contains("failed to run `git"),
        "error should describe the unresolvable generator revision, got: {error}"
    );
}

#[test]
fn generator_revision_mismatch_fails_before_any_generation() {
    let dir = TestDir::fresh("revision_mismatch");
    let checkout = dir.path().join("checkout");
    fs::create_dir_all(&checkout).expect("create the fake generator checkout");
    git(&checkout, &["init", "--quiet"]);
    git(&checkout, &["commit", "--allow-empty", "-m", "generator"]);
    // Deliberately no Cargo.toml in the fake checkout: if the check tried to
    // invoke the generator before comparing revisions, it would fail with a
    // generator-invocation error instead of the revision mismatch below.
    fs::write(
        dir.path().join("pyo3_bindgen_commit.txt"),
        format!("{}\n", "f".repeat(40)),
    )
    .expect("write the deliberately mismatched generator revision pin");
    let inputs = inputs_with(
        dir.path(),
        GeneratorLocation::Checkout {
            manifest_path: checkout.join("Cargo.toml"),
        },
    );

    let error = provenance::check(&inputs)
        .expect_err("a generator-revision mismatch must fail the provenance check")
        .to_string();
    assert!(
        error.contains(&"f".repeat(40)) && error.contains("not provenance evidence"),
        "error should name both revisions and reject byte-identity as evidence, got: {error}"
    );
    assert!(
        !error.contains("pyo3_bindgen failed"),
        "the revision comparison must run before any generator invocation, got: {error}"
    );
}

#[test]
fn dirty_generator_checkout_is_not_the_pinned_revision() {
    let dir = TestDir::fresh("dirty_checkout");
    let checkout = dir.path().join("checkout");
    fs::create_dir_all(&checkout).expect("create the fake generator checkout");
    git(&checkout, &["init", "--quiet"]);
    git(&checkout, &["commit", "--allow-empty", "-m", "generator"]);
    let head = Command::new("git")
        .current_dir(&checkout)
        .args(["rev-parse", "HEAD"])
        .output()
        .expect("git rev-parse should run");
    let head = String::from_utf8(head.stdout)
        .expect("git HEAD output should be UTF-8")
        .trim()
        .to_string();

    // Pin the exact clean HEAD, then dirty the checkout: ambient sibling
    // dirt must not be accepted as the pinned revision.
    fs::write(
        dir.path().join("pyo3_bindgen_commit.txt"),
        format!("{head}\n"),
    )
    .expect("write the pinned generator revision");
    fs::write(
        checkout.join("uncommitted.rs"),
        "// dirty generator state\n",
    )
    .expect("write the dirty-checkout marker");
    let inputs = inputs_with(
        dir.path(),
        GeneratorLocation::Checkout {
            manifest_path: checkout.join("Cargo.toml"),
        },
    );

    let error = provenance::check(&inputs)
        .expect_err("a dirty checkout at the pinned commit must fail the provenance check")
        .to_string();
    assert!(
        error.contains("-dirty-fnv1a64-"),
        "error should show the fingerprinted dirty revision, got: {error}"
    );
}

#[test]
fn clean_generator_identity_is_exactly_head() {
    let dir = TestDir::fresh("clean_identity");
    let checkout = dir.path().join("checkout");
    fs::create_dir_all(&checkout).expect("create the fake generator checkout");
    git(&checkout, &["init", "--quiet"]);
    git(&checkout, &["commit", "--allow-empty", "-m", "generator"]);
    let head = Command::new("git")
        .current_dir(&checkout)
        .args(["rev-parse", "HEAD"])
        .output()
        .expect("git rev-parse should succeed");
    let head = String::from_utf8(head.stdout)
        .expect("git HEAD output should be UTF-8")
        .trim()
        .to_string();

    assert_eq!(
        GeneratorLocation::Checkout {
            manifest_path: checkout.join("Cargo.toml"),
        }
        .resolve_revision()
        .expect("the clean generator checkout revision should resolve"),
        head
    );
}

#[test]
fn dirty_untracked_content_changes_identity_at_fixed_path() {
    let dir = TestDir::fresh("untracked_content");
    let checkout = dir.path().join("checkout");
    fs::create_dir_all(&checkout).expect("create the fake generator checkout");
    git(&checkout, &["init", "--quiet"]);
    git(&checkout, &["commit", "--allow-empty", "-m", "generator"]);
    let untracked = checkout.join("local.rs");
    fs::write(&untracked, b"first contents").expect("write the first untracked fixture");
    let generator = || GeneratorLocation::Checkout {
        manifest_path: checkout.join("Cargo.toml"),
    };
    let first = generator()
        .resolve_revision()
        .expect("resolve the first untracked fixture identity");
    fs::write(&untracked, b"other contents").expect("update the untracked fixture");
    let second = generator()
        .resolve_revision()
        .expect("resolve the updated untracked fixture identity");

    assert_ne!(
        first, second,
        "untracked bytes must participate in dirty identity"
    );
}

#[cfg(unix)]
#[test]
fn untracked_symlink_is_fingerprinted_without_reading_its_target() {
    use std::os::unix::fs as unix_fs;

    let dir = TestDir::fresh("untracked_symlink");
    let checkout = dir.path().join("checkout");
    fs::create_dir_all(&checkout).expect("create the fake generator checkout");
    git(&checkout, &["init", "--quiet"]);
    git(&checkout, &["commit", "--allow-empty", "-m", "generator"]);
    let first_target = dir.path().join("outside-first");
    let second_target = dir.path().join("outside-second");
    fs::write(&first_target, b"first external contents")
        .expect("write the first symlink target fixture");
    fs::write(&second_target, b"second external contents")
        .expect("write the second symlink target fixture");
    let link = checkout.join("external-link");
    unix_fs::symlink(&first_target, &link).expect("create the first untracked symlink");

    let generator = || GeneratorLocation::Checkout {
        manifest_path: checkout.join("Cargo.toml"),
    };
    let initial = generator()
        .resolve_revision()
        .expect("resolve the initial symlink identity");
    fs::write(&first_target, b"changed external contents")
        .expect("change the first symlink target fixture");
    let unchanged_link_text = generator()
        .resolve_revision()
        .expect("resolve identity after changing symlink target contents");
    assert_eq!(
        initial, unchanged_link_text,
        "symlink target contents must not be read or fingerprinted"
    );

    fs::remove_file(&link).expect("remove the first untracked symlink");
    unix_fs::symlink(&second_target, &link).expect("create the replacement untracked symlink");
    let changed_link_text = generator()
        .resolve_revision()
        .expect("resolve identity after changing symlink target text");
    assert_ne!(
        initial, changed_link_text,
        "symlink target text must participate in the fingerprint"
    );
}

#[cfg(unix)]
#[test]
fn non_utf8_untracked_name_is_fingerprinted() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let dir = TestDir::fresh("non_utf8_name");
    let checkout = dir.path().join("checkout");
    fs::create_dir_all(&checkout).expect("create the fake generator checkout");
    git(&checkout, &["init", "--quiet"]);
    git(&checkout, &["commit", "--allow-empty", "-m", "generator"]);
    let name = OsString::from_vec(b"local-\xff.rs".to_vec());
    fs::write(checkout.join(name), b"byte path").expect("write the non-UTF-8 filename fixture");

    assert!(
        GeneratorLocation::Checkout {
            manifest_path: checkout.join("Cargo.toml"),
        }
        .resolve_revision()
        .expect("resolve the non-UTF-8 untracked filename identity")
        .contains("-dirty-fnv1a64-")
    );
}
