//! Unified provenance verification for the packaged Gymnasium bindings.
//!
//! One check verifies every provenance input against the committed pins:
//! generated Rust bytes, generation-report warnings, normalized report
//! content, the pinned Gymnasium package version, and the pinned
//! `pyo3_bindgen` generator revision. A missing or unattributable input is a
//! hard failure, never a skip, and the active generator state is validated
//! against the committed pin instead of being trusted: byte
//! equality alone cannot prove which generator produced the committed
//! artifact.
//!
//! Gymnasium compatibility policy: generation-time provenance is exact-pin.
//! The committed artifacts are a function of the installed Gymnasium
//! package, so this check requires the interpreter's installed `gymnasium`
//! to equal `generated/gymnasium_package_version.txt` exactly. The packaged
//! runtime range in `pyproject.toml` (`>=1.3.0,<2.0`) is a separate
//! runtime-compatibility claim covered by the runtime smoke test, not by
//! this generation gate.
//!
//! This module is shared between the `generate_registration` example and the
//! `gymnasium_sys` provenance/drift tests via `#[path]` inclusion, so the
//! check has exactly one implementation.

use std::{
    collections::BTreeSet,
    env,
    error::Error,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// The Python module whose bindings are packaged by `gymnasium_sys`.
pub const MODULE_NAME: &str = "gymnasium.envs.registration";

/// Committed artifact locations relative to the `gymnasium_sys` crate root.
pub const DEFAULT_OUTPUT: &str = "generated/gymnasium_envs_registration.rs";
pub const DEFAULT_REPORT: &str = "generated/gymnasium_envs_registration.report.json";
pub const DEFAULT_PACKAGE_VERSION: &str = "generated/gymnasium_package_version.txt";
pub const DEFAULT_GENERATOR_COMMIT: &str = "generated/pyo3_bindgen_commit.txt";

/// The exact reviewed non-error diagnostic set for the committed artifact:
/// two non-runtime-checkable Protocol fallbacks plus re-exported imports
/// whose origin modules are outside the selected registration-module
/// traversal. Any other diagnostic (or any error) fails the check and
/// requires review.
pub const EXPECTED_WARNINGS: [(&str, &str); 8] = [
    (
        "protocol_non_runtime_checkable_fallback",
        "gymnasium.envs.registration.EnvCreator",
    ),
    (
        "protocol_non_runtime_checkable_fallback",
        "gymnasium.envs.registration.VectorEnvCreator",
    ),
    (
        "import_origin_unresolved",
        "gymnasium.envs.registration.AutoresetMode",
    ),
    (
        "import_origin_unresolved",
        "gymnasium.envs.registration.Env",
    ),
    (
        "import_origin_unresolved",
        "gymnasium.envs.registration.Wrapper",
    ),
    (
        "import_origin_unresolved",
        "gymnasium.envs.registration.error",
    ),
    (
        "import_origin_unresolved",
        "gymnasium.envs.registration.logger",
    ),
    (
        "import_origin_unresolved",
        "gymnasium.envs.registration.warn",
    ),
];

/// Where the `pyo3_bindgen` generator comes from and how its revision is
/// attributed.
#[derive(Debug)]
pub enum GeneratorLocation {
    /// `PYO3_BINDGEN_BIN`: a pre-built generator binary. Provenance requires
    /// the caller to declare the exact source revision the binary was built
    /// from via `PYO3_BINDGEN_BIN_REVISION`; an unattributed binary fails.
    PinnedBinary {
        binary: PathBuf,
        declared_revision: Option<String>,
    },
    /// A `pyo3_bindgen` checkout driven through `cargo run`
    /// (`PYO3_BINDGEN_MANIFEST_DIR` or the sibling default). Its revision is
    /// resolved from git state; a dirty worktree is fingerprinted so it can
    /// never impersonate its clean HEAD commit.
    Checkout { manifest_path: PathBuf },
}

impl GeneratorLocation {
    /// Resolves the generator location from the environment, defaulting to
    /// the sibling checkout relative to the `gymnasium_sys` crate root.
    pub fn from_env(crate_manifest_dir: &Path) -> Self {
        if let Some(binary) = env::var_os("PYO3_BINDGEN_BIN") {
            let declared_revision = env::var("PYO3_BINDGEN_BIN_REVISION")
                .ok()
                .map(|revision| revision.trim().to_string())
                .filter(|revision| !revision.is_empty());
            return Self::PinnedBinary {
                binary: PathBuf::from(binary),
                declared_revision,
            };
        }

        let manifest_path = env::var_os("PYO3_BINDGEN_MANIFEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| crate_manifest_dir.join("../../../pyo3_bindgen/Cargo.toml"));
        Self::Checkout { manifest_path }
    }

    /// Resolves the revision of the generator that this location would run.
    /// Every unresolvable state is an error, never a silent skip: an
    /// unattributable generator cannot serve as provenance evidence.
    pub fn resolve_revision(&self) -> Result<String, Box<dyn Error>> {
        match self {
            Self::PinnedBinary {
                binary,
                declared_revision,
            } => declared_revision.clone().ok_or_else(|| {
                format!(
                    "PYO3_BINDGEN_BIN ('{}') is set without PYO3_BINDGEN_BIN_REVISION; an \
                     unattributed generator binary cannot serve as provenance evidence. Declare \
                     the exact pyo3_bindgen revision the binary was built from",
                    binary.display()
                )
                .into()
            }),
            Self::Checkout { manifest_path } => {
                let checkout_dir = manifest_path.parent().ok_or_else(|| {
                    format!(
                        "pyo3_bindgen manifest path '{}' has no parent directory",
                        manifest_path.display()
                    )
                })?;
                resolve_checkout_revision(checkout_dir)
            }
        }
    }

    /// Builds the generator invocation with a hygienic environment:
    /// `NO_COLOR` is pinned (and `FORCE_COLOR`/`CLICOLOR_FORCE` removed) so
    /// generator/cargo stderr can never carry ANSI escapes into diagnostics.
    fn command(&self) -> Command {
        let mut command = match self {
            Self::PinnedBinary { binary, .. } => Command::new(binary),
            Self::Checkout { manifest_path } => {
                let mut command =
                    Command::new(env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo")));
                command
                    .arg("run")
                    .arg("--quiet")
                    .arg("--manifest-path")
                    .arg(manifest_path)
                    .arg("-p")
                    .arg("pyo3_bindgen_cli")
                    .arg("--");
                command
            }
        };
        command
            .env("NO_COLOR", "1")
            .env("CARGO_TERM_COLOR", "never")
            .env_remove("FORCE_COLOR")
            .env_remove("CLICOLOR_FORCE");
        command
    }

    /// Runs the generator for [`MODULE_NAME`], writing the Rust bindings and
    /// the JSON generation report. A failing or missing generator (or a
    /// missing Python Gymnasium, which fails the generator's import) is a
    /// hard error.
    pub fn generate(&self, output: &Path, report: &Path) -> Result<(), Box<dyn Error>> {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent)?;
        }
        if let Some(parent) = report.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut command = self.command();
        let outcome = command
            .args(["-m", MODULE_NAME, "-o"])
            .arg(output)
            .arg("--report")
            .arg(report)
            .output()
            .map_err(|error| {
                format!("failed to spawn the pyo3_bindgen generator ({command:?}): {error}")
            })?;

        if !outcome.status.success() {
            return Err(format!(
                "pyo3_bindgen failed with status {}\nstdout:\n{}\nstderr:\n{}",
                outcome.status,
                String::from_utf8_lossy(&outcome.stdout),
                String::from_utf8_lossy(&outcome.stderr)
            )
            .into());
        }

        Ok(())
    }
}

/// Resolves the revision of a generator checkout. A clean checkout is its
/// commit; a dirty checkout appends a fingerprint of its binary diff and
/// porcelain status, so an uncommitted generator is never misreported as the
/// clean HEAD commit.
fn resolve_checkout_revision(checkout_dir: &Path) -> Result<String, Box<dyn Error>> {
    let commit_output = git(checkout_dir, &["rev-parse", "HEAD"])?;
    let commit = String::from_utf8(commit_output)?.trim().to_string();
    if commit.is_empty() {
        return Err(format!(
            "git resolved an empty HEAD commit for the pyo3_bindgen checkout at '{}'",
            checkout_dir.display()
        )
        .into());
    }

    let status = git(
        checkout_dir,
        &["status", "--porcelain=v1", "--untracked-files=all"],
    )?;
    if status.is_empty() {
        return Ok(commit);
    }

    let diff = git(checkout_dir, &["diff", "--binary", "HEAD", "--"])?;
    let mut fingerprint = fnv1a64(&diff);
    fingerprint = fnv1a64_continue(fingerprint, &status);
    Ok(format!("{commit}-dirty-fnv1a64-{fingerprint:016x}"))
}

fn git(checkout_dir: &Path, args: &[&str]) -> Result<Vec<u8>, Box<dyn Error>> {
    let output = Command::new("git")
        .arg("-C")
        .arg(checkout_dir)
        .args(args)
        .output()
        .map_err(|error| {
            format!(
                "failed to run `git {}` for the pyo3_bindgen checkout at '{}': {error}",
                args.join(" "),
                checkout_dir.display()
            )
        })?;
    if !output.status.success() {
        return Err(format!(
            "could not resolve the pyo3_bindgen generator revision: `git {}` failed at '{}' \
             with status {}\nstderr:\n{}",
            args.join(" "),
            checkout_dir.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(output.stdout)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_continue(0xcbf2_9ce4_8422_2325, bytes)
}

fn fnv1a64_continue(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// The committed artifacts and generator location one provenance check runs
/// against.
#[derive(Debug)]
pub struct ProvenanceInputs {
    pub committed_bindings: PathBuf,
    pub committed_report: PathBuf,
    pub gymnasium_version_pin: PathBuf,
    pub generator_revision_pin: PathBuf,
    pub generator: GeneratorLocation,
}

impl ProvenanceInputs {
    /// The committed artifact set of the `gymnasium_sys` crate rooted at
    /// `crate_manifest_dir`, with the generator resolved from the
    /// environment.
    pub fn from_env(crate_manifest_dir: &Path) -> Self {
        Self {
            committed_bindings: crate_manifest_dir.join(DEFAULT_OUTPUT),
            committed_report: crate_manifest_dir.join(DEFAULT_REPORT),
            gymnasium_version_pin: crate_manifest_dir.join(DEFAULT_PACKAGE_VERSION),
            generator_revision_pin: crate_manifest_dir.join(DEFAULT_GENERATOR_COMMIT),
            generator: GeneratorLocation::from_env(crate_manifest_dir),
        }
    }
}

/// What a passing provenance check proved, for reporting.
#[derive(Debug)]
pub struct ProvenanceEvidence {
    pub generator_revision: String,
    pub gymnasium_version: String,
}

/// Verifies every provenance input against the committed pins. Order:
/// generator revision first (a wrong generator makes byte comparison
/// meaningless), then the Gymnasium version pins, then a fresh generation
/// compared for bytes, warnings, and normalized report content. Nothing
/// skips; the check writes only temporary files and never modifies a
/// committed artifact.
pub fn check(inputs: &ProvenanceInputs) -> Result<ProvenanceEvidence, Box<dyn Error>> {
    let pinned_revision = read_required_pin(
        &inputs.generator_revision_pin,
        "pyo3_bindgen generator revision",
    )?;
    let current_revision = inputs.generator.resolve_revision()?;
    if pinned_revision != current_revision {
        return Err(format!(
            "generated Gymnasium registration bindings are pinned to pyo3_bindgen revision \
             {pinned_revision}, but the active generator resolves to revision \
             {current_revision}. Byte-identical output from a different generator revision is \
             not provenance evidence. Either provision the pinned generator (a checkout or \
             PYO3_BINDGEN_BIN built from that revision), or make a deliberate new revision \
             selection: regenerate with `cargo run -p gymnasium_sys --example \
             generate_registration --features python`, review all provenance artifacts \
             (bindings, report, warnings, Gymnasium version pin, generator revision pin), and \
             commit them together"
        )
        .into());
    }

    let pinned_gymnasium =
        read_required_pin(&inputs.gymnasium_version_pin, "Gymnasium package version")?;
    let committed_report_text = fs::read_to_string(&inputs.committed_report).map_err(|error| {
        format!(
            "missing required provenance input: committed generation report '{}' is unreadable \
             ({error}); the provenance gate fails when a required input is absent",
            inputs.committed_report.display()
        )
    })?;
    let committed_report: serde_json::Value = serde_json::from_str(&committed_report_text)
        .map_err(|error| {
            format!(
                "committed generation report '{}' is not valid JSON: {error}",
                inputs.committed_report.display()
            )
        })?;
    let committed_report_version = committed_report
        .get("gymnasium_package_version")
        .and_then(|version| version.as_str())
        .ok_or_else(|| {
            format!(
                "committed generation report '{}' is missing gymnasium_package_version",
                inputs.committed_report.display()
            )
        })?;
    if committed_report_version != pinned_gymnasium {
        return Err(format!(
            "committed generation report records Gymnasium {committed_report_version} but the \
             committed version pin is {pinned_gymnasium}; the committed artifacts disagree and \
             must be regenerated together"
        )
        .into());
    }

    let fresh = TempArtifacts::new();
    inputs.generator.generate(&fresh.bindings, &fresh.report)?;

    let fresh_report_text = fs::read_to_string(&fresh.report)?;
    let fresh_report: serde_json::Value = serde_json::from_str(&fresh_report_text)?;

    let python_executable = fresh_report
        .get("python")
        .and_then(|python| python.get("executable"))
        .and_then(|executable| executable.as_str())
        .ok_or("generation report is missing python.executable")?;
    let installed_gymnasium = capture_gymnasium_package_version(python_executable)?;
    if installed_gymnasium != pinned_gymnasium {
        return Err(format!(
            "the installed Gymnasium package is {installed_gymnasium} but the committed \
             generation pin is {pinned_gymnasium}; generation-time provenance requires the exact \
             pinned version (the packaged `>=1.3.0,<2.0` range in pyproject.toml is a separate \
             runtime-compatibility claim, not a generation input)"
        )
        .into());
    }

    let committed_bytes = fs::read(&inputs.committed_bindings).map_err(|error| {
        format!(
            "missing required provenance input: committed bindings '{}' are unreadable ({error})",
            inputs.committed_bindings.display()
        )
    })?;
    let fresh_bytes = fs::read(&fresh.bindings)?;
    if committed_bytes != fresh_bytes {
        return Err(format!(
            "generated Gymnasium registration bindings are stale: '{}' ({} bytes) differs from \
             the pinned generator's output ({} bytes)",
            inputs.committed_bindings.display(),
            committed_bytes.len(),
            fresh_bytes.len()
        )
        .into());
    }

    check_expected_warnings(&fresh_report)?;

    let normalized_committed = normalized_report(committed_report);
    let normalized_fresh = normalized_report(fresh_report);
    if normalized_committed != normalized_fresh {
        return Err(format!(
            "the committed generation report no longer matches the pinned generator's report \
             after normalization (machine-specific python.executable/python.version and output \
             paths are ignored)\ncommitted (normalized):\n{}\nfresh (normalized):\n{}",
            serde_json::to_string_pretty(&normalized_committed)?,
            serde_json::to_string_pretty(&normalized_fresh)?
        )
        .into());
    }

    Ok(ProvenanceEvidence {
        generator_revision: pinned_revision,
        gymnasium_version: pinned_gymnasium,
    })
}

fn read_required_pin(path: &Path, description: &str) -> Result<String, Box<dyn Error>> {
    let contents = fs::read_to_string(path).map_err(|error| {
        format!(
            "missing required provenance input: the committed {description} pin '{}' is \
             unreadable ({error}); the provenance gate fails when a required input is absent",
            path.display()
        )
    })?;
    let pin = contents.trim().to_string();
    if pin.is_empty() {
        return Err(format!(
            "the committed {description} pin '{}' is empty",
            path.display()
        )
        .into());
    }
    Ok(pin)
}

/// Requires the report's diagnostics to contain no errors and to match
/// [`EXPECTED_WARNINGS`] exactly.
fn check_expected_warnings(report: &serde_json::Value) -> Result<(), Box<dyn Error>> {
    let diagnostics = report
        .get("diagnostics")
        .and_then(|diagnostics| diagnostics.as_array())
        .ok_or("generation report is missing a diagnostics array")?;

    for diagnostic in diagnostics {
        if diagnostic
            .get("severity")
            .and_then(|severity| severity.as_str())
            == Some("error")
        {
            return Err(
                format!("generation report contains an error diagnostic: {diagnostic}").into(),
            );
        }
    }

    let actual = diagnostics
        .iter()
        .map(|diagnostic| {
            Ok((
                diagnostic
                    .get("code")
                    .and_then(|code| code.as_str())
                    .ok_or("diagnostic code should be a string")?,
                diagnostic
                    .get("path")
                    .and_then(|path| path.as_str())
                    .ok_or("diagnostic path should be a string")?,
            ))
        })
        .collect::<Result<BTreeSet<_>, Box<dyn Error>>>()?;
    let expected = EXPECTED_WARNINGS.into_iter().collect::<BTreeSet<_>>();
    if actual != expected {
        return Err(format!(
            "generated-binding diagnostics changed and require review\nexpected: {expected:#?}\
             \nactual: {actual:#?}"
        )
        .into());
    }

    Ok(())
}

/// Strips the machine-specific report fields (interpreter path/build string
/// and absolute output paths) plus the separately-checked spliced
/// `gymnasium_package_version`, leaving every provenance-relevant field for
/// exact comparison.
fn normalized_report(mut report: serde_json::Value) -> serde_json::Value {
    if let Some(python) = report.get_mut("python").and_then(|p| p.as_object_mut()) {
        python.remove("executable");
        python.remove("version");
    }
    if let Some(outputs) = report.get_mut("outputs").and_then(|o| o.as_array_mut()) {
        for output in outputs {
            if let Some(output) = output.as_object_mut() {
                output.remove("path");
            }
        }
    }
    if let Some(top_level) = report.as_object_mut() {
        top_level.remove("gymnasium_package_version");
    }
    report
}

/// Reads the just-written `report`, resolves the installed `gymnasium` PyPI
/// package version via the same Python interpreter `pyo3_bindgen`
/// introspected (recorded as `python.executable`), and appends it to the
/// report JSON as `gymnasium_package_version`. This field is not produced by
/// `pyo3_bindgen` itself, so it is spliced in as a sibling of the report's
/// top-level object rather than requiring the report schema to be modeled
/// and re-serialized here (that schema lives upstream in the `pyo3_bindgen`
/// checkout).
pub fn augment_report_with_package_version(report: &Path) -> Result<String, Box<dyn Error>> {
    let contents = fs::read_to_string(report)?;
    let value: serde_json::Value = serde_json::from_str(&contents)?;
    let python_executable = value
        .get("python")
        .and_then(|python| python.get("executable"))
        .and_then(|executable| executable.as_str())
        .ok_or("generation report is missing python.executable")?;

    let package_version = capture_gymnasium_package_version(python_executable)?;

    let insert_at = contents
        .rfind('}')
        .ok_or("generation report is not a JSON object")?;
    let (before, after) = contents.split_at(insert_at);
    let escaped_version = package_version.replace('\\', "\\\\").replace('"', "\\\"");
    let patched = format!(
        "{},\n  \"gymnasium_package_version\": \"{escaped_version}\"\n{after}",
        before.trim_end()
    );
    // Trailing newline keeps the committed artifact invariant under the
    // repository's end-of-file pre-commit hook; the report
    // comparison is normalized (parsed), so the byte is contract-neutral.
    fs::write(report, format!("{}\n", patched.trim_end()))?;

    Ok(package_version)
}

fn capture_gymnasium_package_version(python_executable: &str) -> Result<String, Box<dyn Error>> {
    let output = Command::new(python_executable)
        .args([
            "-c",
            "import importlib.metadata as metadata; print(metadata.version('gymnasium'), end='')",
        ])
        .output()
        .map_err(|error| {
            format!(
                "missing required provenance input: failed to run the generation interpreter \
                 '{python_executable}' ({error})"
            )
        })?;

    if !output.status.success() {
        return Err(format!(
            "missing required provenance input: could not read the installed Gymnasium package \
             version via '{python_executable}'\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }

    let version = String::from_utf8(output.stdout)?.trim().to_string();
    if version.is_empty() {
        return Err("installed Gymnasium package version is empty".into());
    }

    Ok(version)
}

/// Temporary generation targets, removed on drop.
struct TempArtifacts {
    bindings: PathBuf,
    report: PathBuf,
}

impl TempArtifacts {
    fn new() -> Self {
        let id = std::process::id();
        Self {
            bindings: env::temp_dir().join(format!("gymnasium_sys_registration_{id}_generated.rs")),
            report: env::temp_dir().join(format!("gymnasium_sys_registration_{id}_report.json")),
        }
    }
}

impl Drop for TempArtifacts {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.bindings);
        let _ = fs::remove_file(&self.report);
    }
}
