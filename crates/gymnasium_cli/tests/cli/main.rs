//! Integration suite for the `gymnasium` CLI binary, split by command/policy family.
//!
//! Seam map:
//! - `tracing`: stderr telemetry opt-in policy vs. the stdout command protocol.
//! - `help`: top-level help surface.
//! - `native`: native env discovery/check routing and the envs-feature gate.
//! - `params`: `--param` overrides across commands and the `params`/`list --params` output.
//! - `rollout`: rollout command semantics and Arrow publication paths.
//! - `record`: record command JSONL/vector output and the dataset-feature gate.
//! - `dataset_inspect`: dataset inspect summaries and the arrow-feature gate.
//! - `watch`: offline watch format detection, validation, and feature gates.
//! - `view`: headless view rendering, help, and envs/ratatui feature gating.
//! - `view_pty`: interactive view lifecycle under a real PTY (harness included).
//! - `python`: Python/Gymnasium environment routing behind the python feature.
//!
//! Shared helpers (CLI invocation, output decoding, fixture/temp paths, Python
//! module scaffolding) live here at the crate root; submodules import them.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::SystemTime;

mod dataset_inspect;
mod help;
mod native;
mod new_envs;
mod options;
mod params;
mod python;
mod record;
mod rollout;
mod tracing;
mod view;
mod view_pty;
mod watch;

/// Resolves Cargo's immutable, feature-specific executable before any subprocess is spawned.
fn gymnasium_binary_path() -> &'static Path {
    static PATH: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    PATH.get_or_init(resolve_feature_specific_binary).as_path()
}

#[derive(Debug)]
struct BinaryCandidate {
    path: PathBuf,
    modified: SystemTime,
}

fn resolve_feature_specific_binary() -> PathBuf {
    let cargo_path = Path::new(env!("CARGO_BIN_EXE_gymnasium"));
    let expected_name = format!("gymnasium{}", std::env::consts::EXE_SUFFIX);
    assert_eq!(
        cargo_path.file_name(),
        Some(OsStr::new(&expected_name)),
        "Cargo binary path must end in the unhashed gymnasium name: {}",
        cargo_path.display()
    );
    let profile_dir = cargo_path
        .parent()
        .filter(|path| path.file_name() != Some(OsStr::new("deps")))
        .unwrap_or_else(|| {
            panic!(
                "Cargo binary path must have a profile directory parent: {}",
                cargo_path.display()
            )
        });
    let expected_features = enabled_cli_features();
    let mut candidates = Vec::new();

    for unit in cargo_binary_units(profile_dir) {
        let CargoBinaryUnit {
            fingerprint,
            artifact,
            dep_info,
        } = unit;
        let contents = match fs::read_to_string(&fingerprint) {
            Ok(contents) => contents,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => panic!(
                "failed to read Cargo fingerprint {}: {error}",
                fingerprint.display()
            ),
        };
        let Some(features) = parse_fingerprint_features(&contents) else {
            continue;
        };
        if features != expected_features {
            continue;
        }

        let metadata = match fs::symlink_metadata(&artifact) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => panic!(
                "failed to inspect Cargo executable {}: {error}",
                artifact.display()
            ),
        };
        if !metadata.file_type().is_file() || !is_executable(&metadata) {
            continue;
        }

        // Cargo writes the dep-info marker alongside a successfully linked
        // executable. Reject an orphan executable or fingerprint entry.
        let dep_info_metadata = match fs::symlink_metadata(&dep_info) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => panic!(
                "failed to inspect Cargo dep-info {}: {error}",
                dep_info.display()
            ),
        };
        if !dep_info_metadata.file_type().is_file() {
            continue;
        }

        let modified = metadata.modified().unwrap_or_else(|error| {
            panic!(
                "failed to read Cargo executable timestamp {}: {error}",
                artifact.display()
            )
        });
        candidates.push(BinaryCandidate {
            path: artifact,
            modified,
        });
    }

    select_newest_binary(candidates, &expected_features, profile_dir)
        .unwrap_or_else(|error| panic!("{error}"))
}

/// One hashed `gymnasium` binary unit in a Cargo build directory.
#[derive(Debug)]
struct CargoBinaryUnit {
    fingerprint: PathBuf,
    artifact: PathBuf,
    dep_info: PathBuf,
}

/// Lists the `gymnasium_cli` binary units Cargo recorded under `profile_dir`.
///
/// Cargo's build directory is internal and has two layouts. The legacy layout
/// keeps `.fingerprint/gymnasium_cli-<hash>/` beside `deps/gymnasium-<hash>`;
/// the newer layout (Cargo 1.100's default) keeps one directory per unit at
/// `build/gymnasium_cli/<hash>/` with `fingerprint/` and `out/gymnasium`. Both
/// hashed locations are immutable for a given feature set.
fn cargo_binary_units(profile_dir: &Path) -> Vec<CargoBinaryUnit> {
    let exe = format!("gymnasium{}", std::env::consts::EXE_SUFFIX);
    let legacy_dir = profile_dir.join(".fingerprint");
    let unit_dir = profile_dir.join("build").join("gymnasium_cli");
    let deps_dir = profile_dir.join("deps");
    let mut units = Vec::new();
    let mut found_layout = false;

    if let Some(entries) = hashed_entries(&legacy_dir, "gymnasium_cli-") {
        found_layout = true;
        units.extend(entries.into_iter().map(|(path, suffix)| CargoBinaryUnit {
            fingerprint: path.join("bin-gymnasium.json"),
            artifact: deps_dir.join(format!(
                "gymnasium-{suffix}{}",
                std::env::consts::EXE_SUFFIX
            )),
            dep_info: deps_dir.join(format!("gymnasium-{suffix}.d")),
        }));
    }
    if let Some(entries) = hashed_entries(&unit_dir, "") {
        found_layout = true;
        units.extend(entries.into_iter().map(|(path, _)| CargoBinaryUnit {
            fingerprint: path.join("fingerprint").join("bin-gymnasium.json"),
            artifact: path.join("out").join(&exe),
            dep_info: path.join("out").join("gymnasium.d"),
        }));
    }
    assert!(
        found_layout,
        "no Cargo fingerprint directory found: neither {} nor {} exists",
        legacy_dir.display(),
        unit_dir.display()
    );
    units
}

/// Returns `(path, hash)` for subdirectories of `dir` named `<prefix><16 hex>`,
/// or `None` when `dir` does not exist.
fn hashed_entries(dir: &Path, prefix: &str) -> Option<Vec<(PathBuf, String)>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => panic!(
            "failed to read Cargo fingerprint directory {}: {error}",
            dir.display()
        ),
    };
    let mut hashed = Vec::new();
    for entry in entries {
        let entry = entry.unwrap_or_else(|error| {
            panic!(
                "failed to inspect Cargo fingerprint directory {}: {error}",
                dir.display()
            )
        });
        let path = entry.path();
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let Some(name) = path.file_name().and_then(OsStr::to_str) else {
            continue;
        };
        let Some(suffix) = name.strip_prefix(prefix) else {
            continue;
        };
        if suffix.len() != 16 || !suffix.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            continue;
        }
        let suffix = suffix.to_owned();
        hashed.push((path, suffix));
    }
    Some(hashed)
}

fn select_newest_binary(
    mut candidates: Vec<BinaryCandidate>,
    expected_features: &[String],
    profile_dir: &Path,
) -> Result<PathBuf, String> {
    candidates.sort_by(|left, right| left.path.cmp(&right.path));
    let Some(newest) = candidates.iter().map(|candidate| candidate.modified).max() else {
        return Err(format!(
            "no completed hashed gymnasium executable matches Cargo features {expected_features:?} under {}",
            profile_dir.display()
        ));
    };
    let newest_candidates = candidates
        .into_iter()
        .filter(|candidate| candidate.modified == newest)
        .collect::<Vec<_>>();
    if newest_candidates.len() != 1 {
        return Err(format!(
            "ambiguous newest hashed gymnasium executables for Cargo features {expected_features:?}: {newest_candidates:?}"
        ));
    }
    Ok(newest_candidates
        .into_iter()
        .next()
        .expect("newest candidate was checked to be unique")
        .path)
}

fn enabled_cli_features() -> Vec<String> {
    [
        ("arrow", cfg!(feature = "arrow")),
        ("cubecl-cpu", cfg!(feature = "cubecl-cpu")),
        ("cubecl-wgpu", cfg!(feature = "cubecl-wgpu")),
        ("dataset", cfg!(feature = "dataset")),
        ("default", cfg!(feature = "default")),
        ("envs", cfg!(feature = "envs")),
        ("python", cfg!(feature = "python")),
        ("rapier", cfg!(feature = "rapier")),
        ("rapier3d", cfg!(feature = "rapier3d")),
        ("ratatui", cfg!(feature = "ratatui")),
    ]
    .into_iter()
    .filter(|(_, enabled)| *enabled)
    .map(|(name, _)| name.to_owned())
    .collect()
}

#[cfg(unix)]
fn is_executable(metadata: &fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;

    metadata.permissions().mode() & 0o111 != 0
}

#[cfg(not(unix))]
fn is_executable(_: &fs::Metadata) -> bool {
    true
}

fn parse_fingerprint_features(contents: &str) -> Option<Vec<String>> {
    let marker = "\"features\":\"";
    let start = contents.find(marker)? + marker.len();
    let mut encoded = String::new();
    let mut escaped = false;
    let mut terminated = false;
    for character in contents[start..].chars() {
        if escaped {
            encoded.push(match character {
                '"' => '"',
                '\\' => '\\',
                '/' => '/',
                'b' => '\u{0008}',
                'f' => '\u{000c}',
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                _ => return None,
            });
            escaped = false;
        } else if character == '\\' {
            escaped = true;
        } else if character == '"' {
            terminated = true;
            break;
        } else {
            encoded.push(character);
        }
    }
    if escaped || !terminated {
        return None;
    }
    parse_feature_array(&encoded)
}

fn parse_feature_array(value: &str) -> Option<Vec<String>> {
    let characters = value.chars().collect::<Vec<_>>();
    let mut index = 0;
    skip_json_whitespace(&characters, &mut index);
    if characters.get(index) != Some(&'[') {
        return None;
    }
    index += 1;
    let mut features = Vec::new();
    loop {
        skip_json_whitespace(&characters, &mut index);
        if characters.get(index) == Some(&']') {
            index += 1;
            break;
        }
        if characters.get(index) != Some(&'"') {
            return None;
        }
        index += 1;
        let mut feature = String::new();
        loop {
            let character = *characters.get(index)?;
            index += 1;
            match character {
                '"' => break,
                '\\' => return None,
                character
                    if character.is_ascii_alphanumeric()
                        || matches!(character, '_' | '-' | '.') =>
                {
                    feature.push(character);
                }
                _ => return None,
            }
        }
        if feature.is_empty() {
            return None;
        }
        features.push(feature);
        skip_json_whitespace(&characters, &mut index);
        match characters.get(index) {
            Some(',') => index += 1,
            Some(']') => {
                index += 1;
                break;
            }
            _ => return None,
        }
    }
    skip_json_whitespace(&characters, &mut index);
    if index != characters.len() {
        return None;
    }
    features.sort_unstable();
    if features.windows(2).any(|pair| pair[0] == pair[1]) {
        return None;
    }
    Some(features)
}

fn skip_json_whitespace(characters: &[char], index: &mut usize) {
    while characters
        .get(*index)
        .is_some_and(char::is_ascii_whitespace)
    {
        *index += 1;
    }
}

fn gymnasium_command() -> Command {
    Command::new(gymnasium_binary_path())
}

#[test]
fn cli_subprocesses_use_feature_specific_hashed_binary() {
    let path = gymnasium_binary_path();
    let cargo_path = Path::new(env!("CARGO_BIN_EXE_gymnasium"));
    assert_ne!(
        path, cargo_path,
        "CLI tests must not execute Cargo's mutable unhashed binary path"
    );
    let profile_dir = cargo_path
        .parent()
        .expect("Cargo binary path should have a profile directory parent");
    let unit = cargo_binary_units(profile_dir)
        .into_iter()
        .find(|unit| unit.artifact == path)
        .unwrap_or_else(|| {
            panic!(
                "CLI tests must execute a hashed Cargo unit artifact under {}: {}",
                profile_dir.display(),
                path.display()
            )
        });
    let fingerprint = unit.fingerprint;
    let selected_features = parse_fingerprint_features(
        &fs::read_to_string(&fingerprint).expect("selected artifact fingerprint should exist"),
    )
    .expect("selected artifact fingerprint should contain a valid feature list");
    assert_eq!(
        selected_features,
        enabled_cli_features(),
        "hashed artifact must match this test executable's feature set"
    );
}

#[test]
fn cli_subprocesses_do_not_spawn_shared_cargo_binary_path() {
    let forbidden_command = format!("Command::new(env!(\"{}\"))", "CARGO_BIN_EXE_gymnasium");
    let forbidden_pty_command = format!(
        "CommandBuilder::new(env!(\"{}\"))",
        "CARGO_BIN_EXE_gymnasium"
    );
    for source in [
        include_str!("main.rs"),
        include_str!("new_envs.rs"),
        include_str!("tracing.rs"),
        include_str!("view_pty.rs"),
    ] {
        assert!(
            !source.contains(&forbidden_command),
            "CLI subprocesses must use the feature-specific binary helper"
        );
        assert!(
            !source.contains(&forbidden_pty_command),
            "PTY subprocesses must use the feature-specific binary helper"
        );
    }
}

#[test]
fn binary_selection_fails_closed_without_a_completed_artifact() {
    let error = select_newest_binary(Vec::new(), &[], Path::new("profile"))
        .expect_err("expected missing-artifact error");
    assert!(error.contains("no completed hashed gymnasium executable"));
}

#[test]
fn binary_selection_fails_closed_on_a_newest_timestamp_tie() {
    let modified = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1);
    let candidates = vec![
        BinaryCandidate {
            path: PathBuf::from("profile/deps/gymnasium-aaaaaaaaaaaaaaaa"),
            modified,
        },
        BinaryCandidate {
            path: PathBuf::from("profile/deps/gymnasium-bbbbbbbbbbbbbbbb"),
            modified,
        },
    ];
    let error = select_newest_binary(candidates, &[], Path::new("profile"))
        .expect_err("expected timestamp-tie error");
    assert!(error.contains("ambiguous newest hashed gymnasium executables"));
}

#[test]
fn cli_parser_escapes_hostile_values() {
    let hostile = "bad\u{1b}[31m\r\n\u{85}";
    let output = gymnasium(&[
        "record",
        "rs/classic_control/cart_pole",
        "out.jsonl",
        "--auto-reset",
        hostile,
    ]);

    assert!(!output.status.success(), "stdout: {}", stdout(&output));
    let stderr = stderr(&output);
    assert!(
        stderr.contains(
            r"invalid vector autoreset mode 'bad\u{1b}[31m\r\n\u{85}'; expected next_step, same_step, or disabled",
        ),
        "hostile parser value must be escaped: {stderr:?}"
    );
    assert!(
        stderr
            .chars()
            .all(|character| character == '\n' || !character.is_control()),
        "parser diagnostic contains a terminal control: {stderr:?}"
    );
}

fn gymnasium(args: &[&str]) -> Output {
    gymnasium_command()
        .args(args)
        .output()
        .expect("failed to run gymnasium CLI")
}

#[cfg(feature = "python")]
fn gymnasium_with_pythonpath(args: &[&str], python_path: &Path) -> Output {
    let paths = std::iter::once(python_path.to_path_buf())
        .chain(
            std::env::var_os("PYTHONPATH")
                .into_iter()
                .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>()),
        )
        .collect::<Vec<_>>();
    let python_path = std::env::join_paths(paths).expect("failed to build PYTHONPATH");

    gymnasium_command()
        .args(args)
        .env("PYTHONPATH", python_path)
        .output()
        .expect("failed to run gymnasium CLI")
}

#[cfg(feature = "python")]
fn gymnasium_with_pythonpath_and_env(
    args: &[&str],
    python_path: &Path,
    key: &str,
    value: &Path,
) -> Output {
    let paths = std::iter::once(python_path.to_path_buf())
        .chain(
            std::env::var_os("PYTHONPATH")
                .into_iter()
                .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>()),
        )
        .collect::<Vec<_>>();
    let python_path = std::env::join_paths(paths).expect("failed to build PYTHONPATH");

    gymnasium_command()
        .args(args)
        .env("PYTHONPATH", python_path)
        .env(key, value)
        .output()
        .expect("failed to run gymnasium CLI")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[cfg(any(feature = "dataset", feature = "arrow"))]
fn temp_path(prefix: &str, extension: &str) -> TestTempPath {
    let directory = TestTempDir::fresh(prefix);
    let path = directory.path().join(format!("output.{extension}"));
    TestTempPath { directory, path }
}

/// An exclusively created directory owned by one integration test.
struct TestTempDir {
    path: PathBuf,
}

impl TestTempDir {
    fn fresh(prefix: &str) -> Self {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

        loop {
            let nanos = SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock should be after the Unix epoch")
                .as_nanos();
            let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("{prefix}-{}-{nanos}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self { path },
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => panic!(
                    "failed to create test directory {}: {error}",
                    path.display()
                ),
            }
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// A CLI output path whose containing directory is removed when its owner drops.
#[cfg(any(feature = "dataset", feature = "arrow"))]
struct TestTempPath {
    directory: TestTempDir,
    path: PathBuf,
}

#[cfg(any(feature = "dataset", feature = "arrow"))]
impl TestTempPath {
    fn path(&self) -> &Path {
        debug_assert!(self.path.starts_with(self.directory.path()));
        &self.path
    }
}

#[cfg(any(feature = "dataset", feature = "arrow"))]
impl std::ops::Deref for TestTempPath {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        self.path()
    }
}

#[cfg(any(feature = "dataset", feature = "arrow"))]
impl AsRef<Path> for TestTempPath {
    fn as_ref(&self) -> &Path {
        self.path()
    }
}

#[test]
fn temporary_output_directory_is_removed_during_unwind() {
    let directory = TestTempDir::fresh("gymnasium-cli-unwind");
    let path = directory.path().to_path_buf();

    let _ = std::panic::catch_unwind(|| {
        let _directory = directory;
        panic!("exercise guard cleanup during unwinding");
    });

    assert!(
        !path.exists(),
        "owned temporary directory should be removed"
    );
}

#[cfg(all(feature = "dataset", feature = "ratatui"))]
fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

#[cfg(feature = "python")]
fn python_gymnasium_available() -> bool {
    let output = match Command::new("python3")
        .arg("-c")
        .arg("import gymnasium")
        .output()
    {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if std::env::var_os("GYMNASIUM_RS_SKIP_PYTHON_PARITY").is_some() {
                return false;
            }
            panic!(
                "python3 was not found; install Python Gymnasium or set \
                 GYMNASIUM_RS_SKIP_PYTHON_PARITY=1 to skip these CLI tests deliberately"
            );
        }
        Err(error) => panic!("failed to run python3 for the CLI Python smoke: {error}"),
    };

    assert!(
        output.status.success(),
        "Python Gymnasium import failed with status {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    true
}

#[cfg(feature = "python")]
fn unique_python_module_name(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock should be after the Unix epoch")
        .as_nanos();
    format!("{prefix}_{}_{}", std::process::id(), nanos)
}

#[cfg(feature = "python")]
fn write_python_module(module_name: &str, source: &str) -> TestTempDir {
    let dir = TestTempDir::fresh(module_name);
    fs::write(dir.path().join(format!("{module_name}.py")), source)
        .expect("failed to write temporary Python module");
    dir
}
