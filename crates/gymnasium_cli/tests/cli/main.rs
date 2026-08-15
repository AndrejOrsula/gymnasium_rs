//! Integration suite for the `gymnasium` CLI binary, split by command/policy family.
//!
//! Seam map:
//! - `tracing`: stderr telemetry opt-in policy vs. the stdout command protocol.
//! - `help`: top-level help surface.
//! - `native`: native env discovery/check routing and the envs-feature gate.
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

use std::process::{Command, Output};

mod dataset_inspect;
mod help;
mod native;
mod python;
mod record;
mod rollout;
mod tracing;
mod view;
mod view_pty;
mod watch;

fn gymnasium(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gymnasium"))
        .args(args)
        .output()
        .expect("failed to run gymnasium CLI")
}

#[cfg(feature = "python")]
fn gymnasium_with_pythonpath(args: &[&str], python_path: &std::path::Path) -> Output {
    let paths = std::iter::once(python_path.to_path_buf())
        .chain(
            std::env::var_os("PYTHONPATH")
                .into_iter()
                .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>()),
        )
        .collect::<Vec<_>>();
    let python_path = std::env::join_paths(paths).expect("failed to build PYTHONPATH");

    Command::new(env!("CARGO_BIN_EXE_gymnasium"))
        .args(args)
        .env("PYTHONPATH", python_path)
        .output()
        .expect("failed to run gymnasium CLI")
}

#[cfg(feature = "python")]
fn gymnasium_with_pythonpath_and_env(
    args: &[&str],
    python_path: &std::path::Path,
    key: &str,
    value: &std::path::Path,
) -> Output {
    let paths = std::iter::once(python_path.to_path_buf())
        .chain(
            std::env::var_os("PYTHONPATH")
                .into_iter()
                .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>()),
        )
        .collect::<Vec<_>>();
    let python_path = std::env::join_paths(paths).expect("failed to build PYTHONPATH");

    Command::new(env!("CARGO_BIN_EXE_gymnasium"))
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
fn temp_path(prefix: &str, extension: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "{prefix}-{}-{nanos}.{extension}",
        std::process::id()
    ))
}

#[cfg(all(feature = "dataset", feature = "ratatui"))]
fn fixture_path(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

#[cfg(feature = "python")]
fn python_gymnasium_available() -> bool {
    Command::new("python3")
        .arg("-c")
        .arg("import gymnasium")
        .status()
        .is_ok_and(|status| status.success())
}

#[cfg(feature = "python")]
fn unique_python_module_name(prefix: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("{prefix}_{}_{}", std::process::id(), nanos)
}

#[cfg(feature = "python")]
fn write_python_module(module_name: &str, source: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(module_name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(format!("{module_name}.py")), source).unwrap();
    dir
}
