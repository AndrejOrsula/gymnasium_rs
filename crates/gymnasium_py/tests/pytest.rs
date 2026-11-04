//! Run all python tests with pytest.
#![cfg(feature = "python")]

use std::path::{Path, PathBuf};
use std::process::Command;

#[test]
fn test_pytest() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_dir = manifest_dir
        .parent()
        .and_then(Path::parent)
        .ok_or("gymnasium_py manifest does not have a crates directory and workspace parent")?;
    // Build and test with the same interpreter, including explicitly selected virtualenvs.
    let python = std::env::var_os("PYO3_PYTHON").unwrap_or_else(|| "python3".into());

    let mut build_features = String::from("python,pyo3/extension-module");
    if cfg!(feature = "envs") {
        build_features.push_str(",envs");
    }
    if cfg!(feature = "rapier") {
        build_features.push_str(",rapier");
    }
    if cfg!(feature = "rapier3d") {
        build_features.push_str(",rapier3d");
    }
    if cfg!(feature = "numpy") {
        build_features.push_str(",numpy");
    }
    if cfg!(feature = "ndarray") {
        build_features.push_str(",ndarray");
    }

    let build_target_dir = TestTempDir::fresh("gymnasium_rs_pytest_target")?;

    let build_output = Command::new("cargo")
        .args([
            "build",
            "--locked",
            "-p",
            "gymnasium_py",
            "--no-default-features",
            "--features",
            &build_features,
        ])
        .current_dir(workspace_dir)
        .env("PYO3_PYTHON", &python)
        .env("CARGO_TARGET_DIR", build_target_dir.path())
        .output()?;
    println!("{}", std::str::from_utf8(&build_output.stdout)?);
    eprintln!("{}", std::str::from_utf8(&build_output.stderr)?);
    assert!(build_output.status.success());

    let target_debug = build_target_dir.path().join("debug");
    let source_extension = target_debug.join(extension_library_name());

    let python_path = TestTempDir::fresh("gymnasium_rs_pytest")?;
    let package_path = python_path.path().join("gymnasium_rs");
    std::fs::create_dir_all(&package_path)?;
    std::fs::copy(
        manifest_dir
            .join("python")
            .join("gymnasium_rs")
            .join("__init__.py"),
        package_path.join("__init__.py"),
    )?;
    std::fs::copy(source_extension, package_path.join(python_module_name()))?;

    let mut pythonpath = python_path.path().as_os_str().to_os_string();
    if let Some(existing) = std::env::var_os("PYTHONPATH") {
        pythonpath.push(if cfg!(windows) { ";" } else { ":" });
        pythonpath.push(existing);
    }

    if cfg!(feature = "rapier") {
        let preflight = Command::new(&python)
            .arg("-c")
            .arg(
                "import gymnasium_rs; required = {'rs/physics/lander', 'rs/physics/lander_continuous', 'rs/physics/reacher', 'rs/physics/pusher', 'rs/physics/half_cheetah', 'rs/physics/hopper', 'rs/physics/walker2d', 'rs/control_suite/cheetah_run', 'rs/control_suite/walker_walk', 'rs/control_suite/walker_run', 'rs/control_suite/finger_spin', 'rs/physics/inverted_pendulum', 'rs/physics/inverted_double_pendulum', 'rs/physics/swimmer', 'rs/control_suite/walker_stand', 'rs/control_suite/pendulum_swingup', 'rs/control_suite/acrobot_swingup', 'rs/control_suite/acrobot_swingup_sparse', 'rs/control_suite/reacher_easy', 'rs/control_suite/reacher_hard', 'rs/control_suite/point_mass_easy', 'rs/control_suite/swimmer_swimmer6', 'rs/control_suite/swimmer_swimmer15', 'rs/control_suite/cartpole_two_poles', 'rs/control_suite/cartpole_three_poles', 'rs/control_suite/hopper_stand', 'rs/control_suite/hopper_hop'}; available = set(gymnasium_rs.available_env_ids()); missing = required - available; print(f'Rapier capability preflight: available={sorted(required & available)}, missing={sorted(missing)}'); assert not missing, f'Rapier was requested but the extension is missing physics environments: {sorted(missing)}'",
            )
            .current_dir(workspace_dir)
            .env("PYTHONPATH", &pythonpath)
            .output()?;
        println!("{}", std::str::from_utf8(&preflight.stdout)?);
        eprintln!("{}", std::str::from_utf8(&preflight.stderr)?);
        assert!(preflight.status.success());
    }

    if cfg!(feature = "rapier3d") {
        let preflight = Command::new(&python)
            .arg("-c")
            .arg(
                "import gymnasium_rs; required = {'rs/physics/ant', 'rs/physics/humanoid', 'rs/physics/humanoid_standup'}; available = set(gymnasium_rs.available_env_ids()); missing = required - available; print(f'Rapier 3D capability preflight: available={sorted(required & available)}, missing={sorted(missing)}'); assert not missing, f'Rapier 3D was requested but the extension is missing spatial environments: {sorted(missing)}'",
            )
            .current_dir(workspace_dir)
            .env("PYTHONPATH", &pythonpath)
            .output()?;
        println!("{}", std::str::from_utf8(&preflight.stdout)?);
        eprintln!("{}", std::str::from_utf8(&preflight.stderr)?);
        assert!(preflight.status.success());
    }

    let output = Command::new(&python)
        .arg("-m")
        .arg("pytest")
        .arg(manifest_dir.join("tests"))
        .current_dir(workspace_dir)
        .env("PYTHONPATH", pythonpath)
        .env(
            "GYMNASIUM_RS_EXPECT_ENVS",
            if cfg!(feature = "envs") { "1" } else { "0" },
        )
        .output()?;
    println!("{}", std::str::from_utf8(&output.stdout)?);
    eprintln!("{}", std::str::from_utf8(&output.stderr)?);
    assert!(output.status.success());

    Ok(())
}

struct TestTempDir {
    path: PathBuf,
}

impl TestTempDir {
    fn fresh(prefix: &str) -> std::io::Result<Self> {
        let path = std::env::temp_dir().join(format!("{prefix}_{}", std::process::id()));
        if path.exists() {
            std::fs::remove_dir_all(&path)?;
        }
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(target_os = "windows")]
fn extension_library_name() -> &'static str {
    "gymnasium_rs.dll"
}

#[cfg(target_os = "macos")]
fn extension_library_name() -> &'static str {
    "libgymnasium_rs.dylib"
}

#[cfg(all(unix, not(target_os = "macos")))]
fn extension_library_name() -> &'static str {
    "libgymnasium_rs.so"
}

#[cfg(target_os = "windows")]
fn python_module_name() -> &'static str {
    "gymnasium_rs.pyd"
}

#[cfg(not(target_os = "windows"))]
fn python_module_name() -> &'static str {
    "gymnasium_rs.so"
}
