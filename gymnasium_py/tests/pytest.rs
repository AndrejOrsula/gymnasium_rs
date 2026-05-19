//! Run all python tests with pytest.
#![cfg(feature = "python")]

#[test]
fn test_pytest() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_dir = manifest_dir
        .parent()
        .ok_or("gymnasium_py manifest does not have a workspace parent")?;

    let mut build_features = String::from("python,pyo3/extension-module");
    if cfg!(feature = "envs") {
        build_features.push_str(",envs");
    }
    if cfg!(feature = "numpy") {
        build_features.push_str(",numpy");
    }

    let build_output = std::process::Command::new("cargo")
        .args(["build", "-p", "gymnasium_py", "--features", &build_features])
        .current_dir(workspace_dir)
        .output()?;
    println!("{}", std::str::from_utf8(&build_output.stdout)?);
    eprintln!("{}", std::str::from_utf8(&build_output.stderr)?);
    assert!(build_output.status.success());

    let target_debug = std::env::current_exe()?
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or("pytest test executable is not under target/debug/deps")?
        .to_path_buf();
    let source_extension = target_debug.join(extension_library_name());

    let python_path =
        std::env::temp_dir().join(format!("gymnasium_rs_pytest_{}", std::process::id()));
    if python_path.exists() {
        std::fs::remove_dir_all(&python_path)?;
    }
    std::fs::create_dir_all(&python_path)?;
    let package_path = python_path.join("gymnasium_rs");
    std::fs::create_dir_all(&package_path)?;
    std::fs::copy(
        manifest_dir
            .join("python")
            .join("gymnasium_rs")
            .join("__init__.py"),
        package_path.join("__init__.py"),
    )?;
    std::fs::copy(source_extension, package_path.join(python_module_name()))?;

    let mut pythonpath = std::ffi::OsString::from(&python_path);
    if let Some(existing) = std::env::var_os("PYTHONPATH") {
        pythonpath.push(if cfg!(windows) { ";" } else { ":" });
        pythonpath.push(existing);
    }

    let output = std::process::Command::new("python3")
        .arg("-m")
        .arg("pytest")
        .arg("gymnasium_py/tests")
        .current_dir(workspace_dir)
        .env("PYTHONPATH", pythonpath)
        .output()?;
    println!("{}", std::str::from_utf8(&output.stdout)?);
    eprintln!("{}", std::str::from_utf8(&output.stderr)?);
    assert!(output.status.success());

    Ok(())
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
