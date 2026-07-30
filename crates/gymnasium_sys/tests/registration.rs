#![cfg(feature = "python")]

use pyo3::types::PyAnyMethods;
use std::{
    collections::BTreeSet,
    env,
    ffi::OsString,
    path::{Path, PathBuf},
    process::Command,
};

fn gymnasium_registration_available(py: pyo3::Python<'_>) -> bool {
    py.import("gymnasium.envs.registration").is_ok()
}

#[test]
fn generated_registration_bindings_run() -> pyo3::PyResult<()> {
    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if !gymnasium_registration_available(py) {
            eprintln!(
                "Skipping generated Gymnasium smoke because Python Gymnasium is not installed"
            );
            return Ok(());
        }

        let mode = gymnasium_sys::registration::VectorizeMode::Sync.into_py_any(py)?;
        let mode_name: String = mode.getattr("name")?.extract()?;
        assert_eq!(mode_name, "SYNC");

        let env = gymnasium_sys::registration::make(py, "CartPole-v1", None, Some(true), None)?;
        let action_space = env.getattr("action_space")?;
        let _sample = action_space.call_method0("sample")?;
        env.call_method0("close")?;

        let vector_env = gymnasium_sys::registration::make_vec(
            py,
            "CartPole-v1",
            2,
            gymnasium_sys::registration::VectorizeMode::Sync,
            None,
            None,
            None,
        )?;
        let _reset = vector_env.call_method0("reset")?;
        vector_env.call_method0("close")?;

        Ok(())
    })
}

#[test]
fn generated_registration_bindings_are_current_when_requested() {
    if std::env::var_os("GYMNASIUM_RS_CHECK_GENERATED_SYS").is_none() {
        eprintln!(
            "Skipping generated binding drift check; set GYMNASIUM_RS_CHECK_GENERATED_SYS=1 to run"
        );
        return;
    }

    pyo3::Python::initialize();
    let gymnasium_available = pyo3::Python::attach(gymnasium_registration_available);
    if !gymnasium_available {
        eprintln!(
            "Skipping generated binding drift check because Python Gymnasium is not installed"
        );
        return;
    }

    let generated_path = env::temp_dir().join(format!(
        "gymnasium_sys_registration_{}_generated.rs",
        std::process::id()
    ));
    let report_path = env::temp_dir().join(format!(
        "gymnasium_sys_registration_{}_report.json",
        std::process::id()
    ));
    run_pyo3_bindgen_cli(&generated_path, &report_path)
        .expect("Gymnasium registration bindings should generate");

    let formatted =
        std::fs::read_to_string(&generated_path).expect("generated Rust should be readable");
    let report =
        std::fs::read_to_string(&report_path).expect("generated report should be readable");
    let _ = std::fs::remove_file(&generated_path);
    let _ = std::fs::remove_file(&report_path);

    let report_json: serde_json::Value =
        serde_json::from_str(&report).expect("generation report should be valid JSON");
    let diagnostics = report_json["diagnostics"]
        .as_array()
        .expect("generation report should contain a diagnostics array");
    assert!(
        diagnostics
            .iter()
            .all(|diagnostic| diagnostic["severity"] != "error"),
        "generation report must not contain errors: {report}"
    );
    let actual_fallbacks = diagnostics
        .iter()
        .map(|diagnostic| {
            (
                diagnostic["code"]
                    .as_str()
                    .expect("diagnostic code should be a string"),
                diagnostic["path"]
                    .as_str()
                    .expect("diagnostic path should be a string"),
            )
        })
        .collect::<BTreeSet<_>>();
    let expected_fallbacks = [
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
    ]
    .into_iter()
    .collect::<BTreeSet<_>>();
    assert_eq!(
        actual_fallbacks, expected_fallbacks,
        "generated-binding fallbacks changed and require review"
    );
    assert!(
        report.contains("\"name\": \"gymnasium.envs.registration.VectorizeMode\""),
        "generation report should include VectorizeMode: {report}"
    );
    let checked_in = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/generated/gymnasium_envs_registration.rs"
    ))
    .expect("checked-in generated bindings should be readable");

    assert_eq!(
        checked_in, formatted,
        "checked-in Gymnasium registration bindings drifted from pyo3_bindgen output"
    );
}

fn run_pyo3_bindgen_cli(output: &Path, report: &Path) -> std::io::Result<()> {
    let mut command = pyo3_bindgen_command();
    let command_output = command
        .args(["-m", "gymnasium.envs.registration", "-o"])
        .arg(output)
        .arg("--report")
        .arg(report)
        .output()?;

    assert!(
        command_output.status.success(),
        "pyo3_bindgen failed with status {}\nstdout:\n{}\nstderr:\n{}",
        command_output.status,
        String::from_utf8_lossy(&command_output.stdout),
        String::from_utf8_lossy(&command_output.stderr)
    );

    Ok(())
}

fn pyo3_bindgen_command() -> Command {
    if let Some(binary) = env::var_os("PYO3_BINDGEN_BIN") {
        return Command::new(binary);
    }

    let mut command = Command::new(env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo")));
    command
        .arg("run")
        .arg("--quiet")
        .arg("--manifest-path")
        .arg(pyo3_bindgen_manifest_path())
        .arg("-p")
        .arg("pyo3_bindgen_cli")
        .arg("--");
    command
}

fn pyo3_bindgen_manifest_path() -> PathBuf {
    env::var_os("PYO3_BINDGEN_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../pyo3_bindgen/Cargo.toml")
        })
}
