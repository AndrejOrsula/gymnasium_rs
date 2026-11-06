#![cfg(feature = "python")]

// The shared module is compiled per target; each target uses a subset.
#[allow(
    dead_code,
    reason = "the shared module is compiled per target and each target uses a subset"
)]
#[path = "../examples/generate_registration/provenance.rs"]
mod provenance;

use gymnasium_sys::registration::VectorizeMode;
use pyo3::exceptions::PyModuleNotFoundError;
use pyo3::types::PyAnyMethods;
use pyo3::{PyResult, Python};
use std::env;
use std::path::Path;

/// Only an absent `gymnasium` skips the smoke; a broken install must fail it.
fn gymnasium_registration_available(py: Python<'_>) -> PyResult<bool> {
    match py.import("gymnasium.envs.registration") {
        Ok(_) => Ok(true),
        Err(error) if error.is_instance_of::<PyModuleNotFoundError>(py) => {
            let missing: String = error.value(py).getattr("name")?.extract()?;
            if missing == "gymnasium" {
                Ok(false)
            } else {
                Err(error)
            }
        }
        Err(error) => Err(error),
    }
}

#[test]
fn generated_registration_bindings_run() -> PyResult<()> {
    Python::initialize();

    Python::attach(|py| {
        if !gymnasium_registration_available(py)? {
            eprintln!(
                "Skipping generated Gymnasium smoke because Python Gymnasium is not installed"
            );
            return Ok(());
        }

        let mode = VectorizeMode::Sync.into_py_any(py)?;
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
            VectorizeMode::Sync,
            None,
            None,
            None,
        )?;
        let _reset = vector_env.call_method0("reset")?;
        vector_env.call_method0("close")?;

        Ok(())
    })
}

/// The requested drift gate delegates to the one provenance implementation
/// shared with `generate_registration --check`. Once requested
/// via `GYMNASIUM_RS_CHECK_GENERATED_SYS`, every missing input (generator
/// checkout/binary, revision pin, Python Gymnasium) fails the test; nothing
/// skips. The environment variable is only the request gate for otherwise
/// hermetic local `cargo test` runs; CI always sets it with a provisioned
/// pinned generator.
#[test]
fn generated_registration_bindings_are_current_when_requested() {
    if env::var_os("GYMNASIUM_RS_CHECK_GENERATED_SYS").is_none() {
        eprintln!(
            "Skipping generated binding provenance check; set GYMNASIUM_RS_CHECK_GENERATED_SYS=1 to run"
        );
        return;
    }

    let inputs = provenance::ProvenanceInputs::from_env(Path::new(env!("CARGO_MANIFEST_DIR")));
    match provenance::check(&inputs) {
        Ok(evidence) => {
            println!(
                "generated Gymnasium registration provenance verified: bytes, warnings, and \
                 normalized report match pyo3_bindgen revision {} against Gymnasium {}",
                evidence.generator_revision, evidence.gymnasium_version
            );
        }
        Err(error) => panic!(
            "generated-binding provenance verification failed (missing inputs fail, nothing \
             skips): {error}"
        ),
    }
}
