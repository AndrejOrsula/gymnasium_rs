//! Demonstrates importing Gymnasium through the generated system bindings.

use pyo3::types::{IntoPyDict, PyAnyMethods};
use pyo3::{PyResult, Python};

/// Creates a Gymnasium environment and prints one sampled action.
///
/// # Errors
///
/// Returns the Python exception raised while importing Gymnasium, making `CartPole-v1` or
/// sampling its action space.
pub fn main() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let gymnasium = gymnasium_sys::import_gymnasium(py)?;
        let kwargs = [("render_mode", "human")].into_py_dict(py)?;
        let env = gymnasium.call_method("make", ("CartPole-v1",), Some(&kwargs))?;
        let action_space = env.getattr("action_space")?;
        let sample = action_space.call_method0("sample")?;

        println!("{sample}");

        Ok(())
    })
}
