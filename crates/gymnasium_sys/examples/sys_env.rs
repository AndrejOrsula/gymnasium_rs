use pyo3::types::{IntoPyDict, PyAnyMethods};

pub fn main() -> pyo3::PyResult<()> {
    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let gymnasium = gymnasium_sys::import_gymnasium(py)?;
        let kwargs = [("render_mode", "human")].into_py_dict(py)?;
        let env = gymnasium.call_method("make", ("CartPole-v1",), Some(&kwargs))?;
        let action_space = env.getattr("action_space")?;
        let sample = action_space.call_method0("sample")?;

        println!("{sample}");

        Ok(())
    })
}
