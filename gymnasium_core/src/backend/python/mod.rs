#[cfg(feature = "numpy")]
mod env;
#[cfg(all(feature = "python", not(feature = "numpy")))]
mod env_object;
mod tensor;

#[cfg(feature = "numpy")]
pub use env::{PythonEnv, PythonEnvConfig};
#[cfg(all(feature = "python", not(feature = "numpy")))]
pub use env_object::{PythonEnv, PythonEnvConfig};
pub use tensor::PyTensor;

pub type PyObject = pyo3::Py<pyo3::types::PyAny>;
