//! Python tensor interoperability.

#[cfg(any(feature = "numpy", feature = "python"))]
mod env;
#[cfg(any(feature = "numpy", feature = "python"))]
mod env_backend;
pub(crate) mod limits;
mod space_extract;
mod tensor;
mod transition;

/// Maximum recursive nesting accepted while converting provider-controlled
/// Python objects. The extension crate consumes these constants through the
/// public facade so both Python boundaries keep one finite policy.
pub const PYTHON_CONVERSION_MAX_DEPTH: usize = 64;
/// Maximum aggregate element count accepted by one Python conversion.
pub const PYTHON_CONVERSION_MAX_ELEMENTS: usize = 1_000_000;
/// Maximum aggregate UTF-8 string bytes accepted by one Python conversion.
pub const PYTHON_CONVERSION_MAX_STRING_BYTES: usize = 1024 * 1024;

#[cfg(any(feature = "numpy", feature = "python"))]
pub use env::{
    PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig, PythonMultiBinaryActionEnv,
    PythonMultiDiscreteActionEnv,
};
pub use tensor::PyTensor;

use pyo3::Py;
use pyo3::types::PyAny;

/// An owned handle to a Python `Any` object.
pub type PyObject = Py<PyAny>;
