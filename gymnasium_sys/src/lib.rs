//! Deferred Rust bindings for the Python implementation of Gymnasium.
//!
//! Generated bindings will return here once `pyo3_bindgen` is aligned with the
//! current PyO3 ownership model. Until then, this crate remains a compiling
//! placeholder so it cannot break core `gymnasium_rs` feature checks.

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
pub fn import_gymnasium(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("gymnasium")
}
