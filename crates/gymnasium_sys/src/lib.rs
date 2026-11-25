//! Generated PyO3 bindings for selected Gymnasium modules. Higher-level crates
//! wrap this low-level API before exposing RL-facing ergonomics.

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
mod generated;

#[cfg(feature = "python")]
pub use generated::gymnasium;

/// Python Gymnasium version used to generate these bindings. Compare
/// with the installed version to detect runtime drift. See the
/// `crates/gymnasium_sys/README.md` for provenance checks.
#[cfg(feature = "python")]
pub const GYMNASIUM_PACKAGE_VERSION: &str =
    include_str!(concat!(env!("OUT_DIR"), "/gymnasium_package_version.txt"));

/// Generated Gymnasium environment APIs.
#[cfg(feature = "python")]
pub mod envs {
    pub use crate::gymnasium::envs::*;
}

/// Generated Gymnasium environment registration helpers.
#[cfg(feature = "python")]
pub mod registration {
    pub use crate::gymnasium::envs::registration::*;
}

/// Imports `gymnasium` in the interpreter attached to `py`.
///
/// # Errors
///
/// Returns the exception raised by [`Python::import`], including
/// `ModuleNotFoundError` when the package is unavailable.
#[cfg(feature = "python")]
pub fn import_gymnasium(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("gymnasium")
}

#[cfg(all(test, feature = "python"))]
mod tests {
    use super::*;

    #[test]
    fn gymnasium_package_version_is_a_non_empty_pinned_string() {
        assert_ne!(GYMNASIUM_PACKAGE_VERSION, "");
        assert!(!GYMNASIUM_PACKAGE_VERSION.contains('\n'));
    }
}
