//! Declared feature-matrix policy for the `gymnasium_py` extension crate.
//!
//! This test target is deliberately not gated on any feature: a broken
//! feature implication must fail loudly here instead of compiling every
//! `python`-gated target away and reporting an empty green run, which is
//! exactly the silent false-green this file guards against.
//!
//! Declared feature matrix for `gymnasium_py`:
//!
//! | Feature  | Meaning                                   | Must imply |
//! | -------- | ----------------------------------------- | ---------- |
//! | `python` | PyO3 extension module (all extension code) | —          |
//! | `envs`   | Native environments exposed to Python      | `python`   |
//! | `numpy`  | NumPy tensor interop                       | `python`   |
//! | `ndarray`| ndarray tensor backend for the facade      | —          |
//!
//! Runtime-required CI profiles: `--features python,envs` (full extension)
//! and `--no-default-features --features envs` (standalone named feature).
//! The runtime import proof for both lives in `tests/pytest.rs`, which
//! builds the extension and imports it from Python; that harness is itself
//! `python`-gated, so it only participates when the implication holds.

#[cfg(all(feature = "envs", not(feature = "python")))]
compile_error!("the `envs` feature must imply `python`");

#[cfg(all(feature = "numpy", not(feature = "python")))]
compile_error!("the `numpy` feature must imply `python`");

// Each arm is a distinct `cfg!` expansion, not a pattern test. When every named
// feature happens to be enabled they all expand to the literal `true`, which makes
// this look rewritable as `matches!(name, "envs" | "numpy" | "python")` — but that
// rewrite reports every named feature as enabled regardless of the active feature
// set, defeating the implication checks below.
#[allow(clippy::match_like_matches_macro)]
fn feature_enabled(name: &str) -> bool {
    match name {
        "envs" => cfg!(feature = "envs"),
        "numpy" => cfg!(feature = "numpy"),
        "python" => cfg!(feature = "python"),
        _ => false,
    }
}

#[test]
fn envs_implies_python_so_the_named_feature_compiles_extension_code() {
    if feature_enabled("envs") {
        assert!(
            feature_enabled("python"),
            "the `envs` feature must imply `python`: the whole crate source is \
             `#![cfg(feature = \"python\")]`, so without the implication the \
             advertised feature compiles no extension code and builds an empty \
             cdylib"
        );
    }
}

#[test]
fn numpy_implies_python_so_the_named_feature_compiles_extension_code() {
    if feature_enabled("numpy") {
        assert!(
            feature_enabled("python"),
            "the `numpy` feature must imply `python`; NumPy interop is \
             extension code"
        );
    }
}
