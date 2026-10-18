//! Declared feature-matrix policy for the `gymnasium_py` extension crate.
//!
//! This test target is deliberately not gated on any feature: a broken
//! feature implication must fail loudly here instead of compiling every
//! `python`-gated target away and reporting an empty green run, which is
//! exactly the silent false-green this file guards against.
//!
//! Declared feature matrix for `gymnasium_py`:
//!
//! | Feature   | Meaning                                    | Must imply          |
//! | --------- | ------------------------------------------ | ------------------- |
//! | `python`  | PyO3 extension module (all extension code) | —                   |
//! | `envs`    | Native environments exposed to Python     | `python`, `ndarray` |
//! | `numpy`   | Rust NumPy tensor backend for the facade   | `python`            |
//! | `ndarray` | Rust ndarray backend for the facade        | `python`            |
//!
//! The native `envs` conversion path imports Python's `numpy` package at
//! runtime. That package dependency is declared by the Python project; it is
//! separate from Cargo's `numpy` feature, which selects the Rust-side backend.
//!
//! Runtime-required CI profiles: `--no-default-features --features python`,
//! `numpy`, `ndarray`, and `envs`. The runtime import proof for each lives in
//! `tests/pytest.rs`, which builds the extension with the active backend
//! features and imports it from Python; that harness is itself `python`-gated,
//! so it only participates when the implication holds.

#[cfg(all(feature = "envs", not(feature = "python")))]
compile_error!("the `envs` feature must imply `python`");

#[cfg(all(feature = "envs", not(feature = "ndarray")))]
compile_error!("the `envs` feature must imply `ndarray`");

#[cfg(all(feature = "numpy", not(feature = "python")))]
compile_error!("the `numpy` feature must imply `python`");

#[cfg(all(feature = "ndarray", not(feature = "python")))]
compile_error!("the `ndarray` feature must imply `python`");

// Each arm is a distinct `cfg!` expansion, not a pattern test. When every named
// feature happens to be enabled they all expand to the literal `true`, which makes
// this look rewritable as `matches!(name, "envs" | "numpy" | "ndarray" | "python")` —
// but that rewrite reports every named feature as enabled regardless of the active
// feature set, defeating the implication checks below.
#[allow(
    clippy::match_like_matches_macro,
    reason = "fires only when every feature is enabled; `matches!` would then hide disabled features"
)]
fn feature_enabled(name: &str) -> bool {
    match name {
        "envs" => cfg!(feature = "envs"),
        "numpy" => cfg!(feature = "numpy"),
        "ndarray" => cfg!(feature = "ndarray"),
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
        assert!(
            feature_enabled("ndarray"),
            "the `envs` feature must imply `ndarray`; native environment \
             implementations use the facade's Rust ndarray backend"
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

#[test]
fn ndarray_implies_python_so_the_named_feature_compiles_extension_code() {
    if feature_enabled("ndarray") {
        assert!(
            feature_enabled("python"),
            "the `ndarray` feature must imply `python`; the extension root is \
             Python-gated even when ndarray is the selected Rust tensor backend"
        );
    }
}

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_forwards_to_gymnasium_facade() {
    // `gymnasium::backend::ndarray` is only compiled by the facade when its
    // `ndarray` feature is active. Resolving this module therefore catches a
    // missing `gymnasium/ndarray` forwarding edge, not just the outer feature
    // declaration above.
    #[expect(
        unused_imports,
        reason = "the import only proves the forwarded feature edge compiles"
    )]
    use gymnasium::backend::ndarray;
}
