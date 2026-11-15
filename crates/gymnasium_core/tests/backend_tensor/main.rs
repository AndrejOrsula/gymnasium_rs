//! Integration tests for backend tensor and Python adapter contracts.

// Seam map: one integration-test binary (`--test backend_tensor`), split per owned contract:
// - owned_tensor_contract: owned TensorLike/device-buffer contract (ndarray, Burn, CubeCL-wgpu) + cross-backend conversion.
// - numpy_tensor_contract: NumPy-specific safety gates (C-contiguity, alignment, dtype, zero-length).
// - numpy_env_adapter: Python env adapters over the NumPy backend, positive behavior.
// - numpy_env_diagnostics: NumPy-backend adapter rejection/diagnostic contexts.
// - object_tensor_contract: PyTensor object-backend integrity (shape-metadata drift).
// - object_env_adapter: object-backend Python env adapters, positive behavior.
// - object_env_diagnostics: object-backend adapter rejection/diagnostic contexts.
// - host_views: borrowed host-view tri-state per backend.
// - copy_semantics: copy-spy adoption of borrowed views in hot paths.
// Shared tensor aliases and the seed-once adapter helper live below and are reached from modules
// via `use crate::...`.

#[cfg(feature = "python")]
use pyo3::types::PyDict;

mod copy_semantics;
mod host_views;
mod numpy_env_adapter;
mod numpy_env_diagnostics;
mod numpy_tensor_contract;
mod object_env_adapter;
mod object_env_diagnostics;
mod object_tensor_contract;
mod owned_tensor_contract;

#[cfg(feature = "ndarray")]
type ArrayF32 = ndarray::Array<f32, ndarray::IxDyn>;
#[cfg(feature = "ndarray")]
type ArrayI32 = ndarray::Array<i32, ndarray::IxDyn>;

/// Seed-once regression shared by the NumPy and object backends: build all four adapters over
/// the `continuous_env`, `discrete_env`, `multibinary_env` and `multidiscrete_env` objects in
/// `locals` with seed 13, reset each twice, and assert only the first reset received the seed.
#[cfg(feature = "python")]
fn assert_python_adapters_seed_only_first_reset(
    py: pyo3::Python<'_>,
    locals: &pyo3::Bound<'_, PyDict>,
) {
    use gymnasium_core::{
        Env, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig, PythonMultiBinaryActionEnv,
        PythonMultiDiscreteActionEnv, RenderMode,
    };
    use pyo3::types::{PyAnyMethods, PyDictMethods};

    let seeded_config = |env_id: &str| PythonEnvConfig {
        env_id: env_id.to_string(),
        seed: Some(13),
        render_mode: RenderMode::None,
    };

    let assert_seeded_once_then_unseeded = |py_env: &pyo3::Bound<'_, pyo3::PyAny>| {
        let seeds_seen: Vec<Option<u64>> = py_env
            .getattr("seeds_seen")
            .expect("seed-once fixture exposes its recorded seeds")
            .extract()
            .expect("recorded fixture seeds are optional integers");
        assert_eq!(seeds_seen, vec![Some(13), None]);
    };

    let continuous_object = locals
        .get_item("continuous_env")
        .expect("Python locals lookup succeeds")
        .expect("seed-once fixture defines continuous_env")
        .unbind();
    let mut continuous_env =
        PythonEnv::<f32>::from_py_env(seeded_config("seed-once-continuous"), continuous_object)
            .expect("continuous Python fixture satisfies the adapter contract");
    continuous_env
        .reset()
        .expect("first continuous reset applies the configured seed");
    continuous_env
        .reset()
        .expect("second continuous reset omits the seed");
    assert_seeded_once_then_unseeded(continuous_env.env.bind(py));

    let discrete_object = locals
        .get_item("discrete_env")
        .expect("Python locals lookup succeeds")
        .expect("seed-once fixture defines discrete_env")
        .unbind();
    let mut discrete_env = PythonDiscreteActionEnv::<f32>::from_py_env(
        seeded_config("seed-once-discrete"),
        discrete_object,
    )
    .expect("discrete Python fixture satisfies the adapter contract");
    discrete_env
        .reset()
        .expect("first discrete reset applies the configured seed");
    discrete_env
        .reset()
        .expect("second discrete reset omits the seed");
    assert_seeded_once_then_unseeded(discrete_env.env.bind(py));

    let multibinary_object = locals
        .get_item("multibinary_env")
        .expect("Python locals lookup succeeds")
        .expect("seed-once fixture defines multibinary_env")
        .unbind();
    let mut multibinary_env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
        seeded_config("seed-once-multibinary"),
        multibinary_object,
    )
    .expect("multibinary Python fixture satisfies the adapter contract");
    multibinary_env
        .reset()
        .expect("first multibinary reset applies the configured seed");
    multibinary_env
        .reset()
        .expect("second multibinary reset omits the seed");
    assert_seeded_once_then_unseeded(multibinary_env.env.bind(py));

    let multidiscrete_object = locals
        .get_item("multidiscrete_env")
        .expect("Python locals lookup succeeds")
        .expect("seed-once fixture defines multidiscrete_env")
        .unbind();
    let mut multidiscrete_env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
        seeded_config("seed-once-multidiscrete"),
        multidiscrete_object,
    )
    .expect("multidiscrete Python fixture satisfies the adapter contract");
    multidiscrete_env
        .reset()
        .expect("first multidiscrete reset applies the configured seed");
    multidiscrete_env
        .reset()
        .expect("second multidiscrete reset omits the seed");
    assert_seeded_once_then_unseeded(multidiscrete_env.env.bind(py));
}
