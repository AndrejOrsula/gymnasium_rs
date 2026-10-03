//! Per-feature backend for the Python `Env` adapters.
//!
//! The `numpy` and `python` (object) observation backends share ~80% of their
//! adapter logic; the only real divergence is (a) the element bound on `T`,
//! (b) the observation tensor type, and (c) a handful of helpers that convert
//! between Rust and Python. This module exposes those divergent pieces behind a
//! single, feature-selected API so that `env.rs` can be written exactly once.
//!
//! Every public item below is declared *twice* — once per feature — with the
//! same name and the same signature, so downstream code never mentions a
//! backend-specific type.

#[cfg(feature = "numpy")]
use super::limits::PythonConversionBudget;
use super::transition::render_env_output;
#[cfg(feature = "numpy")]
use crate::TensorLike;
use crate::{DynSpaceSampleUniform, GymnasiumError, RenderMode, RenderOutput, Result, Space};
use pyo3::types::PyAnyMethods;

// ---------------------------------------------------------------------------
// NumPy observation backend
// ---------------------------------------------------------------------------

/// The observation / tensor type produced by this backend.
#[cfg(feature = "numpy")]
pub(crate) type ObsTensor<T> = pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>;

/// The element bound carried by every adapter over this backend.
///
/// `super::env` combines this with [`crate::DType`] (`Clone + 'static`), which
/// reproduces the original `numpy::Element + Clone + 'static` struct bound.
#[cfg(feature = "numpy")]
pub(crate) trait ObsElement: numpy::Element {}

#[cfg(feature = "numpy")]
impl<T: numpy::Element> ObsElement for T {}

/// Extract observation `index` from a Gymnasium step/reset output tuple.
#[cfg(feature = "numpy")]
pub(crate) fn extract_obs<T>(
    output: &pyo3::Bound<'_, pyo3::types::PyTuple>,
    index: usize,
    context: std::fmt::Arguments<'_>,
) -> Result<ObsTensor<T>>
where
    T: numpy::Element + crate::DType,
{
    let value = output.get_item(index)?;
    let value: pyo3::Bound<numpy::PyArray<T, numpy::IxDyn>> = value.cast_into().map_err(|err| {
        GymnasiumError::TypeError(format!(
            "Python Gymnasium {context} is not a NumPy array: {err}"
        ))
    })?;

    // Gymnasium envs may return strided views (CarRacing transposes its frame); copy those into
    // C order so the space check, which refuses non-contiguous tensors, sees the same values.
    let mut observation = value.unbind();
    observation.ensure_contiguous()?;
    Ok(observation)
}

/// Extract the `(low, high)` bound vectors of a Box space.
#[cfg(feature = "numpy")]
pub(crate) fn extract_box_bounds<T>(
    low: &pyo3::Bound<'_, pyo3::PyAny>,
    high: &pyo3::Bound<'_, pyo3::PyAny>,
) -> Result<(Vec<T>, Vec<T>)>
where
    T: numpy::Element + Clone + 'static,
{
    Ok((
        extract_numpy_box_bound(low, "Box.low")?,
        extract_numpy_box_bound(high, "Box.high")?,
    ))
}

#[cfg(feature = "numpy")]
fn extract_numpy_box_bound<T>(value: &pyo3::Bound<'_, pyo3::PyAny>, label: &str) -> Result<Vec<T>>
where
    T: numpy::Element + Clone + 'static,
{
    use crate::backend::TensorLike;

    let value: pyo3::Bound<numpy::PyArray<T, numpy::IxDyn>> = value
        .clone()
        .cast_into()
        .map_err(|err| GymnasiumError::TypeError(format!("NumPy {label} is invalid: {err}")))?;

    let budget = PythonConversionBudget::default();
    let shape = value.as_any().getattr("shape").map_err(|err| {
        GymnasiumError::TypeError(format!("NumPy {label} shape is invalid: {err}"))
    })?;
    super::limits::extract_shape(&shape, label, &budget)?;

    value
        .to_owned()
        .unbind()
        .to_vec()
        .map_err(|err| GymnasiumError::TypeError(format!("NumPy {label} is invalid: {err}")))
}

/// Validate an observation against the observation space.
#[cfg(feature = "numpy")]
pub(crate) fn validate_obs<T>(
    observation_space: &DynSpaceSampleUniform<T, ObsTensor<T>>,
    observation: &ObsTensor<T>,
    adapter_name: &str,
    method_name: &str,
) -> Result<()>
where
    T: Copy
        + num_traits::FromPrimitive
        + numpy::Element
        + rand::distr::uniform::SampleUniform
        + std::cmp::PartialOrd
        + std::fmt::Debug
        + 'static,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    let observation_check = observation_space.check(observation);
    if let Some(issue) = observation_check.issue() {
        return Err(GymnasiumError::ValueError(format!(
            "Observation returned by {adapter_name} {method_name} was rejected by the \
             observation space: {issue}"
        )));
    }

    Ok(())
}

/// Render the environment into an image/text/human output.
///
/// Image-mode output is always a NumPy `uint8` array under Python Gymnasium's
/// `rgb_array` render contract, regardless of the adapter's observation/action
/// element type — so this is deliberately *not* generic over the adapter's `T`.
#[cfg(feature = "numpy")]
pub(crate) fn render_output(
    env: &pyo3::Py<pyo3::types::PyAny>,
    render_mode: &RenderMode,
    adapter_name: &str,
) -> Result<RenderOutput> {
    render_env_output(env, render_mode, |render_output| {
        let render_output: pyo3::Bound<numpy::PyArray<u8, numpy::IxDyn>> =
            render_output.cast_into().map_err(|err| {
                GymnasiumError::TypeError(format!(
                    "Python Gymnasium {adapter_name} render output is not a NumPy array: {err}"
                ))
            })?;
        Ok(RenderOutput::opaque(render_output.unbind()))
    })
}

/// Convert an action tensor into a Python object for `env.step`.
///
/// The array carries the Rust element type (`uint64` for a `usize` MultiDiscrete action), which
/// Gymnasium's `MultiDiscrete.contains` refuses, so it is handed over as
/// `numpy.asarray(array, dtype=env.action_space.dtype)`, the array an agent would send. A space
/// without a dtype receives the array unchanged.
#[cfg(feature = "numpy")]
pub(crate) fn action_to_py<'py, A>(
    action: &pyo3::Py<numpy::PyArray<A, numpy::IxDyn>>,
    env: &pyo3::Bound<'py, pyo3::PyAny>,
) -> Result<pyo3::Bound<'py, pyo3::PyAny>>
where
    A: numpy::Element,
{
    use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};

    let py = env.py();
    let action = action.bind(py).clone().into_any();
    let action_space = env.getattr("action_space")?;
    if !action_space.hasattr("dtype")? {
        return Ok(action);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", action_space.getattr("dtype")?)?;
    Ok(py
        .import("numpy")?
        .call_method("asarray", (action,), Some(&kwargs))?)
}

/// Copy a NumPy action into the owned tensor consumed by validation and the
/// provider call. This keeps the object and NumPy action paths aligned: the
/// provider sees exactly the values that were checked.
#[cfg(feature = "numpy")]
pub(crate) fn snapshot_action<T>(action: ObsTensor<T>) -> Result<ObsTensor<T>>
where
    T: numpy::Element + Clone + 'static,
{
    let shape = action.shape().into_owned();
    PythonConversionBudget::default().validate_shape(&shape, "Python action")?;
    let values = action.to_vec()?;
    ObsTensor::from_shape_vec(&shape, values)
}

/// Wrap an action-validation error with `step` context (identity for numpy).
#[cfg(feature = "numpy")]
pub(crate) fn wrap_action_err(err: GymnasiumError, _context: &str) -> GymnasiumError {
    err
}

// ---------------------------------------------------------------------------
// Python object observation backend
// ---------------------------------------------------------------------------

/// The observation / tensor type produced by this backend.
#[cfg(all(feature = "python", not(feature = "numpy")))]
pub(crate) type ObsTensor<T> = super::tensor::PyTensor<T>;

/// The element bound carried by every adapter over this backend.
///
/// `super::env` combines this with [`crate::DType`] (`Clone + 'static`), which
/// reproduces the original `IntoPyObject + FromPyObject + Clone + 'static`
/// struct bound.
#[cfg(all(feature = "python", not(feature = "numpy")))]
pub(crate) trait ObsElement:
    for<'py> pyo3::IntoPyObject<'py> + for<'a, 'py> pyo3::FromPyObject<'a, 'py>
{
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
impl<T> ObsElement for T where
    T: for<'py> pyo3::IntoPyObject<'py> + for<'a, 'py> pyo3::FromPyObject<'a, 'py>
{
}

/// Extract observation `index` from a Gymnasium step/reset output tuple.
#[cfg(all(feature = "python", not(feature = "numpy")))]
pub(crate) fn extract_obs<T>(
    output: &pyo3::Bound<'_, pyo3::types::PyTuple>,
    index: usize,
    context: std::fmt::Arguments<'_>,
) -> Result<ObsTensor<T>>
where
    T: crate::DType + for<'py> pyo3::IntoPyObject<'py> + for<'a, 'py> pyo3::FromPyObject<'a, 'py>,
{
    super::tensor::PyTensor::from_py_any_with_context(&output.get_item(index)?, context)
}

/// Extract the `(low, high)` bound vectors of a Box space.
#[cfg(all(feature = "python", not(feature = "numpy")))]
pub(crate) fn extract_box_bounds<T>(
    low: &pyo3::Bound<'_, pyo3::PyAny>,
    high: &pyo3::Bound<'_, pyo3::PyAny>,
) -> Result<(Vec<T>, Vec<T>)>
where
    T: crate::DType + for<'py> pyo3::IntoPyObject<'py> + for<'a, 'py> pyo3::FromPyObject<'a, 'py>,
{
    Ok((
        extract_tensor_box_bound(low, "Box.low")?,
        extract_tensor_box_bound(high, "Box.high")?,
    ))
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
fn extract_tensor_box_bound<T>(value: &pyo3::Bound<'_, pyo3::PyAny>, label: &str) -> Result<Vec<T>>
where
    T: crate::DType + for<'py> pyo3::IntoPyObject<'py> + for<'a, 'py> pyo3::FromPyObject<'a, 'py>,
{
    use crate::backend::TensorLike;

    let value = super::tensor::PyTensor::<T>::from_py_any(value)
        .map_err(|err| wrap_python_box_bound_error(err, label))?;

    value
        .to_vec()
        .map_err(|err| wrap_python_box_bound_error(err, label))
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
fn wrap_python_box_bound_error(err: GymnasiumError, label: &str) -> GymnasiumError {
    match err {
        GymnasiumError::TypeError(message) => {
            GymnasiumError::TypeError(format!("Python object {label} is invalid: {message}"))
        }
        GymnasiumError::ValueError(message) => {
            GymnasiumError::ValueError(format!("Python object {label} is invalid: {message}"))
        }
        err => GymnasiumError::TypeError(format!("Python object {label} is invalid: {err}")),
    }
}

/// Validate an observation against the observation space.
#[cfg(all(feature = "python", not(feature = "numpy")))]
pub(crate) fn validate_obs<T>(
    observation_space: &DynSpaceSampleUniform<T, ObsTensor<T>>,
    observation: &ObsTensor<T>,
    adapter_name: &str,
    method_name: &str,
) -> Result<()>
where
    T: crate::DType + for<'py> pyo3::IntoPyObject<'py> + for<'a, 'py> pyo3::FromPyObject<'a, 'py>,
{
    let observation_check = observation_space.check(observation);
    if let Some(issue) = observation_check.issue() {
        return Err(GymnasiumError::ValueError(format!(
            "Observation returned by {adapter_name} {method_name} was rejected by the \
             observation space: {issue}"
        )));
    }

    Ok(())
}

/// Render the environment into an image/text/human output.
///
/// Image-mode output is always a NumPy `uint8` array under Python Gymnasium's
/// `rgb_array` render contract, regardless of the adapter's observation/action
/// element type — so this is deliberately *not* generic over the adapter's `T`.
/// `dtype` is validated *before* the `PyTensor::<u8>::from_py_any` conversion
/// below, which round-trips pixel values through `tolist()`: without the
/// upfront check, that conversion would silently coerce e.g. `float32` pixels
/// in `0..1` into `u8` (via each element's `FromPyObject` extraction) instead
/// of erroring, producing a corrupt frame rather than a clear failure. This
/// mirrors the strictness of the numpy-enabled `render_output` above, whose
/// `cast_into::<PyArray<u8, _>>` rejects any non-`uint8` dtype outright (but,
/// like that path, does not additionally constrain the array's shape).
///
/// The nested-list frame is charged against the shared conversion element
/// budget, one node per pixel channel plus one per list, so frames past
/// [`PYTHON_CONVERSION_MAX_ELEMENTS`](super::PYTHON_CONVERSION_MAX_ELEMENTS)
/// nodes are refused: a 500x500 RGB frame (Pendulum, Acrobot) needs 1,000,501.
/// Image rendering of frames that size needs the `numpy` feature.
#[cfg(all(feature = "python", not(feature = "numpy")))]
pub(crate) fn render_output(
    env: &pyo3::Py<pyo3::types::PyAny>,
    render_mode: &RenderMode,
    adapter_name: &str,
) -> Result<RenderOutput> {
    render_env_output(env, render_mode, |render_output| {
        ensure_uint8_render_dtype(&render_output, adapter_name)?;
        let render_output = super::tensor::PyTensor::<u8>::from_py_any_with_context(
            &render_output,
            format_args!("{adapter_name} render output"),
        )?;
        Ok(RenderOutput::opaque(render_output))
    })
}

/// Reject a Python render output whose NumPy `dtype` is not `uint8`, without
/// requiring the `numpy` Rust crate to introspect it: `dtype` (and `dtype.name`)
/// are plain Python attributes on any NumPy array regardless of which language
/// binding reads them.
#[cfg(all(feature = "python", not(feature = "numpy")))]
fn ensure_uint8_render_dtype(
    render_output: &pyo3::Bound<'_, pyo3::types::PyAny>,
    adapter_name: &str,
) -> Result<()> {
    let dtype = render_output.getattr("dtype").map_err(|err| {
        GymnasiumError::TypeError(format!(
            "Python Gymnasium {adapter_name} render output is not a NumPy array (no `dtype` \
             attribute): {err}"
        ))
    })?;
    let dtype_name: String = dtype
        .getattr("name")
        .and_then(|name| name.extract())
        .map_err(|err| {
            GymnasiumError::TypeError(format!(
                "Python Gymnasium {adapter_name} render output `dtype` has no readable `name`: \
                 {err}"
            ))
        })?;

    if dtype_name != "uint8" {
        return Err(GymnasiumError::TypeError(format!(
            "Python Gymnasium {adapter_name} render output has dtype '{dtype_name}', expected \
             'uint8' for rgb_array render frames"
        )));
    }

    Ok(())
}

/// Convert an action tensor into a Python object for `env.step`.
///
/// The tensor is a nested list, but Gymnasium array actions are NumPy arrays and environments
/// rely on it (CarRacing calls `action.astype`), so the list is handed over as
/// `numpy.asarray(list, dtype=env.action_space.dtype)`, the array an agent would send. A Gymnasium
/// environment always has NumPy loaded and dtyped spaces; without either the list is passed
/// unchanged.
#[cfg(all(feature = "python", not(feature = "numpy")))]
pub(crate) fn action_to_py<'py, A>(
    action: &super::tensor::PyTensor<A>,
    env: &pyo3::Bound<'py, pyo3::PyAny>,
) -> Result<pyo3::Bound<'py, pyo3::PyAny>>
where
    A: crate::DType,
{
    use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};

    let py = env.py();
    let action = action.as_py_any(py).clone();
    let modules = py.import("sys")?.getattr("modules")?;
    let Some(numpy) = modules
        .cast::<PyDict>()
        .ok()
        .map(|modules| modules.get_item("numpy"))
        .transpose()?
        .flatten()
    else {
        return Ok(action);
    };
    let action_space = env.getattr("action_space")?;
    if !action_space.hasattr("dtype")? {
        return Ok(action);
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", action_space.getattr("dtype")?)?;
    Ok(numpy.call_method("asarray", (action,), Some(&kwargs))?)
}

/// Consume the one owned action snapshot captured when a Python object was
/// imported. Observations retain their existing live-object representation;
/// action validation and forwarding share this snapshot.
#[cfg(all(feature = "python", not(feature = "numpy")))]
pub(crate) fn snapshot_action<T>(action: ObsTensor<T>) -> Result<ObsTensor<T>>
where
    T: crate::DType + ObsElement,
{
    action.into_action_snapshot()
}

/// Wrap an action-validation error with `step` context.
#[cfg(all(feature = "python", not(feature = "numpy")))]
pub(crate) fn wrap_action_err(err: GymnasiumError, context: &str) -> GymnasiumError {
    match err {
        GymnasiumError::SpaceError(message) => {
            GymnasiumError::SpaceError(format!("{context}: {message}"))
        }
        GymnasiumError::TypeError(message) => {
            GymnasiumError::TypeError(format!("{context}: {message}"))
        }
        GymnasiumError::ValueError(message) => {
            GymnasiumError::ValueError(format!("{context}: {message}"))
        }
        err => GymnasiumError::ValueError(format!("{context}: {err}")),
    }
}
