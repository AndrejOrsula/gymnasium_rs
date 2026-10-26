//! Private reset/step conversion owner (see the seam map in [`super`]):
//! scalar and vector reset/step returns to Python tuples, observations to
//! NumPy arrays, and batched observation splitting.

use gymnasium::{Info, VectorEnv as RustVectorEnv, VectorInfo, VectorStepReturn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::ClassicObservation;

pub(crate) fn reset_to_py(
    py: Python<'_>,
    observation: ClassicObservation,
    info: Info,
) -> PyResult<Py<PyAny>> {
    let observation = observation_to_py(py, observation)?;
    let info = super::info::info_to_py(py, info)?;
    Ok(PyTuple::new(py, [observation, info])?.into_any().unbind())
}

pub(crate) fn step_to_py(
    py: Python<'_>,
    observation: ClassicObservation,
    reward: f32,
    terminated: bool,
    truncated: bool,
    info: Info,
) -> PyResult<Py<PyAny>> {
    let observation = observation_to_py(py, observation)?;
    let reward = reward.into_pyobject(py)?.into_any().unbind();
    let terminated = terminated.into_pyobject(py)?.to_owned().into_any().unbind();
    let truncated = truncated.into_pyobject(py)?.to_owned().into_any().unbind();
    let info = super::info::info_to_py(py, info)?;
    Ok(
        PyTuple::new(py, [observation, reward, terminated, truncated, info])?
            .into_any()
            .unbind(),
    )
}

pub(crate) fn vector_reset_to_py(
    py: Python<'_>,
    observations: ClassicObservation,
    infos: VectorInfo,
) -> PyResult<Py<PyAny>> {
    let observations = observation_to_py(py, observations)?;
    let infos = super::info::vector_info_to_py(py, &infos)?;
    Ok(PyTuple::new(py, [observations, infos])?.into_any().unbind())
}

pub(crate) fn vector_step_to_py<V>(
    py: Python<'_>,
    step: VectorStepReturn<V>,
    expected_num_envs: usize,
) -> PyResult<Py<PyAny>>
where
    V: RustVectorEnv<DType = f32, BatchedTensorLike = ClassicObservation, RewardType = f32>,
{
    let infos = super::info::vector_step_info_to_py(py, &step, expected_num_envs)?;
    let observations = observation_to_py(py, step.observations)?;
    let rewards = crate::numpy_array_f32(py, &[step.rewards.len()], &step.rewards)?;
    let terminations = crate::numpy_array_bool(py, &[step.terminations.len()], &step.terminations)?;
    let truncations = crate::numpy_array_bool(py, &[step.truncations.len()], &step.truncations)?;

    Ok(PyTuple::new(
        py,
        [observations, rewards, terminations, truncations, infos],
    )?
    .into_any()
    .unbind())
}

pub(super) fn observation_to_py(
    py: Python<'_>,
    observation: ClassicObservation,
) -> PyResult<Py<PyAny>> {
    use gymnasium::TensorLike;

    // A standard-layout batch is already C-order memory: copy it once, straight
    // into the NumPy array's buffer. Any other layout keeps the logical-order
    // `to_vec()` gather. Both feed the same values, shape, and dtype.
    if let Some(data) = observation.as_slice() {
        return super::numpy::numpy_array_f32_from_slice(py, observation.shape(), data);
    }
    let data = observation.to_vec().map_err(crate::gymnasium_error_to_py)?;
    crate::numpy_array_f32(py, observation.shape(), &data)
}

pub(super) fn split_batched_observations(
    observations: &ClassicObservation,
) -> PyResult<Vec<ClassicObservation>> {
    let shape = observations.shape();
    let Some((&num_envs, single_shape)) = shape.split_first() else {
        return Err(PyValueError::new_err(
            "Batched observations must have a leading num_envs dimension",
        ));
    };
    gymnasium::split_batched_tensor::<f32, ClassicObservation>(observations, num_envs, single_shape)
        .map_err(crate::gymnasium_error_to_py)
}
