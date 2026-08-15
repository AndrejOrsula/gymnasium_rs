//! Private space-conversion owner (see the seam map in [`super`]): Rust
//! `DiscreteSpace`/`BoxSpace` metadata to Python `gymnasium.spaces` objects,
//! including the batched MultiDiscrete/Box layouts the vector adapter
//! exposes.

use gymnasium::space::{BoxBounds, BoxSpace, DiscreteSpace};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyAnyMethods, PyDict, PyDictMethods, PyModule};

use super::numpy::numpy_array_f32;

#[cfg(feature = "envs")]
pub(crate) fn discrete_space_to_py(py: Python<'_>, space: &DiscreteSpace) -> PyResult<Py<PyAny>> {
    let gymnasium = PyModule::import(py, "gymnasium")?;
    let spaces = gymnasium.getattr("spaces")?;
    let discrete = spaces.getattr("Discrete")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("start", space.start())?;
    Ok(discrete
        .call((space.end() - space.start(),), Some(&kwargs))?
        .unbind())
}

#[cfg(feature = "envs")]
pub(crate) fn multi_discrete_space_to_py(
    py: Python<'_>,
    space: &DiscreteSpace,
    num_envs: usize,
) -> PyResult<Py<PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let gymnasium = PyModule::import(py, "gymnasium")?;
    let spaces = gymnasium.getattr("spaces")?;
    let multi_discrete = spaces.getattr("MultiDiscrete")?;
    let n = space.end() - space.start();
    let nvec = vec![n; num_envs];
    let start = vec![space.start(); num_envs];
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("int64")?)?;
    kwargs.set_item("start", start)?;
    Ok(multi_discrete.call((nvec,), Some(&kwargs))?.unbind())
}

#[cfg(feature = "envs")]
pub(crate) fn box_space_f32_to_py(py: Python<'_>, space: &BoxSpace<f32>) -> PyResult<Py<PyAny>> {
    let shape = space.shape();
    let num_elements = shape.iter().try_fold(1_usize, |total, dim| {
        total.checked_mul(*dim).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Box space shape element count overflows usize: {shape:?}"
            ))
        })
    })?;
    let (low, high) = match space.bounds() {
        BoxBounds::Identical((low, high)) => (vec![*low; num_elements], vec![*high; num_elements]),
        BoxBounds::Independent(bounds) => {
            let low = bounds.iter().map(|(low, _)| *low).collect::<Vec<_>>();
            let high = bounds.iter().map(|(_, high)| *high).collect::<Vec<_>>();
            (low, high)
        }
    };

    let low = numpy_array_f32(py, shape, low)?;
    let high = numpy_array_f32(py, shape, high)?;
    let numpy = PyModule::import(py, "numpy")?;
    let gymnasium = PyModule::import(py, "gymnasium")?;
    let spaces = gymnasium.getattr("spaces")?;
    let box_space = spaces.getattr("Box")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("float32")?)?;
    Ok(box_space.call((low, high), Some(&kwargs))?.unbind())
}

#[cfg(feature = "envs")]
pub(crate) fn batched_box_space_f32_to_py(
    py: Python<'_>,
    space: &BoxSpace<f32>,
    num_envs: usize,
) -> PyResult<Py<PyAny>> {
    let single_shape = space.shape();
    let single_elements = single_shape.iter().try_fold(1_usize, |total, dim| {
        total.checked_mul(*dim).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Box space shape element count overflows usize: {single_shape:?}"
            ))
        })
    })?;
    let num_elements = single_elements.checked_mul(num_envs).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Batched Box space element count overflows usize: num_envs={num_envs}, shape={single_shape:?}"
        ))
    })?;
    let (single_low, single_high) = match space.bounds() {
        BoxBounds::Identical((low, high)) => {
            (vec![*low; single_elements], vec![*high; single_elements])
        }
        BoxBounds::Independent(bounds) => {
            let low = bounds.iter().map(|(low, _)| *low).collect::<Vec<_>>();
            let high = bounds.iter().map(|(_, high)| *high).collect::<Vec<_>>();
            (low, high)
        }
    };

    let mut low = Vec::with_capacity(num_elements);
    let mut high = Vec::with_capacity(num_elements);
    for _ in 0..num_envs {
        low.extend_from_slice(&single_low);
        high.extend_from_slice(&single_high);
    }

    let mut batched_shape = Vec::with_capacity(single_shape.len() + 1);
    batched_shape.push(num_envs);
    batched_shape.extend_from_slice(single_shape);
    let low = numpy_array_f32(py, &batched_shape, low)?;
    let high = numpy_array_f32(py, &batched_shape, high)?;
    let numpy = PyModule::import(py, "numpy")?;
    let gymnasium = PyModule::import(py, "gymnasium")?;
    let spaces = gymnasium.getattr("spaces")?;
    let box_space = spaces.getattr("Box")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("float32")?)?;
    Ok(box_space.call((low, high), Some(&kwargs))?.unbind())
}
