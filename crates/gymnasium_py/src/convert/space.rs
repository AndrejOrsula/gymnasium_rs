//! Private space-conversion owner (see the seam map in [`super`]): Rust
//! `DiscreteSpace`/`BoxSpace` metadata to Python `gymnasium.spaces` objects,
//! including the batched MultiDiscrete/Box layouts the vector adapter
//! exposes.

use gymnasium::space::{BoxBounds, BoxSpace, DiscreteSpace};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyAnyMethods, PyDict, PyDictMethods, PyModule};

use super::limits::PythonConversionBudget;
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
    let budget = PythonConversionBudget::default();
    budget.validate_shape(&[num_envs], "MultiDiscrete space")?;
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
    let budget = PythonConversionBudget::default();
    // `validate_shape` already reports the element count, matching how
    // `batched_box_space_f32_to_py` below consumes it.
    let num_elements = budget.validate_shape(shape, "Box space")?;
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
    let budget = PythonConversionBudget::default();
    let single_elements = budget.validate_shape(single_shape, "Box space")?;
    let mut batched_shape = Vec::with_capacity(single_shape.len() + 1);
    batched_shape.push(num_envs);
    batched_shape.extend_from_slice(single_shape);
    let num_elements = budget.validate_shape(&batched_shape, "batched Box space")?;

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

#[cfg(all(test, feature = "envs"))]
mod tests {
    use super::*;

    #[test]
    fn batched_box_preflights_worker_shape_before_repeating_bounds() {
        let space = BoxSpace::new_identical_bounds(vec![0], -1.0_f32, 1.0_f32).unwrap();
        let too_many_workers = PythonConversionBudget::default().limits().max_elements() + 1;

        Python::initialize();
        Python::attach(|py| {
            let error = match batched_box_space_f32_to_py(py, &space, too_many_workers) {
                Ok(_) => panic!("an oversized batched Box shape must be rejected"),
                Err(error) => error,
            };
            assert!(error.to_string().contains("budget"), "{error}");
        });
    }
}
