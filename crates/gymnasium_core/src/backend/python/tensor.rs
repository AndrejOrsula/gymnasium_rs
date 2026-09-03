use crate::{BackendKind, DType, DeviceKind, GymnasiumError, Result, TensorLike};
use pyo3::{
    types::{PyAnyMethods, PyList, PyListMethods, PyTuple, PyTupleMethods},
    Bound, FromPyObject, IntoPyObject, IntoPyObjectExt, Py, PyAny, Python,
};
use std::{borrow::Cow, marker::PhantomData};

use super::limits::{optional_shape, PythonConversionBudget};

pub struct PyTensor<T: DType> {
    object: Py<PyAny>,
    shape: Vec<usize>,
    dtype: PhantomData<T>,
}

impl<T: DType> Clone for PyTensor<T> {
    fn clone(&self) -> Self {
        Python::attach(|py| Self {
            object: self.object.clone_ref(py),
            shape: self.shape.clone(),
            dtype: PhantomData,
        })
    }
}

impl<T: DType> PyTensor<T> {
    pub fn from_py_any<'py>(object: &Bound<'py, PyAny>) -> Result<Self>
    where
        T: for<'a> FromPyObject<'a, 'py>,
    {
        // Inspect caller-provided shape metadata before invoking an arbitrary
        // `tolist()` implementation. A declared product that is too large
        // must fail without materializing the provider's object graph.
        let shape_budget = PythonConversionBudget::default();
        let declared_shape = optional_shape(object, "tensor", &shape_budget)?;
        let converted = if object.hasattr("tolist").map_err(|err| {
            GymnasiumError::TypeError(format!(
                "Python object tolist availability check failed: {err}"
            ))
        })? {
            object.call_method0("tolist").map_err(|err| {
                GymnasiumError::TypeError(format!("Python object tolist() failed: {err}"))
            })?
        } else {
            object.clone()
        };

        let shape = if let Some(shape) = declared_shape {
            shape
        } else {
            let mut budget = PythonConversionBudget::default();
            infer_shape::<T>(&converted, &mut budget)?
        };

        let mut values = Vec::new();
        let mut budget = PythonConversionBudget::default();
        flatten_values::<T>(&converted, &mut values, &mut budget)?;
        let expected = element_count(&shape)?;
        if values.len() != expected {
            return Err(GymnasiumError::TypeError(format!(
                "Python object shape {shape:?} implies {expected} elements but conversion found {}",
                values.len()
            )));
        }
        // A `shape` attribute is caller-provided metadata; require the realized
        // structure to agree with it (element count alone cannot detect e.g. a
        // claimed [2, 2] realized as [1, 4]).
        validate_realized_shape::<T>(&converted, &shape)?;

        Ok(Self {
            object: object.clone().unbind(),
            shape,
            dtype: PhantomData,
        })
    }

    #[cfg(all(feature = "python", not(feature = "numpy")))]
    pub(crate) fn from_py_any_with_context<'py>(
        object: &Bound<'py, PyAny>,
        context: std::fmt::Arguments<'_>,
    ) -> Result<Self>
    where
        T: for<'a> FromPyObject<'a, 'py>,
    {
        Self::from_py_any(object).map_err(|err| with_python_tensor_context(err, context))
    }

    pub fn as_py_any<'py>(&self, py: Python<'py>) -> &Bound<'py, PyAny> {
        self.object.bind(py)
    }

    pub fn into_py_any(self) -> Py<PyAny> {
        self.object
    }
}

impl<T> TensorLike<T> for PyTensor<T>
where
    T: DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    fn backend(&self) -> BackendKind {
        BackendKind::PythonObject
    }

    fn device(&self) -> DeviceKind {
        DeviceKind::Cpu
    }

    fn shape(&self) -> Cow<'_, [usize]> {
        Cow::Borrowed(&self.shape)
    }

    fn from_shape_vec(shape: &[usize], data: Vec<T>) -> Result<Self>
    where
        Self: Sized,
    {
        PythonConversionBudget::default().validate_nested_shape(shape, "tensor")?;
        let expected = element_count(shape)?;
        if data.len() != expected {
            return Err(GymnasiumError::ValueError(format!(
                "Python tensor shape {shape:?} requires {expected} values but got {}",
                data.len()
            )));
        }

        Python::attach(|py| {
            let mut offset = 0;
            let object = build_nested_object(py, shape, &data, &mut offset)?;
            Ok(Self {
                object,
                shape: shape.to_vec(),
                dtype: PhantomData,
            })
        })
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    fn ensure_contiguous(&mut self) -> Result<()> {
        Ok(())
    }

    fn to_vec(&self) -> Result<Vec<T>> {
        Python::attach(|py| {
            let object = self.object.bind(py);
            // Reject externally mutated shape metadata before invoking an
            // arbitrary Python conversion protocol. Besides producing the
            // owning shape error, this avoids allocation or side effects from
            // `tolist()` for an object that can no longer satisfy this tensor's
            // recorded contract.
            validate_live_shape_metadata(object, &self.shape)?;
            PythonConversionBudget::default().validate_shape(&self.shape, "tensor")?;
            let converted = if object.hasattr("tolist").map_err(|err| {
                GymnasiumError::TypeError(format!(
                    "Python tensor tolist availability check failed: {err}"
                ))
            })? {
                object.call_method0("tolist").map_err(|err| {
                    GymnasiumError::TypeError(format!("Python tensor tolist() failed: {err}"))
                })?
            } else {
                object.clone()
            };
            // `tolist()` itself is arbitrary Python code and may mutate a
            // shape-bearing object, so retain the post-conversion check as
            // well as the pre-conversion guard above.
            validate_live_shape_metadata(object, &self.shape)?;
            let mut values = Vec::new();
            let mut budget = PythonConversionBudget::default();
            flatten_values::<T>(&converted, &mut values, &mut budget)?;
            let expected = element_count(&self.shape)?;
            if values.len() != expected {
                return Err(GymnasiumError::TypeError(format!(
                    "Python tensor shape {:?} implies {expected} elements but conversion found {}",
                    self.shape,
                    values.len()
                )));
            }
            // The live Python object stays externally mutable behind the shape
            // metadata recorded at construction; re-validate the realized
            // structure so a same-count reshape cannot silently flatten wrong.
            validate_realized_shape::<T>(&converted, &self.shape)?;
            Ok(values)
        })
    }
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
fn with_python_tensor_context(
    err: GymnasiumError,
    context: std::fmt::Arguments<'_>,
) -> GymnasiumError {
    match err {
        GymnasiumError::TypeError(message) => {
            GymnasiumError::TypeError(format!("{context}: {message}"))
        }
        GymnasiumError::ValueError(message) => {
            GymnasiumError::ValueError(format!("{context}: {message}"))
        }
        err => GymnasiumError::TypeError(format!("{context}: {err}")),
    }
}

fn build_nested_object<'py, T>(
    py: Python<'py>,
    shape: &[usize],
    data: &[T],
    offset: &mut usize,
) -> Result<Py<PyAny>>
where
    T: DType + IntoPyObject<'py>,
{
    if shape.is_empty() {
        let value = data.get(*offset).ok_or_else(|| {
            GymnasiumError::ValueError("Python tensor scalar conversion ran out of values".into())
        })?;
        *offset += 1;
        return Ok(value.clone().into_py_any(py)?);
    }

    let children = (0..shape[0])
        .map(|_| build_nested_object(py, &shape[1..], data, offset))
        .collect::<Result<Vec<_>>>()?;
    Ok(PyList::new(py, children)?.into_any().unbind())
}

fn validate_live_shape_metadata(object: &Bound<'_, PyAny>, recorded: &[usize]) -> Result<()> {
    let budget = PythonConversionBudget::default();
    let Some(live) = optional_shape(object, "tensor", &budget)? else {
        return Ok(());
    };
    if live != recorded {
        return Err(GymnasiumError::TypeError(format!(
            "Python tensor live shape metadata {live:?} disagrees with recorded shape metadata \
             {recorded:?}; the tensor was not modified"
        )));
    }
    Ok(())
}

/// Validate the realized (live) structure of a converted Python value against the
/// recorded shape metadata.
///
/// The underlying Python object stays externally mutable after construction, so
/// recorded shape metadata can go stale in ways a bare element count cannot detect
/// (e.g. a `[2, 2]` list mutated into `[1, 4]`). The observable structure of a
/// nested list representation ends at the first zero-sized dimension (an empty
/// list carries no deeper nesting), so the inferred shape is compared against the
/// recorded shape truncated just after its first zero; zero-element tensors thus
/// remain fully supported. This is a read-side check: on error the tensor was not
/// modified.
fn validate_realized_shape<'py, T>(converted: &Bound<'py, PyAny>, recorded: &[usize]) -> Result<()>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    let mut budget = PythonConversionBudget::default();
    let observed = infer_shape::<T>(converted, &mut budget)?;
    let observable = match recorded.iter().position(|&dim| dim == 0) {
        Some(index) => &recorded[..=index],
        None => recorded,
    };
    if observed != observable {
        return Err(GymnasiumError::TypeError(format!(
            "Python tensor realized shape {observed:?} disagrees with recorded shape metadata \
             {recorded:?}; the tensor was not modified"
        )));
    }
    Ok(())
}

fn infer_shape<'py, T>(
    object: &Bound<'py, PyAny>,
    budget: &mut PythonConversionBudget,
) -> Result<Vec<usize>>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    if object.extract::<T>().is_ok() {
        budget.charge_elements(1, "tensor")?;
        return Ok(Vec::new());
    }

    if let Ok(list) = object.cast::<PyList>() {
        return budget.with_object(object, "tensor", |budget| {
            infer_sequence_shape::<T, _>(list.len(), |index| list.get_item(index), budget)
        });
    }

    if let Ok(tuple) = object.cast::<PyTuple>() {
        return budget.with_object(object, "tensor", |budget| {
            infer_sequence_shape::<T, _>(tuple.len(), |index| tuple.get_item(index), budget)
        });
    }

    Err(GymnasiumError::TypeError(format!(
        "Python object cannot be converted into a scalar or sequence of {}",
        std::any::type_name::<T>()
    )))
}

fn infer_sequence_shape<'py, T, F>(
    len: usize,
    mut item: F,
    budget: &mut PythonConversionBudget,
) -> Result<Vec<usize>>
where
    T: for<'a> FromPyObject<'a, 'py>,
    F: FnMut(usize) -> pyo3::PyResult<Bound<'py, PyAny>>,
{
    budget.charge_elements(len, "tensor")?;
    if len == 0 {
        return Ok(vec![0]);
    }

    let first = item(0)?;
    let child_shape = infer_shape::<T>(&first, budget)?;
    for index in 1..len {
        let next = item(index)?;
        let next_shape = infer_shape::<T>(&next, budget)?;
        if next_shape != child_shape {
            return Err(GymnasiumError::TypeError(format!(
                "Python sequence has ragged shape: first child {child_shape:?}, child {index} \
                 {next_shape:?}"
            )));
        }
    }

    let mut shape = Vec::with_capacity(child_shape.len() + 1);
    shape.push(len);
    shape.extend(child_shape);
    budget.validate_shape(&shape, "tensor")?;
    Ok(shape)
}

fn flatten_values<'py, T>(
    object: &Bound<'py, PyAny>,
    values: &mut Vec<T>,
    budget: &mut PythonConversionBudget,
) -> Result<()>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    if let Ok(value) = object.extract::<T>() {
        budget.charge_elements(1, "tensor")?;
        values.push(value);
        return Ok(());
    }

    if let Ok(list) = object.cast::<PyList>() {
        return budget.with_object(object, "tensor", |budget| {
            budget.charge_elements(list.len(), "tensor")?;
            for index in 0..list.len() {
                let item = list.get_item(index)?;
                flatten_values::<T>(&item, values, budget)?;
            }
            Ok(())
        });
    }

    if let Ok(tuple) = object.cast::<PyTuple>() {
        return budget.with_object(object, "tensor", |budget| {
            budget.charge_elements(tuple.len(), "tensor")?;
            for index in 0..tuple.len() {
                let item = tuple.get_item(index)?;
                flatten_values::<T>(&item, values, budget)?;
            }
            Ok(())
        });
    }

    Err(GymnasiumError::TypeError(format!(
        "Python object cannot be flattened into values of {}",
        std::any::type_name::<T>()
    )))
}

fn element_count(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |count, dim| {
        count.checked_mul(*dim).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Python tensor shape element count overflows usize ({shape:?})"
            ))
        })
    })
}
