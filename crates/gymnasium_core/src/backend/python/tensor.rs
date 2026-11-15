use crate::space;
use crate::{BackendKind, DType, DeviceKind, GymnasiumError, Result, TensorLike};
use pyo3::types::{PyAnyMethods, PyList, PyListMethods, PyTuple, PyTupleMethods};
use pyo3::{Bound, FromPyObject, IntoPyObject, IntoPyObjectExt, Py, PyAny, Python};
use std::any;
use std::borrow::Cow;
#[cfg(all(feature = "python", not(feature = "numpy")))]
use std::fmt;
use std::marker::PhantomData;

use super::limits::{PythonConversionBudget, optional_shape};

/// Tensor backed by a Python object, with shape metadata and bounded value conversion.
#[derive(Debug)]
pub struct PyTensor<T: DType> {
    object: Py<PyAny>,
    /// Values captured while importing a caller-provided object. Action ingress
    /// materializes these values into one fresh Python object so validation and
    /// forwarding see the same snapshot; the original object remains available
    /// through the explicit Python-object accessors.
    captured_values: Option<Vec<T>>,
    shape: Vec<usize>,
    dtype: PhantomData<T>,
}

impl<T: DType> Clone for PyTensor<T> {
    fn clone(&self) -> Self {
        Python::attach(|py| Self {
            object: self.object.clone_ref(py),
            captured_values: self.captured_values.clone(),
            shape: self.shape.clone(),
            dtype: PhantomData,
        })
    }
}

impl<T: DType> PyTensor<T> {
    /// Import a Python object and retain one bounded value capture.
    ///
    /// Later [`TensorLike::to_vec`] reads use this
    /// capture, while [`Self::as_py_any`] and [`Self::into_py_any`] continue to
    /// expose the original Python object. Adapter observations use their
    /// private live-object import path; action callers use this constructor.
    /// Live shape metadata is still checked on each read: a later shape change
    /// or failing shape getter is rejected, preserving the tensor's shape contract.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::TypeError`] when probing `shape` or `tolist`
    /// fails, `tolist()` raises, the declared shape is not a sequence of
    /// non-negative integers, the nested value is ragged or not a list/tuple of
    /// `T`-convertible leaves, or the realized element count or nesting
    /// disagrees with the declared shape. Returns [`GymnasiumError::ValueError`]
    /// when the default Python conversion depth, rank or element budget is
    /// exceeded, the object graph is cyclic, or the shape's element count
    /// overflows. A Python exception raised while indexing a sequence surfaces
    /// as [`GymnasiumError::PyError`].
    pub fn from_py_any<'py>(object: &Bound<'py, PyAny>) -> Result<Self>
    where
        T: for<'object> FromPyObject<'object, 'py>,
    {
        Self::from_py_any_inner(object, true)
    }

    fn from_py_any_inner<'py>(object: &Bound<'py, PyAny>, capture_values: bool) -> Result<Self>
    where
        T: for<'object> FromPyObject<'object, 'py>,
    {
        // Inspect caller-provided shape metadata before invoking an arbitrary
        // `tolist()` implementation. A declared product or nested-list tree
        // that is too large must fail without materializing the provider's
        // object graph.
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
            captured_values: capture_values.then_some(values),
            shape,
            dtype: PhantomData,
        })
    }

    #[cfg(all(feature = "python", not(feature = "numpy")))]
    pub(crate) fn from_py_any_with_context<'py>(
        object: &Bound<'py, PyAny>,
        context: fmt::Arguments<'_>,
    ) -> Result<Self>
    where
        T: for<'object> FromPyObject<'object, 'py>,
    {
        // Adapter observations retain their pre-existing live-object reads. Action callers use
        // the public `from_py_any` constructor, which keeps the bounded import capture for
        // wrapper/vector validation and action ingress.
        Self::from_py_any_inner(object, false)
            .map_err(|err| with_python_tensor_context(err, context))
    }

    /// Borrows the original Python object without copying or converting it.
    #[must_use]
    pub fn as_py_any<'py>(&self, py: Python<'py>) -> &Bound<'py, PyAny> {
        self.object.bind(py)
    }

    /// Returns the original Python object, consuming this tensor wrapper.
    #[must_use]
    pub fn into_py_any(self) -> Py<PyAny> {
        self.object
    }

    /// Consume this tensor as one owned action snapshot. Imported values reuse
    /// their capture; tensors built locally are copied from their owned list.
    #[cfg(all(feature = "python", not(feature = "numpy")))]
    pub(crate) fn into_action_snapshot(self) -> Result<Self>
    where
        T: for<'py> IntoPyObject<'py> + for<'object, 'py> FromPyObject<'object, 'py>,
    {
        let shape = self.shape.clone();
        let values = self.to_vec()?;
        Self::from_shape_vec(&shape, values)
    }
}

impl<T> TensorLike<T> for PyTensor<T>
where
    T: DType + for<'py> IntoPyObject<'py> + for<'object, 'py> FromPyObject<'object, 'py>,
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
                captured_values: None,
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
            // Action imports are admitted through one bounded `tolist()` conversion. Reusing
            // that capture keeps wrapper and vector validation on the same values that action
            // ingress will consume, while preserving the original Python object for observation
            // forwarding through `as_py_any`. Adapter observations use the live-object import
            // path above; tensors built by `from_shape_vec` also retain live nested-list reads.
            if let Some(values) = &self.captured_values {
                return Ok(values.clone());
            }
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
fn with_python_tensor_context(err: GymnasiumError, context: fmt::Arguments<'_>) -> GymnasiumError {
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
    T: for<'object> FromPyObject<'object, 'py>,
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

/// Charge one budget node for `object` itself, then infer its shape. A
/// container charges each of its children as it is entered, so the total
/// matches [`PythonConversionBudget::validate_nested_shape`]: containers plus
/// scalar elements, each counted once.
fn infer_shape<'py, T>(
    object: &Bound<'py, PyAny>,
    budget: &mut PythonConversionBudget,
) -> Result<Vec<usize>>
where
    T: for<'object> FromPyObject<'object, 'py>,
{
    budget.charge_elements(1, "tensor")?;
    infer_node_shape::<T>(object, budget)
}

fn infer_node_shape<'py, T>(
    object: &Bound<'py, PyAny>,
    budget: &mut PythonConversionBudget,
) -> Result<Vec<usize>>
where
    T: for<'object> FromPyObject<'object, 'py>,
{
    if object.extract::<T>().is_ok() {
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
        any::type_name::<T>()
    )))
}

fn infer_sequence_shape<'py, T, F>(
    len: usize,
    mut item: F,
    budget: &mut PythonConversionBudget,
) -> Result<Vec<usize>>
where
    T: for<'object> FromPyObject<'object, 'py>,
    F: FnMut(usize) -> pyo3::PyResult<Bound<'py, PyAny>>,
{
    budget.charge_elements(len, "tensor")?;
    if len == 0 {
        return Ok(vec![0]);
    }

    let first = item(0)?;
    let child_shape = infer_node_shape::<T>(&first, budget)?;
    for index in 1..len {
        let next = item(index)?;
        let next_shape = infer_node_shape::<T>(&next, budget)?;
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

/// Charge one budget node for `object` itself, then flatten it with the same
/// per-node accounting as [`infer_shape`].
fn flatten_values<'py, T>(
    object: &Bound<'py, PyAny>,
    values: &mut Vec<T>,
    budget: &mut PythonConversionBudget,
) -> Result<()>
where
    T: for<'object> FromPyObject<'object, 'py>,
{
    budget.charge_elements(1, "tensor")?;
    flatten_node_values::<T>(object, values, budget)
}

fn flatten_node_values<'py, T>(
    object: &Bound<'py, PyAny>,
    values: &mut Vec<T>,
    budget: &mut PythonConversionBudget,
) -> Result<()>
where
    T: for<'object> FromPyObject<'object, 'py>,
{
    if let Ok(value) = object.extract::<T>() {
        values.push(value);
        return Ok(());
    }

    if let Ok(list) = object.cast::<PyList>() {
        return budget.with_object(object, "tensor", |budget| {
            budget.charge_elements(list.len(), "tensor")?;
            for index in 0..list.len() {
                let item = list.get_item(index)?;
                flatten_node_values::<T>(&item, values, budget)?;
            }
            Ok(())
        });
    }

    if let Ok(tuple) = object.cast::<PyTuple>() {
        return budget.with_object(object, "tensor", |budget| {
            budget.charge_elements(tuple.len(), "tensor")?;
            for item in tuple {
                flatten_node_values::<T>(&item, values, budget)?;
            }
            Ok(())
        });
    }

    Err(GymnasiumError::TypeError(format!(
        "Python object cannot be flattened into values of {}",
        any::type_name::<T>()
    )))
}

fn element_count(shape: &[usize]) -> Result<usize> {
    space::checked_element_count(shape).ok_or_else(|| {
        GymnasiumError::ValueError(format!(
            "Python tensor shape element count overflows usize ({shape:?})"
        ))
    })
}
