use crate::{BackendKind, DType, DeviceKind, GymnasiumError, Result, TensorLike};
use pyo3::{
    types::{PyAnyMethods, PyList, PyListMethods, PyTuple, PyTupleMethods},
    Bound, FromPyObject, IntoPyObject, IntoPyObjectExt, Py, PyAny, Python,
};
use std::{borrow::Cow, marker::PhantomData};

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

        let shape = if object.hasattr("shape").map_err(|err| {
            GymnasiumError::TypeError(format!(
                "Python object shape availability check failed: {err}"
            ))
        })? {
            object
                .getattr("shape")
                .map_err(|err| {
                    GymnasiumError::TypeError(format!("Python object shape access failed: {err}"))
                })?
                .extract::<Vec<usize>>()
                .map_err(|err| {
                    GymnasiumError::TypeError(format!("Python object shape is invalid: {err}"))
                })?
        } else {
            infer_shape::<T>(&converted)?
        };

        let mut values = Vec::new();
        flatten_values::<T>(&converted, &mut values)?;
        let expected = element_count(&shape)?;
        if values.len() != expected {
            return Err(GymnasiumError::TypeError(format!(
                "Python object shape {shape:?} implies {expected} elements but conversion found {}",
                values.len()
            )));
        }

        Ok(Self {
            object: object.clone().unbind(),
            shape,
            dtype: PhantomData,
        })
    }

    #[cfg(all(feature = "python", not(feature = "numpy")))]
    pub(crate) fn from_py_any_with_context<'py>(
        object: &Bound<'py, PyAny>,
        context: &str,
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

    unsafe fn as_slice(&self) -> Option<&[T]> {
        None
    }

    unsafe fn as_slice_mut(&mut self) -> Option<&mut [T]> {
        None
    }

    fn to_vec(&self) -> Result<Vec<T>> {
        Python::attach(|py| {
            let object = self.object.bind(py);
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
            let mut values = Vec::new();
            flatten_values::<T>(&converted, &mut values)?;
            let expected = element_count(&self.shape)?;
            if values.len() != expected {
                return Err(GymnasiumError::TypeError(format!(
                    "Python tensor shape {:?} implies {expected} elements but conversion found {}",
                    self.shape,
                    values.len()
                )));
            }
            Ok(values)
        })
    }
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
fn with_python_tensor_context(err: GymnasiumError, context: &str) -> GymnasiumError {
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

fn infer_shape<'py, T>(object: &Bound<'py, PyAny>) -> Result<Vec<usize>>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    if object.extract::<T>().is_ok() {
        return Ok(Vec::new());
    }

    if let Ok(list) = object.cast::<PyList>() {
        return infer_sequence_shape::<T, _>(list.len(), |index| list.get_item(index));
    }

    if let Ok(tuple) = object.cast::<PyTuple>() {
        return infer_sequence_shape::<T, _>(tuple.len(), |index| tuple.get_item(index));
    }

    Err(GymnasiumError::TypeError(format!(
        "Python object cannot be converted into a scalar or sequence of {}",
        std::any::type_name::<T>()
    )))
}

fn infer_sequence_shape<'py, T, F>(len: usize, mut item: F) -> Result<Vec<usize>>
where
    T: for<'a> FromPyObject<'a, 'py>,
    F: FnMut(usize) -> pyo3::PyResult<Bound<'py, PyAny>>,
{
    if len == 0 {
        return Ok(vec![0]);
    }

    let first = item(0)?;
    let child_shape = infer_shape::<T>(&first)?;
    for index in 1..len {
        let next = item(index)?;
        let next_shape = infer_shape::<T>(&next)?;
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
    Ok(shape)
}

fn flatten_values<'py, T>(object: &Bound<'py, PyAny>, values: &mut Vec<T>) -> Result<()>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    if let Ok(value) = object.extract::<T>() {
        values.push(value);
        return Ok(());
    }

    if let Ok(list) = object.cast::<PyList>() {
        for index in 0..list.len() {
            let item = list.get_item(index)?;
            flatten_values::<T>(&item, values)?;
        }
        return Ok(());
    }

    if let Ok(tuple) = object.cast::<PyTuple>() {
        for index in 0..tuple.len() {
            let item = tuple.get_item(index)?;
            flatten_values::<T>(&item, values)?;
        }
        return Ok(());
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
