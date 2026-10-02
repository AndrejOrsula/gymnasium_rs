use crate::{
    GymnasiumError, PythonSpaceKind, Result,
    backend::common::num_elements,
    space::{BoxSpace, DiscreteSpace, MultiBinarySpace, MultiDiscreteSpace},
};
use pyo3::{
    Bound, PyAny,
    exceptions::PyAttributeError,
    types::{
        PyAnyMethods, PyList, PyListMethods, PyString, PyStringMethods, PyTuple, PyTupleMethods,
    },
};

use super::limits::{PythonConversionBudget, extract_shape, optional_shape};

pub(crate) struct PythonSpaceClass {
    pub(crate) name: String,
    pub(crate) kind: Option<PythonSpaceKind>,
}

pub(crate) fn typed_integer_space_error(
    space_label: &str,
    space_kind: PythonSpaceKind,
) -> GymnasiumError {
    GymnasiumError::UnsupportedPythonSpace {
        space_label: space_label.to_owned(),
        space_kind,
        adapter: "PythonEnv<T>",
    }
}

pub(crate) fn classify_space(
    space: &Bound<'_, PyAny>,
    space_label: &str,
) -> Result<PythonSpaceClass> {
    classify_space_inner(space)
        .map_err(|err| with_python_space_classification_context(err, space_label))
}

fn classify_space_inner(space: &Bound<'_, PyAny>) -> Result<PythonSpaceClass> {
    let mut budget = PythonConversionBudget::default();
    let class = space.getattr("__class__")?;
    let name =
        extract_bounded_class_name(&class.getattr("__name__")?, "space class name", &mut budget)?;
    let mro = class
        .getattr("__mro__")?
        .cast_into::<PyTuple>()
        .map_err(|err| GymnasiumError::TypeError(err.to_string()))?;
    budget.charge_elements(mro.len(), "space class MRO")?;

    let mut kind = None;
    for index in 0..mro.len() {
        let base_name = extract_bounded_class_name(
            &mro.get_item(index)?.getattr("__name__")?,
            "space class MRO name",
            &mut budget,
        )?;
        kind = match base_name.as_str() {
            "Box" => Some(PythonSpaceKind::Box),
            "Discrete" => Some(PythonSpaceKind::Discrete),
            "MultiBinary" => Some(PythonSpaceKind::MultiBinary),
            "MultiDiscrete" => Some(PythonSpaceKind::MultiDiscrete),
            _ => kind,
        };
        if kind.is_some() {
            break;
        }
    }

    Ok(PythonSpaceClass { name, kind })
}

fn extract_bounded_class_name(
    value: &Bound<'_, PyAny>,
    context: &str,
    budget: &mut PythonConversionBudget,
) -> Result<String> {
    let value = value.cast::<PyString>().map_err(|err| {
        GymnasiumError::TypeError(format!("Python {context} is not a string: {err}"))
    })?;

    budget.preflight_string(value, context)?;
    let value = value.to_str().map_err(|err| {
        GymnasiumError::TypeError(format!("Python {context} is not valid UTF-8: {err}"))
    })?;
    budget.charge_string_bytes(value.len(), context)?;
    Ok(value.to_owned())
}

pub(crate) fn extract_python_env_space<'py>(
    env: &'py Bound<'py, PyAny>,
    space_label: &str,
) -> Result<Bound<'py, PyAny>> {
    env.getattr(space_label).map_err(|err| {
        GymnasiumError::SpaceError(format!(
            "Python env is missing or exposes invalid {space_label}: {err}"
        ))
    })
}

pub(crate) fn extract_discrete_space(
    space: &Bound<'_, PyAny>,
    space_label: &str,
    adapter_name: &str,
) -> Result<DiscreteSpace> {
    let space_class = classify_space(space, space_label)?;

    match space_class.kind {
        Some(PythonSpaceKind::Discrete) => {
            let n = extract_python_usize_attr(space, space_label, PythonSpaceKind::Discrete, "n")?;
            let start = extract_discrete_start(space, space_label)?;
            DiscreteSpace::new_at(start, n)
        }
        _ => Err(GymnasiumError::SpaceError(format!(
            "{space_label}: {adapter_name} requires a Discrete action space, got {}",
            space_class.name
        ))),
    }
}

pub(crate) fn extract_multibinary_space(
    space: &Bound<'_, PyAny>,
    space_label: &str,
    adapter_name: &str,
) -> Result<MultiBinarySpace> {
    let space_class = classify_space(space, space_label)?;

    match space_class.kind {
        Some(PythonSpaceKind::MultiBinary) => {
            // Keep an extraction error alive until the Python attribute has been released.
            let scalar_n;
            let n = get_python_space_attr(space, space_label, PythonSpaceKind::MultiBinary, "n")?;
            scalar_n = n.extract::<usize>();
            match scalar_n {
                Ok(n) => {
                    let budget = PythonConversionBudget::default();
                    budget
                        .validate_shape(&[n], "MultiBinary.n")
                        .map_err(|err| with_python_space_context(err, space_label))?;
                    MultiBinarySpace::flat(n)
                }
                Err(_) => {
                    let n = extract_usize_array(&n, "MultiBinary.n")
                        .map_err(|err| with_python_space_context(err, space_label))?;
                    let budget = PythonConversionBudget::default();
                    budget
                        .validate_shape(&n.values, "MultiBinary.n")
                        .map_err(|err| with_python_space_context(err, space_label))?;
                    MultiBinarySpace::new(n.values)
                }
            }
        }
        _ => Err(GymnasiumError::SpaceError(format!(
            "{space_label}: {adapter_name} requires a MultiBinary action space, got {}",
            space_class.name
        ))),
    }
}

pub(crate) fn extract_multidiscrete_space(
    space: &Bound<'_, PyAny>,
    space_label: &str,
    adapter_name: &str,
) -> Result<MultiDiscreteSpace<usize>> {
    let space_class = classify_space(space, space_label)?;

    match space_class.kind {
        Some(PythonSpaceKind::MultiDiscrete) => {
            let nvec = extract_usize_array(
                &get_python_space_attr(space, space_label, PythonSpaceKind::MultiDiscrete, "nvec")?,
                "MultiDiscrete.nvec",
            )
            .map_err(|err| with_python_space_context(err, space_label))?;
            let start = match get_optional_python_space_attr(
                space,
                space_label,
                PythonSpaceKind::MultiDiscrete,
                "start",
            )? {
                Some(start) => extract_usize_array(&start, "MultiDiscrete.start")
                    .map_err(|err| with_python_space_context(err, space_label))?,
                None => PythonUsizeArray {
                    shape: nvec.shape.clone(),
                    values: vec![0; nvec.values.len()],
                },
            };

            if start.shape != nvec.shape {
                return Err(GymnasiumError::SpaceError(format!(
                    "{space_label}: MultiDiscrete start shape must match nvec shape ({:?} != {:?})",
                    start.shape, nvec.shape
                )));
            }

            MultiDiscreteSpace::new_at_with_shape(nvec.shape, nvec.values, start.values)
        }
        _ => Err(GymnasiumError::SpaceError(format!(
            "{space_label}: {adapter_name} requires a MultiDiscrete action space, got {}",
            space_class.name
        ))),
    }
}

pub(crate) fn extract_box_space<T, F>(
    space: &Bound<'_, PyAny>,
    space_label: &str,
    extract_bounds: F,
) -> Result<BoxSpace<T>>
where
    T: crate::DType
        + Copy
        + rand::distr::uniform::SampleUniform
        + std::cmp::PartialOrd
        + std::fmt::Debug,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    F: FnOnce(&Bound<'_, PyAny>, &Bound<'_, PyAny>) -> Result<(Vec<T>, Vec<T>)>,
{
    let space_class = classify_space(space, space_label)?;

    match space_class.kind {
        Some(PythonSpaceKind::Box) => {
            let shape_budget = PythonConversionBudget::default();
            let shape = extract_python_box_shape(space, space_label, &shape_budget)?;
            let low = get_python_box_attr(space, space_label, "low")?;
            let high = get_python_box_attr(space, space_label, "high")?;
            let (low_values, high_values) = extract_bounds(&low, &high)
                .map_err(|err| with_python_space_context(err, space_label))?;

            box_space_from_bounds(shape, low_values, high_values)
                .map_err(|err| with_python_space_context(err, space_label))
        }
        Some(PythonSpaceKind::Discrete) => Err(with_python_space_context(
            typed_integer_space_error(space_label, PythonSpaceKind::Discrete),
            space_label,
        )),
        Some(PythonSpaceKind::MultiBinary) => Err(with_python_space_context(
            typed_integer_space_error(space_label, PythonSpaceKind::MultiBinary),
            space_label,
        )),
        Some(PythonSpaceKind::MultiDiscrete) => Err(with_python_space_context(
            typed_integer_space_error(space_label, PythonSpaceKind::MultiDiscrete),
            space_label,
        )),
        _ => Err(GymnasiumError::SpaceError(format!(
            "{space_label}: Unsupported Python space: {}",
            space_class.name
        ))),
    }
}

fn extract_python_box_shape(
    space: &Bound<'_, PyAny>,
    space_label: &str,
    budget: &PythonConversionBudget,
) -> Result<Vec<usize>> {
    let shape = get_python_box_attr(space, space_label, "shape")?;
    extract_shape(&shape, &format!("{space_label}.Box"), budget).map_err(|err| {
        GymnasiumError::SpaceError(format!("{space_label}.Box.shape is invalid: {err}"))
    })
}

fn get_python_box_attr<'py>(
    space: &'py Bound<'py, PyAny>,
    space_label: &str,
    attr_name: &str,
) -> Result<Bound<'py, PyAny>> {
    get_python_space_attr(space, space_label, PythonSpaceKind::Box, attr_name)
}

fn get_python_space_attr<'py>(
    space: &'py Bound<'py, PyAny>,
    space_label: &str,
    space_kind: PythonSpaceKind,
    attr_name: &str,
) -> Result<Bound<'py, PyAny>> {
    space.getattr(attr_name).map_err(|err| {
        GymnasiumError::SpaceError(format!(
            "{space_label}.{}.{attr_name} is unavailable: {err}",
            space_kind.as_str()
        ))
    })
}

fn get_optional_python_space_attr<'py>(
    space: &'py Bound<'py, PyAny>,
    space_label: &str,
    space_kind: PythonSpaceKind,
    attr_name: &str,
) -> Result<Option<Bound<'py, PyAny>>> {
    match space.getattr(attr_name) {
        Ok(attr) => Ok(Some(attr)),
        Err(err) if err.is_instance_of::<PyAttributeError>(space.py()) => Ok(None),
        Err(err) => Err(GymnasiumError::SpaceError(format!(
            "{space_label}.{}.{attr_name} is unavailable: {err}",
            space_kind.as_str()
        ))),
    }
}

fn with_python_space_context(err: GymnasiumError, space_label: &str) -> GymnasiumError {
    match err {
        err @ GymnasiumError::UnsupportedPythonSpace { .. } => err,
        GymnasiumError::SpaceError(message) => {
            GymnasiumError::SpaceError(format!("{space_label}: {message}"))
        }
        GymnasiumError::TypeError(message) => {
            GymnasiumError::TypeError(format!("{space_label}: {message}"))
        }
        err => GymnasiumError::SpaceError(format!("{space_label}: {err}")),
    }
}

fn with_python_space_classification_context(
    err: GymnasiumError,
    space_label: &str,
) -> GymnasiumError {
    match err {
        GymnasiumError::SpaceError(message) => GymnasiumError::SpaceError(format!(
            "{space_label}: Python space classification failed: {message}"
        )),
        GymnasiumError::TypeError(message) => GymnasiumError::TypeError(format!(
            "{space_label}: Python space classification failed: {message}"
        )),
        err => GymnasiumError::SpaceError(format!(
            "{space_label}: Python space classification failed: {err}"
        )),
    }
}

pub(crate) fn box_space_from_bounds<T>(
    shape: Vec<usize>,
    low_values: Vec<T>,
    high_values: Vec<T>,
) -> Result<BoxSpace<T>>
where
    T: crate::DType
        + Copy
        + rand::distr::uniform::SampleUniform
        + std::cmp::PartialOrd
        + std::fmt::Debug,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    if low_values.is_empty() || high_values.is_empty() {
        return Err(GymnasiumError::SpaceError(
            "Box.low and Box.high must contain at least one element".to_string(),
        ));
    }

    if low_values.len() != high_values.len() {
        return Err(GymnasiumError::SpaceError(format!(
            "Box.low and Box.high must have the same element count ({} != {})",
            low_values.len(),
            high_values.len()
        )));
    }

    let expected_elements = num_elements(&shape)?;
    if low_values.len() != 1 && low_values.len() != expected_elements {
        return Err(GymnasiumError::SpaceError(format!(
            "Box.low and Box.high element count must be 1 or match Box.shape {shape:?} \
             ({expected_elements} elements), got {}",
            low_values.len()
        )));
    }

    let first_low = low_values[0];
    let first_high = high_values[0];
    let all_identical = low_values
        .iter()
        .zip(high_values.iter())
        .all(|(&low, &high)| low == first_low && high == first_high);

    if all_identical {
        BoxSpace::new_identical_bounds(shape, first_low, first_high)
    } else {
        let bounds = low_values
            .iter()
            .zip(high_values.iter())
            .map(|(&low, &high)| (low, high))
            .collect::<Vec<_>>();
        BoxSpace::new_independent_bounds(shape, bounds)
    }
}

fn extract_python_usize_attr(
    space: &Bound<'_, PyAny>,
    space_label: &str,
    space_kind: PythonSpaceKind,
    attr_name: &str,
) -> Result<usize> {
    let attr = get_python_space_attr(space, space_label, space_kind, attr_name)?;
    attr.extract::<usize>().map_err(|err| {
        GymnasiumError::SpaceError(format!(
            "{space_label}.{}.{attr_name} must be a non-negative usize: {err}",
            space_kind.as_str()
        ))
    })
}

fn extract_discrete_start(space: &Bound<'_, PyAny>, space_label: &str) -> Result<usize> {
    let Some(start) =
        get_optional_python_space_attr(space, space_label, PythonSpaceKind::Discrete, "start")?
    else {
        return Ok(0);
    };

    start.extract::<usize>().map_err(|err| {
        GymnasiumError::SpaceError(format!(
            "{space_label}.Discrete.start is invalid: Discrete action space start must be a \
             non-negative usize: {err}"
        ))
    })
}

struct PythonUsizeArray {
    shape: Vec<usize>,
    values: Vec<usize>,
}

fn extract_usize_array(object: &Bound<'_, PyAny>, label: &str) -> Result<PythonUsizeArray> {
    let shape_budget = PythonConversionBudget::default();
    let declared_shape = optional_shape(object, label, &shape_budget)?;
    let has_declared_shape = declared_shape.is_some();
    let converted = if object.hasattr("tolist").map_err(|err| {
        GymnasiumError::TypeError(format!("{label}.tolist availability check failed: {err}"))
    })? {
        object
            .call_method0("tolist")
            .map_err(|err| GymnasiumError::TypeError(format!("{label}.tolist() failed: {err}")))?
    } else {
        object.clone()
    };

    let shape = if let Some(shape) = declared_shape {
        shape
    } else {
        let mut budget = PythonConversionBudget::default();
        infer_usize_shape(&converted, label, &mut budget)?
    };
    let mut values = Vec::new();
    let mut budget = PythonConversionBudget::default();
    flatten_usize_values(&converted, label, &mut values, &mut budget)?;
    let expected = num_elements(&shape)?;
    if values.len() != expected {
        return Err(GymnasiumError::TypeError(format!(
            "{label} shape {shape:?} implies {expected} elements but conversion found {}",
            values.len()
        )));
    }

    if has_declared_shape {
        let mut budget = PythonConversionBudget::default();
        let realized = infer_usize_shape(&converted, label, &mut budget)?;
        let observable = match shape.iter().position(|&dim| dim == 0) {
            Some(index) => &shape[..=index],
            None => &shape,
        };
        if realized != observable {
            return Err(GymnasiumError::TypeError(format!(
                "{label} realized shape {realized:?} disagrees with declared shape {shape:?}"
            )));
        }
    }

    Ok(PythonUsizeArray { shape, values })
}

/// Charge one budget node for `object` itself, then infer its shape. A
/// container charges each of its children as it is entered, so containers and
/// scalar elements are each counted once.
fn infer_usize_shape(
    object: &Bound<'_, PyAny>,
    label: &str,
    budget: &mut PythonConversionBudget,
) -> Result<Vec<usize>> {
    budget.charge_elements(1, label)?;
    infer_usize_node_shape(object, label, budget)
}

fn infer_usize_node_shape(
    object: &Bound<'_, PyAny>,
    label: &str,
    budget: &mut PythonConversionBudget,
) -> Result<Vec<usize>> {
    if object.extract::<usize>().is_ok() {
        return Ok(Vec::new());
    }

    if let Ok(list) = object.cast::<PyList>() {
        return budget.with_object(object, label, |budget| {
            infer_usize_sequence_shape(list.len(), |index| list.get_item(index), label, budget)
        });
    }

    if let Ok(tuple) = object.cast::<PyTuple>() {
        return budget.with_object(object, label, |budget| {
            infer_usize_sequence_shape(tuple.len(), |index| tuple.get_item(index), label, budget)
        });
    }

    Err(GymnasiumError::TypeError(format!(
        "{label} must be a non-negative integer or nested sequence of non-negative integers"
    )))
}

fn infer_usize_sequence_shape<'py, F>(
    len: usize,
    mut item: F,
    label: &str,
    budget: &mut PythonConversionBudget,
) -> Result<Vec<usize>>
where
    F: FnMut(usize) -> pyo3::PyResult<Bound<'py, PyAny>>,
{
    budget.charge_elements(len, label)?;
    if len == 0 {
        return Ok(vec![0]);
    }

    let first = item(0)?;
    let child_shape = infer_usize_node_shape(&first, label, budget)?;
    for index in 1..len {
        let next = item(index)?;
        let next_shape = infer_usize_node_shape(&next, label, budget)?;
        if next_shape != child_shape {
            return Err(GymnasiumError::TypeError(format!(
                "{label} has ragged shape: first child {child_shape:?}, child {index} \
                 {next_shape:?}"
            )));
        }
    }

    let mut shape = Vec::with_capacity(child_shape.len() + 1);
    shape.push(len);
    shape.extend(child_shape);
    budget.validate_shape(&shape, label)?;
    Ok(shape)
}

/// Charge one budget node for `object` itself, then flatten it with the same
/// per-node accounting as [`infer_usize_shape`].
fn flatten_usize_values(
    object: &Bound<'_, PyAny>,
    label: &str,
    values: &mut Vec<usize>,
    budget: &mut PythonConversionBudget,
) -> Result<()> {
    budget.charge_elements(1, label)?;
    flatten_usize_node_values(object, label, values, budget)
}

fn flatten_usize_node_values(
    object: &Bound<'_, PyAny>,
    label: &str,
    values: &mut Vec<usize>,
    budget: &mut PythonConversionBudget,
) -> Result<()> {
    if let Ok(value) = object.extract::<usize>() {
        values.push(value);
        return Ok(());
    }

    if let Ok(list) = object.cast::<PyList>() {
        return budget.with_object(object, label, |budget| {
            budget.charge_elements(list.len(), label)?;
            for index in 0..list.len() {
                flatten_usize_node_values(&list.get_item(index)?, label, values, budget)?;
            }
            Ok(())
        });
    }

    if let Ok(tuple) = object.cast::<PyTuple>() {
        return budget.with_object(object, label, |budget| {
            budget.charge_elements(tuple.len(), label)?;
            for index in 0..tuple.len() {
                flatten_usize_node_values(&tuple.get_item(index)?, label, values, budget)?;
            }
            Ok(())
        });
    }

    Err(GymnasiumError::TypeError(format!(
        "{label} must contain only non-negative integers"
    )))
}
