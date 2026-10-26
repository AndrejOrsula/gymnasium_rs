//! Resource bounds shared by Python-facing conversion owners.
//!
//! A provider without bounded `shape` metadata may still own arbitrary
//! `tolist()` code. Rust can enforce this budget only after that call returns;
//! it therefore bounds Rust traversal and retained results, not provider-side
//! peak memory during that call. The `list`/`tuple` dispatch and the
//! `tolist()` path the owners share live here beside the budget they charge.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use gymnasium::backend::python::{
    PYTHON_CONVERSION_MAX_DEPTH, PYTHON_CONVERSION_MAX_ELEMENTS, PYTHON_CONVERSION_MAX_STRING_BYTES,
};

/// Finite defaults for one extension conversion operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[expect(
    clippy::struct_field_names,
    reason = "every field is a `max_*` bound named like its public limit"
)]
pub(crate) struct PythonConversionLimits {
    max_depth: usize,
    max_elements: usize,
    max_string_bytes: usize,
}

impl PythonConversionLimits {
    pub(crate) const DEFAULT_MAX_DEPTH: usize = PYTHON_CONVERSION_MAX_DEPTH;
    pub(crate) const DEFAULT_MAX_ELEMENTS: usize = PYTHON_CONVERSION_MAX_ELEMENTS;
    pub(crate) const DEFAULT_MAX_STRING_BYTES: usize = PYTHON_CONVERSION_MAX_STRING_BYTES;

    pub(crate) const fn new() -> Self {
        Self {
            max_depth: Self::DEFAULT_MAX_DEPTH,
            max_elements: Self::DEFAULT_MAX_ELEMENTS,
            max_string_bytes: Self::DEFAULT_MAX_STRING_BYTES,
        }
    }

    pub(crate) const fn max_depth(self) -> usize {
        self.max_depth
    }

    pub(crate) const fn max_elements(self) -> usize {
        self.max_elements
    }

    pub(crate) const fn max_string_bytes(self) -> usize {
        self.max_string_bytes
    }
}

impl Default for PythonConversionLimits {
    fn default() -> Self {
        Self::new()
    }
}

/// Mutable accounting state for one conversion operation.
#[derive(Debug)]
pub(crate) struct PythonConversionBudget {
    limits: PythonConversionLimits,
    depth: usize,
    elements: usize,
    string_bytes: usize,
    active: Vec<usize>,
}

impl PythonConversionBudget {
    pub(crate) const fn new(limits: PythonConversionLimits) -> Self {
        Self {
            limits,
            depth: 0,
            elements: 0,
            string_bytes: 0,
            active: Vec::new(),
        }
    }

    pub(crate) const fn limits(&self) -> PythonConversionLimits {
        self.limits
    }

    pub(crate) const fn remaining_string_bytes(&self) -> usize {
        self.limits.max_string_bytes() - self.string_bytes
    }

    pub(crate) fn with_object<T>(
        &mut self,
        object: &Bound<'_, PyAny>,
        context: &str,
        convert: impl FnOnce(&mut Self) -> PyResult<T>,
    ) -> PyResult<T> {
        self.enter_depth(context)?;
        let identity = object.as_ptr() as usize;
        if self.active.contains(&identity) {
            self.depth -= 1;
            return Err(PyValueError::new_err(format!(
                "Python {context} contains a cyclic object graph"
            )));
        }
        self.active.push(identity);
        let result = convert(self);
        self.active.pop();
        self.depth -= 1;
        result
    }

    pub(crate) fn with_depth<T>(
        &mut self,
        context: &str,
        convert: impl FnOnce(&mut Self) -> PyResult<T>,
    ) -> PyResult<T> {
        self.enter_depth(context)?;
        let result = convert(self);
        self.depth -= 1;
        result
    }

    fn enter_depth(&mut self, context: &str) -> PyResult<()> {
        let next_depth = self.depth.checked_add(1).ok_or_else(|| {
            self.limit_error(context, "depth", usize::MAX, self.limits.max_depth())
        })?;
        if next_depth > self.limits.max_depth() {
            return Err(self.limit_error(context, "depth", next_depth, self.limits.max_depth()));
        }
        self.depth = next_depth;
        Ok(())
    }

    pub(crate) fn charge_elements(&mut self, amount: usize, context: &str) -> PyResult<()> {
        let observed = self.elements.checked_add(amount).ok_or_else(|| {
            self.limit_error(context, "element", usize::MAX, self.limits.max_elements())
        })?;
        if observed > self.limits.max_elements() {
            return Err(self.limit_error(context, "element", observed, self.limits.max_elements()));
        }
        self.elements = observed;
        Ok(())
    }

    pub(crate) fn charge_string_bytes(&mut self, amount: usize, context: &str) -> PyResult<()> {
        let observed = self.string_bytes.checked_add(amount).ok_or_else(|| {
            self.limit_error(
                context,
                "string byte",
                usize::MAX,
                self.limits.max_string_bytes(),
            )
        })?;
        if observed > self.limits.max_string_bytes() {
            return Err(self.limit_error(
                context,
                "string byte",
                observed,
                self.limits.max_string_bytes(),
            ));
        }
        self.string_bytes = observed;
        Ok(())
    }

    pub(crate) fn validate_shape(&self, shape: &[usize], context: &str) -> PyResult<usize> {
        if shape.len() > self.limits.max_depth() {
            return Err(self.limit_error(
                context,
                "shape rank",
                shape.len(),
                self.limits.max_depth(),
            ));
        }
        let mut elements = 1_usize;
        for &dimension in shape {
            if dimension > self.limits.max_elements() {
                return Err(self.limit_error(
                    context,
                    "shape dimension",
                    dimension,
                    self.limits.max_elements(),
                ));
            }
            elements = elements.checked_mul(dimension).ok_or_else(|| {
                self.limit_error(
                    context,
                    "shape element",
                    usize::MAX,
                    self.limits.max_elements(),
                )
            })?;
            if elements > self.limits.max_elements() {
                return Err(self.limit_error(
                    context,
                    "shape element",
                    elements,
                    self.limits.max_elements(),
                ));
            }
        }
        Ok(elements)
    }

    /// Validate the object tree `tolist()` builds for `shape`: one list per
    /// prefix element plus the leaves, the same structural bound as the core
    /// tensor conversion. A zero-sized shape such as `[1_000_000, 0]` passes
    /// [`Self::validate_shape`] with product 0, yet its nested-list form is
    /// one million empty lists.
    pub(crate) fn validate_nested_shape(&self, shape: &[usize], context: &str) -> PyResult<usize> {
        let elements = self.validate_shape(shape, context)?;
        let overflow = || {
            self.limit_error(
                context,
                "structural element",
                usize::MAX,
                self.limits.max_elements(),
            )
        };
        let mut containers = 0_usize;
        let mut prefix = 1_usize;
        for &dimension in shape {
            containers = containers.checked_add(prefix).ok_or_else(overflow)?;
            if containers > self.limits.max_elements() {
                return Err(self.limit_error(
                    context,
                    "structural element",
                    containers,
                    self.limits.max_elements(),
                ));
            }
            prefix = prefix.checked_mul(dimension).ok_or_else(overflow)?;
        }
        let nodes = containers.checked_add(elements).ok_or_else(overflow)?;
        if nodes > self.limits.max_elements() {
            return Err(self.limit_error(
                context,
                "structural element",
                nodes,
                self.limits.max_elements(),
            ));
        }
        Ok(nodes)
    }

    #[expect(
        clippy::unused_self,
        reason = "the error constructor stays a method beside the limit checks that call it"
    )]
    fn limit_error(&self, context: &str, resource: &str, observed: usize, limit: usize) -> PyErr {
        PyValueError::new_err(format!(
            "Python {context} {resource} budget exceeded: observed {observed}, limit {limit}"
        ))
    }
}

impl Default for PythonConversionBudget {
    fn default() -> Self {
        Self::new(PythonConversionLimits::default())
    }
}

/// An exact Python `list` or `tuple`, the two sequence forms the conversion
/// owners index directly.
pub(crate) enum ListOrTuple<'object, 'py> {
    List(&'object Bound<'py, PyList>),
    Tuple(&'object Bound<'py, PyTuple>),
}

impl<'object, 'py> ListOrTuple<'object, 'py> {
    /// Classifies `object`, checking `list` before `tuple`; `None` for every
    /// other type.
    pub(crate) fn cast(object: &'object Bound<'py, PyAny>) -> Option<Self> {
        if let Ok(list) = object.cast::<PyList>() {
            return Some(Self::List(list));
        }
        object.cast::<PyTuple>().ok().map(Self::Tuple)
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::List(list) => list.len(),
            Self::Tuple(tuple) => tuple.len(),
        }
    }

    pub(crate) fn get_item(&self, index: usize) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Self::List(list) => list.get_item(index),
            Self::Tuple(tuple) => tuple.get_item(index),
        }
    }
}

/// Convert an array-like through its `tolist()` result.
///
/// A declared `shape` is read and admitted, including the nested-list tree it
/// implies, before `tolist()` runs and checked again once it returns; the call
/// and `convert` run inside one [`PythonConversionBudget::with_object`] frame
/// for `object`.
pub(crate) fn convert_tolist<'py, T>(
    object: &Bound<'py, PyAny>,
    context: &str,
    budget: &mut PythonConversionBudget,
    convert: impl FnOnce(&Bound<'py, PyAny>, &mut PythonConversionBudget) -> PyResult<T>,
) -> PyResult<T> {
    let shape = optional_shape(object, context, budget)?;
    budget.with_object(object, context, |budget| {
        let value = object.call_method0("tolist")?;
        if let Some(shape) = shape {
            budget.validate_shape(&shape, context)?;
        }
        convert(&value, budget)
    })
}

/// Read a shape sequence without first allocating an unbounded `Vec`.
pub(crate) fn optional_shape(
    object: &Bound<'_, PyAny>,
    context: &str,
    budget: &PythonConversionBudget,
) -> PyResult<Option<Vec<usize>>> {
    if !object.hasattr("shape")? {
        return Ok(None);
    }
    let shape = object.getattr("shape")?;
    if let Some(sequence) = ListOrTuple::cast(&shape) {
        return extract_shape_sequence(
            sequence.len(),
            |index| sequence.get_item(index),
            context,
            budget,
        )
        .map(Some);
    }
    Err(PyValueError::new_err(format!(
        "Python {context} shape must be a sequence of non-negative integers"
    )))
}

fn extract_shape_sequence<'py>(
    len: usize,
    mut get_item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
    context: &str,
    budget: &PythonConversionBudget,
) -> PyResult<Vec<usize>> {
    if len > budget.limits().max_depth() {
        return Err(PyValueError::new_err(format!(
            "Python {context} shape rank budget exceeded: observed {len}, limit {}",
            budget.limits().max_depth()
        )));
    }
    let mut shape = Vec::with_capacity(len);
    for index in 0..len {
        let dimension = get_item(index)?.extract::<usize>().map_err(|err| {
            PyValueError::new_err(format!(
                "Python {context} shape entry {index} is not a non-negative integer: {err}"
            ))
        })?;
        shape.push(dimension);
    }
    budget.validate_nested_shape(&shape, context)?;
    Ok(shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::ffi::c_str;

    #[test]
    fn declared_zero_product_shape_is_refused_before_tolist_runs() {
        Python::initialize();
        Python::attach(|py| {
            // `(1_000_000, 0)` passes the rank, per-dimension and product checks
            // (product 0), yet its nested-list form is one million empty lists.
            let object = py
                .eval(
                    c_str!(
                        "type('ZeroProductShape', (), {\
                            'shape': (1_000_000, 0),\
                            'calls': 0,\
                            'tolist': lambda self: (setattr(self, 'calls', self.calls + 1), [])[1]\
                        })()"
                    ),
                    None,
                    None,
                )
                .expect("evaluate the Python shape fixture");
            let mut budget = PythonConversionBudget::default();
            let error = convert_tolist(&object, "continuous action", &mut budget, |_, _| Ok(()))
                .expect_err("a zero-product shape over the structural budget must be refused");
            let calls = object
                .getattr("calls")
                .expect("read the Python tolist call count")
                .extract::<usize>()
                .expect("extract the Python tolist call count");
            assert_eq!(calls, 0, "tolist() ran before the refusal: {error}");
            assert!(error.is_instance_of::<PyValueError>(py), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("continuous action structural element budget exceeded"),
                "{error}"
            );
        });
    }

    #[test]
    fn nested_shape_counts_every_list_and_leaf() {
        let budget = PythonConversionBudget::default();
        assert_eq!(
            budget
                .validate_nested_shape(&[], "tensor")
                .expect("validate scalar tensor structure"),
            1
        );
        assert_eq!(
            budget
                .validate_nested_shape(&[2, 3], "tensor")
                .expect("validate tensor structure"),
            9
        );
        assert_eq!(
            budget
                .validate_nested_shape(&[4, 0], "tensor")
                .expect("validate zero-product tensor structure"),
            5
        );
    }
}
