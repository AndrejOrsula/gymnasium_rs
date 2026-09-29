//! Resource bounds shared by Python-facing conversion owners.
//!
//! A provider without bounded `shape` metadata may still own arbitrary
//! `tolist()` code. Rust can enforce this budget only after that call returns;
//! it therefore bounds Rust traversal and retained results, not provider-side
//! peak memory during that call.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyAnyMethods, PyList, PyListMethods, PyTuple, PyTupleMethods};

use gymnasium::backend::python::{
    PYTHON_CONVERSION_MAX_DEPTH, PYTHON_CONVERSION_MAX_ELEMENTS, PYTHON_CONVERSION_MAX_STRING_BYTES,
};

/// Finite defaults for one extension conversion operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[allow(clippy::struct_field_names)]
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

    #[allow(clippy::unused_self)]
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
    if let Ok(list) = shape.cast::<PyList>() {
        return extract_shape_sequence(list.len(), |index| list.get_item(index), context, budget)
            .map(Some);
    }
    if let Ok(tuple) = shape.cast::<PyTuple>() {
        return extract_shape_sequence(tuple.len(), |index| tuple.get_item(index), context, budget)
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
    budget.validate_shape(&shape, context)?;
    Ok(shape)
}
