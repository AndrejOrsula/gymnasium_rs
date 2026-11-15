//! Bounds shared by the core Python conversion owners.
//!
//! Python providers control the objects crossing this boundary.  Keep the
//! budget state local to one conversion operation: an object may be reused in
//! separate branches, but an object encountered while it is already on the
//! active identity stack is a cycle.  If a provider exposes no bounded `shape`
//! attribute, calling its arbitrary `tolist()` implementation is inherently a
//! provider-code boundary: Rust can enforce limits only after that call
//! returns.  Callers must not treat this budget as a peak-memory guarantee for
//! such implementations.

use crate::{GymnasiumError, Result};
use pyo3::ffi;
use pyo3::types::{PyAnyMethods, PyList, PyListMethods, PyString, PyTuple, PyTupleMethods};
use pyo3::{Bound, PyAny};

/// Finite defaults for one Python conversion operation.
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
    pub(crate) const DEFAULT_MAX_DEPTH: usize = super::PYTHON_CONVERSION_MAX_DEPTH;
    pub(crate) const DEFAULT_MAX_ELEMENTS: usize = super::PYTHON_CONVERSION_MAX_ELEMENTS;
    pub(crate) const DEFAULT_MAX_STRING_BYTES: usize = super::PYTHON_CONVERSION_MAX_STRING_BYTES;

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

/// Mutable accounting state for a single conversion operation.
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

    /// Run a nested conversion while tracking depth and the active Python
    /// object identities.  The stack is deliberately not a global visited set:
    /// shared objects in separate branches are valid, while self/mutual cycles
    /// are rejected.
    pub(crate) fn with_object<T>(
        &mut self,
        object: &Bound<'_, PyAny>,
        context: &str,
        convert: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let next_depth = self.depth.checked_add(1).ok_or_else(|| {
            self.limit_error(context, "depth", usize::MAX, self.limits.max_depth())
        })?;
        if next_depth > self.limits.max_depth() {
            return Err(self.limit_error(context, "depth", next_depth, self.limits.max_depth()));
        }

        let identity = object.as_ptr() as usize;
        if self.active.contains(&identity) {
            return Err(GymnasiumError::ValueError(format!(
                "Python {context} contains a cyclic object graph"
            )));
        }

        self.depth = next_depth;
        self.active.push(identity);
        let result = convert(self);
        self.active.pop();
        self.depth -= 1;
        result
    }

    /// Run a nested Rust-owned conversion while enforcing the same depth
    /// ceiling as object-backed traversal.  Rust trees have no Python identity
    /// to put on the cycle stack, but they still must not recurse indefinitely.
    pub(crate) fn with_depth<T>(
        &mut self,
        context: &str,
        convert: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let next_depth = self.depth.checked_add(1).ok_or_else(|| {
            self.limit_error(context, "depth", usize::MAX, self.limits.max_depth())
        })?;
        if next_depth > self.limits.max_depth() {
            return Err(self.limit_error(context, "depth", next_depth, self.limits.max_depth()));
        }
        self.depth = next_depth;
        let result = convert(self);
        self.depth -= 1;
        result
    }

    pub(crate) fn charge_elements(&mut self, amount: usize, context: &str) -> Result<()> {
        let observed = self.elements.checked_add(amount).ok_or_else(|| {
            self.limit_error(context, "element", usize::MAX, self.limits.max_elements())
        })?;
        if observed > self.limits.max_elements() {
            return Err(self.limit_error(context, "element", observed, self.limits.max_elements()));
        }
        self.elements = observed;
        Ok(())
    }

    /// Reject a Unicode length that cannot fit before `to_str()` requests a
    /// cached UTF-8 representation. Each code point needs at least one byte;
    /// an admitted string can still cache at most four bytes per code point
    /// before the caller charges its exact UTF-8 size. Do not dispatch a
    /// string subclass's `__len__` hook at this admission boundary.
    pub(crate) fn preflight_string(
        &self,
        value: &Bound<'_, PyString>,
        context: &str,
    ) -> Result<()> {
        // SAFETY: `PyString` establishes a live Unicode object under the
        // attached interpreter. The checked C API also prepares legacy
        // strings on older CPython; direct layout access requires readiness.
        let code_points = unsafe { ffi::PyUnicode_GetLength(value.as_ptr()) };
        if code_points < 0 {
            return Err(pyo3::PyErr::fetch(value.py()).into());
        }
        let code_points = code_points as usize;
        let observed = self.string_bytes.saturating_add(code_points);
        if observed > self.limits.max_string_bytes() {
            return Err(self.limit_error(
                context,
                "string byte",
                observed,
                self.limits.max_string_bytes(),
            ));
        }
        Ok(())
    }

    pub(crate) fn charge_string_bytes(&mut self, amount: usize, context: &str) -> Result<()> {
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

    /// Validate a provider-declared shape before a conversion protocol such as
    /// `tolist()` is invoked.  Every dimension is bounded as well as the
    /// checked product, so a zero dimension cannot hide a huge sibling.
    pub(crate) fn validate_shape(&self, shape: &[usize], context: &str) -> Result<usize> {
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

    /// Validate the complete object-tree size needed to represent a tensor as
    /// nested Python lists.  A zero-sized tensor can still have a large
    /// leading dimension (for example `[1_000_000, 0]`); its element product
    /// is zero, but constructing one empty child list per leading element
    /// would still allocate an unbounded object graph.
    pub(crate) fn validate_nested_shape(&self, shape: &[usize], context: &str) -> Result<usize> {
        let elements = self.validate_shape(shape, context)?;
        let mut containers = 0_usize;
        let mut prefix = 1_usize;

        for &dimension in shape {
            containers = containers.checked_add(prefix).ok_or_else(|| {
                self.limit_error(
                    context,
                    "structural element",
                    usize::MAX,
                    self.limits.max_elements(),
                )
            })?;
            if containers > self.limits.max_elements() {
                return Err(self.limit_error(
                    context,
                    "structural element",
                    containers,
                    self.limits.max_elements(),
                ));
            }
            prefix = prefix.checked_mul(dimension).ok_or_else(|| {
                self.limit_error(
                    context,
                    "structural element",
                    usize::MAX,
                    self.limits.max_elements(),
                )
            })?;
        }

        let nodes = containers.checked_add(elements).ok_or_else(|| {
            self.limit_error(
                context,
                "structural element",
                usize::MAX,
                self.limits.max_elements(),
            )
        })?;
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
    fn limit_error(
        &self,
        context: &str,
        resource: &str,
        observed: usize,
        limit: usize,
    ) -> GymnasiumError {
        GymnasiumError::ValueError(format!(
            "Python {context} {resource} budget exceeded: observed {observed}, limit {limit}"
        ))
    }
}

impl Default for PythonConversionBudget {
    fn default() -> Self {
        Self::new(PythonConversionLimits::default())
    }
}

/// Read a Python shape sequence without first allocating an unbounded
/// `Vec<usize>`.  NumPy exposes shapes as tuples; plain Python providers often
/// use lists, so both are accepted.
pub(crate) fn extract_shape(
    object: &Bound<'_, PyAny>,
    context: &str,
    budget: &PythonConversionBudget,
) -> Result<Vec<usize>> {
    if let Ok(list) = object.cast::<PyList>() {
        return extract_shape_sequence(list.len(), |index| list.get_item(index), context, budget);
    }
    if let Ok(tuple) = object.cast::<PyTuple>() {
        return extract_shape_sequence(tuple.len(), |index| tuple.get_item(index), context, budget);
    }

    Err(GymnasiumError::TypeError(format!(
        "Python {context} shape must be a sequence of non-negative integers"
    )))
}

fn extract_shape_sequence<'py>(
    len: usize,
    mut get_item: impl FnMut(usize) -> pyo3::PyResult<Bound<'py, PyAny>>,
    context: &str,
    budget: &PythonConversionBudget,
) -> Result<Vec<usize>> {
    if len > budget.limits().max_depth() {
        return Err(GymnasiumError::ValueError(format!(
            "Python {context} shape rank budget exceeded: observed {len}, limit {}",
            budget.limits().max_depth()
        )));
    }

    let mut shape = Vec::with_capacity(len);
    for index in 0..len {
        let dimension = get_item(index)?.extract::<usize>().map_err(|err| {
            GymnasiumError::TypeError(format!(
                "Python {context} shape entry {index} is not a non-negative integer: {err}"
            ))
        })?;
        shape.push(dimension);
    }
    budget.validate_shape(&shape, context)?;
    Ok(shape)
}

/// Read an optional provider-declared `shape` and bound the nested-list object
/// tree it implies before the caller invokes `tolist()`.
///
/// The structural check runs here, not after conversion: a zero-product shape
/// such as `[1_000_000, 0]` passes [`PythonConversionBudget::validate_shape`],
/// yet its `tolist()` would build one million empty lists before any later
/// check could refuse it.
pub(crate) fn optional_shape(
    object: &Bound<'_, PyAny>,
    context: &str,
    budget: &PythonConversionBudget,
) -> Result<Option<Vec<usize>>> {
    let has_shape = object.hasattr("shape").map_err(|err| {
        GymnasiumError::TypeError(format!(
            "Python {context} shape availability check failed: {err}"
        ))
    })?;
    if !has_shape {
        return Ok(None);
    }
    let shape = object.getattr("shape").map_err(|err| {
        GymnasiumError::TypeError(format!("Python {context} shape access failed: {err}"))
    })?;
    let shape = extract_shape(&shape, context, budget)?;
    budget.validate_nested_shape(&shape, context)?;
    Ok(Some(shape))
}
