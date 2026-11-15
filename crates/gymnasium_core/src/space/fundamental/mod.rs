//! Implementations of Gymnasium's fundamental fixed and variable shape spaces.

/// Bounded tensor spaces with shared or per-element limits.
pub mod r#box;
/// Scalar integer spaces over half-open ranges.
pub mod discrete;
/// Tensor spaces whose elements are binary values.
pub mod multi_binary;
/// Tensor products of integer discrete spaces.
pub mod multi_discrete;
/// Variable-length ASCII-alphanumeric tensor spaces.
pub mod text;

pub use r#box::{BoxBounds, BoxSpace};
pub use discrete::DiscreteSpace;
pub use multi_binary::MultiBinarySpace;
pub use multi_discrete::MultiDiscreteSpace;
pub use text::{AlphanumericSpace, TextSpace};

use crate::space::checked_element_count;
use crate::{GymnasiumError, Result};

/// Element count of a `kind` space's `shape`, refusing a product that overflows `usize`.
fn num_elements(kind: &str, shape: &[usize]) -> Result<usize> {
    checked_element_count(shape).ok_or_else(|| {
        GymnasiumError::SpaceError(format!(
            "{kind} space shape element count overflows usize ({shape:?})"
        ))
    })
}
