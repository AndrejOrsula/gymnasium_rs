//! Implementations of Gymnasium's fundamental fixed and variable shape spaces.

/// Bounded tensor spaces with shared or per-element limits.
pub mod r#box;
pub mod discrete;
pub mod multi_binary;
pub mod multi_discrete;
pub mod text;

pub use r#box::{BoxBounds, BoxSpace};
pub use discrete::DiscreteSpace;
pub use multi_binary::MultiBinarySpace;
pub use multi_discrete::MultiDiscreteSpace;
pub use text::{AlphanumericSpace, TextSpace};

use crate::{GymnasiumError, Result, space};

/// Element count of a `kind` space's `shape`, refusing a product that overflows `usize`.
fn num_elements(kind: &str, shape: &[usize]) -> Result<usize> {
    space::checked_element_count(shape).ok_or_else(|| {
        GymnasiumError::SpaceError(format!(
            "{kind} space shape element count overflows usize ({shape:?})"
        ))
    })
}
