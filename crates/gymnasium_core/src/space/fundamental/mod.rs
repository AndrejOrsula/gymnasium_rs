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
