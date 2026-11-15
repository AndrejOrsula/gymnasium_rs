//! Composite (Tuple/Dict) spaces over **flattened homogeneous tensors**.
//!
//! This is an intentional representation limit: a composite value is one flat rank-1 tensor of
//! a single dtype whose elements are the member tensors concatenated in declared order.
//! Heterogeneous member dtypes are unrepresentable by construction (one element type parameter
//! per space), and a structured value with the right element count in the wrong shape is
//! rejected with a typed `WrongShape` issue rather than silently reshaped. A genuinely
//! heterogeneous canonical value model is a deliberate future decision requiring batching and
//! Python conversion designs of its own, not an incremental change here.

/// Implementation of the ordered dictionary composite space.
mod dict_space;
/// Implementation of the ordered tuple composite space.
mod tuple_space;

/// Gymnasium-style path for [`DictSpace`], the map-keyed composite space.
pub mod hashmap;
/// Gymnasium-style path for [`TupleSpace`], the ordered composite space.
pub mod vec;

pub use dict_space::DictSpace;
pub use tuple_space::TupleSpace;
