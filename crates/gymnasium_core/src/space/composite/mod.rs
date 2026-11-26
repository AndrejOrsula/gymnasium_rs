//! Composite Tuple and Dict spaces over flattened homogeneous tensors.
//!
//! Each composite value is one flat rank-1 tensor. Member tensors share one dtype and are
//! concatenated in declared order. The single element type parameter makes heterogeneous member
//! dtypes unrepresentable. A value with the right element count but the wrong shape returns a typed
//! `WrongShape` issue, and the implementation does not reshape it. Supporting heterogeneous values
//! requires separate designs for batching and Python conversion.

mod dict_space;
mod tuple_space;

pub mod hashmap;
pub mod vec;

pub use dict_space::DictSpace;
pub use tuple_space::TupleSpace;
