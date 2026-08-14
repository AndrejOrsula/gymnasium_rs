//! Private Rust-to-Python conversion owners for the native extension classes
//! in the crate root.
//!
//! # Private seam map
//!
//! - `transition` — reset/step return conversion: scalar and vector
//!   reset/step tuples, observation-to-NumPy conversion, and batched
//!   observation splitting.
//! - `info` — info conversion: `Info`/`InfoValue` trees to Python values, the
//!   vector dict-of-arrays layout with generated `_key` presence masks, the
//!   reserved terminal-key namespace rule, and same-step `final_obs`/
//!   `final_info` assembly.
//!
//! Space, NumPy array, render, action, and error conversion stay in the crate
//! root beside the extension classes that own them.

mod info;
mod transition;

pub(crate) use transition::{reset_to_py, step_to_py, vector_reset_to_py, vector_step_to_py};
