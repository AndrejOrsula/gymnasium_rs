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
//! - `space` — space conversion: Rust `DiscreteSpace`/`BoxSpace` metadata to
//!   Python `gymnasium.spaces` objects, including the batched
//!   MultiDiscrete/Box layouts the vector adapter exposes.
//! - `render` — render-output conversion: `RenderOutput` variants to Python
//!   objects (text, RGB `uint8` arrays, scene/primitive dicts, opaque
//!   passthrough) and the per-worker vector render tuple.
//! - `action` — action conversion: Python discrete/continuous actions to Rust
//!   values, with scalar sequence/`tolist`/`item` coercion, vector
//!   action-sequence validation (plus a direct NumPy buffer read that accepts
//!   only what the generic walk accepts unchanged), and batched action tensor
//!   assembly.
//! - `numpy` — typed NumPy array construction (dtype selection plus reshape)
//!   and the exact-`ndarray` type check, shared by the other conversion
//!   owners; the crate root re-exports the helpers `transition`/`info` reach
//!   through `crate::` paths.
//! - `error` — error conversion: `GymnasiumError` to Python exception
//!   classes, including structured operation-error unwrapping.
//!
//! Render-mode/auto-reset-mode string parsing and spec-metadata assembly live
//! in the crate root's `modes` owner instead: they must also compile without
//! the `envs` feature that gates this module tree.

mod action;
mod error;
mod info;
pub(crate) mod limits;
mod numpy;
mod render;
mod space;
mod transition;

pub(crate) use action::{
    batched_continuous_actions, batched_discrete_actions, continuous_action_from_py,
    continuous_actions_from_py, discrete_action_from_py, discrete_actions_from_py,
};
pub(crate) use error::gymnasium_error_to_py;
pub(crate) use numpy::{numpy_array_bool, numpy_array_f32, numpy_array_object};
pub(crate) use render::{render_to_py, vector_render_to_py};
pub(crate) use space::{
    batched_box_space_f32_to_py, box_space_f32_to_py, discrete_space_to_py,
    multi_discrete_space_to_py,
};
pub(crate) use transition::{reset_to_py, step_to_py, vector_reset_to_py, vector_step_to_py};
