//! Rust-to-Python conversion for the native extension classes: transitions,
//! info, spaces, render output, actions, NumPy arrays and errors, one
//! submodule each. Mode/metadata presentation lives in the crate's `modes`,
//! which must also build without `envs`.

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
