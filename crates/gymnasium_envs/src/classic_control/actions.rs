//! Scalar action tensor conversion shared by classic-control environments.

use gymnasium_core::backend::{DType, TensorLike};
use gymnasium_core::space::DiscreteSpace;
use gymnasium_core::{GymnasiumError, GymnasiumResult};
use ndarray::{Array, IxDyn};

use super::{ContinuousAction, DiscreteAction};

/// Build a 1-element action tensor. Backs both the discrete and continuous
/// constructors, which differ only in element type.
fn scalar_action<T>(value: T) -> GymnasiumResult<Array<T, IxDyn>>
where
    T: DType,
    Array<T, IxDyn>: TensorLike<T>,
{
    TensorLike::from_shape_vec(&[1], vec![value])
}

/// Read the single scalar out of a contiguous 1-element action tensor. Backs
/// both the discrete and continuous extractors.
fn scalar_from_action<T: Copy>(action: &Array<T, IxDyn>, env_name: &str) -> GymnasiumResult<T> {
    let Some(values) = action.as_slice_memory_order() else {
        return Err(GymnasiumError::ValueError(format!(
            "{env_name} action must be contiguous",
        )));
    };
    Ok(values[0])
}

pub(crate) fn discrete_action(action: usize) -> GymnasiumResult<DiscreteAction> {
    scalar_action(action)
}

pub(crate) fn extract_discrete_action(
    action_space: &DiscreteSpace,
    action: &DiscreteAction,
    env_name: &str,
) -> GymnasiumResult<usize> {
    use gymnasium_core::Space;

    if let Some(issue) = action_space.check(action).issue() {
        return Err(GymnasiumError::ValueError(format!(
            "{env_name} action rejected by action_space: {issue}",
        )));
    }

    scalar_from_action(action, env_name)
}

pub(crate) fn continuous_action(value: f32) -> GymnasiumResult<ContinuousAction> {
    scalar_action(value)
}

/// Extract the scalar from a 1-dim continuous action. Unlike the discrete
/// counterpart this validates only shape and contiguity, NOT bounds: Gymnasium
/// continuous envs clip out-of-bounds actions instead of rejecting them, and
/// the env's `step` mirrors that.
pub(crate) fn extract_continuous_action(
    action: &ContinuousAction,
    env_name: &str,
) -> GymnasiumResult<f32> {
    if action.shape() != [1] {
        return Err(GymnasiumError::ValueError(format!(
            "{env_name} action must have shape [1], got {:?}",
            action.shape(),
        )));
    }

    let value = scalar_from_action(action, env_name)?;
    if !value.is_finite() {
        return Err(GymnasiumError::ValueError(format!(
            "{env_name} action must be finite, got {value}",
        )));
    }
    Ok(value)
}
