//! Action admission ahead of the wrapped provider: the refusals every native environment would
//! make itself, reported as truthfully unchanged instead of as unknown provider state.

use gymnasium_core::{
    GymnasiumError, GymnasiumResult,
    space::{BoxSpace, DiscreteSpace},
};

use crate::classic_control::{ContinuousAction, DiscreteAction};

/// Refuse a discrete action every native env would refuse, before the wrapped
/// provider sees it. The wrapper stack reports any provider step error as
/// unknown provider state, but a native env rejects an out-of-space action
/// before it mutates anything, so this refusal can truthfully say so.
pub(super) fn admit_discrete_action(
    env_id: &str,
    action_space: &DiscreteSpace,
    action: &DiscreteAction,
) -> GymnasiumResult<()> {
    use gymnasium_core::Space;

    match action_space.check(action).issue() {
        None => Ok(()),
        Some(issue) => Err(unchanged_step_error(format!(
            "{env_id} action rejected by action_space: {issue}"
        ))),
    }
}

/// Refuse a continuous action every native env would refuse: a wrong shape,
/// non-contiguous storage or a non-finite value. Finite values outside the
/// bounds are admitted, because the native envs clip them as Gymnasium does.
pub(super) fn admit_continuous_action(
    env_id: &str,
    action_space: &BoxSpace<f32>,
    action: &ContinuousAction,
) -> GymnasiumResult<()> {
    if action.shape() != action_space.shape() {
        return Err(unchanged_step_error(format!(
            "{env_id} action must have shape {:?}, got {:?}",
            action_space.shape(),
            action.shape()
        )));
    }
    let Some(values) = action.as_slice_memory_order() else {
        return Err(unchanged_step_error(format!(
            "{env_id} action must be contiguous"
        )));
    };
    if let Some(value) = values.iter().find(|value| !value.is_finite()) {
        return Err(unchanged_step_error(format!(
            "{env_id} action must be finite, got {value}"
        )));
    }
    Ok(())
}

fn unchanged_step_error(message: String) -> GymnasiumError {
    GymnasiumError::EnvironmentOperationError {
        operation: gymnasium_core::EnvironmentOperation::Step,
        disposition: gymnasium_core::MutationDisposition::Unchanged,
        source: Box::new(GymnasiumError::ValueError(message)),
    }
}
