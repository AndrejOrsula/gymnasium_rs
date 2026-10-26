//! Action validation for Python Gymnasium adapters.

use crate::backend::TensorLike;
use crate::{DType, GymnasiumError, Result, Space};

pub(crate) fn validate_python_action<A, T, S>(
    action_space: &S,
    action: &T,
    adapter_name: &str,
) -> Result<()>
where
    A: DType,
    T: TensorLike<A>,
    S: Space<A, T>,
{
    let action_check = action_space.check(action);
    if let Some(issue) = action_check.issue() {
        return Err(GymnasiumError::ValueError(format!(
            "Action rejected by {adapter_name} action space: {issue}"
        )));
    }

    Ok(())
}
