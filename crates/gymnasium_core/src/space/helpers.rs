use crate::backend::{DType, TensorLike};
use crate::{GymnasiumError, Result};
use std::result;

pub(crate) fn tensor_values<A, T>(value: &T) -> result::Result<Vec<A>, String>
where
    A: DType,
    T: TensorLike<A>,
{
    value.to_vec().map_err(|err| err.to_string())
}

/// Reserve space for values produced by a public space operation without allowing an allocator
/// failure or capacity overflow to unwind the caller.
pub(crate) fn try_reserve_space<T>(capacity: usize, description: &str) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(|error| {
        GymnasiumError::ValueError(format!(
            "Cannot reserve {capacity} values for {description}: {error}"
        ))
    })?;
    Ok(values)
}
