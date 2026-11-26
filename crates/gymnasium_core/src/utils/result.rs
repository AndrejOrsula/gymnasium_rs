//! Result aliases for core operations.

use std::result;

use crate::GymnasiumError;

/// `Result<T, GymnasiumError>` for core operations.
pub type GymnasiumResult<T> = result::Result<T, GymnasiumError>;

/// Crate-local alias for `GymnasiumResult`.
pub(crate) type Result<T> = GymnasiumResult<T>;
