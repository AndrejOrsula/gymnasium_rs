//! Result aliases for core operations.

use std::result;

use crate::GymnasiumError;

/// Result wrapper for `GymnasiumError`.
pub type GymnasiumResult<T> = result::Result<T, GymnasiumError>;

/// Crate-local alias for `GymnasiumResult`.
pub(crate) type Result<T> = GymnasiumResult<T>;
