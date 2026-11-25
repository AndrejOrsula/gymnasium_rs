//! Synchronous vector workers and autoreset scheduling.
//!
//! Finished workers follow the selected next-step or same-step reset policy. Failed operations
//! update worker status. A full reset recovers poisoned workers.

use super::validation::vector_operation_error;
use super::{
    BatchSpace, VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions, VectorResetPlan,
    VectorResetReturn, VectorStepReturn, batch_tensors,
};

mod access;
mod construction;
mod params;
mod reset;
pub(super) mod step;
mod sync_vector_env;

pub(crate) use step::WorkerStep;
pub use sync_vector_env::SyncVectorEnv;
pub(in crate::env::vector) use sync_vector_env::refuse;
pub(crate) use sync_vector_env::{VectorResetPreparationPhase, WorkerState};
