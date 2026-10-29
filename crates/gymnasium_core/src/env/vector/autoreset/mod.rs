//! Private autoreset owner of the vector runtime (see the seam map in
//! [`super`]): [`SyncVectorEnv`]'s per-worker lifecycle state machine —
//! next-step/same-step reset scheduling, poison and close bookkeeping, and
//! full-reset recovery. Reset plans and produced returns are proved through
//! the sibling `validation` owner before worker state is published.
//!
//! The owner is split along its lifecycle: `construction` assembles workers
//! and derives the shared spaces, `access` holds the observing and mutable
//! doors, `reset` and `step` own the two scheduling paths, and `params` the per-lane
//! parameter doors. Wrapped workers' threaded stepping lives in `crate::wrappers::threaded`.
//! `sync_vector_env` owns the shared state and coordinates render and close with the lifecycle
//! operations in those children.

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
pub(crate) use sync_vector_env::VectorResetPreparationPhase;
pub(crate) use sync_vector_env::WorkerState;
pub(in crate::env::vector) use sync_vector_env::refuse;
