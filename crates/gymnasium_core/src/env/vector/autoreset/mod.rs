//! Private autoreset owner of the vector runtime (see the seam map in
//! [`super`]): [`SyncVectorEnv`]'s per-worker lifecycle state machine —
//! next-step/same-step reset scheduling, poison and close bookkeeping, and
//! full-reset recovery. Reset plans and produced returns are proved through
//! the sibling `validation` owner before worker state is published.
//!
//! The owner is split along its lifecycle: `construction` assembles workers
//! and derives the shared spaces, `access` holds the observing and mutable
//! doors, `reset` and `step` own the two scheduling paths, `threaded` runs a
//! step's inner environment calls on several threads for wrapped `Send`
//! workers, and `params` the per-lane parameter doors. `sync_vector_env` owns the shared state
//! and coordinates render and close with the lifecycle operations in those children.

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
mod threaded;

pub use sync_vector_env::SyncVectorEnv;
pub(crate) use sync_vector_env::VectorResetPreparationPhase;
pub(in crate::env::vector) use sync_vector_env::{WorkerState, refuse};
