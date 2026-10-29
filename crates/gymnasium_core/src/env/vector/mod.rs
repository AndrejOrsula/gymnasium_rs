//! Vectorized environment contracts: the [`VectorEnv`] trait, its typed
//! reset/step return values, per-worker step classification, batched spaces,
//! and tensor batching/splitting.
//!
//! # Private seam map
//!
//! The vector runtime's cross-cutting concerns each have ONE private owner:
//!
//! - `validation` — the single coherence rule set for vector returns and reset
//!   plans: [`VectorResetOptions::resolve`]/[`VectorResetPlan`] reset-mask and
//!   worker-option validation, [`VectorResetReturn`]/[`VectorStepReturn`]
//!   structural and producer validation, per-worker
//!   [`VectorWorkerStep`] classification, and the vector worker/operation
//!   error constructors. [`SyncVectorEnv`] and the vector wrappers prove
//!   their returns through this one owner; other implementations, such as the
//!   native catalog batches, build their returns directly, and
//!   [`check_vector_env`] checks any implementation.
//! - `autoreset` — the shared autoreset state machine:
//!   [`SyncVectorEnv`]'s per-worker lifecycle states, next-step/same-step
//!   reset scheduling, poison/close bookkeeping, and in-place recovery rules.
//!
//! Native `async_env` transports provider calls to persistent workers and feeds their replies
//! through that same state machine; admission and publication remain on the caller.
//!
//! The private `contracts` module owns the public contract types. Helpers live
//! in sibling files and are re-exported here: `batch_space` holds the
//! [`BatchSpace`] batched space, `checker` the [`check_vector_env`]
//! conformance checker, and `batching` the
//! [`batch_tensors`]/[`split_batched_tensor`] tensor layout owners.

#[cfg(test)]
use crate::{GymnasiumError, Info, InfoValue};

#[cfg(not(target_arch = "wasm32"))]
mod async_env;
mod autoreset;
mod batch_space;
mod batching;
mod checker;
mod validation;

#[cfg(not(target_arch = "wasm32"))]
pub use async_env::AsyncVectorEnv;
pub use autoreset::SyncVectorEnv;
pub(crate) use autoreset::{VectorResetPreparationPhase, WorkerState, WorkerStep};
pub use batch_space::BatchSpace;
pub use batching::{batch_tensors, split_batched_tensor};
pub use checker::{check_vector_env, check_vector_env_with_factory};
pub(crate) use validation::vector_operation_error;

mod contracts;
pub use contracts::{
    VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions, VectorResetPlan,
    VectorResetReturn, VectorStepInfoSource, VectorStepObservationSource, VectorStepReturn,
    VectorWorkerStep, VectorWorkerStepKind,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_infos_requires_exact_worker_width() {
        let mut first = Info::new();
        first.insert("value", 1_u64);
        let vector_info = VectorInfo::from_optional_infos(2, [Some(first), None])
            .expect("matching optional-info width must be accepted");
        assert_eq!(vector_info.num_envs(), 2);
        assert_eq!(
            vector_info.get("value"),
            Some([Some(InfoValue::U64(1)), None].as_slice())
        );

        for infos in [
            vec![Some(Info::new())],
            vec![Some(Info::new()), None, Some(Info::new())],
        ] {
            let error = VectorInfo::from_optional_infos(2, infos)
                .expect_err("a width mismatch must be rejected");
            assert!(matches!(error, GymnasiumError::ValueError(_)));
        }
    }
}
