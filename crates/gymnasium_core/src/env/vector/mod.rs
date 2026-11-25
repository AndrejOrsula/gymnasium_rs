//! Vectorized environment contracts, per-worker step results, batched spaces, and tensor helpers.
//!
//! [`VectorEnv`] defines reset and step behavior. [`SyncVectorEnv`] and native async vectors share
//! autoreset scheduling; [`VectorWorkerStep`] identifies each worker's transition and reset result.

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
