//! Gymnasium API for Reinforcement Learning.

pub mod backend;
#[cfg(feature = "dataset")]
pub mod dataset;
pub mod env;
pub mod registration;
pub mod space;
pub mod utils;
pub mod wrappers;

// /// Prelude module for the gymnasium crate that re-exports the most commonly used items.
// pub mod prelude {
//     pub use crate::{Env, GymnasiumError, GymnasiumResult, Space};
// }

pub use backend::{BackendKind, DType, DeviceKind, TensorLike, TensorMetadata};
#[cfg(feature = "dataset")]
pub use dataset::{
    AutoResetMode, DatasetMetadata, Episode, InfoFilter, InfoValueKind, JsonlTrajectoryWriter,
    RecorderOptions, ResetRecord, ScalarTrajectoryRecorder, StepRecordRef, TensorRecord,
    TrajectoryBatch, Transition, VectorTrajectoryRecorder, DATASET_SCHEMA_VERSION,
};
pub use env::{
    batch_tensors, check_env, check_vector_env, split_batched_tensor, BatchSpace, BoxDynEnv,
    BoxDynEnvFor, CheckedEnv, DynEnv, DynEnvExt, DynResetReturn, DynStepReturn, Env, EnvCheckIssue,
    EnvCheckMode, EnvCheckOptions, EnvCheckReport, EnvConfig, EnvExt, EnvLifecycleState, Info,
    InfoValue, IntoInfo, RenderMode, RenderOutput, ResetReturn, StepReturn, SyncVectorEnv,
    VectorAutoResetMode, VectorEnv, VectorEnvCheckIssue, VectorEnvCheckOptions,
    VectorEnvCheckReport, VectorInfo, VectorResetOptions, VectorResetReturn, VectorStepInfoSource,
    VectorStepObservationSource, VectorStepReturn, VectorWorkerStep, VectorWorkerStepKind,
};
pub use registration::{
    global_registry, make, make_dyn, make_raw, register, register_with_spec, spec,
    validate_rust_env_id, EnvSource, EnvSpec, Registry, RewardRange,
};
pub use space::{
    DynSpace, DynSpaceSampleUniform, MultiBinarySpace, MultiDiscreteSpace, Space, SpaceCheck,
    SpaceCheckIssue,
};
pub use utils::{error::GymnasiumError, result::GymnasiumResult};
pub use wrappers::{clipping::ActionClipping, time_limit::TimeLimit, WrappedEnv, Wrapper};

#[cfg(feature = "python")]
pub use backend::python::{PyObject, PyTensor, PythonEnv, PythonEnvConfig};

pub(crate) use utils::result::Result;
