//! Gymnasium API for Reinforcement Learning.

pub mod backend;
#[cfg(feature = "dataset")]
pub mod dataset;
pub mod env;
pub mod pacing;
pub mod registration;
pub mod space;
pub mod utils;
pub mod wrappers;

// /// Prelude module for the gymnasium crate that re-exports the most commonly used items.
// pub mod prelude {
//     pub use crate::{Env, GymnasiumError, GymnasiumResult, Space};
// }

#[cfg(feature = "burn")]
pub use backend::burn::{burn_tensor_from_shape_vec_on, BurnTensor};
pub use backend::{BackendKind, DType, DeviceKind, TensorLike, TensorMetadata};
#[cfg(feature = "cubecl-wgpu")]
pub use backend::{CubeClWgpuBuffer, DeviceDType};
#[cfg(all(feature = "dataset", feature = "arrow"))]
pub use dataset::{summarize_arrow_ipc, ArrowColumnSummary, ArrowIpcSummary};
#[cfg(feature = "dataset")]
pub use dataset::{
    AutoResetMode, DatasetMetadata, Episode, EpisodeView, InfoFilter, InfoValueKind,
    JsonlTrajectoryReader, JsonlTrajectoryWriter, RecorderOptions, ResetRecord,
    ScalarTrajectoryRecorder, StepRecordRef, TensorRecord, TrajectoryBatch, Transition,
    TransitionView, TransitionViewIter, VectorTrajectoryRecorder, DATASET_SCHEMA_VERSION,
};
pub use env::{
    batch_tensors, check_env, check_vector_env, split_batched_tensor, BatchSpace, BoxDynEnv,
    BoxDynEnvFor, CheckIssue, CheckOptions, CheckReport, CheckedEnv, DynEnv, DynEnvExt,
    DynResetReturn, DynStepReturn, Env, EnvCheckMode, EnvConfig, EnvExt, EnvLifecycleState, Info,
    InfoValue, IntoInfo, OpaqueRenderOutput, Primitive, RenderFrame, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn, SyncVectorEnv, VectorAutoResetMode, VectorEnv,
    VectorInfo, VectorResetOptions, VectorResetPlan, VectorResetReturn, VectorStepInfoSource,
    VectorStepObservationSource, VectorStepReturn, VectorWorkerStep, VectorWorkerStepKind,
};
pub use pacing::Pacer;
pub use registration::{
    global_registry, make, make_dyn, make_raw, register, register_with_spec, spec,
    validate_rust_env_id, EnvSource, EnvSpec, Registry, RewardRange, RewardSemantics,
};
pub use space::{
    DictSpace, DynSpaceSampleUniform, MultiBinarySpace, MultiDiscreteSpace, Space, SpaceCheck,
    SpaceCheckIssue, TextSpace, TupleSpace,
};
pub use utils::{
    error::{GymnasiumError, PythonSpaceKind},
    result::GymnasiumResult,
};
pub use wrappers::{
    clipping::ActionClipping,
    normalize::{NormalizeObservation, NormalizeObservationState},
    normalize_reward::{NormalizeReward, NormalizeRewardState},
    record_episode_statistics::RecordEpisodeStatistics,
    time_limit::TimeLimit,
    vector::{VectorWrapper, WrappedVectorEnv},
    vector_normalize::VectorNormalizeObservation,
    vector_normalize_reward::{VectorNormalizeReward, VectorNormalizeRewardState},
    vector_record_episode_statistics::VectorRecordEpisodeStatistics,
    WrappedEnv, Wrapper,
};

#[cfg(feature = "python")]
pub use backend::python::{
    PyObject, PyTensor, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig,
    PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv,
};

pub(crate) use utils::result::Result;
