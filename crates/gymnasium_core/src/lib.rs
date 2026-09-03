//! Gymnasium API for Reinforcement Learning.

pub mod backend;
#[cfg(feature = "dataset")]
pub mod dataset;
pub mod env;
pub mod pacing;
pub mod registration;
pub mod space;
pub mod telemetry;
pub mod utils;
pub mod wrappers;

#[cfg(feature = "burn")]
pub use backend::burn::{burn_tensor_from_shape_vec_on, BurnTensor};
pub use backend::{BackendKind, DType, DeviceKind, TensorLike, TensorMetadata};
#[cfg(feature = "cubecl-wgpu")]
pub use backend::{CubeClWgpuBuffer, DeviceDType};
#[cfg(feature = "dataset")]
pub use dataset::{
    pin_output_paths, preflight_output_paths, ActiveEpisodeLimit, AutoResetMode, DatasetLimits,
    DatasetMetadata, Episode, EpisodeView, InfoFilter, InfoValueKind, JsonlRecordLocation,
    JsonlTrajectoryReader, JsonlTrajectoryRecord, JsonlTrajectoryWriter, RecorderOptions,
    ResetRecord, ScalarTrajectoryRecorder, StepRecordRef, TensorRecord, TrajectoryBatch,
    TrajectoryWriter, Transition, TransitionView, TransitionViewIter, VectorTrajectoryRecorder,
    DATASET_SCHEMA_VERSION,
};
#[cfg(all(feature = "dataset", feature = "arrow"))]
pub use dataset::{
    summarize_arrow_ipc, summarize_arrow_ipc_with_limits, ArrowColumnSummary, ArrowIpcSummary,
    ArrowIpcTrajectoryWriter,
};
pub use env::{
    batch_tensors, check_env, check_vector_env, split_batched_tensor, BatchSpace, BoxDynEnv,
    BoxDynEnvFor, CheckIssue, CheckOptions, CheckReport, CheckedEnv, DynEnv, DynEnvExt,
    DynResetReturn, DynStepReturn, Env, EnvCheckMode, EnvConfig, EnvExt, EnvLifecycleState, Info,
    InfoValue, IntoInfo, OpaqueRenderOutput, Primitive, RenderFrame, RenderMode, RenderOutput,
    ResetOptions, ResetReturn, Scene, StepReturn, SyncVectorEnv, VectorAutoResetMode, VectorEnv,
    VectorInfo, VectorResetOptions, VectorResetPlan, VectorResetReturn, VectorStepInfoSource,
    VectorStepObservationSource, VectorStepReturn, VectorWorkerStep, VectorWorkerStepKind,
    ELAPSED_STEPS_KEY,
};
pub use pacing::Pacer;
pub use registration::{
    global_registry, make, make_dyn, make_raw, register, register_with_factory, register_with_spec,
    spec, validate_rust_env_id, EnvFactory, EnvSource, EnvSpec, Registry, RewardRange,
    RewardSemantics,
};
pub use space::{
    DictSpace, DynSpaceSampleUniform, MultiBinarySpace, MultiDiscreteSpace, Space, SpaceCheck,
    SpaceCheckIssue, TextSpace, TupleSpace,
};
#[cfg(feature = "dataset")]
pub use utils::error::{DatasetLimit, DatasetLimitLocation};
pub use utils::{
    error::{
        EnvironmentOperation, GymnasiumError, MutationDisposition, PythonSpaceKind, VectorOperation,
    },
    result::GymnasiumResult,
};
pub use wrappers::{
    action_repeat::ActionRepeat,
    clipping::ActionClipping,
    normalize::{NormalizeObservation, NormalizeObservationState},
    normalize_reward::{NormalizeReward, NormalizeRewardState},
    record_episode_statistics::{RecordEpisodeStatistics, RecordEpisodeStatisticsState},
    time_limit::TimeLimit,
    vector::{VectorWrapper, WrappedVectorEnv},
    vector_normalize::VectorNormalizeObservation,
    vector_normalize_reward::{VectorNormalizeReward, VectorNormalizeRewardState},
    vector_record_episode_statistics::{
        VectorRecordEpisodeStatistics, VectorRecordEpisodeStatisticsState,
    },
    WrappedEnv, Wrapper,
};

#[cfg(feature = "python")]
pub use backend::python::{
    PyObject, PyTensor, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig,
    PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv,
};

pub(crate) use utils::result::Result;
