//! Public Rust API for Gymnasium-compatible reinforcement-learning environments.

// The facade's root paths are an explicit, reviewed contract: every re-export is listed by
// name under the facade's own feature gates, so additions to `gymnasium_core` do not leak in.
// `tests/public_api/` pins this list; change both together and never glob re-export.

// Subsystem modules.
#[cfg(feature = "dataset")]
pub use gymnasium_core::dataset;
pub use gymnasium_core::{
    backend, env, metrics, pacing, registration, reward, space, telemetry, utils, wrappers,
};
#[cfg(feature = "envs")]
pub use gymnasium_envs as envs;

// Tensor backends.
#[cfg(feature = "cubecl-cpu")]
pub use gymnasium_core::CubeClCpuBuffer;
#[cfg(feature = "cubecl-wgpu")]
pub use gymnasium_core::CubeClWgpuBuffer;
pub use gymnasium_core::{BackendKind, DType, DeviceKind, TensorLike, TensorMetadata};
#[cfg(feature = "burn")]
pub use gymnasium_core::{BurnTensor, burn_tensor_from_shape_vec_on};
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use gymnasium_core::{CubeClBackend, CubeClBuffer, DeviceDType};

// Environments, vector environments, parameters, rendering and environment checks.
pub use gymnasium_core::{
    BatchSpace, BoxDynEnv, BoxDynEnvFor, CheckIssue, CheckOptions, CheckReport, CheckedEnv, DynEnv,
    DynEnvExt, DynResetReturn, DynStepReturn, ELAPSED_STEPS_KEY, Env, EnvCheckMode, EnvConfig,
    EnvExt, EnvLifecycleState, EnvParams, INIT_PREFIX, INITIAL_STATE_KEY, IS_SUCCESS_KEY, Info,
    InfoValue, IntoInfo, NativeResetRequest, OpaqueRenderOutput, PARAMS_KEY, ParamField, ParamKind,
    ParamMutability, ParamSchema, ParamWritePolicy, ParameterizedEnv, Primitive, RenderFrame,
    RenderMode, RenderOutput, ResetOptions, ResetReturn, Scale, Scene, SplitLevel, StepReturn,
    SyncVectorEnv, TAG_KEY, VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions,
    VectorResetPlan, VectorResetReturn, VectorStepInfoSource, VectorStepObservationSource,
    VectorStepReturn, VectorWorkerStep, VectorWorkerStepKind, batch_tensors, check_env,
    check_env_with_factory, check_parameterized_env, check_parameterized_env_with_probes,
    check_params_reset_stability, check_vector_env, check_vector_env_with_factory,
    split_batched_tensor,
};

// Real-time pacing.
pub use gymnasium_core::Pacer;

// Registration.
pub use gymnasium_core::{
    EnvFactory, EnvIdentity, EnvSource, EnvSpec, OptionsRole, Registry, RewardRange,
    RewardSemantics, global_registry, make, make_dyn, make_raw, register, register_with_factory,
    register_with_spec, spec, validate_rust_env_id,
};

// Spaces.
pub use gymnasium_core::{
    DictSpace, DynSpaceSampleUniform, MultiBinarySpace, MultiDiscreteSpace, Space, SpaceCheck,
    SpaceCheckIssue, TextSpace, TupleSpace,
};

// Errors and results.
#[cfg(feature = "dataset")]
pub use gymnasium_core::{DatasetLimit, DatasetLimitLocation};
pub use gymnasium_core::{
    EnvironmentOperation, GymnasiumError, GymnasiumResult, MutationDisposition, PythonSpaceKind,
    VectorOperation,
};

// Wrappers.
pub use gymnasium_core::{
    ActionClipping, ActionRepeat, ClipAction, ClipObservation, ClipReward, DelayObservation,
    DomainRandomization, FrameStackObservation, FrameStackPadding, NormalizeObservation,
    NormalizeObservationState, NormalizeReward, NormalizeRewardState, ParamDistribution,
    ParamSampler, RecordEpisodeStatistics, RecordEpisodeStatisticsState, RescaleAction,
    RescaleActionBound, SamplerRng, TimeLimit, TransformAction, TransformObservation,
    TransformReward, VectorClipObservation, VectorClipReward, VectorDomainRandomization,
    VectorNormalizeObservation, VectorNormalizeReward, VectorNormalizeRewardState,
    VectorRecordEpisodeStatistics, VectorRecordEpisodeStatisticsState, VectorTransformObservation,
    VectorTransformReward, VectorWrapper, WrappedEnv, WrappedVectorEnv, Wrapper,
};

// Trajectory recording.
#[cfg(feature = "dataset")]
pub use gymnasium_core::{
    ActiveEpisodeLimit, AutoResetMode, DATASET_SCHEMA_VERSION, DatasetLimits, DatasetMetadata,
    Episode, EpisodeView, InfoFilter, InfoValueKind, JsonlRecordLocation, JsonlTrajectoryReader,
    JsonlTrajectoryRecord, JsonlTrajectoryWriter, RecorderOptions, ResetRecord,
    ScalarTrajectoryRecorder, StepRecordRef, TensorRecord, TrajectoryBatch, TrajectoryWriter,
    Transition, TransitionView, TransitionViewIter, VectorTrajectoryRecorder, pin_output_paths,
    preflight_output_paths,
};
#[cfg(feature = "arrow")]
pub use gymnasium_core::{
    ArrowColumnSummary, ArrowIpcSummary, ArrowIpcTrajectoryWriter, summarize_arrow_ipc,
    summarize_arrow_ipc_with_limits,
};

// Python-hosted environments.
#[cfg(feature = "python")]
pub use gymnasium_core::{
    PyObject, PyTensor, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig,
    PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv,
};

#[cfg(not(target_arch = "wasm32"))]
pub use gymnasium_core::AsyncVectorEnv;
