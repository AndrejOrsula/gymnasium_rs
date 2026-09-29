//! Gymnasium API for Reinforcement Learning.
//!
//! # Designing levels, in one window
//!
//! An environment here is a world plus the numbers that define it. Those numbers are readable and
//! writable through [`ParameterizedEnv`], described by [`ParamSchema`], and searchable as a
//! [`space::BoxSpace`]. That is enough to run an outer loop that chooses what the learner faces
//! next, and this crate deliberately stops there: it owns the doors, and never the loop.
//!
//! The shape of one window, whether the outer loop is domain randomization, learnability
//! filtering, or a black-box regret maximiser:
//!
//! 1. Ask the environment what is worth searching. [`ParameterizedEnv::param_space`] is the
//!    physics surface a randomizer varies; [`ParameterizedEnv::level_space`] is the design
//!    surface, which adds the initial state, because a level is a world plus where the episode
//!    starts.
//! 2. Propose levels. An optimiser samples the box; a randomizer uses [`ParamSampler`], which
//!    draws each field from its own declared range and scale.
//! 3. Write each level and score it. [`ParameterizedEnv::set_params_map`] retargets a scalar
//!    environment; `SyncVectorEnv::set_worker_params_map` retargets one lane of a batch, so lanes
//!    can hold different levels at once. Pass `tag` in the reset options to stamp the episode with
//!    the trial identity, and read it back from the reset `Info`.
//! 4. Replay what you scored. A level's `initial_state` reset key pins the exact start, and
//!    pinning consumes no random draw, so a replayed episode is the episode you scored.
//! 5. Feed the scores back and open the next window.
//!
//! What is deliberately absent: no regret estimator, no level buffer, no curriculum. Those belong
//! to the learner, which knows its own value function; building them in would make every consumer
//! inherit one loop's idea of difficulty.

pub mod backend;
#[cfg(feature = "dataset")]
pub mod dataset;
pub mod env;
pub mod metrics;
pub mod pacing;
pub mod registration;
pub mod reward;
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
    batch_tensors, check_env, check_parameterized_env, check_parameterized_env_with_probes,
    check_params_reset_stability, check_vector_env, split_batched_tensor, BatchSpace, BoxDynEnv,
    BoxDynEnvFor, CheckIssue, CheckOptions, CheckReport, CheckedEnv, DynEnv, DynEnvExt,
    DynResetReturn, DynStepReturn, Env, EnvCheckMode, EnvConfig, EnvExt, EnvLifecycleState,
    EnvParams, Info, InfoValue, IntoInfo, NativeResetRequest, OpaqueRenderOutput, ParamField,
    ParamKind, ParamMutability, ParamSchema, ParameterizedEnv, Primitive, RenderFrame, RenderMode,
    RenderOutput, ResetOptions, ResetReturn, Scale, Scene, SplitLevel, StepReturn, SyncVectorEnv,
    VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions, VectorResetPlan,
    VectorResetReturn, VectorStepInfoSource, VectorStepObservationSource, VectorStepReturn,
    VectorWorkerStep, VectorWorkerStepKind, ELAPSED_STEPS_KEY, INITIAL_STATE_KEY, INIT_PREFIX,
    IS_SUCCESS_KEY, PARAMS_KEY, TAG_KEY,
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
    domain_randomization::DomainRandomization,
    normalize::{NormalizeObservation, NormalizeObservationState},
    normalize_reward::{NormalizeReward, NormalizeRewardState},
    param_sampler::{ParamDistribution, ParamSampler, SamplerRng},
    record_episode_statistics::{RecordEpisodeStatistics, RecordEpisodeStatisticsState},
    time_limit::TimeLimit,
    vector::{VectorWrapper, WrappedVectorEnv},
    vector_domain_randomization::VectorDomainRandomization,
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
