//! Core traits and implementations for reinforcement-learning environments.
//!
//! # Environment parameters and levels
//!
//! [`ParameterizedEnv`] exposes an environment's parameters, [`ParamSchema`] describes their
//! fields, and [`space::BoxSpace`] describes the ranges an outer loop can search. A caller can use
//! these APIs for domain randomization, learnability filtering, or regret minimization while
//! keeping the policy that selects each level in its own learner.
//!
//! A typical level-search loop works like this:
//!
//! 1. Inspect the search spaces. [`ParameterizedEnv::param_space`] describes the parameters a
//!    randomizer can vary. [`ParameterizedEnv::level_space`] also includes the initial state.
//! 2. Propose levels. An optimizer can sample the box space, and [`ParamSampler`] draws each field
//!    from its declared range and scale.
//! 3. Apply and score each level. [`ParameterizedEnv::set_params_map`] updates a scalar
//!    environment. `SyncVectorEnv::set_worker_params_map` updates one vector lane, allowing each
//!    lane to use a different level. Put a trial identifier in the reset option `tag` and read it
//!    from the reset `Info`.
//! 4. Replay a level by setting its `initial_state` reset key. This pins the starting state without
//!    consuming a random draw.
//! 5. Use the scores to choose the next levels.
//!
//! This crate provides the environment and parameter interfaces. The learner owns the regret
//! estimator, level buffer, or curriculum policy because each learner defines difficulty in its
//! own way.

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

#[cfg(feature = "cubecl-cpu")]
pub use backend::CubeClCpuBuffer;
#[cfg(feature = "cubecl-wgpu")]
pub use backend::CubeClWgpuBuffer;
#[cfg(feature = "burn")]
pub use backend::burn::{BurnTensor, burn_tensor_from_shape_vec_on};
pub use backend::{BackendKind, DType, DeviceKind, TensorLike, TensorMetadata};
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use backend::{CubeClBackend, CubeClBuffer, DeviceDType};
#[cfg(feature = "dataset")]
pub use dataset::{
    ActiveEpisodeLimit, AutoResetMode, DATASET_SCHEMA_VERSION, DatasetLimits, DatasetMetadata,
    Episode, EpisodeView, InfoFilter, InfoValueKind, JsonlRecordLocation, JsonlTrajectoryReader,
    JsonlTrajectoryRecord, JsonlTrajectoryWriter, RecorderOptions, ResetRecord,
    ScalarTrajectoryRecorder, StepRecordRef, TensorRecord, ThreadedTrajectoryWriter,
    TrajectoryBatch, TrajectoryWriter, Transition, TransitionView, TransitionViewIter,
    VectorTrajectoryRecorder, pin_output_paths, preflight_output_paths,
};
#[cfg(all(feature = "dataset", feature = "arrow"))]
pub use dataset::{
    ArrowColumnSummary, ArrowIpcSummary, ArrowIpcTrajectoryWriter, summarize_arrow_ipc,
    summarize_arrow_ipc_with_limits,
};
pub use env::{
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
pub use pacing::Pacer;
pub use registration::{
    EnvFactory, EnvIdentity, EnvSource, EnvSpec, OptionsRole, Registry, RewardRange,
    RewardSemantics, global_registry, make, make_dyn, make_raw, register, register_with_factory,
    register_with_spec, spec, validate_rust_env_id,
};
pub use space::{
    DictSpace, DynSpaceSampleUniform, MultiBinarySpace, MultiDiscreteSpace, Space, SpaceCheck,
    SpaceCheckIssue, TextSpace, TupleSpace,
};
#[cfg(feature = "dataset")]
pub use utils::error::{DatasetLimit, DatasetLimitLocation};
pub use utils::error::{
    EnvironmentOperation, GymnasiumError, MutationDisposition, PythonSpaceKind, VectorOperation,
};
pub use utils::result::GymnasiumResult;
pub use wrappers::action_repeat::ActionRepeat;
pub use wrappers::clip_action::ClipAction;
pub use wrappers::clipping::{
    ActionClipping, ClipObservation, ClipReward, VectorClipObservation, VectorClipReward,
};
pub use wrappers::delay_observation::DelayObservation;
pub use wrappers::domain_randomization::DomainRandomization;
pub use wrappers::frame_stack::{FrameStackObservation, FrameStackPadding};
pub use wrappers::normalize::{NormalizeObservation, NormalizeObservationState};
pub use wrappers::normalize_reward::{NormalizeReward, NormalizeRewardState};
pub use wrappers::param_sampler::{ParamDistribution, ParamSampler, SamplerRng};
pub use wrappers::record_episode_statistics::{
    RecordEpisodeStatistics, RecordEpisodeStatisticsState,
};
pub use wrappers::rescale_action::{RescaleAction, RescaleActionBound};
pub use wrappers::time_limit::TimeLimit;
pub use wrappers::transform::{
    TransformAction, TransformObservation, TransformReward, VectorTransformObservation,
    VectorTransformReward,
};
pub use wrappers::vector::{VectorWrapper, WrappedVectorEnv};
pub use wrappers::vector_domain_randomization::VectorDomainRandomization;
pub use wrappers::vector_normalize::VectorNormalizeObservation;
pub use wrappers::vector_normalize_reward::{VectorNormalizeReward, VectorNormalizeRewardState};
pub use wrappers::vector_record_episode_statistics::{
    VectorRecordEpisodeStatistics, VectorRecordEpisodeStatisticsState,
};
pub use wrappers::{WrappedEnv, Wrapper};

#[cfg(feature = "python")]
pub use backend::python::{
    PyObject, PyTensor, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig,
    PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv,
};

pub(crate) use utils::result::Result;

#[cfg(not(target_arch = "wasm32"))]
pub use env::AsyncVectorEnv;
