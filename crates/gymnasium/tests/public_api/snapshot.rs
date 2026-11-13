//! The pinned public root paths of the `gymnasium` facade, one `use` per path: ungated paths at
//! the top level, gated paths in one `#[cfg(...)] mod` per gate, whose predicate matches the one
//! in `src/lib.rs`. `cargo fmt` keeps each block sorted. Compiling this module proves that every
//! pinned path enabled by the current features resolves, and `main.rs` compares the whole list
//! with `src/lib.rs`. Edit it only together with `src/lib.rs`, as a reviewed public API change.

#![expect(
    unused_imports,
    reason = "the imports are the compile-time API snapshot"
)]

use gymnasium::ActionClipping;
use gymnasium::ActionRepeat;
use gymnasium::BackendKind;
use gymnasium::BatchSpace;
use gymnasium::BoxDynEnv;
use gymnasium::BoxDynEnvFor;
use gymnasium::CheckIssue;
use gymnasium::CheckOptions;
use gymnasium::CheckReport;
use gymnasium::CheckedEnv;
use gymnasium::ClipAction;
use gymnasium::ClipObservation;
use gymnasium::ClipReward;
use gymnasium::DType;
use gymnasium::DelayObservation;
use gymnasium::DeviceKind;
use gymnasium::DictSpace;
use gymnasium::DomainRandomization;
use gymnasium::DynEnv;
use gymnasium::DynEnvExt;
use gymnasium::DynResetReturn;
use gymnasium::DynSpaceSampleUniform;
use gymnasium::DynStepReturn;
use gymnasium::ELAPSED_STEPS_KEY;
use gymnasium::Env;
use gymnasium::EnvCheckMode;
use gymnasium::EnvConfig;
use gymnasium::EnvExt;
use gymnasium::EnvFactory;
use gymnasium::EnvIdentity;
use gymnasium::EnvLifecycleState;
use gymnasium::EnvParams;
use gymnasium::EnvSource;
use gymnasium::EnvSpec;
use gymnasium::EnvironmentOperation;
use gymnasium::FrameStackObservation;
use gymnasium::FrameStackPadding;
use gymnasium::GymnasiumError;
use gymnasium::GymnasiumResult;
use gymnasium::INIT_PREFIX;
use gymnasium::INITIAL_STATE_KEY;
use gymnasium::IS_SUCCESS_KEY;
use gymnasium::Info;
use gymnasium::InfoValue;
use gymnasium::IntoInfo;
use gymnasium::MultiBinarySpace;
use gymnasium::MultiDiscreteSpace;
use gymnasium::MutationDisposition;
use gymnasium::NativeResetRequest;
use gymnasium::NormalizeObservation;
use gymnasium::NormalizeObservationState;
use gymnasium::NormalizeReward;
use gymnasium::NormalizeRewardState;
use gymnasium::OpaqueRenderOutput;
use gymnasium::PARAMS_KEY;
use gymnasium::Pacer;
use gymnasium::ParamDistribution;
use gymnasium::ParamField;
use gymnasium::ParamKind;
use gymnasium::ParamMutability;
use gymnasium::ParamSampler;
use gymnasium::ParamSchema;
use gymnasium::ParameterizedEnv;
use gymnasium::Primitive;
use gymnasium::PythonSpaceKind;
use gymnasium::RecordEpisodeStatistics;
use gymnasium::RecordEpisodeStatisticsState;
use gymnasium::Registry;
use gymnasium::RenderFrame;
use gymnasium::RenderMode;
use gymnasium::RenderOutput;
use gymnasium::RescaleAction;
use gymnasium::RescaleActionBound;
use gymnasium::ResetOptions;
use gymnasium::ResetReturn;
use gymnasium::RewardRange;
use gymnasium::RewardSemantics;
use gymnasium::SamplerRng;
use gymnasium::Scale;
use gymnasium::Scene;
use gymnasium::Space;
use gymnasium::SpaceCheck;
use gymnasium::SpaceCheckIssue;
use gymnasium::SplitLevel;
use gymnasium::StepReturn;
use gymnasium::SyncVectorEnv;
use gymnasium::TAG_KEY;
use gymnasium::TensorLike;
use gymnasium::TensorMetadata;
use gymnasium::TextSpace;
use gymnasium::TimeLimit;
use gymnasium::TransformAction;
use gymnasium::TransformObservation;
use gymnasium::TransformReward;
use gymnasium::TupleSpace;
use gymnasium::VectorAutoResetMode;
use gymnasium::VectorClipObservation;
use gymnasium::VectorClipReward;
use gymnasium::VectorDomainRandomization;
use gymnasium::VectorEnv;
use gymnasium::VectorInfo;
use gymnasium::VectorNormalizeObservation;
use gymnasium::VectorNormalizeReward;
use gymnasium::VectorNormalizeRewardState;
use gymnasium::VectorOperation;
use gymnasium::VectorRecordEpisodeStatistics;
use gymnasium::VectorRecordEpisodeStatisticsState;
use gymnasium::VectorResetOptions;
use gymnasium::VectorResetPlan;
use gymnasium::VectorResetReturn;
use gymnasium::VectorStepInfoSource;
use gymnasium::VectorStepObservationSource;
use gymnasium::VectorStepReturn;
use gymnasium::VectorTransformObservation;
use gymnasium::VectorTransformReward;
use gymnasium::VectorWorkerStep;
use gymnasium::VectorWorkerStepKind;
use gymnasium::VectorWrapper;
use gymnasium::WrappedEnv;
use gymnasium::WrappedVectorEnv;
use gymnasium::Wrapper;
use gymnasium::backend;
use gymnasium::batch_tensors;
use gymnasium::check_env;
use gymnasium::check_env_with_factory;
use gymnasium::check_parameterized_env;
use gymnasium::check_parameterized_env_with_probes;
use gymnasium::check_params_reset_stability;
use gymnasium::check_vector_env;
use gymnasium::check_vector_env_with_factory;
use gymnasium::env;
use gymnasium::global_registry;
use gymnasium::make;
use gymnasium::make_dyn;
use gymnasium::make_raw;
use gymnasium::metrics;
use gymnasium::pacing;
use gymnasium::register;
use gymnasium::register_with_factory;
use gymnasium::register_with_spec;
use gymnasium::registration;
use gymnasium::reward;
use gymnasium::space;
use gymnasium::spec;
use gymnasium::split_batched_tensor;
use gymnasium::telemetry;
use gymnasium::utils;
use gymnasium::validate_rust_env_id;
use gymnasium::wrappers;

#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
mod feature_cubecl_any {
    use gymnasium::CubeClBackend;
    use gymnasium::CubeClBuffer;
    use gymnasium::DeviceDType;
}

#[cfg(feature = "arrow")]
mod feature_arrow {
    use gymnasium::ArrowColumnSummary;
    use gymnasium::ArrowIpcSummary;
    use gymnasium::ArrowIpcTrajectoryWriter;
    use gymnasium::summarize_arrow_ipc;
    use gymnasium::summarize_arrow_ipc_with_limits;
}

#[cfg(feature = "burn")]
mod feature_burn {
    use gymnasium::BurnTensor;
    use gymnasium::burn_tensor_from_shape_vec_on;
}

#[cfg(feature = "cubecl-cpu")]
mod feature_cubecl_cpu {
    use gymnasium::CubeClCpuBuffer;
}

#[cfg(feature = "cubecl-wgpu")]
mod feature_cubecl_wgpu {
    use gymnasium::CubeClWgpuBuffer;
}

#[cfg(feature = "dataset")]
mod feature_dataset {
    use gymnasium::ActiveEpisodeLimit;
    use gymnasium::AutoResetMode;
    use gymnasium::DATASET_SCHEMA_VERSION;
    use gymnasium::DatasetLimit;
    use gymnasium::DatasetLimitLocation;
    use gymnasium::DatasetLimits;
    use gymnasium::DatasetMetadata;
    use gymnasium::Episode;
    use gymnasium::EpisodeView;
    use gymnasium::InfoFilter;
    use gymnasium::InfoValueKind;
    use gymnasium::JsonlRecordLocation;
    use gymnasium::JsonlTrajectoryReader;
    use gymnasium::JsonlTrajectoryRecord;
    use gymnasium::JsonlTrajectoryWriter;
    use gymnasium::RecorderOptions;
    use gymnasium::ResetRecord;
    use gymnasium::ScalarTrajectoryRecorder;
    use gymnasium::StepRecordRef;
    use gymnasium::TensorRecord;
    use gymnasium::TrajectoryBatch;
    use gymnasium::TrajectoryWriter;
    use gymnasium::Transition;
    use gymnasium::TransitionView;
    use gymnasium::TransitionViewIter;
    use gymnasium::VectorTrajectoryRecorder;
    use gymnasium::dataset;
    use gymnasium::pin_output_paths;
    use gymnasium::preflight_output_paths;
}

#[cfg(feature = "envs")]
mod feature_envs {
    use gymnasium::envs;
}

#[cfg(feature = "python")]
mod feature_python {
    use gymnasium::PyObject;
    use gymnasium::PyTensor;
    use gymnasium::PythonDiscreteActionEnv;
    use gymnasium::PythonEnv;
    use gymnasium::PythonEnvConfig;
    use gymnasium::PythonMultiBinaryActionEnv;
    use gymnasium::PythonMultiDiscreteActionEnv;
}

#[cfg(not(target_arch = "wasm32"))]
mod native_threads {
    use gymnasium::AsyncVectorEnv;
}
