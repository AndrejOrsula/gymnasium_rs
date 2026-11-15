//! The pinned public root paths of the `gymnasium` facade, one `use` per path: ungated paths at
//! the top level, gated paths in one `#[cfg(...)] mod` per gate, whose predicate matches the one
//! in `src/lib.rs`. `cargo fmt` keeps each block sorted. Compiling this module proves that every
//! pinned path enabled by the current features resolves, and `main.rs` compares the whole list
//! with `src/lib.rs`. Edit it only together with `src/lib.rs`, as a reviewed public API change.

#![expect(
    unused_imports,
    reason = "the imports are the compile-time API snapshot"
)]

use gymnasium::{
    ActionClipping, ActionRepeat, BackendKind, BatchSpace, BoxDynEnv, BoxDynEnvFor, CheckIssue,
    CheckOptions, CheckReport, CheckedEnv, ClipAction, ClipObservation, ClipReward, DType,
    DelayObservation, DeviceKind, DictSpace, DomainRandomization, DynEnv, DynEnvExt,
    DynResetReturn, DynSpaceSampleUniform, DynStepReturn, ELAPSED_STEPS_KEY, Env, EnvCheckMode,
    EnvConfig, EnvExt, EnvFactory, EnvIdentity, EnvLifecycleState, EnvParams, EnvSource, EnvSpec,
    EnvironmentOperation, FrameStackObservation, FrameStackPadding, GymnasiumError,
    GymnasiumResult, INIT_PREFIX, INITIAL_STATE_KEY, IS_SUCCESS_KEY, Info, InfoValue, IntoInfo,
    MultiBinarySpace, MultiDiscreteSpace, MutationDisposition, NativeResetRequest,
    NormalizeObservation, NormalizeObservationState, NormalizeReward, NormalizeRewardState,
    OpaqueRenderOutput, OptionsRole, PARAMS_KEY, Pacer, ParamDistribution, ParamField, ParamKind,
    ParamMutability, ParamSampler, ParamSchema, ParamWritePolicy, ParameterizedEnv, Primitive,
    PythonSpaceKind, RecordEpisodeStatistics, RecordEpisodeStatisticsState, Registry, RenderFrame,
    RenderMode, RenderOutput, RescaleAction, RescaleActionBound, ResetOptions, ResetReturn,
    RewardRange, RewardSemantics, SamplerRng, Scale, Scene, Space, SpaceCheck, SpaceCheckIssue,
    SplitLevel, StepReturn, SyncVectorEnv, TAG_KEY, TensorLike, TensorMetadata, TextSpace,
    TimeLimit, TransformAction, TransformObservation, TransformReward, TupleSpace,
    VectorAutoResetMode, VectorClipObservation, VectorClipReward, VectorDomainRandomization,
    VectorEnv, VectorInfo, VectorNormalizeObservation, VectorNormalizeReward,
    VectorNormalizeRewardState, VectorOperation, VectorRecordEpisodeStatistics,
    VectorRecordEpisodeStatisticsState, VectorResetOptions, VectorResetPlan, VectorResetReturn,
    VectorStepInfoSource, VectorStepObservationSource, VectorStepReturn,
    VectorTransformObservation, VectorTransformReward, VectorWorkerStep, VectorWorkerStepKind,
    VectorWrapper, WrappedEnv, WrappedVectorEnv, Wrapper, backend, batch_tensors, check_env,
    check_env_with_factory, check_parameterized_env, check_parameterized_env_with_probes,
    check_params_reset_stability, check_vector_env, check_vector_env_with_factory, env,
    global_registry, make, make_dyn, make_raw, metrics, pacing, register, register_with_factory,
    register_with_spec, registration, reward, space, spec, split_batched_tensor, telemetry, utils,
    validate_rust_env_id, wrappers,
};

#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
mod feature_cubecl_any {
    use gymnasium::{CubeClBackend, CubeClBuffer, DeviceDType};
}

#[cfg(feature = "arrow")]
mod feature_arrow {
    use gymnasium::{
        ArrowColumnSummary, ArrowIpcSummary, ArrowIpcTrajectoryWriter, summarize_arrow_ipc,
        summarize_arrow_ipc_with_limits,
    };
}

#[cfg(feature = "burn")]
mod feature_burn {
    use gymnasium::{BurnTensor, burn_tensor_from_shape_vec_on};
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
    use gymnasium::{
        ActiveEpisodeLimit, AutoResetMode, DATASET_SCHEMA_VERSION, DatasetLimit,
        DatasetLimitLocation, DatasetLimits, DatasetMetadata, Episode, EpisodeView, InfoFilter,
        InfoValueKind, JsonlRecordLocation, JsonlTrajectoryReader, JsonlTrajectoryRecord,
        JsonlTrajectoryWriter, RecorderOptions, ResetRecord, ScalarTrajectoryRecorder,
        StepRecordRef, TensorRecord, TrajectoryBatch, TrajectoryWriter, Transition, TransitionView,
        TransitionViewIter, VectorTrajectoryRecorder, dataset, pin_output_paths,
        preflight_output_paths,
    };
}

#[cfg(feature = "envs")]
mod feature_envs {
    use gymnasium::envs;
}

#[cfg(feature = "python")]
mod feature_python {
    use gymnasium::{
        PyObject, PyTensor, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig,
        PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv,
    };
}

#[cfg(not(target_arch = "wasm32"))]
mod native_threads {
    use gymnasium::AsyncVectorEnv;
}
