//! Environment traits, spaces, vector environments, and wrappers' underlying contracts.

mod checker;
mod r#dyn;
mod info;
mod lifecycle;
mod params;
mod raster;
mod render;
mod return_types;
mod vector;

pub use checker::{
    CheckIssue, CheckOptions, CheckReport, EnvCheckMode, check_env, check_env_with_factory,
    check_parameterized_env, check_parameterized_env_with_probes, check_params_reset_stability,
};
pub use r#dyn::{BoxDynEnv, BoxDynEnvFor, DynEnv, DynEnvExt, DynResetReturn, DynStepReturn};
pub use info::{ELAPSED_STEPS_KEY, Info, InfoValue, IntoInfo};
pub(crate) use info::{MAX_DIAGNOSTIC_NAME_BYTES, validate_diagnostic_name};
pub use lifecycle::{CheckedEnv, EnvExt, EnvLifecycleState};
pub use params::{
    EnvParams, INIT_PREFIX, INITIAL_STATE_KEY, IS_SUCCESS_KEY, NativeResetRequest, PARAMS_KEY,
    ParamField, ParamKind, ParamMutability, ParamSchema, ParamWritePolicy, ParameterizedEnv, Scale,
    SplitLevel, TAG_KEY,
};
pub use raster::{PixelSampling, RasterGrid};
pub use render::{OpaqueRenderOutput, Primitive, RenderFrame, RenderMode, RenderOutput, Scene};
pub use return_types::{ResetReturn, StepReturn};
pub use vector::{
    BatchSpace, SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions,
    VectorResetPlan, VectorResetReturn, VectorStepInfoSource, VectorStepObservationSource,
    VectorStepReturn, VectorWorkerStep, VectorWorkerStepKind, batch_tensors, check_vector_env,
    check_vector_env_with_factory, split_batched_tensor,
};

// Crate-private lifecycle seam for wrapped workers' threaded stepping.
pub(crate) use vector::{
    VectorResetPreparationPhase, WorkerState, WorkerStep, vector_operation_error,
};

mod contracts;
pub use contracts::{Env, EnvConfig, ResetOptions};

#[cfg(not(target_arch = "wasm32"))]
pub use vector::AsyncVectorEnv;
