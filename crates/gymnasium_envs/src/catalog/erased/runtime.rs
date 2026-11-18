//! Private per-row execution choice; public catalog vector types keep their existing shape.

use super::HostInstanceSpec;
use crate::catalog::VectorizationMode;
#[cfg(not(target_arch = "wasm32"))]
use gymnasium_core::AsyncVectorEnv;
use gymnasium_core::{
    BatchSpace, Env, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult as Result, Info,
    InfoValue, ParameterizedEnv, RenderOutput, SyncVectorEnv, VectorAutoResetMode, VectorEnv,
    VectorResetOptions, VectorResetReturn, VectorStepReturn, WrappedEnv,
};
use std::collections::BTreeMap;
use std::fmt;
#[cfg(feature = "rapier")]
use std::num::NonZeroUsize;
use std::time::Duration;

pub(in crate::catalog) enum CatalogVector<E: Env<InfoType = Info> + 'static> {
    Sync(SyncVectorEnv<E>),
    #[cfg(not(target_arch = "wasm32"))]
    Async {
        env: Box<AsyncVectorEnv<E>>,
        spec: EnvSpec,
        fps: Option<u32>,
    },
}
impl<E: Env<InfoType = Info> + 'static> fmt::Debug for CatalogVector<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CatalogVector").finish_non_exhaustive()
    }
}

impl<E> CatalogVector<WrappedEnv<E>>
where
    E: Env<InfoType = Info> + HostInstanceSpec + Send + 'static,
    E::TensorLike: Send,
    E::ActionTensorLike: Send,
    E::RewardType: Send,
    E::ActionSpace: Send,
    E::ObservationSpace: Send,
{
    pub(in crate::catalog) fn new(
        env: SyncVectorEnv<WrappedEnv<E>>,
        mode: VectorizationMode,
        template: EnvSpec,
    ) -> Result<Self> {
        if mode == VectorizationMode::Sync {
            return Ok(Self::Sync(env));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let spec = match env.envs()[0].inner().host_instance_spec(template) {
                Ok(spec) => spec,
                Err(primary) => {
                    let mut env = env;
                    return Err(match env.close() {
                        Ok(()) => primary,
                        Err(cleanup) => GymnasiumError::PrimaryAndCleanupError {
                            primary: Box::new(primary),
                            cleanup: Box::new(cleanup),
                        },
                    });
                }
            };
            let fps = env.envs()[0].render_fps();
            let mode = env.auto_reset_mode();
            Ok(Self::Async {
                env: Box::new(AsyncVectorEnv::from_envs(env.into_envs(), mode)?),
                spec,
                fps,
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            let primary = GymnasiumError::UnsupportedEnvironmentCapability {
                environment_id: template.id().to_string(),
                capability: "asynchronous vectors on wasm32",
            };
            let mut env = env;
            match env.close() {
                Ok(()) => Err(primary),
                Err(cleanup) => Err(GymnasiumError::PrimaryAndCleanupError {
                    primary: Box::new(primary),
                    cleanup: Box::new(cleanup),
                }),
            }
        }
    }
    pub(in crate::catalog) fn instance_spec(&self, spec: EnvSpec) -> Result<EnvSpec> {
        match self {
            Self::Sync(env) => env.envs()[0].inner().host_instance_spec(spec),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { spec, .. } => Ok(spec.clone()),
        }
    }
}

fn sync_only() -> GymnasiumError {
    GymnasiumError::InvalidConfigError(
        "split-phase calls require vectorization_mode=async".to_string(),
    )
}

impl<E> CatalogVector<E>
where
    E: Env<InfoType = Info> + Send + 'static,
    E::TensorLike: Send,
    E::ActionTensorLike: Send,
    E::RewardType: Send,
{
    pub(in crate::catalog) fn render_fps(&self) -> Option<u32> {
        match self {
            Self::Sync(env) => env.envs()[0].render_fps(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { fps, .. } => *fps,
        }
    }
    pub(in crate::catalog) fn step_async(&mut self, actions: E::ActionTensorLike) -> Result<()> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.step_async(actions),
            Self::Sync(_) => {
                let _ = actions;
                Err(sync_only())
            }
        }
    }
    pub(in crate::catalog) fn step_wait(
        &mut self,
        timeout: Option<Duration>,
    ) -> Result<VectorStepReturn<Self>> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env
                .step_wait(timeout)
                .map(super::convert::vector_step_return),
            Self::Sync(_) => {
                let _ = timeout;
                Err(sync_only())
            }
        }
    }
    pub(in crate::catalog) fn reset_async(&mut self, options: VectorResetOptions) -> Result<()> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.reset_async(options),
            Self::Sync(_) => {
                let _ = options;
                Err(sync_only())
            }
        }
    }
    pub(in crate::catalog) fn reset_wait(
        &mut self,
        timeout: Option<Duration>,
    ) -> Result<VectorResetReturn<Self>> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env
                .reset_wait(timeout)
                .map(super::convert::vector_reset_return),
            Self::Sync(_) => {
                let _ = timeout;
                Err(sync_only())
            }
        }
    }
}

impl<E> CatalogVector<E>
where
    E: Env<InfoType = Info> + ParameterizedEnv + Send + 'static,
    E::TensorLike: Send,
    E::ActionTensorLike: Send,
    E::RewardType: Send,
    E::Params: Send,
{
    pub(in crate::catalog) fn worker_params_map(
        &self,
        index: usize,
    ) -> Result<BTreeMap<String, InfoValue>> {
        match self {
            Self::Sync(env) => Ok(env.worker_params(index)?.to_map()),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.worker_params_map(index),
        }
    }
    pub(in crate::catalog) fn set_worker_params_map(
        &mut self,
        index: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> Result<()> {
        match self {
            Self::Sync(env) => env.set_worker_params_map(index, map),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.set_worker_params_map(index, map),
        }
    }
    pub(in crate::catalog) fn set_all_params_map(
        &mut self,
        map: &BTreeMap<String, InfoValue>,
    ) -> Result<()> {
        match self {
            Self::Sync(env) => env.set_all_params_map(map),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.set_all_params_map(map),
        }
    }
}

impl<E> VectorEnv for CatalogVector<E>
where
    E: Env<InfoType = Info> + Send + 'static,
    E::TensorLike: Send,
    E::ActionTensorLike: Send,
    E::RewardType: Send,
{
    type DType = E::DType;
    type TensorLike = E::TensorLike;
    type BatchedTensorLike = E::TensorLike;
    type ActionDType = E::ActionDType;
    type ActionTensorLike = E::ActionTensorLike;
    type BatchedActionTensorLike = E::ActionTensorLike;
    type ActionSpace = E::ActionSpace;
    type ObservationSpace = E::ObservationSpace;
    type BatchedActionSpace = BatchSpace<E::ActionSpace>;
    type BatchedObservationSpace = BatchSpace<E::ObservationSpace>;
    type RewardType = E::RewardType;
    fn num_envs(&self) -> usize {
        match self {
            Self::Sync(env) => env.num_envs(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.num_envs(),
        }
    }
    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        match self {
            Self::Sync(env) => env.auto_reset_mode(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.auto_reset_mode(),
        }
    }
    fn action_space(&self) -> &Self::ActionSpace {
        match self {
            Self::Sync(env) => env.action_space(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.action_space(),
        }
    }
    fn observation_space(&self) -> &Self::ObservationSpace {
        match self {
            Self::Sync(env) => env.observation_space(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.observation_space(),
        }
    }
    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        match self {
            Self::Sync(env) => env.batched_action_space(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.batched_action_space(),
        }
    }
    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        match self {
            Self::Sync(env) => env.batched_observation_space(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.batched_observation_space(),
        }
    }
    fn reset(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<Self>> {
        match self {
            Self::Sync(env) => env.reset(options).map(super::convert::vector_reset_return),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.reset(options).map(super::convert::vector_reset_return),
        }
    }
    fn step(&mut self, actions: Self::BatchedActionTensorLike) -> Result<VectorStepReturn<Self>> {
        match self {
            Self::Sync(env) => env.step(actions).map(super::convert::vector_step_return),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.step(actions).map(super::convert::vector_step_return),
        }
    }
    fn render(&mut self) -> Result<Vec<RenderOutput>> {
        match self {
            Self::Sync(env) => env.render(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.render(),
        }
    }
    fn close(&mut self) -> Result<()> {
        match self {
            Self::Sync(env) => env.close(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.close(),
        }
    }
}

#[cfg(feature = "rapier")]
impl<E> CatalogVector<WrappedEnv<E>>
where
    E: Env<InfoType = Info> + Send + 'static,
    E::TensorLike: Send,
    E::ActionTensorLike: Send,
    E::RewardType: Send,
    E::ActionSpace: Send,
    E::ObservationSpace: Send,
{
    pub(in crate::catalog) fn step_threaded(
        &mut self,
        actions: E::ActionTensorLike,
        threads: NonZeroUsize,
    ) -> Result<VectorStepReturn<Self>> {
        match self {
            Self::Sync(env) => env
                .step_threaded(actions, threads)
                .map(super::convert::vector_step_return),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Async { env, .. } => env.step(actions).map(super::convert::vector_step_return),
        }
    }
}
