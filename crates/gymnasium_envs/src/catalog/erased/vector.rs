//! The two sync-vector erased families and their `VectorEnv` dispatch.

use std::collections::BTreeMap;
use std::time::Duration;

use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    BatchSpace, EnvSpec, GymnasiumResult, InfoValue, ParamSchema, RenderOutput,
    VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorResetReturn, VectorStepReturn,
};

use super::{AnyNativeContinuousVectorEnvInner, AnyNativeVectorEnvInner, RowVectorStep};
use crate::catalog::NativeEnvKind;
use crate::classic_control::{ContinuousAction, DiscreteAction, Observation};

impl AnyNativeVectorEnvInner {
    /// Catalog vectors are homogeneous, so the first worker derives the instance spec.
    fn instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        dispatch_discrete!(AnyNativeVectorEnvInner, self, envs => {
            envs.instance_spec(spec)
        })
    }
}

impl AnyNativeContinuousVectorEnvInner {
    /// Catalog vectors are homogeneous, so the first worker derives the instance spec.
    fn instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, self, envs => {
            envs.instance_spec(spec)
        })
    }
}

/// Type-erased sync vector over Rust-native environments.
#[derive(Debug)]
pub struct AnyNativeVectorEnv {
    spec: EnvSpec,
    inner: AnyNativeVectorEnvInner,
}

impl AnyNativeVectorEnv {
    pub(in crate::catalog) fn from_parts(
        template: EnvSpec,
        inner: AnyNativeVectorEnvInner,
    ) -> GymnasiumResult<Self> {
        let spec = inner.instance_spec(template)?;
        Ok(Self { spec, inner })
    }

    /// The catalog spec instantiated for this vector environment.
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    /// Canonical catalog identifier, independent of any alias used to construct it.
    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    /// Discrete action family reported by the wrapped catalog row.
    #[must_use]
    pub const fn kind(&self) -> NativeEnvKind {
        self.inner.kind()
    }

    /// The parameter schema every lane of this vector environment publishes.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        dispatch_discrete!(AnyNativeVectorEnvInner, &self.inner, env => {
            super::access::worker_params_schema_of(env)
        })
    }

    /// One lane's parameters, by canonical name.
    ///
    /// # Errors
    ///
    /// Returns [`gymnasium_core::GymnasiumError::ValueError`] if `worker_index` is not below the worker count.
    pub fn worker_params_map(
        &self,
        worker_index: usize,
    ) -> GymnasiumResult<BTreeMap<String, InfoValue>> {
        dispatch_discrete!(AnyNativeVectorEnvInner, &self.inner, env => {
            env.worker_params_map(worker_index)
        })
    }

    /// Retarget one lane, leaving every other lane's level untouched.
    ///
    /// Population-based or level-replay loops can use this method when lanes hold different
    /// levels at the same time, and a write to one is not a write to the batch.
    ///
    /// # Errors
    ///
    /// Returns the [`gymnasium_core::GymnasiumError::VectorOperationError`] of
    /// [`SyncVectorEnv::set_worker_params_map`](gymnasium_core::SyncVectorEnv::set_worker_params_map).
    /// It refuses, leaving every lane unchanged, a vector that is closing, closed, or poisoned, a
    /// `worker_index` that is not below the worker count, and a `map` with an unknown name, a
    /// `Static` field, or an invalid value. A provider failure while installing the lane's
    /// parameters poisons the vector.
    pub fn set_worker_params_map(
        &mut self,
        worker_index: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> GymnasiumResult<()> {
        dispatch_discrete!(AnyNativeVectorEnvInner, &mut self.inner, env => {
            env.set_worker_params_map(worker_index, map)
        })
    }

    /// Give every lane the same parameters.
    ///
    /// The whole batch is validated before any lane is written, so a rejected level leaves every
    /// lane exactly as it was.
    ///
    /// # Errors
    ///
    /// Returns the [`gymnasium_core::GymnasiumError::VectorOperationError`] of
    /// [`SyncVectorEnv::set_all_params_map`](gymnasium_core::SyncVectorEnv::set_all_params_map). It
    /// refuses, leaving every lane unchanged, a vector that is closing, closed, or poisoned, and a
    /// `map` that any lane rejects (an unknown name, a `Static` field, or an invalid value). A
    /// provider failure while installing the validated parameters poisons the vector and names the
    /// committed lanes.
    pub fn set_all_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        dispatch_discrete!(AnyNativeVectorEnvInner, &mut self.inner, env => {
            env.set_all_params_map(map)
        })
    }

    /// Render one frame per worker and convert each to text.
    ///
    /// Any non-text worker output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`VectorEnv::render`], and returns
    /// [`gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability`] if any worker's render output is
    /// not text.
    pub fn render_texts(&mut self) -> GymnasiumResult<Vec<String>> {
        let outputs = self.render()?;
        let environment_id = self.spec.id();
        outputs
            .into_iter()
            .map(|output| super::text_frame::text_frame(environment_id, output))
            .collect()
    }

    /// Returns the natural render cadence reported by the wrapped workers.
    ///
    /// Catalog vectors contain homogeneous environments, so the first worker
    /// is authoritative. An empty vector has no native cadence.
    #[must_use]
    pub fn render_fps(&self) -> Option<u32> {
        dispatch_discrete!(AnyNativeVectorEnvInner, &self.inner, env => {
            env.render_fps()
        })
    }
}

impl VectorEnv for AnyNativeVectorEnv {
    type DType = f32;
    type TensorLike = Observation;
    type BatchedTensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type BatchedActionTensorLike = DiscreteAction;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type BatchedActionSpace = BatchSpace<DiscreteSpace>;
    type BatchedObservationSpace = BatchSpace<BoxSpace<f32>>;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        dispatch_discrete!(AnyNativeVectorEnvInner, &self.inner, env => env.num_envs())
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        dispatch_discrete!(AnyNativeVectorEnvInner, &self.inner, env => env.auto_reset_mode())
    }

    fn action_space(&self) -> &Self::ActionSpace {
        dispatch_discrete!(AnyNativeVectorEnvInner, &self.inner, env => env.action_space())
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        dispatch_discrete!(AnyNativeVectorEnvInner, &self.inner, env => env.observation_space())
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        dispatch_discrete!(AnyNativeVectorEnvInner, &self.inner, env => {
            env.batched_action_space()
        })
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        dispatch_discrete!(AnyNativeVectorEnvInner, &self.inner, env => {
            env.batched_observation_space()
        })
    }

    fn reset(&mut self, options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        dispatch_discrete!(AnyNativeVectorEnvInner, &mut self.inner, env => {
            Ok(super::convert::vector_reset_return(env.reset(options)?))
        })
    }

    fn step(
        &mut self,
        actions: Self::BatchedActionTensorLike,
    ) -> GymnasiumResult<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        dispatch_discrete!(AnyNativeVectorEnvInner, &mut self.inner, env => {
            Ok(super::convert::vector_step_return(env.step_row(actions)?))
        })
    }

    fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        dispatch_discrete!(AnyNativeVectorEnvInner, &mut self.inner, env => env.render())
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        dispatch_discrete!(AnyNativeVectorEnvInner, &mut self.inner, env => env.close())
    }
}

/// Type-erased sync vector over Rust-native continuous-control environments.
#[derive(Debug)]
pub struct AnyNativeContinuousVectorEnv {
    spec: EnvSpec,
    inner: AnyNativeContinuousVectorEnvInner,
}

impl AnyNativeContinuousVectorEnv {
    pub(in crate::catalog) fn from_parts(
        template: EnvSpec,
        inner: AnyNativeContinuousVectorEnvInner,
    ) -> GymnasiumResult<Self> {
        let spec = inner.instance_spec(template)?;
        Ok(Self { spec, inner })
    }

    /// The catalog spec instantiated for this vector environment.
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    /// Canonical catalog identifier, independent of any alias used to construct it.
    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    /// The parameter schema every lane of this vector environment publishes.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &self.inner, env => {
            super::access::worker_params_schema_of(env)
        })
    }

    /// One lane's parameters, by canonical name.
    ///
    /// # Errors
    ///
    /// Returns [`gymnasium_core::GymnasiumError::ValueError`] if `worker_index` is not below the worker count.
    pub fn worker_params_map(
        &self,
        worker_index: usize,
    ) -> GymnasiumResult<BTreeMap<String, InfoValue>> {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &self.inner, env => {
            env.worker_params_map(worker_index)
        })
    }

    /// Retarget one lane, leaving every other lane's level untouched.
    ///
    /// Population-based or level-replay loops can use this method when lanes hold different
    /// levels at the same time, and a write to one is not a write to the batch.
    ///
    /// # Errors
    ///
    /// Returns the [`gymnasium_core::GymnasiumError::VectorOperationError`] of
    /// [`SyncVectorEnv::set_worker_params_map`](gymnasium_core::SyncVectorEnv::set_worker_params_map).
    /// It refuses, leaving every lane unchanged, a vector that is closing, closed, or poisoned, a
    /// `worker_index` that is not below the worker count, and a `map` with an unknown name, a
    /// `Static` field, or an invalid value. A provider failure while installing the lane's
    /// parameters poisons the vector.
    pub fn set_worker_params_map(
        &mut self,
        worker_index: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> GymnasiumResult<()> {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &mut self.inner, env => {
            env.set_worker_params_map(worker_index, map)
        })
    }

    /// Give every lane the same parameters.
    ///
    /// The whole batch is validated before any lane is written, so a rejected level leaves every
    /// lane exactly as it was.
    ///
    /// # Errors
    ///
    /// Returns the [`gymnasium_core::GymnasiumError::VectorOperationError`] of
    /// [`SyncVectorEnv::set_all_params_map`](gymnasium_core::SyncVectorEnv::set_all_params_map). It
    /// refuses, leaving every lane unchanged, a vector that is closing, closed, or poisoned, and a
    /// `map` that any lane rejects (an unknown name, a `Static` field, or an invalid value). A
    /// provider failure while installing the validated parameters poisons the vector and names the
    /// committed lanes.
    pub fn set_all_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &mut self.inner, env => {
            env.set_all_params_map(map)
        })
    }

    /// Render one frame per worker and convert each to text.
    ///
    /// Any non-text worker output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`VectorEnv::render`], and returns
    /// [`gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability`] if any worker's render output is
    /// not text.
    pub fn render_texts(&mut self) -> GymnasiumResult<Vec<String>> {
        let outputs = self.render()?;
        let environment_id = self.spec.id();
        outputs
            .into_iter()
            .map(|output| super::text_frame::text_frame(environment_id, output))
            .collect()
    }

    /// Returns the natural render cadence reported by the wrapped workers.
    ///
    /// Catalog vectors contain homogeneous environments, so the first worker
    /// is authoritative. An empty vector has no native cadence.
    #[must_use]
    pub fn render_fps(&self) -> Option<u32> {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &self.inner, env => {
            env.render_fps()
        })
    }
}

impl VectorEnv for AnyNativeContinuousVectorEnv {
    type DType = f32;
    type TensorLike = Observation;
    type BatchedTensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type BatchedActionTensorLike = ContinuousAction;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type BatchedActionSpace = BatchSpace<BoxSpace<f32>>;
    type BatchedObservationSpace = BatchSpace<BoxSpace<f32>>;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &self.inner, env => env.num_envs())
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &self.inner, env => {
            env.auto_reset_mode()
        })
    }

    fn action_space(&self) -> &Self::ActionSpace {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &self.inner, env => {
            env.action_space()
        })
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &self.inner, env => {
            env.observation_space()
        })
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &self.inner, env => {
            env.batched_action_space()
        })
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &self.inner, env => {
            env.batched_observation_space()
        })
    }

    fn reset(&mut self, options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &mut self.inner, env => {
            Ok(super::convert::vector_reset_return(env.reset(options)?))
        })
    }

    fn step(
        &mut self,
        actions: Self::BatchedActionTensorLike,
    ) -> GymnasiumResult<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &mut self.inner, env => {
            Ok(super::convert::vector_step_return(env.step_row(actions)?))
        })
    }

    fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &mut self.inner, env => {
            env.render()
        })
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &mut self.inner, env => env.close())
    }
}

impl AnyNativeVectorEnv {
    /// Split-phase step async; requires asynchronous construction.
    ///
    /// # Errors
    /// Propagates pending, timeout, lifecycle and provider errors; refuses sync mode.
    pub fn step_async(
        &mut self,
        actions: <Self as VectorEnv>::BatchedActionTensorLike,
    ) -> GymnasiumResult<()> {
        dispatch_discrete!(AnyNativeVectorEnvInner, &mut self.inner, env => env.step_async(actions))
    }
    /// Split-phase step wait; requires asynchronous construction.
    ///
    /// # Errors
    /// Propagates pending, timeout, lifecycle and provider errors; refuses sync mode.
    pub fn step_wait(
        &mut self,
        timeout: Option<Duration>,
    ) -> GymnasiumResult<VectorStepReturn<Self>> {
        dispatch_discrete!(AnyNativeVectorEnvInner, &mut self.inner, env => env.step_wait(timeout).map(super::convert::vector_step_return))
    }
    /// Split-phase reset async; requires asynchronous construction.
    ///
    /// # Errors
    /// Propagates pending, timeout, lifecycle and provider errors; refuses sync mode.
    pub fn reset_async(&mut self, options: VectorResetOptions) -> GymnasiumResult<()> {
        dispatch_discrete!(AnyNativeVectorEnvInner, &mut self.inner, env => env.reset_async(options))
    }
    /// Split-phase reset wait; requires asynchronous construction.
    ///
    /// # Errors
    /// Propagates pending, timeout, lifecycle and provider errors; refuses sync mode.
    pub fn reset_wait(
        &mut self,
        timeout: Option<Duration>,
    ) -> GymnasiumResult<VectorResetReturn<Self>> {
        dispatch_discrete!(AnyNativeVectorEnvInner, &mut self.inner, env => env.reset_wait(timeout).map(super::convert::vector_reset_return))
    }
}

impl AnyNativeContinuousVectorEnv {
    /// Split-phase step async; requires asynchronous construction.
    ///
    /// # Errors
    /// Propagates pending, timeout, lifecycle and provider errors; refuses sync mode.
    pub fn step_async(
        &mut self,
        actions: <Self as VectorEnv>::BatchedActionTensorLike,
    ) -> GymnasiumResult<()> {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &mut self.inner, env => env.step_async(actions))
    }
    /// Split-phase step wait; requires asynchronous construction.
    ///
    /// # Errors
    /// Propagates pending, timeout, lifecycle and provider errors; refuses sync mode.
    pub fn step_wait(
        &mut self,
        timeout: Option<Duration>,
    ) -> GymnasiumResult<VectorStepReturn<Self>> {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &mut self.inner, env => env.step_wait(timeout).map(super::convert::vector_step_return))
    }
    /// Split-phase reset async; requires asynchronous construction.
    ///
    /// # Errors
    /// Propagates pending, timeout, lifecycle and provider errors; refuses sync mode.
    pub fn reset_async(&mut self, options: VectorResetOptions) -> GymnasiumResult<()> {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &mut self.inner, env => env.reset_async(options))
    }
    /// Split-phase reset wait; requires asynchronous construction.
    ///
    /// # Errors
    /// Propagates pending, timeout, lifecycle and provider errors; refuses sync mode.
    pub fn reset_wait(
        &mut self,
        timeout: Option<Duration>,
    ) -> GymnasiumResult<VectorResetReturn<Self>> {
        dispatch_continuous!(AnyNativeContinuousVectorEnvInner, &mut self.inner, env => env.reset_wait(timeout).map(super::convert::vector_reset_return))
    }
}
