//! Typed catalog over all Rust-native classic-control environments.
//!
//! Discovery spans discrete and continuous action families. Construction stays
//! statically typed through [`NativeEnvCatalog::make_discrete`] and
//! [`NativeEnvCatalog::make_continuous`] (plus their vector counterparts).
//! The older [`NativeEnvCatalog::make`] and [`NativeEnvCatalog::make_vector`]
//! names remain discrete compatibility shims.
//!
//! # Private seam map
//!
//! The catalog's cross-cutting concerns each have ONE private owner:
//!
//! - `adapters` — the single `REGISTRATIONS` table: spec registration, action
//!   family, and the per-environment scalar/vector factories.
//! - `descriptors` — typed discovery over that table ([`NativeActionKind`],
//!   [`NativeEnvDescriptor`], ID/alias/namespace queries) plus the
//!   registration-closure rule checked at [`NativeEnvCatalog::new`].
//! - `construction` — the construction configs
//!   ([`NativeEnvConfig`]/[`NativeVectorEnvConfig`]), seed derivation, and the
//!   family-typed `make_*` paths with their vector-size and declared
//!   render-mode preflight.
//!
//! This module keeps the catalog handle itself, the capability-gated
//! preview/rollout entry points, and the type-erased `AnyNative*` adapters
//! those constructions return.

#[cfg(feature = "dataset")]
pub use crate::rollout::{
    NativeRecordedRollout, NativeRecordedStep, NativeRecordedVectorRollout,
    NativeRecordedVectorStep, NativeRolloutConfig, NativeRolloutRecorder,
    NativeVectorRolloutConfig,
};
mod adapters;
mod construction;
mod descriptors;

pub use adapters::NativeEnvKind;
pub use construction::{NativeEnvConfig, NativeVectorEnvConfig};
pub use descriptors::{NativeActionKind, NativeEnvDescriptor};

use adapters::{
    AnyNativeContinuousEnvInner, AnyNativeContinuousVectorEnvInner, AnyNativeEnvInner,
    AnyNativeVectorEnvInner,
};
use gymnasium_core::{
    space::{BoxSpace, DiscreteSpace},
    Env, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderOutput, ResetOptions,
    ResetReturn, StepReturn, VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorResetReturn,
    VectorStepReturn,
};

use crate::classic_control::{ContinuousAction, DiscreteAction, Observation};
use crate::preview::{NativeTextPreview, NativeTextPreviewConfig};

/// Catalog of Rust-native environments and their construction adapters.
#[derive(Clone)]
pub struct NativeEnvCatalog {
    registry: Registry,
}

impl NativeEnvCatalog {
    pub fn new() -> GymnasiumResult<Self> {
        let mut registry = Registry::new();
        adapters::register_catalog_envs(&mut registry)?;
        descriptors::validate_registration_closure(&registry)?;
        tracing::debug!(
            environment_count = registry.ids().len(),
            alias_count = registry.aliases().len(),
            "initialized native environment catalog"
        );
        Ok(Self { registry })
    }

    #[must_use]
    pub const fn registry(&self) -> &Registry {
        &self.registry
    }

    fn validate_discrete_preview(&self, id_or_alias: &str) -> GymnasiumResult<()> {
        let descriptor = self.descriptor(id_or_alias)?;
        if descriptor.action_kind() == NativeActionKind::Discrete {
            Ok(())
        } else {
            Err(unsupported_capability(
                descriptor.id(),
                "discrete-action text preview",
            ))
        }
    }

    pub fn text_frames(
        &self,
        id_or_alias: &str,
        count: usize,
        seed: u64,
    ) -> GymnasiumResult<Vec<String>> {
        self.validate_discrete_preview(id_or_alias)?;
        NativeTextPreview::render(
            self,
            NativeTextPreviewConfig::new(id_or_alias)
                .with_count(count)
                .with_seed(seed),
        )
        .map(NativeTextPreview::into_text_frames)
    }

    #[cfg(feature = "dataset")]
    pub fn record_rollout(
        &self,
        cfg: NativeRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedRollout> {
        let descriptor = self.descriptor(cfg.env_id())?;
        if descriptor.action_kind() != NativeActionKind::Discrete {
            return Err(unsupported_capability(
                descriptor.id(),
                "discrete-action trajectory recording",
            ));
        }
        NativeRolloutRecorder::new(self).record_rollout(cfg)
    }

    #[cfg(feature = "dataset")]
    pub fn record_vector_rollout(
        &self,
        cfg: NativeVectorRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedVectorRollout> {
        let descriptor = self.descriptor(cfg.env_id())?;
        if descriptor.action_kind() != NativeActionKind::Discrete {
            return Err(unsupported_capability(
                descriptor.id(),
                "discrete-action vector trajectory recording",
            ));
        }
        NativeRolloutRecorder::new(self).record_vector_rollout(cfg)
    }
}

fn unsupported_capability(environment_id: &str, capability: &'static str) -> GymnasiumError {
    GymnasiumError::UnsupportedEnvironmentCapability {
        environment_id: environment_id.to_string(),
        capability,
    }
}

/// Type-erased scalar Rust-native environment.
pub struct AnyNativeEnv {
    spec: EnvSpec,
    kind: NativeEnvKind,
    inner: AnyNativeEnvInner,
}

impl AnyNativeEnv {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    #[must_use]
    pub const fn kind(&self) -> NativeEnvKind {
        self.kind
    }

    pub fn discrete_action(&self, action: usize) -> GymnasiumResult<DiscreteAction> {
        // Every discrete native env encodes actions identically, so there is no
        // per-env variance to dispatch on.
        crate::classic_control::discrete_action(action)
    }

    /// Render one frame and convert it to text.
    ///
    /// Non-text render output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    pub fn render_text(&mut self) -> GymnasiumResult<String> {
        let output = self.render()?;
        text_frame(self.spec.id(), output)
    }
}

impl Env for AnyNativeEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = NativeEnvConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        // `WrappedEnv` also has an inherent, wrapper-folding `action_space()` that shadows the
        // `Env` trait method and returns `Cow` instead of `&Self::ActionSpace`; qualify the call
        // to reach the trait method this impl's own signature needs.
        match &self.inner {
            AnyNativeEnvInner::CartPole(env) => Env::action_space(env),
            AnyNativeEnvInner::MountainCar(env) => Env::action_space(env),
            AnyNativeEnvInner::Acrobot(env) => Env::action_space(env),
        }
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        match &self.inner {
            AnyNativeEnvInner::CartPole(env) => Env::observation_space(env),
            AnyNativeEnvInner::MountainCar(env) => Env::observation_space(env),
            AnyNativeEnvInner::Acrobot(env) => Env::observation_space(env),
        }
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        NativeEnvCatalog::new()?.make(cfg)
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => Ok(step_return(env.step(action)?)),
            AnyNativeEnvInner::MountainCar(env) => Ok(step_return(env.step(action)?)),
            AnyNativeEnvInner::Acrobot(env) => Ok(step_return(env.step(action)?)),
        }
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => Ok(reset_return(env.reset()?)),
            AnyNativeEnvInner::MountainCar(env) => Ok(reset_return(env.reset()?)),
            AnyNativeEnvInner::Acrobot(env) => Ok(reset_return(env.reset()?)),
        }
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => Ok(reset_return(env.reset_with(options)?)),
            AnyNativeEnvInner::MountainCar(env) => Ok(reset_return(env.reset_with(options)?)),
            AnyNativeEnvInner::Acrobot(env) => Ok(reset_return(env.reset_with(options)?)),
        }
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => env.render(),
            AnyNativeEnvInner::MountainCar(env) => env.render(),
            AnyNativeEnvInner::Acrobot(env) => env.render(),
        }
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeEnvInner::CartPole(env) => env.close(),
            AnyNativeEnvInner::MountainCar(env) => env.close(),
            AnyNativeEnvInner::Acrobot(env) => env.close(),
        }
    }

    fn render_fps(&self) -> Option<u32> {
        match &self.inner {
            AnyNativeEnvInner::CartPole(env) => env.render_fps(),
            AnyNativeEnvInner::MountainCar(env) => env.render_fps(),
            AnyNativeEnvInner::Acrobot(env) => env.render_fps(),
        }
    }
}

/// Type-erased scalar Rust-native continuous-control environment.
pub struct AnyNativeContinuousEnv {
    spec: EnvSpec,
    inner: AnyNativeContinuousEnvInner,
}

impl AnyNativeContinuousEnv {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    pub fn continuous_action(&self, action: f32) -> GymnasiumResult<ContinuousAction> {
        crate::classic_control::continuous_action(action)
    }

    /// Render one frame and convert it to text.
    ///
    /// Non-text render output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    pub fn render_text(&mut self) -> GymnasiumResult<String> {
        let output = self.render()?;
        text_frame(self.spec.id(), output)
    }
}

impl Env for AnyNativeContinuousEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = NativeEnvConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        match &self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => Env::action_space(env),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => Env::action_space(env),
        }
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        match &self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => Env::observation_space(env),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => Env::observation_space(env),
        }
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        NativeEnvCatalog::new()?.make_continuous(cfg)
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => {
                Ok(continuous_step_return(env.step(action)?))
            }
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => {
                Ok(continuous_step_return(env.step(action)?))
            }
        }
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => Ok(continuous_reset_return(env.reset()?)),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => {
                Ok(continuous_reset_return(env.reset()?))
            }
        }
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => {
                Ok(continuous_reset_return(env.reset_with(options)?))
            }
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => {
                Ok(continuous_reset_return(env.reset_with(options)?))
            }
        }
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => env.render(),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => env.render(),
        }
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => env.close(),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => env.close(),
        }
    }

    fn render_fps(&self) -> Option<u32> {
        match &self.inner {
            AnyNativeContinuousEnvInner::Pendulum(env) => env.render_fps(),
            AnyNativeContinuousEnvInner::MountainCarContinuous(env) => env.render_fps(),
        }
    }
}

/// Type-erased sync vector over Rust-native environments.
pub struct AnyNativeVectorEnv {
    spec: EnvSpec,
    kind: NativeEnvKind,
    inner: AnyNativeVectorEnvInner,
}

impl AnyNativeVectorEnv {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    #[must_use]
    pub const fn kind(&self) -> NativeEnvKind {
        self.kind
    }

    /// Render one frame per worker and convert each to text.
    ///
    /// Any non-text worker output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    pub fn render_texts(&mut self) -> GymnasiumResult<Vec<String>> {
        let outputs = self.render()?;
        let environment_id = self.spec.id();
        outputs
            .into_iter()
            .map(|output| text_frame(environment_id, output))
            .collect()
    }

    /// Returns the natural render cadence reported by the wrapped workers.
    ///
    /// Catalog vectors contain homogeneous environments, so the first worker
    /// is authoritative. An empty vector has no native cadence.
    #[must_use]
    pub fn render_fps(&self) -> Option<u32> {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.envs().first().and_then(Env::render_fps),
            AnyNativeVectorEnvInner::MountainCar(env) => {
                env.envs().first().and_then(Env::render_fps)
            }
            AnyNativeVectorEnvInner::Acrobot(env) => env.envs().first().and_then(Env::render_fps),
        }
    }
}

/// Convert one typed render output into its text frame.
///
/// Non-text output is a capability error instead of a silent empty string:
/// typed values such as scenes are preserved on [`Env::render`] until a caller
/// explicitly asks for text, and a caller that asks for text from an
/// environment whose configured render mode produces none gets an exact
/// diagnostic. The failed conversion only discards the returned render value;
/// it never mutates environment state.
fn text_frame(environment_id: &str, output: RenderOutput) -> GymnasiumResult<String> {
    match output {
        RenderOutput::Text(text) => Ok(text),
        other => Err(unsupported_capability(
            environment_id,
            text_conversion_capability(&other),
        )),
    }
}

/// Exact per-kind capability description for a failed text conversion. Each
/// message names the produced render output, the fix, and that no environment
/// state was mutated.
const fn text_conversion_capability(output: &RenderOutput) -> &'static str {
    match output {
        RenderOutput::None => {
            "text conversion of its 'none' render output; construct it with a text-producing \
             render mode ('ansi' or 'human'). The render output was discarded and no environment \
             state was mutated"
        }
        RenderOutput::RgbArray { .. } => {
            "text conversion of its 'rgb_array' render output; construct it with a text-producing \
             render mode ('ansi' or 'human'). The render output was discarded and no environment \
             state was mutated"
        }
        RenderOutput::Scene(_) => {
            "text conversion of its typed 'scene' render output; read the scene through render() \
             or construct it with a text-producing render mode ('ansi' or 'human'). The render \
             output was discarded and no environment state was mutated"
        }
        RenderOutput::Opaque(_) => {
            "text conversion of its opaque provider render output; construct it with a \
             text-producing render mode ('ansi' or 'human'). The render output was discarded and \
             no environment state was mutated"
        }
        _ => {
            "text conversion of its non-text render output; construct it with a text-producing \
             render mode ('ansi' or 'human'). The render output was discarded and no environment \
             state was mutated"
        }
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
    type BatchedActionSpace = gymnasium_core::BatchSpace<DiscreteSpace>;
    type BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.num_envs(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.num_envs(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.num_envs(),
        }
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.auto_reset_mode(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.auto_reset_mode(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.auto_reset_mode(),
        }
    }

    fn action_space(&self) -> &Self::ActionSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.action_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.action_space(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.action_space(),
        }
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.observation_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.observation_space(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.observation_space(),
        }
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.batched_action_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.batched_action_space(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.batched_action_space(),
        }
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        match &self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.batched_observation_space(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.batched_observation_space(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.batched_observation_space(),
        }
    }

    fn reset(&mut self, options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => Ok(vector_reset_return(env.reset(options)?)),
            AnyNativeVectorEnvInner::MountainCar(env) => {
                Ok(vector_reset_return(env.reset(options)?))
            }
            AnyNativeVectorEnvInner::Acrobot(env) => Ok(vector_reset_return(env.reset(options)?)),
        }
    }

    fn step(
        &mut self,
        actions: Self::BatchedActionTensorLike,
    ) -> GymnasiumResult<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => {
                let step = env.step(actions)?;
                Ok(vector_step_return(step))
            }
            AnyNativeVectorEnvInner::MountainCar(env) => {
                let step = env.step(actions)?;
                Ok(vector_step_return(step))
            }
            AnyNativeVectorEnvInner::Acrobot(env) => {
                let step = env.step(actions)?;
                Ok(vector_step_return(step))
            }
        }
    }

    fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.render(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.render(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.render(),
        }
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeVectorEnvInner::CartPole(env) => env.close(),
            AnyNativeVectorEnvInner::MountainCar(env) => env.close(),
            AnyNativeVectorEnvInner::Acrobot(env) => env.close(),
        }
    }
}

/// Type-erased sync vector over Rust-native continuous-control environments.
pub struct AnyNativeContinuousVectorEnv {
    spec: EnvSpec,
    inner: AnyNativeContinuousVectorEnvInner,
}

impl AnyNativeContinuousVectorEnv {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        self.spec.id()
    }

    /// Render one frame per worker and convert each to text.
    ///
    /// Any non-text worker output (none/scene/RGB/opaque) is an
    /// `UnsupportedEnvironmentCapability` error naming the produced kind; the
    /// error states that no environment state was mutated.
    pub fn render_texts(&mut self) -> GymnasiumResult<Vec<String>> {
        let outputs = self.render()?;
        let environment_id = self.spec.id();
        outputs
            .into_iter()
            .map(|output| text_frame(environment_id, output))
            .collect()
    }

    #[must_use]
    pub fn render_fps(&self) -> Option<u32> {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => {
                env.envs().first().and_then(Env::render_fps)
            }
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                env.envs().first().and_then(Env::render_fps)
            }
        }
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
    type BatchedActionSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>;
    type BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.num_envs(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => env.num_envs(),
        }
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.auto_reset_mode(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => env.auto_reset_mode(),
        }
    }

    fn action_space(&self) -> &Self::ActionSpace {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.action_space(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => env.action_space(),
        }
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.observation_space(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                env.observation_space()
            }
        }
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.batched_action_space(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                env.batched_action_space()
            }
        }
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        match &self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.batched_observation_space(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                env.batched_observation_space()
            }
        }
    }

    fn reset(&mut self, options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => {
                Ok(continuous_vector_reset_return(env.reset(options)?))
            }
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                Ok(continuous_vector_reset_return(env.reset(options)?))
            }
        }
    }

    fn step(
        &mut self,
        actions: Self::BatchedActionTensorLike,
    ) -> GymnasiumResult<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        match &mut self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => {
                Ok(continuous_vector_step_return(env.step(actions)?))
            }
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => {
                Ok(continuous_vector_step_return(env.step(actions)?))
            }
        }
    }

    fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        match &mut self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.render(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => env.render(),
        }
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        match &mut self.inner {
            AnyNativeContinuousVectorEnvInner::Pendulum(env) => env.close(),
            AnyNativeContinuousVectorEnvInner::MountainCarContinuous(env) => env.close(),
        }
    }
}

fn step_return<E>(step: StepReturn<E>) -> StepReturn<AnyNativeEnv>
where
    E: Env<TensorLike = Observation, RewardType = f32, InfoType = Info>,
{
    StepReturn {
        observation: step.observation,
        reward: step.reward,
        terminated: step.terminated,
        truncated: step.truncated,
        info: step.info,
    }
}

fn reset_return<E>(reset: ResetReturn<E>) -> ResetReturn<AnyNativeEnv>
where
    E: Env<TensorLike = Observation, InfoType = Info>,
{
    ResetReturn {
        observation: reset.observation,
        info: reset.info,
    }
}

fn vector_reset_return<V>(reset: VectorResetReturn<V>) -> VectorResetReturn<AnyNativeVectorEnv>
where
    V: VectorEnv<
        DType = f32,
        TensorLike = Observation,
        BatchedTensorLike = Observation,
        ActionDType = usize,
        ActionTensorLike = DiscreteAction,
        BatchedActionTensorLike = DiscreteAction,
        ActionSpace = DiscreteSpace,
        ObservationSpace = BoxSpace<f32>,
        BatchedActionSpace = gymnasium_core::BatchSpace<DiscreteSpace>,
        BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
        RewardType = f32,
    >,
{
    VectorResetReturn {
        observations: reset.observations,
        infos: reset.infos,
        reset_mask: reset.reset_mask,
    }
}

fn vector_step_return<V>(step: VectorStepReturn<V>) -> VectorStepReturn<AnyNativeVectorEnv>
where
    V: VectorEnv<
        DType = f32,
        TensorLike = Observation,
        BatchedTensorLike = Observation,
        ActionDType = usize,
        ActionTensorLike = DiscreteAction,
        BatchedActionTensorLike = DiscreteAction,
        ActionSpace = DiscreteSpace,
        ObservationSpace = BoxSpace<f32>,
        BatchedActionSpace = gymnasium_core::BatchSpace<DiscreteSpace>,
        BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
        RewardType = f32,
    >,
{
    VectorStepReturn {
        observations: step.observations,
        rewards: step.rewards,
        terminations: step.terminations,
        truncations: step.truncations,
        infos: step.infos,
        auto_reset_mask: step.auto_reset_mask,
        final_observation_mask: step.final_observation_mask,
        final_observations: step.final_observations,
        final_infos: step.final_infos,
    }
}

fn continuous_step_return<E>(step: StepReturn<E>) -> StepReturn<AnyNativeContinuousEnv>
where
    E: Env<TensorLike = Observation, RewardType = f32, InfoType = Info>,
{
    StepReturn {
        observation: step.observation,
        reward: step.reward,
        terminated: step.terminated,
        truncated: step.truncated,
        info: step.info,
    }
}

fn continuous_reset_return<E>(reset: ResetReturn<E>) -> ResetReturn<AnyNativeContinuousEnv>
where
    E: Env<TensorLike = Observation, InfoType = Info>,
{
    ResetReturn {
        observation: reset.observation,
        info: reset.info,
    }
}

fn continuous_vector_reset_return<V>(
    reset: VectorResetReturn<V>,
) -> VectorResetReturn<AnyNativeContinuousVectorEnv>
where
    V: VectorEnv<
        DType = f32,
        TensorLike = Observation,
        BatchedTensorLike = Observation,
        ActionDType = f32,
        ActionTensorLike = ContinuousAction,
        BatchedActionTensorLike = ContinuousAction,
        ActionSpace = BoxSpace<f32>,
        ObservationSpace = BoxSpace<f32>,
        BatchedActionSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
        BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
        RewardType = f32,
    >,
{
    VectorResetReturn {
        observations: reset.observations,
        infos: reset.infos,
        reset_mask: reset.reset_mask,
    }
}

fn continuous_vector_step_return<V>(
    step: VectorStepReturn<V>,
) -> VectorStepReturn<AnyNativeContinuousVectorEnv>
where
    V: VectorEnv<
        DType = f32,
        TensorLike = Observation,
        BatchedTensorLike = Observation,
        ActionDType = f32,
        ActionTensorLike = ContinuousAction,
        BatchedActionTensorLike = ContinuousAction,
        ActionSpace = BoxSpace<f32>,
        ObservationSpace = BoxSpace<f32>,
        BatchedActionSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
        BatchedObservationSpace = gymnasium_core::BatchSpace<BoxSpace<f32>>,
        RewardType = f32,
    >,
{
    VectorStepReturn {
        observations: step.observations,
        rewards: step.rewards,
        terminations: step.terminations,
        truncations: step.truncations,
        infos: step.infos,
        auto_reset_mask: step.auto_reset_mask,
        final_observation_mask: step.final_observation_mask,
        final_observations: step.final_observations,
        final_infos: step.final_infos,
    }
}
