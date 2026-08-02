//! Typed catalog over all Rust-native classic-control environments.
//!
//! Discovery spans discrete and continuous action families. Construction stays
//! statically typed through [`NativeEnvCatalog::make_discrete`] and
//! [`NativeEnvCatalog::make_continuous`] (plus their vector counterparts).
//! The older [`NativeEnvCatalog::make`] and [`NativeEnvCatalog::make_vector`]
//! names remain discrete compatibility shims.

#[cfg(feature = "dataset")]
pub use crate::rollout::{
    NativeRecordedRollout, NativeRecordedStep, NativeRecordedVectorRollout,
    NativeRecordedVectorStep, NativeRolloutConfig, NativeRolloutRecorder,
    NativeVectorRolloutConfig,
};
mod adapters;

pub use adapters::NativeEnvKind;
use adapters::{
    action_kind_for_id, adapter_for_id, continuous_adapter_for_id, AnyNativeContinuousEnvInner,
    AnyNativeContinuousVectorEnvInner, AnyNativeEnvInner, AnyNativeVectorEnvInner,
};
use gymnasium_core::{
    space::{BoxSpace, DiscreteSpace},
    Env, EnvConfig, EnvSpec, GymnasiumError, GymnasiumResult, Info, Registry, RenderMode,
    RenderOutput, ResetOptions, ResetReturn, StepReturn, VectorAutoResetMode, VectorEnv,
    VectorResetOptions, VectorResetReturn, VectorStepReturn,
};

use crate::classic_control::{ContinuousAction, DiscreteAction, Observation};
use crate::preview::{NativeTextPreview, NativeTextPreviewConfig};

/// Action family required by a native environment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum NativeActionKind {
    Discrete,
    Continuous,
}

impl NativeActionKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Discrete => "discrete",
            Self::Continuous => "continuous",
        }
    }
}

/// Borrowed discovery record for one native environment.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct NativeEnvDescriptor<'catalog> {
    spec: &'catalog EnvSpec,
    action_kind: NativeActionKind,
}

impl<'catalog> NativeEnvDescriptor<'catalog> {
    #[must_use]
    pub const fn spec(self) -> &'catalog EnvSpec {
        self.spec
    }

    #[must_use]
    pub fn id(self) -> &'catalog str {
        self.spec.id()
    }

    #[must_use]
    pub const fn action_kind(self) -> NativeActionKind {
        self.action_kind
    }
}

/// Construction config for a scalar Rust-native environment.
#[derive(Clone, Debug)]
pub struct NativeEnvConfig {
    env_id: String,
    seed: Option<u64>,
    render_mode: RenderMode,
}

impl NativeEnvConfig {
    #[must_use]
    pub fn new(env_id: impl Into<String>) -> Self {
        Self {
            env_id: env_id.into(),
            seed: None,
            render_mode: RenderMode::None,
        }
    }

    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    #[must_use]
    pub fn with_optional_seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    #[must_use]
    pub const fn seed(&self) -> Option<u64> {
        self.seed
    }

    #[must_use]
    pub const fn render_mode(&self) -> &RenderMode {
        &self.render_mode
    }
}

impl EnvConfig for NativeEnvConfig {
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}

/// Construction config for a sync vector over Rust-native environments.
#[derive(Clone, Debug)]
pub struct NativeVectorEnvConfig {
    env_id: String,
    num_envs: usize,
    base_seed: Option<u64>,
    worker_seeds: Option<Vec<Option<u64>>>,
    render_mode: RenderMode,
    auto_reset_mode: VectorAutoResetMode,
}

impl NativeVectorEnvConfig {
    #[must_use]
    pub fn new(env_id: impl Into<String>, num_envs: usize) -> Self {
        Self {
            env_id: env_id.into(),
            num_envs,
            base_seed: None,
            worker_seeds: None,
            render_mode: RenderMode::None,
            auto_reset_mode: VectorAutoResetMode::NextStep,
        }
    }

    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.base_seed = Some(seed);
        self.worker_seeds = None;
        self
    }

    #[must_use]
    pub fn with_worker_seeds(mut self, seeds: impl Into<Vec<Option<u64>>>) -> Self {
        self.worker_seeds = Some(seeds.into());
        self.base_seed = None;
        self
    }

    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    #[must_use]
    pub const fn with_auto_reset_mode(mut self, auto_reset_mode: VectorAutoResetMode) -> Self {
        self.auto_reset_mode = auto_reset_mode;
        self
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[must_use]
    pub const fn render_mode(&self) -> &RenderMode {
        &self.render_mode
    }

    #[must_use]
    pub const fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    fn seeds(&self) -> GymnasiumResult<Vec<Option<u64>>> {
        if let Some(seeds) = &self.worker_seeds {
            if seeds.len() != self.num_envs {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Native vector env expected {} worker seed entries, got {}",
                    self.num_envs,
                    seeds.len()
                )));
            }
            return Ok(seeds.clone());
        }

        if let Some(base_seed) = self.base_seed {
            return (0..self.num_envs)
                .map(|worker_index| {
                    base_seed
                        .checked_add(worker_index as u64)
                        .map(Some)
                        .ok_or_else(|| {
                            GymnasiumError::InvalidConfigError(format!(
                                "Native vector env seed overflows u64 at worker {worker_index}",
                            ))
                        })
                })
                .collect();
        }

        Ok(vec![None; self.num_envs])
    }
}

/// Catalog of Rust-native environments and their construction adapters.
#[derive(Clone)]
pub struct NativeEnvCatalog {
    registry: Registry,
}

impl NativeEnvCatalog {
    pub fn new() -> GymnasiumResult<Self> {
        let mut registry = Registry::new();
        adapters::register_catalog_envs(&mut registry)?;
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

    pub fn ids(&self) -> Vec<&str> {
        self.registry.ids()
    }

    pub fn discrete_ids(&self) -> Vec<&str> {
        self.ids()
            .into_iter()
            .filter(|id| action_kind_for_id(id) == Some(NativeActionKind::Discrete))
            .collect()
    }

    pub fn continuous_ids(&self) -> Vec<&str> {
        self.ids()
            .into_iter()
            .filter(|id| action_kind_for_id(id) == Some(NativeActionKind::Continuous))
            .collect()
    }

    pub fn aliases(&self) -> Vec<(&str, &str)> {
        self.registry.aliases()
    }

    pub fn spec(&self, id_or_alias: &str) -> GymnasiumResult<&EnvSpec> {
        self.registry.spec(id_or_alias)
    }

    pub fn descriptor(&self, id_or_alias: &str) -> GymnasiumResult<NativeEnvDescriptor<'_>> {
        let spec = self.spec(id_or_alias)?;
        let Some(action_kind) = action_kind_for_id(spec.id()) else {
            return Err(GymnasiumError::RegistrationError(format!(
                "Native environment '{}' is registered but has no typed catalog adapter",
                spec.id()
            )));
        };
        Ok(NativeEnvDescriptor { spec, action_kind })
    }

    pub fn descriptors(&self) -> GymnasiumResult<Vec<NativeEnvDescriptor<'_>>> {
        self.ids()
            .into_iter()
            .map(|id| self.descriptor(id))
            .collect()
    }

    pub fn canonical_id(&self, id_or_alias: &str) -> GymnasiumResult<String> {
        Ok(self.spec(id_or_alias)?.id().to_string())
    }

    /// Return the legacy discrete catalog kind.
    ///
    /// Continuous descriptors intentionally have no `NativeEnvKind`; use
    /// [`Self::descriptor`] to inspect their action family.
    pub fn kind(&self, id_or_alias: &str) -> GymnasiumResult<NativeEnvKind> {
        let spec = self.spec(id_or_alias)?;
        adapter_for_id(spec.id())
            .map(|adapter| adapter.kind())
            .ok_or_else(|| unsupported_capability(spec.id(), "discrete-action catalog kind"))
    }

    /// Compatibility alias for [`Self::make_discrete`].
    pub fn make(&self, cfg: NativeEnvConfig) -> GymnasiumResult<AnyNativeEnv> {
        self.make_discrete(cfg)
    }

    pub fn make_discrete(&self, cfg: NativeEnvConfig) -> GymnasiumResult<AnyNativeEnv> {
        let span = tracing::debug_span!(
            "gymnasium.native.construct",
            environment_id = cfg.env_id(),
            action_kind = "discrete",
            execution = "scalar",
        );
        let _entered = span.enter();
        let spec = self.spec(cfg.env_id())?.clone();
        let adapter = adapter_for_id(spec.id()).ok_or_else(|| {
            unsupported_capability(spec.id(), "discrete-action scalar construction")
        })?;
        let kind = adapter.kind();
        let inner = adapter.make(&self.registry, &cfg)?;
        Ok(AnyNativeEnv { spec, kind, inner })
    }

    pub fn make_continuous(&self, cfg: NativeEnvConfig) -> GymnasiumResult<AnyNativeContinuousEnv> {
        let span = tracing::debug_span!(
            "gymnasium.native.construct",
            environment_id = cfg.env_id(),
            action_kind = "continuous",
            execution = "scalar",
        );
        let _entered = span.enter();
        let spec = self.spec(cfg.env_id())?.clone();
        let adapter = continuous_adapter_for_id(spec.id()).ok_or_else(|| {
            unsupported_capability(spec.id(), "continuous-action scalar construction")
        })?;
        let inner = adapter.make(&self.registry, &cfg)?;
        Ok(AnyNativeContinuousEnv { spec, inner })
    }

    /// Compatibility alias for [`Self::make_discrete_vector`].
    pub fn make_vector(&self, cfg: NativeVectorEnvConfig) -> GymnasiumResult<AnyNativeVectorEnv> {
        self.make_discrete_vector(cfg)
    }

    pub fn make_discrete_vector(
        &self,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<AnyNativeVectorEnv> {
        let span = tracing::debug_span!(
            "gymnasium.native.construct",
            environment_id = cfg.env_id(),
            action_kind = "discrete",
            execution = "vector",
            num_envs = cfg.num_envs(),
            auto_reset_mode = cfg.auto_reset_mode().as_str(),
        );
        let _entered = span.enter();
        validate_vector_config(&cfg)?;
        let spec = self.spec(cfg.env_id())?.clone();
        let seeds = cfg.seeds()?;
        let adapter = adapter_for_id(spec.id()).ok_or_else(|| {
            unsupported_capability(spec.id(), "discrete-action vector construction")
        })?;
        let kind = adapter.kind();
        let inner = adapter.make_vector(&self.registry, &cfg, seeds)?;
        Ok(AnyNativeVectorEnv { spec, kind, inner })
    }

    pub fn make_continuous_vector(
        &self,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<AnyNativeContinuousVectorEnv> {
        let span = tracing::debug_span!(
            "gymnasium.native.construct",
            environment_id = cfg.env_id(),
            action_kind = "continuous",
            execution = "vector",
            num_envs = cfg.num_envs(),
            auto_reset_mode = cfg.auto_reset_mode().as_str(),
        );
        let _entered = span.enter();
        validate_vector_config(&cfg)?;
        let spec = self.spec(cfg.env_id())?.clone();
        let seeds = cfg.seeds()?;
        let adapter = continuous_adapter_for_id(spec.id()).ok_or_else(|| {
            unsupported_capability(spec.id(), "continuous-action vector construction")
        })?;
        let inner = adapter.make_vector(&self.registry, &cfg, seeds)?;
        Ok(AnyNativeContinuousVectorEnv { spec, inner })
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

fn validate_vector_config(cfg: &NativeVectorEnvConfig) -> GymnasiumResult<()> {
    if cfg.num_envs() == 0 {
        return Err(GymnasiumError::InvalidConfigError(
            "Native vector env requires num_envs to be greater than zero".to_string(),
        ));
    }
    Ok(())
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

    pub fn render_text(&mut self) -> GymnasiumResult<String> {
        self.render().map(render_output_text)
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

    pub fn render_text(&mut self) -> GymnasiumResult<String> {
        self.render().map(render_output_text)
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

    pub fn render_texts(&mut self) -> GymnasiumResult<Vec<String>> {
        self.render()
            .map(|outputs| outputs.into_iter().map(render_output_text).collect())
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

fn render_output_text(output: RenderOutput) -> String {
    match output {
        RenderOutput::Text(text) => text,
        RenderOutput::None
        | RenderOutput::RgbArray { .. }
        | RenderOutput::Scene(_)
        | RenderOutput::Opaque(_) => String::new(),
        _ => String::new(),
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

    pub fn render_texts(&mut self) -> GymnasiumResult<Vec<String>> {
        self.render()
            .map(|outputs| outputs.into_iter().map(render_output_text).collect())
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
