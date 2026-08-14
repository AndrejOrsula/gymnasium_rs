//! Private construction owner of the native catalog (see the seam map in
//! [`super`]): the scalar/vector construction configs, per-config seed
//! derivation, and the family-typed `make_*` paths that preflight vector
//! sizing and declared render-mode support before any environment is
//! constructed. Discovery-side policy lives in the sibling `descriptors`
//! owner; the per-environment factories live in the `adapters` registration
//! table.

use gymnasium_core::{
    EnvConfig, EnvSpec, GymnasiumError, GymnasiumResult, RenderMode, VectorAutoResetMode,
};

use super::adapters::{adapter_for_id, continuous_adapter_for_id};
use super::{
    unsupported_capability, AnyNativeContinuousEnv, AnyNativeContinuousVectorEnv, AnyNativeEnv,
    AnyNativeVectorEnv, NativeEnvCatalog,
};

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

impl NativeEnvCatalog {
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
        validate_render_support(&spec, cfg.render_mode())?;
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
        validate_render_support(&spec, cfg.render_mode())?;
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
        validate_render_support(&spec, cfg.render_mode())?;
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
        validate_render_support(&spec, cfg.render_mode())?;
        let inner = adapter.make_vector(&self.registry, &cfg, seeds)?;
        Ok(AnyNativeContinuousVectorEnv { spec, inner })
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

/// Reject a requested render mode that the environment's registered spec does
/// not declare, before any environment is constructed. `Other("ansi")` is
/// accepted as the Python-parity alias of a declared `Text` mode, matching the
/// classic-control render dispatch.
fn validate_render_support(spec: &EnvSpec, requested: &RenderMode) -> GymnasiumResult<()> {
    let supported = spec.render_modes();
    let text_alias = matches!(requested, RenderMode::Other(mode) if mode == "ansi")
        && supported.contains(&RenderMode::Text);
    if supported.contains(requested) || text_alias {
        return Ok(());
    }

    Err(GymnasiumError::InvalidConfigError(format!(
        "Environment '{}' does not support render mode '{requested}'; supported render modes: {}; \
         no environment was constructed",
        spec.id(),
        supported
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", "),
    )))
}
