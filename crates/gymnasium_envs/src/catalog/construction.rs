//! Private construction owner of the native catalog (see the seam map in
//! [`super`]): the scalar/vector construction configs, per-config seed
//! derivation, and the family-typed `make_*` paths that preflight vector
//! sizing and declared render-mode support before any environment is
//! constructed. Discovery-side policy lives in the sibling `descriptors`
//! owner; the per-environment factories live in the `adapters` registration
//! table.
//! Rollout-to-construction conversions live here so rollout config values stay independent
//! of the catalog.

use std::collections::BTreeMap;

use tracing::field;

#[cfg(feature = "cubecl-wgpu")]
use crate::classic_control::WgpuResidentFlappy;
#[cfg(feature = "cubecl-wgpu")]
use crate::classic_control::flappy_params::FlappyParams;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::WgpuDevice;
use gymnasium_core::{
    EnvConfig, EnvSpec, GymnasiumError, GymnasiumResult, InfoValue, RenderMode, VectorAutoResetMode,
};

use super::{
    AnyNativeBatchEnv, AnyNativeContinuousEnv, AnyNativeContinuousVectorEnv, AnyNativeEnv,
    AnyNativeVectorEnv, NativeCapability, NativeEnvCatalog, adapters, descriptors,
};
use crate::cleanup;
#[cfg(feature = "dataset")]
use crate::rollout::{NativeRolloutConfig, NativeVectorRolloutConfig};

/// Construction config for a scalar Rust-native environment.
#[derive(Clone, Debug)]
pub struct NativeEnvConfig {
    env_id: String,
    seed: Option<u64>,
    render_mode: RenderMode,
    params: BTreeMap<String, InfoValue>,
    options: BTreeMap<String, String>,
    time_limit: bool,
}

impl NativeEnvConfig {
    /// Create a config for the given environment ID or registered alias.
    #[must_use]
    pub fn new(env_id: impl Into<String>) -> Self {
        Self {
            env_id: env_id.into(),
            seed: None,
            render_mode: RenderMode::None,
            params: BTreeMap::new(),
            options: BTreeMap::new(),
            time_limit: true,
        }
    }

    /// Build without the registered `TimeLimit`, for a caller that applies its own.
    ///
    /// The built environment's spec still reports the registered `max_episode_steps`, which is
    /// the default such a caller applies; the Gymnasium adapter does this so that
    /// `gym.make(..., max_episode_steps=...)` owns the only limit, as it does for Gymnasium's own
    /// environments.
    #[must_use]
    pub const fn without_time_limit(mut self) -> Self {
        self.time_limit = false;
        self
    }

    /// Whether construction applies the registered `TimeLimit`.
    #[must_use]
    pub const fn applies_time_limit(&self) -> bool {
        self.time_limit
    }

    /// Set the environment seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Set or clear the environment seed.
    #[must_use]
    pub fn with_optional_seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    /// Set the requested rendering mode.
    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    /// Construction-time parameter overrides, keyed by canonical schema name or
    /// declared alias.
    ///
    /// Overrides are applied to the environment's parameter set *before*
    /// [`gymnasium_core::Env::new`] runs, which is the only point at which a
    /// `Static` field can be written; `Dynamic` fields accept the same names later
    /// through the `set_params` doors. An unknown name, an out-of-domain value, or
    /// a value of the wrong kind is rejected at construction and no environment is
    /// built.
    #[must_use]
    pub fn with_params_map(mut self, params: BTreeMap<String, InfoValue>) -> Self {
        self.params = params;
        self
    }

    /// Add one construction-time parameter override.
    #[must_use]
    pub fn with_param(mut self, name: impl Into<String>, value: impl Into<InfoValue>) -> Self {
        self.params.insert(name.into(), value.into());
        self
    }

    /// Construction-time parameter overrides carried by this config.
    #[must_use]
    pub const fn params(&self) -> &BTreeMap<String, InfoValue> {
        &self.params
    }

    crate::catalog::options::row_option_builders!();

    /// Return the configured environment ID or alias.
    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    /// Return the optional environment seed.
    #[must_use]
    pub const fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// Return the requested rendering mode.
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

/// Native vector execution strategy. Persistent workers require native threads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VectorizationMode {
    /// Run vector lanes sequentially on the calling thread.
    #[default]
    Sync,
    /// Run vector lanes on persistent worker threads.
    Async,
}

/// Construction config for a vector over Rust-native environments.
#[derive(Clone, Debug)]
pub struct NativeVectorEnvConfig {
    env_id: String,
    num_envs: usize,
    base_seed: Option<u64>,
    worker_seeds: Option<Vec<Option<u64>>>,
    render_mode: RenderMode,
    auto_reset_mode: VectorAutoResetMode,
    vectorization_mode: VectorizationMode,
    params: BTreeMap<String, InfoValue>,
    options: BTreeMap<String, String>,
}

impl NativeVectorEnvConfig {
    /// Set the vector execution strategy.
    #[must_use]
    pub const fn with_vectorization_mode(mut self, mode: VectorizationMode) -> Self {
        self.vectorization_mode = mode;
        self
    }

    /// Return the vector execution strategy.
    #[must_use]
    pub const fn vectorization_mode(&self) -> VectorizationMode {
        self.vectorization_mode
    }

    /// Create a config for `num_envs` lanes of the given environment ID or alias.
    #[must_use]
    pub fn new(env_id: impl Into<String>, num_envs: usize) -> Self {
        Self {
            env_id: env_id.into(),
            num_envs,
            base_seed: None,
            worker_seeds: None,
            render_mode: RenderMode::None,
            auto_reset_mode: VectorAutoResetMode::NextStep,
            vectorization_mode: VectorizationMode::Sync,
            params: BTreeMap::new(),
            options: BTreeMap::new(),
        }
    }

    /// Set a base seed used to derive a distinct seed for each lane.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.base_seed = Some(seed);
        self.worker_seeds = None;
        self
    }

    /// Each `Some(seed)` entry seeds the lane at the same index. `None` leaves that lane without
    /// an explicit seed, so RNG-backed environments initialize it from OS entropy. This list
    /// replaces any base seed, and construction rejects a length other than [`Self::num_envs`].
    #[must_use]
    pub fn with_worker_seeds(mut self, seeds: impl Into<Vec<Option<u64>>>) -> Self {
        self.worker_seeds = Some(seeds.into());
        self.base_seed = None;
        self
    }

    /// Set the requested rendering mode for every lane.
    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    /// Set the policy used to reset lanes after episode completion.
    #[must_use]
    pub const fn with_auto_reset_mode(mut self, auto_reset_mode: VectorAutoResetMode) -> Self {
        self.auto_reset_mode = auto_reset_mode;
        self
    }

    /// Construction-time parameter overrides, keyed by canonical schema name or
    /// declared alias.
    ///
    /// Overrides are applied to every lane's parameter set *before*
    /// [`gymnasium_core::Env::new`] runs, which is the only point at which a
    /// `Static` field can be written; `Dynamic` fields accept the same names later
    /// through the `set_params` doors. An unknown name, an out-of-domain value, or
    /// a value of the wrong kind is rejected at construction and no environment is
    /// built.
    #[must_use]
    pub fn with_params_map(mut self, params: BTreeMap<String, InfoValue>) -> Self {
        self.params = params;
        self
    }

    /// Add one construction-time parameter override applied to every lane.
    #[must_use]
    pub fn with_param(mut self, name: impl Into<String>, value: impl Into<InfoValue>) -> Self {
        self.params.insert(name.into(), value.into());
        self
    }

    /// Construction-time parameter overrides carried by this config.
    #[must_use]
    pub const fn params(&self) -> &BTreeMap<String, InfoValue> {
        &self.params
    }

    crate::catalog::options::row_option_builders!();

    /// Return the configured environment ID or alias.
    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    /// Return the number of lanes requested for construction.
    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Return the requested rendering mode.
    #[must_use]
    pub const fn render_mode(&self) -> &RenderMode {
        &self.render_mode
    }

    /// Return the policy used to reset lanes after episode completion.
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
                    cleanup::derive_seed(
                        base_seed,
                        worker_index,
                        "Native vector env seed overflows u64 at worker",
                    )
                    .map(Some)
                })
                .collect();
        }

        Ok(vec![None; self.num_envs])
    }
}

/// Construction config for a device-resident environment named by a catalog row.
///
/// The erased `make_*` doors build host environments only, so a row's device-resident twin is
/// constructed through a typed door that takes this config: the ID, the lane count, the seed, and
/// the same parameter override map every host row accepts, so a consumer that already speaks the
/// catalog's vocabulary does not have to switch to a different one at the device boundary.
#[derive(Clone, Debug)]
pub struct NativeResidentEnvConfig {
    env_id: String,
    num_envs: usize,
    seed: u64,
    params: BTreeMap<String, InfoValue>,
    options: BTreeMap<String, String>,
}

impl NativeResidentEnvConfig {
    /// Create a config for `num_envs` lanes of the given row, initialized with `seed`.
    #[must_use]
    pub fn new(env_id: impl Into<String>, num_envs: usize, seed: u64) -> Self {
        Self {
            env_id: env_id.into(),
            num_envs,
            seed,
            params: BTreeMap::new(),
            options: BTreeMap::new(),
        }
    }

    /// Construction-time parameter overrides applied to every lane.
    ///
    /// A resident environment's spaces and tensor shapes are compile-time constants, so its
    /// writes are checked more strictly than a host environment's: a `Static` field must equal
    /// the schema default even here, because the device kernel was compiled against that value.
    #[must_use]
    pub fn with_params_map(mut self, params: BTreeMap<String, InfoValue>) -> Self {
        self.params = params;
        self
    }

    /// Add one construction-time parameter override applied to every lane.
    #[must_use]
    pub fn with_param(mut self, name: impl Into<String>, value: impl Into<InfoValue>) -> Self {
        self.params.insert(name.into(), value.into());
        self
    }

    /// Return the configured environment ID or alias.
    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    /// Return the number of resident lanes requested for construction.
    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Return the seed used to initialize resident lanes.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Return the construction-time parameter overrides carried by this config.
    #[must_use]
    pub const fn params(&self) -> &BTreeMap<String, InfoValue> {
        &self.params
    }

    crate::catalog::options::row_option_builders!();
}

impl NativeEnvCatalog {
    /// Resolve a resident row's parameters from its published schema and an override map.
    ///
    /// Shared by every resident constructor door so the refusal for an unknown name, a wrong
    /// kind, or an out-of-domain value reads the same as it does for a host row, and so the
    /// typed constructor still owns the resident-specific `Static` rule.
    #[cfg_attr(
        not(feature = "cubecl-wgpu"),
        allow(dead_code, reason = "only resident WGPU construction calls this")
    )]
    fn resident_params<P: gymnasium_core::EnvParams>(
        &self,
        cfg: &NativeResidentEnvConfig,
    ) -> GymnasiumResult<P> {
        use gymnasium_core::ParamWritePolicy;

        let descriptor = self.descriptor_with_options(cfg.env_id(), cfg.options())?;
        if matches!(
            descriptor.capabilities().resident_execution(),
            NativeCapability::Unsupported { .. }
        ) {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "Environment '{}' ships no device-resident implementation; construct it through \
                 the host `make_*` doors",
                descriptor.id()
            )));
        }
        let mut values = P::defaults().to_values();
        P::schema().apply_map(&mut values, cfg.params(), ParamWritePolicy::AllowStatic)?;
        P::from_values_checked(&values)
    }

    /// Construct the device-resident Flappy environment a resident row names.
    ///
    /// The lane count and seed come from the config; the WGPU device selector is the caller's,
    /// because choosing a device is a deployment decision this catalog has no basis to make.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias, and
    /// [`GymnasiumError::InvalidConfigError`] if it names a row other than Flappy. A parameter
    /// override with an unknown name, a wrong kind, or an out-of-domain value is a
    /// [`GymnasiumError::ValueError`], and a set that fails a cross-field rule returns that
    /// validation error. Otherwise propagates the errors of
    /// [`ResidentFlappy::try_new_with_params_on`](crate::ResidentFlappy::try_new_with_params_on),
    /// which applies the resident `Static` rule and validates the lane count and device buffers.
    #[cfg(feature = "cubecl-wgpu")]
    pub fn make_resident_flappy(
        &self,
        cfg: &NativeResidentEnvConfig,
        device: WgpuDevice,
    ) -> GymnasiumResult<WgpuResidentFlappy> {
        use crate::classic_control::FLAPPY_ID;
        // Checked against the ONE row this door builds, not merely against "is resident-only":
        // the parameter type is chosen here, so a different resident row would have its override
        // map resolved against Flappy's schema and would silently get a Flappy environment.
        let requested = self
            .descriptor_with_options(cfg.env_id(), cfg.options())?
            .id();
        if requested != FLAPPY_ID {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "Environment '{requested}' is not '{FLAPPY_ID}'; this door builds only the resident \
                 Flappy environment"
            )));
        }
        let params = self.resident_params::<FlappyParams>(cfg)?;
        WgpuResidentFlappy::try_new_with_params_on(cfg.num_envs(), cfg.seed(), params, device)
    }
}

impl NativeEnvCatalog {
    /// Compatibility alias for [`Self::make_discrete`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::make_discrete`].
    pub fn make(&self, cfg: NativeEnvConfig) -> GymnasiumResult<AnyNativeEnv> {
        self.make_discrete(cfg)
    }

    /// Construct a scalar discrete-action environment from `cfg`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedEnvironmentCapability`] if `cfg.env_id()` names a
    /// resident-only row or a continuous-action row, [`GymnasiumError::ValueError`] if it is
    /// neither a registered ID nor an alias, and [`GymnasiumError::InvalidConfigError`] if the
    /// spec does not declare `cfg.render_mode()`. A parameter override with an unknown name, a
    /// wrong kind, or an out-of-domain value is a [`GymnasiumError::ValueError`], and a set that
    /// fails a cross-field rule returns that validation error. Otherwise propagates
    /// [`Registry::make`](gymnasium_core::Registry::make) errors, including the environment's own
    /// configuration checks. No environment survives a failed call.
    pub fn make_discrete(&self, cfg: NativeEnvConfig) -> GymnasiumResult<AnyNativeEnv> {
        self.reject_resident_only(cfg.env_id())?;
        let span = tracing::debug_span!(
            "gymnasium.native.construct",
            environment_id = field::Empty,
            environment_options = field::Empty,
            action_kind = "discrete",
            execution = "scalar",
        );
        let _entered = span.enter();
        let registered_spec = self.traced_spec(&span, cfg.env_id(), cfg.options())?;
        let adapter = admit_adapter(
            &registered_spec,
            cfg.render_mode(),
            adapters::adapter_for_identity,
            "discrete-action scalar construction",
        )?;
        let inner = adapter.make(&self.registry, registered_spec.identity(), &cfg)?;
        AnyNativeEnv::from_parts(registered_spec, inner)
    }

    /// Construct a scalar continuous-action environment from `cfg`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedEnvironmentCapability`] if `cfg.env_id()` names a
    /// resident-only row or a discrete-action row, [`GymnasiumError::ValueError`] if it is
    /// neither a registered ID nor an alias, and [`GymnasiumError::InvalidConfigError`] if the
    /// spec does not declare `cfg.render_mode()`. A parameter override with an unknown name, a
    /// wrong kind, or an out-of-domain value is a [`GymnasiumError::ValueError`], and a set that
    /// fails a cross-field rule returns that validation error. Otherwise propagates
    /// [`Registry::make`](gymnasium_core::Registry::make) errors, including the environment's own
    /// configuration checks. No environment survives a failed call.
    pub fn make_continuous(&self, cfg: NativeEnvConfig) -> GymnasiumResult<AnyNativeContinuousEnv> {
        self.reject_resident_only(cfg.env_id())?;
        let span = tracing::debug_span!(
            "gymnasium.native.construct",
            environment_id = field::Empty,
            environment_options = field::Empty,
            action_kind = "continuous",
            execution = "scalar",
        );
        let _entered = span.enter();
        let registered_spec = self.traced_spec(&span, cfg.env_id(), cfg.options())?;
        let adapter = admit_adapter(
            &registered_spec,
            cfg.render_mode(),
            adapters::continuous_adapter_for_identity,
            "continuous-action scalar construction",
        )?;
        let inner = adapter.make(&self.registry, registered_spec.identity(), &cfg)?;
        AnyNativeContinuousEnv::from_parts(registered_spec, inner)
    }

    /// Compatibility alias for [`Self::make_discrete_vector`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::make_discrete_vector`].
    pub fn make_vector(&self, cfg: NativeVectorEnvConfig) -> GymnasiumResult<AnyNativeVectorEnv> {
        self.make_discrete_vector(cfg)
    }

    /// Preserve host/size rejection before a recorder admits parameter provenance.
    /// Construction repeats this admission at its own boundary; neither check
    /// constructs a provider or resolves a caller's parameter map.
    #[cfg(feature = "dataset")]
    pub(crate) fn validate_host_vector_size(
        &self,
        env_id: &str,
        num_envs: usize,
    ) -> GymnasiumResult<()> {
        self.reject_resident_only(env_id)?;
        validate_vector_count(num_envs)
    }

    pub(super) fn admit_vectorization(&self, cfg: &NativeVectorEnvConfig) -> GymnasiumResult<()> {
        if cfg.vectorization_mode() != VectorizationMode::Async {
            return Ok(());
        }
        let capability = if cfg!(target_arch = "wasm32") {
            "asynchronous vectors on wasm32"
        } else if self.reject_resident_only(cfg.env_id()).is_err() {
            "asynchronous vectors for resident-only environments"
        } else {
            return Ok(());
        };
        Err(GymnasiumError::UnsupportedEnvironmentCapability {
            environment_id: cfg.env_id().to_string(),
            capability,
        })
    }

    /// Construct a vector of `cfg.num_envs()` discrete-action environments.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedEnvironmentCapability`] if `cfg.env_id()` names a
    /// resident-only row or a continuous-action row, [`GymnasiumError::ValueError`] if it is
    /// neither a registered ID nor an alias, and [`GymnasiumError::InvalidConfigError`] if
    /// `cfg.num_envs()` is zero, if explicit worker seeds do not number `cfg.num_envs()`, if
    /// base seed plus worker index overflows `u64`, or if the spec does not declare
    /// `cfg.render_mode()`. Parameter overrides fail as for [`Self::make_discrete`], and worker
    /// construction failures propagate from
    /// [`SyncVectorEnv::from_env_fns`](gymnasium_core::SyncVectorEnv::from_env_fns).
    pub fn make_discrete_vector(
        &self,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<AnyNativeVectorEnv> {
        self.admit_vectorization(&cfg)?;
        self.reject_resident_only(cfg.env_id())?;
        let span = tracing::debug_span!(
            "gymnasium.native.construct",
            environment_id = field::Empty,
            environment_options = field::Empty,
            action_kind = "discrete",
            execution = "vector",
            num_envs = cfg.num_envs(),
            auto_reset_mode = cfg.auto_reset_mode().as_str(),
        );
        let _entered = span.enter();
        // Vector order: size before resolution, seeds before the adapter lookup.
        validate_vector_count(cfg.num_envs())?;
        let registered_spec = self.traced_spec(&span, cfg.env_id(), cfg.options())?;
        let seeds = cfg.seeds()?;
        let adapter = admit_adapter(
            &registered_spec,
            cfg.render_mode(),
            adapters::adapter_for_identity,
            "discrete-action vector construction",
        )?;
        let inner = adapter.make_vector(&self.registry, registered_spec.identity(), &cfg, seeds)?;
        AnyNativeVectorEnv::from_parts(registered_spec, inner)
    }

    /// Construct a vector of `cfg.num_envs()` continuous-action environments.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedEnvironmentCapability`] if `cfg.env_id()` names a
    /// resident-only row or a discrete-action row, [`GymnasiumError::ValueError`] if it is
    /// neither a registered ID nor an alias, and [`GymnasiumError::InvalidConfigError`] if
    /// `cfg.num_envs()` is zero, if explicit worker seeds do not number `cfg.num_envs()`, if
    /// base seed plus worker index overflows `u64`, or if the spec does not declare
    /// `cfg.render_mode()`. Parameter overrides fail as for [`Self::make_continuous`], and worker
    /// construction failures propagate from
    /// [`SyncVectorEnv::from_env_fns`](gymnasium_core::SyncVectorEnv::from_env_fns).
    pub fn make_continuous_vector(
        &self,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<AnyNativeContinuousVectorEnv> {
        self.admit_vectorization(&cfg)?;
        self.reject_resident_only(cfg.env_id())?;
        let span = tracing::debug_span!(
            "gymnasium.native.construct",
            environment_id = field::Empty,
            environment_options = field::Empty,
            action_kind = "continuous",
            execution = "vector",
            num_envs = cfg.num_envs(),
            auto_reset_mode = cfg.auto_reset_mode().as_str(),
        );
        let _entered = span.enter();
        // Vector order: size before resolution, seeds before the adapter lookup.
        validate_vector_count(cfg.num_envs())?;
        let registered_spec = self.traced_spec(&span, cfg.env_id(), cfg.options())?;
        let seeds = cfg.seeds()?;
        let adapter = admit_adapter(
            &registered_spec,
            cfg.render_mode(),
            adapters::continuous_adapter_for_identity,
            "continuous-action vector construction",
        )?;
        let inner = adapter.make_vector(&self.registry, registered_spec.identity(), &cfg, seeds)?;
        AnyNativeContinuousVectorEnv::from_parts(registered_spec, inner)
    }

    /// Build a host batch of `cfg.num_envs()` lanes of any host row, discrete or continuous.
    ///
    /// The config means what it means for [`Self::make_discrete_vector`]: lane `i` is seeded
    /// like worker `i`, the parameter overrides apply to every lane, the autoreset mode is the
    /// vector's, and the registered `max_episode_steps` truncates. Lane `i` therefore follows
    /// worker `i` of that vector bit for bit; see
    /// [`HostBatchEnv`](crate::classic_control::batch::HostBatchEnv) for what a batch leaves out.
    /// A batch renders scenes through `lane_scene` only, so the render mode must be
    /// [`RenderMode::None`].
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedEnvironmentCapability`] if `cfg.env_id()` names a
    /// resident-only row or a row with no host batch adapter (the Rapier physics rows),
    /// [`GymnasiumError::ValueError`] if it is neither a registered ID nor an alias, and
    /// [`GymnasiumError::InvalidConfigError`] if `cfg.num_envs()` is zero, if the seeds are
    /// invalid as for [`Self::make_discrete_vector`], or if the render mode is not
    /// [`RenderMode::None`]. Parameter overrides fail as for [`Self::make_discrete`], and the
    /// remaining errors propagate from
    /// [`HostBatchEnv::new`](crate::classic_control::batch::HostBatchEnv::new).
    pub fn make_batch(&self, cfg: NativeVectorEnvConfig) -> GymnasiumResult<AnyNativeBatchEnv> {
        if cfg.vectorization_mode() == VectorizationMode::Async {
            return Err(GymnasiumError::UnsupportedEnvironmentCapability {
                environment_id: cfg.env_id().to_string(),
                capability: "asynchronous host/resident batches",
            });
        }
        self.reject_resident_only(cfg.env_id())?;
        let span = tracing::debug_span!(
            "gymnasium.native.construct",
            environment_id = field::Empty,
            environment_options = field::Empty,
            action_kind = field::Empty,
            execution = "batch",
            num_envs = cfg.num_envs(),
            auto_reset_mode = cfg.auto_reset_mode().as_str(),
        );
        let _entered = span.enter();
        // Vector order: size before resolution, seeds before the adapter lookup.
        validate_vector_count(cfg.num_envs())?;
        let registered_spec = self.traced_spec(&span, cfg.env_id(), cfg.options())?;
        let seeds = cfg.seeds()?;
        let factory =
            adapters::batch_factory_for_identity(registered_spec.identity()).ok_or_else(|| {
                super::unsupported_capability(registered_spec.id(), "host batch construction")
            })?;
        if *cfg.render_mode() != RenderMode::None {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "Host batch environments render through lane_scene and take no render mode, got \
                 '{}'; no environment was constructed",
                cfg.render_mode()
            )));
        }
        let inner = factory(&cfg, &seeds, registered_spec.max_episode_steps())?;
        let batch = AnyNativeBatchEnv::from_parts(registered_spec, inner);
        span.record("action_kind", batch.action_kind().as_str());
        Ok(batch)
    }

    /// Resolve the ID and options once to the implementation's registered spec, and record its
    /// public row ID and complete options on the door's span. The span itself stays at each door so its literal name
    /// and fields are visible where they are emitted. Everything after this point addresses the
    /// combination by that spec's public identity.
    fn traced_spec(
        &self,
        span: &tracing::Span,
        env_id: &str,
        options: &BTreeMap<String, String>,
    ) -> GymnasiumResult<EnvSpec> {
        let registered_spec = self.spec_with_options(env_id, options)?.clone();
        span.record("environment_id", registered_spec.id());
        span.record(
            "environment_options",
            field::debug(registered_spec.options()),
        );
        Ok(registered_spec)
    }
}

/// The construction preflight every `make_*` door shares after resolution: find the row's
/// adapter for the door's action family (a typed capability error naming `capability` when the
/// row is of the other family), then refuse an undeclared render mode, all before any
/// environment is constructed.
fn admit_adapter<A: 'static>(
    spec: &EnvSpec,
    render_mode: &RenderMode,
    lookup: fn(&gymnasium_core::EnvIdentity) -> Option<&'static A>,
    capability: &'static str,
) -> GymnasiumResult<&'static A> {
    let adapter = lookup(spec.identity())
        .ok_or_else(|| super::unsupported_capability(spec.id(), capability))?;
    validate_render_support(spec, render_mode)?;
    Ok(adapter)
}

fn validate_vector_count(num_envs: usize) -> GymnasiumResult<()> {
    if num_envs == 0 {
        return Err(GymnasiumError::InvalidConfigError(
            "Native vector env requires num_envs to be greater than zero".to_string(),
        ));
    }
    Ok(())
}

/// Reject a requested render mode that the environment's registered spec does
/// not declare, before any environment is constructed. `Other("ansi")` is
/// accepted as the Python-parity alias of a declared `Text` mode, matching the
/// classic-control render dispatch (the rule lives in `render_mode_declared`).
fn validate_render_support(spec: &EnvSpec, requested: &RenderMode) -> GymnasiumResult<()> {
    let supported = spec.render_modes();
    if descriptors::render_mode_declared(supported, requested) {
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

#[cfg(feature = "dataset")]
impl NativeRolloutConfig {
    /// The catalog construction config this rollout records from.
    pub(crate) fn env_config(&self) -> NativeEnvConfig {
        NativeEnvConfig::new(self.env_id())
            .with_seed(self.seed())
            .with_render_mode(self.render_mode().clone())
            .with_params_map(self.params().clone())
            .with_options(self.options().clone())
    }
}

#[cfg(feature = "dataset")]
impl NativeVectorRolloutConfig {
    /// The catalog construction config this rollout records from.
    pub(crate) fn vector_env_config(&self) -> NativeVectorEnvConfig {
        NativeVectorEnvConfig::new(self.env_id(), self.num_envs())
            .with_seed(self.seed())
            .with_render_mode(self.render_mode().clone())
            .with_auto_reset_mode(self.auto_reset_mode())
            .with_params_map(self.params().clone())
            .with_options(self.options().clone())
    }
}
