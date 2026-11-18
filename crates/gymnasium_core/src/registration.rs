//! Environment registration and construction APIs.

use crate::env::{BoxDynEnvFor, IntoInfo, RenderMode};
use crate::wrappers::WrappedEnv;
use crate::wrappers::time_limit::TimeLimit;
use crate::{Env, GymnasiumError, GymnasiumResult, Result};
use std::any::{self, Any, TypeId};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fmt::Debug;
use std::num::NonZeroU32;
use std::sync::{Arc, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Duration;

/// Source family for a registered environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvSource {
    /// Rust-native environments implemented in this workspace or another Rust crate.
    Rust,
    /// Python Gymnasium environments imported under their original Python IDs.
    Python,
    /// Any other provider that should not use Rust-native ID validation.
    External(String),
}

/// Whether an option combination supplies the row's ID-only default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OptionsRole {
    /// The declared default combination, available through the row ID alone.
    Default,
    /// A combination available only through its exact option identity.
    NonDefault,
}

/// Optional reward metadata for an environment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RewardRange {
    /// Lowest possible per-transition reward, if bounded below.
    pub min: Option<f64>,
    /// Highest possible per-transition reward, if bounded above.
    pub max: Option<f64>,
}

impl RewardRange {
    /// Create a reward range, rejecting NaN and inverted bounds.
    ///
    /// Infinite bounds stay representable (an unbounded reward range is
    /// meaningful metadata); only NaN carries no ordering information at all.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if either bound is NaN or if both
    /// bounds are present and `min > max`.
    pub fn new(min: Option<f64>, max: Option<f64>) -> Result<Self> {
        for (name, bound) in [("minimum", min), ("maximum", max)] {
            if bound.is_some_and(f64::is_nan) {
                return Err(GymnasiumError::ValueError(format!(
                    "Invalid reward range: {name} must not be NaN",
                )));
            }
        }
        if let (Some(min), Some(max)) = (min, max)
            && min > max
        {
            return Err(GymnasiumError::ValueError(format!(
                "Invalid reward range: minimum {min} is greater than maximum {max}",
            )));
        }
        Ok(Self { min, max })
    }
}

/// Meaning of rewards emitted by one environment transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RewardSemantics {
    /// Reward is a per-transition event quantity and may be summed directly.
    Event,
    /// Reward is a rate whose accumulated quantity depends on transition duration.
    Rate,
}

/// Public environment identity: a row ID and its complete resolved option combination.
///
/// Catalogs validate and fill defaults before publishing this value. Options never form part
/// of the ID string. Equality includes options, so variants of one row remain distinct.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EnvIdentity {
    #[cfg_attr(feature = "serde", serde(rename = "env_id"))]
    id: String,
    #[cfg_attr(feature = "serde", serde(default))]
    options: BTreeMap<String, String>,
}

impl EnvIdentity {
    /// Creates an identity from a canonical row ID and resolved options.
    #[must_use]
    pub fn new(id: impl Into<String>, options: BTreeMap<String, String>) -> Self {
        Self {
            id: id.into(),
            options,
        }
    }

    /// Returns the canonical environment row ID.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Returns the resolved options associated with this identity.
    #[must_use]
    pub const fn options(&self) -> &BTreeMap<String, String> {
        &self.options
    }
}

/// Metadata for a registered environment constructor.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvSpec {
    identity: EnvIdentity,
    is_default: bool,
    entry_point: String,
    package_version: Option<String>,
    provider: Option<String>,
    source: EnvSource,
    render_modes: Vec<RenderMode>,
    aliases: Vec<String>,
    max_episode_steps: Option<u64>,
    reward_threshold: Option<f64>,
    reward_range: Option<RewardRange>,
    decision_interval: Option<Duration>,
    action_repeat: Option<NonZeroU32>,
    reward_semantics: Option<RewardSemantics>,
}

impl EnvSpec {
    /// Create a Rust-native environment spec.
    ///
    /// Rust IDs are intentionally strict: they must be lowercase snake_case paths under `rs/`,
    /// for example `rs/classic_control/cart_pole`. Version suffixes belong in package metadata,
    /// not in canonical IDs.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id` fails
    /// [`validate_rust_env_id`].
    pub fn new_rs(id: impl Into<String>, entry_point: impl Into<String>) -> Result<Self> {
        let id = id.into();
        validate_rust_env_id(&id)?;
        Ok(Self::new_unchecked(id, entry_point.into(), EnvSource::Rust))
    }

    /// Create a Python Gymnasium environment spec without normalizing the Python ID.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id` is empty or only whitespace.
    pub fn new_python(id: impl Into<String>, entry_point: impl Into<String>) -> Result<Self> {
        let id = id.into();
        validate_external_env_id(&id)?;
        Ok(Self::new_unchecked(
            id,
            entry_point.into(),
            EnvSource::Python,
        ))
    }

    /// Create an externally-provided environment spec.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id` or `provider` is empty or
    /// only whitespace.
    pub fn new_external(
        id: impl Into<String>,
        entry_point: impl Into<String>,
        provider: impl Into<String>,
    ) -> Result<Self> {
        let id = id.into();
        let provider = provider.into();
        validate_external_env_id(&id)?;
        if provider.trim().is_empty() {
            return Err(GymnasiumError::ValueError(
                "Environment provider cannot be empty".to_string(),
            ));
        }
        Ok(Self::new_unchecked(
            id,
            entry_point.into(),
            EnvSource::External(provider.clone()),
        )
        .with_provider(provider))
    }

    fn new_unchecked(id: String, entry_point: String, source: EnvSource) -> Self {
        Self {
            identity: EnvIdentity::new(id, BTreeMap::new()),
            is_default: true,
            entry_point,
            package_version: None,
            provider: None,
            source,
            render_modes: vec![RenderMode::None],
            aliases: Vec::new(),
            max_episode_steps: None,
            reward_threshold: None,
            reward_range: None,
            decision_interval: None,
            action_repeat: None,
            reward_semantics: None,
        }
    }

    /// Returns the canonical environment row ID.
    #[must_use]
    pub fn id(&self) -> &str {
        self.identity.id()
    }

    /// Returns the complete resolved identity for this spec.
    #[must_use]
    pub const fn identity(&self) -> &EnvIdentity {
        &self.identity
    }

    /// Returns the resolved options for this environment row.
    #[must_use]
    pub const fn options(&self) -> &BTreeMap<String, String> {
        self.identity.options()
    }

    /// Sets the resolved option combination and declares whether it is the row default.
    ///
    /// Non-default combinations are available only by exact identity. Registering one never
    /// supplies an ID-only fallback, even when the declared default is unavailable.
    #[must_use]
    pub fn with_options(mut self, options: BTreeMap<String, String>, role: OptionsRole) -> Self {
        self.identity.options = options;
        self.is_default = role == OptionsRole::Default;
        self
    }

    /// Returns the registered constructor entry point.
    #[must_use]
    pub fn entry_point(&self) -> &str {
        &self.entry_point
    }

    /// Returns the package version that provides this environment, if declared.
    #[must_use]
    pub fn package_version(&self) -> Option<&str> {
        self.package_version.as_deref()
    }

    /// Returns the provider name, if declared.
    #[must_use]
    pub fn provider(&self) -> Option<&str> {
        self.provider.as_deref()
    }

    /// Returns the source family for this environment.
    #[must_use]
    pub fn source(&self) -> &EnvSource {
        &self.source
    }

    /// Returns the rendering modes supported by this environment.
    #[must_use]
    pub fn render_modes(&self) -> &[RenderMode] {
        &self.render_modes
    }

    /// Returns aliases that resolve to this environment's canonical ID.
    #[must_use]
    pub fn aliases(&self) -> &[String] {
        &self.aliases
    }

    /// Returns the maximum number of steps per episode, if configured.
    #[must_use]
    pub fn max_episode_steps(&self) -> Option<u64> {
        self.max_episode_steps
    }

    /// Episode return at which the task counts as solved, as in Gymnasium's
    /// `EnvSpec.reward_threshold`. `None` means no threshold is declared.
    #[must_use]
    pub fn reward_threshold(&self) -> Option<f64> {
        self.reward_threshold
    }

    /// Returns the declared reward range, if available.
    #[must_use]
    pub fn reward_range(&self) -> Option<RewardRange> {
        self.reward_range
    }

    /// Time between externally visible environment decisions.
    ///
    /// This interval already includes [`Self::action_repeat`] when both are
    /// present. `None` means the provider has not declared physical timing.
    #[must_use]
    pub fn decision_interval(&self) -> Option<Duration> {
        self.decision_interval
    }

    /// Number of internal simulator transitions per externally supplied action.
    #[must_use]
    pub fn action_repeat(&self) -> Option<NonZeroU32> {
        self.action_repeat
    }

    /// Declared interpretation of per-transition rewards.
    #[must_use]
    pub fn reward_semantics(&self) -> Option<RewardSemantics> {
        self.reward_semantics
    }

    /// Records the package version that provides this environment.
    #[must_use]
    pub fn with_package_version(mut self, version: impl Into<String>) -> Self {
        self.package_version = Some(version.into());
        self
    }

    /// Records the provider that registers this environment.
    #[must_use]
    pub fn with_provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    /// Sets the supported render modes; an empty list means [`RenderMode::None`].
    #[must_use]
    pub fn with_render_modes(mut self, render_modes: impl Into<Vec<RenderMode>>) -> Self {
        self.render_modes = render_modes.into();
        if self.render_modes.is_empty() {
            self.render_modes.push(RenderMode::None);
        }
        self
    }

    /// Adds one alias that resolves to this spec's canonical ID.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `alias` is invalid for this
    /// spec's [`EnvSource`] (a Rust spec requires [`validate_rust_env_id`]; other
    /// sources reject empty or whitespace-only aliases), or
    /// [`GymnasiumError::RegistrationError`] if `alias` equals the canonical ID or
    /// is already listed.
    pub fn with_alias(mut self, alias: impl Into<String>) -> Result<Self> {
        self.push_alias(alias.into())?;
        Ok(self)
    }

    /// Adds each alias in order, as [`Self::with_alias`] does.
    ///
    /// # Errors
    ///
    /// Returns the first error [`Self::with_alias`] would return for any alias,
    /// including an alias repeated within `aliases`.
    pub fn with_aliases<I, S>(mut self, aliases: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for alias in aliases {
            self.push_alias(alias.into())?;
        }
        Ok(self)
    }

    /// Sets the step limit that [`Registry::make`] enforces with a
    /// [`TimeLimit`] wrapper.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `max_episode_steps` is zero.
    pub fn with_max_episode_steps(mut self, max_episode_steps: u64) -> Result<Self> {
        if max_episode_steps == 0 {
            return Err(GymnasiumError::ValueError(
                "max_episode_steps must be greater than zero".to_string(),
            ));
        }
        self.max_episode_steps = Some(max_episode_steps);
        Ok(self)
    }

    /// Declare the episode return at which the task counts as solved.
    ///
    /// The threshold must be finite: an infinite or NaN return cannot be reached or compared.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `reward_threshold` is infinite or
    /// NaN.
    pub fn with_reward_threshold(mut self, reward_threshold: f64) -> Result<Self> {
        if !reward_threshold.is_finite() {
            return Err(GymnasiumError::ValueError(format!(
                "reward_threshold must be finite, got {reward_threshold}"
            )));
        }
        self.reward_threshold = Some(reward_threshold);
        Ok(self)
    }

    /// Sets the declared reward range.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] under the same conditions as
    /// [`RewardRange::new`].
    pub fn with_reward_range(mut self, min: Option<f64>, max: Option<f64>) -> Result<Self> {
        self.reward_range = Some(RewardRange::new(min, max)?);
        Ok(self)
    }

    /// Set time between externally visible decisions.
    ///
    /// Zero is rejected because it cannot describe elapsed simulation time.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `decision_interval` is zero.
    pub fn with_decision_interval(mut self, decision_interval: Duration) -> Result<Self> {
        if decision_interval.is_zero() {
            return Err(GymnasiumError::ValueError(
                "decision_interval must be greater than zero".to_string(),
            ));
        }
        self.decision_interval = Some(decision_interval);
        Ok(self)
    }

    /// Sets the number of internal transitions performed for each action.
    #[must_use]
    pub fn with_action_repeat(mut self, action_repeat: NonZeroU32) -> Self {
        self.action_repeat = Some(action_repeat);
        self
    }

    /// Declares whether rewards represent transition events or rates.
    #[must_use]
    pub fn with_reward_semantics(mut self, reward_semantics: RewardSemantics) -> Self {
        self.reward_semantics = Some(reward_semantics);
        self
    }

    fn push_alias(&mut self, alias: String) -> Result<()> {
        validate_alias_for_source(&alias, &self.source)?;
        if alias == self.id() {
            return Err(GymnasiumError::RegistrationError(format!(
                "Alias '{alias}' duplicates canonical environment ID",
            )));
        }
        if self.aliases.contains(&alias) {
            return Err(GymnasiumError::RegistrationError(format!(
                "Alias '{alias}' is already listed for environment ID '{}'",
                self.id()
            )));
        }
        self.aliases.push(alias);
        Ok(())
    }
}

/// Validate a canonical Rust-native environment ID.
///
/// # Errors
///
/// Returns [`GymnasiumError::ValueError`] if `id` does not start with `rs/`,
/// contains an empty path segment, has a segment that starts or ends with `_`,
/// contains `__`, uses characters other than lowercase ASCII letters,
/// digits, and `_`, or is a version suffix such as `v1` or `cart_pole_v1`.
pub fn validate_rust_env_id(id: &str) -> Result<()> {
    let Some(path) = id.strip_prefix("rs/") else {
        return Err(GymnasiumError::ValueError(format!(
            "Rust environment ID '{id}' must start with 'rs/'",
        )));
    };

    // Splitting never yields zero segments, so a bare "rs/" fails as an empty segment.
    for segment in path.split('/') {
        validate_snake_segment(id, segment)?;
        if looks_like_version_suffix(segment) {
            return Err(GymnasiumError::ValueError(format!(
                "Rust environment ID '{id}' must not include version suffix segment '{segment}'",
            )));
        }
    }

    Ok(())
}

fn validate_external_env_id(id: &str) -> Result<()> {
    if id.trim().is_empty() {
        return Err(GymnasiumError::ValueError(
            "Environment ID cannot be empty".to_string(),
        ));
    }
    Ok(())
}

fn validate_alias_for_source(alias: &str, source: &EnvSource) -> Result<()> {
    match source {
        EnvSource::Rust => validate_rust_env_id(alias),
        EnvSource::Python | EnvSource::External(_) => validate_external_env_id(alias),
    }
}

fn validate_snake_segment(id: &str, segment: &str) -> Result<()> {
    if segment.is_empty() {
        return Err(GymnasiumError::ValueError(format!(
            "Rust environment ID '{id}' contains an empty path segment",
        )));
    }
    if segment.starts_with('_') || segment.ends_with('_') || segment.contains("__") {
        return Err(GymnasiumError::ValueError(format!(
            "Rust environment ID segment '{segment}' must be lowercase snake_case",
        )));
    }
    if !segment
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    {
        return Err(GymnasiumError::ValueError(format!(
            "Rust environment ID segment '{segment}' must use only lowercase ASCII letters, digits, and underscores",
        )));
    }
    Ok(())
}

fn looks_like_version_suffix(segment: &str) -> bool {
    if let Some(number) = segment.strip_prefix('v') {
        return !number.is_empty() && number.chars().all(|c| c.is_ascii_digit());
    }

    let Some((_, number)) = segment.rsplit_once("_v") else {
        return false;
    };
    !number.is_empty() && number.chars().all(|c| c.is_ascii_digit())
}

#[derive(Clone, Debug)]
struct RegistryEntry {
    spec: EnvSpec,
    constructor: Constructor,
}

/// A type-erased constructor and the environment type it builds. The type is compared before the
/// constructor runs, so a request for the wrong type never creates (and then drops) a provider.
#[derive(Clone)]
struct Constructor {
    env_type: TypeId,
    build: Arc<ErasedBuild>,
}

type ErasedBuild = dyn Fn(Box<dyn Any>) -> Box<dyn Any> + Send + Sync;

impl Debug for Constructor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Constructor")
            .field("env_type", &self.env_type)
            .finish_non_exhaustive()
    }
}

/// Creates one concrete environment from its typed configuration.
///
/// This seam keeps runtime behavior on [`Env`] while allowing construction to
/// inject owned dependencies, pools, or test fixtures. Ordinary registrations
/// continue to use [`Env::new`]; callers only need a custom factory when
/// construction genuinely varies. Cloned registries share the same retained
/// factory instance, so mutable factory state requires internal synchronization.
pub trait EnvFactory<E>: Send + Sync + 'static
where
    E: Env,
{
    /// Builds one environment from its complete typed configuration.
    ///
    /// # Errors
    ///
    /// Returns the implementation's construction error. The blanket impl for
    /// closures returns the closure's error unchanged; [`Registry::register`]
    /// uses [`Env::new`] as the factory, so its errors are those of `Env::new`.
    fn create(&self, config: E::Config) -> GymnasiumResult<E>;
}

impl<E, F> EnvFactory<E> for F
where
    E: Env,
    F: Fn(E::Config) -> GymnasiumResult<E> + Send + Sync + 'static,
{
    fn create(&self, config: E::Config) -> GymnasiumResult<E> {
        self(config)
    }
}

/// Owned environment registry keyed by public row ID and complete option combination.
///
/// Specs explicitly declare their ID/alias default through [`EnvSpec::with_options`]. An exact
/// identity lookup selects any registered combination. Duplicate identities and conflicting
/// defaults are refused; a row without a registered default has no ID-only lookup.
///
/// Use this as the primary API when tests, libraries, or applications need explicit control over
/// registered environments. The crate-level free functions use a shared global registry for
/// quickstarts.
#[derive(Debug, Clone, Default)]
pub struct Registry {
    entries: HashMap<EnvIdentity, RegistryEntry>,
    defaults: HashMap<String, EnvIdentity>,
    aliases: HashMap<String, String>,
}

impl Registry {
    /// Creates an empty environment registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an environment constructor with explicit metadata.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::RegistrationError`] if the spec's identity is already registered,
    /// another combination is already declared as this row's default, or an alias conflicts
    /// with a registered ID or alias.
    pub fn register<E>(&mut self, spec: EnvSpec) -> Result<()>
    where
        E: Env + 'static,
    {
        self.register_with_factory::<E, _>(spec, E::new)
    }

    /// Register an environment with an explicit construction adapter.
    ///
    /// The factory is invoked after registry lookup and, for the process-wide
    /// registry, after its lock has been released.
    ///
    /// # Errors
    ///
    /// Returns the same registration errors as [`Self::register`]. The factory is not called
    /// during registration.
    pub fn register_with_factory<E, F>(&mut self, spec: EnvSpec, factory: F) -> Result<()>
    where
        E: Env + 'static,
        F: EnvFactory<E>,
    {
        self.validate_available(&spec)?;

        let expected_config = any::type_name::<E::Config>();
        let build = Arc::new(move |cfg: Box<dyn Any>| -> Box<dyn Any> {
            let cfg = if let Ok(cfg) = cfg.downcast::<E::Config>() {
                *cfg
            } else {
                let error: Result<E> = Err(GymnasiumError::TypeError(format!(
                    "Wrong config type for environment '{}': expected {}",
                    any::type_name::<E>(),
                    expected_config,
                )));
                return Box::new(error);
            };
            Box::new(factory.create(cfg))
        });
        let constructor = Constructor {
            env_type: TypeId::of::<E>(),
            build,
        };

        tracing::debug!(
            environment_id = spec.id(),
            environment_options = ?spec.options(),
            environment_type = any::type_name::<E>(),
            factory_type = any::type_name::<F>(),
            "registering environment factory"
        );

        for alias in spec.aliases() {
            self.aliases.insert(alias.clone(), spec.id().to_string());
        }
        if spec.is_default {
            self.defaults
                .insert(spec.id().to_string(), spec.identity().clone());
        }
        self.entries
            .insert(spec.identity().clone(), RegistryEntry { spec, constructor });
        Ok(())
    }

    /// Register an environment with a minimal Rust-native spec derived from the concrete type.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id` fails
    /// [`validate_rust_env_id`], or [`GymnasiumError::RegistrationError`] if `id`
    /// is already registered as an ID or alias.
    pub fn register_id<E>(&mut self, id: &str) -> Result<()>
    where
        E: Env + 'static,
    {
        self.register::<E>(EnvSpec::new_rs(id, any::type_name::<E>())?)
    }

    /// Build an environment and apply registry-level wrappers such as `TimeLimit`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id` is neither a registered ID
    /// nor an alias, [`GymnasiumError::TypeError`] if `id` was registered for a
    /// type other than `E`, and propagates any error from the registered
    /// [`EnvFactory::create`] (by default [`Env::new`]).
    pub fn make<E>(&self, id: &str, cfg: E::Config) -> Result<WrappedEnv<E>>
    where
        E: Env + 'static,
    {
        let (spec, env) = self.make_raw_with_spec::<E>(id, Box::new(cfg))?;
        Ok(apply_spec_wrappers(env, &spec))
    }

    /// Build an environment without applying registry-level wrappers.
    ///
    /// # Errors
    ///
    /// Same as [`Self::make`].
    pub fn make_raw<E>(&self, id: &str, cfg: E::Config) -> Result<E>
    where
        E: Env + 'static,
    {
        let (_, env) = self.make_raw_with_spec::<E>(id, Box::new(cfg))?;
        Ok(env)
    }

    /// Build an environment from an erased config. This is mainly useful for CLI and interop
    /// paths that have already parsed dynamic config data.
    ///
    /// # Errors
    ///
    /// Same as [`Self::make`], plus [`GymnasiumError::TypeError`] if `cfg` does not
    /// hold the registered environment's `Config` type.
    pub fn make_raw_boxed_config<E>(&self, id: &str, cfg: Box<dyn Any>) -> Result<E>
    where
        E: Env + 'static,
    {
        let (_, env) = self.make_raw_with_spec::<E>(id, cfg)?;
        Ok(env)
    }

    /// Build an object-safe environment and apply registry-level wrappers.
    ///
    /// # Errors
    ///
    /// Same as [`Self::make`].
    pub fn make_dyn<E>(&self, id: &str, cfg: E::Config) -> Result<BoxDynEnvFor<E>>
    where
        E: Env + 'static,
        E::InfoType: IntoInfo,
    {
        use crate::env::DynEnvExt;
        Ok(self.make::<E>(id, cfg)?.boxed_dyn())
    }

    /// Returns the spec registered under a canonical ID or alias.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id_or_alias` is neither a
    /// registered ID nor an alias.
    pub fn spec(&self, id_or_alias: &str) -> Result<&EnvSpec> {
        let canonical_id = self.resolve_id(id_or_alias)?;
        Ok(&self.entries[&self.defaults[canonical_id]].spec)
    }

    /// Looks up an exact resolved combination; no defaults or option inference are applied.
    ///
    /// # Errors
    /// Returns a value error for an unregistered identity.
    pub fn spec_with_identity(&self, identity: &EnvIdentity) -> Result<&EnvSpec> {
        self.entries
            .get(identity)
            .map(|entry| &entry.spec)
            .ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "Environment ID '{}' with options {:?} not found in registry",
                    identity.id(),
                    identity.options()
                ))
            })
    }

    /// Builds an exact resolved combination and applies its registered wrappers.
    ///
    /// # Errors
    /// Returns lookup, type, and constructor errors as [`Self::make`] does.
    pub fn make_with_identity<E: Env + 'static>(
        &self,
        identity: &EnvIdentity,
        cfg: E::Config,
    ) -> Result<WrappedEnv<E>> {
        let (spec, env) = self.make_raw_identity::<E>(identity, cfg)?;
        Ok(apply_spec_wrappers(env, &spec))
    }

    fn make_raw_identity<E: Env + 'static>(
        &self,
        identity: &EnvIdentity,
        cfg: E::Config,
    ) -> Result<(EnvSpec, E)> {
        let spec = self.spec_with_identity(identity)?.clone();
        invoke_constructor(spec, &self.entries[identity].constructor, Box::new(cfg))
    }

    /// Builds an exact resolved combination without registry wrappers.
    ///
    /// # Errors
    /// Returns lookup, type, and constructor errors as [`Self::make_raw`] does.
    pub fn make_raw_with_identity<E: Env + 'static>(
        &self,
        identity: &EnvIdentity,
        cfg: E::Config,
    ) -> Result<E> {
        self.make_raw_identity::<E>(identity, cfg)
            .map(|(_, env)| env)
    }

    /// Reports whether an ID or alias resolves to a registered default.
    #[must_use]
    pub fn contains(&self, id_or_alias: &str) -> bool {
        self.resolve_id(id_or_alias).is_ok()
    }

    /// Returns registered default row IDs in sorted order.
    #[must_use]
    pub fn ids(&self) -> Vec<&str> {
        let mut ids = self.defaults.keys().map(String::as_str).collect::<Vec<_>>();
        ids.sort_unstable();
        ids
    }

    /// Every registered row and resolved option combination, sorted by public identity.
    #[must_use]
    pub fn identities(&self) -> Vec<&EnvIdentity> {
        let mut identities: Vec<_> = self.entries.keys().collect();
        identities.sort_unstable();
        identities
    }

    /// Returns aliases and their canonical IDs in sorted alias order.
    #[must_use]
    pub fn aliases(&self) -> Vec<(&str, &str)> {
        let mut aliases = self
            .aliases
            .iter()
            .map(|(alias, id)| (alias.as_str(), id.as_str()))
            .collect::<Vec<_>>();
        aliases.sort_unstable_by(|left, right| left.0.cmp(right.0));
        aliases
    }

    fn make_raw_with_spec<E>(&self, id: &str, cfg: Box<dyn Any>) -> Result<(EnvSpec, E)>
    where
        E: Env + 'static,
    {
        let (spec, constructor) = self.lookup(id)?;
        invoke_constructor::<E>(spec, &constructor, cfg)
    }

    /// Resolve `id` to its spec and constructor without invoking the constructor.
    ///
    /// This is the LOOKUP phase, split out from construction so that callers holding a lock
    /// guard over the registry (e.g. the global free functions below) can release it before
    /// running the (potentially expensive and possibly reentrant) constructor closure. Both
    /// returned values are cheap, owned clones (`EnvSpec` and an `Arc`-cloned `Constructor`), so
    /// they carry no borrow back into the registry. The constructor is untyped (`Box<dyn Any> ->
    /// Box<dyn Any>`) until [`invoke_constructor`] downcasts it, so this lookup itself needs no
    /// `E` type parameter.
    fn lookup(&self, id: &str) -> Result<(EnvSpec, Constructor)> {
        let entry = self.entry(id)?;
        Ok((entry.spec.clone(), entry.constructor.clone()))
    }

    fn entry(&self, id_or_alias: &str) -> Result<&RegistryEntry> {
        let canonical_id = self.resolve_id(id_or_alias)?;
        Ok(&self.entries[&self.defaults[canonical_id]])
    }

    fn resolve_id(&self, id_or_alias: &str) -> Result<&str> {
        if let Some((id, _)) = self.defaults.get_key_value(id_or_alias) {
            return Ok(id);
        }
        if let Some(id) = self.aliases.get(id_or_alias)
            && self.defaults.contains_key(id)
        {
            return Ok(id);
        }
        Err(GymnasiumError::ValueError(format!(
            "Environment ID '{id_or_alias}' not found in registry",
        )))
    }

    fn validate_available(&self, spec: &EnvSpec) -> Result<()> {
        if self.entries.contains_key(spec.identity()) {
            return Err(GymnasiumError::RegistrationError(format!(
                "Environment with ID '{}' is already registered",
                spec.id()
            )));
        }
        if spec.is_default && self.defaults.contains_key(spec.id()) {
            return Err(GymnasiumError::RegistrationError(format!(
                "Environment ID '{}' already has a registered default",
                spec.id()
            )));
        }
        if self.aliases.contains_key(spec.id()) {
            return Err(GymnasiumError::RegistrationError(format!(
                "Environment ID '{}' conflicts with an existing alias",
                spec.id()
            )));
        }

        for alias in spec.aliases() {
            if self.entries.keys().any(|identity| identity.id() == alias) {
                return Err(GymnasiumError::RegistrationError(format!(
                    "Alias '{alias}' conflicts with an existing environment ID",
                )));
            }
            if self.aliases.contains_key(alias) {
                return Err(GymnasiumError::RegistrationError(format!(
                    "Alias '{alias}' is already registered",
                )));
            }
        }

        Ok(())
    }
}

/// Invoke a previously looked-up constructor and downcast its output.
///
/// This is the CONSTRUCT phase: it takes only an owned `EnvSpec` and a cloned `Constructor`
/// (an `Arc`, cheap to hold), so it never touches `Registry` or any lock guarding one. Callers
/// must complete the LOOKUP phase (`Registry::lookup`) and drop any registry lock guard first.
fn invoke_constructor<E>(
    spec: EnvSpec,
    constructor: &Constructor,
    cfg: Box<dyn Any>,
) -> Result<(EnvSpec, E)>
where
    E: Env + 'static,
{
    // Preserve the rejected output's lifetime beyond the constructor's tracing span.
    let result;
    let span = tracing::debug_span!(
        "gymnasium.registry.construct",
        environment_id = spec.id(),
            environment_options = ?spec.options(),
        requested_type = any::type_name::<E>(),
    );
    let _entered = span.enter();
    if constructor.env_type != TypeId::of::<E>() {
        tracing::warn!("requested environment type does not match the registration");
        return Err(GymnasiumError::TypeError(format!(
            "Environment ID '{}' is registered as '{}' but cannot be downcast into '{}'",
            spec.id(),
            spec.entry_point(),
            any::type_name::<E>(),
        )));
    }
    let output = (constructor.build)(cfg);
    result = output.downcast::<Result<E>>();
    if let Ok(env) = result {
        match *env {
            Ok(env) => {
                tracing::debug!("environment construction completed");
                Ok((spec, env))
            }
            Err(error) => {
                tracing::warn!(error = ?error, "environment factory returned an error");
                Err(error)
            }
        }
    } else {
        tracing::warn!("environment constructor returned an incompatible type");
        Err(GymnasiumError::TypeError(format!(
            "Environment ID '{}' is registered as '{}' but cannot be downcast into '{}'",
            spec.id(),
            spec.entry_point(),
            any::type_name::<E>(),
        )))
    }
}

fn apply_spec_wrappers<E>(env: E, spec: &EnvSpec) -> WrappedEnv<E>
where
    E: Env + 'static,
{
    let mut env = WrappedEnv::new(env);
    if let Some(max_episode_steps) = spec.max_episode_steps() {
        env.add_wrapper(TimeLimit::new(max_episode_steps));
    }
    env
}

/// Access the process-wide convenience registry.
#[must_use]
pub fn global_registry() -> &'static RwLock<Registry> {
    static REGISTRY: OnceLock<RwLock<Registry>> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

fn registry_read(registry: &RwLock<Registry>) -> Result<RwLockReadGuard<'_, Registry>> {
    registry
        .read()
        .map_err(|_| GymnasiumError::RegistryLockPoisoned { operation: "read" })
}

fn registry_write(registry: &RwLock<Registry>) -> Result<RwLockWriteGuard<'_, Registry>> {
    registry
        .write()
        .map_err(|_| GymnasiumError::RegistryLockPoisoned { operation: "write" })
}

/// Register a Rust-native environment in the global registry using a minimal type-derived spec.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistryLockPoisoned`] if the global registry lock
/// is poisoned; otherwise as [`Registry::register_id`].
pub fn register<E>(id: &str) -> Result<()>
where
    E: Env + 'static,
{
    register_with_spec::<E>(EnvSpec::new_rs(id, any::type_name::<E>())?)
}

/// Register an environment with explicit metadata in the global registry.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistryLockPoisoned`] if the global registry lock
/// is poisoned; otherwise as [`Registry::register`].
pub fn register_with_spec<E>(spec: EnvSpec) -> Result<()>
where
    E: Env + 'static,
{
    registry_write(global_registry())?.register::<E>(spec)
}

/// Register an environment with an explicit factory in the global registry.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistryLockPoisoned`] if the global registry lock
/// is poisoned; otherwise as [`Registry::register_with_factory`].
pub fn register_with_factory<E, F>(spec: EnvSpec, factory: F) -> Result<()>
where
    E: Env + 'static,
    F: EnvFactory<E>,
{
    registry_write(global_registry())?.register_with_factory::<E, F>(spec, factory)
}

/// Build a global-registry environment and apply registry-level wrappers.
///
/// The registry read lock is held only for the LOOKUP phase (resolving `id` to a cloned
/// `EnvSpec`/`Constructor`) inside the scoped block below, and is explicitly dropped before the
/// CONSTRUCT phase runs `E::new`. This is required, not just an optimization: environment
/// construction can be expensive and, if it is reentrant (e.g. it calls back into
/// `registration::make`/`register` on this same global registry from the same thread), holding
/// the guard across the call would deadlock against `std::sync::RwLock`, which is not reentrant.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistryLockPoisoned`] if the global registry lock
/// is poisoned; otherwise as [`Registry::make`].
pub fn make<E>(id: &str, cfg: E::Config) -> Result<WrappedEnv<E>>
where
    E: Env + 'static,
{
    let (spec, constructor) = {
        let registry = registry_read(global_registry())?;
        registry.lookup(id)?
        // `registry` (the RwLockReadGuard) is dropped here, at the end of this block, before
        // `invoke_constructor` runs the constructor closure below.
    };
    let (spec, env) = invoke_constructor::<E>(spec, &constructor, Box::new(cfg))?;
    Ok(apply_spec_wrappers(env, &spec))
}

/// Build a global-registry environment without registry-level wrappers.
///
/// See [`make`] for why the lock guard must be (and here is) dropped before construction.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistryLockPoisoned`] if the global registry lock
/// is poisoned; otherwise as [`Registry::make`].
pub fn make_raw<E>(id: &str, cfg: E::Config) -> Result<E>
where
    E: Env + 'static,
{
    let (spec, constructor) = {
        let registry = registry_read(global_registry())?;
        registry.lookup(id)?
        // Guard dropped here; construction below runs lock-free.
    };
    let (_, env) = invoke_constructor::<E>(spec, &constructor, Box::new(cfg))?;
    Ok(env)
}

/// Build an object-safe global-registry environment and apply registry-level wrappers.
///
/// Delegates to [`make`], which already drops the lock guard before construction.
///
/// # Errors
///
/// Same as [`make`].
pub fn make_dyn<E>(id: &str, cfg: E::Config) -> Result<BoxDynEnvFor<E>>
where
    E: Env + 'static,
    E::InfoType: IntoInfo,
{
    use crate::env::DynEnvExt;
    Ok(make::<E>(id, cfg)?.boxed_dyn())
}

/// Fetch a cloned spec from the global registry.
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistryLockPoisoned`] if the global registry lock
/// is poisoned, or [`GymnasiumError::ValueError`] if `id_or_alias` is neither a
/// registered ID nor an alias.
pub fn spec(id_or_alias: &str) -> Result<EnvSpec> {
    registry_read(global_registry())?.spec(id_or_alias).cloned()
}

#[cfg(test)]
mod tests {
    use super::Registry;
    use crate::GymnasiumError;
    use std::panic;
    use std::panic::AssertUnwindSafe;
    use std::sync::RwLock;

    #[test]
    fn poisoned_registry_locks_are_structured_errors() {
        let registry = RwLock::new(Registry::new());
        let panic = panic::catch_unwind(AssertUnwindSafe(|| {
            let _guard = registry.write().expect("fresh lock");
            panic!("poison local test registry");
        }));
        assert!(panic.is_err());

        let Err(read_error) = super::registry_read(&registry) else {
            panic!("poisoned registry read should fail")
        };
        assert!(matches!(
            read_error,
            GymnasiumError::RegistryLockPoisoned { operation: "read" }
        ));

        let Err(write_error) = super::registry_write(&registry) else {
            panic!("poisoned registry write should fail")
        };
        assert!(matches!(
            write_error,
            GymnasiumError::RegistryLockPoisoned { operation: "write" }
        ));
    }
}
