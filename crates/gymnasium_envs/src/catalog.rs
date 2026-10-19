//! Typed catalog over every Rust-native environment row.
//!
//! Discovery spans discrete and continuous action families. Construction stays
//! statically typed through [`NativeEnvCatalog::make_discrete`] and
//! [`NativeEnvCatalog::make_continuous`] (plus their vector counterparts).
//! The older [`NativeEnvCatalog::make`] and [`NativeEnvCatalog::make_vector`]
//! names remain discrete compatibility shims. Consumers that hold one handle
//! for every row (text previews, live views, host adapters) use
//! [`NativeEnvCatalog::make_family`]/[`NativeEnvCatalog::make_family_vector`],
//! which cover both families behind [`AnyNativeFamilyEnv`] and
//! [`AnyNativeFamilyVectorEnv`].
//!
//! Resident execution is discoverable through descriptors and `all_ids`; `ids`
//! remains host-constructible only. A row with no host implementation would stay
//! outside the host registry and Python export list, and host-erased construction
//! would return a typed capability error for it; no current row is resident-only.
//! Device-aware construction uses concrete types or `make_resident_flappy`.
//! Discovery never substitutes a host implementation for a resident request.
//!
//! # Private seam map
//!
//! The catalog's cross-cutting concerns each have ONE private owner:
//!
//! - `adapters` — the single `REGISTRATIONS` table: spec registration, action
//!   family, and the per-environment scalar/vector factories, one private
//!   `CatalogRow` impl (schemas, capabilities, parameters) per environment.
//! - `descriptors` — typed discovery over that table ([`NativeActionKind`],
//!   [`NativeEnvDescriptor`], ID/alias/namespace queries) plus the
//!   registration-closure rule checked at [`NativeEnvCatalog::new`].
//! - `construction` — the construction configs
//!   ([`NativeEnvConfig`]/[`NativeVectorEnvConfig`]), seed derivation, and the
//!   family-typed `make_*` paths with their vector-size and declared
//!   render-mode preflight.
//! - `erased` — the type-erased `AnyNative*` families those constructions
//!   return, generated from ONE roster declaration (inner enums and static
//!   dispatch): their `Env`/`VectorEnv` impls, erased return-type converters,
//!   action admission, and the text-frame conversion capability policy behind
//!   every erased `render_text*` door.
//! - `family` — the family erasure
//!   ([`AnyNativeFamilyEnv`]/[`AnyNativeFamilyVectorEnv`]) over the two typed
//!   erased families plus the `make_family*` construction doors, so previews,
//!   live views and host adapters drive any catalog row without matching on
//!   its action family except where their action conversion differs.
//!
//! This module keeps the catalog handle itself and the capability-gated
//! preview/rollout entry points.

#[cfg(feature = "dataset")]
pub use crate::rollout::{
    NativeRecordedRollout, NativeRecordedStep, NativeRecordedVectorRollout,
    NativeRecordedVectorStep, NativeRolloutConfig, NativeRolloutRecorder,
    NativeVectorRolloutConfig,
};
mod adapters;
mod construction;
mod descriptors;
mod erased;
mod family;

pub use adapters::NativeEnvKind;
pub use construction::{
    NativeEnvConfig, NativeResidentEnvConfig, NativeVectorEnvConfig, VectorizationMode,
};
pub use descriptors::{
    NativeActionKind, NativeBoxBounds, NativeCapability, NativeDiscreteDomain,
    NativeEnvCapabilities, NativeEnvDescriptor, NativeSpaceSchema,
};
pub use erased::{
    AnyNativeBatchEnv, AnyNativeContinuousEnv, AnyNativeContinuousVectorEnv, AnyNativeEnv,
    AnyNativeVectorEnv,
};
pub use family::{
    AnyNativeFamilyEnv, AnyNativeFamilyVectorEnv, NativeFamilyAction, NativeFamilyVectorReset,
    NativeFamilyVectorStep,
};

use gymnasium_core::{EnvSpec, GymnasiumError, GymnasiumResult, Registry};

use crate::preview::{NativeTextPreview, NativeTextPreviewConfig};

/// Catalog of Rust-native environments and their construction adapters.
#[derive(Debug, Clone)]
pub struct NativeEnvCatalog {
    registry: Registry,
    /// Specs for rows that ship no host implementation.
    ///
    /// Held beside the registry rather than in it: a resident-only row must be discoverable
    /// without becoming constructible through the erased doors or exported to Python.
    resident_specs: Vec<EnvSpec>,
}

/// Build the specs for rows that ship no host implementation.
///
/// These are ordinary Rust specs so downstream consumers read identity, provider, and render
/// modes the same way they do for host rows; only their absence from the registry differs.
fn resident_specs() -> GymnasiumResult<Vec<EnvSpec>> {
    adapters::resident_registration_ids()
        .map(|id| {
            let registration = adapters::resident_registration_for_id(id)
                .expect("id came from the resident registration table");
            Ok(EnvSpec::new_rs(id, registration.entry_point)?
                .with_provider("gymnasium_rs")
                .with_render_modes(registration.capabilities.render_modes().to_vec()))
        })
        .collect()
}

impl NativeEnvCatalog {
    /// Builds the catalog: registers every host row in a fresh [`Registry`], checks that the
    /// registration table and registry form a closed set, and builds the resident-only specs.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::RegistrationError`] if two rows claim the same ID or alias, or if
    /// the registry and registration table disagree, and [`GymnasiumError::ValueError`] if a
    /// row's static spec metadata fails [`EnvSpec`] validation. The rows are compile-time
    /// constants checked by the crate's tests, so this does not fail in practice.
    pub fn new() -> GymnasiumResult<Self> {
        let mut registry = Registry::new();
        register_all(&mut registry)?;
        // The resident-only row count is deliberately absent from this span: the telemetry
        // field vocabulary is a documented contract, and a debug convenience is not a reason
        // to widen it.
        let resident_specs = resident_specs()?;
        tracing::debug!(
            environment_count = registry.ids().len(),
            alias_count = registry.aliases().len(),
            "initialized native environment catalog"
        );
        Ok(Self {
            registry,
            resident_specs,
        })
    }

    #[must_use]
    pub const fn registry(&self) -> &Registry {
        &self.registry
    }

    /// Renders `count` text preview frames of `id_or_alias`, tile `i` seeded `seed + i`.
    ///
    /// # Errors
    ///
    /// Propagates [`NativeTextPreview::render`] errors, including
    /// [`GymnasiumError::InvalidConfigError`] if `count` is zero.
    pub fn text_frames(
        &self,
        id_or_alias: &str,
        count: usize,
        seed: u64,
    ) -> GymnasiumResult<Vec<String>> {
        NativeTextPreview::render(
            self,
            NativeTextPreviewConfig::new(id_or_alias)
                .with_count(count)
                .with_seed(seed),
        )
        .map(NativeTextPreview::into_text_frames)
    }

    #[cfg(feature = "dataset")]
    /// Records a discrete-action scalar rollout.
    ///
    /// The recorded action dtype is part of the returned type, so the two action families keep
    /// separate entry points here; [`Self::record_continuous_rollout`] is the continuous twin.
    /// Callers that do not know the family ahead of time read
    /// [`NativeEnvDescriptor::action_kind`] and pick.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias, and
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`] if the row is not discrete-action.
    /// Otherwise propagates [`NativeRolloutRecorder::record_rollout`] errors.
    pub fn record_rollout(
        &self,
        cfg: NativeRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedRollout> {
        self.require_action_kind(
            cfg.env_id(),
            NativeActionKind::Discrete,
            "discrete-action trajectory recording",
        )?;
        NativeRolloutRecorder::new(self).record_rollout(cfg)
    }

    /// Records a continuous-action scalar rollout.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias, and
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`] if the row is not continuous-action.
    /// Otherwise propagates [`NativeRolloutRecorder::record_continuous_rollout`] errors.
    #[cfg(feature = "dataset")]
    pub fn record_continuous_rollout(
        &self,
        cfg: NativeRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedRollout<f32>> {
        self.require_action_kind(
            cfg.env_id(),
            NativeActionKind::Continuous,
            "continuous-action trajectory recording",
        )?;
        NativeRolloutRecorder::new(self).record_continuous_rollout(cfg)
    }

    /// Records a discrete-action vector rollout.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias, and
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`] if the row is not discrete-action.
    /// Otherwise propagates [`NativeRolloutRecorder::record_vector_rollout`] errors.
    #[cfg(feature = "dataset")]
    pub fn record_vector_rollout(
        &self,
        cfg: NativeVectorRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedVectorRollout> {
        self.require_action_kind(
            cfg.env_id(),
            NativeActionKind::Discrete,
            "discrete-action vector trajectory recording",
        )?;
        NativeRolloutRecorder::new(self).record_vector_rollout(cfg)
    }

    /// Records a continuous-action vector rollout.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias, and
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`] if the row is not continuous-action.
    /// Otherwise propagates [`NativeRolloutRecorder::record_continuous_vector_rollout`] errors.
    #[cfg(feature = "dataset")]
    pub fn record_continuous_vector_rollout(
        &self,
        cfg: NativeVectorRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedVectorRollout<f32>> {
        self.require_action_kind(
            cfg.env_id(),
            NativeActionKind::Continuous,
            "continuous-action vector trajectory recording",
        )?;
        NativeRolloutRecorder::new(self).record_continuous_vector_rollout(cfg)
    }

    /// Refuse a recording `capability` unless the row's action family is `kind`.
    #[cfg(feature = "dataset")]
    fn require_action_kind(
        &self,
        id_or_alias: &str,
        kind: NativeActionKind,
        capability: &'static str,
    ) -> GymnasiumResult<()> {
        let descriptor = self.descriptor(id_or_alias)?;
        if descriptor.action_kind() != kind {
            return Err(unsupported_capability(descriptor.id(), capability));
        }
        Ok(())
    }
}

/// Populate a registry from the catalog's one registration table and verify
/// that the table and resulting registry still form a closed set. The public
/// `classic_control::register_all` compatibility door delegates here, so all
/// callers share the same registration owner and closure check.
pub(crate) fn register_all(registry: &mut Registry) -> GymnasiumResult<()> {
    adapters::register_catalog_envs(registry)?;
    descriptors::validate_registration_closure(registry)
}

fn unsupported_capability(environment_id: &str, capability: &'static str) -> GymnasiumError {
    GymnasiumError::UnsupportedEnvironmentCapability {
        environment_id: environment_id.to_string(),
        capability,
    }
}
