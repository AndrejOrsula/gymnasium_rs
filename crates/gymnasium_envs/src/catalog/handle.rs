//! Construction and public methods for the native environment catalog handle.

#[cfg(feature = "dataset")]
use std::collections::BTreeMap;

use gymnasium_core::{EnvSpec, GymnasiumResult, Registry};

#[cfg(feature = "dataset")]
use crate::catalog;
use crate::catalog::adapters;
#[cfg(feature = "dataset")]
use crate::catalog::descriptors::NativeActionKind;
use crate::preview::{NativeTextPreview, NativeTextPreviewConfig};
#[cfg(feature = "dataset")]
use crate::rollout::{
    NativeRecordedRollout, NativeRecordedVectorRollout, NativeRolloutConfig, NativeRolloutRecorder,
    NativeVectorRolloutConfig,
};

use super::NativeEnvCatalog;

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
    /// Returns [`gymnasium_core::GymnasiumError::RegistrationError`] if two rows claim the same ID or alias, or if
    /// the registry and registration table disagree, and [`gymnasium_core::GymnasiumError::ValueError`] if a
    /// row's static spec metadata fails [`EnvSpec`] validation. The rows are compile-time
    /// constants checked by the crate's tests, so this does not fail in practice.
    pub fn new() -> GymnasiumResult<Self> {
        let mut registry = Registry::new();
        super::register_all(&mut registry)?;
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

    /// Registry of host-backed rows; resident-only rows are available from the catalog specs.
    #[must_use]
    pub const fn registry(&self) -> &Registry {
        &self.registry
    }

    /// Renders `count` text preview frames of `id_or_alias`, tile `i` seeded `seed + i`.
    ///
    /// # Errors
    ///
    /// Propagates [`NativeTextPreview::render`] errors, including
    /// [`gymnasium_core::GymnasiumError::InvalidConfigError`] if `count` is zero.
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

    /// Records a discrete-action scalar rollout.
    ///
    /// The recorded action dtype is part of the returned type, so the two action families keep
    /// separate entry points here; [`Self::record_continuous_rollout`] is the continuous twin.
    /// Callers that do not know the family ahead of time read
    /// [`crate::catalog::NativeEnvDescriptor::action_kind`] and pick.
    ///
    /// # Errors
    ///
    /// Returns [`gymnasium_core::GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias, and
    /// [`gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability`] if the row is not discrete-action.
    /// Otherwise propagates [`NativeRolloutRecorder::record_rollout`] errors.
    #[cfg(feature = "dataset")]
    pub fn record_rollout(
        &self,
        cfg: NativeRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedRollout> {
        self.require_action_kind(
            cfg.env_id(),
            cfg.options(),
            NativeActionKind::Discrete,
            "discrete-action trajectory recording",
        )?;
        NativeRolloutRecorder::new(self).record_rollout(cfg)
    }

    /// Records a continuous-action scalar rollout.
    ///
    /// # Errors
    ///
    /// Returns [`gymnasium_core::GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias, and
    /// [`gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability`] if the row is not continuous-action.
    /// Otherwise propagates [`NativeRolloutRecorder::record_continuous_rollout`] errors.
    #[cfg(feature = "dataset")]
    pub fn record_continuous_rollout(
        &self,
        cfg: NativeRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedRollout<f32>> {
        self.require_action_kind(
            cfg.env_id(),
            cfg.options(),
            NativeActionKind::Continuous,
            "continuous-action trajectory recording",
        )?;
        NativeRolloutRecorder::new(self).record_continuous_rollout(cfg)
    }

    /// Records a discrete-action vector rollout.
    ///
    /// # Errors
    ///
    /// Returns [`gymnasium_core::GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias, and
    /// [`gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability`] if the row is not discrete-action.
    /// Otherwise propagates [`NativeRolloutRecorder::record_vector_rollout`] errors.
    #[cfg(feature = "dataset")]
    pub fn record_vector_rollout(
        &self,
        cfg: NativeVectorRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedVectorRollout> {
        self.require_action_kind(
            cfg.env_id(),
            cfg.options(),
            NativeActionKind::Discrete,
            "discrete-action vector trajectory recording",
        )?;
        NativeRolloutRecorder::new(self).record_vector_rollout(cfg)
    }

    /// Records a continuous-action vector rollout.
    ///
    /// # Errors
    ///
    /// Returns [`gymnasium_core::GymnasiumError::ValueError`] if `cfg.env_id()` is not a known ID or alias, and
    /// [`gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability`] if the row is not continuous-action.
    /// Otherwise propagates [`NativeRolloutRecorder::record_continuous_vector_rollout`] errors.
    #[cfg(feature = "dataset")]
    pub fn record_continuous_vector_rollout(
        &self,
        cfg: NativeVectorRolloutConfig,
    ) -> GymnasiumResult<NativeRecordedVectorRollout<f32>> {
        self.require_action_kind(
            cfg.env_id(),
            cfg.options(),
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
        options: &BTreeMap<String, String>,
        kind: NativeActionKind,
        capability: &'static str,
    ) -> GymnasiumResult<()> {
        let descriptor = self.descriptor_with_options(id_or_alias, options)?;
        if descriptor.action_kind() != kind {
            return Err(catalog::unsupported_capability(descriptor.id(), capability));
        }
        Ok(())
    }
}
