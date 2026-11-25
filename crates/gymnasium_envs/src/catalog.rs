//! Typed discovery and construction for Rust-native environments.
//!
//! Use [`NativeEnvCatalog::make_discrete`] or
//! [`NativeEnvCatalog::make_continuous`] for typed construction, with the
//! corresponding vector methods for batches. The older `make` and
//! `make_vector` methods remain discrete compatibility shims. Use
//! [`NativeEnvCatalog::make_family`] when one handle must support either action
//! family, or [`NativeEnvCatalog::make_family_vector`] for its vector form.
//!
//! Descriptors and `all_ids` include resident rows; `ids` lists host rows.
//! Resident requests never fall back to host construction.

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
mod handle;
pub(crate) mod options;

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
    NativeFamilyVectorResetParts, NativeFamilyVectorStep,
};
pub use options::{NativeEnvOption, NativeEnvVariant};

use gymnasium_core::{EnvSpec, GymnasiumError, GymnasiumResult, Registry};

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
