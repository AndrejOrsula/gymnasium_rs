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
//! - `options` — the public rows: each row's closed set of named options, the one resolution
//!   from a row and its option values to the implementation that builds it
//!   ([`NativeEnvVariant`]), and the retired IDs kept as deprecated aliases of a combination.
//!   Every descriptor lookup and construction door resolves through it once.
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
//! The catalog module tree keeps the handle and its capability-gated
//! preview/rollout entry points in `handle`.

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
    NativeFamilyVectorStep,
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
