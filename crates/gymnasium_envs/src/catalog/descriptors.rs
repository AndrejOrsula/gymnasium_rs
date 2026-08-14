//! Private descriptor owner of the native catalog (see the seam map in
//! [`super`]): typed discovery over the registration table — action families,
//! per-environment descriptors, ID/alias/namespace queries — and the
//! registration-closure rule that keeps the registry and the table a
//! one-to-one match. Construction-side policy lives in the sibling
//! `construction` owner.

use gymnasium_core::{EnvSpec, GymnasiumError, GymnasiumResult, Registry};

use super::adapters::{action_kind_for_id, adapter_for_id, registration_ids};
use super::{unsupported_capability, NativeEnvCatalog, NativeEnvKind};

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

impl NativeEnvCatalog {
    /// ID namespace that every Rust-native environment ID and alias lives in.
    ///
    /// `EnvSpec::new_rs` enforces the prefix for canonical IDs and aliases, so
    /// an ID under this namespace always belongs to the native registration
    /// owner even when it does not resolve; see [`Self::owns_env_id`].
    pub const ID_NAMESPACE: &'static str = "rs/";

    /// Whether the native registration owner is responsible for `env_id`.
    ///
    /// True when the ID or alias resolves in this catalog, or when it claims
    /// the [`Self::ID_NAMESPACE`] namespace that `EnvSpec::new_rs` reserves
    /// for Rust-native environments. Unresolved `rs/...` IDs stay
    /// native-owned so their diagnostics name the native registry instead of
    /// being routed to a foreign provider.
    #[must_use]
    pub fn owns_env_id(&self, env_id: &str) -> bool {
        self.registry.contains(env_id) || env_id.starts_with(Self::ID_NAMESPACE)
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
}

/// Verify that the registration table and the registry it populated are a
/// one-to-one match, so every catalog environment has exactly one
/// spec/action-family/construction owner. A drifting `register` function fails
/// here, at catalog construction, instead of surfacing later as a
/// "registered but unconstructible" environment.
pub(super) fn validate_registration_closure(registry: &Registry) -> GymnasiumResult<()> {
    for id in registration_ids() {
        let spec = registry.spec(id).map_err(|error| {
            GymnasiumError::RegistrationError(format!(
                "Native catalog registration '{id}' did not register its own canonical ID: {error}",
            ))
        })?;
        if spec.id() != id {
            return Err(GymnasiumError::RegistrationError(format!(
                "Native catalog registration '{id}' resolved to spec '{}' instead of itself",
                spec.id(),
            )));
        }
    }

    for id in registry.ids() {
        if action_kind_for_id(id).is_none() {
            return Err(GymnasiumError::RegistrationError(format!(
                "Environment '{id}' was registered outside the native catalog registration table",
            )));
        }
    }

    Ok(())
}
