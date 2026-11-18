//! Private descriptor owner of the native catalog (see the seam map in
//! [`super`]): typed discovery over the registration table — action families,
//! per-environment descriptors, ID/alias/namespace queries — and the
//! registration-closure rule that keeps the registry and the table a
//! one-to-one match. Construction-side policy lives in the sibling
//! `construction` owner.

use std::collections::BTreeMap;

use gymnasium_core::{
    EnvIdentity, EnvSpec, GymnasiumError, GymnasiumResult, ParamSchema, Registry, RenderMode,
};

use super::{NativeEnvCatalog, NativeEnvKind, adapters};
use crate::classic_control;

/// One discrete domain in a native catalog schema.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeDiscreteDomain {
    start: usize,
    n: usize,
}

impl NativeDiscreteDomain {
    /// First value in the half-open discrete domain.
    #[must_use]
    pub const fn start(self) -> usize {
        self.start
    }

    /// Number of values in the discrete domain.
    #[must_use]
    pub const fn n(self) -> usize {
        self.n
    }
}

/// Static per-dimension bounds for a floating-point box schema.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum NativeBoxBounds {
    /// One bound pair applies to every element in the shape.
    Identical {
        /// Inclusive lower bound shared by every element.
        low: f32,
        /// Inclusive upper bound shared by every element.
        high: f32,
    },
    /// One bound pair applies to each flattened element in the shape.
    Independent {
        /// Inclusive lower and upper bounds in flattened element order.
        bounds: &'static [(f32, f32)],
    },
}

impl NativeBoxBounds {
    /// Return the identical bound pair, when this schema uses one.
    #[must_use]
    pub const fn identical(self) -> Option<(f32, f32)> {
        match self {
            Self::Identical { low, high } => Some((low, high)),
            Self::Independent { .. } => None,
        }
    }

    /// Return the independent flattened bound pairs, when this schema uses them.
    #[must_use]
    pub const fn independent(self) -> Option<&'static [(f32, f32)]> {
        match self {
            Self::Identical { .. } => None,
            Self::Independent { bounds } => Some(bounds),
        }
    }
}

/// Static action or observation space schema owned by a native registration.
///
/// Unlike a live [`gymnasium_core::Space`], this value is available during
/// discovery, before construction. Shapes are exact fixed tensor shapes for
/// every catalog environment. Box bounds use inclusive membership, matching
/// [`gymnasium_core::space::BoxSpace`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum NativeSpaceSchema {
    /// A scalar discrete domain with a one-element tensor shape.
    Discrete {
        /// Fixed tensor shape of the discrete space.
        shape: &'static [usize],
        /// First value in the half-open discrete domain.
        start: usize,
        /// Number of values in the discrete domain.
        n: usize,
    },
    /// A fixed-shape f32 box with either identical or per-element bounds.
    Box {
        /// Fixed tensor shape of the floating-point space.
        shape: &'static [usize],
        /// Inclusive bounds associated with flattened elements.
        bounds: NativeBoxBounds,
    },
}

impl NativeSpaceSchema {
    /// Exact fixed tensor shape of this schema.
    #[must_use]
    pub const fn shape(self) -> &'static [usize] {
        match self {
            Self::Discrete { shape, .. } | Self::Box { shape, .. } => shape,
        }
    }

    /// Whether this schema describes a discrete domain.
    #[must_use]
    pub const fn is_discrete(self) -> bool {
        matches!(self, Self::Discrete { .. })
    }

    /// Whether this schema describes a floating-point box.
    #[must_use]
    pub const fn is_box(self) -> bool {
        matches!(self, Self::Box { .. })
    }

    /// Discrete domain, when this schema is discrete.
    #[must_use]
    pub const fn discrete_domain(self) -> Option<NativeDiscreteDomain> {
        match self {
            Self::Discrete { start, n, .. } => Some(NativeDiscreteDomain { start, n }),
            Self::Box { .. } => None,
        }
    }

    /// Floating-point bounds, when this schema is a box.
    #[must_use]
    pub const fn bounds(self) -> Option<NativeBoxBounds> {
        match self {
            Self::Discrete { .. } => None,
            Self::Box { bounds, .. } => Some(bounds),
        }
    }
}

/// Generic capability disposition for one host operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum NativeCapability {
    /// The operation is available in the current feature profile.
    Supported,
    /// The operation is declared but needs the named Cargo feature.
    RequiresFeature {
        /// Cargo feature that enables the operation.
        feature: &'static str,
    },
    /// The operation is deliberately unsupported by this catalog family.
    Unsupported {
        /// Stable explanation for why the operation is unavailable.
        reason: &'static str,
    },
}

impl NativeCapability {
    /// Whether the operation is available now.
    #[must_use]
    pub const fn is_supported(self) -> bool {
        matches!(self, Self::Supported)
    }

    /// Whether the operation is declared for this environment, possibly behind a feature.
    #[must_use]
    pub const fn is_declared(self) -> bool {
        matches!(self, Self::Supported | Self::RequiresFeature { .. })
    }

    /// Cargo feature required before this operation is available.
    #[must_use]
    pub const fn required_feature(self) -> Option<&'static str> {
        match self {
            Self::RequiresFeature { feature } => Some(feature),
            Self::Supported | Self::Unsupported { .. } => None,
        }
    }

    /// Stable reason for an unavailable disposition, if one exists.
    #[must_use]
    pub const fn reason(self) -> Option<&'static str> {
        match self {
            Self::Unsupported { reason } => Some(reason),
            Self::Supported | Self::RequiresFeature { .. } => None,
        }
    }
}

/// Generic host-operation capabilities advertised by one native registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeEnvCapabilities {
    render_modes: &'static [RenderMode],
    render_fps: Option<u32>,
    preview_scalar: NativeCapability,
    preview_vector: NativeCapability,
    recording_scalar: NativeCapability,
    recording_vector: NativeCapability,
    streaming_recording_scalar: NativeCapability,
    streaming_recording_vector: NativeCapability,
    execution_scalar: NativeCapability,
    execution_vector: NativeCapability,
    resident_execution: NativeCapability,
}

impl NativeEnvCapabilities {
    #[expect(
        clippy::too_many_arguments,
        reason = "one const constructor names every capability"
    )]
    pub(super) const fn new(
        render_modes: &'static [RenderMode],
        render_fps: Option<u32>,
        preview_scalar: NativeCapability,
        preview_vector: NativeCapability,
        recording_scalar: NativeCapability,
        recording_vector: NativeCapability,
        streaming_recording_scalar: NativeCapability,
        streaming_recording_vector: NativeCapability,
        execution_scalar: NativeCapability,
        execution_vector: NativeCapability,
        resident_execution: NativeCapability,
    ) -> Self {
        Self {
            render_modes,
            render_fps,
            preview_scalar,
            preview_vector,
            recording_scalar,
            recording_vector,
            streaming_recording_scalar,
            streaming_recording_vector,
            execution_scalar,
            execution_vector,
            resident_execution,
        }
    }

    /// Declared render modes in the same order as the registered [`EnvSpec`].
    #[must_use]
    pub const fn render_modes(self) -> &'static [RenderMode] {
        self.render_modes
    }

    /// Natural playback rate of the registration's default configuration.
    ///
    /// Construction-time parameter overrides can change the cadence. Query the
    /// constructed environment's `render_fps` for its playback rate.
    #[must_use]
    pub const fn render_fps(self) -> Option<u32> {
        self.render_fps
    }

    /// Capability disposition for one requested render mode. `ansi` aliases
    /// the declared text mode for Python parity.
    #[must_use]
    pub fn render_mode(self, mode: &RenderMode) -> NativeCapability {
        if render_mode_declared(self.render_modes, mode) {
            NativeCapability::Supported
        } else {
            NativeCapability::Unsupported {
                reason: "render mode is not declared by the native environment",
            }
        }
    }

    /// Scalar text-preview disposition.
    #[must_use]
    pub const fn preview_scalar(self) -> NativeCapability {
        self.preview_scalar
    }

    /// Vector text-preview disposition.
    #[must_use]
    pub const fn preview_vector(self) -> NativeCapability {
        self.preview_vector
    }

    /// Materialized scalar trajectory-recording disposition.
    #[must_use]
    pub const fn recording_scalar(self) -> NativeCapability {
        self.recording_scalar
    }

    /// Materialized vector trajectory-recording disposition.
    #[must_use]
    pub const fn recording_vector(self) -> NativeCapability {
        self.recording_vector
    }

    /// Streaming scalar trajectory-recording disposition.
    #[must_use]
    pub const fn streaming_recording_scalar(self) -> NativeCapability {
        self.streaming_recording_scalar
    }

    /// Streaming vector trajectory-recording disposition.
    #[must_use]
    pub const fn streaming_recording_vector(self) -> NativeCapability {
        self.streaming_recording_vector
    }

    /// Scalar host-execution disposition.
    #[must_use]
    pub const fn execution_scalar(self) -> NativeCapability {
        self.execution_scalar
    }

    /// Sync-vector host-execution disposition.
    #[must_use]
    pub const fn execution_vector(self) -> NativeCapability {
        self.execution_vector
    }

    /// Resident/device execution disposition. Resident families remain on
    /// their concrete device-aware types, outside this catalog.
    #[must_use]
    pub const fn resident_execution(self) -> NativeCapability {
        self.resident_execution
    }
}

/// Whether `mode` is one of the declared `modes`, with `ansi` accepted as the Python-parity alias
/// of a declared text mode. The one rule behind both the discovery-side
/// [`NativeEnvCapabilities::render_mode`] disposition and the construction-side render preflight,
/// so discovery never advertises a mode construction would refuse, or the reverse.
pub(super) fn render_mode_declared(modes: &[RenderMode], mode: &RenderMode) -> bool {
    modes.contains(mode)
        || (classic_control::is_ansi_alias(mode) && modes.contains(&RenderMode::Text))
}

/// Action family required by a native environment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum NativeActionKind {
    /// The environment accepts discrete action indices.
    Discrete,
    /// The environment accepts continuous floating-point actions.
    Continuous,
}

impl NativeActionKind {
    /// Stable lowercase name of this action family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Discrete => "discrete",
            Self::Continuous => "continuous",
        }
    }
}

const fn action_kind_for_schema(schema: NativeSpaceSchema) -> NativeActionKind {
    match schema {
        NativeSpaceSchema::Discrete { .. } => NativeActionKind::Discrete,
        NativeSpaceSchema::Box { .. } => NativeActionKind::Continuous,
    }
}

/// Borrowed discovery record for one native environment.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct NativeEnvDescriptor<'catalog> {
    spec: &'catalog EnvSpec,
    action_schema: NativeSpaceSchema,
    observation_schema: NativeSpaceSchema,
    capabilities: NativeEnvCapabilities,
    params_schema: ParamSchema,
}

impl<'catalog> NativeEnvDescriptor<'catalog> {
    /// Return the registered spec for this resolved row and option set.
    #[must_use]
    pub const fn spec(self) -> &'catalog EnvSpec {
        self.spec
    }

    /// Return the canonical public ID of this row.
    #[must_use]
    pub fn id(self) -> &'catalog str {
        self.spec.id()
    }

    /// Row ID and resolved option values of this descriptor.
    #[must_use]
    pub const fn identity(self) -> &'catalog EnvIdentity {
        self.spec.identity()
    }

    /// Return the resolved option values for this row.
    #[must_use]
    pub const fn options(self) -> &'catalog BTreeMap<String, String> {
        self.spec.options()
    }

    /// Return the action family required by this row.
    #[must_use]
    pub const fn action_kind(self) -> NativeActionKind {
        action_kind_for_schema(self.action_schema)
    }

    /// Static action-space schema owned by this registration.
    #[must_use]
    pub const fn action_schema(self) -> NativeSpaceSchema {
        self.action_schema
    }

    /// Static observation-space schema owned by this registration.
    #[must_use]
    pub const fn observation_schema(self) -> NativeSpaceSchema {
        self.observation_schema
    }

    /// Generic host-operation capabilities owned by this registration.
    #[must_use]
    pub const fn capabilities(self) -> NativeEnvCapabilities {
        self.capabilities
    }

    /// Parameter schema this row publishes, available before construction.
    ///
    /// Every row has one, including the resident-only rows the erased `make_*`
    /// doors refuse: knowing what a device-resident environment can be
    /// configured with is discovery, not construction.
    #[must_use]
    pub const fn params_schema(self) -> ParamSchema {
        self.params_schema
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

    /// Canonical IDs of rows that ship no host implementation.
    ///
    /// These are discoverable and carry truthful capabilities, but the erased `make_*` doors
    /// refuse them; consumers construct the concrete device-aware type directly.
    #[must_use]
    pub fn resident_only_ids(&self) -> Vec<&str> {
        self.resident_specs.iter().map(EnvSpec::id).collect()
    }

    /// Refuse a resident-only ID at a host construction door.
    ///
    /// Called before the registry lookup so the caller gets the truthful reason rather than
    /// "not registered", which would read as a catalog bug instead of a deliberate boundary.
    pub(super) fn reject_resident_only(&self, id_or_alias: &str) -> GymnasiumResult<()> {
        if self
            .resident_specs
            .iter()
            .any(|spec| spec.id() == id_or_alias)
        {
            return Err(super::unsupported_capability(
                id_or_alias,
                "host construction: this environment ships a device-resident implementation only",
            ));
        }
        Ok(())
    }

    /// Every canonical ID this catalog knows, host-constructible first.
    #[must_use]
    pub fn all_ids(&self) -> Vec<&str> {
        let mut ids = self.ids();
        ids.extend(self.resident_only_ids());
        ids
    }

    /// Public rows whose default combination takes discrete actions.
    #[must_use]
    pub fn discrete_ids(&self) -> Vec<&str> {
        self.ids_of_kind(NativeActionKind::Discrete)
    }

    /// Public rows whose default combination takes continuous actions.
    #[must_use]
    pub fn continuous_ids(&self) -> Vec<&str> {
        self.ids_of_kind(NativeActionKind::Continuous)
    }

    fn ids_of_kind(&self, kind: NativeActionKind) -> Vec<&str> {
        let mut ids = self.ids();
        ids.retain(|id| {
            self.descriptor(id)
                .is_ok_and(|descriptor| descriptor.action_kind() == kind)
        });
        ids
    }

    /// Whether this host row's default combination has the optimized `LaneDynamics` batch
    /// adapter.
    ///
    /// Scalar and sync-vector construction remain available when this is false.
    ///
    /// # Errors
    ///
    /// As [`Self::supports_batch_with_options`] with no options.
    pub fn supports_batch(&self, id_or_alias: &str) -> GymnasiumResult<bool> {
        self.supports_batch_with_options(id_or_alias, &BTreeMap::new())
    }

    /// Whether the combination `options` selects has the optimized `LaneDynamics` batch
    /// adapter.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id_or_alias` is neither a host ID nor an alias
    /// registered in [`Self::registry`] (resident-only rows are not registered) or `options`
    /// names no legal combination, or [`GymnasiumError::RegistrationError`] if the registered
    /// implementation has no catalog adapter, which the registration-closure check at
    /// [`Self::new`] rules out.
    pub fn supports_batch_with_options(
        &self,
        id_or_alias: &str,
        options: &BTreeMap<String, String>,
    ) -> GymnasiumResult<bool> {
        let spec = self.spec_with_options(id_or_alias, options)?;
        let registration =
            adapters::registration_for_identity(spec.identity()).ok_or_else(|| {
                GymnasiumError::RegistrationError(format!(
                    "Native environment '{}' has no typed catalog adapter",
                    spec.id()
                ))
            })?;
        Ok(registration.supports_batch())
    }

    /// Return all registered aliases as alias-to-canonical-ID pairs.
    #[must_use]
    pub fn aliases(&self) -> Vec<(&str, &str)> {
        self.registry.aliases()
    }

    /// The registered spec of a host row's default combination, by row ID or ordinary registered alias.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id_or_alias` does not resolve (see
    /// [`Self::resolve`]; resident-only rows are not registered).
    pub fn spec(&self, id_or_alias: &str) -> GymnasiumResult<&EnvSpec> {
        self.spec_with_options(id_or_alias, &BTreeMap::new())
    }

    /// The registered spec of the implementation a row and its options resolve to.
    ///
    /// # Errors
    ///
    /// Returns the [`Self::resolve`] errors.
    pub fn spec_with_options(
        &self,
        id_or_alias: &str,
        options: &BTreeMap<String, String>,
    ) -> GymnasiumResult<&EnvSpec> {
        let variant = self.resolve(id_or_alias, options)?;
        self.registry.spec_with_identity(variant.identity())
    }

    /// Typed discovery metadata of one row, host or resident-only; for a host row with options,
    /// its default combination's.
    ///
    /// # Errors
    ///
    /// As [`Self::descriptor_with_options`] with no options.
    pub fn descriptor(&self, id_or_alias: &str) -> GymnasiumResult<NativeEnvDescriptor<'_>> {
        self.descriptor_with_options(id_or_alias, &BTreeMap::new())
    }

    /// Typed discovery metadata of the implementation a row and its options resolve to.
    ///
    /// Each combination publishes its implementation's own fixed descriptor; [`Self::descriptor`]
    /// is the default combination's. A resident-only row is matched by its canonical ID only and
    /// declares no options; host rows also resolve ordinary registered aliases.
    ///
    /// # Errors
    ///
    /// Returns the [`Self::resolve`] errors (a resident-only row given any option included), or
    /// [`GymnasiumError::RegistrationError`] if a registered row has no catalog adapter, which
    /// the registration-closure check at [`Self::new`] rules out.
    ///
    /// # Panics
    ///
    /// Panics if a resident-only spec has no resident registration entry. Both are built from
    /// the same table at [`Self::new`], so this does not happen.
    pub fn descriptor_with_options(
        &self,
        id_or_alias: &str,
        options: &BTreeMap<String, String>,
    ) -> GymnasiumResult<NativeEnvDescriptor<'_>> {
        if let Some(spec) = self
            .resident_specs
            .iter()
            .find(|spec| spec.id() == id_or_alias)
        {
            if let Some(name) = options.keys().next() {
                return Err(GymnasiumError::ValueError(format!(
                    "Environment '{id_or_alias}' declares no options; got option '{name}'"
                )));
            }
            let registration = adapters::resident_registration_for_id(spec.id())
                .expect("resident spec ids come from the resident registration table");
            return Ok(NativeEnvDescriptor {
                spec,
                action_schema: registration.action_schema,
                observation_schema: registration.observation_schema,
                capabilities: registration.capabilities,
                params_schema: (registration.params_schema)(),
            });
        }
        let spec = self.spec_with_options(id_or_alias, options)?;
        let Some(registration) = adapters::registration_for_identity(spec.identity()) else {
            return Err(GymnasiumError::RegistrationError(format!(
                "Native environment '{}' is registered but has no typed catalog adapter",
                spec.id()
            )));
        };
        let (action_schema, observation_schema, capabilities) = registration.descriptor_metadata();
        Ok(NativeEnvDescriptor {
            spec,
            action_schema,
            observation_schema,
            capabilities,
            params_schema: (registration.params_schema_fn())(),
        })
    }

    /// Descriptors for every row this catalog knows, including resident-only ones.
    ///
    /// Discovery is deliberately wider than construction: a consumer asking what exists must see
    /// the resident rows and their dispositions, which is exactly what lets it decide to reach for
    /// the typed device-aware constructor instead.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::descriptor`] errors for any listed ID. Every ID comes from
    /// [`Self::all_ids`], so this does not fail in practice.
    pub fn descriptors(&self) -> GymnasiumResult<Vec<NativeEnvDescriptor<'_>>> {
        self.all_ids()
            .into_iter()
            .map(|id| self.descriptor(id))
            .collect()
    }

    /// Descriptors for the rows this catalog can construct on the host.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::descriptor`] errors for any listed ID. Every ID comes from
    /// [`Self::ids`], so this does not fail in practice.
    pub fn host_descriptors(&self) -> GymnasiumResult<Vec<NativeEnvDescriptor<'_>>> {
        self.ids()
            .into_iter()
            .map(|id| self.descriptor(id))
            .collect()
    }

    /// Return the legacy discrete catalog kind of a row's default combination.
    ///
    /// Continuous descriptors intentionally have no `NativeEnvKind`; use
    /// [`Self::descriptor`] to inspect their action family. A row whose default
    /// is continuous (for example `rs/classic_control/cart_pole`) has a kind only
    /// through [`Self::kind_with_options`] with `action=discrete`.
    ///
    /// # Errors
    ///
    /// As [`Self::kind_with_options`] with no options.
    pub fn kind(&self, id_or_alias: &str) -> GymnasiumResult<NativeEnvKind> {
        self.kind_with_options(id_or_alias, &BTreeMap::new())
    }

    /// Return the legacy discrete catalog kind of the combination `options`
    /// selects.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `id_or_alias` is neither a host ID nor an alias
    /// registered in [`Self::registry`] (resident-only rows are not registered) or `options`
    /// names no legal combination, or
    /// [`GymnasiumError::UnsupportedEnvironmentCapability`] if the combination has no legacy
    /// discrete kind (every continuous-action implementation).
    pub fn kind_with_options(
        &self,
        id_or_alias: &str,
        options: &BTreeMap<String, String>,
    ) -> GymnasiumResult<NativeEnvKind> {
        let spec = self.spec_with_options(id_or_alias, options)?;
        NativeEnvKind::all()
            .find(|kind| kind.id() == spec.id() && kind.options() == *spec.options())
            .ok_or_else(|| super::unsupported_capability(spec.id(), "discrete-action catalog kind"))
    }
}

/// Verify that the registration table and the registry it populated are a
/// one-to-one match, so every catalog environment has exactly one
/// spec/action-family/construction owner. A drifting `register` function fails
/// here, at catalog construction, instead of surfacing later as a
/// "registered but unconstructible" environment.
pub(super) fn validate_registration_closure(registry: &Registry) -> GymnasiumResult<()> {
    for registration in adapters::registrations() {
        let identity = registration.identity();
        let id = identity.id();
        let spec = registry.spec_with_identity(&identity).map_err(|error| {
            GymnasiumError::RegistrationError(format!(
                "Native catalog registration '{id}' did not register its option combination: {error}",
            ))
        })?;
        let (action_schema, _, capabilities) = registration.descriptor_metadata();
        if action_kind_for_schema(action_schema) != registration.action_kind() {
            return Err(GymnasiumError::RegistrationError(format!(
                "Native catalog registration '{id}' action schema ({:?}) disagrees with its \
                 construction adapter ({:?})",
                action_kind_for_schema(action_schema),
                registration.action_kind(),
            )));
        }
        if spec.render_modes() != capabilities.render_modes() {
            return Err(GymnasiumError::RegistrationError(format!(
                "Native catalog registration '{id}' render capability modes disagree with its \
                 registered spec",
            )));
        }
    }

    for identity in registry.identities() {
        let id = identity.id();
        if adapters::registration_for_identity(identity).is_none() {
            return Err(GymnasiumError::RegistrationError(format!(
                "Environment '{id}' was registered outside the native catalog registration table",
            )));
        }
    }

    Ok(())
}
