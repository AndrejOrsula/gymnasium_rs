//! Unified environment-parameter contract.
//!
//! An environment's *parameters* are the quantities that define its dynamics, reward,
//! termination, and reset distribution: a pendulum's mass and length, a cart-pole's gravity, a
//! mountain car's engine power. This module fixes one representation for them so domain
//! randomization, curriculum and level design, system identification, and offline search all
//! speak to environments through the same surface instead of each growing a private one.
//!
//! The contract has three layers:
//!
//! 1. A [`ParamSchema`] of [`ParamField`] descriptors: names, aliases, value kind, hard domain,
//!    default, a finite default randomization range, a search [`Scale`], and a
//!    [`ParamMutability`] class.
//! 2. A typed per-environment `Params` struct implementing [`EnvParams`], whose canonical
//!    exchange form is a flat `f64` vector in schema order.
//! 3. Three codecs over that vector, all derived from the schema so they cannot disagree: the
//!    flat vector itself, an [`InfoValue::Map`] (partial application, unknown names rejected),
//!    and `key=value` text.
//!
//! # Why `f64` on the host
//!
//! Host parameters are `f64` for parity with Python Gymnasium's own constants. Device-resident
//! environments cast once to `f32` on upload, and the search-facing spaces are `f32` because
//! every existing `BoxSpace` and Python conversion is `f32`. The flat vector is `f64` so that
//! `I64` and `Bool` fields survive a round trip exactly; the codecs enforce that rule rather
//! than trusting callers.
//!
//! # Mutability classes
//!
//! A field is [`ParamMutability::Dynamic`] if and only if changing it leaves the action space,
//! the observation space, every tensor shape, the registered `EnvSpec`, and the render frame
//! rate unchanged. Everything else is [`ParamMutability::Static`] and is fixed at construction.
//! Only `Dynamic` fields may be written between steps, and only `Dynamic` `F64` fields enter a
//! sampler's box space.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::{GymnasiumError, Result, env::InfoValue};

/// Reserved [`crate::ResetOptions`] info key carrying a partial parameter map.
pub const PARAMS_KEY: &str = "params";

/// Reserved [`crate::ResetOptions`] info key pinning the exact initial state for one reset.
pub const INITIAL_STATE_KEY: &str = "initial_state";

/// Reserved [`crate::ResetOptions`] info key echoed verbatim into the reset [`crate::Info`].
pub const TAG_KEY: &str = "tag";

/// Reserved step-[`crate::Info`] key reporting goal attainment on the terminating step.
pub const IS_SUCCESS_KEY: &str = "is_success";

/// The two halves of a level map: the parameter writes and the initial state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SplitLevel {
    /// Parameter writes, ready for the reserved `params` reset key.
    pub params: BTreeMap<String, InfoValue>,
    /// The initial state in level-schema order, ready for the reserved `initial_state` key, or
    /// `None` when the level names no state components.
    pub initial_state: Option<Vec<f64>>,
}

impl SplitLevel {
    /// Encode this level using the existing parameter and initial-state reset keys.
    ///
    /// Typically follows [`ParamSchema::split_level_map`]. Empty parameters and an absent state
    /// are omitted, so an empty level gives ordinary empty options. An explicit `Some` state,
    /// including an empty vector, is preserved for provider validation. This conversion adds
    /// no seed or tag and does not validate a provider's coupled parameter/state constraints.
    /// Attach provenance with [`crate::ResetOptions::with_tag`] and seed deliberately afterward.
    #[must_use]
    pub fn into_reset_options(self) -> crate::ResetOptions {
        let mut options = crate::ResetOptions::new();
        if !self.params.is_empty() {
            options = options.with_params(self.params);
        }
        if let Some(state) = self.initial_state {
            options = options.with_initial_state(state);
        }
        options
    }
}

/// Name prefix marking a level-schema field as an initial-state component rather than a
/// parameter. `init_theta` is the initial angle; `theta` would be a physics parameter.
pub const INIT_PREFIX: &str = "init_";

/// How an optimiser should traverse a field's range.
///
/// [`Scale::Log`] declares that the field is naturally searched in log space (an engine power, a
/// drag coefficient); it requires a strictly positive domain.
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum Scale {
    /// Traverse the range linearly.
    #[default]
    Linear,
    /// Traverse the range logarithmically; the domain must be strictly positive.
    Log,
}

impl Scale {
    /// The lowercase token used by the text codec and by the atune search-space DSL.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Log => "log",
        }
    }
}

/// The value kind a field carries, independent of the `f64` transport.
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum ParamKind {
    /// A real-valued field.
    #[default]
    F64,
    /// An integer-valued field; transported values must be integral and exactly representable.
    I64,
    /// A boolean field; transported values must be exactly `0.0` or `1.0`.
    Bool,
}

impl ParamKind {
    /// The lowercase token used by the text codec and by schema listings.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::I64 => "i64",
            Self::Bool => "bool",
        }
    }
}

/// When a field may be written.
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum ParamMutability {
    /// Writable at any time; changing it leaves spaces, shapes, `EnvSpec`, and `render_fps` alone.
    #[default]
    Dynamic,
    /// Fixed at construction; changing it would change a space, a shape, or a published spec.
    Static,
}

impl ParamMutability {
    /// Whether the field may be written after construction.
    #[must_use]
    pub const fn is_dynamic(self) -> bool {
        matches!(self, Self::Dynamic)
    }

    /// The lowercase token used by schema listings.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dynamic => "dynamic",
            Self::Static => "static",
        }
    }
}

/// One declared parameter.
///
/// Construct with [`ParamField::new`] and refine with the `const` builder methods, so an
/// environment's schema can be a `const` item:
///
/// ```
/// use gymnasium_core::env::{ParamField, ParamKind, ParamMutability, ParamSchema, Scale};
///
/// const FIELDS: &[ParamField] = &[
///     ParamField::new("gravity", ParamKind::F64, 10.0, (0.1, 100.0))
///         .with_aliases(&["g"])
///         .with_default_range(5.0, 15.0)
///         .with_scale(Scale::Log),
///     ParamField::new("sutton_barto_reward", ParamKind::Bool, 0.0, (0.0, 1.0))
///         .with_mutability(ParamMutability::Dynamic),
/// ];
/// const SCHEMA: ParamSchema = ParamSchema::new(FIELDS);
/// assert!(SCHEMA.validate_schema().is_ok());
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamField {
    /// Canonical name: dot-free `snake_case`, unique within the schema.
    pub name: &'static str,
    /// Input-only alternative names (Gymnasium spellings such as `g` or `m`).
    pub aliases: &'static [&'static str],
    /// The value kind carried by the `f64` transport.
    pub kind: ParamKind,
    /// Whether the field may be written after construction.
    pub mutability: ParamMutability,
    /// How an optimiser should traverse the range.
    pub scale: Scale,
    /// Inclusive hard domain; a value outside it is rejected, never clamped.
    pub domain: (f64, f64),
    /// The Gymnasium-parity default.
    pub default: f64,
    /// Finite inclusive range a sampler draws from by default; within [`ParamField::domain`].
    pub default_range: (f64, f64),
    /// One-line human description.
    pub doc: &'static str,
}

impl ParamField {
    /// Declare a `Dynamic`, `Linear` field whose default randomization range is its domain.
    #[must_use]
    pub const fn new(
        name: &'static str,
        kind: ParamKind,
        default: f64,
        domain: (f64, f64),
    ) -> Self {
        Self {
            name,
            aliases: &[],
            kind,
            mutability: ParamMutability::Dynamic,
            scale: Scale::Linear,
            domain,
            default,
            default_range: domain,
            doc: "",
        }
    }

    /// Attach input-only alternative names.
    #[must_use]
    pub const fn with_aliases(mut self, aliases: &'static [&'static str]) -> Self {
        self.aliases = aliases;
        self
    }

    /// Set the mutability class.
    #[must_use]
    pub const fn with_mutability(mut self, mutability: ParamMutability) -> Self {
        self.mutability = mutability;
        self
    }

    /// Set the search scale.
    #[must_use]
    pub const fn with_scale(mut self, scale: Scale) -> Self {
        self.scale = scale;
        self
    }

    /// Set the finite default randomization range.
    #[must_use]
    pub const fn with_default_range(mut self, low: f64, high: f64) -> Self {
        self.default_range = (low, high);
        self
    }

    /// Attach the one-line description.
    #[must_use]
    pub const fn with_doc(mut self, doc: &'static str) -> Self {
        self.doc = doc;
        self
    }

    /// Whether `name` matches this field's canonical name or one of its aliases.
    #[must_use]
    pub fn matches(&self, name: &str) -> bool {
        self.name == name || self.aliases.contains(&name)
    }

    /// Shared declaration checks for schema owners and field-derived default samplers.
    pub(crate) fn validate_definition(&self) -> Result<()> {
        let (low, high) = self.domain;
        if !(low.is_finite() && high.is_finite()) || low > high {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "parameter `{}` has an invalid domain [{low}, {high}]",
                self.name
            )));
        }
        if matches!(self.scale, Scale::Log) && low <= 0.0 {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "parameter `{}` is log-scaled and needs a strictly positive domain, got [{low}, {high}]",
                self.name
            )));
        }
        if matches!(self.kind, ParamKind::Bool) && (low != 0.0 || high != 1.0) {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "parameter `{}` is a bool field and needs domain [0, 1], got [{low}, {high}]",
                self.name
            )));
        }
        self.check(self.default).map_err(|error| {
            GymnasiumError::InvalidConfigError(format!(
                "parameter `{}` has an invalid default: {error}",
                self.name
            ))
        })?;
        let (range_low, range_high) = self.default_range;
        if !(range_low.is_finite() && range_high.is_finite()) || range_low > range_high {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "parameter `{}` has an invalid default range [{range_low}, {range_high}]",
                self.name
            )));
        }
        if range_low < low || range_high > high {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "parameter `{}` has a default range [{range_low}, {range_high}] outside its domain [{low}, {high}]",
                self.name
            )));
        }
        Ok(())
    }

    /// Encode a validated `f64` as the [`InfoValue`] variant matching this field's kind.
    #[must_use]
    pub fn encode(&self, value: f64) -> InfoValue {
        match self.kind {
            ParamKind::F64 => InfoValue::F64(value),
            ParamKind::I64 => InfoValue::I64(value as i64),
            ParamKind::Bool => InfoValue::Bool(value != 0.0),
        }
    }

    /// Decode an [`InfoValue`] into this field's `f64` transport, enforcing the exactness rule.
    ///
    /// `F64` payloads are accepted for `I64` and `Bool` fields only when they are exactly
    /// representable in the target kind, so an optimiser that only speaks `f64` needs no shim
    /// while a lossy value is still refused.
    pub fn decode(&self, value: &InfoValue) -> Result<f64> {
        let raw = match value {
            InfoValue::F64(v) => *v,
            InfoValue::I64(v) => *v as f64,
            InfoValue::U64(v) => *v as f64,
            InfoValue::Bool(v) => f64::from(u8::from(*v)),
            other => {
                return Err(GymnasiumError::ValueError(format!(
                    "parameter `{}` expects a {} value, got {other:?}",
                    self.name,
                    self.kind.as_str()
                )));
            }
        };
        self.check(raw)?;
        if matches!(self.kind, ParamKind::I64) {
            let exact = match value {
                InfoValue::I64(original) => raw as i64 == *original,
                InfoValue::U64(original) => raw as u64 == *original,
                _ => true,
            };
            if !exact {
                return Err(GymnasiumError::ValueError(format!(
                    "parameter `{}` loses integer precision in f64 transport",
                    self.name
                )));
            }
        }
        Ok(raw)
    }

    /// Validate one `f64` against this field's kind and hard domain.
    pub fn check(&self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(GymnasiumError::ValueError(format!(
                "parameter `{}` must be finite, got {value}",
                self.name
            )));
        }
        match self.kind {
            ParamKind::F64 => {}
            ParamKind::I64 => {
                // i64::MAX rounds up to 2^63 as f64; a saturating cast round trip alone
                // would therefore admit that out-of-range value.
                if !(i64::MIN as f64..-(i64::MIN as f64)).contains(&value)
                    || value.fract() != 0.0
                    || value as i64 as f64 != value
                {
                    return Err(GymnasiumError::ValueError(format!(
                        "parameter `{}` is an i64 field and needs an exactly representable integer, got {value}",
                        self.name
                    )));
                }
            }
            ParamKind::Bool => {
                if value != 0.0 && value != 1.0 {
                    return Err(GymnasiumError::ValueError(format!(
                        "parameter `{}` is a bool field and accepts only 0 or 1, got {value}",
                        self.name
                    )));
                }
            }
        }
        let (low, high) = self.domain;
        if value < low || value > high {
            return Err(GymnasiumError::ValueError(format!(
                "parameter `{}` is outside its domain [{low}, {high}]: {value}",
                self.name
            )));
        }
        Ok(())
    }

    /// Render this field's value using the literal grammar the text codec parses.
    #[must_use]
    pub fn format(&self, value: f64) -> String {
        match self.kind {
            ParamKind::F64 => format_f64(value),
            ParamKind::I64 => format!("{}", value as i64),
            ParamKind::Bool => if value == 0.0 { "false" } else { "true" }.to_string(),
        }
    }

    /// Parse one literal in the grammar [`ParamField::format`] emits.
    pub fn parse(&self, text: &str) -> Result<f64> {
        let text = text.trim();
        let raw = match self.kind {
            ParamKind::Bool => match text {
                "true" => 1.0,
                "false" => 0.0,
                other => other.parse::<f64>().map_err(|_| {
                    GymnasiumError::ValueError(format!(
                        "parameter `{}` expects `true`, `false`, 0, or 1, got `{other}`",
                        self.name
                    ))
                })?,
            },
            _ => text.parse::<f64>().map_err(|_| {
                GymnasiumError::ValueError(format!(
                    "parameter `{}` expects a {} literal, got `{text}`",
                    self.name,
                    self.kind.as_str()
                ))
            })?,
        };
        self.check(raw)?;
        if matches!(self.kind, ParamKind::I64) && !decimal_matches_i64(text, raw as i64) {
            return Err(GymnasiumError::ValueError(format!(
                "parameter `{}` needs an exactly representable i64 literal, got `{text}`",
                self.name
            )));
        }
        Ok(raw)
    }
}

/// Compare the original decimal to the admitted integer, without another floating-point
/// rounding. The caller has already checked the float grammar and the i64 range. Canonical
/// significant digits and decimal exponents preserve integral decimal/scientific syntax.
fn decimal_matches_i64(text: &str, value: i64) -> bool {
    let negative = text.starts_with('-');
    let unsigned = text.trim_start_matches(['+', '-']);
    let (mantissa, exponent) = unsigned.split_once(['e', 'E']).unwrap_or((unsigned, "0"));
    let fractional_digits = mantissa
        .split_once('.')
        .map_or(0, |(_, fraction)| fraction.len());
    let digits = mantissa.replace('.', "");
    let digits = digits.trim_start_matches('0');
    if digits.is_empty() {
        return value == 0;
    }
    if negative != (value < 0) || value == 0 {
        return false;
    }
    let significant = digits.trim_end_matches('0');
    let Ok(exponent) = exponent.parse::<i128>() else {
        return false;
    };
    let Some(exponent) = exponent
        .checked_sub(fractional_digits as i128)
        .and_then(|exponent| exponent.checked_add((digits.len() - significant.len()) as i128))
    else {
        return false;
    };
    let expected = value.to_string();
    let expected = expected.trim_start_matches('-');
    let expected_significant = expected.trim_end_matches('0');
    significant == expected_significant
        && exponent == (expected.len() - expected_significant.len()) as i128
}

/// Render an `f64` so that parsing the result yields the same value.
fn format_f64(value: f64) -> String {
    let mut rendered = format!("{value}");
    if rendered.parse::<f64>() != Ok(value) {
        rendered = format!("{value:?}");
    }
    rendered
}

/// An ordered, `const`-constructible set of [`ParamField`] descriptors.
///
/// Schema order is the canonical order of the flat `f64` vector, of the text codec's output, and
/// of the search-space axes. It is part of the environment's published contract.
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamSchema {
    fields: &'static [ParamField],
}

impl ParamSchema {
    /// Declare a schema from a `const` field slice.
    #[must_use]
    pub const fn new(fields: &'static [ParamField]) -> Self {
        Self { fields }
    }

    /// The declared fields in schema order.
    #[must_use]
    pub const fn fields(&self) -> &'static [ParamField] {
        self.fields
    }

    /// Number of declared fields, which is the length of the flat `f64` vector.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.fields.len()
    }

    /// Whether the schema declares no fields.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Resolve a canonical name or an alias to its index in schema order.
    #[must_use]
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|field| field.matches(name))
    }

    /// The `BoxSpace<f32>` an optimiser or adversary searches over this schema.
    ///
    /// Only `Dynamic` `F64` fields are included, in schema order, bounded by their default
    /// ranges. `Static` fields are excluded because writing one is refused, and `I64`/`Bool`
    /// fields are excluded because a box is a continuous surface and rounding a sampled real
    /// into a discrete field is a decision this schema will not make silently; those fields stay
    /// reachable through the map codec.
    ///
    /// The bound is the DEFAULT range, not the hard domain: the domain says what the environment
    /// will accept, the default range says what is worth searching, and an optimiser handed the
    /// domain would spend its budget on worlds nobody wants.
    ///
    /// Each bound is rounded inward to `f32`, so every point of the box, widened back to `f64`,
    /// lies inside the default range. Rounding to nearest could put a corner such as `PI` one
    /// `f32` step outside a domain that ends at the default range.
    /// A range narrower than one `f32` step contains no `f32`; it is published as the single
    /// nearest point, which widened back may lie that one step outside the range.
    pub fn box_space(&self) -> Result<crate::space::BoxSpace<f32>> {
        let bounds: Vec<(f32, f32)> = self
            .searchable_fields()
            .map(|field| {
                let (low, high) = field.default_range;
                let mut low_f32 = low as f32;
                if f64::from(low_f32) < low {
                    low_f32 = low_f32.next_up();
                }
                let mut high_f32 = high as f32;
                if f64::from(high_f32) > high {
                    high_f32 = high_f32.next_down();
                }
                if low_f32 > high_f32 {
                    // Narrower than one f32 step (a pinned `low == high` field, say): no f32 lies
                    // inside, so publish the nearest single point rather than crossed bounds.
                    let point = (low + (high - low) / 2.0) as f32;
                    (point, point)
                } else {
                    (low_f32, high_f32)
                }
            })
            .collect();
        crate::space::BoxSpace::new_independent_bounds(vec![bounds.len()], bounds)
    }

    /// The fields [`Self::box_space`] covers, in schema order.
    pub fn searchable_fields(&self) -> impl Iterator<Item = &'static ParamField> + '_ {
        self.fields
            .iter()
            .filter(|field| matches!(field.kind, ParamKind::F64) && field.mutability.is_dynamic())
    }

    /// The names [`Self::box_space`] covers, in the same order as its dimensions.
    #[must_use]
    pub fn searchable_names(&self) -> Vec<&'static str> {
        self.searchable_fields().map(|field| field.name).collect()
    }

    /// Split a level map into the parameter writes and the initial state it carries.
    ///
    /// A "level" is the dynamic parameters plus an optional initial state. The two halves
    /// travel together in one map, because that is what an optimiser assigns and what a
    /// recorded trial replays, but they enter the environment through different reset keys. A
    /// field whose name starts with [`INIT_PREFIX`] is a state component; everything else is a
    /// parameter.
    ///
    /// The state components are returned in level-schema order, and either all or none must be
    /// present: a partly specified initial state has no meaning, because the environment would
    /// have to invent the rest and the caller would not know which half it got.
    pub fn split_level_map(&self, map: &BTreeMap<String, InfoValue>) -> Result<SplitLevel> {
        let init_names: Vec<&'static str> = self
            .fields
            .iter()
            .map(|field| field.name)
            .filter(|name| name.starts_with(INIT_PREFIX))
            .collect();

        let mut params = BTreeMap::new();
        let mut init: BTreeMap<&'static str, f64> = BTreeMap::new();
        for (name, value) in map {
            match self.field(name) {
                Some(field) if field.name.starts_with(INIT_PREFIX) => {
                    init.insert(field.name, field.decode(value)?);
                }
                Some(field) => {
                    params.insert(field.name.to_string(), value.clone());
                }
                None => {
                    return Err(GymnasiumError::ValueError(format!(
                        "unknown parameter `{name}` for this level schema"
                    )));
                }
            }
        }

        if init.is_empty() {
            return Ok(SplitLevel {
                params,
                initial_state: None,
            });
        }
        if init.len() != init_names.len() {
            let missing: Vec<&str> = init_names
                .iter()
                .filter(|name| !init.contains_key(*name))
                .copied()
                .collect();
            return Err(GymnasiumError::ValueError(format!(
                "a level's initial state must be given in full or not at all; missing {missing:?}"
            )));
        }
        let values = init_names
            .iter()
            .map(|name| init[name])
            .collect::<Vec<f64>>();
        Ok(SplitLevel {
            params,
            initial_state: Some(values),
        })
    }

    /// Resolve a canonical name or an alias to its descriptor.
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&'static ParamField> {
        self.index_of(name).map(|index| &self.fields[index])
    }

    /// The canonical names in schema order, for error messages and listings.
    #[must_use]
    pub fn names(&self) -> Vec<&'static str> {
        self.fields.iter().map(|field| field.name).collect()
    }

    /// The flat vector of Gymnasium-parity defaults, in schema order.
    #[must_use]
    pub fn default_values(&self) -> Vec<f64> {
        self.fields.iter().map(|field| field.default).collect()
    }

    /// Indices of the fields a sampler or an adversary may write between steps.
    #[must_use]
    pub fn dynamic_indices(&self) -> Vec<usize> {
        self.fields
            .iter()
            .enumerate()
            .filter(|(_, field)| field.mutability.is_dynamic())
            .map(|(index, _)| index)
            .collect()
    }

    /// Indices of the fields that form a box search space: `Dynamic` and `F64`.
    ///
    /// `I64` and `Bool` fields are deliberately excluded; they are reached through the map codec,
    /// because a box space over them has no well-defined geometry.
    #[must_use]
    pub fn searchable_indices(&self) -> Vec<usize> {
        self.fields
            .iter()
            .enumerate()
            .filter(|(_, field)| {
                field.mutability.is_dynamic() && matches!(field.kind, ParamKind::F64)
            })
            .map(|(index, _)| index)
            .collect()
    }

    /// Check the schema's own well-formedness.
    ///
    /// Environments pin this in a test so a malformed declaration fails at the owner rather than
    /// at a decode site: unique dot-free `snake_case` names and aliases, defaults inside their
    /// domain, default ranges inside their domain and correctly ordered, positive domains for
    /// `Log` fields, and exact defaults for `I64` and `Bool` fields.
    pub fn validate_schema(&self) -> Result<()> {
        let mut seen: Vec<&str> = Vec::with_capacity(self.fields.len());
        for field in self.fields {
            for name in std::iter::once(field.name).chain(field.aliases.iter().copied()) {
                if name.is_empty() {
                    return Err(GymnasiumError::InvalidConfigError(
                        "parameter schema declares an empty name".to_string(),
                    ));
                }
                if !name
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
                {
                    return Err(GymnasiumError::InvalidConfigError(format!(
                        "parameter name `{name}` must be dot-free lowercase snake_case"
                    )));
                }
                if seen.contains(&name) {
                    return Err(GymnasiumError::InvalidConfigError(format!(
                        "parameter name `{name}` is declared twice"
                    )));
                }
                seen.push(name);
            }

            field.validate_definition()?;
        }
        Ok(())
    }

    /// Validate a flat vector: length, per-field kind, and per-field domain.
    ///
    /// Cross-field constraints are not expressible per field and belong to
    /// [`EnvParams::validate`].
    pub fn check_values(&self, values: &[f64]) -> Result<()> {
        if values.len() != self.fields.len() {
            return Err(GymnasiumError::ValueError(format!(
                "parameter vector has {} values but schema declares {} fields {:?}",
                values.len(),
                self.fields.len(),
                self.names()
            )));
        }
        for (field, value) in self.fields.iter().zip(values) {
            field.check(*value)?;
        }
        Ok(())
    }

    /// Encode a validated flat vector as a full map, one entry per field.
    #[must_use]
    pub fn values_to_map(&self, values: &[f64]) -> BTreeMap<String, InfoValue> {
        self.fields
            .iter()
            .zip(values)
            .map(|(field, value)| (field.name.to_string(), field.encode(*value)))
            .collect()
    }

    /// Encode only the entries that differ from the schema default.
    #[must_use]
    pub fn values_to_non_default_map(&self, values: &[f64]) -> BTreeMap<String, InfoValue> {
        self.fields
            .iter()
            .zip(values)
            .filter(|(field, value)| **value != field.default)
            .map(|(field, value)| (field.name.to_string(), field.encode(*value)))
            .collect()
    }

    /// Apply a partial map onto a flat vector in place.
    ///
    /// Unknown names are rejected with the schema listed, because a silently ignored parameter is
    /// the failure mode this contract exists to prevent. `require_dynamic` refuses writes to
    /// `Static` fields, which is what the between-step and reset-time doors pass.
    /// Any error leaves `values` unchanged. Aliases assigning the same field retain map iteration
    /// order (last assignment wins); cross-field validation still belongs to [`EnvParams`].
    pub fn apply_map(
        &self,
        values: &mut [f64],
        map: &BTreeMap<String, InfoValue>,
        require_dynamic: bool,
    ) -> Result<()> {
        if values.len() != self.fields.len() {
            return Err(GymnasiumError::ValueError(format!(
                "parameter vector has {} values but schema declares {} fields",
                values.len(),
                self.fields.len()
            )));
        }
        let mut staged = values.to_vec();
        for (name, value) in map {
            let index = self.index_of(name).ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "unknown parameter `{name}`; this environment declares {:?}",
                    self.names()
                ))
            })?;
            let field = &self.fields[index];
            if require_dynamic && !field.mutability.is_dynamic() {
                return Err(GymnasiumError::ValueError(format!(
                    "parameter `{}` is static and is fixed at construction",
                    field.name
                )));
            }
            staged[index] = field.decode(value)?;
        }
        values.copy_from_slice(&staged);
        Ok(())
    }

    /// Render a validated flat vector as `name=value` pairs joined by `,`, in schema order.
    #[must_use]
    pub fn values_to_text(&self, values: &[f64]) -> String {
        let mut text = String::new();
        for (index, (field, value)) in self.fields.iter().zip(values).enumerate() {
            if index > 0 {
                text.push(',');
            }
            let _ = write!(text, "{}={}", field.name, field.format(*value));
        }
        text
    }

    /// Parse `name=value` pairs, separated by `,` or whitespace, onto a flat vector in place.
    ///
    /// Any error leaves `values` unchanged. Repeated names and aliases retain text assignment
    /// order (last assignment wins); cross-field validation still belongs to [`EnvParams`].
    pub fn apply_text(&self, values: &mut [f64], text: &str, require_dynamic: bool) -> Result<()> {
        if values.len() != self.fields.len() {
            return Err(GymnasiumError::ValueError(format!(
                "parameter vector has {} values but schema declares {} fields",
                values.len(),
                self.fields.len()
            )));
        }
        let mut staged = values.to_vec();
        for item in text
            .split([',', ' ', '\t', '\n'])
            .map(str::trim)
            .filter(|item| !item.is_empty())
        {
            let (name, literal) = item.split_once('=').ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "parameter assignment `{item}` is not in `name=value` form"
                ))
            })?;
            let name = name.trim();
            let index = self.index_of(name).ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "unknown parameter `{name}`; this environment declares {:?}",
                    self.names()
                ))
            })?;
            let field = &self.fields[index];
            if require_dynamic && !field.mutability.is_dynamic() {
                return Err(GymnasiumError::ValueError(format!(
                    "parameter `{}` is static and is fixed at construction",
                    field.name
                )));
            }
            staged[index] = field.parse(literal)?;
        }
        values.copy_from_slice(&staged);
        Ok(())
    }
}

/// The decoded, reserved content of a native scalar [`crate::ResetOptions`].
///
/// Produced by [`crate::ResetOptions::native_scalar_reset`]. Every field is optional and absent
/// means "unchanged": absent `params` keeps the environment's sticky parameters, absent
/// `initial_state` draws from the reset distribution, absent `tag` emits no provenance tag.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NativeResetRequest<'a> {
    /// Reseed the environment's RNG for this reset only.
    pub seed: Option<u64>,
    /// A partial parameter map to apply before drawing the initial state.
    pub params: Option<&'a BTreeMap<String, InfoValue>>,
    /// An exact initial state to install instead of drawing one.
    pub initial_state: Option<Vec<f64>>,
    /// An opaque label echoed verbatim into the reset info.
    pub tag: Option<&'a str>,
}

impl<'a> NativeResetRequest<'a> {
    /// Whether this request asks for nothing beyond the ordinary reset.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.seed.is_none()
            && self.params.is_none()
            && self.initial_state.is_none()
            && self.tag.is_none()
    }

    /// Decode the reserved keys out of a reset-options info map.
    ///
    /// The three reserved keys are the whole vocabulary; any other key is unsupported and is
    /// reported through [`GymnasiumError::UnsupportedResetOptions`] so an environment cannot
    /// silently ignore a caller's request.
    pub fn decode(seed: Option<u64>, info: &'a BTreeMap<String, InfoValue>) -> Result<Self> {
        Self::decode_inner(seed, info, true)
    }

    /// Decode only the reserved fields while leaving provider-specific keys opaque.
    ///
    /// Randomization wrappers use this after the wrapped provider's own preflight hook has
    /// accepted the complete options map. That preserves a provider's custom reset vocabulary
    /// when it is combined with the generic `params`, `initial_state`, or `tag` fields; native
    /// environments still use [`Self::decode`] and reject unknown keys themselves.
    pub(crate) fn decode_reserved(
        seed: Option<u64>,
        info: &'a BTreeMap<String, InfoValue>,
    ) -> Result<Self> {
        Self::decode_inner(seed, info, false)
    }

    fn decode_inner(
        seed: Option<u64>,
        info: &'a BTreeMap<String, InfoValue>,
        reject_unknown: bool,
    ) -> Result<Self> {
        if reject_unknown {
            let unsupported: Vec<String> = info
                .keys()
                .filter(|key| !matches!(key.as_str(), PARAMS_KEY | INITIAL_STATE_KEY | TAG_KEY))
                .cloned()
                .collect();
            if !unsupported.is_empty() {
                return Err(GymnasiumError::UnsupportedResetOptions {
                    seed_requested: seed.is_some(),
                    info_keys: unsupported,
                });
            }
        }

        let params = match info.get(PARAMS_KEY) {
            None => None,
            Some(InfoValue::Map(map)) => Some(map),
            Some(other) => {
                return Err(GymnasiumError::ValueError(format!(
                    "reset option `{PARAMS_KEY}` must be a map of parameter names to values, got {other:?}"
                )));
            }
        };

        let initial_state = match info.get(INITIAL_STATE_KEY) {
            None => None,
            Some(InfoValue::List(items)) => Some(
                items
                    .iter()
                    .map(|item| match item {
                        InfoValue::F64(value) => Ok(*value),
                        InfoValue::I64(value) => Ok(*value as f64),
                        InfoValue::U64(value) => Ok(*value as f64),
                        other => Err(GymnasiumError::ValueError(format!(
                            "reset option `{INITIAL_STATE_KEY}` must contain only numbers, got {other:?}"
                        ))),
                    })
                    .collect::<Result<Vec<f64>>>()?,
            ),
            Some(other) => {
                return Err(GymnasiumError::ValueError(format!(
                    "reset option `{INITIAL_STATE_KEY}` must be a list of numbers, got {other:?}"
                )))
            }
        };

        let tag = match info.get(TAG_KEY) {
            None => None,
            Some(InfoValue::String(tag)) => Some(tag.as_str()),
            Some(other) => {
                return Err(GymnasiumError::ValueError(format!(
                    "reset option `{TAG_KEY}` must be a string, got {other:?}"
                )));
            }
        };

        Ok(Self {
            seed,
            params,
            initial_state,
            tag,
        })
    }
}

/// A typed environment parameter set.
///
/// Implementors declare a schema and the flat-vector conversion; every codec, provenance map, and
/// search-space projection is derived from those two so they cannot drift apart. Implementors
/// override [`EnvParams::validate`] when a constraint spans more than one field, for example
/// `reset_low < reset_high`, which no per-field domain can express.
pub trait EnvParams: Clone + Sized {
    /// The declared schema; identical for every instance of this type.
    fn schema() -> ParamSchema;

    /// The Gymnasium-parity defaults.
    fn defaults() -> Self;

    /// This instance as a flat `f64` vector in schema order.
    fn to_values(&self) -> Vec<f64>;

    /// Rebuild from a flat `f64` vector in schema order.
    ///
    /// Implementors may assume the vector already passed [`ParamSchema::check_values`]; callers
    /// should prefer [`EnvParams::from_values_checked`], which enforces that plus
    /// [`EnvParams::validate`].
    fn from_values(values: &[f64]) -> Result<Self>;

    /// Check constraints that span more than one field. Per-field domains are checked by the
    /// schema and must not be repeated here.
    fn validate(&self) -> Result<()> {
        Ok(())
    }

    /// The level schema: the searchable parameters plus one field per initial-state component.
    ///
    /// A level is what an environment designer proposes and what a replay pins: the world's
    /// parameters together with the exact state the episode starts from. The default is the
    /// parameter schema alone, which is right for an environment whose initial state is not
    /// worth designing; an environment that publishes initial-state fields names them with the
    /// [`INIT_PREFIX`] and lists them after the parameters.
    fn level_schema() -> ParamSchema {
        Self::schema()
    }

    /// Rebuild from a flat vector, enforcing per-field and cross-field validity.
    fn from_values_checked(values: &[f64]) -> Result<Self> {
        Self::schema().check_values(values)?;
        let params = Self::from_values(values)?;
        params.validate()?;
        Ok(params)
    }

    /// The flat vector in the `f32` precision a GPU-resident tier uses.
    ///
    /// Host parameters are `f64` for parity with the scalar environments, and this is the single
    /// narrowing point: a resident environment uploads exactly these values and nothing else
    /// converts on the way.
    fn to_f32_values(&self) -> Vec<f32> {
        self.to_values()
            .into_iter()
            .map(|value| value as f32)
            .collect()
    }

    /// Whether every field equals its schema default.
    fn is_default(&self) -> bool {
        self.to_values() == Self::schema().default_values()
    }

    /// This instance as a full map, one entry per field.
    fn to_map(&self) -> BTreeMap<String, InfoValue> {
        Self::schema().values_to_map(&self.to_values())
    }

    /// Only the entries that differ from the schema default.
    ///
    /// This is the reset-provenance form: an environment left at its defaults emits nothing.
    fn to_non_default_map(&self) -> BTreeMap<String, InfoValue> {
        Self::schema().values_to_non_default_map(&self.to_values())
    }

    /// Apply a partial map, rejecting unknown names and, when `require_dynamic`, static writes.
    fn apply_map(
        &mut self,
        map: &BTreeMap<String, InfoValue>,
        require_dynamic: bool,
    ) -> Result<()> {
        let mut values = self.to_values();
        Self::schema().apply_map(&mut values, map, require_dynamic)?;
        *self = Self::from_values_checked(&values)?;
        Ok(())
    }

    /// This instance as `name=value` text in schema order.
    fn to_text(&self) -> String {
        Self::schema().values_to_text(&self.to_values())
    }

    /// Apply `name=value` text, rejecting unknown names and, when `require_dynamic`, static writes.
    fn apply_text(&mut self, text: &str, require_dynamic: bool) -> Result<()> {
        let mut values = self.to_values();
        Self::schema().apply_text(&mut values, text, require_dynamic)?;
        *self = Self::from_values_checked(&values)?;
        Ok(())
    }
}

/// An environment whose parameters are readable and writable through the shared contract.
///
/// This is the door every parameter consumer uses: a domain-randomization wrapper, a curriculum
/// or level-design driver, a system-identification loop, and the Python and command-line
/// surfaces. It is deliberately separate from [`crate::Env`] so environments that have no
/// parameters, and wrappers that do not care about them, are unaffected.
///
/// # Contract
///
/// - [`ParameterizedEnv::set_params`] may be called at any time, including between steps. It
///   must not touch the environment's state, its spaces, or its random number generator; a
///   change takes effect on the next step, or on the next reset for fields that only the reset
///   distribution reads. This is what makes an adversary able to retarget a live environment
///   without perturbing the trajectory it is scoring.
/// - Parameters are **sticky**: a value set once survives every later reset until it is changed
///   again. Resets do not restore defaults.
/// - Implementations reject a value outside its declared domain and never clamp it, because a
///   clamped parameter silently reports a level the caller did not ask for.
/// - `Static` fields are refused by [`ParameterizedEnv::set_params`]; they are construction-time
///   only.
pub trait ParameterizedEnv {
    /// The typed parameter set this environment owns.
    type Params: EnvParams;

    /// The environment's current parameters.
    fn params(&self) -> &Self::Params;

    /// Validate without changing parameters, state, spaces, or randomness.
    /// Override for additional instance constraints. Preflight cannot guarantee a
    /// third-party provider's later commit succeeds.
    fn validate_params(&self, params: &Self::Params) -> Result<()> {
        let schema = Self::Params::schema();
        let values = params.to_values();
        schema.check_values(&values)?;
        params.validate()?;
        let current = self.params().to_values();
        schema.check_values(&current)?;
        for ((field, value), previous) in schema.fields().iter().zip(values).zip(current) {
            if !field.mutability.is_dynamic() && value != previous {
                return Err(GymnasiumError::ValueError(format!(
                    "parameter `{}` is static and is fixed at construction",
                    field.name
                )));
            }
        }
        Ok(())
    }

    /// Validate a complete parameter set and an optional one-shot initial state
    /// without changing the environment.
    ///
    /// The default proves the parameter contract only. Native environments
    /// override this to check the shape and bounds of their reset state before
    /// a reset seed, parameter write, or provider reset is attempted. The
    /// randomization wrappers use this seam to stage a selected episode level.
    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        _initial_state: Option<&[f64]>,
    ) -> Result<()> {
        self.validate_params(params)
    }

    /// Install a full parameter set.
    ///
    /// Implementations validate before storing, so a rejected call leaves the previous parameters
    /// in place.
    fn set_params(&mut self, params: Self::Params) -> Result<()>;

    /// The declared schema, available without an instance in hand.
    fn params_schema() -> ParamSchema
    where
        Self: Sized,
    {
        Self::Params::schema()
    }

    /// The current parameters as a full map.
    fn params_map(&self) -> BTreeMap<String, InfoValue> {
        self.params().to_map()
    }

    /// Apply a partial map of `Dynamic` parameters, leaving the rest untouched.
    fn set_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> Result<()> {
        let mut params = self.params().clone();
        params.apply_map(map, true)?;
        self.set_params(params)
    }

    /// Apply `name=value` text describing `Dynamic` parameters.
    /// The physics-only surface a domain-randomization loop searches.
    ///
    /// See [`ParamSchema::box_space`] for what it includes and why.
    fn param_space() -> Result<crate::space::BoxSpace<f32>>
    where
        Self: Sized,
    {
        Self::params_schema().box_space()
    }

    /// The surface an environment designer or adversary searches: parameters plus initial state.
    ///
    /// This is deliberately a different surface from [`Self::param_space`]. Randomizing the
    /// physics and designing the level are different jobs, and an optimiser handed one when it
    /// asked for the other would silently search the wrong space.
    fn level_space() -> Result<crate::space::BoxSpace<f32>>
    where
        Self: Sized,
    {
        <Self::Params as EnvParams>::level_schema().box_space()
    }

    /// The level schema this environment publishes.
    fn level_schema() -> ParamSchema
    where
        Self: Sized,
    {
        <Self::Params as EnvParams>::level_schema()
    }

    fn set_params_text(&mut self, text: &str) -> Result<()> {
        let mut params = self.params().clone();
        params.apply_text(text, true)?;
        self.set_params(params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One field of each kind plus one `Static` field, so every codec rule has a witness.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct ProbeParams {
        pub gravity: f64,
        pub steps: i64,
        pub shaped: bool,
        pub arena: f64,
    }

    const PROBE_FIELDS: &[ParamField] = &[
        ParamField::new("gravity", ParamKind::F64, 10.0, (0.1, 100.0))
            .with_aliases(&["g"])
            .with_default_range(5.0, 15.0)
            .with_scale(Scale::Log)
            .with_doc("downward acceleration"),
        ParamField::new("steps", ParamKind::I64, 3.0, (1.0, 16.0)),
        ParamField::new("shaped", ParamKind::Bool, 0.0, (0.0, 1.0)),
        ParamField::new("arena", ParamKind::F64, 2.0, (1.0, 4.0))
            .with_mutability(ParamMutability::Static),
    ];

    const PROBE_SCHEMA: ParamSchema = ParamSchema::new(PROBE_FIELDS);

    impl EnvParams for ProbeParams {
        fn schema() -> ParamSchema {
            PROBE_SCHEMA
        }

        fn defaults() -> Self {
            Self {
                gravity: 10.0,
                steps: 3,
                shaped: false,
                arena: 2.0,
            }
        }

        fn to_values(&self) -> Vec<f64> {
            vec![
                self.gravity,
                self.steps as f64,
                f64::from(u8::from(self.shaped)),
                self.arena,
            ]
        }

        fn from_values(values: &[f64]) -> Result<Self> {
            Ok(Self {
                gravity: values[0],
                steps: values[1] as i64,
                shaped: values[2] != 0.0,
                arena: values[3],
            })
        }

        fn validate(&self) -> Result<()> {
            if self.shaped && self.steps < 2 {
                return Err(GymnasiumError::ValueError(
                    "shaped rewards need at least 2 steps".to_string(),
                ));
            }
            Ok(())
        }
    }

    #[test]
    fn probe_schema_is_well_formed_and_defaults_round_trip() {
        PROBE_SCHEMA.validate_schema().expect("schema is valid");
        assert_eq!(PROBE_SCHEMA.len(), 4);
        assert_eq!(PROBE_SCHEMA.default_values(), vec![10.0, 3.0, 0.0, 2.0]);
        let defaults = ProbeParams::defaults();
        assert!(defaults.is_default());
        assert_eq!(
            ProbeParams::from_values_checked(&defaults.to_values()).unwrap(),
            defaults
        );
    }

    #[test]
    fn schema_order_drives_every_codec() {
        let params = ProbeParams {
            gravity: 12.5,
            steps: 4,
            shaped: true,
            arena: 3.0,
        };
        assert_eq!(params.to_text(), "gravity=12.5,steps=4,shaped=true,arena=3");
        let map = params.to_map();
        assert_eq!(map.get("gravity"), Some(&InfoValue::F64(12.5)));
        assert_eq!(map.get("steps"), Some(&InfoValue::I64(4)));
        assert_eq!(map.get("shaped"), Some(&InfoValue::Bool(true)));

        let mut from_map = ProbeParams::defaults();
        from_map.apply_map(&map, false).unwrap();
        assert_eq!(from_map, params);

        let mut from_text = ProbeParams::defaults();
        from_text.apply_text(&params.to_text(), false).unwrap();
        assert_eq!(from_text, params);
    }

    #[test]
    fn non_default_map_is_empty_at_defaults_and_partial_otherwise() {
        assert!(ProbeParams::defaults().to_non_default_map().is_empty());
        let mut params = ProbeParams::defaults();
        params.gravity = 11.0;
        let map = params.to_non_default_map();
        assert_eq!(map.len(), 1);
        assert_eq!(map.get("gravity"), Some(&InfoValue::F64(11.0)));
    }

    #[test]
    fn aliases_are_input_only() {
        let mut params = ProbeParams::defaults();
        params
            .apply_map(
                &BTreeMap::from([("g".to_string(), InfoValue::F64(9.0))]),
                true,
            )
            .unwrap();
        assert_eq!(params.gravity, 9.0);
        assert!(params.to_map().contains_key("gravity"));
        assert!(!params.to_map().contains_key("g"));
    }

    #[test]
    fn unknown_names_are_rejected_and_list_the_schema() {
        let mut params = ProbeParams::defaults();
        let error = params
            .apply_map(
                &BTreeMap::from([("mass".to_string(), InfoValue::F64(1.0))]),
                true,
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("unknown parameter `mass`"), "{error}");
        assert!(error.contains("gravity"), "{error}");
        assert_eq!(params, ProbeParams::defaults());
    }

    #[test]
    fn integer_and_bool_fields_accept_only_exact_f64_payloads() {
        let mut params = ProbeParams::defaults();
        params
            .apply_map(
                &BTreeMap::from([("steps".to_string(), InfoValue::F64(5.0))]),
                true,
            )
            .unwrap();
        assert_eq!(params.steps, 5);

        for (name, value) in [("steps", 5.5), ("shaped", 0.5)] {
            let error = params
                .apply_map(
                    &BTreeMap::from([(name.to_string(), InfoValue::F64(value))]),
                    true,
                )
                .unwrap_err()
                .to_string();
            assert!(error.contains(name), "{error}");
        }
        assert_eq!(params.steps, 5);
    }

    #[test]
    fn out_of_domain_values_are_rejected_never_clamped() {
        let mut params = ProbeParams::defaults();
        let error = params
            .apply_map(
                &BTreeMap::from([("gravity".to_string(), InfoValue::F64(1000.0))]),
                true,
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("outside its domain"), "{error}");
        assert_eq!(params.gravity, 10.0);
    }

    #[test]
    fn static_fields_are_refused_when_dynamic_writes_are_required() {
        let mut params = ProbeParams::defaults();
        let error = params
            .apply_map(
                &BTreeMap::from([("arena".to_string(), InfoValue::F64(3.0))]),
                true,
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("static"), "{error}");
        assert_eq!(params.arena, 2.0);
        params
            .apply_map(
                &BTreeMap::from([("arena".to_string(), InfoValue::F64(3.0))]),
                false,
            )
            .unwrap();
        assert_eq!(params.arena, 3.0);
    }

    #[test]
    fn cross_field_validation_runs_and_leaves_the_value_untouched() {
        let mut params = ProbeParams::defaults();
        params
            .apply_map(
                &BTreeMap::from([("steps".to_string(), InfoValue::I64(1))]),
                true,
            )
            .unwrap();
        let error = params
            .apply_map(
                &BTreeMap::from([("shaped".to_string(), InfoValue::Bool(true))]),
                true,
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("at least 2 steps"), "{error}");
        assert!(!params.shaped);
    }

    #[test]
    fn searchable_indices_are_dynamic_f64_fields_only() {
        assert_eq!(PROBE_SCHEMA.dynamic_indices(), vec![0, 1, 2]);
        assert_eq!(PROBE_SCHEMA.searchable_indices(), vec![0]);
    }

    #[test]
    fn text_codec_rejects_malformed_assignments() {
        let mut params = ProbeParams::defaults();
        let error = params.apply_text("gravity", false).unwrap_err().to_string();
        assert!(error.contains("`name=value` form"), "{error}");
        let error = params
            .apply_text("gravity=heavy", false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("f64 literal"), "{error}");
    }

    #[test]
    fn text_codec_accepts_whitespace_and_comma_separators() {
        let mut params = ProbeParams::defaults();
        params
            .apply_text("gravity=9.5 steps=4,shaped=true", false)
            .unwrap();
        assert_eq!(params.gravity, 9.5);
        assert_eq!(params.steps, 4);
        assert!(params.shaped);
    }

    #[test]
    fn malformed_schemas_are_caught_by_validate_schema() {
        const DUPLICATE: ParamSchema = ParamSchema::new(&[
            ParamField::new("g", ParamKind::F64, 1.0, (0.0, 2.0)),
            ParamField::new("gravity", ParamKind::F64, 1.0, (0.0, 2.0)).with_aliases(&["g"]),
        ]);
        assert!(DUPLICATE.validate_schema().is_err());

        const DOTTED: ParamSchema = ParamSchema::new(&[ParamField::new(
            "env.gravity",
            ParamKind::F64,
            1.0,
            (0.0, 2.0),
        )]);
        assert!(DOTTED.validate_schema().is_err());

        const LOG_ZERO: ParamSchema =
            ParamSchema::new(&[
                ParamField::new("gravity", ParamKind::F64, 1.0, (0.0, 2.0)).with_scale(Scale::Log)
            ]);
        assert!(LOG_ZERO.validate_schema().is_err());

        const RANGE_OUTSIDE: ParamSchema =
            ParamSchema::new(
                &[ParamField::new("gravity", ParamKind::F64, 1.0, (0.0, 2.0))
                    .with_default_range(0.0, 9.0)],
            );
        assert!(RANGE_OUTSIDE.validate_schema().is_err());

        const DEFAULT_OUTSIDE: ParamSchema =
            ParamSchema::new(&[ParamField::new("gravity", ParamKind::F64, 9.0, (0.0, 2.0))]);
        assert!(DEFAULT_OUTSIDE.validate_schema().is_err());

        const BOOL_DOMAIN: ParamSchema =
            ParamSchema::new(&[ParamField::new("shaped", ParamKind::Bool, 0.0, (0.0, 2.0))]);
        assert!(BOOL_DOMAIN.validate_schema().is_err());
    }

    #[test]
    fn float_formatting_round_trips_awkward_values() {
        let field = ParamField::new("x", ParamKind::F64, 0.0, (-1e9, 1e9));
        for value in [0.1, 1.0 / 3.0, 1e-7, 12.5, -0.30000000000000004] {
            assert_eq!(field.parse(&field.format(value)).unwrap(), value);
        }
    }

    #[test]
    fn integer_codecs_reject_loss_without_rejecting_exact_large_values() {
        let field = ParamField::new("counter", ParamKind::I64, 0.0, (-1e20, 1e20));
        for value in [9_007_199_254_740_993_i64, -9_007_199_254_740_993, i64::MAX] {
            assert!(field.decode(&InfoValue::I64(value)).is_err(), "{value}");
            assert!(field.parse(&value.to_string()).is_err(), "{value}");
        }
        assert!(
            field
                .decode(&InfoValue::U64(9_007_199_254_740_993))
                .is_err()
        );
        assert!(field.decode(&InfoValue::U64(u64::MAX)).is_err());
        for text in [
            "9007199254740993.0",
            "9007199254740993e0",
            "90071992547409930e-1",
            "1.00000000000000001",
            "1e-9999",
            "9223372036854775808",
        ] {
            assert!(field.parse(text).is_err(), "{text}");
        }
        for value in [
            i64::MIN,
            -9_007_199_254_740_992,
            9_007_199_254_740_994,
            1_i64 << 62,
        ] {
            let transported = field.decode(&InfoValue::I64(value)).unwrap();
            assert_eq!(field.encode(transported), InfoValue::I64(value));
            assert_eq!(field.parse(&value.to_string()).unwrap(), transported);
        }
        for text in [
            "9007199254740994.0",
            "+90071992547409940e-1",
            "09007199254740994",
            "9.007199254740994e15",
        ] {
            assert_eq!(
                field.parse(text).unwrap(),
                9_007_199_254_740_994.0,
                "{text}"
            );
        }
        for text in [
            "0",
            "-0.0",
            "0e999999999999999999999999999999999999999999999999",
        ] {
            assert_eq!(field.parse(text).unwrap(), 0.0, "{text}");
        }
        let high = -(i64::MIN as f64);
        assert!(field.check(high).is_err());
        assert!(field.check(high.next_down()).is_ok());
        assert!(field.check((i64::MIN as f64).next_down()).is_err());
        assert_eq!(
            field.decode(&InfoValue::U64(1_u64 << 62)).unwrap(),
            (1_u64 << 62) as f64
        );
    }
}
