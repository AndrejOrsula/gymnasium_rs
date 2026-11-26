//! The ordered field set and the flat-vector, map, and text codecs derived from it.

use super::{INIT_PREFIX, ParamField, ParamKind, SplitLevel};
use crate::env::InfoValue;
use crate::space::BoxSpace;
use crate::{GymnasiumError, Result};
use std::collections::BTreeMap;
use std::iter;

/// Which parameter mutability classes a map write may change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParamWritePolicy {
    /// Permit construction-time writes to static and dynamic fields.
    AllowStatic,
    /// Permit only dynamic fields, as required between environment steps.
    DynamicOnly,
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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::SpaceError`] when a searchable field's default range contains
    /// NaN, which a schema passing [`Self::validate_schema`] never has, and
    /// [`GymnasiumError::ValueError`] when storage for the per-dimension bound samplers cannot be
    /// reserved.
    pub fn box_space(&self) -> Result<BoxSpace<f32>> {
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
        BoxSpace::new_independent_bounds(vec![bounds.len()], bounds)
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
    /// A "level" is the dynamic parameters plus an optional initial state. The two halves travel
    /// together in one map, because that is what an optimiser assigns and what a recorded trial
    /// replays, but they enter the environment through different reset keys. A field whose name
    /// starts with [`INIT_PREFIX`] is a state component; everything else is a parameter.
    ///
    /// The state components are returned in level-schema order, and either all or none must be
    /// present: a partly specified initial state has no meaning, because the environment would
    /// have to invent the rest and the caller would not know which half it got.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `map` names a field this schema does not
    /// declare, when an initial-state value fails [`ParamField::decode`], or when only some of
    /// the initial-state fields are present. Parameter values are not decoded here.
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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] for an empty, non-`snake_case` or repeated
    /// name or alias, a non-finite or crossed domain or default range, a default range outside
    /// the domain, a `Log` field without a strictly positive domain, a `Bool` field whose domain
    /// is not `[0, 1]`, or a default that fails [`ParamField::check`].
    pub fn validate_schema(&self) -> Result<()> {
        let mut seen: Vec<&str> = Vec::with_capacity(self.fields.len());
        for field in self.fields {
            for name in iter::once(field.name).chain(field.aliases.iter().copied()) {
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
    /// [`EnvParams::validate`](super::EnvParams::validate).
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `values.len()` differs from the field count,
    /// or when a value fails [`ParamField::check`].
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
    /// the failure mode this contract exists to prevent. [`ParamWritePolicy::DynamicOnly`] refuses
    /// writes to `Static` fields, as required for writes between steps and during reset.
    /// Any error leaves `values` unchanged. Aliases assigning the same field retain map iteration
    /// order (last assignment wins); cross-field validation still belongs to [`EnvParams`](super::EnvParams).
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `values.len()` differs from the field count,
    /// a map key names no field or alias, `policy` is [`ParamWritePolicy::DynamicOnly`] and a key names a `Static`
    /// field, or a value fails [`ParamField::decode`].
    pub fn apply_map(
        &self,
        values: &mut [f64],
        map: &BTreeMap<String, InfoValue>,
        policy: ParamWritePolicy,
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
            if policy == ParamWritePolicy::DynamicOnly && !field.mutability.is_dynamic() {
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
        use std::fmt::Write as _;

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
    /// order (last assignment wins); cross-field validation still belongs to [`EnvParams`](super::EnvParams).
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `values.len()` differs from the field count,
    /// an item is not in `name=value` form, a name matches no field or alias,
    /// `require_dynamic` is set and a name is a `Static` field, or a literal fails
    /// [`ParamField::parse`].
    pub fn apply_text(&self, values: &mut [f64], text: &str, require_dynamic: bool) -> Result<()> {
        if values.len() != self.fields.len() {
            return Err(GymnasiumError::ValueError(format!(
                "parameter vector has {} values but schema declares {} fields",
                values.len(),
                self.fields.len()
            )));
        }
        let mut staged = values.to_vec();
        let assignments = text
            .split([',', ' ', '\t', '\n'])
            .map(str::trim)
            .filter(|item| !item.is_empty());
        for item in assignments {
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
