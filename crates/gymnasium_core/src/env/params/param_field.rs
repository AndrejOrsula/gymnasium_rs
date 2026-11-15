//! Per-field descriptors: value kind, mutability class, search scale, and the scalar codecs
//! every schema-level codec is built from.

use crate::env::InfoValue;
use crate::{GymnasiumError, Result};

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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `value` is not an `F64`, `I64`, `U64` or
    /// `Bool` payload, when its `f64` transport fails [`Self::check`], or when an integer payload
    /// for an `I64` field does not survive the `f64` round trip exactly.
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
                InfoValue::Null
                | InfoValue::Bool(_)
                | InfoValue::F64(_)
                | InfoValue::String(_)
                | InfoValue::List(_)
                | InfoValue::Map(_) => true,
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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when `value` is not finite, is not an exactly
    /// representable `i64` for an `I64` field, is not `0` or `1` for a `Bool` field, or lies
    /// outside the field's hard domain.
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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] when the trimmed literal is not `true`, `false` or
    /// an `f64` literal for a `Bool` field, or not an `f64` literal otherwise; when the parsed
    /// value fails [`Self::check`]; or when an `I64` literal does not denote exactly that
    /// integer.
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
            ParamKind::F64 | ParamKind::I64 => text.parse::<f64>().map_err(|_| {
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
#[must_use]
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
#[must_use]
fn format_f64(value: f64) -> String {
    let mut rendered = format!("{value}");
    if rendered.parse::<f64>() != Ok(value) {
        rendered = format!("{value:?}");
    }
    rendered
}
