//! The single CLI owner of environment-parameter arguments and output.
//!
//! Three surfaces share this module so that a name, a literal, and a range mean
//! the same thing everywhere the CLI touches parameters:
//!
//! - `--param NAME=VALUE`, accepted by every command that constructs a native
//!   environment. Parsing is two-stage: Clap checks the `NAME=VALUE` shape
//!   without a schema, and [`override_map`] resolves the name and the literal
//!   against the environment's published schema once the environment ID is
//!   known, so an error names the field and its domain rather than "invalid
//!   value".
//! - `params <id>`, which prints one `name=spec` line per field in the
//!   optimiser DSL that atune's `dsl::parse` accepts (`uniform(low,
//!   high)`, `loguniform(low, high)`, `int(low, high)`, `bool`, or a bare fixed
//!   literal). A value this CLI prints is a value that DSL parses, and a value
//!   that DSL prints is a value `--param` accepts.
//! - The recorded metadata tag and the `check`/`rollout` display, which quote
//!   the same canonical `name=value` text codec the environment itself emits.
//!
//! `--option NAME=VALUE` (a row option such as `action=discrete`) shares the
//! `NAME=VALUE` grammar; the catalog, not this module, judges its meaning, and
//! `params <id>` lists a row's options as `#` comment lines the DSL skips.

#[cfg(feature = "envs")]
use std::collections::BTreeMap;

#[cfg(feature = "envs")]
use gymnasium::{InfoValue, ParamField, ParamKind, ParamSchema, Scale};

use crate::formatting;
#[cfg(feature = "envs")]
use crate::{CliError, CliResult};

// The specification and its fixtures are published, but no `params --json` flag reaches the
// emitter yet, so only its tests use it.
#[cfg(all(test, feature = "envs"))]
mod json;

/// One `--option NAME=VALUE` argument: a row option, checked for shape here and for meaning by
/// the catalog, which names the row's legal names, values and combinations when it refuses one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct OptionAssignment {
    name: String,
    value: String,
}

/// Clap value parser for `--option NAME=VALUE`, split at the first `=` like `--param`.
pub(crate) fn parse_option_assignment(value: &str) -> Result<OptionAssignment, String> {
    let (name, value) = split_assignment(value, "option")?;
    Ok(OptionAssignment { name, value })
}

/// The `--option` assignments as the catalog's option map; an option given twice is refused
/// rather than letting the last one silently win.
#[cfg(feature = "envs")]
pub(crate) fn option_map(assignments: &[OptionAssignment]) -> CliResult<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for assignment in assignments {
        if map
            .insert(assignment.name.clone(), assignment.value.clone())
            .is_some()
        {
            return Err(CliError::unsupported(format!(
                "option '{}' is given more than once",
                assignment.name
            )));
        }
    }
    Ok(map)
}

/// Split a `NAME=VALUE` argument at its first `=`, both sides trimmed and non-empty.
fn split_assignment(value: &str, what: &str) -> Result<(String, String), String> {
    let Some((name, literal)) = value.split_once('=') else {
        return Err(formatting::escape_terminal_text(&format!(
            "invalid {what} assignment '{value}'; expected NAME=VALUE"
        )));
    };
    let name = name.trim();
    let literal = literal.trim();
    if name.is_empty() || literal.is_empty() {
        return Err(formatting::escape_terminal_text(&format!(
            "invalid {what} assignment '{value}'; expected NAME=VALUE with both sides non-empty"
        )));
    }
    Ok((name.to_string(), literal.to_string()))
}

/// One `--param NAME=VALUE` argument, checked for shape but not yet for meaning.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ParamAssignment {
    name: String,
    literal: String,
}

/// Clap value parser for `--param NAME=VALUE`.
///
/// The name is everything before the FIRST `=`, matching the optimiser DSL's
/// own `name = spec` rule, so a literal that itself contains `=` is never
/// mistaken for the separator.
pub(crate) fn parse_param_assignment(value: &str) -> Result<ParamAssignment, String> {
    let (name, literal) = split_assignment(value, "parameter")?;
    Ok(ParamAssignment { name, literal })
}

/// Resolve `--param` assignments against a published schema.
///
/// Names may be canonical or declared aliases; the returned map is keyed by the
/// canonical name so the environment never has to resolve an alias twice. A
/// name the schema does not declare, a literal of the wrong kind, a value
/// outside the field's hard domain, or the same field assigned twice is an
/// error, and the caller constructs nothing.
#[cfg(feature = "envs")]
pub(crate) fn override_map(
    env_id: &str,
    schema: &ParamSchema,
    assignments: &[ParamAssignment],
) -> CliResult<BTreeMap<String, InfoValue>> {
    let mut map = BTreeMap::new();
    for assignment in assignments {
        let Some(field) = schema.field(&assignment.name) else {
            return Err(CliError::unsupported(format!(
                "environment '{env_id}' declares no parameter '{}'; it declares: {}",
                assignment.name,
                schema.names().join(", ")
            )));
        };
        let value = field.parse(&assignment.literal)?;
        if map
            .insert(field.name.to_string(), field.encode(value))
            .is_some()
        {
            return Err(CliError::unsupported(format!(
                "parameter '{}' is assigned more than once",
                field.name
            )));
        }
    }
    Ok(map)
}

/// Render one field as an optimiser-DSL `name=spec` line.
///
/// A `Static` field is printed as its fixed default literal rather than as a
/// range: writing one after construction is refused, so publishing it as a
/// searchable range would advertise a search that cannot run. `Dynamic` fields
/// are printed over their DEFAULT range, which is what is worth searching, not
/// their hard domain, which is only what the environment will accept.
#[must_use]
#[cfg(feature = "envs")]
pub(crate) fn dsl_line(field: &ParamField) -> String {
    let (low, high) = field.default_range;
    let spec = if field.mutability.is_dynamic() {
        match field.kind {
            ParamKind::Bool => "bool".to_string(),
            ParamKind::I64 => format!("int({}, {})", low as i64, high as i64),
            ParamKind::F64 => match field.scale {
                Scale::Log => format!("loguniform({}, {})", field.format(low), field.format(high)),
                Scale::Linear => format!("uniform({}, {})", field.format(low), field.format(high)),
            },
        }
    } else {
        field.format(field.default)
    };
    format!("{}={spec}", field.name)
}

/// Print one DSL line per field of a published schema.
///
/// With `searchable_only`, the output is exactly the axes an optimiser can
/// search: the `Dynamic` `F64` fields, in schema order, which is the same set
/// and the same order as `ParamSchema::box_space`'s dimensions.
#[cfg(feature = "envs")]
pub(crate) fn print_schema_dsl(schema: &ParamSchema, searchable_only: bool) {
    for field in schema.fields() {
        if searchable_only && !(field.mutability.is_dynamic() && field.kind == ParamKind::F64) {
            continue;
        }
        outln!("{}", formatting::escape_terminal_text(&dsl_line(field)));
    }
}

/// A one-line `name=value` summary of an override map, in schema order.
///
/// Used by the display and recorded-metadata surfaces. Empty when nothing was
/// overridden, so a caller can skip the surface entirely rather than record an
/// empty tag.
#[must_use]
#[cfg(feature = "envs")]
pub(crate) fn summarize_overrides(
    schema: &ParamSchema,
    overrides: &BTreeMap<String, InfoValue>,
) -> String {
    schema
        .fields()
        .iter()
        .filter_map(|field| {
            let value = overrides.get(field.name)?;
            // The map reaching this point was validated by `override_map`, so `decode` cannot
            // fail here. If it ever did, printing the raw value is still better than dropping the
            // field: a summary that silently omits an applied override is the one thing this
            // surface exists to prevent.
            let rendered = field
                .decode(value)
                .map_or_else(|_| format!("{value:?}"), |raw| field.format(raw));
            Some(format!("{}={rendered}", field.name))
        })
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_an_option_like_a_parameter() {
        let parsed = parse_option_assignment("action = discrete").expect("well-formed option");
        assert_eq!(parsed.name, "action");
        assert_eq!(parsed.value, "discrete");
        assert!(parse_option_assignment("action").is_err());
        assert!(parse_option_assignment("=discrete").is_err());
    }

    #[test]
    fn splits_an_assignment_at_the_first_equals_sign() {
        let parsed = parse_param_assignment("gravity=9.8").expect("well-formed assignment");
        assert_eq!(parsed.name, "gravity");
        assert_eq!(parsed.literal, "9.8");
        assert!(parse_param_assignment("gravity").is_err());
        assert!(parse_param_assignment("=9.8").is_err());
        assert!(parse_param_assignment("gravity=").is_err());
    }

    /// The DSL renderer needs the schema types the `envs` profile brings in, so it is tested
    /// there; the argument grammar above has no such dependency and is tested everywhere.
    #[test]
    #[cfg(feature = "envs")]
    fn renders_each_field_class_in_the_optimiser_dsl() {
        use gymnasium::ParamMutability;

        let linear = ParamField::new("gravity", ParamKind::F64, 9.8, (0.1, 20.0))
            .with_default_range(5.0, 15.0);
        assert_eq!(dsl_line(&linear), "gravity=uniform(5, 15)");

        let log = ParamField::new("power", ParamKind::F64, 0.0015, (1e-5, 1.0))
            .with_default_range(1e-4, 1e-2)
            .with_scale(Scale::Log);
        assert_eq!(dsl_line(&log), "power=loguniform(0.0001, 0.01)");

        let boolean = ParamField::new("sutton_barto_reward", ParamKind::Bool, 0.0, (0.0, 1.0));
        assert_eq!(dsl_line(&boolean), "sutton_barto_reward=bool");

        let fixed = ParamField::new("tau", ParamKind::F64, 0.02, (0.001, 0.1))
            .with_mutability(ParamMutability::Static);
        assert_eq!(dsl_line(&fixed), "tau=0.02");
    }
}
