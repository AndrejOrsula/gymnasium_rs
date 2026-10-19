//! The one table-driven declaration behind every classic-control parameter owner.
//!
//! Each `*_params` module declares each of its fields exactly once, in a `params_spec!` table:
//! the struct field and its documentation, its Rust type, its flat-vector index constant, and its
//! schema descriptor (default, hard domain and the [`gymnasium_core::ParamField`] builder chain).
//! The macro derives everything the owners used to write by hand from that one table: the public
//! struct, the index constants and per-lane slot count, the `const` parameter and level schemas,
//! `Default`, the whole [`gymnasium_core::EnvParams`] implementation (`schema`, `level_schema`,
//! `defaults`, `to_values`, `from_values` and `validate`), and the schema-contract unit tests.
//!
//! What still differs per environment stays in its owner: the defaults and domains themselves,
//! the optional level-schema state fields, and the cross-field rules `validate` runs. Those rules
//! are ordinary methods so their messages and reporting order stay visible and formatted; the
//! shared `ensure_below` states the one rule several owners repeat.
//!
//! The schemas, defaults, index constants and messages are a published contract; the
//! `params_golden` integration test pins them byte for byte.

use gymnasium_core::{GymnasiumError, GymnasiumResult, ParamKind};

/// A Rust field type a parameter owner may declare, and how it travels in the flat `f64` vector.
pub(crate) trait ParamValue: Copy {
    /// The schema kind a field of this type declares.
    const KIND: ParamKind;

    /// This value in the `f64` transport.
    fn to_f64(self) -> f64;

    /// The value a transport entry carries; the schema has already checked its kind.
    fn from_f64(value: f64) -> Self;
}

impl ParamValue for f64 {
    const KIND: ParamKind = ParamKind::F64;

    fn to_f64(self) -> f64 {
        self
    }

    fn from_f64(value: f64) -> Self {
        value
    }
}

impl ParamValue for bool {
    const KIND: ParamKind = ParamKind::Bool;

    fn to_f64(self) -> f64 {
        f64::from(u8::from(self))
    }

    fn from_f64(value: f64) -> Self {
        value != 0.0
    }
}

/// Reject a `[low, high)` pair whose ends are not strictly ordered.
///
/// The message names the environment and both fields, for example
/// `CartPole reset_low (0.05) must be strictly below reset_high (0.05)`. A NaN end passes, as it
/// did when each owner wrote the comparison by hand; the schema's domain check rejects it first.
pub(crate) fn ensure_below(
    env: &str,
    (low_name, low): (&str, f64),
    (high_name, high): (&str, f64),
) -> GymnasiumResult<()> {
    if low >= high {
        return Err(GymnasiumError::InvalidConfigError(format!(
            "{env} {low_name} ({low}) must be strictly below {high_name} ({high})"
        )));
    }
    Ok(())
}

/// Declare one classic-control parameter owner from a single field table.
///
/// ```text
/// params_spec! {
///     /// Struct documentation.
///     pub struct NameParams {
///         /// Field documentation.
///         field_name: f64 [IDX_FIELD_NAME] = field(DEFAULT, (LOW, HIGH))
///             .with_default_range(..)
///             .with_doc(".."),
///     }
///     /// Slot-count documentation.
///     count NAME_PARAM_COUNT;
///     /// Schema documentation.
///     schema NAME_PARAM_SCHEMA;
///     /// Level-schema documentation (the whole `level` item is optional).
///     level NAME_LEVEL_SCHEMA = [
///         field_name, other_field;
///         init_component = field(DEFAULT, (LOW, HIGH)).with_doc(".."),
///     ];
///     validate cross_field_rules;
/// }
/// ```
///
/// Field types implement [`ParamValue`] (`f64` or `bool`); a default is written in the `f64`
/// transport. Schema order, the index constants and the device-buffer layout are declaration
/// order. A level schema borrows the listed parameter declarations, then appends its
/// initial-state fields, so there is one declaration of each parameter. `validate` names an
/// inherent `fn(&self) -> GymnasiumResult<()>` holding the cross-field rules in reporting order.
macro_rules! params_spec {
    (
        $(#[$struct_attr:meta])*
        pub struct $params:ident {
            $(
                $(#[$field_attr:meta])*
                $field:ident: $ty:ty [$index:ident] = field($default:expr, $domain:expr $(,)?)
                    $(.$method:ident($($arg:expr),* $(,)?))*
            ),+ $(,)?
        }
        $(#[$count_attr:meta])*
        count $count:ident;
        $(#[$schema_attr:meta])*
        schema $schema:ident;
        $(
            $(#[$level_attr:meta])*
            level $level:ident = [
                $($level_param:ident),+;
                $(
                    $state:ident = field($state_default:expr, $state_domain:expr $(,)?)
                        $(.$state_method:ident($($state_arg:expr),* $(,)?))*
                ),+ $(,)?
            ];
        )?
        validate $validate:ident;
    ) => {
        $(#[$struct_attr])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $params {
            $(
                $(#[$field_attr])*
                pub $field: $ty,
            )+
        }

        /// Declaration order of the fields; it numbers the index constants below.
        #[expect(non_camel_case_types, reason = "one variant per field, spelled as the field")]
        enum Slot {
            $($field),+
        }

        $(
            #[doc = concat!(
                "Index of `", stringify!($field), "` in the flat vector and in each lane's \
                 slice of the device parameter buffer, which the resident kernels read as \
                 `params[lane * ", stringify!($count), " + index]`: a device-side contract."
            )]
            pub const $index: usize = Slot::$field as usize;
        )+

        $(#[$count_attr])*
        pub const $count: usize = FIELDS.len();

        const FIELDS: &[gymnasium_core::ParamField] = &[$(
            gymnasium_core::ParamField::new(
                stringify!($field),
                <$ty as $crate::classic_control::params_spec::ParamValue>::KIND,
                $default,
                $domain,
            )
            $(.$method($($arg),*))*
        ),+];

        $(#[$schema_attr])*
        pub const $schema: gymnasium_core::ParamSchema = gymnasium_core::ParamSchema::new(FIELDS);

        $(
            const LEVEL_FIELDS: &[gymnasium_core::ParamField] = &[
                $(FIELDS[Slot::$level_param as usize],)+
                $(
                    gymnasium_core::ParamField::new(
                        stringify!($state),
                        gymnasium_core::ParamKind::F64,
                        $state_default,
                        $state_domain,
                    )
                    $(.$state_method($($state_arg),*))*
                ),+
            ];

            $(#[$level_attr])*
            pub const $level: gymnasium_core::ParamSchema =
                gymnasium_core::ParamSchema::new(LEVEL_FIELDS);
        )?

        impl Default for $params {
            fn default() -> Self {
                Self {
                    $($field: <$ty as $crate::classic_control::params_spec::ParamValue>::from_f64(
                        FIELDS[$index].default,
                    ),)+
                }
            }
        }

        impl gymnasium_core::EnvParams for $params {
            fn schema() -> gymnasium_core::ParamSchema {
                $schema
            }

            $(
                fn level_schema() -> gymnasium_core::ParamSchema {
                    $level
                }
            )?

            fn defaults() -> Self {
                Self::default()
            }

            fn to_values(&self) -> Vec<f64> {
                vec![$(
                    <$ty as $crate::classic_control::params_spec::ParamValue>::to_f64(self.$field)
                ),+]
            }

            fn from_values(values: &[f64]) -> gymnasium_core::GymnasiumResult<Self> {
                Ok(Self {
                    $($field: <$ty as $crate::classic_control::params_spec::ParamValue>::from_f64(
                        values[$index],
                    ),)+
                })
            }

            fn validate(&self) -> gymnasium_core::GymnasiumResult<()> {
                self.$validate()
            }
        }

        /// The schema-contract tests every parameter owner carries.
        #[cfg(test)]
        mod params_spec_tests {
            use gymnasium_core::EnvParams;

            use super::{$count, $params, $($index),+};

            #[test]
            fn schema_is_well_formed() {
                <$params as EnvParams>::schema()
                    .validate_schema()
                    .expect(concat!(stringify!($params), " schema is well formed"));
            }

            /// A sampler told to draw from the declared default ranges must never produce a
            /// level the environment then refuses; that would make randomization silently lossy.
            #[test]
            fn every_corner_of_the_default_randomization_box_is_valid() {
                let fields = <$params as EnvParams>::schema().fields();
                let low: Vec<f64> = fields.iter().map(|field| field.default_range.0).collect();
                let high: Vec<f64> = fields.iter().map(|field| field.default_range.1).collect();
                for corner in [low, high] {
                    <$params as EnvParams>::from_values_checked(&corner)
                        .expect("every corner of the default randomization box must be valid");
                }
            }

            /// The kernels index the device buffer by these constants, and a name must resolve
            /// to its own slot rather than to an earlier field's alias.
            #[test]
            fn the_index_table_matches_the_schema_declaration_order() {
                let schema = <$params as EnvParams>::schema();
                assert_eq!(schema.len(), $count, "every field has a device slot");
                $(
                    assert_eq!(schema.fields()[$index].name, stringify!($field));
                    assert_eq!(schema.index_of(stringify!($field)), Some($index));
                )+
            }
        }
    };
}
pub(crate) use params_spec;
