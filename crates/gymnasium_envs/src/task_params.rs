//! Declarative parameter tables shared by the task-generic environment layers (the articulated
//! physics tasks, the masked discrete decision rows and the swarm rows): one table per
//! task declares each field's type, kind, default, hard domain, default sampling range,
//! mutability and doc, and expands to the parameter struct, its schema and its
//! [`gymnasium_core::EnvParams`] transport.

/// An `f64`, `bool` or `u32` parameter field, transported as `f64` (`bool` as exactly `0` or
/// `1`, `u32` as an integral value the schema has already bounded).
pub(crate) trait ParamScalar: Copy {
    fn to_param(self) -> f64;
    fn from_param(value: f64) -> Self;
}

impl ParamScalar for f64 {
    fn to_param(self) -> f64 {
        self
    }
    fn from_param(value: f64) -> Self {
        value
    }
}

impl ParamScalar for u32 {
    fn to_param(self) -> f64 {
        f64::from(self)
    }
    fn from_param(value: f64) -> Self {
        // The schema refuses non-integral and out-of-domain values first; `as` saturates.
        value as Self
    }
}

impl ParamScalar for bool {
    fn to_param(self) -> f64 {
        f64::from(u8::from(self))
    }
    fn from_param(value: f64) -> Self {
        value != 0.0
    }
}

/// A field default as its `f64` transport, in a `const` context.
#[cfg_attr(
    not(feature = "rapier"),
    expect(
        unused_macro_rules,
        reason = "only the articulated tasks, behind `rapier`, declare bool fields"
    )
)]
macro_rules! param_default {
    (f64, $value:expr) => {
        $value
    };
    (bool, $value:expr) => {
        if $value { 1.0 } else { 0.0 }
    };
    (u32, $value:expr) => {
        $value as f64
    };
}
pub(crate) use param_default;

/// Declare a task's parameter struct and its schema from one table: each field's type (`f64`,
/// `bool` or `u32`), kind, default, hard domain, default sampling range, mutability and doc.
macro_rules! task_params {
    (
        $(#[$meta:meta])*
        $name:ident {
            $(
                $(#[$fmeta:meta])*
                $field:ident: $ty:ident = ($kind:ident, $default:expr, ($lo:expr, $hi:expr), ($dlo:expr, $dhi:expr), $mutability:ident, $doc:literal)
            ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $name {
            $( $(#[$fmeta])* pub $field: $ty, )+
        }

        impl $name {
            const FIELDS: &'static [gymnasium_core::ParamField] = &[
                $(
                    gymnasium_core::ParamField::new(
                        stringify!($field),
                        gymnasium_core::ParamKind::$kind,
                        $crate::task_params::param_default!($ty, $default),
                        ($lo, $hi),
                    )
                    .with_mutability(gymnasium_core::ParamMutability::$mutability)
                    .with_default_range($dlo, $dhi)
                    .with_doc($doc),
                )+
            ];
        }

        impl Default for $name {
            fn default() -> Self {
                Self { $( $field: $default, )+ }
            }
        }

        impl gymnasium_core::EnvParams for $name {
            fn schema() -> gymnasium_core::ParamSchema {
                gymnasium_core::ParamSchema::new(Self::FIELDS)
            }

            fn defaults() -> Self {
                Self::default()
            }

            fn to_values(&self) -> Vec<f64> {
                vec![$( $crate::task_params::ParamScalar::to_param(self.$field) ),+]
            }

            fn from_values(values: &[f64]) -> gymnasium_core::GymnasiumResult<Self> {
                if values.len() != Self::FIELDS.len() {
                    return Err(gymnasium_core::GymnasiumError::ValueError(format!(
                        "{} needs exactly {} parameter values, got {}",
                        stringify!($name),
                        Self::FIELDS.len(),
                        values.len()
                    )));
                }
                let mut values = values.iter().copied();
                Ok(Self {
                    $( $field: <$ty as $crate::task_params::ParamScalar>::from_param(
                        values.next().unwrap_or_default(),
                    ), )+
                })
            }
        }
    };
}
pub(crate) use task_params;

/// A task row's state as its reset options name it: the public face of the classic-control
/// state contract, which the task-generic layers bound their task traits by.
pub trait ResetState: Copy + PartialEq + std::fmt::Debug + Send + Sync + 'static {
    /// Parameter set the state is validated against.
    type Params: gymnasium_core::EnvParams;

    /// Environment name that prefixes every message.
    const ENV_NAME: &'static str;

    /// State fields in reset-option order.
    const FIELD_NAMES: &'static [&'static str];

    /// Build the state from exactly [`Self::FIELD_NAMES`]`.len()` values, else `None`.
    fn from_fields(values: &[f64]) -> Option<Self>;

    /// Check the state against the rules construction and reset apply, under `params`.
    ///
    /// # Errors
    ///
    /// Returns [`gymnasium_core::GymnasiumError::InvalidConfigError`] naming the broken rule.
    fn validate(&self, params: &Self::Params) -> gymnasium_core::GymnasiumResult<()>;
}

impl<S: ResetState> crate::classic_control::contract::ClassicState for S {
    type Params = S::Params;
    const ENV_NAME: &'static str = S::ENV_NAME;
    const FIELD_NAMES: &'static [&'static str] = S::FIELD_NAMES;

    fn from_fields(values: &[f64]) -> Option<Self> {
        <S as ResetState>::from_fields(values)
    }

    fn validate(&self, params: &S::Params) -> gymnasium_core::GymnasiumResult<()> {
        <S as ResetState>::validate(self, params)
    }
}
