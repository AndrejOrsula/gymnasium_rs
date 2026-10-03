//! PRIVATE type-erasure owner for the catalog: the four `AnyNative*` erased
//! environment families (discrete/continuous x scalar/vector), their
//! `Env`/`VectorEnv` dispatch impls, the erased return-type converters, and the
//! text-frame conversion capability policy shared by every erased `render_text*`
//! door. Construction of these types stays in the sibling `construction` owner
//! (through the `from_parts` constructors); resolution/discovery stays in
//! `descriptors`; this module owns only what an already-constructed erased
//! environment does.
//!
//! # Private seam map
//!
//! - this module — the ONE host roster (`native_roster!`), which generates the
//!   four inner enums, each row's [`HostRow`] wrapping, the legacy
//!   [`NativeEnvKind`] of each discrete variant, and the `dispatch_discrete!`/
//!   `dispatch_continuous!` macros every erased method matches through; plus the
//!   [`HostInstanceSpec`] rule for deriving an instance spec.
//! - `scalar` — [`AnyNativeEnv`]/[`AnyNativeContinuousEnv`] and their `Env` impls.
//! - `vector` — [`AnyNativeVectorEnv`]/[`AnyNativeContinuousVectorEnv`] and their
//!   `VectorEnv` impls.
//! - `text_frame` — the text-conversion capability policy.
//! - `admission` — action refusal before the wrapped provider sees an action.
//! - `convert` — re-typing a concrete environment's returns as the erased family's.
//!
//! Dispatch stays static: every erased call is one `match` over the roster's
//! variants, monomorphized per environment type.

use gymnasium_core::{
    Env, EnvSpec, GymnasiumResult, ParamSchema, ParameterizedEnv, SyncVectorEnv, WrappedEnv,
};

use super::NativeEnvKind;
use super::adapters::{HostAdapter, NativeFamilyAdapter};
use crate::classic_control::{
    AcrobotEnv, CartPoleEnv, FlappyEnv, MountainCarContinuousEnv, MountainCarEnv, PendulumEnv,
    PointMassEnv,
};

/// One roster row's host environment type, and the erased variants that hold it.
///
/// Implemented only by `native_roster!`, so a row's variant, its construction adapter, and its
/// action family are declared once, together.
pub(in crate::catalog) trait HostRow: Env + Sized {
    /// The scalar inner enum of this row's action family.
    type Scalar;
    /// The vector inner enum of this row's action family.
    type Vector;

    /// This row's construction adapter: the generic host factories instantiated for `Self`,
    /// filed under the row's action family.
    const ADAPTER: NativeFamilyAdapter;

    fn wrap(env: WrappedEnv<Self>) -> Self::Scalar;

    fn wrap_vector(envs: SyncVectorEnv<WrappedEnv<Self>>) -> Self::Vector;
}

/// Declare the catalog's host environments ONCE.
///
/// Each `Variant => EnvType` row generates its variant in the family's scalar and vector inner
/// enums, its [`HostRow`] impl, and its arm in the family's dispatch macro, so adding a host
/// environment means adding one row here plus its registration-table entry in `adapters`.
/// Discrete variant names are the legacy [`NativeEnvKind`] names, which the generated `kind()`
/// enforces at compile time.
///
/// The leading `$` token is passed in so this macro can define the dispatch macros, whose own
/// metavariables need a `$` that is not one of this macro's.
macro_rules! native_roster {
    (
        $d:tt
        discrete: [$($discrete:ident => $discrete_env:ty),+ $(,)?],
        continuous: [$($continuous:ident => $continuous_env:ty),+ $(,)?] $(,)?
    ) => {
        /// Scalar discrete-action host environments, one variant per discrete roster row.
        pub(in crate::catalog) enum AnyNativeEnvInner {
            $($discrete(WrappedEnv<$discrete_env>),)+
        }

        /// Sync vectors of discrete-action host environments, one variant per discrete row.
        pub(in crate::catalog) enum AnyNativeVectorEnvInner {
            $($discrete(SyncVectorEnv<WrappedEnv<$discrete_env>>),)+
        }

        /// Scalar continuous-action host environments, one variant per continuous roster row.
        pub(in crate::catalog) enum AnyNativeContinuousEnvInner {
            $($continuous(WrappedEnv<$continuous_env>),)+
        }

        /// Sync vectors of continuous-action host environments, one variant per continuous row.
        pub(in crate::catalog) enum AnyNativeContinuousVectorEnvInner {
            $($continuous(SyncVectorEnv<WrappedEnv<$continuous_env>>),)+
        }

        $(
            impl HostRow for $discrete_env {
                type Scalar = AnyNativeEnvInner;
                type Vector = AnyNativeVectorEnvInner;

                const ADAPTER: NativeFamilyAdapter =
                    NativeFamilyAdapter::Discrete(HostAdapter::of::<Self>());

                fn wrap(env: WrappedEnv<Self>) -> Self::Scalar {
                    AnyNativeEnvInner::$discrete(env)
                }

                fn wrap_vector(envs: SyncVectorEnv<WrappedEnv<Self>>) -> Self::Vector {
                    AnyNativeVectorEnvInner::$discrete(envs)
                }
            }
        )+

        $(
            impl HostRow for $continuous_env {
                type Scalar = AnyNativeContinuousEnvInner;
                type Vector = AnyNativeContinuousVectorEnvInner;

                const ADAPTER: NativeFamilyAdapter =
                    NativeFamilyAdapter::Continuous(HostAdapter::of::<Self>());

                fn wrap(env: WrappedEnv<Self>) -> Self::Scalar {
                    AnyNativeContinuousEnvInner::$continuous(env)
                }

                fn wrap_vector(envs: SyncVectorEnv<WrappedEnv<Self>>) -> Self::Vector {
                    AnyNativeContinuousVectorEnvInner::$continuous(envs)
                }
            }
        )+

        impl AnyNativeEnvInner {
            /// The legacy kind is the variant itself, so it is never stored beside it.
            const fn kind(&self) -> NativeEnvKind {
                match self {
                    $(Self::$discrete(_) => NativeEnvKind::$discrete,)+
                }
            }
        }

        impl AnyNativeVectorEnvInner {
            /// The legacy kind is the variant itself, so it is never stored beside it.
            const fn kind(&self) -> NativeEnvKind {
                match self {
                    $(Self::$discrete(_) => NativeEnvKind::$discrete,)+
                }
            }
        }

        /// Evaluate `body` with `env` bound to the typed environment inside a discrete-family
        /// inner enum (`AnyNativeEnvInner` or `AnyNativeVectorEnvInner`): one arm per row.
        macro_rules! dispatch_discrete {
            ($d family:ident, $d value:expr, $d env:ident => $d body:expr) => {
                match $d value {
                    $($d family::$discrete($d env) => $d body,)+
                }
            };
        }

        /// Evaluate `body` with `env` bound to the typed environment inside a continuous-family
        /// inner enum (`AnyNativeContinuousEnvInner` or `AnyNativeContinuousVectorEnvInner`).
        macro_rules! dispatch_continuous {
            ($d family:ident, $d value:expr, $d env:ident => $d body:expr) => {
                match $d value {
                    $($d family::$continuous($d env) => $d body,)+
                }
            };
        }
    };
}

native_roster! {
    $
    discrete: [
        CartPole => CartPoleEnv,
        MountainCar => MountainCarEnv,
        Acrobot => AcrobotEnv,
        Flappy => FlappyEnv,
    ],
    continuous: [
        Pendulum => PendulumEnv,
        MountainCarContinuous => MountainCarContinuousEnv,
        PointMass => PointMassEnv,
    ],
}

// Declared after the roster so the generated dispatch macros are in textual scope.
mod admission;
mod convert;
mod scalar;
mod text_frame;
mod vector;

pub use scalar::{AnyNativeContinuousEnv, AnyNativeEnv};
pub use vector::{AnyNativeContinuousVectorEnv, AnyNativeVectorEnv};

/// How a constructed host environment derives its instance spec from the registered template.
///
/// The default is the template unchanged, which is truthful for a row whose parameters never
/// change a published spec field. Rows whose parameters do (the integration step sets the
/// decision interval) override it with their own `instance_spec_from` derivation.
pub(in crate::catalog) trait HostInstanceSpec {
    fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
        Ok(spec)
    }
}

impl HostInstanceSpec for MountainCarEnv {}
impl HostInstanceSpec for FlappyEnv {}

/// Rows whose instance spec is their own `instance_spec_from` derivation.
macro_rules! instance_spec_from {
    ($($env:ty),+ $(,)?) => {
        $(
            impl HostInstanceSpec for $env {
                fn host_instance_spec(&self, spec: EnvSpec) -> GymnasiumResult<EnvSpec> {
                    self.instance_spec_from(spec)
                }
            }
        )+
    };
}

instance_spec_from!(
    CartPoleEnv,
    AcrobotEnv,
    PendulumEnv,
    MountainCarContinuousEnv,
    PointMassEnv,
);

/// The schema a scalar row publishes, read from the variant's environment type.
fn params_schema_of<E>(_env: &WrappedEnv<E>) -> ParamSchema
where
    E: Env + ParameterizedEnv,
{
    E::params_schema()
}

/// The schema every lane of a vector row publishes, read from the variant's environment type.
fn worker_params_schema_of<E>(_envs: &SyncVectorEnv<WrappedEnv<E>>) -> ParamSchema
where
    E: Env + ParameterizedEnv,
    WrappedEnv<E>: Env,
{
    E::params_schema()
}
