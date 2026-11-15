//! The typed parameter-set trait and the environment door every parameter consumer uses.

use std::collections::BTreeMap;

use super::{ParamSchema, ParamWritePolicy};
use crate::env::InfoValue;
use crate::space::BoxSpace;
use crate::{GymnasiumError, Result};

/// A typed environment parameter set.
///
/// Implementors declare a schema and the flat-vector conversion; every codec, provenance map, and
/// search-space projection is derived from those two so they cannot drift apart. Implementors
/// override [`EnvParams::validate`] when a constraint spans more than one field, for example
/// `reset_low < reset_high`, which no per-field domain can express.
pub trait EnvParams: Clone + Sized {
    /// The declared schema; identical for every instance of this type.
    #[must_use]
    fn schema() -> ParamSchema;

    /// The Gymnasium-parity defaults.
    #[must_use]
    fn defaults() -> Self;

    /// This instance as a flat `f64` vector in schema order.
    #[must_use]
    fn to_values(&self) -> Vec<f64>;

    /// Rebuild from a flat `f64` vector in schema order.
    ///
    /// Implementors may assume the vector already passed [`ParamSchema::check_values`]; callers
    /// should prefer [`EnvParams::from_values_checked`], which enforces that plus
    /// [`EnvParams::validate`].
    ///
    /// # Errors
    ///
    /// Implementations may return an error, conventionally
    /// [`GymnasiumError::ValueError`], when `values` cannot be converted into this type, for
    /// example because it has the wrong length or violates a construction invariant.
    fn from_values(values: &[f64]) -> Result<Self>;

    /// Check constraints that span more than one field. Per-field domains are checked by the
    /// schema and must not be repeated here.
    ///
    /// # Errors
    ///
    /// Implementations return an error, conventionally [`GymnasiumError::ValueError`], when a
    /// cross-field constraint is violated. The default accepts every instance.
    fn validate(&self) -> Result<()> {
        Ok(())
    }

    /// The level schema: the searchable parameters plus one field per initial-state component.
    ///
    /// A level is what an environment designer proposes and what a replay pins: the world's
    /// parameters together with the exact state the episode starts from. The default is the
    /// parameter schema alone, which is right for an environment whose initial state is not
    /// worth designing; an environment that publishes initial-state fields names them with the
    /// [`INIT_PREFIX`](super::INIT_PREFIX) and lists them after the parameters.
    #[must_use]
    fn level_schema() -> ParamSchema {
        Self::schema()
    }

    /// Rebuild from a flat vector, enforcing per-field and cross-field validity.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] from [`ParamSchema::check_values`] when `values`
    /// has the wrong length or a value violates its field's kind or domain, and propagates
    /// errors from [`EnvParams::from_values`] and [`EnvParams::validate`].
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
    #[must_use]
    fn to_f32_values(&self) -> Vec<f32> {
        self.to_values()
            .into_iter()
            .map(|value| value as f32)
            .collect()
    }

    /// Whether every field equals its schema default.
    #[must_use]
    fn is_default(&self) -> bool {
        let values = self.to_values();
        let fields = Self::schema().fields();
        values.len() == fields.len()
            && values
                .iter()
                .zip(fields)
                .all(|(value, field)| *value == field.default)
    }

    /// This instance as a full map, one entry per field.
    #[must_use]
    fn to_map(&self) -> BTreeMap<String, InfoValue> {
        Self::schema().values_to_map(&self.to_values())
    }

    /// Only the entries that differ from the schema default.
    ///
    /// This is the reset-provenance form: an environment left at its defaults emits nothing.
    #[must_use]
    fn to_non_default_map(&self) -> BTreeMap<String, InfoValue> {
        Self::schema().values_to_non_default_map(&self.to_values())
    }

    /// Apply a partial map, rejecting unknown names and, when `policy` is [`ParamWritePolicy::DynamicOnly`], static writes.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] from [`ParamSchema::apply_map`] for an unknown
    /// name, a refused `Static` write, a value of the wrong kind or outside its domain, or a
    /// [`EnvParams::to_values`] length that disagrees with the schema, and
    /// propagates errors from [`EnvParams::from_values_checked`]. On error `self` is unchanged.
    fn apply_map(
        &mut self,
        map: &BTreeMap<String, InfoValue>,
        policy: ParamWritePolicy,
    ) -> Result<()> {
        let mut values = self.to_values();
        Self::schema().apply_map(&mut values, map, policy)?;
        *self = Self::from_values_checked(&values)?;
        Ok(())
    }

    /// This instance as `name=value` text in schema order.
    #[must_use]
    fn to_text(&self) -> String {
        Self::schema().values_to_text(&self.to_values())
    }

    /// Apply `name=value` text, rejecting unknown names and, when `require_dynamic`, static writes.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] from [`ParamSchema::apply_text`] for a malformed
    /// assignment, an unknown name, a refused `Static` write, an unparsable, out-of-domain or
    /// inexact literal, or a [`EnvParams::to_values`] length that disagrees with the schema, and
    /// propagates errors from [`EnvParams::from_values_checked`]. On error
    /// `self` is unchanged.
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
    #[must_use]
    fn params(&self) -> &Self::Params;

    /// Validate without changing parameters, state, spaces, or randomness.
    /// Override for additional instance constraints. Preflight cannot guarantee a
    /// third-party provider's later commit succeeds.
    ///
    /// # Errors
    ///
    /// The default returns [`GymnasiumError::ValueError`] when `params` or the current
    /// parameters fail [`ParamSchema::check_values`], when `params` fails
    /// [`EnvParams::validate`], or when `params` changes a `Static` field. Overrides may add
    /// instance-specific rejections.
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
    ///
    /// # Errors
    ///
    /// The default propagates errors from [`ParameterizedEnv::validate_params`] and ignores
    /// `initial_state`. Overrides may also reject an initial state whose length or values the
    /// environment does not accept.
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
    ///
    /// # Errors
    ///
    /// Implementations return an error, conventionally [`GymnasiumError::ValueError`], when
    /// `params` fails validation (see [`ParameterizedEnv::validate_params`]), including a change
    /// to a `Static` field; the previous parameters then remain installed.
    fn set_params(&mut self, params: Self::Params) -> Result<()>;

    /// The declared schema, available without an instance in hand.
    #[must_use]
    fn params_schema() -> ParamSchema
    where
        Self: Sized,
    {
        Self::Params::schema()
    }

    /// The current parameters as a full map.
    #[must_use]
    fn params_map(&self) -> BTreeMap<String, InfoValue> {
        self.params().to_map()
    }

    /// Apply a partial map of `Dynamic` parameters, leaving the rest untouched.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvParams::apply_map`] with [`ParamWritePolicy::DynamicOnly`] (so a `Static`
    /// field is refused) and from [`ParameterizedEnv::set_params`].
    fn set_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> Result<()> {
        let mut params = self.params().clone();
        params.apply_map(map, ParamWritePolicy::DynamicOnly)?;
        self.set_params(params)
    }

    /// The physics-only surface a domain-randomization loop searches.
    ///
    /// See [`ParamSchema::box_space`] for what it includes and why.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`ParamSchema::box_space`].
    fn param_space() -> Result<BoxSpace<f32>>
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
    ///
    /// # Errors
    ///
    /// Propagates errors from [`ParamSchema::box_space`] over [`EnvParams::level_schema`].
    fn level_space() -> Result<BoxSpace<f32>>
    where
        Self: Sized,
    {
        <Self::Params as EnvParams>::level_schema().box_space()
    }

    /// The level schema this environment publishes.
    #[must_use]
    fn level_schema() -> ParamSchema
    where
        Self: Sized,
    {
        <Self::Params as EnvParams>::level_schema()
    }

    /// Apply `name=value` text describing `Dynamic` parameters.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`EnvParams::apply_text`] with `require_dynamic` set (so a `Static`
    /// field is refused) and from [`ParameterizedEnv::set_params`].
    fn set_params_text(&mut self, text: &str) -> Result<()> {
        let mut params = self.params().clone();
        params.apply_text(text, true)?;
        self.set_params(params)
    }
}
