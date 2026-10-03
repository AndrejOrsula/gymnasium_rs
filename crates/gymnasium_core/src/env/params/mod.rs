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

use crate::env::InfoValue;

mod field;
mod reset_request;
mod schema;
#[cfg(test)]
mod tests;
mod traits;

pub use field::{ParamField, ParamKind, ParamMutability, Scale};
pub use reset_request::NativeResetRequest;
pub use schema::ParamSchema;
pub use traits::{EnvParams, ParameterizedEnv};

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
