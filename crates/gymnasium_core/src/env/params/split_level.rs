//! Split level-schema values into parameter writes and an initial state.

use std::collections::BTreeMap;

use crate::ResetOptions;
use crate::env::InfoValue;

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
    /// Typically follows [`super::ParamSchema::split_level_map`]. Empty parameters and an absent
    /// state are omitted, so an empty level gives ordinary empty options. An explicit `Some`
    /// state, including an empty vector, is preserved for provider validation. This conversion
    /// adds no seed or tag and does not validate a provider's coupled parameter/state
    /// constraints. Attach provenance with [`crate::ResetOptions::with_tag`] and seed deliberately
    /// afterward.
    #[must_use]
    pub fn into_reset_options(self) -> ResetOptions {
        let mut options = ResetOptions::new();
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
