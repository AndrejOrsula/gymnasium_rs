//! Decoding of the reserved parameter, initial-state, and tag keys out of reset options.

use std::collections::BTreeMap;

use super::{INITIAL_STATE_KEY, PARAMS_KEY, TAG_KEY};
use crate::env::InfoValue;
use crate::{GymnasiumError, Result};

/// The decoded, reserved content of a native scalar [`crate::ResetOptions`].
///
/// Produced by [`crate::ResetOptions::native_scalar_reset`]. Every field is optional and absent
/// means "unchanged": absent `params` keeps the environment's sticky parameters, absent
/// `initial_state` draws from the reset distribution, absent `tag` emits no provenance tag.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NativeResetRequest<'request> {
    /// Reseed the environment's RNG for this reset only.
    pub seed: Option<u64>,
    /// A partial parameter map to apply before drawing the initial state.
    pub params: Option<&'request BTreeMap<String, InfoValue>>,
    /// An exact initial state to install instead of drawing one.
    pub initial_state: Option<Vec<f64>>,
    /// An opaque label echoed verbatim into the reset info.
    pub tag: Option<&'request str>,
}

impl<'request> NativeResetRequest<'request> {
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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::UnsupportedResetOptions`] listing every key other than
    /// [`PARAMS_KEY`], [`INITIAL_STATE_KEY`] and [`TAG_KEY`]. Returns
    /// [`GymnasiumError::ValueError`] when `params` is not a map, `initial_state` is not a list
    /// of `F64`, `I64` or `U64` numbers, or `tag` is not a string. Parameter values themselves
    /// are not validated here.
    pub fn decode(seed: Option<u64>, info: &'request BTreeMap<String, InfoValue>) -> Result<Self> {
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
        info: &'request BTreeMap<String, InfoValue>,
    ) -> Result<Self> {
        Self::decode_inner(seed, info, false)
    }

    fn decode_inner(
        seed: Option<u64>,
        info: &'request BTreeMap<String, InfoValue>,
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
