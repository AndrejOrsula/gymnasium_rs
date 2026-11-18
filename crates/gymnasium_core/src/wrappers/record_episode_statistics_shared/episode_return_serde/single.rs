//! `#[serde(with)]` adapter for one return.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::EpisodeReturn;

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "`serde(with)` hands the serializer the field by reference"
)]
pub(in crate::wrappers) fn serialize<S: Serializer>(
    value: &f64,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    EpisodeReturn(*value).serialize(serializer)
}

pub(in crate::wrappers) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<f64, D::Error> {
    EpisodeReturn::deserialize(deserializer).map(|value| value.0)
}
