//! `#[serde(with)]` adapter for per-lane returns.

use serde::{Deserialize, Deserializer, Serializer};

use super::EpisodeReturn;

pub(in crate::wrappers) fn serialize<S: Serializer>(
    values: &[f64],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(values.iter().copied().map(EpisodeReturn))
}

pub(in crate::wrappers) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<f64>, D::Error> {
    Vec::<EpisodeReturn>::deserialize(deserializer)
        .map(|values| values.into_iter().map(|value| value.0).collect())
}
