//! Shared mechanics for scalar and vector episode statistics wrappers.

use num_traits::ToPrimitive;

use crate::{GymnasiumError, Result, env::Info};

pub(super) fn checked_next_length(
    length: u64,
    error: impl FnOnce() -> GymnasiumError,
) -> Result<u64> {
    length.checked_add(1).ok_or_else(error)
}

/// Adds a reward converted to `f64`; an unavailable conversion contributes `0.0`.
/// Floating-point NaN and infinities convert successfully and stay in the accumulated return.
/// Both wrappers' `set_state` accept such a return back, so a snapshot taken after it restores.
pub(super) fn add_reward<R: ToPrimitive>(episode_return: &mut f64, reward: &R) {
    *episode_return += reward.to_f64().unwrap_or(0.0);
}

pub(super) fn episode_info(episode_return: f64, episode_length: u64) -> Info {
    let mut episode = Info::new();
    episode.insert("r", episode_return);
    episode.insert("l", episode_length);
    episode
}

/// Serde form of accumulated episode returns that keeps NaN and infinities restorable.
///
/// Binary formats carry the `f64` as is. Human-readable formats such as JSON have no non-finite
/// numbers (`serde_json` writes them as `null` and then refuses `null` for an `f64`), so there a
/// finite return stays a number and a non-finite one is written as the string `"NaN"`, `"inf"` or
/// `"-inf"`. Snapshots holding only finite returns keep their previous form.
#[cfg(feature = "serde")]
pub(super) mod episode_return_serde {
    use core::fmt;

    use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

    struct EpisodeReturn(f64);

    impl Serialize for EpisodeReturn {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let value = self.0;
            if value.is_finite() || !serializer.is_human_readable() {
                serializer.serialize_f64(value)
            } else if value.is_nan() {
                serializer.serialize_str("NaN")
            } else if value.is_sign_positive() {
                serializer.serialize_str("inf")
            } else {
                serializer.serialize_str("-inf")
            }
        }
    }

    impl<'de> Deserialize<'de> for EpisodeReturn {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            if deserializer.is_human_readable() {
                deserializer.deserialize_any(EpisodeReturnVisitor)
            } else {
                deserializer.deserialize_f64(EpisodeReturnVisitor)
            }
        }
    }

    struct EpisodeReturnVisitor;

    impl de::Visitor<'_> for EpisodeReturnVisitor {
        type Value = EpisodeReturn;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(r#"a number, or "NaN", "inf" or "-inf""#)
        }

        fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
            Ok(EpisodeReturn(value))
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "an integral JSON return reads as the nearest f64, as a plain f64 field would"
        )]
        fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
            Ok(EpisodeReturn(value as f64))
        }

        #[expect(
            clippy::cast_precision_loss,
            reason = "an integral JSON return reads as the nearest f64, as a plain f64 field would"
        )]
        fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
            Ok(EpisodeReturn(value as f64))
        }

        fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
            match value {
                "NaN" => Ok(EpisodeReturn(f64::NAN)),
                "inf" => Ok(EpisodeReturn(f64::INFINITY)),
                "-inf" => Ok(EpisodeReturn(f64::NEG_INFINITY)),
                _ => Err(E::invalid_value(de::Unexpected::Str(value), &self)),
            }
        }
    }

    /// `#[serde(with)]` adapter for one return.
    pub(in crate::wrappers) mod single {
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
    }

    /// `#[serde(with)]` adapter for per-lane returns.
    pub(in crate::wrappers) mod lanes {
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
    }
}
