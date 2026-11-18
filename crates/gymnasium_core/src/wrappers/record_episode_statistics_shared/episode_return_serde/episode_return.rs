//! Serde form of accumulated episode returns that keeps NaN and infinities restorable.
//!
//! Binary formats carry the `f64` as is. Human-readable formats such as JSON have no non-finite
//! numbers (`serde_json` writes them as `null` and then refuses `null` for an `f64`), so there a
//! finite return stays a number and a non-finite one is written as the string `"NaN"`, `"inf"` or
//! `"-inf"`. Snapshots holding only finite returns keep their previous form.

use core::fmt;

use serde::de::{Unexpected, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

pub(super) struct EpisodeReturn(pub(super) f64);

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

impl Visitor<'_> for EpisodeReturnVisitor {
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
            _ => Err(E::invalid_value(Unexpected::Str(value), &self)),
        }
    }
}
