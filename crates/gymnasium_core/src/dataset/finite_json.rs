//! Reject non-finite floats during JSON serialization. serde_json normally replaces them with
//! null, losing data that our typed readers cannot recover. Wrapping every nested Serialize call
//! preserves the existing representation. The JSONL writer applies the wrapper both to its
//! bounded pre-write check and to the pass that writes, so a custom serializer that yields a
//! different value on the second call is still refused there; on a direct stream that refusal
//! closes the writer and reports a possible partial record.

use serde::ser::{self, Error as _, SerializeMap};
use serde::{Serialize, Serializer};

pub(super) struct Finite<T>(pub T);

impl<T: Serialize> Serialize for Finite<T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(Checked(serializer))
    }
}

struct Checked<S>(S);

macro_rules! forward {
    ($($method:ident($($name:ident: $ty:ty),*);)*) => { $(
        fn $method(self, $($name: $ty),*) -> Result<Self::Ok, Self::Error> {
            self.0.$method($($name),*)
        }
    )* };
}

macro_rules! compound {
    ($($method:ident($($name:ident: $ty:ty),*) -> $output:ident;)*) => { $(
        fn $method(self, $($name: $ty),*) -> Result<Self::$output, Self::Error> {
            self.0.$method($($name),*).map(Checked)
        }
    )* };
}

impl<S: Serializer> Serializer for Checked<S> {
    type Ok = S::Ok;
    type Error = S::Error;
    type SerializeSeq = Checked<S::SerializeSeq>;
    type SerializeTuple = Checked<S::SerializeTuple>;
    type SerializeTupleStruct = Checked<S::SerializeTupleStruct>;
    type SerializeTupleVariant = Checked<S::SerializeTupleVariant>;
    type SerializeMap = Checked<S::SerializeMap>;
    type SerializeStruct = Checked<S::SerializeStruct>;
    type SerializeStructVariant = Checked<S::SerializeStructVariant>;

    forward! {
        serialize_bool(value: bool);
        serialize_i8(value: i8); serialize_i16(value: i16); serialize_i32(value: i32);
        serialize_i64(value: i64); serialize_i128(value: i128);
        serialize_u8(value: u8); serialize_u16(value: u16); serialize_u32(value: u32);
        serialize_u64(value: u64); serialize_u128(value: u128);
        serialize_char(value: char); serialize_str(value: &str); serialize_bytes(value: &[u8]);
        serialize_none(); serialize_unit(); serialize_unit_struct(name: &'static str);
        serialize_unit_variant(name: &'static str, index: u32, variant: &'static str);
    }

    fn serialize_f32(self, value: f32) -> Result<Self::Ok, Self::Error> {
        if !value.is_finite() {
            return Err(S::Error::custom(
                "non-finite float cannot be represented in dataset JSON",
            ));
        }
        self.0.serialize_f32(value)
    }

    fn serialize_f64(self, value: f64) -> Result<Self::Ok, Self::Error> {
        if !value.is_finite() {
            return Err(S::Error::custom(
                "non-finite float cannot be represented in dataset JSON",
            ));
        }
        self.0.serialize_f64(value)
    }

    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        self.0.serialize_some(&Finite(value))
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        self.0.serialize_newtype_struct(name, &Finite(value))
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        self.0
            .serialize_newtype_variant(name, index, variant, &Finite(value))
    }

    compound! {
        serialize_seq(len: Option<usize>) -> SerializeSeq;
        serialize_tuple(len: usize) -> SerializeTuple;
        serialize_tuple_struct(name: &'static str, len: usize) -> SerializeTupleStruct;
        serialize_tuple_variant(name: &'static str, index: u32, variant: &'static str, len: usize) -> SerializeTupleVariant;
        serialize_map(len: Option<usize>) -> SerializeMap;
        serialize_struct(name: &'static str, len: usize) -> SerializeStruct;
        serialize_struct_variant(name: &'static str, index: u32, variant: &'static str, len: usize) -> SerializeStructVariant;
    }

    fn collect_str<T: ?Sized + std::fmt::Display>(
        self,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        self.0.collect_str(value)
    }

    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}

macro_rules! sequence {
    ($($trait:ident, $method:ident;)*) => { $(
        impl<S: ser::$trait> ser::$trait for Checked<S> {
            type Ok = S::Ok;
            type Error = S::Error;
            fn $method<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
                self.0.$method(&Finite(value))
            }
            fn end(self) -> Result<Self::Ok, Self::Error> { self.0.end() }
        }
    )* };
}

sequence! {
    SerializeSeq, serialize_element;
    SerializeTuple, serialize_element;
    SerializeTupleStruct, serialize_field;
    SerializeTupleVariant, serialize_field;
}

impl<S: SerializeMap> SerializeMap for Checked<S> {
    type Ok = S::Ok;
    type Error = S::Error;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
        self.0.serialize_key(&Finite(key))
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        self.0.serialize_value(&Finite(value))
    }
    fn serialize_entry<K: ?Sized + Serialize, V: ?Sized + Serialize>(
        &mut self,
        key: &K,
        value: &V,
    ) -> Result<(), Self::Error> {
        self.0.serialize_entry(&Finite(key), &Finite(value))
    }
    fn end(self) -> Result<Self::Ok, Self::Error> {
        self.0.end()
    }
}

macro_rules! structure {
    ($($trait:ident;)*) => { $(
        impl<S: ser::$trait> ser::$trait for Checked<S> {
            type Ok = S::Ok;
            type Error = S::Error;
            fn serialize_field<T: ?Sized + Serialize>(&mut self, key: &'static str, value: &T) -> Result<(), Self::Error> {
                self.0.serialize_field(key, &Finite(value))
            }
            fn skip_field(&mut self, key: &'static str) -> Result<(), Self::Error> { self.0.skip_field(key) }
            fn end(self) -> Result<Self::Ok, Self::Error> { self.0.end() }
        }
    )* };
}

structure! { SerializeStruct; SerializeStructVariant; }

#[cfg(test)]
mod tests {
    use super::Finite;
    use crate::dataset::{
        AutoResetMode, DatasetMetadata, Episode, JsonlTrajectoryWriter, ResetRecord, TensorRecord,
        TrajectoryBatch, Transition,
    };
    use crate::{Info, InfoValue};

    #[test]
    fn recursive_admission_preserves_finite_wire_shapes_and_calls_serializers_once() {
        struct Once(std::cell::Cell<u32>);
        impl serde::Serialize for Once {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                assert!(serializer.is_human_readable());
                self.0.set(self.0.get() + 1);
                serializer.serialize_f64(f64::NAN)
            }
        }

        #[derive(serde::Serialize)]
        enum Payload {
            Unit,
            Newtype(Option<f64>),
            Tuple(f32, f64),
            Struct {
                values: std::collections::BTreeMap<String, Vec<f64>>,
            },
        }
        for value in [
            1.25,
            -0.0,
            f64::MAX,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let payloads = [
                Payload::Newtype(Some(value)),
                Payload::Tuple(0.0, value),
                Payload::Struct {
                    values: std::collections::BTreeMap::from([("values".to_owned(), vec![value])]),
                },
            ];
            for payload in payloads {
                let result = serde_json::to_vec(&Finite(&payload));
                if value.is_finite() {
                    assert_eq!(
                        result.expect("finite payload should serialize"),
                        serde_json::to_vec(&payload).expect("finite payload should serialize")
                    );
                } else {
                    assert!(result.is_err());
                }
            }
        }
        for payload in [Payload::Unit, Payload::Newtype(None)] {
            assert_eq!(
                serde_json::to_vec(&Finite(&payload))
                    .expect("finite wrapped payload should serialize"),
                serde_json::to_vec(&payload).expect("finite payload should serialize")
            );
        }
        let once = Once(std::cell::Cell::new(0));
        assert!(serde_json::to_vec(&Finite(&once)).is_err());
        assert_eq!(once.0.get(), 1);
    }

    fn batch() -> TrajectoryBatch<f32, f32, f32> {
        let tensor =
            || TensorRecord::new(vec![1], vec![0.0]).expect("valid one-element tensor fixture");
        TrajectoryBatch::new(
            DatasetMetadata::new("finite", "rs/test"),
            vec![Episode {
                worker_index: None,
                auto_reset_mode: AutoResetMode::SameStep,
                reset: ResetRecord {
                    observation: tensor(),
                    info: Info::new(),
                },
                transitions: vec![Transition {
                    observation: tensor(),
                    action: tensor(),
                    reward: 1.0,
                    terminated: true,
                    truncated: false,
                    final_observation: Some(tensor()),
                    info: Info::new(),
                }],
            }],
        )
    }

    fn poison(batch: &mut TrajectoryBatch<f32, f32, f32>, slot: &str, value: f32) {
        let episode = &mut batch.episodes[0];
        let nested = || {
            let mut inner = Info::new();
            inner.insert("number", f64::from(value));
            let mut outer = Info::new();
            outer.insert("nested", vec![InfoValue::Map(inner.into_inner())]);
            outer
        };
        match slot {
            "reset_observation" => episode.reset.observation.values[0] = value,
            "observation" => episode.transitions[0].observation.values[0] = value,
            "action" => episode.transitions[0].action.values[0] = value,
            "reward" => episode.transitions[0].reward = value,
            "final_observation" => {
                episode.transitions[0]
                    .final_observation
                    .as_mut()
                    .expect("seeded episode has a final observation")
                    .values[0] = value;
            }
            "reset_info" => episode.reset.info = nested(),
            "info" => episode.transitions[0].info = nested(),
            _ => unreachable!(),
        }
    }

    #[test]
    fn writers_reject_nonfinite_json_payloads_in_every_record_position() {
        for slot in [
            "reset_observation",
            "observation",
            "action",
            "reward",
            "final_observation",
            "reset_info",
            "info",
        ] {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut batch = batch();
                poison(&mut batch, slot, value);
                let mut writer = JsonlTrajectoryWriter::new(Vec::new());
                let error = writer.write_batch(&batch).expect_err(slot);
                assert!(error.to_string().contains("non-finite"), "{slot}: {error}");
                #[cfg(feature = "arrow")]
                if slot == "reward" {
                    // Arrow's native Float64 reward column represents IEEE values losslessly.
                    let record = batch
                        .to_arrow_record_batch()
                        .expect("Arrow record batch should preserve non-finite rewards");
                    let rewards = record
                        .column_by_name("reward")
                        .expect("Arrow record batch should contain the reward column")
                        .as_any()
                        .downcast_ref::<arrow_array::Float64Array>()
                        .expect("Arrow reward column should use Float64");
                    let stored = rewards.value(1);
                    assert!(if value.is_nan() {
                        stored.is_nan()
                    } else {
                        stored == f64::from(value)
                    });
                } else {
                    let error = batch.to_arrow_record_batch().expect_err(slot);
                    assert!(error.to_string().contains("non-finite"), "{slot}: {error}");
                }
            }
        }
    }

    #[test]
    fn nonfinite_rejection_preserves_transactional_destination() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let directory = std::env::temp_dir().join(format!(
            "gymnasium-finite-json-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("test clock should be after the Unix epoch")
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).expect("create transactional JSONL fixture directory");
        let mut invalid = batch();
        poison(&mut invalid, "info", f32::NAN);
        let destination = directory.join("episode.jsonl");
        std::fs::write(&destination, b"previous output").expect("seed existing JSONL destination");
        let mut writer =
            JsonlTrajectoryWriter::create(&destination).expect("create transactional JSONL writer");
        writer
            .write_batch(&batch())
            .expect("write valid JSONL fixture batch");
        assert!(writer.write_batch(&invalid).is_err());
        assert!(writer.finish().is_err());
        assert_eq!(
            std::fs::read(&destination).expect("read preserved JSONL destination"),
            b"previous output"
        );
        #[cfg(feature = "arrow")]
        {
            use crate::dataset::{ArrowIpcTrajectoryWriter, TrajectoryWriter};
            let destination = directory.join("episode.arrow");
            std::fs::write(&destination, b"previous output")
                .expect("seed existing Arrow destination");
            let mut writer = ArrowIpcTrajectoryWriter::create(&destination, &invalid)
                .expect("create transactional Arrow writer");
            assert!(writer.write_batch(&invalid).is_err());
            assert!(writer.finish().is_err());
            assert_eq!(
                std::fs::read(&destination).expect("read preserved Arrow destination"),
                b"previous output"
            );
        }
        let files: Vec<_> = std::fs::read_dir(&directory)
            .expect("list fixture output directory")
            .map(|entry| entry.expect("read fixture directory entry").file_name())
            .collect();
        assert!(
            files
                .iter()
                .all(|name| !name.to_string_lossy().starts_with('.'))
        );
        std::fs::remove_dir_all(directory).expect("remove transactional fixture directory");
    }
}
