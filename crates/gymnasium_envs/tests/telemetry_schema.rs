//! Schema tests for the rollout telemetry lifecycle contract.
//!
//! The contract lives in `gymnasium_core::telemetry`. These tests capture the
//! real emission surface of the recorded-rollout operations and pin the
//! required lifecycle-span fields (run correlation, schema version), the
//! field vocabulary, and the payload privacy deny-list.

#![cfg(all(feature = "ndarray", feature = "dataset"))]

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

use gymnasium_core::{
    telemetry::{
        FORBIDDEN_TELEMETRY_FIELDS, RUN_ID_FIELD, TELEMETRY_SCHEMA_FIELD, TELEMETRY_SCHEMA_VERSION,
    },
    GymnasiumResult, TrajectoryBatch, TrajectoryWriter, VectorAutoResetMode,
};
use gymnasium_envs::{
    NativeEnvCatalog, NativeRolloutChunking, NativeRolloutConfig, NativeRolloutRecorder,
    NativeVectorRolloutConfig, CART_POLE_ID,
};

/// Minimal capturing subscriber: records every span's name/fields and every
/// event's fields exactly as emitted, without filtering.
#[derive(Clone, Default)]
struct Recorder {
    state: Arc<Mutex<Captured>>,
}

#[derive(Default)]
struct Captured {
    spans: Vec<CapturedSpan>,
    events: Vec<BTreeMap<String, String>>,
    next_span_id: u64,
}

struct CapturedSpan {
    name: String,
    fields: BTreeMap<String, String>,
}

struct FieldMap<'a>(&'a mut BTreeMap<String, String>);

impl tracing::field::Visit for FieldMap<'_> {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0
            .insert(field.name().to_string(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0.insert(field.name().to_string(), value.to_string());
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.0.insert(field.name().to_string(), value.to_string());
    }

    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
        self.0.insert(field.name().to_string(), value.to_string());
    }

    fn record_bool(&mut self, field: &tracing::field::Field, value: bool) {
        self.0.insert(field.name().to_string(), value.to_string());
    }
}

impl tracing::Subscriber for Recorder {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        let mut state = self.state.lock().unwrap();
        let mut fields = BTreeMap::new();
        span.record(&mut FieldMap(&mut fields));
        state.spans.push(CapturedSpan {
            name: span.metadata().name().to_string(),
            fields,
        });
        state.next_span_id += 1;
        tracing::span::Id::from_u64(state.next_span_id)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = BTreeMap::new();
        event.record(&mut FieldMap(&mut fields));
        self.state.lock().unwrap().events.push(fields);
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

impl Recorder {
    fn capture<T>(run: impl FnOnce() -> T) -> (Captured, T) {
        let recorder = Self::default();
        let state = Arc::clone(&recorder.state);
        let output = tracing::subscriber::with_default(recorder, run);
        let captured = std::mem::take(&mut *state.lock().unwrap());
        (captured, output)
    }
}

impl Captured {
    fn spans_named(&self, name: &str) -> Vec<&CapturedSpan> {
        self.spans.iter().filter(|span| span.name == name).collect()
    }

    fn all_field_names(&self) -> BTreeSet<&str> {
        self.spans
            .iter()
            .flat_map(|span| span.fields.keys())
            .chain(self.events.iter().flat_map(|event| event.keys()))
            .map(String::as_str)
            .collect()
    }
}

fn is_lowercase_hex_run_id(value: &str) -> bool {
    value.len() == 32
        && value
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

fn assert_lifecycle_correlation(span: &CapturedSpan) -> String {
    let run_id = span.fields.get(RUN_ID_FIELD).unwrap_or_else(|| {
        panic!(
            "lifecycle span '{}' must record the '{RUN_ID_FIELD}' field; got {:?}",
            span.name, span.fields
        )
    });
    assert!(
        is_lowercase_hex_run_id(run_id),
        "'{RUN_ID_FIELD}' must be 32 lowercase hex digits, got '{run_id}'"
    );
    assert_eq!(
        span.fields.get(TELEMETRY_SCHEMA_FIELD),
        Some(&TELEMETRY_SCHEMA_VERSION.to_string()),
        "lifecycle span '{}' must record '{TELEMETRY_SCHEMA_FIELD}'; got {:?}",
        span.name,
        span.fields
    );
    run_id.clone()
}

/// Writer seam that accepts batches without recording payloads anywhere.
#[derive(Default)]
struct NullWriter;

impl TrajectoryWriter<f32, usize, f32> for NullWriter {
    fn write_batch(&mut self, _batch: &TrajectoryBatch<f32, usize, f32>) -> GymnasiumResult<()> {
        Ok(())
    }

    fn finish(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }
}

#[test]
fn scalar_rollout_lifecycle_span_records_run_correlation_and_schema_version() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    let (captured, rollout) = Recorder::capture(|| {
        recorder.record_rollout(NativeRolloutConfig::new(CART_POLE_ID, 5).with_seed(7))
    });
    rollout.unwrap();

    let spans = captured.spans_named("gymnasium.rollout.record");
    assert_eq!(spans.len(), 1, "exactly one scalar rollout lifecycle span");
    let span = spans[0];
    let first_run_id = assert_lifecycle_correlation(span);
    for (field, expected) in [
        ("environment_id", CART_POLE_ID),
        ("execution", "scalar"),
        ("requested_steps", "5"),
        ("seed", "7"),
    ] {
        assert_eq!(
            span.fields.get(field).map(String::as_str),
            Some(expected),
            "required field '{field}' on {:?}",
            span.fields
        );
    }
    assert!(
        captured.events.iter().any(
            |event| event.contains_key("recorded_steps") && event.contains_key("episode_count")
        ),
        "completion summary event must report recorded_steps/episode_count"
    );

    // A second rollout is a new lifecycle unit with a fresh run ID.
    let (captured_again, rollout_again) = Recorder::capture(|| {
        recorder.record_rollout(NativeRolloutConfig::new(CART_POLE_ID, 5).with_seed(7))
    });
    rollout_again.unwrap();
    let second_run_id =
        assert_lifecycle_correlation(captured_again.spans_named("gymnasium.rollout.record")[0]);
    assert_ne!(
        first_run_id, second_run_id,
        "each rollout operation must generate its own run ID"
    );
}

#[test]
fn vector_rollout_lifecycle_span_records_vector_required_fields() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    let (captured, rollout) = Recorder::capture(|| {
        recorder.record_vector_rollout(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 4)
                .with_seed(3)
                .with_auto_reset_mode(VectorAutoResetMode::NextStep),
        )
    });
    rollout.unwrap();

    let spans = captured.spans_named("gymnasium.rollout.record");
    assert_eq!(spans.len(), 1, "exactly one vector rollout lifecycle span");
    let span = spans[0];
    assert_lifecycle_correlation(span);
    for (field, expected) in [
        ("environment_id", CART_POLE_ID),
        ("execution", "vector"),
        ("requested_steps", "4"),
        ("seed", "3"),
        ("num_envs", "2"),
        ("auto_reset_mode", "next_step"),
    ] {
        assert_eq!(
            span.fields.get(field).map(String::as_str),
            Some(expected),
            "required field '{field}' on {:?}",
            span.fields
        );
    }
}

#[test]
fn streamed_rollout_lifecycle_spans_record_chunking_and_fresh_run_ids() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    let chunking = NativeRolloutChunking::new(1).unwrap();

    let (captured, reports) = Recorder::capture(|| {
        let mut writer = NullWriter;
        let scalar = recorder.record_rollout_to(
            NativeRolloutConfig::new(CART_POLE_ID, 5).with_seed(1),
            chunking,
            &mut writer,
        );
        let vector = recorder.record_vector_rollout_to(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 4).with_seed(1),
            chunking,
            &mut writer,
        );
        (scalar, vector)
    });
    reports.0.unwrap();
    reports.1.unwrap();

    let spans = captured.spans_named("gymnasium.rollout.record_to");
    assert_eq!(spans.len(), 2, "one lifecycle span per streamed operation");
    let mut run_ids = BTreeSet::new();
    for span in &spans {
        run_ids.insert(assert_lifecycle_correlation(span));
        assert_eq!(
            span.fields.get("episodes_per_chunk").map(String::as_str),
            Some("1"),
            "streamed lifecycle spans must record the chunking policy: {:?}",
            span.fields
        );
        assert!(
            span.fields.contains_key("environment_id")
                && span.fields.contains_key("execution")
                && span.fields.contains_key("requested_steps")
                && span.fields.contains_key("seed"),
            "streamed lifecycle spans keep the record fields: {:?}",
            span.fields
        );
    }
    assert_eq!(
        run_ids.len(),
        2,
        "each streamed operation is its own lifecycle unit with a fresh run ID"
    );
    assert!(
        captured
            .events
            .iter()
            .any(|event| event.contains_key("chunks_written")
                && event.contains_key("episodes_written")),
        "streaming completion summaries must report chunk/episode counts"
    );
}

#[test]
fn rollout_telemetry_stays_payload_free_and_inside_the_contract_vocabulary() {
    let (captured, result) = Recorder::capture(|| {
        let catalog = NativeEnvCatalog::new()?;
        let recorder = NativeRolloutRecorder::new(&catalog);
        recorder.record_rollout(NativeRolloutConfig::new(CART_POLE_ID, 5).with_seed(7))?;
        recorder.record_vector_rollout(NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 4))?;
        let mut writer = NullWriter;
        recorder.record_rollout_to(
            NativeRolloutConfig::new(CART_POLE_ID, 5),
            NativeRolloutChunking::new(1)?,
            &mut writer,
        )?;
        Ok::<_, gymnasium_core::GymnasiumError>(())
    });
    result.unwrap();

    let observed = captured.all_field_names();
    assert!(!observed.is_empty(), "capture must observe telemetry");

    // Privacy: no per-transition payload name may appear anywhere.
    for forbidden in FORBIDDEN_TELEMETRY_FIELDS {
        assert!(
            !observed.contains(forbidden),
            "transition payload field '{forbidden}' must never appear in telemetry; observed {observed:?}"
        );
    }

    // Schema: the complete field vocabulary of this surface is enumerated by
    // the contract. A new field must be added here (and to the contract docs)
    // deliberately, keeping cardinality and privacy reviewed.
    let allowed: BTreeSet<&str> = [
        RUN_ID_FIELD,
        TELEMETRY_SCHEMA_FIELD,
        "message",
        "environment_id",
        "execution",
        "requested_steps",
        "seed",
        "num_envs",
        "auto_reset_mode",
        "episodes_per_chunk",
        "recorded_steps",
        "episode_count",
        "chunks_written",
        "episodes_written",
        "environment_count",
        "alias_count",
        "entry_point",
        "environment_type",
        "factory_type",
        "requested_type",
        "action_kind",
    ]
    .into_iter()
    .collect();
    let unexpected: Vec<&str> = observed.difference(&allowed).copied().collect();
    assert!(
        unexpected.is_empty(),
        "telemetry fields outside the documented contract vocabulary: {unexpected:?}"
    );
}
