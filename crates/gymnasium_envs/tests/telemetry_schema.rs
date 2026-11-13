//! Schema tests for the rollout telemetry lifecycle contract.
//!
//! The contract lives in `gymnasium_core::telemetry`. These tests capture the
//! real emission surface of the recorded-rollout operations and pin the
//! required lifecycle-span fields (run correlation, schema version), the
//! field vocabulary, and the payload privacy deny-list.

#![cfg(all(feature = "ndarray", feature = "dataset"))]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::sync::{Arc, LazyLock, Mutex};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::subscriber::Interest;
use tracing::{Dispatch, Event, Metadata, Subscriber};

use gymnasium_core::telemetry::{
    FORBIDDEN_TELEMETRY_FIELDS, RUN_ID_FIELD, TELEMETRY_SCHEMA_FIELD, TELEMETRY_SCHEMA_VERSION,
};
use gymnasium_core::{
    DType, Env, GymnasiumError, GymnasiumResult, InfoValue, JsonlTrajectoryWriter, RenderMode,
    TrajectoryBatch, TrajectoryWriter, VectorAutoResetMode, VectorEnv,
};
use gymnasium_envs::{
    CART_POLE_ID, NativeEnvCatalog, NativeEnvConfig, NativeRolloutChunking, NativeRolloutConfig,
    NativeRolloutRecorder, NativeVectorEnvConfig, NativeVectorRolloutConfig, POINT_MASS_ID,
};

/// A second dispatcher kept alive for the whole test binary.
///
/// While at most one dispatcher was live at the last dispatcher registration, tracing-core 0.1
/// takes a newly reached callsite's interest from the reaching thread's default subscriber alone
/// (`callsite.rs:543-566`). A test reaching an instrumented path without a subscriber while
/// another test's capture is the only live dispatcher would cache that callsite as never enabled,
/// and the capture would miss it. With this one alive too, interest is combined across every live
/// dispatcher instead. One window remains upstream: a registration that read the single-dispatcher
/// state just before the first capture started can still store its stale interest afterwards.
static INTEREST_KEEPER: LazyLock<Dispatch> = LazyLock::new(|| Dispatch::new(InterestKeeper));

struct InterestKeeper;

impl Subscriber for InterestKeeper {
    fn register_callsite(&self, _metadata: &'static Metadata<'static>) -> Interest {
        Interest::sometimes()
    }

    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        false
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, _event: &Event<'_>) {}

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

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
    span_positions: BTreeMap<u64, usize>,
}

struct CapturedSpan {
    name: String,
    fields: BTreeMap<String, String>,
}

struct FieldMap<'fields>(&'fields mut BTreeMap<String, String>);

impl Visit for FieldMap<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        self.0
            .insert(field.name().to_string(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().to_string(), value.to_string());
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0.insert(field.name().to_string(), value.to_string());
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.0.insert(field.name().to_string(), value.to_string());
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.0.insert(field.name().to_string(), value.to_string());
    }
}

impl Subscriber for Recorder {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let mut state = self.state.lock().unwrap();
        let mut fields = BTreeMap::new();
        span.record(&mut FieldMap(&mut fields));
        state.next_span_id += 1;
        let id = state.next_span_id;
        let position = state.spans.len();
        state.span_positions.insert(id, position);
        state.spans.push(CapturedSpan {
            name: span.metadata().name().to_string(),
            fields,
        });
        Id::from_u64(id)
    }

    fn record(&self, span: &Id, values: &Record<'_>) {
        let mut state = self.state.lock().unwrap();
        let position = state.span_positions[&span.into_u64()];
        values.record(&mut FieldMap(&mut state.spans[position].fields));
    }

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut fields = BTreeMap::new();
        event.record(&mut FieldMap(&mut fields));
        self.state.lock().unwrap().events.push(fields);
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

impl Recorder {
    fn capture<T>(run: impl FnOnce() -> T) -> (Captured, T) {
        let recorder = Self::default();
        let state = Arc::clone(&recorder.state);
        LazyLock::force(&INTEREST_KEEPER);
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

impl<A: DType> TrajectoryWriter<f32, A, f32> for NullWriter {
    fn write_batch(&mut self, _batch: &TrajectoryBatch<f32, A, f32>) -> GymnasiumResult<()> {
        Ok(())
    }

    fn finish(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }
}

#[test]
fn capture_retains_deferred_fields_on_the_correct_span() {
    let (captured, ()) = Recorder::capture(|| {
        let first = tracing::info_span!("capture.first", environment_id = tracing::field::Empty);
        let second = tracing::info_span!("capture.second", environment_id = tracing::field::Empty);
        second.record("environment_id", POINT_MASS_ID);
        first.record("environment_id", CART_POLE_ID);
    });
    for (name, id) in [
        ("capture.first", CART_POLE_ID),
        ("capture.second", POINT_MASS_ID),
    ] {
        assert_eq!(captured.spans_named(name)[0].fields["environment_id"], id);
    }
}

/// Inputs that resolve to another canonical implementation ID: a merged row's default, the
/// registry alias of such a row, and a plain registry alias.
const ALIASED_FAMILIES: [(bool, &str, &str); 3] = [
    (false, "rs/maze/maze", "rs/maze/maze"),
    (
        true,
        "rs/classic_control/cartpole",
        "rs/classic_control/cart_pole",
    ),
    (true, "rs/classic_control/pointmass", POINT_MASS_ID),
];

fn construct(
    catalog: &NativeEnvCatalog,
    continuous: bool,
    vector: bool,
    id: &str,
    workers: usize,
    render_mode: RenderMode,
) -> GymnasiumResult<()> {
    let scalar_cfg = NativeEnvConfig::new(id).with_render_mode(render_mode.clone());
    let vector_cfg = NativeVectorEnvConfig::new(id, workers).with_render_mode(render_mode);
    match (continuous, vector) {
        (false, false) => catalog
            .make_discrete(scalar_cfg)
            .and_then(|mut env| env.close()),
        (true, false) => catalog
            .make_continuous(scalar_cfg)
            .and_then(|mut env| env.close()),
        (false, true) => catalog
            .make_discrete_vector(vector_cfg)
            .and_then(|mut env| env.close()),
        (true, true) => catalog
            .make_continuous_vector(vector_cfg)
            .and_then(|mut env| env.close()),
    }
}

#[test]
fn construction_records_canonical_ids_after_lookup_even_on_later_failure() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for (continuous, alias, canonical) in ALIASED_FAMILIES {
        for vector in [false, true] {
            for invalid_render in [false, true] {
                let render_mode = if invalid_render {
                    RenderMode::Other("untrusted-custom-render".to_string())
                } else {
                    RenderMode::None
                };
                let (captured, result) = Recorder::capture(|| {
                    construct(&catalog, continuous, vector, alias, 2, render_mode)
                });
                assert_eq!(result.is_err(), invalid_render);
                let spans = captured.spans_named("gymnasium.native.construct");
                assert_eq!(spans.len(), 1);
                assert_eq!(spans[0].fields["environment_id"], canonical);
                for span in &captured.spans {
                    if let Some(id) = span.fields.get("environment_id") {
                        assert_eq!(id, canonical, "nested span {}", span.name);
                    }
                }
            }
        }
    }
}

#[test]
fn construction_does_not_record_unresolved_ids_or_reorder_vector_validation() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let unknown = format!("rs/unregistered\u{85}{}", "x".repeat(2048));
    for continuous in [false, true] {
        for vector in [false, true] {
            for workers in [0, 2] {
                let run = || {
                    construct(
                        &catalog,
                        continuous,
                        vector,
                        &unknown,
                        workers,
                        RenderMode::None,
                    )
                };
                let disabled = tracing::subscriber::with_default(
                    tracing::subscriber::NoSubscriber::default(),
                    run,
                )
                .unwrap_err();
                let (captured, result) = Recorder::capture(run);
                let error = result.unwrap_err();
                assert_eq!(error.to_string(), disabled.to_string());
                assert_eq!(
                    std::mem::discriminant(&error),
                    std::mem::discriminant(&disabled)
                );
                if vector && workers == 0 {
                    assert!(matches!(error, GymnasiumError::InvalidConfigError(_)));
                    assert_eq!(
                        error.to_string(),
                        "Invalid environment configuration: Native vector env requires num_envs to be greater than zero"
                    );
                } else {
                    assert!(matches!(error, GymnasiumError::ValueError(_)));
                }
                let spans = captured.spans_named("gymnasium.native.construct");
                assert_eq!(spans.len(), 1);
                assert!(
                    !spans[0].fields.contains_key("environment_id"),
                    "unresolved ID was recorded"
                );
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum RecordingRoute {
    Scalar,
    Vector,
    StreamScalar,
    StreamVector,
}

#[test]
fn materialized_vector_rollouts_preserve_constructor_admission_precedence() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    for (continuous, alias, _) in ALIASED_FAMILIES {
        let wrong_family = if continuous {
            "rs/toy_text/taxi"
        } else {
            POINT_MASS_ID
        };
        for id in [alias, "rs/unregistered", wrong_family]
            .into_iter()
            .chain(catalog.resident_only_ids())
        {
            let expected = construct(&catalog, continuous, true, id, 0, RenderMode::None)
                .unwrap_err()
                .to_string();
            for invalid_provenance in [1, 2, 0] {
                let mut cfg = NativeVectorRolloutConfig::new(id, 0, 2);
                if invalid_provenance == 1 {
                    cfg = cfg.with_params_map(BTreeMap::from([(
                        "not_a_parameter".to_owned(),
                        InfoValue::F64(1.0),
                    )]));
                } else if invalid_provenance == 2 {
                    cfg = cfg.with_tag("env_params", "not_a_parameter=1");
                }
                let run = || {
                    if continuous {
                        recorder
                            .record_continuous_vector_rollout(cfg.clone())
                            .map(|_| ())
                    } else {
                        recorder.record_vector_rollout(cfg.clone()).map(|_| ())
                    }
                };
                let disabled = tracing::subscriber::with_default(
                    tracing::subscriber::NoSubscriber::default(),
                    run,
                )
                .unwrap_err();
                let (captured, result) = Recorder::capture(run);
                let error = result.unwrap_err();
                assert_eq!(
                    error.to_string(),
                    expected,
                    "{id}, provenance={invalid_provenance}"
                );
                assert_eq!(error.to_string(), disabled.to_string());
                let spans = captured.spans_named("gymnasium.rollout.record");
                assert_eq!(spans.len(), 1);
                assert_lifecycle_correlation(spans[0]);
                assert!(!spans[0].fields.contains_key("environment_id"));
            }
        }
    }
}

/// Streamed vector doors admit the host/size check before parameter provenance, exactly like
/// the materialized doors and the constructors: zero lanes with an invalid parameter map or a
/// mismatched `env_params` tag reports the error the zero-lane constructor reports for the same
/// ID (a size refusal, or the unsupported-capability refusal of a resident-only ID), before any
/// ID resolution is recorded and with zero chunk writes.
#[test]
fn streamed_vector_rollouts_preserve_constructor_admission_precedence() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    let chunking = NativeRolloutChunking::new(1).unwrap();
    for (continuous, alias, _) in ALIASED_FAMILIES {
        let wrong_family = if continuous {
            "rs/toy_text/taxi"
        } else {
            POINT_MASS_ID
        };
        for id in [alias, "rs/unregistered", wrong_family]
            .into_iter()
            .chain(catalog.resident_only_ids())
        {
            let expected = construct(&catalog, continuous, true, id, 0, RenderMode::None)
                .unwrap_err()
                .to_string();
            for invalid_provenance in [1, 2, 0] {
                let mut cfg = NativeVectorRolloutConfig::new(id, 0, 2);
                if invalid_provenance == 1 {
                    cfg = cfg.with_params_map(BTreeMap::from([(
                        "not_a_parameter".to_owned(),
                        InfoValue::F64(1.0),
                    )]));
                } else if invalid_provenance == 2 {
                    cfg = cfg.with_tag("env_params", "not_a_parameter=1");
                }
                let run = || {
                    let mut writer = NullWriter;
                    if continuous {
                        recorder
                            .record_continuous_vector_rollout_to_with_observer(
                                cfg.clone(),
                                chunking,
                                &mut writer,
                                |_, _| Ok(()),
                                |_| Ok(()),
                            )
                            .map(|_| ())
                    } else {
                        recorder
                            .record_vector_rollout_to(cfg.clone(), chunking, &mut writer)
                            .map(|_| ())
                    }
                };
                let disabled = tracing::subscriber::with_default(
                    tracing::subscriber::NoSubscriber::default(),
                    run,
                )
                .unwrap_err();
                let (captured, result) = Recorder::capture(run);
                let error = result.unwrap_err();
                let GymnasiumError::StreamedRolloutError {
                    chunks_written: 0,
                    source,
                } = &error
                else {
                    panic!("{id}, provenance={invalid_provenance}: unexpected {error:?}");
                };
                assert_eq!(
                    source.to_string(),
                    expected,
                    "{id}, provenance={invalid_provenance}"
                );
                assert_eq!(error.to_string(), disabled.to_string());
                let spans = captured.spans_named("gymnasium.rollout.record_to");
                assert_eq!(spans.len(), 1);
                assert_lifecycle_correlation(spans[0]);
                assert!(!spans[0].fields.contains_key("environment_id"));
            }
        }
    }
}

impl RecordingRoute {
    const ALL: [Self; 4] = [
        Self::Scalar,
        Self::Vector,
        Self::StreamScalar,
        Self::StreamVector,
    ];

    const fn span_name(self) -> &'static str {
        match self {
            Self::Scalar | Self::Vector => "gymnasium.rollout.record",
            Self::StreamScalar | Self::StreamVector => "gymnasium.rollout.record_to",
        }
    }

    fn run(
        self,
        recorder: &NativeRolloutRecorder<'_>,
        continuous: bool,
        id: &str,
        params: BTreeMap<String, InfoValue>,
    ) -> GymnasiumResult<Vec<u8>> {
        let scalar = NativeRolloutConfig::new(id, 2).with_params_map(params.clone());
        let vector = NativeVectorRolloutConfig::new(id, 2, 2).with_params_map(params);
        let chunking = NativeRolloutChunking::new(1).unwrap();
        let mut bytes = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut bytes);
        match (self, continuous) {
            (Self::Scalar, false) => recorder
                .record_rollout(scalar)
                .and_then(|rollout| writer.write_batch(rollout.trajectory_batch())),
            (Self::Scalar, true) => recorder
                .record_continuous_rollout(scalar)
                .and_then(|rollout| writer.write_batch(rollout.trajectory_batch())),
            (Self::Vector, false) => recorder
                .record_vector_rollout(vector)
                .and_then(|rollout| writer.write_batch(rollout.trajectory_batch())),
            (Self::Vector, true) => recorder
                .record_continuous_vector_rollout(vector)
                .and_then(|rollout| writer.write_batch(rollout.trajectory_batch())),
            (Self::StreamScalar, false) => recorder
                .record_rollout_to(scalar, chunking, &mut writer)
                .map(|_| ()),
            (Self::StreamScalar, true) => recorder
                .record_continuous_rollout_to_with_observer(
                    scalar,
                    chunking,
                    &mut writer,
                    |_, _| Ok(()),
                    |_| Ok(()),
                )
                .map(|_| ()),
            (Self::StreamVector, false) => recorder
                .record_vector_rollout_to(vector, chunking, &mut writer)
                .map(|_| ()),
            (Self::StreamVector, true) => recorder
                .record_continuous_vector_rollout_to_with_observer(
                    vector,
                    chunking,
                    &mut writer,
                    |_, _| Ok(()),
                    |_| Ok(()),
                )
                .map(|_| ()),
        }?;
        writer.finish()?;
        drop(writer);
        Ok(bytes)
    }
}

#[test]
fn tracing_and_aliases_preserve_recorded_trajectories_in_every_route() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    for route in RecordingRoute::ALL {
        for (continuous, alias, canonical) in ALIASED_FAMILIES {
            let disabled = tracing::subscriber::with_default(
                tracing::subscriber::NoSubscriber::default(),
                || route.run(&recorder, continuous, canonical, BTreeMap::new()),
            )
            .unwrap();
            let (_, traced) =
                Recorder::capture(|| route.run(&recorder, continuous, alias, BTreeMap::new()));
            let traced = traced.unwrap();
            assert_ne!(traced, [] as [u8; 0]);
            assert_eq!(
                without_creation_time(&traced),
                without_creation_time(&disabled),
                "{route:?}, continuous={continuous}"
            );
        }
    }
}

fn reach_probe_callsite() {
    tracing::debug_span!("telemetry.first_reached_elsewhere").in_scope(|| {});
}

/// The callsite is reached first on a thread with no subscriber, while this capture is running.
#[test]
fn a_callsite_first_reached_without_a_subscriber_is_still_captured() {
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (reached_tx, reached_rx) = std::sync::mpsc::channel();
    let captured = std::thread::scope(|scope| {
        let capture = scope.spawn(move || {
            Recorder::capture(|| {
                entered_tx.send(()).unwrap();
                reached_rx.recv().unwrap();
                reach_probe_callsite();
            })
            .0
        });
        entered_rx.recv().unwrap();
        reach_probe_callsite();
        reached_tx.send(()).unwrap();
        capture.join().unwrap()
    });
    assert_eq!(
        captured
            .spans_named("telemetry.first_reached_elsewhere")
            .len(),
        1,
        "the capture missed a callsite another thread reached first"
    );
}

/// The recording as text with every wall-clock creation second zeroed: two recordings made a
/// moment apart may straddle a second boundary.
fn without_creation_time(bytes: &[u8]) -> String {
    const FIELD: &str = "\"created_unix_seconds\":";
    let mut rest = std::str::from_utf8(bytes).expect("JSONL recordings are UTF-8");
    let mut normalized = String::with_capacity(rest.len());
    while let Some(found) = rest.find(FIELD) {
        let start = found + FIELD.len();
        normalized.push_str(&rest[..start]);
        normalized.push('0');
        rest = rest[start..].trim_start_matches(|c: char| c.is_ascii_digit());
    }
    normalized.push_str(rest);
    assert!(
        normalized.contains(FIELD),
        "a recording carries its metadata"
    );
    normalized
}

#[test]
fn every_rollout_path_records_canonical_ids_before_parameter_rejection() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    for route in RecordingRoute::ALL {
        for (continuous, alias, canonical) in ALIASED_FAMILIES {
            for invalid_params in [false, true] {
                let params = if invalid_params {
                    BTreeMap::from([("not_a_parameter".to_string(), InfoValue::F64(1.0))])
                } else {
                    BTreeMap::new()
                };
                let (captured, result) =
                    Recorder::capture(|| route.run(&recorder, continuous, alias, params));
                assert_eq!(
                    result.is_err(),
                    invalid_params,
                    "{route:?}, continuous={continuous}"
                );
                let spans = captured.spans_named(route.span_name());
                assert_eq!(spans.len(), 1);
                assert_lifecycle_correlation(spans[0]);
                assert_eq!(spans[0].fields["environment_id"], canonical, "{route:?}");
                for span in &captured.spans {
                    if let Some(id) = span.fields.get("environment_id") {
                        assert_eq!(id, canonical, "nested span {}", span.name);
                    }
                }
            }
        }
    }
}

#[test]
fn failed_rollout_lookup_keeps_lifecycle_correlation_without_recording_the_input() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    let unknown = format!("rs/unregistered\u{85}{}", "x".repeat(2048));
    for route in RecordingRoute::ALL {
        for continuous in [false, true] {
            let run = || route.run(&recorder, continuous, &unknown, BTreeMap::new());
            let disabled = tracing::subscriber::with_default(
                tracing::subscriber::NoSubscriber::default(),
                run,
            )
            .unwrap_err();
            let (captured, result) = Recorder::capture(run);
            let error = result.unwrap_err();
            assert_eq!(error.to_string(), disabled.to_string());
            match route {
                RecordingRoute::Scalar | RecordingRoute::Vector => {
                    assert!(matches!(error, GymnasiumError::ValueError(_)));
                }
                RecordingRoute::StreamScalar | RecordingRoute::StreamVector => {
                    let GymnasiumError::StreamedRolloutError {
                        chunks_written,
                        source,
                    } = error
                    else {
                        panic!("streamed lookup must retain its progress error");
                    };
                    assert_eq!(chunks_written, 0);
                    assert!(matches!(*source, GymnasiumError::ValueError(_)));
                }
            }
            let spans = captured.spans_named(route.span_name());
            assert_eq!(spans.len(), 1);
            assert_lifecycle_correlation(spans[0]);
            assert!(
                !spans[0].fields.contains_key("environment_id"),
                "{route:?}: unresolved ID was recorded"
            );
        }
    }
}

#[test]
fn scalar_rollout_lifecycle_span_records_run_correlation_and_schema_version() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    let (captured, rollout) = Recorder::capture(|| {
        recorder.record_rollout(
            NativeRolloutConfig::new(CART_POLE_ID, 5)
                .with_option("action", "discrete")
                .with_seed(7),
        )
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
        recorder.record_rollout(
            NativeRolloutConfig::new(CART_POLE_ID, 5)
                .with_option("action", "discrete")
                .with_seed(7),
        )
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
                .with_option("action", "discrete")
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
            NativeRolloutConfig::new(CART_POLE_ID, 5)
                .with_option("action", "discrete")
                .with_seed(1),
            chunking,
            &mut writer,
        );
        let vector = recorder.record_vector_rollout_to(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 4)
                .with_option("action", "discrete")
                .with_seed(1),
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
        recorder.record_rollout(
            NativeRolloutConfig::new(CART_POLE_ID, 5)
                .with_option("action", "discrete")
                .with_seed(7),
        )?;
        recorder.record_vector_rollout(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 4).with_option("action", "discrete"),
        )?;
        let mut writer = NullWriter;
        recorder.record_rollout_to(
            NativeRolloutConfig::new(CART_POLE_ID, 5).with_option("action", "discrete"),
            NativeRolloutChunking::new(1)?,
            &mut writer,
        )?;
        Ok::<_, GymnasiumError>(())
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
        "environment_options",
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

#[test]
fn telemetry_distinguishes_options_without_changing_the_public_row_id() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    let (captured, ()) = Recorder::capture(|| {
        for task in ["balance", "swingup"] {
            recorder
                .record_continuous_rollout(
                    NativeRolloutConfig::new(CART_POLE_ID, 1)
                        .with_option("task", task)
                        .with_seed(3),
                )
                .unwrap();
        }
    });
    let spans = captured.spans_named("gymnasium.rollout.record");
    assert_eq!(spans.len(), 2);
    for span in &spans {
        assert_eq!(span.fields["environment_id"], CART_POLE_ID);
    }
    assert_eq!(
        spans[0].fields["environment_options"],
        r#"{"action": "continuous", "task": "balance"}"#
    );
    assert_eq!(
        spans[1].fields["environment_options"],
        r#"{"action": "continuous", "task": "swingup"}"#
    );
}
