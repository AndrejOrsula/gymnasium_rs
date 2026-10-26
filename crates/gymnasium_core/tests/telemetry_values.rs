//! Core telemetry value-policy regressions.
//!
//! These tests capture the real core emission sites without installing a global
//! subscriber. They deliberately keep arbitrary caller/provider strings in the
//! data and error paths while checking that structured telemetry only carries
//! admitted values.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, LazyLock, Mutex};

use gymnasium_core::telemetry::FORBIDDEN_TELEMETRY_FIELDS;

/// A second dispatcher kept alive for the whole test binary.
///
/// While at most one dispatcher was live at the last dispatcher registration, tracing-core 0.1
/// takes a newly reached callsite's interest from the reaching thread's default subscriber alone
/// (`callsite.rs:543-566`). A test reaching an instrumented path without a subscriber while
/// another test's capture is the only live dispatcher would cache that callsite as never enabled,
/// and the capture would miss it. With this one alive too, interest is combined across every live
/// dispatcher instead. One window remains upstream: a registration that read the single-dispatcher
/// state just before the first capture started can still store its stale interest afterwards.
static INTEREST_KEEPER: LazyLock<tracing::Dispatch> =
    LazyLock::new(|| tracing::Dispatch::new(InterestKeeper));

struct InterestKeeper;

impl tracing::Subscriber for InterestKeeper {
    fn register_callsite(
        &self,
        _metadata: &'static tracing::Metadata<'static>,
    ) -> tracing::subscriber::Interest {
        tracing::subscriber::Interest::sometimes()
    }

    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        false
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, _event: &tracing::Event<'_>) {}

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

#[derive(Clone, Default)]
struct CaptureSubscriber {
    state: Arc<Mutex<CaptureState>>,
}

#[derive(Debug, Default)]
struct CaptureState {
    spans: Vec<CapturedSpan>,
    span_indexes: BTreeMap<u64, usize>,
    events: Vec<BTreeMap<String, String>>,
    next_span_id: u64,
}

#[derive(Debug)]
struct CapturedSpan {
    name: String,
    fields: BTreeMap<String, String>,
    updates: usize,
}

struct FieldMap<'fields>(&'fields mut BTreeMap<String, String>);

impl tracing::field::Visit for FieldMap<'_> {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0.insert(field.name().to_owned(), value.to_owned());
    }

    fn record_bool(&mut self, field: &tracing::field::Field, value: bool) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }

    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }

    fn record_i128(&mut self, field: &tracing::field::Field, value: i128) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }

    fn record_u128(&mut self, field: &tracing::field::Field, value: u128) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }

    fn record_f64(&mut self, field: &tracing::field::Field, value: f64) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }
}

impl tracing::Subscriber for CaptureSubscriber {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        let mut state = self.state.lock().unwrap();
        state.next_span_id += 1;
        let id = tracing::span::Id::from_u64(state.next_span_id);
        let mut fields = BTreeMap::new();
        span.record(&mut FieldMap(&mut fields));
        let index = state.spans.len();
        state.spans.push(CapturedSpan {
            name: span.metadata().name().to_owned(),
            fields,
            updates: 0,
        });
        let span_id = state.next_span_id;
        state.span_indexes.insert(span_id, index);
        id
    }

    fn record(&self, span: &tracing::span::Id, values: &tracing::span::Record<'_>) {
        let mut state = self.state.lock().unwrap();
        let Some(index) = state.span_indexes.get(&span.clone().into_u64()).copied() else {
            return;
        };
        let captured = &mut state.spans[index];
        values.record(&mut FieldMap(&mut captured.fields));
        captured.updates += 1;
    }

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = BTreeMap::new();
        event.record(&mut FieldMap(&mut fields));
        self.state.lock().unwrap().events.push(fields);
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

impl CaptureSubscriber {
    fn run<T>(run: impl FnOnce() -> T) -> (CaptureState, T) {
        let subscriber = Self::default();
        let state = Arc::clone(&subscriber.state);
        LazyLock::force(&INTEREST_KEEPER);
        let output = tracing::subscriber::with_default(subscriber, run);
        // Not `Arc::try_unwrap`: registering a callsite on another test thread briefly upgrades
        // every live dispatcher's weak reference, so the count can still read two here.
        let state = std::mem::take(&mut *state.lock().unwrap());
        (state, output)
    }
}

impl CaptureState {
    fn spans_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a CapturedSpan> + 'a {
        self.spans.iter().filter(move |span| span.name == name)
    }

    fn field_names(&self) -> BTreeSet<&str> {
        self.spans
            .iter()
            .flat_map(|span| span.fields.keys())
            .chain(self.events.iter().flat_map(|event| event.keys()))
            .map(String::as_str)
            .collect()
    }

    #[cfg(feature = "python")]
    fn field_values(&self) -> impl Iterator<Item = &str> {
        self.spans
            .iter()
            .flat_map(|span| span.fields.values())
            .chain(self.events.iter().flat_map(|event| event.values()))
            .map(String::as_str)
    }
}

fn assert_no_field(captured: &CaptureState, field: &str) {
    assert!(
        !captured.field_names().contains(field),
        "telemetry field '{field}' must be omitted; observed {:?}",
        captured.field_names()
    );
}

fn assert_payload_free(captured: &CaptureState) {
    let fields = captured.field_names();
    for forbidden in FORBIDDEN_TELEMETRY_FIELDS {
        assert!(
            !fields.contains(forbidden),
            "payload field '{forbidden}' leaked into telemetry: {fields:?}"
        );
    }
}

#[test]
fn capture_records_later_span_field_updates_by_span_id() {
    let (captured, ()) = CaptureSubscriber::run(|| {
        let span = tracing::debug_span!(
            "telemetry.value_update",
            environment_id = tracing::field::Empty
        );
        span.record("environment_id", "rs/canonical/id");
        let _entered = span.enter();
    });

    let span = captured
        .spans_named("telemetry.value_update")
        .next()
        .expect("updated span must be captured");
    assert_eq!(
        span.fields.get("environment_id").map(String::as_str),
        Some("rs/canonical/id")
    );
    assert_eq!(span.updates, 1);
    assert_no_field(&captured, "entry_point");
    assert_payload_free(&captured);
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
            CaptureSubscriber::run(|| {
                entered_tx
                    .send(())
                    .expect("the receiving thread remains connected");
                reached_rx
                    .recv()
                    .expect("the waiting thread reports its progress");
                reach_probe_callsite();
            })
            .0
        });
        entered_rx
            .recv()
            .expect("the capture thread reports that it is ready");
        reach_probe_callsite();
        reached_tx.send(()).unwrap();
        capture
            .join()
            .expect("the capture thread completes normally")
    });
    assert_eq!(
        captured
            .spans_named("telemetry.first_reached_elsewhere")
            .count(),
        1,
        "the capture missed a callsite another thread reached first"
    );
}

#[cfg(feature = "ndarray")]
mod registration_values {
    use super::*;
    use gymnasium_core::space::BoxSpace;
    use gymnasium_core::{
        Env, EnvConfig, EnvSpec, GymnasiumResult, Registry, ResetReturn, StepReturn,
    };

    type Tensor = ndarray::Array<f32, ndarray::IxDyn>;

    #[derive(Clone, Copy)]
    struct Config;

    impl EnvConfig for Config {}

    struct TestEnv {
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
    }

    impl Env for TestEnv {
        type DType = f32;
        type TensorLike = Tensor;
        type ActionDType = f32;
        type ActionTensorLike = Tensor;
        type Config = Config;
        type ActionSpace = BoxSpace<f32>;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = ();

        fn action_space(&self) -> &Self::ActionSpace {
            &self.action_space
        }

        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }

        fn new(_config: Self::Config) -> GymnasiumResult<Self> {
            Ok(Self {
                action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
            Ok(StepReturn {
                observation: ndarray::Array::from_vec(vec![0.0]).into_dyn(),
                reward: 0.0,
                terminated: false,
                truncated: false,
                info: (),
            })
        }

        fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
            Ok(ResetReturn {
                observation: ndarray::Array::from_vec(vec![0.0]).into_dyn(),
                info: (),
            })
        }
    }

    #[test]
    fn registration_telemetry_omits_entry_point_values() {
        let canonical_id = "rs/telemetry/registration";
        let spec = EnvSpec::new_rs(canonical_id, "hostile.provider::EntryPoint<opaque>")
            .expect("the test registration metadata is valid");
        let mut registry = Registry::new();
        let (captured, result) = CaptureSubscriber::run(|| {
            registry
                .register_with_factory::<TestEnv, _>(spec, |_config| TestEnv::new(Config))
                .unwrap();
            registry.make_raw::<TestEnv>(canonical_id, Config)
        });
        result.expect("the registered test environment builds");

        assert_no_field(&captured, "entry_point");
        assert_payload_free(&captured);
        assert!(
            captured
                .spans_named("gymnasium.registry.construct")
                .any(|span| {
                    span.fields.get("environment_id").map(String::as_str) == Some(canonical_id)
                }),
            "construction span must retain the canonical registered ID"
        );
    }
}

#[cfg(feature = "dataset")]
mod dataset_values {
    use super::*;
    use gymnasium_core::{
        DatasetMetadata, JsonlTrajectoryReader, JsonlTrajectoryWriter, TrajectoryBatch,
    };

    fn metadata() -> DatasetMetadata {
        DatasetMetadata::new(
            "telemetry-value-policy",
            "provider/raw/id::with spaces and a long suffix-xxxxxxxxxxxxxxxxxxxxxxxx",
        )
        .with_package_version("provider-version/opaque")
        .with_tags([(
            String::from("arbitrary-key"),
            String::from("arbitrary-value"),
        )])
    }

    #[test]
    fn jsonl_metadata_round_trip_keeps_env_id_in_data_only() {
        let batch = TrajectoryBatch::<f32, usize, f32>::new(metadata(), Vec::new());
        let (captured, restored) = CaptureSubscriber::run(|| {
            let mut bytes = Vec::new();
            {
                let mut writer = JsonlTrajectoryWriter::new(&mut bytes);
                writer
                    .write_batch(&batch)
                    .expect("the valid metadata batch is written");
                writer.finish().unwrap();
            }
            let restored = JsonlTrajectoryReader::new(bytes.as_slice())
                .next_batch::<f32, usize, f32>()
                .unwrap()
                .expect("metadata-only JSONL batch");
            restored.metadata().clone()
        });

        assert_eq!(restored, *batch.metadata());
        assert_no_field(&captured, "env_id");
        assert_payload_free(&captured);
    }

    #[cfg(feature = "arrow")]
    #[test]
    fn arrow_metadata_round_trip_keeps_env_id_in_data_only() {
        use gymnasium_core::{ArrowIpcTrajectoryWriter, TrajectoryWriter, summarize_arrow_ipc};
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};

        static NEXT_PATH: AtomicU64 = AtomicU64::new(0);
        let sequence = NEXT_PATH.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path: PathBuf = std::env::temp_dir().join(format!(
            "gymnasium-core-telemetry-arrow-{}-{nanos}-{sequence}.arrow",
            std::process::id()
        ));
        let batch = TrajectoryBatch::<f32, usize, f32>::new(metadata(), Vec::new());

        let (captured, restored) = CaptureSubscriber::run(|| {
            let mut writer = ArrowIpcTrajectoryWriter::create(&path, &batch).unwrap();
            writer.write_batch(&batch).unwrap();
            writer.finish().unwrap();
            let summary = summarize_arrow_ipc(&path).unwrap();
            serde_json::from_str::<DatasetMetadata>(
                summary
                    .metadata()
                    .get("gymnasium_rs.dataset_metadata")
                    .expect("complete Arrow metadata"),
            )
            .unwrap()
        });
        let _ = std::fs::remove_file(&path);

        assert_eq!(restored, *batch.metadata());
        assert_no_field(&captured, "env_id");
        assert_payload_free(&captured);
    }
}

#[cfg(feature = "python")]
mod python_values {
    use super::*;
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};

    static PYTHON_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn python_setup<'py>(py: pyo3::Python<'py>, locals: &pyo3::Bound<'py, PyDict>) {
        if cfg!(feature = "numpy") {
            py.run(
                c_str!(
                    r#"
import numpy as np

Box = type("Box", (), {})
make_calls = 0

class FakeEnv:
    def __init__(self, render_mode=None, make_id=None, make_count=0):
        self.render_mode_seen = render_mode
        self.make_id = make_id
        self.make_calls = make_count
        self.render_calls = 0
        self.close_calls = 0
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-1.0], dtype=np.float32)
        self.observation_space.high = np.array([1.0], dtype=np.float32)

    def render(self):
        self.render_calls += 1
        raise RuntimeError("custom render provider failure")

    def close(self):
        self.close_calls += 1

def fake_make(id, max_episode_steps=None, disable_env_checker=None, **kwargs):
    global make_calls
    make_calls += 1
    return FakeEnv(kwargs.get("render_mode"), id, make_calls)
"#
                ),
                Some(locals),
                Some(locals),
            )
            .unwrap();
        } else {
            py.run(
                c_str!(
                    r#"
Box = type("Box", (), {})
make_calls = 0

class FakeEnv:
    def __init__(self, render_mode=None, make_id=None, make_count=0):
        self.render_mode_seen = render_mode
        self.make_id = make_id
        self.make_calls = make_count
        self.render_calls = 0
        self.close_calls = 0
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-1.0]
        self.observation_space.high = [1.0]

    def render(self):
        self.render_calls += 1
        raise RuntimeError("custom render provider failure")

    def close(self):
        self.close_calls += 1

def fake_make(id, max_episode_steps=None, disable_env_checker=None, **kwargs):
    global make_calls
    make_calls += 1
    return FakeEnv(kwargs.get("render_mode"), id, make_calls)
"#
                ),
                Some(locals),
                Some(locals),
            )
            .unwrap();
        }
    }

    #[test]
    fn declared_render_modes_preserve_labels_and_provider_arguments() {
        let _serial = PYTHON_TEST_LOCK.lock().unwrap();
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            if py.import("gymnasium").is_err() {
                eprintln!("Skipping render-mode telemetry test: gymnasium is not installed");
                return;
            }
            let registration = py.import("gymnasium.envs.registration").unwrap();
            for (mode, label, argument) in [
                (RenderMode::None, "none", None),
                (RenderMode::Human, "human", Some("human")),
                (RenderMode::Image, "rgb_array", Some("rgb_array")),
                (RenderMode::Text, "ansi", Some("ansi")),
                (RenderMode::Scene, "scene", Some("scene")),
            ] {
                let locals = PyDict::new(py);
                python_setup(py, &locals);
                let fake_make = locals.get_item("fake_make").unwrap().unwrap();
                let original_make = registration.getattr("make").unwrap().unbind();
                registration.setattr("make", fake_make).unwrap();
                let construct = || {
                    PythonEnv::<f32>::new(PythonEnvConfig {
                        env_id: "provider/mode-check".to_owned(),
                        seed: None,
                        render_mode: mode.clone(),
                    })
                };
                let disabled = tracing::subscriber::with_default(
                    tracing::subscriber::NoSubscriber::default(),
                    construct,
                );
                let (captured, traced) = CaptureSubscriber::run(construct);
                registration
                    .setattr("make", original_make.bind(py))
                    .unwrap();

                for (index, result) in [disabled, traced].into_iter().enumerate() {
                    let mut env = result.unwrap_or_else(|error| {
                        panic!("patched provider should construct {mode:?}: {error}")
                    });
                    let provider = env.env.clone_ref(py);
                    let seen: Option<String> = provider
                        .bind(py)
                        .getattr("render_mode_seen")
                        .unwrap()
                        .extract()
                        .unwrap();
                    assert_eq!(seen.as_deref(), argument, "{mode:?}");
                    let calls: usize = provider
                        .bind(py)
                        .getattr("make_calls")
                        .unwrap()
                        .extract()
                        .unwrap();
                    assert_eq!(calls, index + 1);
                    env.close().unwrap();
                    let close_calls: usize = provider
                        .bind(py)
                        .getattr("close_calls")
                        .unwrap()
                        .extract()
                        .unwrap();
                    assert_eq!(close_calls, 1);
                }
                let span = captured
                    .spans_named("gymnasium.python.construct")
                    .next()
                    .unwrap();
                assert_eq!(
                    span.fields.get("render_mode").map(String::as_str),
                    Some(label)
                );
                assert_no_field(&captured, "environment_id");
                assert_no_field(&captured, "installed_version");
                assert_no_field(&captured, "pinned_version");
                assert_payload_free(&captured);
            }
        });
    }

    #[test]
    fn custom_render_mode_is_classified_without_changing_provider_calls_or_errors() {
        let _serial = PYTHON_TEST_LOCK.lock().unwrap();
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let Ok(_gymnasium) = py.import("gymnasium") else {
                eprintln!("Skipping custom-render telemetry test: gymnasium is not installed");
                return;
            };
            let registration = py.import("gymnasium.envs.registration").unwrap();
            let locals = PyDict::new(py);
            python_setup(py, &locals);
            let fake_make = locals.get_item("fake_make").unwrap().unwrap();
            let original_make = registration.getattr("make").unwrap().unbind();
            registration.setattr("make", fake_make).unwrap();
            let custom_env_id =
                "Provider/Raw/Custom\u{0085}ID-with-a-long-suffix-xxxxxxxxxxxxxxxx".to_owned();
            let custom_render_input =
                "CuStOm\u{001f}ReNdEr\u{0085}MoDe-with-a-long-suffix-xxxxxxxxxxxxxxxx".to_owned();
            let expected_render_arg = custom_render_input.clone();

            let (captured, result) = CaptureSubscriber::run(|| {
                PythonEnv::<f32>::new(PythonEnvConfig {
                    env_id: custom_env_id.clone(),
                    seed: None,
                    render_mode: RenderMode::Other(custom_render_input.clone()),
                })
            });

            registration
                .setattr("make", original_make.bind(py))
                .unwrap();
            let mut env = match result {
                Ok(env) => env,
                Err(error) => panic!("patched provider should construct: {error}"),
            };
            let provider = env.env.clone_ref(py);
            let render_mode_seen: String = provider
                .bind(py)
                .getattr("render_mode_seen")
                .unwrap()
                .extract()
                .unwrap();
            let render_calls_before: usize = provider
                .bind(py)
                .getattr("render_calls")
                .unwrap()
                .extract()
                .unwrap();
            let render_error = env.render().unwrap_err().to_string();
            let render_calls_after: usize = provider
                .bind(py)
                .getattr("render_calls")
                .unwrap()
                .extract()
                .unwrap();
            env.close().unwrap();
            let close_calls: usize = provider
                .bind(py)
                .getattr("close_calls")
                .unwrap()
                .extract()
                .unwrap();
            let make_id: String = provider
                .bind(py)
                .getattr("make_id")
                .unwrap()
                .extract()
                .unwrap();
            let make_calls: usize = provider
                .bind(py)
                .getattr("make_calls")
                .unwrap()
                .extract()
                .unwrap();

            assert_eq!(render_mode_seen, expected_render_arg);
            assert_eq!(make_id, custom_env_id);
            assert_eq!(make_calls, 1);
            assert_eq!(render_calls_before, 0);
            assert_eq!(render_calls_after, 1);
            assert_eq!(close_calls, 1);
            assert!(
                render_error.contains("custom render provider failure"),
                "provider error text must remain useful: {render_error}"
            );

            let span = captured
                .spans_named("gymnasium.python.construct")
                .next()
                .expect("Python construction span");
            assert_eq!(
                span.fields.get("render_mode").map(String::as_str),
                Some("other")
            );
            assert_no_field(&captured, "environment_id");
            assert_no_field(&captured, "installed_version");
            assert_no_field(&captured, "pinned_version");
            assert_payload_free(&captured);
        });
    }

    #[test]
    fn arbitrary_provider_version_text_stays_in_diagnostics() {
        let _serial = PYTHON_TEST_LOCK.lock().unwrap();
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let Ok(gymnasium) = py.import("gymnasium") else {
                eprintln!("Skipping Python-version telemetry test: gymnasium is not installed");
                return;
            };
            let original_version = gymnasium.getattr("__version__").unwrap().unbind();
            let arbitrary_version = "9999.0+provider|opaque-version-with spaces";
            gymnasium.setattr("__version__", arbitrary_version).unwrap();

            let (captured, result) = CaptureSubscriber::run(|| {
                PythonEnv::<f32>::new(PythonEnvConfig {
                    env_id: "provider/version-check-id".to_owned(),
                    seed: None,
                    render_mode: RenderMode::None,
                })
            });

            gymnasium
                .setattr("__version__", original_version.bind(py))
                .unwrap();
            let error = match result {
                Ok(_) => panic!("a major version mismatch must fail"),
                Err(error) => error.to_string(),
            };
            assert!(
                error.contains(arbitrary_version),
                "the mandatory error keeps useful provider version text: {error}"
            );
            assert_no_field(&captured, "installed_version");
            assert_no_field(&captured, "pinned_version");
            assert_payload_free(&captured);
            assert!(
                captured
                    .field_values()
                    .any(|value| value.contains(arbitrary_version)),
                "diagnostic/error text must retain the arbitrary version"
            );
        });
    }
}
