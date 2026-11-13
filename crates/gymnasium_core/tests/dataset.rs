#![cfg(all(feature = "dataset", feature = "ndarray"))]

use gymnasium_core::DATASET_SCHEMA_VERSION;
#[cfg(feature = "arrow")]
use gymnasium_core::DatasetLimit;
use gymnasium_core::DatasetLimits;
#[cfg(feature = "arrow")]
use gymnasium_core::dataset::ArrowIpcTrajectoryWriter;
use gymnasium_core::dataset::{TrajectoryBatch, TrajectoryWriter};
use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::{
    AutoResetMode, DatasetMetadata, Env, EnvConfig, Episode, GymnasiumError, GymnasiumResult, Info,
    InfoFilter, InfoValue, InfoValueKind, JsonlTrajectoryReader, JsonlTrajectoryWriter,
    RecorderOptions, RenderOutput, ScalarTrajectoryRecorder, StepRecordRef, StepReturn,
    SyncVectorEnv, TensorRecord, Transition, VectorAutoResetMode, VectorEnv, VectorResetOptions,
    VectorTrajectoryRecorder,
};
#[cfg(feature = "arrow")]
use gymnasium_core::{summarize_arrow_ipc, summarize_arrow_ipc_with_limits};
use ndarray::{Array, IxDyn, arr1};
use std::collections::BTreeMap;

type F32Tensor = Array<f32, IxDyn>;
type UsizeTensor = Array<usize, IxDyn>;

fn write_one_batch<W, O, A, R>(
    writer: &mut W,
    batch: &TrajectoryBatch<O, A, R>,
) -> GymnasiumResult<()>
where
    W: TrajectoryWriter<O, A, R>,
{
    writer.write_batch(batch)?;
    writer.finish()
}

/// Regenerate serialized dataset fixtures after a reviewed format change:
/// GYMNASIUM_BLESS_DATASET_FIXTURES=1 cargo test -p gymnasium_core --features arrow --test dataset
fn assert_dataset_fixture(actual: &str, name: &str, expected: &str) {
    if std::env::var_os("GYMNASIUM_BLESS_DATASET_FIXTURES").is_some() {
        std::fs::write(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(name),
            actual,
        )
        .unwrap();
    } else {
        assert_eq!(actual, expected, "dataset fixture {name} changed");
    }
}

// The scalar-recorder tests below use `CounterEnv` purely as a TYPE witness:
// `ScalarTrajectoryRecorder<E: Env>` projects only `E::{DType, ActionDType, RewardType}` (it
// wraps the same raw-typed `WorkerTrajectoryRecorder` the vector recorder uses), and the tests
// drive the recorder directly with hand-built observations, never stepping the env. `CounterEnv`
// (a fully-implemented env, defined below) supplies those associated types, so no stub env is
// needed to name the recorder.

#[derive(Clone, Copy, Debug)]
struct CounterConfig {
    worker_id: usize,
    terminal_at: usize,
}

impl EnvConfig for CounterConfig {}

struct CounterEnv {
    worker_id: usize,
    terminal_at: usize,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    state: Option<usize>,
}

impl CounterEnv {
    fn with(worker_id: usize, terminal_at: usize) -> GymnasiumResult<Self> {
        Self::new(CounterConfig {
            worker_id,
            terminal_at,
        })
    }
}

impl Env for CounterEnv {
    type DType = f32;
    type TensorLike = F32Tensor;
    type ActionDType = usize;
    type ActionTensorLike = UsizeTensor;
    type Config = CounterConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self {
            worker_id: cfg.worker_id,
            terminal_at: cfg.terminal_at,
            action_space: DiscreteSpace::new(2)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?,
            state: None,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let state = self.state.as_mut().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("counter step called before reset".to_string())
        })?;
        if *state >= self.terminal_at {
            return Err(GymnasiumError::EnvLifecycleError(
                "counter step called after episode ended".to_string(),
            ));
        }

        *state += 1;
        Ok(StepReturn {
            observation: observation(&[*state as f32]),
            reward: *state as f32,
            terminated: *state >= self.terminal_at,
            truncated: false,
            info: counter_info(self.worker_id, *state),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<gymnasium_core::ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.state = Some(0);
        Ok(gymnasium_core::ResetReturn {
            observation: observation(&[0.0]),
            info: counter_info(self.worker_id, 0),
        })
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        Ok(RenderOutput::None)
    }
}

fn observation(values: &[f32]) -> F32Tensor {
    arr1(values).into_dyn()
}

fn action(value: usize) -> UsizeTensor {
    arr1(&[value]).into_dyn()
}

fn batched_actions(values: &[usize]) -> UsizeTensor {
    Array::from_shape_vec(IxDyn(&[values.len(), 1]), values.to_vec())
        .expect("valid batched action shape")
}

#[cfg(feature = "arrow")]
fn temp_path(prefix: &str, extension: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    // Wall-clock timestamps may repeat across concurrent fixture writers.
    static NEXT_PATH: AtomicU64 = AtomicU64::new(0);
    let sequence = NEXT_PATH.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock is after the Unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "{prefix}-{}-{nanos}-{sequence}.{extension}",
        std::process::id()
    ))
}

fn counter_info(worker_id: usize, state: usize) -> Info {
    let mut info = Info::new();
    info.insert("worker_id", worker_id);
    info.insert("state", state);
    info
}

fn counter_vector_env(
    terminal_at: usize,
    auto_reset_mode: VectorAutoResetMode,
) -> SyncVectorEnv<CounterEnv> {
    SyncVectorEnv::from_envs(
        vec![
            CounterEnv::with(0, terminal_at).unwrap(),
            CounterEnv::with(1, terminal_at).unwrap(),
        ],
        auto_reset_mode,
    )
    .unwrap()
}

fn info() -> Info {
    let mut info = Info::new();
    info.insert("score", 2.5_f64);
    info.insert("debug", "drop-me");
    info.insert(
        "episode",
        InfoValue::Map(BTreeMap::from([("length".to_string(), InfoValue::U64(3))])),
    );
    info
}

#[test]
fn scalar_recorder_captures_reset_transition_final_observation_and_filtered_info() {
    let options = RecorderOptions::new().with_info_filter(
        InfoFilter::key_paths(["score", "episode.length"])
            .with_value_kinds([InfoValueKind::F64, InfoValueKind::U64]),
    );
    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(options);

    recorder
        .record_reset(&observation(&[0.0, 1.0]), &info())
        .expect("valid reset fixture should be recorded");
    recorder
        .record_step(
            &action(1),
            &observation(&[0.1, 1.1]),
            1.0,
            true,
            false,
            &info(),
        )
        .unwrap();

    let episodes = recorder.completed_episodes();
    assert_eq!(episodes.len(), 1);
    let episode = &episodes[0];
    assert_eq!(episode.reset().observation().values(), &[0.0, 1.0]);
    assert_eq!(
        episode.reset().info().get("score"),
        Some(&InfoValue::F64(2.5))
    );
    assert!(episode.reset().info().get("debug").is_none());

    let transition = &episode.transitions()[0];
    assert_eq!(transition.action().values(), &[1]);
    assert_eq!(transition.observation().values(), &[0.1, 1.1]);
    assert!(transition.terminated());
    assert!(!transition.truncated());
    assert_eq!(
        transition.final_observation().unwrap().values(),
        &[0.1, 1.1]
    );
}

#[test]
fn scalar_recorder_peak_includes_one_step_terminal_episode() {
    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(RecorderOptions::new());
    recorder
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    let reset_bytes = recorder.active_episode_bytes();

    recorder
        .record_step(
            &action(0),
            &observation(&[1.0]),
            1.0,
            true,
            false,
            &Info::new(),
        )
        .unwrap();

    assert_eq!(recorder.active_episode_transitions(), 0);
    assert_eq!(recorder.active_episode_bytes(), 0);
    assert_eq!(recorder.peak_active_episode_transitions(), 1);
    assert!(recorder.peak_active_episode_bytes() > reset_bytes);
}

#[test]
fn scalar_recorder_active_bytes_accumulate_linearly_across_transitions() {
    // The active byte total is maintained incrementally rather than by re-walking
    // the episode on every commit. Identically shaped transitions must therefore
    // each add exactly the same amount, and the running total must stay equal to
    // the reset base plus that per-transition amount times the transition count.
    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(RecorderOptions::new());
    recorder
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    let reset_bytes = recorder.active_episode_bytes();

    let mut per_transition = None;
    for index in 1..=8_usize {
        recorder
            .record_step(
                &action(0),
                &observation(&[index as f32]),
                1.0,
                false,
                false,
                &Info::new(),
            )
            .unwrap();

        assert_eq!(recorder.active_episode_transitions(), index);
        let observed = recorder.active_episode_bytes();
        let delta = observed - reset_bytes;
        let unit = *per_transition.get_or_insert(delta);
        assert_eq!(
            delta,
            unit * index,
            "active bytes must grow by one identical transition per commit"
        );
        assert_eq!(recorder.peak_active_episode_bytes(), observed);
    }
}

#[test]
fn scalar_recorder_bounds_active_episode_transitions_without_truncating() {
    let options = RecorderOptions::new().with_max_transitions_per_episode(1);
    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(options);
    recorder
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    recorder
        .record_step(
            &action(0),
            &observation(&[1.0]),
            1.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap();

    let error = recorder
        .record_step(
            &action(1),
            &observation(&[2.0]),
            2.0,
            true,
            false,
            &Info::new(),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        GymnasiumError::ActiveEpisodeLimitExceeded {
            worker_index: None,
            resource: gymnasium_core::ActiveEpisodeLimit::Transitions,
            limit: 1,
            observed: 2,
        }
    ));
    assert_eq!(recorder.active_episode_transitions(), 1);
    assert_eq!(recorder.completed_episodes(), []);
}

#[test]
fn scalar_recorder_bounds_active_episode_bytes_without_truncating() {
    let mut baseline = ScalarTrajectoryRecorder::<CounterEnv>::new(RecorderOptions::new());
    baseline
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    let reset_bytes = baseline.active_episode_bytes();

    let options = RecorderOptions::new().with_max_bytes_per_episode(reset_bytes);
    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(options);
    recorder
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    let error = recorder
        .record_step(
            &action(0),
            &observation(&[1.0]),
            1.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap_err();

    assert!(matches!(
        error,
        GymnasiumError::ActiveEpisodeLimitExceeded {
            worker_index: None,
            resource: gymnasium_core::ActiveEpisodeLimit::Bytes,
            ..
        }
    ));
    assert_eq!(recorder.active_episode_transitions(), 0);
    assert_eq!(recorder.active_episode_bytes(), reset_bytes);
}

#[test]
fn scalar_recorder_accepts_exact_logical_active_episode_byte_limit() {
    let mut baseline = ScalarTrajectoryRecorder::<CounterEnv>::new(RecorderOptions::new());
    baseline
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    baseline
        .record_step(
            &action(0),
            &observation(&[1.0]),
            1.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap();
    let exact_limit = baseline.active_episode_bytes();

    let options = RecorderOptions::new().with_max_bytes_per_episode(exact_limit);
    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(options);
    recorder
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    recorder
        .record_step(
            &action(0),
            &observation(&[1.0]),
            1.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap();

    assert_eq!(recorder.active_episode_bytes(), exact_limit);

    let options = RecorderOptions::new().with_max_bytes_per_episode(exact_limit - 1);
    let mut below_limit = ScalarTrajectoryRecorder::<CounterEnv>::new(options);
    below_limit
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    let error = below_limit
        .record_step(
            &action(0),
            &observation(&[1.0]),
            1.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        GymnasiumError::ActiveEpisodeLimitExceeded {
            worker_index: None,
            resource: gymnasium_core::ActiveEpisodeLimit::Bytes,
            limit,
            observed,
        } if limit == u64::try_from(exact_limit - 1).unwrap()
            && observed == u64::try_from(exact_limit).unwrap()
    ));
    assert_eq!(below_limit.active_episode_transitions(), 0);
}

#[test]
fn vector_recorder_reports_the_worker_that_exceeds_an_active_episode_bound() {
    let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(
        2,
        RecorderOptions::new().with_max_transitions_per_episode(1),
    );
    let mut env = counter_vector_env(3, VectorAutoResetMode::Disabled);
    let reset = env.reset(VectorResetOptions::new()).unwrap();
    recorder.record_reset(&env, &reset).unwrap();

    let actions = batched_actions(&[0, 1]);
    let step = env.step(actions.clone()).unwrap();
    recorder.record_step(&env, &actions, &step).unwrap();
    let step = env.step(actions.clone()).unwrap();
    let error = recorder.record_step(&env, &actions, &step).unwrap_err();

    assert!(matches!(
        error,
        GymnasiumError::ActiveEpisodeLimitExceeded {
            worker_index: Some(0),
            resource: gymnasium_core::ActiveEpisodeLimit::Transitions,
            limit: 1,
            observed: 2,
        }
    ));
    assert_eq!(recorder.max_active_episode_transitions(), 1);
}

#[test]
fn vector_recorder_peak_includes_terminal_worker_episodes() {
    let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(2, RecorderOptions::new());
    let mut env = counter_vector_env(1, VectorAutoResetMode::Disabled);
    let reset = env.reset(VectorResetOptions::new()).unwrap();
    recorder.record_reset(&env, &reset).unwrap();

    let actions = batched_actions(&[0, 1]);
    let step = env.step(actions.clone()).unwrap();
    recorder.record_step(&env, &actions, &step).unwrap();

    assert_eq!(recorder.max_active_episode_transitions(), 0);
    assert_eq!(recorder.peak_active_episode_transitions(), 1);
    assert!(recorder.peak_active_episode_bytes() > 0);
    assert_eq!(recorder.active_episode_count(), 0);
}

#[test]
fn episode_view_reconstructs_state_action_next_state_without_copying() {
    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(RecorderOptions::new());
    recorder
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    recorder
        .record_step(
            &action(0),
            &observation(&[1.0]),
            1.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap();
    recorder
        .record_step(
            &action(1),
            &observation(&[2.0]),
            2.0,
            true,
            false,
            &Info::new(),
        )
        .unwrap();

    let episode = &recorder.completed_episodes()[0];
    let view = episode.view();
    assert_eq!(view.worker_index(), None);
    assert_eq!(view.auto_reset_mode(), AutoResetMode::None);
    assert_eq!(view.len(), 2);
    assert!(!view.is_empty());

    let transitions = view.transitions().collect::<Vec<_>>();
    assert_eq!(transitions[0].step_index(), 0);
    assert_eq!(transitions[0].observation().values(), &[0.0]);
    assert_eq!(transitions[0].action().values(), &[0]);
    assert_eq!(transitions[0].next_observation().values(), &[1.0]);
    assert_eq!(*transitions[0].reward(), 1.0);
    assert!(!transitions[0].terminated());
    assert!(!transitions[0].truncated());

    assert_eq!(transitions[1].step_index(), 1);
    assert_eq!(transitions[1].observation().values(), &[1.0]);
    assert_eq!(transitions[1].action().values(), &[1]);
    assert_eq!(transitions[1].next_observation().values(), &[2.0]);
    assert_eq!(*transitions[1].reward(), 2.0);
    assert!(transitions[1].terminated());
    assert!(!transitions[1].truncated());

    assert!(std::ptr::eq(
        transitions[0].observation(),
        episode.reset().observation()
    ));
    assert!(std::ptr::eq(
        transitions[0].next_observation(),
        episode.transitions()[0].observation()
    ));
    assert!(std::ptr::eq(
        transitions[1].observation(),
        episode.transitions()[0].observation()
    ));
}

#[test]
fn episode_view_prefers_terminal_final_observation_over_autoreset_observation() {
    let episode: Episode<f32, usize, f32> = serde_json::from_str(
        r#"{
            "worker_index": 3,
            "auto_reset_mode": "same_step",
            "reset": {
                "observation": {"shape": [1], "values": [0.0]},
                "info": {"values": {}}
            },
            "transitions": [{
                "action": {"shape": [1], "values": [1]},
                "observation": {"shape": [1], "values": [100.0]},
                "reward": 1.0,
                "terminated": true,
                "truncated": false,
                "final_observation": {"shape": [1], "values": [2.0]},
                "info": {"values": {}}
            }]
        }"#,
    )
    .unwrap();

    let transition = episode.view().transitions().next().unwrap();
    assert_eq!(transition.observation().values(), &[0.0]);
    assert_eq!(transition.next_observation().values(), &[2.0]);
    assert_ne!(
        transition.next_observation().values(),
        episode.transitions()[0].observation().values()
    );
}

#[test]
fn vector_recorder_splits_worker_episodes_independently() {
    let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(
        2,
        RecorderOptions::new().with_auto_reset_mode(AutoResetMode::NextStep),
    );

    recorder
        .record_worker_reset(0, &observation(&[0.0]), &Info::new())
        .unwrap();
    recorder
        .record_worker_reset(1, &observation(&[10.0]), &Info::new())
        .unwrap();
    recorder
        .record_worker_step(
            0,
            StepRecordRef::new(
                &action(0),
                &observation(&[0.1]),
                0.0,
                false,
                false,
                &Info::new(),
            ),
        )
        .unwrap();
    recorder
        .record_worker_step(
            1,
            StepRecordRef::new(
                &action(1),
                &observation(&[11.0]),
                1.0,
                false,
                true,
                &Info::new(),
            ),
        )
        .unwrap();

    let completed = recorder.completed_episodes().collect::<Vec<_>>();
    assert_eq!(completed.len(), 1);
    assert_eq!(completed[0].worker_index(), Some(1));
    assert_eq!(completed[0].auto_reset_mode(), AutoResetMode::NextStep);
    assert!(completed[0].transitions()[0].truncated());

    recorder
        .record_worker_reset(1, &observation(&[12.0]), &Info::new())
        .unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("vector", "rs/test"));
    assert_eq!(batch.len(), 3);
    assert_eq!(
        batch
            .episodes()
            .iter()
            .filter(|episode| episode.worker_index() == Some(1))
            .count(),
        2
    );
}

#[test]
fn vector_recorder_consumes_same_step_returns_with_final_observations() {
    let mut env = counter_vector_env(1, VectorAutoResetMode::SameStep);
    let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(
        2,
        RecorderOptions::new()
            .with_auto_reset_mode(AutoResetMode::SameStep)
            .with_info_filter(InfoFilter::all()),
    );

    let reset = env.reset(VectorResetOptions::new()).unwrap();
    recorder.record_reset(&env, &reset).unwrap();

    let step_actions = batched_actions(&[0, 1]);
    let step = env.step(step_actions.clone()).unwrap();
    assert_eq!(step.auto_reset_mask, vec![true, true]);
    recorder.record_step(&env, &step_actions, &step).unwrap();

    let completed = recorder.completed_episodes().collect::<Vec<_>>();
    assert_eq!(completed.len(), 2);
    for episode in completed {
        assert_eq!(episode.reset().observation().values(), &[0.0]);
        assert_eq!(
            episode.reset().info().get("state"),
            Some(&InfoValue::U64(0))
        );

        let transition = &episode.transitions()[0];
        assert_eq!(transition.observation().values(), &[1.0]);
        assert_eq!(transition.final_observation().unwrap().values(), &[1.0]);
        assert_eq!(transition.info().get("state"), Some(&InfoValue::U64(1)));
    }

    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("vector", "rs/counter"));
    assert_eq!(batch.len(), 4);
    let reset_only = batch
        .episodes()
        .iter()
        .filter(|episode| episode.is_empty())
        .collect::<Vec<_>>();
    assert_eq!(reset_only.len(), 2);
    for episode in reset_only {
        assert_eq!(episode.reset().observation().values(), &[0.0]);
        assert_eq!(
            episode.reset().info().get("state"),
            Some(&InfoValue::U64(0))
        );
    }
}

#[test]
fn vector_recorder_skips_next_step_autoreset_placeholders() {
    let mut env = counter_vector_env(1, VectorAutoResetMode::NextStep);
    let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(
        2,
        RecorderOptions::new()
            .with_auto_reset_mode(AutoResetMode::NextStep)
            .with_info_filter(InfoFilter::all()),
    );

    let reset = env.reset(VectorResetOptions::new()).unwrap();
    recorder.record_reset(&env, &reset).unwrap();

    let done_actions = batched_actions(&[0, 1]);
    let done_step = env.step(done_actions.clone()).unwrap();
    assert_eq!(done_step.terminations, vec![true, true]);
    recorder
        .record_step(&env, &done_actions, &done_step)
        .unwrap();

    let reset_actions = batched_actions(&[0, 1]);
    let reset_step = env.step(reset_actions.clone()).unwrap();
    assert_eq!(reset_step.auto_reset_mask, vec![true, true]);
    assert_eq!(reset_step.rewards, vec![0.0, 0.0]);
    recorder
        .record_step(&env, &reset_actions, &reset_step)
        .unwrap();

    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("vector", "rs/counter"));
    assert_eq!(batch.len(), 4);
    assert_eq!(batch.episodes().iter().map(Episode::len).sum::<usize>(), 2);
    assert_eq!(
        batch
            .episodes()
            .iter()
            .filter(|episode| episode.is_empty())
            .count(),
        2
    );
}

#[test]
fn tensor_record_rejects_non_contiguous_views() {
    let tensor = ndarray::arr2(&[[1.0_f32, 2.0], [3.0, 4.0]])
        .into_dyn()
        .reversed_axes();

    let err = TensorRecord::from_tensor(&tensor).unwrap_err();
    assert!(err.to_string().contains("non-contiguous tensor"));
}

#[test]
fn metadata_deserialization_ignores_unknown_keys() {
    // Newer writers may add keys; readers keep the fields they know.
    let metadata = DatasetMetadata::new("unknown-keys", "CartPole-v1");
    let mut value = serde_json::to_value(&metadata).unwrap();
    value.as_object_mut().unwrap().insert(
        "added_by_a_newer_writer".to_string(),
        serde_json::json!(true),
    );
    let read: DatasetMetadata = serde_json::from_value(value).unwrap();
    assert_eq!(read, metadata);
}

#[test]
fn metadata_and_jsonl_writer_preserve_schema_and_episode_records() {
    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::default();
    recorder
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    recorder
        .record_step(
            &action(0),
            &observation(&[1.0]),
            1.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap();
    let batch = recorder.into_trajectory_batch(
        DatasetMetadata::new("scalar", "rs/test").with_tag("suite", "dataset"),
    );

    assert_eq!(batch.metadata().schema_version(), 1);
    assert_eq!(batch.metadata().tags().get("suite").unwrap(), "dataset");
    assert_eq!(batch.iter().count(), 1);

    let mut buffer = Vec::new();
    {
        let mut writer = JsonlTrajectoryWriter::new(&mut buffer);
        write_one_batch(&mut writer, &batch).unwrap();
    }
    let output = String::from_utf8(buffer).unwrap();
    assert!(
        output
            .lines()
            .next()
            .unwrap()
            .contains("\"type\":\"metadata\"")
    );
    assert!(
        output
            .lines()
            .nth(1)
            .unwrap()
            .contains("\"type\":\"episode\"")
    );
}

mod reward_diagnostics {
    use super::*;
    use gymnasium_core::reward::{
        REWARD_BREAKDOWN_KEY, RewardComponent, RewardComposer, RewardNormalization, RewardShape,
        RewardTerm, RewardTiming,
    };
    use gymnasium_core::{WrappedEnv, Wrapper};

    struct CounterReward(RewardComposer);

    impl Wrapper<CounterEnv> for CounterReward {
        fn wrap_step_return(
            &self,
            _env: &CounterEnv,
            step: &mut StepReturn<CounterEnv>,
        ) -> GymnasiumResult<()> {
            let outcome = self.0.evaluate_detailed(
                &[f64::from(step.reward), 0.0],
                step.terminated,
                step.truncated,
            )?;
            outcome.write_info(&mut step.info)?;
            step.reward = outcome.total() as f32;
            Ok(())
        }
    }

    fn wrapped_counter(worker: usize) -> WrappedEnv<CounterEnv> {
        let composer = RewardComposer::new(
            vec![
                RewardComponent::new(
                    "dense",
                    RewardTerm::new(1.0, RewardShape::SignedLinear { limit: 2.0 }).unwrap(),
                    RewardTiming::EveryStep,
                )
                .unwrap(),
                RewardComponent::new(
                    "end",
                    RewardTerm::new(1.0, RewardShape::Constant).unwrap(),
                    RewardTiming::OnEpisodeEnd,
                )
                .unwrap(),
            ],
            RewardNormalization::DenseHorizon { max_steps: 2 },
        )
        .unwrap();
        WrappedEnv::new(CounterEnv::with(worker, 2).unwrap()).with_wrapper(CounterReward(composer))
    }

    pub(super) fn assert_round_trips(batch: &TrajectoryBatch<f32, usize, f32>) {
        let mut bytes = Vec::new();
        write_one_batch(&mut JsonlTrajectoryWriter::new(&mut bytes), batch).unwrap();
        let restored = JsonlTrajectoryReader::new(bytes.as_slice())
            .next_batch::<f32, usize, f32>()
            .unwrap()
            .unwrap();
        assert_eq!(&restored, batch);
        assert_eq!(restored.metadata().schema_version(), 1);

        #[cfg(feature = "arrow")]
        {
            use arrow_array::StringArray;
            use arrow_ipc::reader::FileReader;
            let mut bytes = Vec::new();
            {
                let mut writer = ArrowIpcTrajectoryWriter::new(&mut bytes, batch).unwrap();
                write_one_batch(&mut writer, batch).unwrap();
            }
            let mut reader = FileReader::try_new(std::io::Cursor::new(bytes), None).unwrap();
            let rows = reader.next().unwrap().unwrap();
            assert!(reader.next().is_none());
            let infos = rows
                .column_by_name("info")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let reset_infos = rows
                .column_by_name("reset_info")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let mut row = 0;
            for episode in batch {
                assert_eq!(
                    &serde_json::from_str::<Info>(reset_infos.value(row)).unwrap(),
                    episode.reset().info()
                );
                row += 1;
                for transition in episode.transitions() {
                    assert_eq!(
                        &serde_json::from_str::<Info>(infos.value(row)).unwrap(),
                        transition.info()
                    );
                    row += 1;
                }
            }
            assert_eq!(row, rows.num_rows());
        }
    }

    fn assert_reward_info(info: &Info, raw: f64, total: f64) {
        let Some(InfoValue::Map(breakdown)) = info.get(REWARD_BREAKDOWN_KEY) else {
            panic!("missing reward breakdown")
        };
        assert_eq!(breakdown.get("raw_total"), Some(&InfoValue::F64(raw)));
        assert_eq!(breakdown.get("total"), Some(&InfoValue::F64(total)));
    }

    #[test]
    fn reward_breakdown_scalar_recording_preserves_selected_and_raw_contributions() {
        let mut env = wrapped_counter(0);
        let mut recorder = ScalarTrajectoryRecorder::<WrappedEnv<CounterEnv>>::new(
            RecorderOptions::new().with_info_filter(InfoFilter::all()),
        );
        let reset = env.reset().unwrap();
        assert!(!reset.info.contains_key(REWARD_BREAKDOWN_KEY));
        recorder
            .record_reset(&reset.observation, &reset.info)
            .unwrap();
        for expected in [0.5, 2.0] {
            let action = action(0);
            let step = env.step(action.clone()).unwrap();
            assert_eq!(step.reward, expected);
            recorder
                .record_step(
                    &action,
                    &step.observation,
                    step.reward,
                    step.terminated,
                    step.truncated,
                    &step.info,
                )
                .unwrap();
        }
        let batch = recorder.into_trajectory_batch(DatasetMetadata::new("reward", "rs/counter"));
        let episode = &batch.episodes()[0];
        assert_reward_info(episode.transitions()[0].info(), 1.0, 0.5);
        assert_reward_info(episode.transitions()[1].info(), 3.0, 2.0);
        assert_round_trips(&batch);
    }

    #[test]
    fn reward_breakdown_vector_final_info_and_reset_placeholders_round_trip() {
        for (mode, recorded_mode) in [
            (VectorAutoResetMode::Disabled, AutoResetMode::None),
            (VectorAutoResetMode::NextStep, AutoResetMode::NextStep),
            (VectorAutoResetMode::SameStep, AutoResetMode::SameStep),
        ] {
            let mut env =
                SyncVectorEnv::from_envs(vec![wrapped_counter(0), wrapped_counter(1)], mode)
                    .unwrap();
            let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(
                2,
                RecorderOptions::new()
                    .with_auto_reset_mode(recorded_mode)
                    .with_info_filter(InfoFilter::all()),
            );
            let reset = env.reset(VectorResetOptions::new()).unwrap();
            recorder.record_reset(&env, &reset).unwrap();
            for expected in [0.5, 2.0] {
                let actions = batched_actions(&[0, 1]);
                let step = env.step(actions.clone()).unwrap();
                assert_eq!(step.rewards, vec![expected; 2]);
                if mode == VectorAutoResetMode::SameStep && step.terminations[0] {
                    assert!(
                        step.infos
                            .to_infos()
                            .iter()
                            .all(|info| !info.contains_key(REWARD_BREAKDOWN_KEY))
                    );
                    for info in step.final_infos.to_infos() {
                        assert_reward_info(&info, 3.0, 2.0);
                    }
                }
                recorder.record_step(&env, &actions, &step).unwrap();
            }
            if mode == VectorAutoResetMode::NextStep {
                let actions = batched_actions(&[0, 1]);
                let reset = env.step(actions.clone()).unwrap();
                assert_eq!(reset.rewards, vec![0.0; 2]);
                assert!(
                    reset
                        .infos
                        .to_infos()
                        .iter()
                        .all(|info| !info.contains_key(REWARD_BREAKDOWN_KEY))
                );
                recorder.record_step(&env, &actions, &reset).unwrap();
            }
            let batch =
                recorder.into_trajectory_batch(DatasetMetadata::new("reward", "rs/counter"));
            assert_eq!(batch.episodes().iter().map(Episode::len).sum::<usize>(), 4);
            for episode in &batch {
                assert!(!episode.reset().info().contains_key(REWARD_BREAKDOWN_KEY));
                if !episode.is_empty() {
                    assert_reward_info(episode.transitions()[0].info(), 1.0, 0.5);
                    assert_reward_info(episode.transitions()[1].info(), 3.0, 2.0);
                }
            }
            assert_round_trips(&batch);
        }
    }

    #[test]
    fn reward_breakdown_filters_select_named_contributions_without_a_schema_change() {
        let mut env = wrapped_counter(0);
        env.reset().unwrap();
        let step = env.step(action(0)).unwrap();
        let filtered =
            InfoFilter::key_paths(["reward_breakdown.terms.dense.reward"]).filter(&step.info);
        let expected = Info::from_map(BTreeMap::from([(
            "reward_breakdown".to_owned(),
            InfoValue::Map(BTreeMap::from([(
                "terms".to_owned(),
                InfoValue::Map(BTreeMap::from([(
                    "dense".to_owned(),
                    InfoValue::Map(BTreeMap::from([("reward".to_owned(), InfoValue::F64(0.5))])),
                )])),
            )])),
        )]));
        assert_eq!(filtered, expected);
    }
}

mod episode_metrics {
    use super::*;
    use gymnasium_core::VectorStepInfoSource;
    use gymnasium_core::metrics::{
        EPISODE_METRICS_KEY, EpisodeMetric, EpisodeMetrics, MetricReduction, MetricSource,
        MissingMetric, VectorEpisodeMetrics,
    };

    fn definitions() -> Vec<EpisodeMetric> {
        vec![
            EpisodeMetric::new(
                "selected_return",
                MetricSource::Reward,
                MetricReduction::Sum,
            )
            .unwrap(),
            EpisodeMetric::new(
                "raw_return",
                MetricSource::Info {
                    path: vec!["raw_reward".to_owned()],
                    missing: MissingMetric::Error,
                },
                MetricReduction::Sum,
            )
            .unwrap(),
            EpisodeMetric::new(
                "optional",
                MetricSource::Info {
                    path: vec!["absent".to_owned()],
                    missing: MissingMetric::Skip,
                },
                MetricReduction::Mean,
            )
            .unwrap(),
        ]
    }

    fn assert_final(info: &Info) {
        let Some(InfoValue::Map(payload)) = info.get(EPISODE_METRICS_KEY) else {
            panic!("missing episode metrics")
        };
        assert_eq!(payload.get("version"), Some(&InfoValue::U64(1)));
        assert_eq!(payload.get("length"), Some(&InfoValue::U64(2)));
        let Some(InfoValue::Map(metrics)) = payload.get("metrics") else {
            panic!("missing values")
        };
        for (name, expected, count) in [
            ("selected_return", InfoValue::F64(1.5), 2),
            ("raw_return", InfoValue::F64(3.0), 2),
            ("optional", InfoValue::Null, 0),
        ] {
            let Some(InfoValue::Map(metric)) = metrics.get(name) else {
                panic!("missing {name}")
            };
            assert_eq!(metric.get("value"), Some(&expected));
            assert_eq!(metric.get("count"), Some(&InfoValue::U64(count)));
        }
    }

    #[test]
    fn episode_metrics_scalar_raw_and_selected_returns_round_trip() {
        let mut env = CounterEnv::with(0, 2).unwrap();
        let mut metrics = EpisodeMetrics::new(definitions()).unwrap();
        let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(
            RecorderOptions::new().with_info_filter(InfoFilter::all()),
        );
        let reset = env.reset().unwrap();
        recorder
            .record_reset(&reset.observation, &reset.info)
            .unwrap();
        for _ in 0..2 {
            let action = action(0);
            let mut step = env.step(action.clone()).unwrap();
            step.info.insert("raw_reward", step.reward);
            step.reward *= 0.5;
            metrics.record_step(&mut step).unwrap();
            recorder
                .record_step(
                    &action,
                    &step.observation,
                    step.reward,
                    step.terminated,
                    step.truncated,
                    &step.info,
                )
                .unwrap();
        }
        let batch = recorder.into_trajectory_batch(DatasetMetadata::new("scalar", "rs/counter"));
        let transitions = batch.episodes()[0].transitions();
        assert!(!transitions[0].info().contains_key(EPISODE_METRICS_KEY));
        assert_final(transitions[1].info());
        assert_eq!(*transitions[0].reward(), 0.5);
        assert_eq!(*transitions[1].reward(), 1.0);
        reward_diagnostics::assert_round_trips(&batch);
    }

    #[test]
    fn episode_metrics_vector_recording_uses_terminal_info_under_every_autoreset_mode() {
        for (mode, recorded_mode) in [
            (VectorAutoResetMode::Disabled, AutoResetMode::None),
            (VectorAutoResetMode::NextStep, AutoResetMode::NextStep),
            (VectorAutoResetMode::SameStep, AutoResetMode::SameStep),
        ] {
            let mut env = counter_vector_env(2, mode);
            let mut metrics = VectorEpisodeMetrics::new(2, definitions()).unwrap();
            let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(
                2,
                RecorderOptions::new()
                    .with_info_filter(InfoFilter::all())
                    .with_auto_reset_mode(recorded_mode),
            );
            let reset = env.reset(VectorResetOptions::new()).unwrap();
            metrics.record_reset(&env, &reset).unwrap();
            recorder.record_reset(&env, &reset).unwrap();
            for _ in 0..2 {
                let actions = batched_actions(&[0, 1]);
                let mut step = env.step(actions.clone()).unwrap();
                for worker in step.worker_steps(2).unwrap() {
                    let index = worker.worker_index();
                    let mut raw = Info::new();
                    raw.insert("raw_reward", step.rewards[index]);
                    match worker.transition_info_source().unwrap() {
                        VectorStepInfoSource::Infos => {
                            step.infos.insert_worker_info(index, raw).unwrap();
                        }
                        VectorStepInfoSource::FinalInfos => {
                            step.final_infos.insert_worker_info(index, raw).unwrap();
                        }
                    }
                    step.rewards[index] *= 0.5;
                }
                metrics.record_step(&env, &mut step).unwrap();
                recorder.record_step(&env, &actions, &step).unwrap();
            }
            if mode == VectorAutoResetMode::NextStep {
                let actions = batched_actions(&[0, 1]);
                let mut step = env.step(actions.clone()).unwrap();
                metrics.record_step(&env, &mut step).unwrap();
                recorder.record_step(&env, &actions, &step).unwrap();
            }
            let batch =
                recorder.into_trajectory_batch(DatasetMetadata::new("vector", "rs/counter"));
            assert_eq!(batch.episodes().iter().map(Episode::len).sum::<usize>(), 4);
            for episode in &batch {
                assert!(!episode.reset().info().contains_key(EPISODE_METRICS_KEY));
                if !episode.is_empty() {
                    assert_final(episode.transitions()[1].info());
                }
            }
            reward_diagnostics::assert_round_trips(&batch);
        }
    }

    #[test]
    fn episode_metrics_payload_respects_existing_recorder_byte_budgets() {
        let mut env = CounterEnv::with(0, 1).unwrap();
        let reset = env.reset().unwrap();
        let mut metrics = EpisodeMetrics::new(definitions()).unwrap();
        let mut step = env.step(action(0)).unwrap();
        step.info.insert("raw_reward", step.reward);
        metrics.record_step(&mut step).unwrap();
        let mut reference = ScalarTrajectoryRecorder::<CounterEnv>::new(
            RecorderOptions::new().with_info_filter(InfoFilter::all()),
        );
        reference
            .record_reset(&reset.observation, &reset.info)
            .unwrap();
        reference
            .record_step(
                &action(0),
                &step.observation,
                step.reward,
                true,
                false,
                &Info::new(),
            )
            .unwrap();
        let without_metrics = reference.peak_active_episode_bytes();
        let mut bounded = ScalarTrajectoryRecorder::<CounterEnv>::new(
            RecorderOptions::new()
                .with_info_filter(InfoFilter::all())
                .with_max_bytes_per_episode(without_metrics),
        );
        bounded
            .record_reset(&reset.observation, &reset.info)
            .unwrap();
        let before = bounded.active_episode_bytes();
        let error = bounded
            .record_step(
                &action(0),
                &step.observation,
                step.reward,
                true,
                false,
                &step.info,
            )
            .unwrap_err();
        assert!(matches!(
            error,
            GymnasiumError::ActiveEpisodeLimitExceeded {
                resource: gymnasium_core::ActiveEpisodeLimit::Bytes,
                ..
            }
        ));
        assert_eq!(bounded.active_episode_transitions(), 0);
        assert_eq!(bounded.active_episode_bytes(), before);
        assert_eq!(bounded.completed_episodes(), []);
    }
}

fn unsupported_metadata_batch() -> TrajectoryBatch<f32, usize, f32> {
    let mut metadata = serde_json::to_value(DatasetMetadata::new("future", "rs/test")).unwrap();
    metadata["schema_version"] = serde_json::json!(DATASET_SCHEMA_VERSION + 1);
    TrajectoryBatch::new(serde_json::from_value(metadata).unwrap(), Vec::new())
}

#[test]
fn dataset_writers_reject_unsupported_metadata_before_output() {
    let batch = unsupported_metadata_batch();

    let mut jsonl_bytes = Vec::new();
    let error = {
        let mut jsonl_writer = JsonlTrajectoryWriter::new(&mut jsonl_bytes);
        jsonl_writer.write_batch(&batch).unwrap_err()
    };
    assert!(
        error.to_string().contains(&format!(
            "Unsupported dataset schema version {}; expected {DATASET_SCHEMA_VERSION}",
            DATASET_SCHEMA_VERSION + 1
        )),
        "{error}"
    );
    assert!(
        jsonl_bytes.is_empty(),
        "unsupported metadata emitted JSONL bytes"
    );

    #[cfg(feature = "arrow")]
    {
        let mut arrow_bytes = Vec::new();
        let Err(error) = ArrowIpcTrajectoryWriter::new(&mut arrow_bytes, &batch) else {
            panic!("unsupported metadata created an Arrow writer")
        };
        assert!(
            error.to_string().contains(&format!(
                "Unsupported dataset schema version {}; expected {DATASET_SCHEMA_VERSION}",
                DATASET_SCHEMA_VERSION + 1
            )),
            "{error}"
        );
        assert!(
            arrow_bytes.is_empty(),
            "unsupported metadata emitted Arrow bytes"
        );

        let valid_batch: TrajectoryBatch<f32, usize, f32> =
            TrajectoryBatch::new(DatasetMetadata::new("valid", "rs/test"), Vec::new());
        let expected_header = {
            let mut bytes = Vec::new();
            let writer = ArrowIpcTrajectoryWriter::new(&mut bytes, &valid_batch).unwrap();
            drop(writer);
            bytes
        };
        let mut arrow_stream = Vec::new();
        {
            let mut arrow_writer =
                ArrowIpcTrajectoryWriter::new(&mut arrow_stream, &valid_batch).unwrap();
            let error = arrow_writer.write_batch(&batch).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("Unsupported dataset schema version")
            );
        }
        assert_eq!(arrow_stream, expected_header);

        let error = batch.to_arrow_record_batch().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Unsupported dataset schema version")
        );

        let jsonl_path = temp_path("gymnasium_dataset_future_metadata", "jsonl");
        let arrow_path = temp_path("gymnasium_dataset_future_metadata", "arrow");
        let sentinel = b"existing-output";
        std::fs::write(&jsonl_path, sentinel).unwrap();
        std::fs::write(&arrow_path, sentinel).unwrap();

        let error = batch
            .write_jsonl_and_arrow(Some(&jsonl_path), Some(&arrow_path))
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Unsupported dataset schema version")
        );
        assert_eq!(std::fs::read(&jsonl_path).unwrap(), sentinel);
        assert_eq!(std::fs::read(&arrow_path).unwrap(), sentinel);

        let error = batch.write_arrow_ipc(&arrow_path).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Unsupported dataset schema version")
        );
        assert_eq!(std::fs::read(&arrow_path).unwrap(), sentinel);

        std::fs::remove_file(jsonl_path).unwrap();
        std::fs::remove_file(arrow_path).unwrap();

        let append_path = temp_path("gymnasium_dataset_future_metadata_append", "jsonl");
        std::fs::write(&append_path, sentinel).unwrap();
        let error = {
            let mut writer = JsonlTrajectoryWriter::append(&append_path).unwrap();
            writer.write_batch(&batch).unwrap_err()
        };
        assert!(
            error
                .to_string()
                .contains("Unsupported dataset schema version")
        );
        assert_eq!(std::fs::read(&append_path).unwrap(), sentinel);
        std::fs::remove_file(append_path).unwrap();
    }
}

#[test]
#[cfg(feature = "arrow")]
fn arrow_writer_emits_experimental_schema_metadata_and_rows() {
    use arrow_array::{Array, Float64Array, StringArray, UInt64Array};
    use arrow_ipc::reader::FileReader;
    use std::fs::File;
    use std::io::Cursor;

    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(
        RecorderOptions::new().with_info_filter(InfoFilter::all()),
    );
    let record_info = info();
    recorder
        .record_reset(&observation(&[0.0]), &record_info)
        .unwrap();
    recorder
        .record_step(
            &action(0),
            &observation(&[1.0]),
            1.0,
            true,
            false,
            &record_info,
        )
        .unwrap();
    let batch = recorder.into_trajectory_batch(
        DatasetMetadata::new("scalar", "rs/test")
            .with_package_version("1.3.0")
            .with_tag("suite", "arrow"),
    );

    let mut bytes = Vec::new();
    {
        let mut writer = ArrowIpcTrajectoryWriter::new(&mut bytes, &batch).unwrap();
        write_one_batch(&mut writer, &batch).unwrap();
    }
    let generic_reader = FileReader::try_new(Cursor::new(bytes), None).unwrap();
    assert_eq!(
        generic_reader.collect::<Result<Vec<_>, _>>().unwrap().len(),
        1
    );

    let record_batch = batch.to_arrow_record_batch().unwrap();
    assert_eq!(record_batch.num_rows(), 2);
    let row_type = record_batch
        .column_by_name("row_type")
        .map(|column| Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(row_type.value(0), "reset");
    assert_eq!(row_type.value(1), "transition");
    let step_index = record_batch
        .column_by_name("step_index")
        .map(|column| Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert!(step_index.is_null(0));
    assert_eq!(step_index.value(1), 0);
    let reward = record_batch
        .column_by_name("reward")
        .map(|column| Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert!(reward.is_null(0));
    assert_eq!(reward.value(1), 1.0);
    let reset_info = record_batch
        .column_by_name("reset_info")
        .map(|column| Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert!(reset_info.value(0).contains("\"length\":{\"U64\":3}"));
    let transition_info = record_batch
        .column_by_name("info")
        .map(|column| Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert!(transition_info.value(1).contains("\"length\":{\"U64\":3}"));

    let path = temp_path("gymnasium_dataset", "arrow");
    batch.write_arrow_ipc(&path).unwrap();

    let reader = FileReader::try_new(File::open(&path).unwrap(), None).unwrap();
    let schema = reader.schema();
    let metadata = schema.metadata();
    assert_eq!(
        metadata.get("gymnasium_rs.arrow_schema").unwrap(),
        "experimental"
    );
    assert_eq!(metadata.get("gymnasium_rs.env_id").unwrap(), "rs/test");
    let complete_metadata: DatasetMetadata = serde_json::from_str(
        metadata
            .get("gymnasium_rs.dataset_metadata")
            .expect("complete dataset metadata"),
    )
    .unwrap();
    assert_eq!(&complete_metadata, batch.metadata());
    let batches = reader.collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 2);

    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(feature = "arrow")]
fn arrow_writer_closes_after_a_failed_write_so_finish_cannot_complete_a_torn_file() {
    use std::cell::Cell;
    use std::rc::Rc;

    struct FailWhenArmed {
        bytes: Vec<u8>,
        armed: Rc<Cell<bool>>,
    }
    impl std::io::Write for FailWhenArmed {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.armed.get() {
                return Err(std::io::Error::other("injected write failure"));
            }
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(RecorderOptions::new());
    recorder
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("torn", "rs/test"));
    let armed = Rc::new(Cell::new(false));
    let output = FailWhenArmed {
        bytes: Vec::new(),
        armed: Rc::clone(&armed),
    };
    let mut writer = ArrowIpcTrajectoryWriter::new(output, &batch).unwrap();
    writer.write_batch(&batch).unwrap();

    armed.set(true);
    let _ = writer.write_batch(&batch).unwrap_err();
    // The output recovers, but the failed batch may have left a partial block.
    armed.set(false);
    let error = writer.write_batch(&batch).unwrap_err();
    assert!(
        error.to_string().contains("after the writer finished"),
        "{error}"
    );
    let _ = writer.finish().unwrap_err();
}

#[test]
#[cfg(feature = "arrow")]
fn arrow_writer_rejects_metadata_drift_after_header_creation() {
    let metadata = DatasetMetadata::new("same", "rs/test/same").with_tag("variant", "first");
    let first = TrajectoryBatch::<f32, usize, f32>::new(metadata.clone(), Vec::new());
    let second =
        TrajectoryBatch::<f32, usize, f32>::new(metadata.with_tag("variant", "second"), Vec::new());
    let mut bytes = Vec::new();
    let mut writer = ArrowIpcTrajectoryWriter::new(&mut bytes, &first).unwrap();

    writer.write_batch(&first).unwrap();
    let error = writer.write_batch(&second).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("schema or metadata does not match the writer header"),
        "{error}"
    );
    writer.finish().unwrap();
}

#[test]
#[cfg(feature = "arrow")]
fn arrow_record_batch_preserves_vector_resets_worker_boundaries_and_final_observations() {
    use arrow_array::{BooleanArray, StringArray, UInt64Array};

    let mut env = counter_vector_env(1, VectorAutoResetMode::SameStep);
    let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(
        2,
        RecorderOptions::new()
            .with_auto_reset_mode(AutoResetMode::SameStep)
            .with_info_filter(InfoFilter::all()),
    );

    let reset = env.reset(VectorResetOptions::new()).unwrap();
    recorder.record_reset(&env, &reset).unwrap();
    let step_actions = batched_actions(&[0, 1]);
    let step = env.step(step_actions.clone()).unwrap();
    recorder.record_step(&env, &step_actions, &step).unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("vector", "rs/counter"));

    let record_batch = batch.to_arrow_record_batch().unwrap();
    assert_eq!(record_batch.num_rows(), 6);

    let row_type = record_batch
        .column_by_name("row_type")
        .map(|column| arrow_array::Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<StringArray>()
        .unwrap();
    let worker_index = record_batch
        .column_by_name("worker_index")
        .map(|column| arrow_array::Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    let auto_reset_mode = record_batch
        .column_by_name("auto_reset_mode")
        .map(|column| arrow_array::Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<StringArray>()
        .unwrap();
    let final_observation_values = record_batch
        .column_by_name("final_observation_values")
        .map(|column| arrow_array::Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<StringArray>()
        .unwrap();
    let terminated = record_batch
        .column_by_name("terminated")
        .map(|column| arrow_array::Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<BooleanArray>()
        .unwrap();

    assert_eq!(row_type.value(0), "reset");
    assert_eq!(worker_index.value(0), 0);
    assert_eq!(auto_reset_mode.value(0), "same_step");
    assert_eq!(row_type.value(1), "transition");
    assert_eq!(worker_index.value(1), 0);
    assert_eq!(final_observation_values.value(1), "[1.0]");
    assert!(terminated.value(1));
    assert_eq!(row_type.value(2), "reset");
    assert_eq!(worker_index.value(2), 0);
    assert_eq!(row_type.value(3), "reset");
    assert_eq!(worker_index.value(3), 1);
    assert_eq!(row_type.value(4), "transition");
    assert_eq!(worker_index.value(4), 1);
    assert_eq!(final_observation_values.value(4), "[1.0]");
    assert_eq!(row_type.value(5), "reset");
    assert_eq!(worker_index.value(5), 1);
}

#[test]
#[cfg(feature = "arrow")]
fn arrow_ipc_summary_validates_schema_metadata_and_counts_rows() {
    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::default();
    recorder
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    recorder
        .record_step(
            &action(0),
            &observation(&[1.0]),
            1.0,
            true,
            false,
            &Info::new(),
        )
        .unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("scalar", "rs/test"));
    let path = temp_path("gymnasium_dataset_summary", "arrow");
    batch.write_arrow_ipc(&path).unwrap();

    let summary = summarize_arrow_ipc(&path).unwrap();

    assert_eq!(summary.num_batches(), 1);
    assert_eq!(summary.num_rows(), 2);
    assert_eq!(summary.num_reset_rows(), 1);
    assert_eq!(summary.num_transition_rows(), 1);
    assert_eq!(
        summary.metadata().get("gymnasium_rs.arrow_schema").unwrap(),
        "experimental"
    );
    assert_eq!(
        summary.metadata().get("gymnasium_rs.env_id").unwrap(),
        "rs/test"
    );
    assert!(
        summary
            .columns()
            .iter()
            .any(|column| column.name() == "final_observation_values" && column.nullable())
    );

    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(feature = "arrow")]
fn arrow_ipc_summary_rejects_files_without_gymnasium_schema_marker() {
    use arrow_array::{ArrayRef, RecordBatch, StringArray};
    use arrow_ipc::writer::FileWriter;
    use arrow_schema::{DataType, Field, Schema};
    use std::fs::File;
    use std::sync::Arc;

    let path = temp_path("gymnasium_dataset_wrong_schema", "arrow");
    let schema = Arc::new(Schema::new(vec![Field::new(
        "row_type",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(StringArray::from(vec!["transition"])) as ArrayRef],
    )
    .unwrap();
    {
        let file = File::create(&path).unwrap();
        let mut writer = FileWriter::try_new(file, schema.as_ref()).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    let err = summarize_arrow_ipc(&path).unwrap_err();

    assert!(format!("{err}").contains("gymnasium_rs.arrow_schema"));

    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(feature = "arrow")]
fn arrow_ipc_summary_rejects_unsupported_dataset_schema_version() {
    use arrow_ipc::writer::FileWriter;
    use arrow_schema::Schema;
    use std::fs::File;
    use std::sync::Arc;

    let domain_batch = TrajectoryBatch::<f32, usize, f32>::new(
        DatasetMetadata::new("invalid-version", "rs/test"),
        Vec::new(),
    );
    let record_batch = domain_batch.to_arrow_record_batch().unwrap();
    let mut metadata = record_batch.schema().metadata().clone();
    metadata.insert(
        "gymnasium_rs.schema_version".to_string(),
        (DATASET_SCHEMA_VERSION + 1).to_string(),
    );
    let schema = Arc::new(Schema::new_with_metadata(
        record_batch.schema().fields().clone(),
        metadata,
    ));
    let path = temp_path("gymnasium_dataset_wrong_version", "arrow");
    {
        let file = File::create(&path).unwrap();
        let mut writer = FileWriter::try_new(file, schema.as_ref()).unwrap();
        writer.finish().unwrap();
    }

    let error = summarize_arrow_ipc(&path).unwrap_err();
    assert!(
        error.to_string().contains(&format!(
            "Unsupported dataset schema version {}; expected {DATASET_SCHEMA_VERSION}",
            DATASET_SCHEMA_VERSION + 1
        )),
        "{error}"
    );

    std::fs::remove_file(path).unwrap();
}

/// Schema test: the experimental Arrow interchange schema is pinned exactly — every column
/// name, physical type, and nullability, plus the complete `gymnasium_rs.*` metadata key
/// vocabulary. Any rename, retype, added, or dropped column fails here deliberately, because
/// external readers key on these names.
///
/// The payload assertions pin the **opaque-interchange terminology**: every tensor payload
/// (`*_shape`/`*_values` pair) and info payload column is JSON text in a `Utf8` column — not a
/// typed Arrow list/struct column.
#[test]
#[cfg(feature = "arrow")]
fn arrow_schema_pins_exact_column_names_types_nullability_and_metadata_keys() {
    use arrow_array::{Array, StringArray};
    use arrow_schema::DataType;

    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(
        RecorderOptions::new().with_info_filter(InfoFilter::all()),
    );
    recorder
        .record_reset(&observation(&[0.0]), &info())
        .unwrap();
    recorder
        .record_step(&action(0), &observation(&[1.0]), 1.0, true, false, &info())
        .unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("schema-pin", "rs/test"));
    let record_batch = batch.to_arrow_record_batch().unwrap();
    let schema = record_batch.schema();

    // The exact (name, physical type, nullable) table, in column order.
    let expected: [(&str, DataType, bool); 18] = [
        ("episode_index", DataType::UInt64, false),
        ("step_index", DataType::UInt64, true),
        ("row_type", DataType::Utf8, false),
        ("worker_index", DataType::UInt64, true),
        ("auto_reset_mode", DataType::Utf8, false),
        ("reset_observation_shape", DataType::Utf8, true),
        ("reset_observation_values", DataType::Utf8, true),
        ("reset_info", DataType::Utf8, true),
        ("reward", DataType::Float64, true),
        ("terminated", DataType::Boolean, true),
        ("truncated", DataType::Boolean, true),
        ("observation_shape", DataType::Utf8, true),
        ("observation_values", DataType::Utf8, true),
        ("action_shape", DataType::Utf8, true),
        ("action_values", DataType::Utf8, true),
        ("final_observation_shape", DataType::Utf8, true),
        ("final_observation_values", DataType::Utf8, true),
        ("info", DataType::Utf8, true),
    ];
    assert_eq!(
        schema.fields().len(),
        expected.len(),
        "the experimental schema has exactly these columns; adding or dropping one is a \
         deliberate schema change"
    );
    for (index, (name, data_type, nullable)) in expected.iter().enumerate() {
        let field = schema.field(index);
        assert_eq!(field.name(), name, "column {index} name");
        assert_eq!(
            field.data_type(),
            data_type,
            "column `{name}` physical type"
        );
        assert_eq!(
            field.is_nullable(),
            *nullable,
            "column `{name}` nullability"
        );
    }

    // The complete metadata key vocabulary, exactly.
    let mut keys: Vec<&str> = schema.metadata().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec![
            "gymnasium_rs.arrow_schema",
            "gymnasium_rs.created_unix_seconds",
            "gymnasium_rs.dataset_metadata",
            "gymnasium_rs.dataset_name",
            "gymnasium_rs.env_id",
            "gymnasium_rs.schema_version",
        ]
    );
    assert_eq!(
        schema.metadata().get("gymnasium_rs.arrow_schema").unwrap(),
        "experimental"
    );

    // Opaque-interchange pin: payload columns carry JSON text, not typed Arrow structures.
    for (column, row_index) in [
        ("reset_observation_shape", 0),
        ("reset_observation_values", 0),
        ("reset_info", 0),
        ("observation_shape", 1),
        ("observation_values", 1),
        ("action_shape", 1),
        ("action_values", 1),
        ("final_observation_shape", 1),
        ("final_observation_values", 1),
        ("info", 1),
    ] {
        let payload = record_batch
            .column_by_name(column)
            .map(|array| Array::as_any(array.as_ref()))
            .unwrap()
            .downcast_ref::<StringArray>()
            .unwrap_or_else(|| panic!("column `{column}` must be a Utf8 string column"))
            .value(row_index);
        serde_json::from_str::<serde_json::Value>(payload)
            .unwrap_or_else(|error| panic!("column `{column}` must hold JSON text: {error}"));
    }
}

/// No-silent-fallback test: a file whose `gymnasium_rs.arrow_schema` marker names any OTHER
/// contract value is rejected with an explicit error naming the unsupported value — the reader
/// must not fall back to treating it as the experimental contract it knows.
#[test]
#[cfg(feature = "arrow")]
fn arrow_ipc_summary_rejects_an_unsupported_arrow_schema_marker_value() {
    use arrow_ipc::writer::FileWriter;
    use arrow_schema::Schema;
    use std::fs::File;
    use std::sync::Arc;

    let domain_batch = TrajectoryBatch::<f32, usize, f32>::new(
        DatasetMetadata::new("unsupported-marker", "rs/test"),
        Vec::new(),
    );
    let record_batch = domain_batch.to_arrow_record_batch().unwrap();
    let mut metadata = record_batch.schema().metadata().clone();
    metadata.insert(
        "gymnasium_rs.arrow_schema".to_string(),
        "analytical-v2".to_string(),
    );
    let schema = Arc::new(Schema::new_with_metadata(
        record_batch.schema().fields().clone(),
        metadata,
    ));
    let path = temp_path("gymnasium_dataset_unsupported_marker", "arrow");
    {
        let file = File::create(&path).unwrap();
        let mut writer = FileWriter::try_new(file, schema.as_ref()).unwrap();
        writer.finish().unwrap();
    }

    let error = summarize_arrow_ipc(&path).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Unsupported gymnasium_rs.arrow_schema metadata: analytical-v2"),
        "{error}"
    );

    std::fs::remove_file(path).unwrap();
}

// === Structural validation owned by the dataset domain ===

#[test]
fn tensor_record_validated_constructor_owns_element_count_rules() {
    let record = TensorRecord::new(vec![2, 2], vec![1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(record.shape(), &[2, 2]);
    assert_eq!(record.values(), &[1.0, 2.0, 3.0, 4.0]);

    let scalar = TensorRecord::new(Vec::new(), vec![7_usize]).unwrap();
    assert_eq!(scalar.values(), &[7]);

    let empty = TensorRecord::new(vec![0], Vec::<f32>::new()).unwrap();
    assert_eq!(empty.values(), [] as [f32; 0]);

    let mismatch = TensorRecord::new(vec![2, 2], vec![1.0_f32]).unwrap_err();
    assert!(mismatch.to_string().contains("4 element(s)"), "{mismatch}");
    assert!(mismatch.to_string().contains("1 value(s)"), "{mismatch}");

    let overflow = TensorRecord::new(vec![usize::MAX, 2], vec![1.0_f32]).unwrap_err();
    assert!(overflow.to_string().contains("overflows"), "{overflow}");
}

#[test]
fn deserialized_tensor_record_rejects_element_count_mismatch() {
    let error =
        serde_json::from_str::<TensorRecord<f32>>(r#"{"shape":[2,2],"values":[1.0,2.0,3.0]}"#)
            .unwrap_err();
    assert!(error.to_string().contains("4 element(s)"), "{error}");

    let record =
        serde_json::from_str::<TensorRecord<f32>>(r#"{"shape":[3],"values":[1.0,2.0,3.0]}"#)
            .unwrap();
    assert_eq!(record.shape(), &[3]);
    assert_eq!(record.values(), &[1.0, 2.0, 3.0]);
}

#[test]
fn deserialized_transition_rejects_final_observation_violations() {
    let no_terminal_flags = r#"{
        "action": {"shape": [1], "values": [0]},
        "observation": {"shape": [1], "values": [1.0]},
        "reward": 1.0,
        "terminated": false,
        "truncated": false,
        "final_observation": {"shape": [1], "values": [1.0]},
        "info": {"values": {}}
    }"#;
    let error = serde_json::from_str::<Transition<f32, usize, f32>>(no_terminal_flags).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("neither terminated nor truncated"),
        "{error}"
    );

    let shape_mismatch = r#"{
        "action": {"shape": [1], "values": [0]},
        "observation": {"shape": [1], "values": [1.0]},
        "reward": 1.0,
        "terminated": true,
        "truncated": false,
        "final_observation": {"shape": [2], "values": [1.0, 2.0]},
        "info": {"values": {}}
    }"#;
    let error = serde_json::from_str::<Transition<f32, usize, f32>>(shape_mismatch).unwrap_err();
    assert!(
        error.to_string().contains("final observation shape"),
        "{error}"
    );

    let valid = r#"{
        "action": {"shape": [1], "values": [0]},
        "observation": {"shape": [1], "values": [1.0]},
        "reward": 1.0,
        "terminated": true,
        "truncated": false,
        "final_observation": {"shape": [1], "values": [2.0]},
        "info": {"values": {}}
    }"#;
    let transition = serde_json::from_str::<Transition<f32, usize, f32>>(valid).unwrap();
    assert_eq!(transition.final_observation().unwrap().values(), &[2.0]);
}

fn episode_json(transitions: &[&str]) -> String {
    format!(
        r#"{{
            "worker_index": null,
            "auto_reset_mode": "none",
            "reset": {{
                "observation": {{"shape": [1], "values": [0.0]}},
                "info": {{"values": {{}}}}
            }},
            "transitions": [{}]
        }}"#,
        transitions.join(",")
    )
}

fn transition_json(observation: &str, action: &str, terminated: bool) -> String {
    format!(
        r#"{{
            "action": {action},
            "observation": {observation},
            "reward": 1.0,
            "terminated": {terminated},
            "truncated": false,
            "final_observation": null,
            "info": {{"values": {{}}}}
        }}"#
    )
}

#[test]
fn deserialized_episode_rejects_lifecycle_and_continuity_violations() {
    let terminal = transition_json(
        r#"{"shape": [1], "values": [1.0]}"#,
        r#"{"shape": [1], "values": [0]}"#,
        true,
    );
    let tail = transition_json(
        r#"{"shape": [1], "values": [2.0]}"#,
        r#"{"shape": [1], "values": [0]}"#,
        false,
    );
    let error = serde_json::from_str::<Episode<f32, usize, f32>>(&episode_json(&[
        terminal.as_str(),
        tail.as_str(),
    ]))
    .unwrap_err();
    assert!(error.to_string().contains("already ended"), "{error}");

    let observation_drift = transition_json(
        r#"{"shape": [2], "values": [1.0, 2.0]}"#,
        r#"{"shape": [1], "values": [0]}"#,
        false,
    );
    let error = serde_json::from_str::<Episode<f32, usize, f32>>(&episode_json(&[
        observation_drift.as_str(),
    ]))
    .unwrap_err();
    assert!(error.to_string().contains("observation shape"), "{error}");

    let first = transition_json(
        r#"{"shape": [1], "values": [1.0]}"#,
        r#"{"shape": [1], "values": [0]}"#,
        false,
    );
    let action_drift = transition_json(
        r#"{"shape": [1], "values": [2.0]}"#,
        r#"{"shape": [2], "values": [0, 1]}"#,
        false,
    );
    let error = serde_json::from_str::<Episode<f32, usize, f32>>(&episode_json(&[
        first.as_str(),
        action_drift.as_str(),
    ]))
    .unwrap_err();
    assert!(error.to_string().contains("action shape"), "{error}");

    let valid = serde_json::from_str::<Episode<f32, usize, f32>>(&episode_json(&[
        first.as_str(),
        terminal.as_str(),
    ]))
    .unwrap();
    assert_eq!(valid.transitions().len(), 2);
}

#[test]
fn jsonl_reader_rejects_structurally_invalid_episodes_at_ingress_with_line_numbers() {
    use std::io::Cursor;

    let metadata = DatasetMetadata::new("ingress", "rs/test");
    let metadata_json = serde_json::to_string(&metadata).unwrap();
    let corrupt_episode = r#"{"worker_index":null,"auto_reset_mode":"none","reset":{"observation":{"shape":[2],"values":[0.0]},"info":{"values":{}}},"transitions":[]}"#;
    let input = format!(
        "{{\"type\":\"metadata\",\"payload\":{metadata_json}}}\n{{\"type\":\"episode\",\"payload\":{corrupt_episode}}}\n"
    );

    let mut reader = JsonlTrajectoryReader::new(Cursor::new(input));
    let error = reader.next_batch::<f64, f64, f64>().unwrap_err();
    assert!(error.to_string().contains("line 2"), "{error}");
    assert!(error.to_string().contains("2 element(s)"), "{error}");
}

#[test]
fn jsonl_reader_refuses_positional_array_structs_that_would_skip_path_limits() {
    use std::io::Cursor;

    let limits = DatasetLimits::default()
        .with_max_transitions_per_episode(1)
        .with_max_tensor_elements(2);
    let transition = r#"[[[1],[0]],[[5],[1,2,3,4,5]],1.0,false,false,null,{"values":{}}]"#;
    let payloads = [
        // The whole episode payload written positionally.
        format!(
            r#"[null,"none",{{"observation":[[5],[1,2,3,4,5]],"info":{{"values":{{}}}}}},[{transition},{transition},{transition}]]"#
        ),
        // Only one transition written positionally.
        format!(
            r#"{{"worker_index":null,"auto_reset_mode":"none","reset":{{"observation":{{"shape":[1],"values":[0.0]}},"info":{{"values":{{}}}}}},"transitions":[{transition}]}}"#
        ),
    ];
    for payload in payloads {
        let input = format!("{{\"type\":\"episode\",\"payload\":{payload}}}\n");
        let mut reader = JsonlTrajectoryReader::new_with_limits(Cursor::new(input), limits);
        let error = reader.next_batch::<f64, f64, f64>().unwrap_err();
        assert!(error.to_string().contains("found an array"), "{error}");
    }
}

#[test]
fn recorder_rejects_mid_episode_tensor_shape_drift_before_mutation() {
    let mut recorder = ScalarTrajectoryRecorder::<CounterEnv>::new(RecorderOptions::new());
    recorder
        .record_reset(&observation(&[0.0]), &Info::new())
        .unwrap();
    recorder
        .record_step(
            &action(0),
            &observation(&[1.0]),
            1.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap();

    let error = recorder
        .record_step(
            &action(1),
            &observation(&[2.0, 3.0]),
            2.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("observation shape"), "{error}");
    assert!(error.to_string().contains("was not modified"), "{error}");

    let wide_action = arr1(&[0_usize, 1]).into_dyn();
    let error = recorder
        .record_step(
            &wide_action,
            &observation(&[2.0]),
            2.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("action shape"), "{error}");
    assert!(error.to_string().contains("was not modified"), "{error}");

    recorder
        .record_step(
            &action(1),
            &observation(&[2.0]),
            2.0,
            true,
            false,
            &Info::new(),
        )
        .unwrap();
    let episodes = recorder.completed_episodes();
    assert_eq!(episodes.len(), 1);
    assert_eq!(episodes[0].transitions().len(), 2);
}

#[cfg(feature = "arrow")]
mod arrow_ingress {
    use super::*;
    use arrow_array::{
        ArrayRef, BooleanArray, Float64Array, RecordBatch, StringArray, UInt64Array,
    };
    use arrow_ipc::writer::FileWriter;
    use arrow_schema::{DataType, Field, Schema};
    use std::fs::File;
    use std::path::PathBuf;
    use std::sync::Arc;

    #[derive(Clone)]
    struct ArrowRow {
        episode_index: u64,
        step_index: Option<u64>,
        row_type: &'static str,
        worker_index: Option<u64>,
        auto_reset_mode: &'static str,
        reset_observation_shape: Option<String>,
        reset_observation_values: Option<String>,
        reset_info: Option<String>,
        reward: Option<f64>,
        terminated: Option<bool>,
        truncated: Option<bool>,
        observation_shape: Option<String>,
        observation_values: Option<String>,
        action_shape: Option<String>,
        action_values: Option<String>,
        final_observation_shape: Option<String>,
        final_observation_values: Option<String>,
        info: Option<String>,
    }

    fn reset_row(episode_index: u64) -> ArrowRow {
        ArrowRow {
            episode_index,
            step_index: None,
            row_type: "reset",
            worker_index: None,
            auto_reset_mode: "none",
            reset_observation_shape: Some("[1]".to_string()),
            reset_observation_values: Some("[0.0]".to_string()),
            reset_info: Some(r#"{"values":{}}"#.to_string()),
            reward: None,
            terminated: None,
            truncated: None,
            observation_shape: None,
            observation_values: None,
            action_shape: None,
            action_values: None,
            final_observation_shape: None,
            final_observation_values: None,
            info: None,
        }
    }

    fn transition_row(episode_index: u64, step_index: u64, terminated: bool) -> ArrowRow {
        ArrowRow {
            episode_index,
            step_index: Some(step_index),
            row_type: "transition",
            worker_index: None,
            auto_reset_mode: "none",
            reset_observation_shape: None,
            reset_observation_values: None,
            reset_info: None,
            reward: Some(1.0),
            terminated: Some(terminated),
            truncated: Some(false),
            observation_shape: Some("[1]".to_string()),
            observation_values: Some("[0.5]".to_string()),
            action_shape: Some("[1]".to_string()),
            action_values: Some("[0]".to_string()),
            final_observation_shape: None,
            final_observation_values: None,
            info: Some(r#"{"values":{}}"#.to_string()),
        }
    }

    fn canonical_schema() -> Arc<Schema> {
        TrajectoryBatch::<f32, usize, f32>::new(
            DatasetMetadata::new("arrow-ingress", "rs/test"),
            Vec::new(),
        )
        .to_arrow_record_batch()
        .unwrap()
        .schema()
    }

    fn make_record_batch(rows: &[ArrowRow], schema: Arc<Schema>) -> RecordBatch {
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(UInt64Array::from(
                rows.iter().map(|row| row.episode_index).collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                rows.iter().map(|row| row.step_index).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|row| row.row_type).collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                rows.iter().map(|row| row.worker_index).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.auto_reset_mode)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.reset_observation_shape.clone())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.reset_observation_values.clone())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.reset_info.clone())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                rows.iter().map(|row| row.reward).collect::<Vec<_>>(),
            )),
            Arc::new(BooleanArray::from(
                rows.iter().map(|row| row.terminated).collect::<Vec<_>>(),
            )),
            Arc::new(BooleanArray::from(
                rows.iter().map(|row| row.truncated).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.observation_shape.clone())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.observation_values.clone())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.action_shape.clone())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.action_values.clone())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.final_observation_shape.clone())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.final_observation_values.clone())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter().map(|row| row.info.clone()).collect::<Vec<_>>(),
            )),
        ];
        RecordBatch::try_new(schema, arrays).unwrap()
    }

    fn write_rows(rows: &[ArrowRow], schema: Arc<Schema>) -> PathBuf {
        let batch = make_record_batch(rows, Arc::clone(&schema));

        let path = temp_path("gymnasium_dataset_arrow_ingress", "arrow");
        {
            let file = File::create(&path).unwrap();
            let mut writer = FileWriter::try_new(file, schema.as_ref()).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
        path
    }

    fn empty_ipc_bytes(batch_count: usize) -> Vec<u8> {
        let schema = canonical_schema();
        let batch = make_record_batch(&[], Arc::clone(&schema));
        let mut bytes = Vec::new();
        let mut writer = FileWriter::try_new(&mut bytes, schema.as_ref()).unwrap();
        for _ in 0..batch_count {
            writer.write(&batch).unwrap();
        }
        writer.finish().unwrap();
        bytes
    }

    fn legacy_empty_ipc_bytes(batch_count: usize) -> Vec<u8> {
        let schema = canonical_schema();
        let batch = make_record_batch(&[], Arc::clone(&schema));
        let options =
            arrow_ipc::writer::IpcWriteOptions::try_new(8, true, arrow_ipc::MetadataVersion::V4)
                .unwrap();
        let mut bytes = Vec::new();
        let mut writer =
            FileWriter::try_new_with_options(&mut bytes, schema.as_ref(), options).unwrap();
        for _ in 0..batch_count {
            writer.write(&batch).unwrap();
        }
        writer.finish().unwrap();
        bytes
    }

    fn write_schema_only(schema: Arc<Schema>, metadata: Option<(&str, &str)>) -> PathBuf {
        let path = temp_path("gymnasium_dataset_arrow_schema_fixture", "arrow");
        let file = File::create(&path).unwrap();
        let mut writer = FileWriter::try_new(file, schema.as_ref()).unwrap();
        if let Some((key, value)) = metadata {
            writer.write_metadata(key, value);
        }
        writer.finish().unwrap();
        path
    }

    fn footer_bounds(bytes: &[u8]) -> (usize, usize) {
        let trailer_start = bytes.len() - 10;
        let footer_len =
            i32::from_le_bytes(bytes[trailer_start..trailer_start + 4].try_into().unwrap())
                as usize;
        (trailer_start - footer_len, trailer_start)
    }

    fn block_location(bytes: &[u8], block_index: usize) -> usize {
        let (footer_start, trailer_start) = footer_bounds(bytes);
        let footer = arrow_ipc::root_as_footer(&bytes[footer_start..trailer_start]).unwrap();
        let block = footer.recordBatches().unwrap().get(block_index);
        std::ptr::from_ref(block) as usize - bytes[footer_start..trailer_start].as_ptr() as usize
            + footer_start
    }

    fn block_values(bytes: &[u8], block_index: usize) -> (usize, usize, usize) {
        let (footer_start, trailer_start) = footer_bounds(bytes);
        let footer = arrow_ipc::root_as_footer(&bytes[footer_start..trailer_start]).unwrap();
        let block = footer.recordBatches().unwrap().get(block_index);
        (
            usize::try_from(block.offset()).unwrap(),
            usize::try_from(block.metaDataLength()).unwrap(),
            usize::try_from(block.bodyLength()).unwrap(),
        )
    }

    fn patch_block_i64(bytes: &mut [u8], block_index: usize, field_offset: usize, value: i64) {
        let location = block_location(bytes, block_index) + field_offset;
        bytes[location..location + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn patch_buffer_i64(
        bytes: &mut [u8],
        block_index: usize,
        buffer_index: usize,
        field_offset: usize,
        value: i64,
    ) {
        let (block_offset, metadata_len, _) = block_values(bytes, block_index);
        let location = {
            let metadata = &bytes[block_offset..block_offset + metadata_len];
            let prefix_len = if metadata[..4] == [0xff; 4] { 8 } else { 4 };
            let message = arrow_ipc::root_as_message(&metadata[prefix_len..]).unwrap();
            let buffer = message
                .header_as_record_batch()
                .unwrap()
                .buffers()
                .unwrap()
                .get(buffer_index);
            std::ptr::from_ref(buffer) as usize - metadata.as_ptr() as usize + field_offset
        };
        bytes[block_offset + location..block_offset + location + 8]
            .copy_from_slice(&value.to_le_bytes());
    }

    fn patch_message_i64(bytes: &mut [u8], block_index: usize, field_offset: usize, value: i64) {
        let (block_offset, metadata_len, _) = block_values(bytes, block_index);
        let (prefix_len, location) = {
            let metadata = &bytes[block_offset..block_offset + metadata_len];
            let prefix_len = if metadata[..4] == [0xff; 4] { 8 } else { 4 };
            let message = arrow_ipc::root_as_message(&metadata[prefix_len..]).unwrap();
            (
                prefix_len,
                message._tab.loc() + message._tab.vtable().get(field_offset as u16) as usize,
            )
        };
        bytes[block_offset + prefix_len + location..block_offset + prefix_len + location + 8]
            .copy_from_slice(&value.to_le_bytes());
    }

    fn patch_record_batch_vector_len(
        bytes: &mut [u8],
        block_index: usize,
        buffer_vector: bool,
        length: u32,
    ) {
        let (block_offset, metadata_len, _) = block_values(bytes, block_index);
        let location = {
            let metadata = &bytes[block_offset..block_offset + metadata_len];
            let prefix_len = if metadata[..4] == [0xff; 4] { 8 } else { 4 };
            let message = arrow_ipc::root_as_message(&metadata[prefix_len..]).unwrap();
            let record_batch = message.header_as_record_batch().unwrap();
            let vector_bytes = if buffer_vector {
                record_batch.buffers().unwrap().bytes()
            } else {
                record_batch.nodes().unwrap().bytes()
            };
            vector_bytes.as_ptr() as usize - metadata.as_ptr() as usize - 4
        };
        bytes[block_offset + location..block_offset + location + 4]
            .copy_from_slice(&length.to_le_bytes());
    }

    fn patch_footer_uoffset(bytes: &mut [u8], field_offset: usize) {
        let (footer_start, trailer_start) = footer_bounds(bytes);
        let (table_location, vtable_offset) = {
            let footer = arrow_ipc::root_as_footer(&bytes[footer_start..trailer_start]).unwrap();
            let table_location = footer._tab.loc();
            let relative = i32::from_le_bytes(
                bytes[footer_start + table_location..footer_start + table_location + 4]
                    .try_into()
                    .unwrap(),
            );
            (table_location, relative)
        };
        let vtable_location =
            usize::try_from(i64::try_from(table_location).unwrap() - i64::from(vtable_offset))
                .unwrap();
        bytes[footer_start + vtable_location + field_offset
            ..footer_start + vtable_location + field_offset + 2]
            .copy_from_slice(&0_u16.to_le_bytes());
    }

    fn patch_footer_metadata_field(bytes: &mut [u8], value: bool) {
        let (footer_start, trailer_start) = footer_bounds(bytes);
        let (table_location, vtable_offset, slot) = {
            let footer = arrow_ipc::root_as_footer(&bytes[footer_start..trailer_start]).unwrap();
            let metadata = footer.custom_metadata().unwrap();
            let entry = metadata.get(0);
            let slot = if value {
                arrow_ipc::KeyValue::VT_VALUE
            } else {
                arrow_ipc::KeyValue::VT_KEY
            };
            let table_location = entry._tab.loc();
            let relative = i32::from_le_bytes(
                bytes[footer_start + table_location..footer_start + table_location + 4]
                    .try_into()
                    .unwrap(),
            );
            (table_location, relative, usize::from(slot))
        };
        let vtable_location =
            usize::try_from(i64::try_from(table_location).unwrap() - i64::from(vtable_offset))
                .unwrap();
        bytes[footer_start + vtable_location + slot..footer_start + vtable_location + slot + 2]
            .copy_from_slice(&0_u16.to_le_bytes());
    }

    fn assert_malformed_fixture(bytes: Vec<u8>, expected: &str) {
        let path = temp_path("gymnasium_dataset_arrow_malformed", "arrow");
        std::fs::write(&path, &bytes).unwrap();
        let error = summarize_arrow_ipc(&path).unwrap_err();
        assert!(
            error.to_string().contains(expected),
            "expected `{expected}` in `{error}`"
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_preflight_rejects_missing_and_unknown_metadata_before_conversion() {
        let canonical = canonical_schema();
        let mut missing_metadata = canonical.metadata().clone();
        missing_metadata.remove("gymnasium_rs.arrow_schema");
        let missing_schema = Arc::new(Schema::new_with_metadata(
            canonical.fields().clone(),
            missing_metadata,
        ));
        let path = write_schema_only(missing_schema, None);
        let error = summarize_arrow_ipc(&path).unwrap_err();
        assert!(
            error.to_string().contains("gymnasium_rs.arrow_schema"),
            "{error}"
        );
        std::fs::remove_file(path).unwrap();

        let path = write_schema_only(canonical, Some(("untrusted.key", "value")));
        let error = summarize_arrow_ipc(&path).unwrap_err();
        assert!(
            error.to_string().contains("unknown key `untrusted.key`"),
            "{error}"
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_preflight_rejects_extra_and_retyped_schema_fields() {
        let canonical = canonical_schema();
        let mut extra_fields = canonical.fields().iter().cloned().collect::<Vec<_>>();
        extra_fields.push(Field::new("extra", DataType::UInt64, false).into());
        let extra_schema = Arc::new(Schema::new_with_metadata(
            extra_fields,
            canonical.metadata().clone(),
        ));
        let path = write_schema_only(extra_schema, None);
        let error = summarize_arrow_ipc(&path).unwrap_err();
        assert!(error.to_string().contains("expected exactly 18"), "{error}");
        std::fs::remove_file(path).unwrap();

        let retyped_fields = canonical
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                if index == 0 {
                    Field::new(field.name(), DataType::UInt32, field.is_nullable())
                } else {
                    field.as_ref().clone()
                }
            })
            .collect::<Vec<_>>();
        let retyped_schema = Arc::new(Schema::new_with_metadata(
            retyped_fields,
            canonical.metadata().clone(),
        ));
        let path = write_schema_only(retyped_schema, None);
        let error = summarize_arrow_ipc(&path).unwrap_err();
        assert!(error.to_string().contains("unsupported type"), "{error}");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_preflight_rejects_missing_footer_metadata_value() {
        let path = temp_path("gymnasium_dataset_arrow_footer_metadata", "arrow");
        {
            let schema = canonical_schema();
            let file = File::create(&path).unwrap();
            let mut writer = FileWriter::try_new(file, schema.as_ref()).unwrap();
            writer.write_metadata("gymnasium_rs.env_id", "fixture");
            writer.finish().unwrap();
        }
        let mut bytes = std::fs::read(&path).unwrap();
        patch_footer_metadata_field(&mut bytes, true);
        std::fs::write(&path, &bytes).unwrap();
        let error = summarize_arrow_ipc(&path).unwrap_err();
        assert!(error.to_string().contains("missing its value"), "{error}");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_preflight_rejects_oversized_footer_metadata_value() {
        let oversized = "x".repeat(128);
        let path = write_schema_only(
            canonical_schema(),
            Some(("gymnasium_rs.env_id", oversized.as_str())),
        );
        let error = summarize_arrow_ipc_with_limits(
            &path,
            DatasetLimits::default().with_max_string_bytes(64),
        )
        .unwrap_err();
        match error {
            GymnasiumError::DatasetLimitExceeded {
                resource: DatasetLimit::StringBytes,
                location,
                ..
            } => assert_eq!(location.batch_index(), None),
            other => panic!("expected a typed footer string limit error, got {other}"),
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_preflight_bounds_unknown_metadata_keys_before_rejection() {
        let oversized = "x".repeat(128);
        let path = write_schema_only(canonical_schema(), Some((oversized.as_str(), "value")));
        let error = summarize_arrow_ipc_with_limits(
            &path,
            DatasetLimits::default().with_max_string_bytes(64),
        )
        .unwrap_err();
        match error {
            GymnasiumError::DatasetLimitExceeded {
                resource: DatasetLimit::StringBytes,
                location,
                ..
            } => assert_eq!(location.batch_index(), None),
            other => panic!("expected a typed unknown-key string limit error, got {other}"),
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_preflight_rejects_missing_footer_schema_and_record_batches() {
        let mut missing_schema = empty_ipc_bytes(0);
        patch_footer_uoffset(&mut missing_schema, arrow_ipc::Footer::VT_SCHEMA as usize);
        assert_malformed_fixture(missing_schema, "footer is missing its schema");

        let mut missing_batches = empty_ipc_bytes(0);
        patch_footer_uoffset(
            &mut missing_batches,
            arrow_ipc::Footer::VT_RECORDBATCHES as usize,
        );
        assert_malformed_fixture(missing_batches, "has no record-batch blocks");
    }

    #[test]
    fn arrow_preflight_rejects_bad_block_prefix_spans_and_descriptors() {
        let mut bad_prefix = empty_ipc_bytes(1);
        let (block_offset, _, _) = block_values(&bad_prefix, 0);
        let prefix_offset = if bad_prefix[block_offset..block_offset + 4] == [0xff; 4] {
            block_offset + 4
        } else {
            block_offset
        };
        bad_prefix[prefix_offset..prefix_offset + 4].copy_from_slice(&i32::MAX.to_le_bytes());
        assert_malformed_fixture(bad_prefix, "does not match the padded metadata block");

        let mut bad_descriptor = empty_ipc_bytes(1);
        patch_buffer_i64(&mut bad_descriptor, 0, 0, 0, i64::MAX);
        assert_malformed_fixture(bad_descriptor, "buffer span");

        let mut bad_nodes = empty_ipc_bytes(1);
        patch_record_batch_vector_len(&mut bad_nodes, 0, false, 19);
        assert_malformed_fixture(bad_nodes, "field nodes");

        let mut bad_buffers = empty_ipc_bytes(1);
        patch_record_batch_vector_len(&mut bad_buffers, 0, true, 49);
        assert_malformed_fixture(bad_buffers, "buffer descriptors");

        let mut bad_body_length = empty_ipc_bytes(1);
        patch_message_i64(
            &mut bad_body_length,
            0,
            arrow_ipc::Message::VT_BODYLENGTH as usize,
            8,
        );
        assert_malformed_fixture(bad_body_length, "body length does not match");
    }

    #[test]
    fn arrow_preflight_rejects_overlapping_and_footer_crossing_blocks() {
        let mut duplicate = empty_ipc_bytes(2);
        let (first_offset, _, _) = block_values(&duplicate, 0);
        patch_block_i64(&mut duplicate, 1, 0, i64::try_from(first_offset).unwrap());
        assert_malformed_fixture(duplicate, "duplicates a previous block offset");

        let mut footer_crossing = empty_ipc_bytes(1);
        patch_block_i64(&mut footer_crossing, 0, 16, i64::MAX);
        assert_malformed_fixture(footer_crossing, "record-batch span");

        let mut eos_crossing = empty_ipc_bytes(1);
        let (_, _, body_len) = block_values(&eos_crossing, 0);
        patch_block_i64(
            &mut eos_crossing,
            0,
            16,
            i64::try_from(body_len.checked_add(8).unwrap()).unwrap(),
        );
        assert_malformed_fixture(eos_crossing, "end-of-stream marker");

        let mut missing_eos = empty_ipc_bytes(0);
        let (footer_start, _) = footer_bounds(&missing_eos);
        missing_eos[footer_start - 8..footer_start].fill(0);
        assert_malformed_fixture(missing_eos, "missing its valid end-of-stream marker");

        let mut leading_magic = empty_ipc_bytes(1);
        patch_block_i64(&mut leading_magic, 0, 0, 0);
        assert_malformed_fixture(leading_magic, "leading Arrow magic");
    }

    #[test]
    fn arrow_summary_accepts_legacy_v4_eos_after_ff_body_suffix() {
        let mut bytes = legacy_empty_ipc_bytes(1);
        let (footer_start, _) = footer_bounds(&bytes);
        let (block_offset, metadata_len, body_len) = block_values(&bytes, 0);
        let body_end = block_offset + metadata_len + body_len;
        assert_eq!(body_end, footer_start - 4);
        assert!(body_len >= 4);
        bytes[body_end - 4..body_end].fill(0xff);

        let path = temp_path("gymnasium_dataset_arrow_legacy_eos", "arrow");
        std::fs::write(&path, bytes).unwrap();
        let summary = summarize_arrow_ipc(&path).unwrap();
        assert_eq!(summary.num_batches(), 1);
        assert_eq!(summary.num_rows(), 0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_summary_rejects_row_order_lifecycle_and_payload_violations_at_ingress() {
        let schema = canonical_schema();
        let orphan_transition = vec![transition_row(0, 0, false)];
        let step_gap = vec![reset_row(0), transition_row(0, 1, false)];
        let after_terminal = vec![
            reset_row(0),
            transition_row(0, 0, true),
            transition_row(0, 1, false),
        ];
        let mut reset_with_reward = vec![reset_row(0)];
        reset_with_reward[0].reward = Some(1.0);
        let mut count_mismatch = vec![reset_row(0), transition_row(0, 0, false)];
        count_mismatch[1].observation_shape = Some("[2]".to_string());
        let mut final_without_terminal = vec![reset_row(0), transition_row(0, 0, false)];
        final_without_terminal[1].final_observation_shape = Some("[1]".to_string());
        final_without_terminal[1].final_observation_values = Some("[0.5]".to_string());
        let episode_index_gap = vec![reset_row(0), reset_row(2)];
        let mut missing_reset_payload = vec![reset_row(0)];
        missing_reset_payload[0].reset_observation_values = None;
        let mut worker_drift = vec![reset_row(0), transition_row(0, 0, false)];
        worker_drift[1].worker_index = Some(1);

        for (rows, expected) in [
            (orphan_transition, "without a preceding reset row"),
            (step_gap, "step_index 1"),
            (after_terminal, "already ended"),
            (reset_with_reward, "`reward` must be null"),
            (count_mismatch, "2 element(s)"),
            (final_without_terminal, "neither terminated nor truncated"),
            (episode_index_gap, "episode_index 2"),
            (
                missing_reset_payload,
                "`reset_observation_values` must not be null",
            ),
            (worker_drift, "worker_index"),
        ] {
            let path = write_rows(&rows, Arc::clone(&schema));
            let error = summarize_arrow_ipc(&path).unwrap_err();
            assert!(
                error.to_string().contains(expected),
                "expected `{expected}` in `{error}`"
            );
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn arrow_summary_rejects_flattened_metadata_inconsistent_with_complete_metadata() {
        let batch = TrajectoryBatch::<f32, usize, f32>::new(
            DatasetMetadata::new("consistency", "rs/test"),
            Vec::new(),
        );
        let record_batch = batch.to_arrow_record_batch().unwrap();
        let mut metadata = record_batch.schema().metadata().clone();
        metadata.insert("gymnasium_rs.env_id".to_string(), "rs/other".to_string());
        let schema = Arc::new(Schema::new_with_metadata(
            record_batch.schema().fields().clone(),
            metadata,
        ));
        let patched =
            RecordBatch::try_new(Arc::clone(&schema), record_batch.columns().to_vec()).unwrap();

        let path = temp_path("gymnasium_dataset_metadata_consistency", "arrow");
        {
            let file = File::create(&path).unwrap();
            let mut writer = FileWriter::try_new(file, schema.as_ref()).unwrap();
            writer.write(&patched).unwrap();
            writer.finish().unwrap();
        }

        let error = summarize_arrow_ipc(&path).unwrap_err();
        assert!(error.to_string().contains("gymnasium_rs.env_id"), "{error}");
        assert!(error.to_string().contains("dataset_metadata"), "{error}");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_summary_accepts_recorder_produced_autoreset_batches() {
        let mut env = counter_vector_env(1, VectorAutoResetMode::SameStep);
        let mut recorder = VectorTrajectoryRecorder::<f32, usize, f32>::new(
            2,
            RecorderOptions::new()
                .with_auto_reset_mode(AutoResetMode::SameStep)
                .with_info_filter(InfoFilter::all()),
        );
        let reset = env.reset(VectorResetOptions::new()).unwrap();
        recorder.record_reset(&env, &reset).unwrap();
        let step_actions = batched_actions(&[0, 1]);
        let step = env.step(step_actions.clone()).unwrap();
        recorder.record_step(&env, &step_actions, &step).unwrap();
        let batch = recorder.into_trajectory_batch(DatasetMetadata::new("vector", "rs/counter"));

        let path = temp_path("gymnasium_dataset_autoreset_accept", "arrow");
        batch.write_arrow_ipc(&path).unwrap();
        let summary = summarize_arrow_ipc(&path).unwrap();
        assert_eq!(summary.num_reset_rows(), 4);
        assert_eq!(summary.num_transition_rows(), 2);
        std::fs::remove_file(path).unwrap();
    }

    fn assert_arrow_limit(rows: &[ArrowRow], limits: DatasetLimits, resource: DatasetLimit) {
        let path = write_rows(rows, canonical_schema());
        let error = summarize_arrow_ipc_with_limits(&path, limits).unwrap_err();
        match error {
            GymnasiumError::DatasetLimitExceeded {
                resource: actual,
                location,
                ..
            } => {
                assert_eq!(actual, resource);
                if resource == DatasetLimit::TotalBytes
                    || (resource == DatasetLimit::JsonDepth && limits.max_json_depth() <= 1)
                    || (resource == DatasetLimit::JsonElements && limits.max_json_elements() == 0)
                {
                    assert_eq!(location.batch_index(), None);
                } else {
                    assert_eq!(location.batch_index(), Some(0), "resource {resource}");
                }
            }
            other => panic!("expected a typed {resource} limit error, got {other}"),
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_summary_enforces_each_configured_ingress_budget() {
        let rows = [reset_row(0), transition_row(0, 0, false)];
        assert_arrow_limit(
            &rows,
            DatasetLimits::default().with_max_batches(0),
            DatasetLimit::Batches,
        );
        assert_arrow_limit(
            &rows,
            DatasetLimits::default().with_max_rows(1),
            DatasetLimit::Rows,
        );
        assert_arrow_limit(
            &rows,
            DatasetLimits::default().with_max_episodes(0),
            DatasetLimit::Episodes,
        );
        assert_arrow_limit(
            &rows,
            DatasetLimits::default().with_max_transitions_per_episode(0),
            DatasetLimit::TransitionsPerEpisode,
        );
        assert_arrow_limit(
            &rows,
            DatasetLimits::default().with_max_tensor_elements(0),
            DatasetLimit::TensorElements,
        );
        let mut long_string = vec![reset_row(0)];
        long_string[0].reset_info =
            Some(format!(r#"{{"values":{{"text":"{}"}}}}"#, "a".repeat(80)));
        assert_arrow_limit(
            &long_string,
            DatasetLimits::default().with_max_string_bytes(64),
            DatasetLimit::StringBytes,
        );
        assert_arrow_limit(
            &rows,
            DatasetLimits::default().with_max_json_depth(1),
            DatasetLimit::JsonDepth,
        );
        assert_arrow_limit(
            &rows,
            DatasetLimits::default().with_max_json_elements(0),
            DatasetLimit::JsonElements,
        );
        assert_arrow_limit(
            &rows,
            DatasetLimits::default().with_max_record_bytes(1),
            DatasetLimit::RecordBytes,
        );
        assert_arrow_limit(
            &rows,
            DatasetLimits::default().with_max_total_bytes(0),
            DatasetLimit::TotalBytes,
        );
    }

    #[test]
    fn arrow_summary_charges_one_aggregate_json_budget_per_row() {
        let mut row = reset_row(0);
        row.reset_info = Some(
            r#"{"values":{"a":{"U64":1},"b":{"U64":2},"c":{"U64":3},"d":{"U64":4}}}"#.to_string(),
        );

        let exact_path = write_rows(&[row.clone()], canonical_schema());
        summarize_arrow_ipc_with_limits(
            &exact_path,
            DatasetLimits::default().with_max_json_elements(11),
        )
        .unwrap();
        std::fs::remove_file(exact_path).unwrap();

        let over_path = write_rows(&[row], canonical_schema());
        let error = summarize_arrow_ipc_with_limits(
            &over_path,
            DatasetLimits::default().with_max_json_elements(10),
        )
        .unwrap_err();
        match error {
            GymnasiumError::DatasetLimitExceeded {
                resource: DatasetLimit::JsonElements,
                location,
                ..
            } => {
                assert_eq!(location.batch_index(), Some(0));
                assert_eq!(location.row_index(), Some(0));
            }
            other => panic!("expected aggregate JSON element limit error, got {other}"),
        }
        std::fs::remove_file(over_path).unwrap();

        let mut transition = transition_row(0, 0, true);
        transition.final_observation_shape = Some("[1]".to_string());
        transition.final_observation_values = Some("[0.5]".to_string());
        transition.info = Some(r#"{"values":{"x":{"U64":1}}}"#.to_string());
        let exact_path = write_rows(&[reset_row(0), transition.clone()], canonical_schema());
        summarize_arrow_ipc_with_limits(
            &exact_path,
            DatasetLimits::default().with_max_json_elements(9),
        )
        .unwrap();
        std::fs::remove_file(exact_path).unwrap();

        let over_path = write_rows(&[reset_row(0), transition], canonical_schema());
        let error = summarize_arrow_ipc_with_limits(
            &over_path,
            DatasetLimits::default().with_max_json_elements(8),
        )
        .unwrap_err();
        match error {
            GymnasiumError::DatasetLimitExceeded {
                resource: DatasetLimit::JsonElements,
                location,
                ..
            } => {
                assert_eq!(location.batch_index(), Some(0));
                assert_eq!(location.row_index(), Some(1));
            }
            other => panic!("expected transition aggregate JSON limit error, got {other}"),
        }
        std::fs::remove_file(over_path).unwrap();
    }

    #[test]
    fn arrow_summary_charges_raw_utf8_record_bytes_at_boundary_across_columns() {
        let mut transition = transition_row(0, 0, true);
        transition.final_observation_shape = Some("[1]".to_string());
        transition.final_observation_values = Some(r#"["é"]"#.to_string());
        transition.info = Some(r#"{"values":{"text":{"String":"é"}}}"#.to_string());
        let rows = [reset_row(0), transition];

        // The transition row's non-null UTF-8 strings total 72 raw bytes:
        // fixed row/column text (28), final observation (9), and info (35).
        let exact_path = write_rows(&rows, canonical_schema());
        summarize_arrow_ipc_with_limits(
            &exact_path,
            DatasetLimits::default().with_max_record_bytes(72),
        )
        .unwrap();
        std::fs::remove_file(exact_path).unwrap();

        let over_path = write_rows(&rows, canonical_schema());
        let error = summarize_arrow_ipc_with_limits(
            &over_path,
            DatasetLimits::default().with_max_record_bytes(71),
        )
        .unwrap_err();
        match error {
            GymnasiumError::DatasetLimitExceeded {
                resource: DatasetLimit::RecordBytes,
                limit,
                observed,
                location,
            } => {
                assert_eq!(limit, 71);
                assert_eq!(observed, 72);
                assert_eq!(location.batch_index(), Some(0));
                assert_eq!(location.row_index(), Some(1));
            }
            other => panic!("expected raw UTF-8 record-byte limit error, got {other}"),
        }
        std::fs::remove_file(over_path).unwrap();
    }

    #[test]
    fn arrow_summary_accepts_multiple_empty_batches_and_checks_indices() {
        let batch = TrajectoryBatch::<f32, usize, f32>::new(
            DatasetMetadata::new("multiple", "rs/test"),
            Vec::new(),
        );
        let path = temp_path("gymnasium_dataset_arrow_multiple", "arrow");
        let mut writer = ArrowIpcTrajectoryWriter::create(&path, &batch).unwrap();
        writer.write_batch(&batch).unwrap();
        writer.write_batch(&batch).unwrap();
        writer.finish().unwrap();

        let summary = summarize_arrow_ipc_with_limits(
            &path,
            DatasetLimits::default()
                .with_max_batches(2)
                .with_max_rows(0),
        )
        .unwrap();
        assert_eq!(summary.num_batches(), 2);
        assert_eq!(summary.num_rows(), 0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_summary_accepts_multiple_nonempty_batches_with_split_lifecycle() {
        let schema = canonical_schema();
        let first = make_record_batch(
            &[reset_row(0), transition_row(0, 0, true)],
            Arc::clone(&schema),
        );
        let second = make_record_batch(
            &[reset_row(0), transition_row(0, 0, true)],
            Arc::clone(&schema),
        );
        let path = temp_path("gymnasium_dataset_arrow_multiple_nonempty", "arrow");
        {
            let file = File::create(&path).unwrap();
            let mut writer = FileWriter::try_new(file, schema.as_ref()).unwrap();
            writer.write(&first).unwrap();
            writer.write(&second).unwrap();
            writer.finish().unwrap();
        }

        let summary = summarize_arrow_ipc(&path).unwrap();
        assert_eq!(summary.num_batches(), 2);
        assert_eq!(summary.num_rows(), 4);
        assert_eq!(summary.num_reset_rows(), 2);
        assert_eq!(summary.num_transition_rows(), 2);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_summary_rejects_episode_continuation_across_batches() {
        let schema = canonical_schema();
        let first = make_record_batch(
            &[reset_row(0), transition_row(0, 0, false)],
            Arc::clone(&schema),
        );
        let second = make_record_batch(&[transition_row(0, 1, true)], Arc::clone(&schema));
        let path = temp_path("gymnasium_dataset_arrow_cross_batch_episode", "arrow");
        {
            let file = File::create(&path).unwrap();
            let mut writer = FileWriter::try_new(file, schema.as_ref()).unwrap();
            writer.write(&first).unwrap();
            writer.write(&second).unwrap();
            writer.finish().unwrap();
        }

        let error = summarize_arrow_ipc(&path).unwrap_err();
        assert!(
            error.to_string().contains("without a preceding reset row"),
            "{error}"
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_summary_decodes_escaped_json_strings_before_string_budgeting() {
        let mut rows = vec![reset_row(0)];
        rows[0].reset_info = Some(r#"{"values":{"text":{"String":"\u00e9"}}}"#.to_string());
        let path = write_rows(&rows, canonical_schema());
        let limits = DatasetLimits::default().with_max_string_bytes(64);
        let summary = summarize_arrow_ipc_with_limits(&path, limits).unwrap();
        assert_eq!(summary.num_rows(), 1);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn arrow_summary_bounds_ascii_and_multibyte_json_strings_before_scanning_suffixes() {
        let limits = DatasetLimits::default().with_max_string_bytes(64);

        let mut near_limit = vec![reset_row(0)];
        near_limit[0].reset_info = Some(format!(
            r#"{{"values":{{"text":{{"String":"{}"}}}}}}"#,
            "é".repeat(32)
        ));
        let path = write_rows(&near_limit, canonical_schema());
        summarize_arrow_ipc_with_limits(&path, limits).unwrap();
        std::fs::remove_file(path).unwrap();

        for text in ["a".repeat(64 * 1024), "é".repeat(32 * 1024)] {
            let mut rows = vec![reset_row(0)];
            rows[0].reset_info = Some(format!(r#"{{"values":{{"text":{{"String":"{text}"}}}}}}"#));
            let path = write_rows(&rows, canonical_schema());
            let error = summarize_arrow_ipc_with_limits(&path, limits).unwrap_err();
            match error {
                GymnasiumError::DatasetLimitExceeded {
                    resource: DatasetLimit::StringBytes,
                    location,
                    ..
                } => assert_eq!(location.batch_index(), Some(0)),
                other => panic!("expected a typed string limit error, got {other}"),
            }
            std::fs::remove_file(path).unwrap();
        }
    }

    /// Writes one golden payload into the reset-info column, the tensor-values
    /// column, and the complete dataset-metadata schema entry, and records each
    /// verdict, so the Arrow JSON scanner's error variants, messages, positions,
    /// and admission order stay pinned across refactors.
    #[test]
    fn arrow_json_scanner_matches_its_golden_error_matrix() {
        use std::fmt::Write as _;

        let canonical = canonical_schema();
        let mut actual = String::new();
        for (label, payload, limits) in json_scan_golden_cases() {
            let summarize = |path: PathBuf| {
                let verdict = match summarize_arrow_ipc_with_limits(&path, limits) {
                    Ok(summary) => format!("Ok(rows={})", summary.num_rows()),
                    Err(error) => format!("Err({error:?})"),
                };
                std::fs::remove_file(path).unwrap();
                verdict
            };

            let mut info_row = reset_row(0);
            info_row.reset_info = Some(payload.clone());
            let info = summarize(write_rows(&[info_row], Arc::clone(&canonical)));

            let mut tensor_row = reset_row(0);
            tensor_row.reset_observation_shape = Some("[3,1,1,1,1,1]".to_string());
            tensor_row.reset_observation_values = Some(payload.clone());
            let tensor = summarize(write_rows(&[tensor_row], Arc::clone(&canonical)));

            let mut metadata = canonical.metadata().clone();
            metadata.insert("gymnasium_rs.dataset_metadata".to_string(), payload);
            let schema = Arc::new(Schema::new_with_metadata(
                canonical.fields().clone(),
                metadata,
            ));
            let dataset_metadata = summarize(write_schema_only(schema, None));

            write!(
                actual,
                "{label}\n  info: {info}\n  tensor: {tensor}\n  metadata: {dataset_metadata}\n"
            )
            .unwrap();
        }
        assert_dataset_fixture(
            &actual,
            "json_scan_golden_arrow.txt",
            include_str!("fixtures/json_scan_golden_arrow.txt"),
        );
    }
}

/// Path selection names leaves: a value that only lies above a selected path is not kept whole,
/// and a map reached only on the way to a missing leaf is dropped.
#[test]
fn info_key_paths_keep_only_the_selected_leaves() {
    let mut info = Info::new();
    info.insert("episode", InfoValue::U64(42));
    info.insert(
        "history",
        InfoValue::List(vec![
            InfoValue::F64(1.0),
            InfoValue::String("secret".to_string()),
        ]),
    );
    info.insert(
        "stats",
        InfoValue::Map(BTreeMap::from([("other".to_string(), InfoValue::U64(1))])),
    );
    let filtered =
        InfoFilter::key_paths(["episode.length", "history.last", "stats.missing"]).filter(&info);
    assert!(filtered.is_empty(), "{filtered:?}");

    let filtered = InfoFilter::key_paths(["stats"]).filter(&info);
    assert!(
        filtered.is_empty(),
        "a listed map is not a subtree: {filtered:?}"
    );

    let filtered = InfoFilter::key_paths(["episode", "stats.other"]).filter(&info);
    assert_eq!(filtered.get("episode"), Some(&InfoValue::U64(42)));
    assert!(filtered.get("history").is_none());
    assert_eq!(
        filtered.get("stats"),
        Some(&InfoValue::Map(BTreeMap::from([(
            "other".to_string(),
            InfoValue::U64(1)
        )])))
    );
}

/// A filter without a key selector keeps every value, and every map whether empty or not, both
/// with no selector at all and when it only lists the value kinds.
#[test]
fn an_unselective_info_filter_keeps_every_value_including_empty_maps() {
    let empty = InfoValue::Map(BTreeMap::new());
    let mut info = Info::new();
    info.insert("null", InfoValue::Null);
    info.insert("flag", true);
    info.insert("count", 3_u64);
    info.insert("offset", -2_i64);
    info.insert("score", 2.5_f64);
    info.insert("label", "kept");
    info.insert("empty", empty.clone());
    info.insert(
        "nested",
        InfoValue::Map(
            [
                ("empty".to_string(), empty),
                (
                    "history".to_string(),
                    InfoValue::List(vec![InfoValue::U64(1), InfoValue::Map(BTreeMap::new())]),
                ),
            ]
            .into_iter()
            .collect(),
        ),
    );

    assert_eq!(InfoFilter::all().filter(&info), info);
    let every_kind = InfoFilter::all().with_value_kinds([
        InfoValueKind::Null,
        InfoValueKind::Bool,
        InfoValueKind::I64,
        InfoValueKind::U64,
        InfoValueKind::F64,
        InfoValueKind::String,
        InfoValueKind::List,
        InfoValueKind::Map,
    ]);
    assert_eq!(every_kind.filter(&info), info);
}

/// Next-step and same-step vector recordings over the counter env, with fixed metadata, so their
/// serialized bytes are reproducible.
fn pinned_vector_batches() -> [TrajectoryBatch<f32, usize, f32>; 2] {
    let metadata: DatasetMetadata = serde_json::from_value(serde_json::json!({
        "name": "pinned",
        "env_id": "rs/counter",
        "gymnasium_rs_version": "0.0.0",
        "package_version": null,
        "created_unix_seconds": 0,
        "schema_version": DATASET_SCHEMA_VERSION,
        "tags": {"source": "test"},
    }))
    .unwrap();

    let mut next_step_env = counter_vector_env(2, VectorAutoResetMode::NextStep);
    let mut next_step = VectorTrajectoryRecorder::<f32, usize, f32>::new(
        2,
        RecorderOptions::new()
            .with_auto_reset_mode(AutoResetMode::NextStep)
            .with_info_filter(InfoFilter::all()),
    );
    let reset = next_step_env.reset(VectorResetOptions::new()).unwrap();
    next_step.record_reset(&next_step_env, &reset).unwrap();
    for _ in 0..4 {
        let actions = batched_actions(&[0, 1]);
        let step = next_step_env.step(actions.clone()).unwrap();
        next_step
            .record_step(&next_step_env, &actions, &step)
            .unwrap();
    }

    let mut same_step_env = counter_vector_env(1, VectorAutoResetMode::SameStep);
    let mut same_step = VectorTrajectoryRecorder::<f32, usize, f32>::new(
        2,
        RecorderOptions::new()
            .with_auto_reset_mode(AutoResetMode::SameStep)
            .with_store_final_observation(true)
            .with_info_filter(InfoFilter::key_paths(["state"])),
    );
    let reset = same_step_env.reset(VectorResetOptions::new()).unwrap();
    same_step.record_reset(&same_step_env, &reset).unwrap();
    for _ in 0..2 {
        let actions = batched_actions(&[1, 0]);
        let step = same_step_env.step(actions.clone()).unwrap();
        same_step
            .record_step(&same_step_env, &actions, &step)
            .unwrap();
    }

    [
        next_step.into_trajectory_batch(metadata.clone()),
        same_step.into_trajectory_batch(metadata),
    ]
}

/// Vector recordings keep their exact JSONL bytes: the recorder's per-worker tensor and info
/// staging and the writer's single serialization pass are pinned against a golden file.
#[test]
fn recorded_vector_batches_write_their_pinned_jsonl_bytes() {
    let mut bytes = Vec::new();
    {
        let mut writer = JsonlTrajectoryWriter::new(&mut bytes);
        for batch in &pinned_vector_batches() {
            writer.write_batch(batch).unwrap();
        }
        writer.finish().unwrap();
    }
    assert_dataset_fixture(
        &String::from_utf8(bytes).unwrap(),
        "pinned_vector_batches.jsonl",
        include_str!("fixtures/pinned_vector_batches.jsonl"),
    );
}

/// A batch loaded through plain `serde` is held to the same schema version as the readers.
#[test]
fn deserializing_a_batch_refuses_an_unsupported_schema_version() {
    let batch: TrajectoryBatch<f32, usize, f32> =
        TrajectoryBatch::new(DatasetMetadata::new("valid", "rs/test"), Vec::new());
    let mut value = serde_json::to_value(&batch).unwrap();
    let round_trip: TrajectoryBatch<f32, usize, f32> =
        serde_json::from_value(value.clone()).unwrap();
    assert_eq!(round_trip, batch);
    value["metadata"]["schema_version"] = serde_json::json!(DATASET_SCHEMA_VERSION + 1);
    let error = serde_json::from_value::<TrajectoryBatch<f32, usize, f32>>(value).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Unsupported dataset schema version"),
        "{error}"
    );
}

/// Malformed and over-budget JSON payloads shared by the JSONL and Arrow golden
/// scanner matrices. Each case names the budget it runs under; string budgets
/// stay above the Arrow schema's own metadata keys so the payload, not the
/// header, is what an Arrow summary refuses.
fn json_scan_golden_cases() -> Vec<(String, String, DatasetLimits)> {
    let default = DatasetLimits::default();
    let strings = default.with_max_string_bytes(40);
    let depth = default.with_max_json_depth(2);
    let elements = default.with_max_json_elements(8);
    let tensor = default.with_max_tensor_elements(2);
    let tensor_and_elements = tensor.with_max_json_elements(8);
    let transitions = default.with_max_transitions_per_episode(1);
    let episode_tensor = |max_json_elements| {
        default
            .with_max_tensor_elements(2)
            .with_max_json_elements(max_json_elements)
    };

    let mut cases: Vec<(&str, String, DatasetLimits)> = Vec::new();
    for payload in [
        "",
        "   ",
        "{\"a\":1}x",
        "{\"a\":1,}",
        "[1,]",
        "{\"a\" 1}",
        "{1:2}",
        "[1 2]",
        "@",
        "{",
        "[",
        "{\"a\":",
        "{\"a\"",
        "[1,",
        "{\"a\":1,\"b\"}",
        "{,}",
        "[,1]",
        "-",
        "-a",
        "01",
        "[01]",
        "1.",
        "1.e5",
        "1e",
        "1e+",
        "-0",
        "0.5e-3",
        "[-01]",
        "{\"a\":01}",
        "-01",
        "1.5x",
        "tru",
        "nul",
        "fals",
        "trux",
        "[nulL]",
        "\"\\",
        "\"\\x\"",
        "\"\\u12\"",
        "\"\\u12",
        "\"\\u12g4\"",
        "\"\\ud800\"",
        "\"\\ud800\\u0041\"",
        "\"\\udc00\"",
        "\"\\ud800x\"",
        "\"\\ud83d\\ude00\"",
        "\"\\u00e9\"",
        "\"\\uD800\\uDBFF\"",
        "\"\\u",
        "\"\\ud800\\",
        "\"\\ud800\\u12",
        "\"abc",
        "\"a\u{1}b\"",
        "\"\u{e9}\"",
        "{\"k\u{7f}\":1}",
    ] {
        cases.push(("default", payload.to_string(), default));
    }
    for payload in [
        format!("\"{}\"", "a".repeat(45)),
        format!("\"{}\"", "\u{e9}".repeat(25)),
        format!("\"{}\u{1}\"", "a".repeat(45)),
        format!("\"{}", "a".repeat(45)),
        format!("\"{}\\\"{}\"", "a".repeat(38), "b".repeat(10)),
        format!("\"{}\\u00e9\"", "a".repeat(39)),
        format!("\"{}\\ud83d\\ude00\"", "a".repeat(38)),
        format!("\"{}\\x\"", "a".repeat(45)),
        format!("{{\"{}\":1}}", "k".repeat(45)),
    ] {
        cases.push(("strings=40", payload, strings));
    }
    for payload in ["[[[1]]]", "{\"a\":{\"b\":{}}}", "[{\"a\":[]}]"] {
        cases.push(("depth=2", payload.to_string(), depth));
    }
    for payload in [
        "[1,2,3,4,5,6,7,8,9]",
        "{\"a\":1,\"b\":2,\"c\":3,\"d\":4,\"e\":5,\"f\":6,\"g\":7}",
        "[[1,2],[3,4],[5,6]]",
    ] {
        cases.push(("elements=8", payload.to_string(), elements));
    }
    for payload in ["[1,2,3]", "[[1],[2],[3]]"] {
        cases.push(("tensor=2", payload.to_string(), tensor));
        cases.push((
            "tensor=2,elements=8",
            payload.to_string(),
            tensor_and_elements,
        ));
    }
    let episode_tensor_record = "{\"type\":\"episode\",\"payload\":{\"reset\":{\"observation\":{\"shape\":[3],\"values\":[1,2,3]}}}}";
    cases.push((
        "tensor=2,elements=9",
        episode_tensor_record.to_string(),
        episode_tensor(9),
    ));
    cases.push((
        "tensor=2,elements=10",
        episode_tensor_record.to_string(),
        episode_tensor(10),
    ));
    for payload in [
        "{\"type\":\"episode\",\"payload\":{\"transitions\":[0,1]}}",
        "{\"t\\u0079pe\":\"episode\",\"payload\":{\"transitions\":[0,1]}}",
    ] {
        cases.push(("transitions=1", payload.to_string(), transitions));
    }
    for payload in [
        "{\"type\":\"episode\",\"payload\":[1]}",
        "{\"type\":\"episode\",\"payload\":{\"reset\":[1]}}",
        "{\"type\":\"metadata\",\"payload\":[1]}",
    ] {
        cases.push(("default", payload.to_string(), default));
    }

    cases
        .into_iter()
        .enumerate()
        .map(|(index, (budget, payload, limits))| {
            (format!("#{index} [{budget}] {payload:?}"), payload, limits)
        })
        .collect()
}

/// Records each golden payload's verdict as a single record and as line two
/// of a stream, so the JSONL preflight scanner's error variants, messages,
/// positions, and admission order stay pinned across refactors.
#[test]
fn jsonl_json_scanner_matches_its_golden_error_matrix() {
    use gymnasium_core::dataset::JsonlTrajectoryRecord;
    use std::fmt::Write as _;
    use std::io::Cursor;

    let mut actual = String::new();
    for (label, payload, limits) in json_scan_golden_cases() {
        let record = match JsonlTrajectoryRecord::<i64, i64, f64>::parse_line_with_limits(
            &payload, limits,
        ) {
            Ok(JsonlTrajectoryRecord::Metadata(_)) => "Ok(metadata)".to_string(),
            Ok(JsonlTrajectoryRecord::Episode(_)) => "Ok(episode)".to_string(),
            Err(error) => format!("Err({error:?})"),
        };
        let mut reader =
            JsonlTrajectoryReader::new_with_limits(Cursor::new(format!("\n{payload}\n")), limits);
        let stream = match reader.next_record::<i64, i64, f64>() {
            Ok(Some((location, _))) => format!("Ok(line {})", location.line_number()),
            Ok(None) => "Ok(end)".to_string(),
            Err(error) => format!("Err({error:?})"),
        };
        write!(actual, "{label}\n  record: {record}\n  stream: {stream}\n").unwrap();
    }
    assert_dataset_fixture(
        &actual,
        "json_scan_golden_jsonl.txt",
        include_str!("fixtures/json_scan_golden_jsonl.txt"),
    );
}

/// Minimal SHA-256 so serialized-byte regressions can be pinned by digest
/// without a dev-dependency.
fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = bytes.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&((bytes.len() as u64) * 8).to_be_bytes());
    for block in message.chunks(64) {
        let mut schedule = [0_u32; 64];
        for (word, chunk) in schedule.iter_mut().zip(block.chunks(4)) {
            *word = u32::from_be_bytes(chunk.try_into().unwrap());
        }
        for index in 16..64 {
            let s0 = schedule[index - 15].rotate_right(7)
                ^ schedule[index - 15].rotate_right(18)
                ^ (schedule[index - 15] >> 3);
            let s1 = schedule[index - 2].rotate_right(17)
                ^ schedule[index - 2].rotate_right(19)
                ^ (schedule[index - 2] >> 10);
            schedule[index] = schedule[index - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[index - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(choice)
                .wrapping_add(K[index])
                .wrapping_add(schedule[index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (word, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *word = word.wrapping_add(value);
        }
    }
    state.iter().fold(String::new(), |mut hex, word| {
        write!(hex, "{word:08x}").unwrap();
        hex
    })
}

/// The pinned vector recordings keep their exact JSONL and Arrow IPC bytes,
/// both from in-memory writers and from the paired file publication path.
#[test]
fn pinned_vector_batches_keep_their_serialized_digests() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let batches = pinned_vector_batches();

    let mut jsonl = Vec::new();
    {
        let mut writer = JsonlTrajectoryWriter::new(&mut jsonl);
        for batch in &batches {
            writer.write_batch(batch).unwrap();
        }
        writer.finish().unwrap();
    }
    let bless = std::env::var_os("GYMNASIUM_BLESS_DATASET_FIXTURES").is_some();
    if bless {
        eprintln!("PINNED_JSONL_SHA256={}", sha256_hex(&jsonl));
    } else {
        assert_eq!(sha256_hex(&jsonl), PINNED_JSONL_SHA256);
    }

    #[cfg(feature = "arrow")]
    {
        let mut arrow = Vec::new();
        {
            let mut writer = ArrowIpcTrajectoryWriter::new(&mut arrow, &batches[0]).unwrap();
            for batch in &batches {
                TrajectoryWriter::write_batch(&mut writer, batch).unwrap();
            }
            writer.finish().unwrap();
        }
        if bless {
            eprintln!("PINNED_ARROW_SHA256={}", sha256_hex(&arrow));
        } else {
            assert_eq!(sha256_hex(&arrow), PINNED_ARROW_SHA256);
        }

        for (index, batch) in batches.iter().enumerate() {
            let jsonl_path = temp_path("gymnasium_dataset_pinned_digest", "jsonl");
            let arrow_path = temp_path("gymnasium_dataset_pinned_digest", "arrow");
            let published = batch
                .write_jsonl_and_arrow(Some(&jsonl_path), Some(&arrow_path))
                .unwrap();
            assert_eq!(published, vec![jsonl_path.clone(), arrow_path.clone()]);
            if bless {
                eprintln!(
                    "PINNED_PUBLISHED_SHA256[{index}]={} {}",
                    sha256_hex(&std::fs::read(&jsonl_path).unwrap()),
                    sha256_hex(&std::fs::read(&arrow_path).unwrap())
                );
            } else {
                assert_eq!(
                    sha256_hex(&std::fs::read(&jsonl_path).unwrap()),
                    PINNED_PUBLISHED_SHA256[index].0,
                    "batch {index} JSONL"
                );
                assert_eq!(
                    sha256_hex(&std::fs::read(&arrow_path).unwrap()),
                    PINNED_PUBLISHED_SHA256[index].1,
                    "batch {index} Arrow"
                );
            }
            std::fs::remove_file(jsonl_path).unwrap();
            std::fs::remove_file(arrow_path).unwrap();
        }
    }
}

/// Digests captured from the serializers before the dataset module split; any
/// change here is a wire-format change, not a refactor.
const PINNED_JSONL_SHA256: &str =
    "108603694c4078324539d2b69fba21d219a049c3fef1b243b02fef23ff063083";
#[cfg(feature = "arrow")]
const PINNED_ARROW_SHA256: &str =
    "81fa7d36d8bd7b76aacfbe986d3efd89d9dcf8ed578c1d4a4e79f81f0ebcb3f4";
#[cfg(feature = "arrow")]
const PINNED_PUBLISHED_SHA256: [(&str, &str); 2] = [
    (
        "0663b93ed61189f03a4a55789d0899dc6b87678d9016e44f166acc0a50d97456",
        "a1d8785e326ed5d5d9dfb5d1ccfcf51c952cc23369dc2caa1369fd82b562b8cb",
    ),
    (
        "50beced3ab20edde69e11c0738685525ce1b7adf429250658b56a4792b5cec52",
        "88d306cd25f76cd679897ff650b91aa8914bef74429f0b4e1fe838934ac1d80f",
    ),
];

#[test]
#[cfg(feature = "arrow")]
fn arrow_roundtrips_options_and_refuses_a_different_combination() {
    let options = BTreeMap::from([("map".into(), "frozen_lake".into())]);
    let metadata = DatasetMetadata::new("identity", "rs/toy_text/grid_world").with_identity(
        gymnasium_core::EnvIdentity::new("rs/toy_text/grid_world", options.clone()),
    );
    let first = TrajectoryBatch::<f32, usize, f32>::new(metadata.clone(), Vec::new());
    let other = TrajectoryBatch::<f32, usize, f32>::new(
        metadata.with_identity(gymnasium_core::EnvIdentity::new(
            "rs/toy_text/grid_world",
            BTreeMap::from([("map".into(), "cliff_walking".into())]),
        )),
        Vec::new(),
    );
    let mut bytes = Vec::new();
    {
        let mut writer = ArrowIpcTrajectoryWriter::new(&mut bytes, &first).unwrap();
        writer.write_batch(&first).unwrap();
        assert!(
            writer
                .write_batch(&other)
                .unwrap_err()
                .to_string()
                .contains("metadata does not match")
        );
        writer.finish().unwrap();
    }
    let reader = arrow_ipc::reader::FileReader::try_new(std::io::Cursor::new(bytes), None).unwrap();
    let schema = reader.schema();
    assert_eq!(
        schema.metadata()["gymnasium_rs.env_id"],
        "rs/toy_text/grid_world"
    );
    let decoded: DatasetMetadata =
        serde_json::from_str(&schema.metadata()["gymnasium_rs.dataset_metadata"]).unwrap();
    assert_eq!(decoded.identity(), first.metadata().identity());
    assert_eq!(decoded.options(), &options);
}
