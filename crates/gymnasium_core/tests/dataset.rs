#![cfg(all(feature = "dataset", feature = "ndarray"))]

#[cfg(feature = "arrow")]
use gymnasium_core::dataset::ArrowIpcTrajectoryWriter;
use gymnasium_core::dataset::{TrajectoryBatch, TrajectoryWriter};
#[cfg(feature = "arrow")]
use gymnasium_core::summarize_arrow_ipc;
#[cfg(feature = "arrow")]
use gymnasium_core::DATASET_SCHEMA_VERSION;
use gymnasium_core::{
    space::{BoxSpace, DiscreteSpace},
    AutoResetMode, DatasetMetadata, Env, EnvConfig, Episode, GymnasiumError, GymnasiumResult, Info,
    InfoFilter, InfoValue, InfoValueKind, JsonlTrajectoryReader, JsonlTrajectoryWriter,
    RecorderOptions, RenderOutput, ScalarTrajectoryRecorder, StepRecordRef, StepReturn,
    SyncVectorEnv, TensorRecord, Transition, VectorAutoResetMode, VectorEnv, VectorResetOptions,
    VectorTrajectoryRecorder,
};
use ndarray::{arr1, Array, IxDyn};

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
    Array::from_shape_vec(IxDyn(&[values.len(), 1]), values.to_vec()).unwrap()
}

#[cfg(feature = "arrow")]
fn temp_path(prefix: &str, extension: &str) -> std::path::PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "{prefix}-{}-{nanos}.{extension}",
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
        InfoValue::Map(
            [("length".to_string(), InfoValue::U64(3))]
                .into_iter()
                .collect(),
        ),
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
        .unwrap();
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
    assert_eq!(
        batch
            .episodes()
            .iter()
            .map(gymnasium_core::Episode::len)
            .sum::<usize>(),
        2
    );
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
    assert!(output
        .lines()
        .next()
        .unwrap()
        .contains("\"type\":\"metadata\""));
    assert!(output
        .lines()
        .nth(1)
        .unwrap()
        .contains("\"type\":\"episode\""));
}

#[test]
#[cfg(feature = "arrow")]
fn arrow_writer_emits_experimental_schema_metadata_and_rows() {
    use arrow_array::{Array, Float64Array, StringArray, UInt64Array};
    use arrow_ipc::reader::FileReader;
    use std::{fs::File, io::Cursor};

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
        .map(|column| arrow_array::Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(row_type.value(0), "reset");
    assert_eq!(row_type.value(1), "transition");
    let step_index = record_batch
        .column_by_name("step_index")
        .map(|column| arrow_array::Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert!(step_index.is_null(0));
    assert_eq!(step_index.value(1), 0);
    let reward = record_batch
        .column_by_name("reward")
        .map(|column| arrow_array::Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert!(reward.is_null(0));
    assert_eq!(reward.value(1), 1.0);
    let reset_info = record_batch
        .column_by_name("reset_info")
        .map(|column| arrow_array::Array::as_any(column.as_ref()))
        .unwrap()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert!(reset_info.value(0).contains("\"length\":{\"U64\":3}"));
    let transition_info = record_batch
        .column_by_name("info")
        .map(|column| arrow_array::Array::as_any(column.as_ref()))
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
    assert!(summary
        .columns()
        .iter()
        .any(|column| column.name() == "final_observation_values" && column.nullable()));

    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(feature = "arrow")]
fn arrow_ipc_summary_rejects_files_without_gymnasium_schema_marker() {
    use arrow_array::{ArrayRef, RecordBatch, StringArray};
    use arrow_ipc::writer::FileWriter;
    use arrow_schema::{DataType, Field, Schema};
    use std::{fs::File, sync::Arc};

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
    use std::{fs::File, sync::Arc};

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
/// typed Arrow list/struct column — which is this roadmap's intentional limit.
#[test]
#[cfg(feature = "arrow")]
fn arrow_schema_pins_exact_column_names_types_nullability_and_metadata_keys() {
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
    use arrow_array::{Array, StringArray};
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
    use std::{fs::File, sync::Arc};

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
    assert!(empty.values().is_empty());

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
    use arrow_schema::Schema;
    use std::{fs::File, path::PathBuf, sync::Arc};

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

    fn write_rows(rows: &[ArrowRow], schema: Arc<Schema>) -> PathBuf {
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
        let batch = RecordBatch::try_new(Arc::clone(&schema), arrays).unwrap();

        let path = temp_path("gymnasium_dataset_arrow_ingress", "arrow");
        {
            let file = File::create(&path).unwrap();
            let mut writer = FileWriter::try_new(file, schema.as_ref()).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
        }
        path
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
}
