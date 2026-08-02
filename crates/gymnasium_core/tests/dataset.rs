#![cfg(all(feature = "dataset", feature = "ndarray"))]

#[cfg(feature = "arrow")]
use gymnasium_core::dataset::ArrowIpcTrajectoryWriter;
use gymnasium_core::dataset::{TrajectoryBatch, TrajectoryWriter};
#[cfg(feature = "arrow")]
use gymnasium_core::summarize_arrow_ipc;
use gymnasium_core::{
    space::{BoxSpace, DiscreteSpace},
    AutoResetMode, DatasetMetadata, Env, EnvConfig, Episode, GymnasiumError, GymnasiumResult, Info,
    InfoFilter, InfoValue, InfoValueKind, JsonlTrajectoryWriter, RecorderOptions, RenderOutput,
    ScalarTrajectoryRecorder, StepRecordRef, StepReturn, SyncVectorEnv, TensorRecord,
    VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorTrajectoryRecorder,
    DATASET_SCHEMA_VERSION,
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
