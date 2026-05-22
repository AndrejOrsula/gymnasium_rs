#![cfg(all(feature = "dataset", feature = "ndarray"))]

use gymnasium_core::{
    space::{BoxSpace, DiscreteSpace},
    AutoResetMode, DatasetMetadata, Env, EnvConfig, GymnasiumError, GymnasiumResult, Info,
    InfoFilter, InfoValue, InfoValueKind, JsonlTrajectoryWriter, RecorderOptions, RenderOutput,
    ScalarTrajectoryRecorder, StepRecordRef, StepReturn, SyncVectorEnv, TensorRecord,
    VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorTrajectoryRecorder,
};
use ndarray::{arr1, Array, IxDyn};

type F32Tensor = Array<f32, IxDyn>;
type UsizeTensor = Array<usize, IxDyn>;

struct TestEnv;
struct TestConfig;

impl EnvConfig for TestConfig {}

impl Env for TestEnv {
    type DType = f32;
    type TensorLike = F32Tensor;
    type ActionDType = usize;
    type ActionTensorLike = UsizeTensor;
    type Config = TestConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        unimplemented!("recorder tests do not step the test env")
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        unimplemented!("recorder tests do not step the test env")
    }

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self)
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        unimplemented!("recorder tests do not step the test env")
    }

    fn reset(&mut self) -> GymnasiumResult<gymnasium_core::ResetReturn<Self>>
    where
        Self: Sized,
    {
        unimplemented!("recorder tests do not reset the test env")
    }

    fn render(&mut self) -> GymnasiumResult<Box<dyn RenderOutput>> {
        Ok(Box::new(()))
    }
}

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

    fn render(&mut self) -> GymnasiumResult<Box<dyn RenderOutput>> {
        Ok(Box::new(()))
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
    let mut recorder = ScalarTrajectoryRecorder::<TestEnv>::new(options);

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
    recorder.record_reset(&reset).unwrap();

    let step_actions = batched_actions(&[0, 1]);
    let step = env.step(step_actions.clone()).unwrap();
    assert_eq!(step.auto_reset_mask, vec![true, true]);
    recorder.record_step(&step_actions, &step).unwrap();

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
    recorder.record_reset(&reset).unwrap();

    let done_actions = batched_actions(&[0, 1]);
    let done_step = env.step(done_actions.clone()).unwrap();
    assert_eq!(done_step.terminations, vec![true, true]);
    recorder.record_step(&done_actions, &done_step).unwrap();

    let reset_actions = batched_actions(&[0, 1]);
    let reset_step = env.step(reset_actions.clone()).unwrap();
    assert_eq!(reset_step.auto_reset_mask, vec![true, true]);
    assert_eq!(reset_step.rewards, vec![0.0, 0.0]);
    recorder.record_step(&reset_actions, &reset_step).unwrap();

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
    let mut recorder = ScalarTrajectoryRecorder::<TestEnv>::default();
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
        writer.write_batch(&batch).unwrap();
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
    use arrow_ipc::reader::FileReader;
    use std::{
        fs::File,
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };

    let mut recorder = ScalarTrajectoryRecorder::<TestEnv>::default();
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
    let batches = reader.collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 1);

    std::fs::remove_file(path).unwrap();

    fn temp_path(prefix: &str, extension: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "{prefix}-{}-{nanos}.{extension}",
            std::process::id()
        ))
    }
}
