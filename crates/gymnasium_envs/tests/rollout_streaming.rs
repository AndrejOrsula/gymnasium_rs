//! Streamed rollout recording and complete step summaries.

#![cfg(all(feature = "ndarray", feature = "dataset"))]

use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gymnasium_core::{
    Env, EnvironmentOperation, Episode, GymnasiumError, GymnasiumResult, MutationDisposition,
    RenderMode, RenderOutput, ResetOptions, ResetReturn, StepReturn, ThreadedTrajectoryWriter,
    TrajectoryBatch, TrajectoryWriter, VectorAutoResetMode,
};
use gymnasium_envs::rollout::RecordableScalarEnv;
use gymnasium_envs::{
    AnyNativeEnv, CART_POLE_ID, DiscreteAction, NativeEnvCatalog, NativeEnvConfig,
    NativeRolloutChunking, NativeRolloutConfig, NativeRolloutRecorder, NativeVectorRolloutConfig,
    Observation,
};

// Downstream crates may implement the public recording seam without knowing the catalog's
// private instance-metadata helper. Keep this fixture's implementation at the pre-metadata API.
struct DownstreamRecordableScalar(AnyNativeEnv);

impl Env for DownstreamRecordableScalar {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type Config = NativeEnvConfig;
    type ActionSpace = <AnyNativeEnv as Env>::ActionSpace;
    type ObservationSpace = <AnyNativeEnv as Env>::ObservationSpace;
    type RewardType = f32;
    type InfoType = gymnasium_core::Info;

    fn action_space(&self) -> &Self::ActionSpace {
        Env::action_space(&self.0)
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        Env::observation_space(&self.0)
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self> {
        Ok(Self(AnyNativeEnv::new(cfg)?))
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let result = Env::step(&mut self.0, action)?;
        Ok(StepReturn {
            observation: result.observation,
            reward: result.reward,
            terminated: result.terminated,
            truncated: result.truncated,
            info: result.info,
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        let result = Env::reset(&mut self.0)?;
        Ok(ResetReturn {
            observation: result.observation,
            info: result.info,
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let result = Env::reset_with(&mut self.0, options)?;
        Ok(ResetReturn {
            observation: result.observation,
            info: result.info,
        })
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        Env::render(&mut self.0)
    }

    fn render_fps(&self) -> Option<u32> {
        Env::render_fps(&self.0)
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        Env::close(&mut self.0)
    }
}

impl RecordableScalarEnv for DownstreamRecordableScalar {
    fn make_from_catalog(
        catalog: &NativeEnvCatalog,
        cfg: NativeEnvConfig,
    ) -> GymnasiumResult<Self> {
        Ok(Self(catalog.make_discrete(cfg)?))
    }

    fn render_text_frame(&mut self) -> GymnasiumResult<String> {
        self.0.render_text()
    }
}

#[test]
fn downstream_recordable_impl_needs_no_instance_metadata_method() {
    fn assert_original_recordable_shape<E: RecordableScalarEnv>() {}

    assert_original_recordable_shape::<DownstreamRecordableScalar>();
}

/// Test seam capturing every chunk handed to the writer, with optional
/// injected failure. Chunk counts and per-chunk episode counts are the
/// deterministic peak-memory proxies for the streamed operation.
#[derive(Default)]
struct RecordingWriter {
    batches: Vec<TrajectoryBatch<f32, usize, f32>>,
    finished: bool,
    fail_on_batch: Option<usize>,
    failure: Option<GymnasiumError>,
}

impl TrajectoryWriter<f32, usize, f32> for RecordingWriter {
    fn write_batch(&mut self, batch: &TrajectoryBatch<f32, usize, f32>) -> GymnasiumResult<()> {
        if self.fail_on_batch == Some(self.batches.len()) {
            return Err(self.failure.take().unwrap_or_else(|| {
                GymnasiumError::ValueError("injected writer failure".to_string())
            }));
        }
        self.batches.push(batch.clone());
        Ok(())
    }

    fn finish(&mut self) -> GymnasiumResult<()> {
        self.finished = true;
        Ok(())
    }
}

fn streamed_episodes(writer: &RecordingWriter) -> Vec<Episode<f32, usize, f32>> {
    writer
        .batches
        .iter()
        .flat_map(|batch| batch.episodes().iter().cloned())
        .collect()
}

#[test]
fn streamed_rollout_chunking_rejects_zero_episode_chunks_at_construction() {
    let error = NativeRolloutChunking::new(0).unwrap_err();
    assert!(
        error.to_string().contains("at least one completed episode"),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("no chunking policy was constructed"),
        "{error}"
    );

    let chunking = NativeRolloutChunking::new(3).expect("construct valid rollout chunking policy");
    assert_eq!(chunking.completed_episodes_per_chunk(), 3);
    assert!(
        NativeRolloutChunking::new(1)
            .expect("construct base chunking policy")
            .with_max_active_episode_transitions(0)
            .unwrap_err()
            .to_string()
            .contains("at least one transition")
    );
    assert!(
        NativeRolloutChunking::new(1)
            .expect("construct base chunking policy")
            .with_max_active_episode_bytes(0)
            .unwrap_err()
            .to_string()
            .contains("positive logical retained bytes")
    );
}

#[test]
fn streamed_scalar_rollout_matches_materialized_output_and_reports_bounds() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let cfg = || {
        NativeRolloutConfig::new(CART_POLE_ID, 500)
            .with_option("action", "discrete")
            .with_seed(11)
            .with_metadata_name("stream_equivalence")
    };

    let materialized = recorder
        .record_rollout(cfg())
        .expect("materialize scalar rollout");
    let mut writer = RecordingWriter::default();
    let report = recorder
        .record_rollout_to(
            cfg(),
            NativeRolloutChunking::new(8).expect("construct valid rollout chunking policy"),
            &mut writer,
        )
        .expect("record streamed scalar rollout");

    assert!(
        !writer.finished,
        "record_to must leave TrajectoryWriter::finish to the caller"
    );
    assert_eq!(report.spec().id(), CART_POLE_ID);
    assert_eq!(report.chunks_written(), writer.batches.len());
    assert_eq!(report.episodes_written(), 1);
    assert_eq!(report.max_live_episodes(), 1);
    assert!(report.peak_active_episode_transitions() <= report.max_active_episode_transitions());
    assert!(report.peak_active_episode_bytes() <= report.max_active_episode_bytes());
    assert_eq!(
        u64::try_from(materialized.steps().len()).expect("convert materialized step count to u64"),
        report.recorded_steps()
    );

    assert_eq!(
        streamed_episodes(&writer),
        materialized.trajectory_batch().episodes().to_vec()
    );
    let metadata = writer.batches[0].metadata();
    assert_eq!(metadata.name(), "stream_equivalence");
    assert_eq!(
        metadata.env_id(),
        materialized.trajectory_batch().metadata().env_id()
    );
}

#[test]
fn streamed_scalar_final_active_episode_is_not_counted_as_completed_buffering() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let mut writer = RecordingWriter::default();

    let report = recorder
        .record_rollout_to(
            NativeRolloutConfig::new(CART_POLE_ID, 1).with_option("action", "discrete"),
            NativeRolloutChunking::new(8).expect("construct valid rollout chunking policy"),
            &mut writer,
        )
        .expect("record streamed scalar rollout");

    assert_eq!(report.peak_buffered_completed_episodes(), 0);
    assert_eq!(
        report.peak_active_episode_transitions(),
        1,
        "terminal/final-batch transition must remain visible in the active high-water report"
    );
    assert!(report.peak_active_episode_bytes() > 0);
    assert_eq!(report.episodes_written(), 1);
    assert_eq!(writer.batches.len(), 1);
}

#[test]
fn streamed_scalar_rollout_rejects_an_active_episode_before_truncating() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let chunking = NativeRolloutChunking::new(1)
        .expect("construct base chunking policy")
        .with_max_active_episode_transitions(1)
        .expect("configure active episode transition limit");
    let mut writer = RecordingWriter::default();

    let error = recorder
        .record_rollout_to(
            NativeRolloutConfig::new(CART_POLE_ID, 2)
                .with_option("action", "discrete")
                .with_seed(4),
            chunking,
            &mut writer,
        )
        .unwrap_err();

    assert!(matches!(
        error,
        GymnasiumError::StreamedRolloutError {
            chunks_written: 0,
            ref source,
        } if matches!(source.as_ref(), GymnasiumError::ActiveEpisodeLimitExceeded {
            worker_index: None,
            resource: gymnasium_core::ActiveEpisodeLimit::Transitions,
            limit: 1,
            observed: 2,
        })
    ));
    assert!(error.to_string().contains("worker index None"), "{error}");
    assert!(
        error
            .to_string()
            .contains("writer finalization was not attempted")
    );
    assert_eq!(writer.batches, [] as [TrajectoryBatch<f32, usize, f32>; 0]);
    assert!(!writer.finished);
}

#[test]
fn streamed_vector_peak_includes_terminal_episode_before_finalization() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let cfg = NativeVectorRolloutConfig::new(CART_POLE_ID, 1, 200)
        .with_option("action", "discrete")
        .with_seed(9)
        .with_auto_reset_mode(VectorAutoResetMode::Disabled);
    let materialized = recorder
        .record_vector_rollout(cfg.clone())
        .expect("materialize vector rollout");
    let episode = materialized
        .trajectory_batch()
        .episodes()
        .first()
        .expect("disabled rollout must retain its terminal episode");
    assert!(
        episode
            .transitions()
            .last()
            .is_some_and(|transition| transition.terminated() || transition.truncated()),
        "the deterministic fixture must terminate before the requested horizon"
    );

    let mut writer = RecordingWriter::default();
    let report = recorder
        .record_vector_rollout_to(
            cfg,
            NativeRolloutChunking::new(1_000).expect("construct valid rollout chunking policy"),
            &mut writer,
        )
        .expect("record streamed vector rollout");

    assert_eq!(
        report.peak_active_episode_transitions(),
        episode.len(),
        "terminal transition must remain visible in the active high-water report"
    );
}

#[test]
fn streamed_vector_rollout_matches_materialized_episodes_for_a_single_chunk() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let cfg = || {
        NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 30)
            .with_option("action", "discrete")
            .with_seed(5)
    };

    let materialized = recorder
        .record_vector_rollout(cfg())
        .expect("materialize vector rollout");
    let mut writer = RecordingWriter::default();
    let report = recorder
        .record_vector_rollout_to(
            cfg(),
            NativeRolloutChunking::new(1_000).expect("construct valid rollout chunking policy"),
            &mut writer,
        )
        .expect("record streamed vector rollout");

    assert_eq!(writer.batches.len(), 1);
    assert_eq!(report.chunks_written(), 1);
    assert_eq!(
        writer.batches[0].episodes(),
        materialized.trajectory_batch().episodes()
    );
    assert_eq!(
        report.episodes_written(),
        materialized.trajectory_batch().len()
    );
}

#[test]
fn streamed_vector_rollout_bounds_buffered_episodes_across_chunks() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let num_envs = 4_usize;
    let chunk = 2_usize;
    let cfg = || {
        NativeVectorRolloutConfig::new(CART_POLE_ID, num_envs, 300)
            .with_option("action", "discrete")
            .with_seed(3)
    };

    let mut writer = RecordingWriter::default();
    let report = recorder
        .record_vector_rollout_to(
            cfg(),
            NativeRolloutChunking::new(chunk).expect("construct valid rollout chunking policy"),
            &mut writer,
        )
        .expect("record streamed vector rollout");

    assert!(
        report.chunks_written() >= 3,
        "large rollout must stream through multiple chunks, got {}",
        report.chunks_written()
    );
    assert_eq!(report.max_live_episodes(), num_envs);
    assert!(report.peak_active_episode_transitions() <= report.max_active_episode_transitions());
    assert!(report.peak_active_episode_bytes() <= report.max_active_episode_bytes());
    assert!(
        report.peak_buffered_completed_episodes() < chunk + num_envs,
        "peak buffered completed episodes {} must stay under chunk {} + workers {}",
        report.peak_buffered_completed_episodes(),
        chunk,
        num_envs
    );
    assert_eq!(
        report.episodes_written(),
        writer
            .batches
            .iter()
            .map(TrajectoryBatch::len)
            .sum::<usize>()
    );
    for batch in &writer.batches[..writer.batches.len() - 1] {
        assert!(
            batch.len() >= chunk && batch.len() < chunk + num_envs,
            "intermediate chunk holds {} episodes",
            batch.len()
        );
    }

    let materialized = recorder
        .record_vector_rollout(cfg())
        .expect("materialize vector rollout");
    let streamed = streamed_episodes(&writer);
    assert_eq!(streamed.len(), materialized.trajectory_batch().len());
    for worker in 0..num_envs {
        let streamed_worker = streamed
            .iter()
            .filter(|episode| episode.worker_index() == Some(worker))
            .cloned()
            .collect::<Vec<_>>();
        let materialized_worker = materialized
            .trajectory_batch()
            .episodes()
            .iter()
            .filter(|episode| episode.worker_index() == Some(worker))
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(
            streamed_worker, materialized_worker,
            "worker {worker} facts must match between streamed and materialized outputs"
        );
    }
}

#[test]
fn streamed_rollout_reports_writer_failure_with_publication_state() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let mut writer = RecordingWriter {
        fail_on_batch: Some(0),
        ..RecordingWriter::default()
    };

    let error = recorder
        .record_vector_rollout_to(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 60)
                .with_option("action", "discrete")
                .with_seed(3),
            NativeRolloutChunking::new(1).expect("construct valid rollout chunking policy"),
            &mut writer,
        )
        .unwrap_err();

    assert!(
        error.to_string().contains("injected writer failure"),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("0 successfully completed chunk write(s)"),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("writer finalization was not attempted"),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("destination publication is writer-defined/unknown")
    );
    assert!(!error.to_string().contains("no destination was published"));
    assert!(matches!(
        error,
        GymnasiumError::StreamedRolloutError {
            chunks_written: 0,
            source,
        } if matches!(source.as_ref(), GymnasiumError::ValueError(message) if message == "injected writer failure")
    ));
    assert!(!writer.finished);
}

/// A `Send` recording writer whose chunks outlive it, for the threaded adapter.
#[derive(Clone, Default)]
struct SharedRecordingWriter {
    batches: Arc<Mutex<Vec<TrajectoryBatch<f32, usize, f32>>>>,
    finished: Arc<AtomicBool>,
    fail_on_batch: Option<usize>,
}

impl TrajectoryWriter<f32, usize, f32> for SharedRecordingWriter {
    fn write_batch(&mut self, batch: &TrajectoryBatch<f32, usize, f32>) -> GymnasiumResult<()> {
        let mut batches = self
            .batches
            .lock()
            .expect("recording writer batches mutex is not poisoned");
        if self.fail_on_batch == Some(batches.len()) {
            return Err(GymnasiumError::ValueError(
                "injected writer failure".to_string(),
            ));
        }
        batches.push(batch.clone());
        Ok(())
    }

    fn finish(&mut self) -> GymnasiumResult<()> {
        self.finished.store(true, Ordering::SeqCst);
        Ok(())
    }
}

fn chunk_episodes(
    batches: &[TrajectoryBatch<f32, usize, f32>],
) -> Vec<Vec<Episode<f32, usize, f32>>> {
    batches
        .iter()
        .map(|batch| batch.episodes().to_vec())
        .collect()
}

fn threaded_stream_config() -> NativeVectorRolloutConfig {
    NativeVectorRolloutConfig::new(CART_POLE_ID, 4, 400)
        .with_option("action", "discrete")
        .with_seed(29)
        .with_auto_reset_mode(VectorAutoResetMode::SameStep)
}

#[test]
fn threaded_writer_publishes_the_inline_chunks_in_order() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let chunking = NativeRolloutChunking::new(2).expect("construct valid rollout chunking policy");

    let mut inline = RecordingWriter::default();
    let inline_report = recorder
        .record_vector_rollout_to(threaded_stream_config(), chunking, &mut inline)
        .expect("record streamed vector rollout");

    let shared = SharedRecordingWriter::default();
    // A one-byte budget admits each chunk alone: the tightest queue that still overlaps one
    // chunk's write with stepping.
    let mut threaded = ThreadedTrajectoryWriter::new(shared.clone(), 1)
        .expect("construct threaded trajectory writer");
    let report = recorder
        .record_vector_rollout_to(threaded_stream_config(), chunking, &mut threaded)
        .expect("record streamed vector rollout");
    assert!(
        !shared.finished.load(Ordering::SeqCst),
        "record_to must leave finish to the caller"
    );
    threaded
        .finish()
        .expect("finish threaded trajectory writer");
    assert!(shared.finished.load(Ordering::SeqCst));

    let batches = shared
        .batches
        .lock()
        .expect("recording writer batches mutex is not poisoned");
    assert!(batches.len() > 2, "the rollout must publish several chunks");
    assert_eq!(report.chunks_written(), batches.len());
    assert_eq!(threaded.completed_batches(), batches.len());
    assert_eq!(inline_report.chunks_written(), report.chunks_written());
    assert_eq!(inline_report.episodes_written(), report.episodes_written());
    assert_eq!(chunk_episodes(&inline.batches), chunk_episodes(&batches));
    assert!(threaded.peak_queued_bytes() > 0);
    assert_eq!(threaded.queued_bytes(), 0);
}

#[test]
fn threaded_writer_failure_fails_the_stream_or_its_finish() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let shared = SharedRecordingWriter {
        fail_on_batch: Some(1),
        ..SharedRecordingWriter::default()
    };
    let mut threaded = ThreadedTrajectoryWriter::new(shared.clone(), usize::MAX)
        .expect("construct threaded trajectory writer");

    let result = recorder.record_vector_rollout_to(
        threaded_stream_config(),
        NativeRolloutChunking::new(2).expect("construct valid rollout chunking policy"),
        &mut threaded,
    );
    // The latched error surfaces at the next chunk write or, when none follows, at finish.
    let error = match result {
        Err(GymnasiumError::StreamedRolloutError { source, .. }) => {
            let later = threaded.finish().unwrap_err();
            assert!(
                later.to_string().contains("already failed on batch 2"),
                "{later}"
            );
            *source
        }
        Err(other) => panic!("unexpected stream error: {other}"),
        Ok(_) => threaded.finish().unwrap_err(),
    };

    assert!(
        matches!(&error, GymnasiumError::ValueError(message) if message == "injected writer failure"),
        "{error:?}"
    );
    assert_eq!(threaded.completed_batches(), 1);
    assert_eq!(
        shared
            .batches
            .lock()
            .expect("recording writer batches mutex is not poisoned")
            .len(),
        1
    );
    assert!(!shared.finished.load(Ordering::SeqCst));
}

#[test]
fn streamed_rollout_preflight_errors_report_zero_writes_and_publication_state() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);

    let mut scalar_writer = RecordingWriter::default();
    let scalar_error = recorder
        .record_rollout_to(
            NativeRolloutConfig::new("rs/DefinitelyMissing-v0", 1),
            NativeRolloutChunking::new(1).expect("construct valid rollout chunking policy"),
            &mut scalar_writer,
        )
        .unwrap_err();
    assert_preflight_error(scalar_error, &scalar_writer);

    let mut vector_writer = RecordingWriter::default();
    let vector_error = recorder
        .record_vector_rollout_to(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 1)
                .with_option("action", "discrete")
                .with_render_mode(RenderMode::Other("holographic".to_string())),
            NativeRolloutChunking::new(1).expect("construct valid rollout chunking policy"),
            &mut vector_writer,
        )
        .unwrap_err();
    assert_preflight_error(vector_error, &vector_writer);
}

fn assert_preflight_error(error: GymnasiumError, writer: &RecordingWriter) {
    assert!(matches!(
        error,
        GymnasiumError::StreamedRolloutError {
            chunks_written: 0,
            ..
        }
    ));
    assert!(
        error
            .to_string()
            .contains("writer finalization was not attempted")
    );
    assert!(
        error
            .to_string()
            .contains("destination publication is writer-defined/unknown")
    );
    assert_eq!(writer.batches, [] as [TrajectoryBatch<f32, usize, f32>; 0]);
    assert!(!writer.finished);
}

#[test]
fn streamed_rollout_preserves_structured_writer_source_and_disposition() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let source = GymnasiumError::EnvironmentOperationError {
        operation: EnvironmentOperation::Step,
        disposition: MutationDisposition::PartiallyCommitted,
        source: Box::new(GymnasiumError::ValueError(
            "injected provider failure".to_string(),
        )),
    };
    let mut writer = RecordingWriter {
        fail_on_batch: Some(1),
        failure: Some(source),
        ..RecordingWriter::default()
    };

    let error = recorder
        .record_vector_rollout_to(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 4, 300)
                .with_option("action", "discrete")
                .with_seed(3),
            NativeRolloutChunking::new(2).expect("construct valid rollout chunking policy"),
            &mut writer,
        )
        .unwrap_err();

    match &error {
        GymnasiumError::StreamedRolloutError {
            chunks_written,
            source,
        } => {
            assert_eq!(*chunks_written, 1);
            assert!(matches!(
                source.as_ref(),
                GymnasiumError::EnvironmentOperationError {
                    operation: EnvironmentOperation::Step,
                    disposition: MutationDisposition::PartiallyCommitted,
                    ..
                }
            ));
        }
        other => panic!("expected structured streamed writer error, got {other:?}"),
    }
    let chained_source = Error::source(&error).expect("source must be chained");
    assert!(
        chained_source
            .to_string()
            .contains("mutation disposition: partially committed")
    );
    assert!(
        error
            .to_string()
            .contains("destination publication is writer-defined/unknown")
    );
    assert!(!error.to_string().contains("no destination was published"));
    assert_eq!(writer.batches.len(), 1);
    assert!(!writer.finished);
}

#[test]
fn vector_rollout_step_summaries_retain_primary_and_final_transition_payloads() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);

    let rollout = recorder
        .record_vector_rollout(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 200)
                .with_option("action", "discrete")
                .with_seed(9)
                .with_auto_reset_mode(VectorAutoResetMode::SameStep),
        )
        .expect("materialize vector rollout");

    assert!(
        rollout
            .steps()
            .iter()
            .all(|step| step.infos().len() == 2 && step.final_infos().len() == 2)
    );

    let step = rollout
        .steps()
        .iter()
        .find(|step| step.final_observation_mask().iter().any(|masked| *masked))
        .expect("a 200-step random CartPole rollout must terminate at least one worker");
    let final_observations = step
        .final_observations()
        .expect("a set final observation mask implies recorded final observations");
    assert_eq!(final_observations.shape(), &[2, 4]);

    let worker = step
        .final_observation_mask()
        .iter()
        .position(|masked| *masked)
        .expect("find the worker with a final observation");
    let lane = &final_observations.values()[worker * 4..(worker + 1) * 4];
    let recorded_in_batch = rollout
        .trajectory_batch()
        .episodes()
        .iter()
        .filter(|episode| episode.worker_index() == Some(worker))
        .flat_map(Episode::transitions)
        .filter_map(|transition| transition.final_observation())
        .any(|final_observation| final_observation.values() == lane);
    assert!(
        recorded_in_batch,
        "the summary's final observation must appear among the trajectory batch's final observations"
    );
}

#[test]
fn scalar_rollout_step_summaries_expose_transition_info() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);

    let rollout = recorder
        .record_rollout(
            NativeRolloutConfig::new(CART_POLE_ID, 3)
                .with_option("action", "discrete")
                .with_seed(2),
        )
        .expect("materialize scalar rollout");

    for step in rollout.steps() {
        assert!(
            step.info().is_empty(),
            "native classic-control transitions currently emit empty info"
        );
    }
}

#[test]
fn observer_free_and_step_observer_vector_streams_publish_identical_batches() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let cfg = NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 30)
        .with_option("action", "discrete")
        .with_seed(17)
        .with_auto_reset_mode(VectorAutoResetMode::SameStep);
    let chunking =
        NativeRolloutChunking::new(1_000).expect("construct valid rollout chunking policy");

    let mut plain_writer = RecordingWriter::default();
    let plain_report = recorder
        .record_vector_rollout_to(cfg.clone(), chunking, &mut plain_writer)
        .expect("record streamed vector rollout");

    let mut observed_writer = RecordingWriter::default();
    let mut observed_steps = 0_u64;
    let observed_report = recorder
        .record_vector_rollout_to_with_step_observer(
            cfg,
            chunking,
            &mut observed_writer,
            |step_index, workers| {
                observed_steps += 1;
                assert_eq!(step_index, observed_steps);
                assert_eq!(workers.len(), 2);
                Ok(())
            },
        )
        .expect("stream vector rollout with step observer");

    assert_eq!(observed_steps, observed_report.recorded_steps());
    assert_eq!(
        plain_report.recorded_steps(),
        observed_report.recorded_steps()
    );
    assert_eq!(
        plain_report.episodes_written(),
        observed_report.episodes_written()
    );
    assert_eq!(
        streamed_episodes(&plain_writer),
        streamed_episodes(&observed_writer)
    );
}

#[test]
fn observer_free_and_full_observer_vector_streams_publish_identical_batches() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let cfg = NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 30)
        .with_option("action", "discrete")
        .with_seed(17)
        .with_auto_reset_mode(VectorAutoResetMode::SameStep);
    let chunking =
        NativeRolloutChunking::new(1_000).expect("construct valid rollout chunking policy");

    let mut plain_writer = RecordingWriter::default();
    let plain_report = recorder
        .record_vector_rollout_to(cfg.clone(), chunking, &mut plain_writer)
        .expect("record streamed vector rollout");

    let mut observed_writer = RecordingWriter::default();
    let mut observed_steps = 0_u64;
    let mut observed_resets = 0_u64;
    let observed_report = recorder
        .record_vector_rollout_to_with_observer(
            cfg,
            chunking,
            &mut observed_writer,
            |reset_observations, reset_render_texts| {
                observed_resets += 1;
                assert_eq!(reset_observations.shape(), &[2, 4]);
                assert_eq!(reset_render_texts.len(), 2);
                Ok(())
            },
            |step| {
                observed_steps += 1;
                assert_eq!(step.step_index(), observed_steps);
                assert_eq!(step.worker_steps().len(), 2);
                assert_eq!(step.render_texts().len(), 2);
                Ok(())
            },
        )
        .expect("stream vector rollout with observers");

    assert_eq!(observed_resets, 1);
    assert_eq!(observed_steps, observed_report.recorded_steps());
    assert_eq!(
        plain_report.recorded_steps(),
        observed_report.recorded_steps()
    );
    assert_eq!(
        plain_report.episodes_written(),
        observed_report.episodes_written()
    );
    assert_eq!(
        streamed_episodes(&plain_writer),
        streamed_episodes(&observed_writer)
    );
}

#[test]
fn observer_free_and_full_scalar_streams_publish_identical_batches() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let cfg = NativeRolloutConfig::new(CART_POLE_ID, 30)
        .with_option("action", "discrete")
        .with_seed(19);
    let chunking =
        NativeRolloutChunking::new(1_000).expect("construct valid rollout chunking policy");

    let mut plain_writer = RecordingWriter::default();
    let plain_report = recorder
        .record_rollout_to(cfg.clone(), chunking, &mut plain_writer)
        .expect("record streamed scalar rollout");

    let mut observed_writer = RecordingWriter::default();
    let mut observed_steps = 0_u64;
    let mut observed_resets = 0_u64;
    let observed_report = recorder
        .record_rollout_to_with_observer(
            cfg,
            chunking,
            &mut observed_writer,
            |_reset_observation, _render_text| {
                observed_resets += 1;
                Ok(())
            },
            |_step| {
                observed_steps += 1;
                Ok(())
            },
        )
        .expect("stream scalar rollout with observers");

    assert_eq!(observed_resets, 1);
    assert_eq!(observed_steps, observed_report.recorded_steps());
    assert_eq!(
        plain_report.recorded_steps(),
        observed_report.recorded_steps()
    );
    assert_eq!(
        plain_report.episodes_written(),
        observed_report.episodes_written()
    );
    assert_eq!(
        streamed_episodes(&plain_writer),
        streamed_episodes(&observed_writer)
    );
}

#[test]
fn observer_failure_does_not_publish_a_stream_chunk() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let mut writer = RecordingWriter::default();
    let error = recorder
        .record_rollout_to_with_observer(
            NativeRolloutConfig::new(CART_POLE_ID, 2)
                .with_option("action", "discrete")
                .with_seed(23),
            NativeRolloutChunking::new(1_000).expect("construct valid rollout chunking policy"),
            &mut writer,
            |_reset_observation, _render_text| Ok(()),
            |_step| Err(GymnasiumError::ValueError("observer failure".to_string())),
        )
        .unwrap_err();

    assert!(error.to_string().contains("observer failure"), "{error}");
    assert_eq!(writer.batches, [] as [TrajectoryBatch<f32, usize, f32>; 0]);
    assert!(!writer.finished);
}

#[test]
fn vector_observer_failure_does_not_publish_a_stream_chunk() {
    let catalog = NativeEnvCatalog::new().expect("construct native environment catalog");
    let recorder = NativeRolloutRecorder::new(&catalog);
    let mut writer = RecordingWriter::default();
    let error = recorder
        .record_vector_rollout_to_with_observer(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 2)
                .with_option("action", "discrete")
                .with_seed(23),
            NativeRolloutChunking::new(1_000).expect("construct valid rollout chunking policy"),
            &mut writer,
            |_reset_observations, _reset_render_texts| Ok(()),
            |_step| {
                Err(GymnasiumError::ValueError(
                    "vector observer failure".to_string(),
                ))
            },
        )
        .unwrap_err();

    assert!(
        error.to_string().contains("vector observer failure"),
        "{error}"
    );
    assert_eq!(writer.batches, [] as [TrajectoryBatch<f32, usize, f32>; 0]);
    assert!(!writer.finished);
}
