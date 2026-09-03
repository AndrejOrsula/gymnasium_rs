//! Dataset-gated rollout recording smokes: the native rollout recorder and the
//! catalog convenience surface capture scalar and vector rollouts (trajectory
//! batches, worker-step semantics, render-text capture rules) for every
//! discrete-action catalog env. Continuous recording remains explicitly
//! unsupported by the catalog.
#![cfg(feature = "dataset")]

use gymnasium_core::{
    GymnasiumError, GymnasiumResult, RenderMode, TrajectoryBatch, TrajectoryWriter,
    VectorWorkerStepKind,
};
use gymnasium_envs::{
    NativeCapability, NativeEnvCatalog, NativeRolloutChunking, NativeRolloutConfig,
    NativeRolloutRecorder, NativeVectorRolloutConfig, CART_POLE_ID,
};

#[derive(Default)]
struct StreamingCapabilityWriter {
    writes: usize,
    episodes: usize,
}

impl TrajectoryWriter<f32, usize, f32> for StreamingCapabilityWriter {
    fn write_batch(&mut self, batch: &TrajectoryBatch<f32, usize, f32>) -> GymnasiumResult<()> {
        self.writes += 1;
        self.episodes += batch.len();
        Ok(())
    }

    fn finish(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }
}

#[test]
#[cfg(feature = "dataset")]
fn native_rollout_recorder_captures_scalar_and_vector_rollouts_as_dedicated_seam() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    let scalar = recorder
        .record_rollout(
            NativeRolloutConfig::new("rs/classic_control/cartpole", 2)
                .with_seed(4)
                .with_render_mode(RenderMode::Text)
                .with_metadata_name("native_recorder_scalar")
                .with_tag("source", "native_rollout_recorder_test"),
        )
        .unwrap();
    assert_eq!(scalar.spec().id(), CART_POLE_ID);
    assert_eq!(scalar.steps().len(), 2);
    assert_eq!(
        scalar.trajectory_batch().metadata().name(),
        "native_recorder_scalar"
    );

    let vector = recorder
        .record_vector_rollout(
            NativeVectorRolloutConfig::new("rs/classic_control/cartpole", 2, 2)
                .with_seed(8)
                .with_render_mode(RenderMode::Text)
                .with_metadata_name("native_recorder_vector")
                .with_tag("source", "native_rollout_recorder_test"),
        )
        .unwrap();
    assert_eq!(vector.spec().id(), CART_POLE_ID);
    assert_eq!(vector.num_envs(), 2);
    assert_eq!(vector.steps().len(), 2);
    assert_eq!(
        vector.trajectory_batch().metadata().name(),
        "native_recorder_vector"
    );
}

#[test]
#[cfg(feature = "dataset")]
fn native_vector_rollout_steps_expose_worker_step_semantics_for_summaries() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    let rollout = recorder
        .record_vector_rollout(
            NativeVectorRolloutConfig::new("rs/classic_control/cartpole", 2, 1).with_seed(8),
        )
        .unwrap();

    let step = &rollout.steps()[0];
    assert_eq!(step.worker_steps().len(), 2);
    assert_eq!(step.worker_steps()[0].worker_index(), 0);
    assert_eq!(step.worker_steps()[1].worker_index(), 1);
    assert!(step
        .worker_steps()
        .iter()
        .all(|worker| worker.kind() == VectorWorkerStepKind::Transition));
}

#[test]
#[cfg(feature = "dataset")]
fn native_dataset_smokes_cover_every_discrete_catalog_env() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    for env_id in catalog.discrete_ids() {
        let scalar = recorder
            .record_rollout(
                NativeRolloutConfig::new(env_id, 2)
                    .with_seed(13)
                    .with_render_mode(RenderMode::Text)
                    .with_metadata_name(format!("{env_id}_scalar_dataset_smoke"))
                    .with_tag("source", "catalog_wide_dataset_smoke"),
            )
            .unwrap();
        assert_eq!(scalar.spec().id(), env_id);
        assert_eq!(scalar.steps().len(), 2);
        assert_eq!(scalar.trajectory_batch().metadata().env_id(), env_id);
        assert_eq!(scalar.trajectory_batch().len(), 1);
        assert_eq!(
            scalar.trajectory_batch().episodes()[0].transitions().len(),
            2,
        );

        let vector = recorder
            .record_vector_rollout(
                NativeVectorRolloutConfig::new(env_id, 2, 2)
                    .with_seed(17)
                    .with_render_mode(RenderMode::Text)
                    .with_metadata_name(format!("{env_id}_vector_dataset_smoke"))
                    .with_tag("source", "catalog_wide_dataset_smoke"),
            )
            .unwrap();
        assert_eq!(vector.spec().id(), env_id);
        assert_eq!(vector.num_envs(), 2);
        assert_eq!(vector.steps().len(), 2);
        assert_eq!(vector.trajectory_batch().metadata().env_id(), env_id);
        assert_eq!(vector.trajectory_batch().len(), 2);
        assert!(vector
            .trajectory_batch()
            .episodes()
            .iter()
            .all(|episode| episode.transitions().len() == 2),);
    }
}

#[test]
#[cfg(feature = "dataset")]
fn native_dataset_rejects_continuous_catalog_envs_explicitly() {
    let catalog = NativeEnvCatalog::new().unwrap();

    for env_id in catalog.continuous_ids() {
        let scalar_error = catalog
            .record_rollout(NativeRolloutConfig::new(env_id, 2))
            .unwrap_err();
        assert!(matches!(
            scalar_error,
            GymnasiumError::UnsupportedEnvironmentCapability {
                environment_id,
                capability: "discrete-action trajectory recording",
            } if environment_id == env_id
        ));

        let vector_error = catalog
            .record_vector_rollout(NativeVectorRolloutConfig::new(env_id, 2, 2))
            .unwrap_err();
        assert!(matches!(
            vector_error,
            GymnasiumError::UnsupportedEnvironmentCapability {
                environment_id,
                capability: "discrete-action vector trajectory recording",
            } if environment_id == env_id
        ));
    }
}

#[test]
#[cfg(feature = "dataset")]
fn native_streaming_recording_capabilities_cover_every_catalog_id() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    for descriptor in catalog.descriptors().unwrap() {
        let id = descriptor.id();
        let capabilities = descriptor.capabilities();
        let mut scalar_writer = StreamingCapabilityWriter::default();
        let mut vector_writer = StreamingCapabilityWriter::default();

        match descriptor.action_kind() {
            gymnasium_envs::NativeActionKind::Discrete => {
                assert_eq!(
                    capabilities.streaming_recording_scalar(),
                    NativeCapability::Supported,
                    "{id} scalar streaming capability"
                );
                let scalar = recorder
                    .record_rollout_to(
                        NativeRolloutConfig::new(id, 1).with_seed(31),
                        NativeRolloutChunking::new(1).unwrap(),
                        &mut scalar_writer,
                    )
                    .unwrap_or_else(|error| panic!("{id} scalar streaming failed: {error}"));
                assert_eq!(scalar.spec().id(), id);
                assert_eq!(scalar.recorded_steps(), 1);
                assert_eq!(scalar.episodes_written(), 1);
                assert!(
                    scalar_writer.writes > 0,
                    "{id} scalar route wrote no chunks"
                );
                assert_eq!(scalar_writer.episodes, scalar.episodes_written());

                assert_eq!(
                    capabilities.streaming_recording_vector(),
                    NativeCapability::Supported,
                    "{id} vector streaming capability"
                );
                let vector = recorder
                    .record_vector_rollout_to(
                        NativeVectorRolloutConfig::new(id, 2, 1).with_seed(37),
                        NativeRolloutChunking::new(1).unwrap(),
                        &mut vector_writer,
                    )
                    .unwrap_or_else(|error| panic!("{id} vector streaming failed: {error}"));
                assert_eq!(vector.spec().id(), id);
                assert_eq!(vector.recorded_steps(), 1);
                assert_eq!(vector.episodes_written(), 2);
                assert!(
                    vector_writer.writes > 0,
                    "{id} vector route wrote no chunks"
                );
                assert_eq!(vector_writer.episodes, vector.episodes_written());
            }
            gymnasium_envs::NativeActionKind::Continuous => {
                // The streaming recorder currently samples typed discrete
                // actions only. Continuous IDs must stay an explicit,
                // side-effect-free unsupported disposition until that route
                // exists; do not silently fall back to a scalar entry point.
                assert!(matches!(
                    capabilities.streaming_recording_scalar(),
                    NativeCapability::Unsupported { reason }
                        if reason == "continuous-action streamed trajectory recording is unsupported by the native catalog"
                ));
                assert!(matches!(
                    capabilities.streaming_recording_vector(),
                    NativeCapability::Unsupported { reason }
                        if reason == "continuous-action streamed vector trajectory recording is unsupported by the native catalog"
                ));
                let scalar_error = recorder
                    .record_rollout_to(
                        NativeRolloutConfig::new(id, 1),
                        NativeRolloutChunking::new(1).unwrap(),
                        &mut scalar_writer,
                    )
                    .unwrap_err();
                assert!(matches!(
                    scalar_error,
                    GymnasiumError::StreamedRolloutError {
                        chunks_written: 0,
                        source,
                    } if matches!(source.as_ref(), GymnasiumError::UnsupportedEnvironmentCapability {
                        environment_id,
                        capability: "continuous-action streamed trajectory recording is unsupported by the native catalog",
                    } if environment_id == id)
                ));
                let vector_error = recorder
                    .record_vector_rollout_to(
                        NativeVectorRolloutConfig::new(id, 2, 1),
                        NativeRolloutChunking::new(1).unwrap(),
                        &mut vector_writer,
                    )
                    .unwrap_err();
                assert!(matches!(
                    vector_error,
                    GymnasiumError::StreamedRolloutError {
                        chunks_written: 0,
                        source,
                    } if matches!(source.as_ref(), GymnasiumError::UnsupportedEnvironmentCapability {
                        environment_id,
                        capability: "continuous-action streamed vector trajectory recording is unsupported by the native catalog",
                    } if environment_id == id)
                ));
                assert_eq!(
                    scalar_writer.writes, 0,
                    "{id} unsupported scalar mutated writer"
                );
                assert_eq!(
                    vector_writer.writes, 0,
                    "{id} unsupported vector mutated writer"
                );
            }
            _ => panic!("{id} uses an unknown action family"),
        }
    }
}

#[test]
#[cfg(feature = "dataset")]
fn native_catalog_records_scalar_rollouts_without_callers_matching_env_ids() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let rollout = catalog
        .record_rollout(
            NativeRolloutConfig::new("rs/classic_control/cartpole", 2)
                .with_seed(4)
                .with_render_mode(RenderMode::Text)
                .with_metadata_name("native_catalog_rollout")
                .with_tag("source", "native_catalog_test"),
        )
        .unwrap();

    assert_eq!(rollout.spec().id(), CART_POLE_ID);
    assert_eq!(rollout.reset_observation().shape(), &[4]);
    assert_eq!(rollout.steps().len(), 2);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.observation().shape() == [4]),);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.render_text().contains("CartPole x=")),);

    let batch = rollout.into_trajectory_batch();
    assert_eq!(batch.metadata().name(), "native_catalog_rollout");
    assert_eq!(batch.metadata().env_id(), CART_POLE_ID);
    assert_eq!(
        batch.metadata().tags().get("source").unwrap(),
        "native_catalog_test",
    );
    assert_eq!(batch.len(), 1);
    assert_eq!(batch.episodes()[0].transitions().len(), 2);
}

#[test]
#[cfg(feature = "dataset")]
fn native_catalog_records_vector_rollouts_without_callers_matching_env_ids() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let rollout = catalog
        .record_vector_rollout(
            NativeVectorRolloutConfig::new("rs/classic_control/cartpole", 2, 3)
                .with_seed(8)
                .with_render_mode(RenderMode::Text)
                .with_metadata_name("native_catalog_vector_rollout")
                .with_tag("source", "native_catalog_vector_test"),
        )
        .unwrap();

    assert_eq!(rollout.spec().id(), CART_POLE_ID);
    assert_eq!(rollout.num_envs(), 2);
    assert_eq!(rollout.reset_observations().shape(), &[2, 4]);
    assert_eq!(rollout.reset_render_texts().len(), 2);
    assert!(rollout
        .reset_render_texts()
        .iter()
        .all(|text| text.contains("CartPole x=")),);
    assert_eq!(rollout.steps().len(), 3);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.actions().shape() == [2, 1]),);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.observations().shape() == [2, 4]),);
    assert!(rollout.steps().iter().all(|step| step.rewards().len() == 2),);
    assert!(rollout
        .steps()
        .iter()
        .all(|step| step.render_texts().len() == 2),);

    let batch = rollout.into_trajectory_batch();
    assert_eq!(batch.metadata().name(), "native_catalog_vector_rollout");
    assert_eq!(batch.metadata().env_id(), CART_POLE_ID);
    assert_eq!(
        batch.metadata().tags().get("source").unwrap(),
        "native_catalog_vector_test",
    );
    assert_eq!(batch.len(), 2);
    assert!(batch
        .episodes()
        .iter()
        .all(|episode| episode.transitions().len() == 3),);
}

#[test]
#[cfg(feature = "dataset")]
fn rollout_summaries_capture_render_text_only_under_text_producing_modes() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    let scalar_for = |render_mode: RenderMode| {
        recorder
            .record_rollout(
                NativeRolloutConfig::new(CART_POLE_ID, 2)
                    .with_seed(4)
                    .with_render_mode(render_mode),
            )
            .unwrap()
    };

    // Text-producing modes capture per-step frames.
    for mode in [RenderMode::Text, RenderMode::Human] {
        let rollout = scalar_for(mode.clone());
        assert!(
            rollout.reset_render_text().contains("CartPole x="),
            "mode {mode}: {:?}",
            rollout.reset_render_text()
        );
        assert!(
            rollout
                .steps()
                .iter()
                .all(|step| step.render_text().contains("CartPole x=")),
            "mode {mode}"
        );
    }

    // Non-text modes record no frames instead of failing or flattening typed
    // output, and the recorded trajectory is byte-identical across modes.
    let text = scalar_for(RenderMode::Text);
    for mode in [RenderMode::None, RenderMode::Scene] {
        let rollout = scalar_for(mode.clone());
        assert!(rollout.reset_render_text().is_empty(), "mode {mode}");
        assert!(
            rollout
                .steps()
                .iter()
                .all(|step| step.render_text().is_empty()),
            "mode {mode}"
        );
        assert_eq!(
            rollout.trajectory_batch(),
            text.trajectory_batch(),
            "mode {mode}"
        );
    }

    let vector_for = |render_mode: RenderMode| {
        recorder
            .record_vector_rollout(
                NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 2)
                    .with_seed(8)
                    .with_render_mode(render_mode),
            )
            .unwrap()
    };

    let text = vector_for(RenderMode::Text);
    assert!(text
        .reset_render_texts()
        .iter()
        .all(|frame| frame.contains("CartPole x=")));
    for mode in [RenderMode::None, RenderMode::Scene] {
        let rollout = vector_for(mode.clone());
        // Per-worker shape is preserved even when no frame is captured.
        assert_eq!(rollout.reset_render_texts().len(), 2, "mode {mode}");
        assert!(
            rollout.reset_render_texts().iter().all(String::is_empty),
            "mode {mode}"
        );
        assert!(
            rollout.steps().iter().all(|step| {
                step.render_texts().len() == 2 && step.render_texts().iter().all(String::is_empty)
            }),
            "mode {mode}"
        );
        assert_eq!(
            rollout.trajectory_batch(),
            text.trajectory_batch(),
            "mode {mode}"
        );
    }
}
