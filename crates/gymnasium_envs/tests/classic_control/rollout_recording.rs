//! Dataset-gated rollout recording smokes: the native rollout recorder and the
//! catalog convenience surface capture scalar and vector rollouts (trajectory
//! batches, worker-step semantics, render-text capture rules) for every
//! catalog env.
#![cfg(feature = "dataset")]

use gymnasium_core::RenderMode;
#[cfg(feature = "dataset")]
use gymnasium_core::VectorWorkerStepKind;
use gymnasium_envs::{NativeEnvCatalog, NativeEnvKind, CART_POLE_ID};
#[cfg(feature = "dataset")]
use gymnasium_envs::{NativeRolloutConfig, NativeRolloutRecorder, NativeVectorRolloutConfig};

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
fn native_dataset_smokes_cover_every_catalog_env() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    for kind in NativeEnvKind::all() {
        let scalar = recorder
            .record_rollout(
                NativeRolloutConfig::new(kind.id(), 2)
                    .with_seed(13)
                    .with_render_mode(RenderMode::Text)
                    .with_metadata_name(format!("{}_scalar_dataset_smoke", kind.id()))
                    .with_tag("source", "catalog_wide_dataset_smoke"),
            )
            .unwrap();
        assert_eq!(scalar.spec().id(), kind.id());
        assert_eq!(scalar.steps().len(), 2);
        assert_eq!(scalar.trajectory_batch().metadata().env_id(), kind.id());
        assert_eq!(scalar.trajectory_batch().len(), 1);
        assert_eq!(
            scalar.trajectory_batch().episodes()[0].transitions().len(),
            2,
        );

        let vector = recorder
            .record_vector_rollout(
                NativeVectorRolloutConfig::new(kind.id(), 2, 2)
                    .with_seed(17)
                    .with_render_mode(RenderMode::Text)
                    .with_metadata_name(format!("{}_vector_dataset_smoke", kind.id()))
                    .with_tag("source", "catalog_wide_dataset_smoke"),
            )
            .unwrap();
        assert_eq!(vector.spec().id(), kind.id());
        assert_eq!(vector.num_envs(), 2);
        assert_eq!(vector.steps().len(), 2);
        assert_eq!(vector.trajectory_batch().metadata().env_id(), kind.id());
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
