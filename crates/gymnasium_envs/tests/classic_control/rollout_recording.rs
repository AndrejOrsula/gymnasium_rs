//! Dataset-gated rollout recording smokes: the native rollout recorder and the
//! catalog convenience surface capture scalar and vector rollouts (trajectory
//! batches, worker-step semantics, render-text capture rules) for every
//! discrete and continuous-action catalog env.
#![cfg(feature = "dataset")]

use gymnasium_core::{
    DatasetMetadata, GymnasiumError, GymnasiumResult, InfoValue, RenderMode, TrajectoryBatch,
    TrajectoryWriter, VectorWorkerStepKind,
};
use gymnasium_envs::{
    CART_POLE_ID, NativeCapability, NativeEnvCatalog, NativeRolloutChunking, NativeRolloutConfig,
    NativeRolloutRecorder, NativeVectorRolloutConfig, PENDULUM_ID,
};
use std::collections::BTreeMap;
use std::time::Duration;

#[test]
fn native_nonfinite_reward_is_preserved_by_recorder_and_rejected_by_jsonl() {
    use gymnasium_core::{Env, JsonlTrajectoryWriter, RecorderOptions, ScalarTrajectoryRecorder};
    use gymnasium_envs::{MountainCarContinuousConfig, MountainCarContinuousEnv};

    let mut env =
        MountainCarContinuousEnv::new(MountainCarContinuousConfig::default().with_seed(7)).unwrap();
    let reset = env.reset().unwrap();
    let mut recorder =
        ScalarTrajectoryRecorder::<MountainCarContinuousEnv>::new(RecorderOptions::default());
    recorder
        .record_reset(&reset.observation, &reset.info)
        .unwrap();
    let action = MountainCarContinuousEnv::action(f32::MAX).unwrap();
    let step = env.step(action.clone()).unwrap();
    assert_eq!(step.reward, f32::NEG_INFINITY);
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
    recorder
        .record_reset(&reset.observation, &reset.info)
        .unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new(
        "ieee-reward",
        "rs/classic_control/mountain_car_continuous",
    ));
    assert_eq!(
        *batch.episodes()[0].transitions()[0].reward(),
        f32::NEG_INFINITY
    );
    let error = JsonlTrajectoryWriter::new(Vec::new())
        .write_batch(&batch)
        .unwrap_err();
    assert!(matches!(error, GymnasiumError::ValueError(_)), "{error}");
    assert!(error.to_string().contains("non-finite"));
}

#[derive(Default)]
struct StreamingCapabilityWriter {
    writes: usize,
    episodes: usize,
    metadata: Vec<DatasetMetadata>,
    finished: bool,
}

impl<A> TrajectoryWriter<f32, A, f32> for StreamingCapabilityWriter {
    fn write_batch(&mut self, batch: &TrajectoryBatch<f32, A, f32>) -> GymnasiumResult<()> {
        self.writes += 1;
        self.episodes += batch.len();
        self.metadata.push(batch.metadata().clone());
        Ok(())
    }

    fn finish(&mut self) -> GymnasiumResult<()> {
        self.finished = true;
        Ok(())
    }
}

fn assert_parameter_provenance(metadata: &DatasetMetadata, expected: &str) {
    assert_eq!(
        metadata.tags().get("env_params").map(String::as_str),
        Some(expected)
    );
}

#[test]
fn parameter_provenance_materialized_scalar_and_vector_canonicalize_applied_overrides() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    // BTreeMap iteration applies `gravity` after alias `g`; the emitted tag must record
    // the winning value, in schema order, including an explicitly supplied default tau.
    let params = BTreeMap::from([
        ("g".to_string(), InfoValue::F64(3.0)),
        ("gravity".to_string(), InfoValue::I64(7)),
        ("masscart".to_string(), InfoValue::U64(2)),
        ("sutton_barto_reward".to_string(), InfoValue::U64(1)),
        ("tau".to_string(), InfoValue::F64(0.02)),
    ]);
    let expected = "gravity=7,mass_cart=2,sutton_barto_reward=true,tau=0.02";
    let scalar = recorder
        .record_rollout(
            NativeRolloutConfig::new(CART_POLE_ID, 1)
                .with_option("action", "discrete")
                .with_seed(7)
                .with_params_map(params.clone())
                .with_tag("source", "Rust caller"),
        )
        .unwrap();
    assert_parameter_provenance(scalar.trajectory_batch().metadata(), expected);
    assert_eq!(
        scalar.trajectory_batch().metadata().tags()["source"],
        "Rust caller"
    );
    let vector = recorder
        .record_vector_rollout(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 1)
                .with_option("action", "discrete")
                .with_seed(7)
                .with_params_map(params),
        )
        .unwrap();
    assert_parameter_provenance(vector.trajectory_batch().metadata(), expected);

    let params = BTreeMap::from([
        ("gravity".to_string(), InfoValue::F64(5.0)),
        ("dt".to_string(), InfoValue::F64(0.1)),
    ]);
    let scalar = recorder
        .record_continuous_rollout(
            NativeRolloutConfig::new(PENDULUM_ID, 1).with_params_map(params.clone()),
        )
        .unwrap();
    assert_parameter_provenance(scalar.trajectory_batch().metadata(), "gravity=5,dt=0.1");
    let vector = recorder
        .record_continuous_vector_rollout(
            NativeVectorRolloutConfig::new(PENDULUM_ID, 2, 1).with_params_map(params),
        )
        .unwrap();
    assert_parameter_provenance(vector.trajectory_batch().metadata(), "gravity=5,dt=0.1");
}

#[test]
fn parameter_provenance_streamed_scalar_and_vector_covers_empty_rollouts_and_every_chunk() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    let params = BTreeMap::from([("g".to_string(), InfoValue::F64(5.0))]);
    let mut writer = StreamingCapabilityWriter::default();
    recorder
        .record_rollout_to(
            NativeRolloutConfig::new(CART_POLE_ID, 0)
                .with_option("action", "discrete")
                .with_params_map(params.clone()),
            NativeRolloutChunking::new(1).unwrap(),
            &mut writer,
        )
        .unwrap();
    assert_eq!(writer.writes, 1);
    assert_parameter_provenance(&writer.metadata[0], "gravity=5");

    let mut writer = StreamingCapabilityWriter::default();
    recorder
        .record_vector_rollout_to_with_step_observer(
            NativeVectorRolloutConfig::new(CART_POLE_ID, 2, 500)
                .with_option("action", "discrete")
                .with_seed(11)
                .with_params_map(params.clone()),
            NativeRolloutChunking::new(1).unwrap(),
            &mut writer,
            |_, _| Ok(()),
        )
        .unwrap();
    assert!(writer.writes > 1);
    for metadata in &writer.metadata {
        assert_parameter_provenance(metadata, "gravity=5");
    }
    assert!(!writer.finished);

    let mut writer = StreamingCapabilityWriter::default();
    recorder
        .record_continuous_rollout_to_with_observer(
            NativeRolloutConfig::new(PENDULUM_ID, 0).with_params_map(params.clone()),
            NativeRolloutChunking::new(1).unwrap(),
            &mut writer,
            |_, _| Ok(()),
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(writer.writes, 1);
    assert_parameter_provenance(&writer.metadata[0], "gravity=5");

    let mut writer = StreamingCapabilityWriter::default();
    recorder
        .record_continuous_vector_rollout_to_with_observer(
            NativeVectorRolloutConfig::new(PENDULUM_ID, 2, 0).with_params_map(params),
            NativeRolloutChunking::new(1).unwrap(),
            &mut writer,
            |_, _| Ok(()),
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(writer.writes, 1);
    assert_parameter_provenance(&writer.metadata[0], "gravity=5");
    assert!(!writer.finished);
}

#[test]
fn parameter_provenance_empty_maps_replacements_and_matching_tags_remain_compatible() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    let base = NativeRolloutConfig::new(CART_POLE_ID, 0)
        .with_option("action", "discrete")
        .with_params_map(BTreeMap::from([(
            "gravity".to_string(),
            InfoValue::F64(5.0),
        )]));
    let replaced = recorder
        .record_rollout(base.clone().with_params_map(BTreeMap::new()))
        .unwrap();
    assert!(
        !replaced
            .trajectory_batch()
            .metadata()
            .tags()
            .contains_key("env_params")
    );
    let matched = recorder
        .record_rollout(
            base.with_tag("env_params", "earlier tag overwritten by the caller")
                .with_tag("env_params", "gravity=5"),
        )
        .unwrap();
    assert_parameter_provenance(matched.trajectory_batch().metadata(), "gravity=5");
    let empty_tag = recorder
        .record_rollout(
            NativeRolloutConfig::new(CART_POLE_ID, 0)
                .with_option("action", "discrete")
                .with_tag("env_params", ""),
        )
        .unwrap();
    assert_parameter_provenance(empty_tag.trajectory_batch().metadata(), "");
}

#[test]
fn parameter_provenance_conflicts_reject_before_recording_or_callbacks() {
    use std::cell::Cell;
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    for params in [
        BTreeMap::new(),
        BTreeMap::from([("gravity".to_string(), InfoValue::F64(5.0))]),
    ] {
        for id in [CART_POLE_ID, PENDULUM_ID] {
            let scalar = NativeRolloutConfig::new(id, 1)
                .with_params_map(params.clone())
                .with_tag("env_params", "gravity=99");
            let vector = NativeVectorRolloutConfig::new(id, 2, 1)
                .with_params_map(params.clone())
                .with_tag("env_params", "gravity=99");
            let error = if id == CART_POLE_ID {
                recorder.record_rollout(scalar.clone()).unwrap_err()
            } else {
                recorder
                    .record_continuous_rollout(scalar.clone())
                    .unwrap_err()
            };
            assert!(error.to_string().contains("env_params"), "{error}");
            let error = if id == CART_POLE_ID {
                recorder.record_vector_rollout(vector.clone()).unwrap_err()
            } else {
                recorder
                    .record_continuous_vector_rollout(vector.clone())
                    .unwrap_err()
            };
            assert!(error.to_string().contains("env_params"), "{error}");

            let callbacks = Cell::new(0);
            let mut writer = StreamingCapabilityWriter::default();
            let chunking = NativeRolloutChunking::new(1).unwrap();
            let error = if id == CART_POLE_ID {
                recorder
                    .record_rollout_to_with_observer(
                        scalar,
                        chunking,
                        &mut writer,
                        |_, _| {
                            callbacks.set(callbacks.get() + 1);
                            Ok(())
                        },
                        |_| {
                            callbacks.set(callbacks.get() + 1);
                            Ok(())
                        },
                    )
                    .unwrap_err()
            } else {
                recorder
                    .record_continuous_rollout_to_with_observer(
                        scalar,
                        chunking,
                        &mut writer,
                        |_, _| {
                            callbacks.set(callbacks.get() + 1);
                            Ok(())
                        },
                        |_| {
                            callbacks.set(callbacks.get() + 1);
                            Ok(())
                        },
                    )
                    .unwrap_err()
            };
            assert!(
                matches!(
                    error,
                    GymnasiumError::StreamedRolloutError {
                        chunks_written: 0,
                        ..
                    }
                ),
                "{error}"
            );
            assert!(error.to_string().contains("env_params"), "{error}");
            let chunking = NativeRolloutChunking::new(1).unwrap();
            let error = if id == CART_POLE_ID {
                recorder
                    .record_vector_rollout_to_with_observer(
                        vector,
                        chunking,
                        &mut writer,
                        |_, _| {
                            callbacks.set(callbacks.get() + 1);
                            Ok(())
                        },
                        |_| {
                            callbacks.set(callbacks.get() + 1);
                            Ok(())
                        },
                    )
                    .unwrap_err()
            } else {
                recorder
                    .record_continuous_vector_rollout_to_with_observer(
                        vector,
                        chunking,
                        &mut writer,
                        |_, _| {
                            callbacks.set(callbacks.get() + 1);
                            Ok(())
                        },
                        |_| {
                            callbacks.set(callbacks.get() + 1);
                            Ok(())
                        },
                    )
                    .unwrap_err()
            };
            assert!(
                matches!(
                    error,
                    GymnasiumError::StreamedRolloutError {
                        chunks_written: 0,
                        ..
                    }
                ),
                "{error}"
            );
            assert!(error.to_string().contains("env_params"), "{error}");
            assert_eq!(callbacks.get(), 0);
            assert_eq!(writer.writes, 0);
            assert!(!writer.finished);
        }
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
                .with_option("action", "discrete")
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
                .with_option("action", "discrete")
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
            NativeVectorRolloutConfig::new("rs/classic_control/cartpole", 2, 1)
                .with_option("action", "discrete")
                .with_seed(8),
        )
        .unwrap();

    let step = &rollout.steps()[0];
    assert_eq!(step.worker_steps().len(), 2);
    assert_eq!(step.worker_steps()[0].worker_index(), 0);
    assert_eq!(step.worker_steps()[1].worker_index(), 1);
    assert!(
        step.worker_steps()
            .iter()
            .all(|worker| worker.kind() == VectorWorkerStepKind::Transition)
    );
}

#[test]
#[cfg(feature = "dataset")]
fn native_dataset_smokes_cover_every_discrete_catalog_env() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    // Every discrete combination of every public row, recorded under its implementation ID.
    for variant in catalog.host_variants() {
        let descriptor = catalog
            .descriptor_with_options(variant.row_id(), variant.options())
            .unwrap();
        if descriptor.action_kind() != gymnasium_envs::NativeActionKind::Discrete {
            continue;
        }
        let env_id = variant.implementation_id();
        let scalar = recorder
            .record_rollout(
                NativeRolloutConfig::new(variant.row_id(), 2)
                    .with_options(variant.options().clone())
                    .with_seed(13)
                    .with_render_mode(RenderMode::Text)
                    .with_metadata_name(format!("{env_id}_scalar_dataset_smoke"))
                    .with_tag("source", "catalog_wide_dataset_smoke"),
            )
            .unwrap();
        assert_eq!(scalar.spec().id(), env_id);
        // A sampled action can legally end an episode at once (Block Tower topples or forfeits),
        // so only an episode that ended may be shorter than the requested two steps.
        let recorded = scalar.steps().len();
        let ended = scalar
            .steps()
            .last()
            .is_some_and(|step| step.terminated() || step.truncated());
        assert!(recorded == 2 || (recorded == 1 && ended), "{env_id}");
        assert_eq!(scalar.trajectory_batch().metadata().env_id(), env_id);
        assert_eq!(scalar.trajectory_batch().len(), 1);
        assert_eq!(
            scalar.trajectory_batch().episodes()[0].transitions().len(),
            recorded,
            "{env_id}",
        );

        let vector = recorder
            .record_vector_rollout(
                NativeVectorRolloutConfig::new(variant.row_id(), 2, 2)
                    .with_options(variant.options().clone())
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
        // Under next-step autoreset a lane that ended on the first step spends the second one
        // resetting, which records no transition.
        let first = &vector.steps()[0];
        let ended_lanes = first
            .terminations()
            .iter()
            .zip(first.truncations())
            .filter(|(terminated, truncated)| **terminated || **truncated)
            .count();
        let episodes = vector.trajectory_batch().episodes();
        assert_eq!(
            episodes
                .iter()
                .map(|episode| episode.transitions().len())
                .sum::<usize>(),
            4 - ended_lanes,
            "{env_id}",
        );
        if ended_lanes == 0 {
            assert_eq!(episodes.len(), 2, "{env_id}");
        }
    }
}

#[test]
#[cfg(feature = "dataset")]
fn typed_recording_doors_reject_the_other_action_family() {
    // Recording now works for both families, but each typed door still records one of them,
    // because the recorded action dtype is part of the returned type. Asking the discrete door
    // for a continuous row is a caller error, not a missing capability, and it must say so
    // rather than silently coercing the actions.
    let catalog = NativeEnvCatalog::new().unwrap();

    for env_id in catalog.continuous_ids() {
        // A row's default may resolve to an implementation with another ID.
        let implementation = catalog.spec(env_id).unwrap().id();
        let scalar_error = catalog
            .record_rollout(NativeRolloutConfig::new(env_id, 2))
            .unwrap_err();
        assert!(matches!(
            scalar_error,
            GymnasiumError::UnsupportedEnvironmentCapability {
                environment_id,
                capability: "discrete-action trajectory recording",
            } if environment_id == implementation
        ));

        let vector_error = catalog
            .record_vector_rollout(NativeVectorRolloutConfig::new(env_id, 2, 2))
            .unwrap_err();
        assert!(matches!(
            vector_error,
            GymnasiumError::UnsupportedEnvironmentCapability {
                environment_id,
                capability: "discrete-action vector trajectory recording",
            } if environment_id == implementation
        ));

        // ...and the continuous door records the same row without complaint.
        let scalar = catalog
            .record_continuous_rollout(NativeRolloutConfig::new(env_id, 2).with_seed(5))
            .unwrap_or_else(|error| panic!("{env_id} continuous scalar recording failed: {error}"));
        assert_eq!(scalar.spec().id(), implementation);
        assert_eq!(scalar.steps().len(), 2);

        let vector = catalog
            .record_continuous_vector_rollout(
                NativeVectorRolloutConfig::new(env_id, 2, 2).with_seed(6),
            )
            .unwrap_or_else(|error| panic!("{env_id} continuous vector recording failed: {error}"));
        assert_eq!(vector.spec().id(), implementation);
        assert_eq!(vector.num_envs(), 2);
    }

    for env_id in catalog.discrete_ids() {
        assert!(
            catalog
                .record_continuous_rollout(NativeRolloutConfig::new(env_id, 2))
                .is_err()
        );
        assert!(
            catalog
                .record_continuous_vector_rollout(NativeVectorRolloutConfig::new(env_id, 2, 2))
                .is_err()
        );
    }
}

#[test]
#[cfg(feature = "dataset")]
fn native_streaming_recording_capabilities_cover_every_catalog_id() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);

    for variant in catalog.host_variants() {
        let descriptor = catalog
            .descriptor_with_options(variant.row_id(), variant.options())
            .expect("every host variant has a descriptor");

        let id = descriptor.id();
        let capabilities = descriptor.capabilities();
        let mut scalar_writer = StreamingCapabilityWriter::default();
        let mut vector_writer = StreamingCapabilityWriter::default();

        // Both families advertise the same streaming capability and must actually stream. The
        // only difference is which typed entry point carries the row's action dtype.
        assert_eq!(
            capabilities.streaming_recording_scalar(),
            NativeCapability::Supported,
            "{id} scalar streaming capability"
        );
        assert_eq!(
            capabilities.streaming_recording_vector(),
            NativeCapability::Supported,
            "{id} vector streaming capability"
        );

        let continuous = descriptor.action_kind() == gymnasium_envs::NativeActionKind::Continuous;
        let (scalar, vector) = if continuous {
            let scalar = recorder
                .record_continuous_rollout_to_with_observer(
                    NativeRolloutConfig::new(id, 1)
                        .with_options(variant.options().clone())
                        .with_seed(31),
                    NativeRolloutChunking::new(1).unwrap(),
                    &mut scalar_writer,
                    |_observation, _text| Ok(()),
                    |_step| Ok(()),
                )
                .unwrap_or_else(|error| panic!("{id} scalar streaming failed: {error}"));
            let vector = recorder
                .record_continuous_vector_rollout_to_with_observer(
                    NativeVectorRolloutConfig::new(id, 2, 1)
                        .with_options(variant.options().clone())
                        .with_seed(37),
                    NativeRolloutChunking::new(1).unwrap(),
                    &mut vector_writer,
                    |_observations, _texts| Ok(()),
                    |_step| Ok(()),
                )
                .unwrap_or_else(|error| panic!("{id} vector streaming failed: {error}"));
            (scalar, vector)
        } else {
            let scalar = recorder
                .record_rollout_to(
                    NativeRolloutConfig::new(id, 1)
                        .with_options(variant.options().clone())
                        .with_seed(31),
                    NativeRolloutChunking::new(1).unwrap(),
                    &mut scalar_writer,
                )
                .unwrap_or_else(|error| panic!("{id} scalar streaming failed: {error}"));
            let vector = recorder
                .record_vector_rollout_to(
                    NativeVectorRolloutConfig::new(id, 2, 1)
                        .with_options(variant.options().clone())
                        .with_seed(37),
                    NativeRolloutChunking::new(1).unwrap(),
                    &mut vector_writer,
                )
                .unwrap_or_else(|error| panic!("{id} vector streaming failed: {error}"));
            (scalar, vector)
        };

        assert_eq!(scalar.spec().id(), id);
        assert_eq!(scalar.recorded_steps(), 1);
        assert_eq!(scalar.episodes_written(), 1);
        assert!(
            scalar_writer.writes > 0,
            "{id} scalar route wrote no chunks"
        );
        assert_eq!(scalar_writer.episodes, scalar.episodes_written());

        assert_eq!(vector.spec().id(), id);
        assert_eq!(vector.recorded_steps(), 1);
        assert_eq!(vector.episodes_written(), 2);
        assert!(
            vector_writer.writes > 0,
            "{id} vector route wrote no chunks"
        );
        assert_eq!(vector_writer.episodes, vector.episodes_written());
    }
}

#[test]
#[cfg(feature = "dataset")]
fn native_catalog_records_scalar_rollouts_without_callers_matching_env_ids() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let rollout = catalog
        .record_rollout(
            NativeRolloutConfig::new("rs/classic_control/cartpole", 2)
                .with_option("action", "discrete")
                .with_seed(4)
                .with_render_mode(RenderMode::Text)
                .with_metadata_name("native_catalog_rollout")
                .with_tag("source", "native_catalog_test"),
        )
        .unwrap();

    assert_eq!(rollout.spec().id(), CART_POLE_ID);
    assert_eq!(rollout.reset_observation().shape(), &[4]);
    assert_eq!(rollout.steps().len(), 2);
    assert!(
        rollout
            .steps()
            .iter()
            .all(|step| step.observation().shape() == [4]),
    );
    assert!(
        rollout
            .steps()
            .iter()
            .all(|step| step.render_text().contains("CartPole x=")),
    );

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
                .with_option("action", "discrete")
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
    assert!(
        rollout
            .reset_render_texts()
            .iter()
            .all(|text| text.contains("CartPole x=")),
    );
    assert_eq!(rollout.steps().len(), 3);
    assert!(
        rollout
            .steps()
            .iter()
            .all(|step| step.actions().shape() == [2, 1]),
    );
    assert!(
        rollout
            .steps()
            .iter()
            .all(|step| step.observations().shape() == [2, 4]),
    );
    assert!(rollout.steps().iter().all(|step| step.rewards().len() == 2),);
    assert!(
        rollout
            .steps()
            .iter()
            .all(|step| step.render_texts().len() == 2),
    );

    let batch = rollout.into_trajectory_batch();
    assert_eq!(batch.metadata().name(), "native_catalog_vector_rollout");
    assert_eq!(batch.metadata().env_id(), CART_POLE_ID);
    assert_eq!(
        batch.metadata().tags().get("source").unwrap(),
        "native_catalog_vector_test",
    );
    assert_eq!(batch.len(), 2);
    assert!(
        batch
            .episodes()
            .iter()
            .all(|episode| episode.transitions().len() == 3),
    );
}

#[test]
#[cfg(feature = "dataset")]
fn rollout_reports_publish_constructed_static_metadata() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let recorder = NativeRolloutRecorder::new(&catalog);
    let params = BTreeMap::from([
        ("dt".to_string(), InfoValue::F64(0.1)),
        ("max_speed".to_string(), InfoValue::F64(16.0)),
        ("max_torque".to_string(), InfoValue::F64(4.0)),
    ]);
    // Emitted f32 minimum at theta = pi, speed = 16 and torque = 4.
    let expected_min_reward = -35.48560333251953;

    let scalar_cfg = NativeRolloutConfig::new(PENDULUM_ID, 1).with_params_map(params.clone());
    let scalar = recorder
        .record_continuous_rollout(scalar_cfg.clone())
        .unwrap();
    assert_eq!(
        scalar.spec().decision_interval(),
        Some(Duration::from_millis(100))
    );
    assert_eq!(
        scalar.spec().reward_range().unwrap().min,
        Some(expected_min_reward)
    );

    let vector_cfg = NativeVectorRolloutConfig::new(PENDULUM_ID, 2, 1).with_params_map(params);
    let vector = recorder
        .record_continuous_vector_rollout(vector_cfg.clone())
        .unwrap();
    assert_eq!(
        vector.spec().decision_interval(),
        Some(Duration::from_millis(100))
    );
    assert_eq!(
        vector.spec().reward_range().unwrap().min,
        Some(expected_min_reward)
    );

    let mut scalar_writer = StreamingCapabilityWriter::default();
    let streamed_scalar = recorder
        .record_continuous_rollout_to_with_observer(
            scalar_cfg,
            NativeRolloutChunking::new(1).unwrap(),
            &mut scalar_writer,
            |_observation, _text| Ok(()),
            |_step| Ok(()),
        )
        .unwrap();
    assert_eq!(
        streamed_scalar.spec().decision_interval(),
        Some(Duration::from_millis(100))
    );
    assert_eq!(
        streamed_scalar.spec().reward_range().unwrap().min,
        Some(expected_min_reward)
    );

    let mut vector_writer = StreamingCapabilityWriter::default();
    let streamed_vector = recorder
        .record_continuous_vector_rollout_to_with_observer(
            vector_cfg,
            NativeRolloutChunking::new(1).unwrap(),
            &mut vector_writer,
            |_observations, _texts| Ok(()),
            |_step| Ok(()),
        )
        .unwrap();
    assert_eq!(
        streamed_vector.spec().decision_interval(),
        Some(Duration::from_millis(100))
    );
    assert_eq!(
        streamed_vector.spec().reward_range().unwrap().min,
        Some(expected_min_reward)
    );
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
                    .with_option("action", "discrete")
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
                    .with_option("action", "discrete")
                    .with_seed(8)
                    .with_render_mode(render_mode),
            )
            .unwrap()
    };

    let text = vector_for(RenderMode::Text);
    assert!(
        text.reset_render_texts()
            .iter()
            .all(|frame| frame.contains("CartPole x="))
    );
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
