//! Checks catalog identity and unavailable environment behavior.
#![cfg(feature = "ndarray")]

use std::collections::BTreeMap;
#[cfg(feature = "dataset")]
use std::io::Cursor;

#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::WgpuDevice;
use gymnasium_envs::{NativeEnvCatalog, NativeEnvConfig};

const RETIRED: &[&str] = &[
    "rs/meta/hidden_lander",
    "rs/control_suite/cartpole_balance",
    "rs/control_suite/cartpole_swingup",
    "rs/control_suite/acrobot_swingup",
    "rs/classic_control/mountain_car_continuous",
    "rs/physics/lander_continuous",
    "rs/maze/beacon",
    "rs/maze/keys",
    "rs/maze/recall",
    "rs/toy_text/frozen_lake",
    "rs/toy_text/cliff_walking",
];

#[test]
fn retired_ids_are_unknown_at_every_catalog_door() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for id in RETIRED {
        let expected = format!("Value error: Environment ID '{id}' not found in registry");
        let scalar = || NativeEnvConfig::new(*id);
        let vector = || gymnasium_envs::NativeVectorEnvConfig::new(*id, 2);
        let errors = [
            catalog.resolve(id, &BTreeMap::new()).err().unwrap(),
            catalog.options(id).err().unwrap(),
            catalog.variants(id).err().unwrap(),
            catalog.canonical_id(id).err().unwrap(),
            catalog.spec(id).err().unwrap(),
            catalog
                .spec_with_options(id, &BTreeMap::new())
                .err()
                .unwrap(),
            catalog.descriptor(id).err().unwrap(),
            catalog
                .descriptor_with_options(id, &BTreeMap::new())
                .err()
                .unwrap(),
            catalog.kind(id).err().unwrap(),
            catalog
                .kind_with_options(id, &BTreeMap::new())
                .err()
                .unwrap(),
            catalog
                .supports_batch_with_options(id, &BTreeMap::new())
                .err()
                .unwrap(),
            catalog.text_frames(id, 1, 7).err().unwrap(),
            gymnasium_envs::NativeTextPreview::render(
                &catalog,
                gymnasium_envs::NativeTextPreviewConfig::new(*id),
            )
            .err()
            .unwrap(),
            catalog.supports_batch(id).err().unwrap(),
            catalog.registry().spec(id).err().unwrap(),
            catalog.make(scalar()).err().unwrap(),
            catalog.make_discrete(scalar()).err().unwrap(),
            catalog.make_continuous(scalar()).err().unwrap(),
            catalog.make_family(scalar()).err().unwrap(),
            catalog.make_vector(vector()).err().unwrap(),
            catalog.make_discrete_vector(vector()).err().unwrap(),
            catalog.make_continuous_vector(vector()).err().unwrap(),
            catalog.make_family_vector(vector()).err().unwrap(),
            catalog.make_batch(vector()).err().unwrap(),
        ];
        #[cfg(feature = "cubecl-wgpu")]
        assert_eq!(
            catalog
                .make_resident_flappy(
                    &gymnasium_envs::NativeResidentEnvConfig::new(*id, 2, 7),
                    WgpuDevice::default(),
                )
                .err()
                .unwrap()
                .to_string(),
            expected
        );
        #[cfg(feature = "dataset")]
        {
            use gymnasium_envs::{NativeRolloutConfig, NativeVectorRolloutConfig};
            let scalar = || NativeRolloutConfig::new(*id, 2);
            let vector = || NativeVectorRolloutConfig::new(*id, 2, 2);
            for error in [
                catalog.record_rollout(scalar()).err().unwrap(),
                catalog.record_continuous_rollout(scalar()).err().unwrap(),
                catalog.record_vector_rollout(vector()).err().unwrap(),
                catalog
                    .record_continuous_vector_rollout(vector())
                    .err()
                    .unwrap(),
            ] {
                assert_eq!(error.to_string(), expected);
            }
            let recorder = gymnasium_envs::NativeRolloutRecorder::new(&catalog);
            let mut writer = gymnasium_core::JsonlTrajectoryWriter::new(Vec::new());
            let chunking = || gymnasium_envs::NativeRolloutChunking::new(1).unwrap();
            let errors = [
                recorder
                    .record_rollout_to(scalar(), chunking(), &mut writer)
                    .err()
                    .unwrap(),
                recorder
                    .record_rollout_to_with_observer(
                        scalar(),
                        chunking(),
                        &mut writer,
                        |_, _| Ok(()),
                        |_| Ok(()),
                    )
                    .err()
                    .unwrap(),
                recorder
                    .record_continuous_rollout_to_with_observer(
                        scalar(),
                        chunking(),
                        &mut writer,
                        |_, _| Ok(()),
                        |_| Ok(()),
                    )
                    .err()
                    .unwrap(),
                recorder
                    .record_vector_rollout_to(vector(), chunking(), &mut writer)
                    .err()
                    .unwrap(),
                recorder
                    .record_vector_rollout_to_with_step_observer(
                        vector(),
                        chunking(),
                        &mut writer,
                        |_, _| Ok(()),
                    )
                    .err()
                    .unwrap(),
                recorder
                    .record_vector_rollout_to_with_observer(
                        vector(),
                        chunking(),
                        &mut writer,
                        |_, _| Ok(()),
                        |_| Ok(()),
                    )
                    .err()
                    .unwrap(),
                recorder
                    .record_continuous_vector_rollout_to_with_observer(
                        vector(),
                        chunking(),
                        &mut writer,
                        |_, _| Ok(()),
                        |_| Ok(()),
                    )
                    .err()
                    .unwrap(),
            ];
            for error in errors {
                let gymnasium_core::GymnasiumError::StreamedRolloutError {
                    source,
                    chunks_written,
                } = error
                else {
                    panic!("expected streamed error")
                };
                assert_eq!(chunks_written, 0);
                assert_eq!(source.to_string(), expected);
            }
        }
        for error in errors {
            assert_eq!(error.to_string(), expected);
        }
    }
}

#[test]
fn continuous_cartpole_reports_its_public_row() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let row = "rs/classic_control/cart_pole";
    let expected = BTreeMap::from([
        ("action".into(), "continuous".into()),
        ("task".into(), "balance".into()),
    ]);
    assert_eq!(catalog.spec(row).unwrap().id(), row);
    assert_eq!(catalog.spec(row).unwrap().options(), &expected);
    assert_eq!(catalog.descriptor(row).unwrap().id(), row);
    let mut env = catalog.make_family(NativeEnvConfig::new(row)).unwrap();
    assert_eq!(env.env_id(), row);
    env.close().unwrap();
}

#[cfg(feature = "dataset")]
#[test]
fn nondefault_recording_identity_rebuilds_the_same_combination() {
    use gymnasium_core::{JsonlTrajectoryReader, JsonlTrajectoryWriter, TrajectoryBatch};
    use gymnasium_envs::NativeRolloutConfig;
    let catalog = NativeEnvCatalog::new().unwrap();
    for (row, option, value) in [
        ("rs/toy_text/grid_world", "map", "frozen_lake"),
        ("rs/classic_control/mountain_car", "action", "discrete"),
        ("rs/maze/maze", "task", "keys"),
    ] {
        let recorded = catalog
            .record_rollout(
                NativeRolloutConfig::new(row, 2)
                    .with_option(option, value)
                    .with_seed(7),
            )
            .unwrap();
        let batch = recorded.trajectory_batch();
        let expected = BTreeMap::from([(option.into(), value.into())]);
        assert_eq!(batch.metadata().env_id(), row);
        assert_eq!(batch.metadata().options(), &expected);
        let mut bytes = Vec::new();
        let mut writer = JsonlTrajectoryWriter::new(&mut bytes);
        writer.write_batch(batch).unwrap();
        writer.finish().unwrap();
        drop(writer);
        let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes));
        let decoded: TrajectoryBatch<f32, i64, f32> = reader.next_batch().unwrap().unwrap();
        assert_eq!(decoded.metadata().identity(), batch.metadata().identity());
        let metadata = decoded.metadata();
        let mut rebuilt = catalog
            .make_family(
                NativeEnvConfig::new(metadata.env_id()).with_options(metadata.options().clone()),
            )
            .unwrap();
        assert_eq!(rebuilt.spec().identity(), metadata.identity());
        assert_eq!(rebuilt.spec(), recorded.spec());
        rebuilt.close().unwrap();
    }
}

#[cfg(feature = "dataset")]
#[test]
fn hidden_lander_recording_rebuilds_with_its_public_identity() {
    use gymnasium_core::{Env, JsonlTrajectoryReader, JsonlTrajectoryWriter, TrajectoryBatch};
    use gymnasium_envs::NativeRolloutConfig;

    let catalog = NativeEnvCatalog::new().unwrap();
    let recorded = catalog
        .record_continuous_rollout(
            NativeRolloutConfig::new("rs/physics/lander", 2)
                .with_option("dynamics", "hidden")
                .with_seed(7),
        )
        .unwrap();
    let batch = recorded.trajectory_batch();
    assert_eq!(batch.metadata().env_id(), "rs/physics/lander");
    assert_eq!(
        batch.metadata().options(),
        &BTreeMap::from([
            ("action".into(), "continuous".into()),
            ("dynamics".into(), "hidden".into()),
        ])
    );
    let mut bytes = Vec::new();
    let mut writer = JsonlTrajectoryWriter::new(&mut bytes);
    writer.write_batch(batch).unwrap();
    writer.finish().unwrap();
    drop(writer);
    let mut reader = JsonlTrajectoryReader::new(Cursor::new(bytes));
    let decoded: TrajectoryBatch<f32, f32, f32> = reader.next_batch().unwrap().unwrap();
    assert_eq!(decoded.metadata().identity(), batch.metadata().identity());
    let mut rebuilt = catalog
        .make_continuous(
            NativeEnvConfig::new(decoded.metadata().env_id())
                .with_options(decoded.metadata().options().clone()),
        )
        .unwrap();
    assert_eq!(rebuilt.spec().identity(), decoded.metadata().identity());
    assert_eq!(rebuilt.spec(), recorded.spec());
    rebuilt.close().unwrap();
}

#[cfg(not(feature = "rapier"))]
#[test]
fn unavailable_declared_defaults_never_fall_back_at_registry_doors() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for id in ["rs/classic_control/acrobot", "rs/physics/lander"] {
        let expected = format!("Value error: Environment ID '{id}' not found in registry");
        assert_eq!(
            catalog
                .registry()
                .spec(id)
                .expect_err("unavailable default")
                .to_string(),
            expected
        );
        assert_eq!(
            catalog
                .registry()
                .make::<gymnasium_envs::AcrobotEnv>(id, gymnasium_envs::AcrobotConfig::default())
                .err()
                .unwrap()
                .to_string(),
            expected
        );
        assert!(!catalog.registry().contains(id));
        assert!(!catalog.registry().ids().contains(&id));
        for error in [
            catalog.spec(id).err().unwrap(),
            catalog.make_family(NativeEnvConfig::new(id)).err().unwrap(),
        ] {
            assert!(error.to_string().contains("rapier"), "{error}");
        }
    }
    let mut env = catalog
        .make_family(
            NativeEnvConfig::new("rs/classic_control/acrobot").with_option("action", "discrete"),
        )
        .unwrap();
    env.close().unwrap();
}

/// `EnvSpec::entry_point` is published (Python `env.spec` metadata), and the Rust rows derive it
/// from `std::any::type_name`, so these paths pin where the generic row types are defined.
#[test]
fn generic_row_entry_points_keep_their_published_paths() {
    let catalog = NativeEnvCatalog::new().expect("the native catalog builds");
    let cases = [
        (
            "rs/swarm/flocking",
            "gymnasium_envs::swarm::SwarmEnv<gymnasium_envs::swarm::flocking::Flocking>",
        ),
        (
            "rs/fields/wildfire",
            "gymnasium_envs::task_env::HostTaskEnv<gymnasium_envs::device_tasks::Device<gymnasium_envs::device_tasks::wildfire::Wildfire>>",
        ),
    ];
    for (id, expected) in cases {
        let spec = catalog
            .spec(id)
            .unwrap_or_else(|error| panic!("{id} is a catalog row: {error}"));
        assert_eq!(
            spec.entry_point(),
            expected,
            "published entry point of {id}"
        );
    }
}
