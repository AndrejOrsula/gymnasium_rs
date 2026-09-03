#![cfg(feature = "ndarray")]

//! Catalog-derived schema and capability conformance for all native registrations.

use gymnasium_core::{
    space::{BoxBounds, BoxSpace, DiscreteSpace},
    Env, RenderMode, RenderOutput, Space, TensorLike, VectorEnv, VectorResetOptions,
};
use gymnasium_envs::{
    NativeActionKind, NativeBoxBounds, NativeCapability, NativeEnvCatalog, NativeEnvConfig,
    NativeEnvDescriptor, NativeSpaceSchema, NativeVectorEnvConfig,
};

const WORKERS: usize = 2;

// Independent public-ID oracle. The matrix below is still descriptor-driven;
// this list only detects replacement or omission of a public registration
// while allowing the catalog to own its iteration order and family dispatch.
const EXPECTED_CATALOG_IDS: [&str; 6] = [
    "rs/classic_control/acrobot",
    "rs/classic_control/cart_pole",
    "rs/classic_control/mountain_car",
    "rs/classic_control/mountain_car_continuous",
    "rs/classic_control/pendulum",
    "rs/classic_control/point_mass",
];

fn discrete_batched_action_shape(space: &gymnasium_core::BatchSpace<DiscreteSpace>) -> &[usize] {
    <gymnasium_core::BatchSpace<DiscreteSpace> as Space<
        usize,
        gymnasium_envs::DiscreteAction,
    >>::shape(space)
}

fn batched_observation_shape(space: &gymnasium_core::BatchSpace<BoxSpace<f32>>) -> &[usize] {
    <gymnasium_core::BatchSpace<BoxSpace<f32>> as Space<f32, gymnasium_envs::Observation>>::shape(
        space,
    )
}

fn continuous_batched_action_shape(space: &gymnasium_core::BatchSpace<BoxSpace<f32>>) -> &[usize] {
    <gymnasium_core::BatchSpace<BoxSpace<f32>> as Space<
        f32,
        gymnasium_envs::ContinuousAction,
    >>::shape(space)
}

fn assert_box_schema(schema: NativeSpaceSchema, space: &BoxSpace<f32>, context: &str) {
    assert_eq!(schema.shape(), space.shape(), "{context} shape");
    match (schema.bounds().expect("box schema bounds"), space.bounds()) {
        (
            NativeBoxBounds::Identical { low, high },
            BoxBounds::Identical((actual_low, actual_high)),
        ) => assert_eq!((low, high), (*actual_low, *actual_high), "{context} bounds"),
        (NativeBoxBounds::Independent { bounds }, BoxBounds::Independent(actual)) => {
            assert_eq!(bounds, actual.as_slice(), "{context} bounds");
        }
        (expected, actual) => panic!("{context} bound layout mismatch: {expected:?} vs {actual:?}"),
    }
}

fn assert_render_output(output: RenderOutput, mode: &RenderMode, context: &str) {
    match mode {
        RenderMode::None => assert!(
            matches!(output, RenderOutput::None),
            "{context}: {output:?}"
        ),
        RenderMode::Text | RenderMode::Human => {
            let RenderOutput::Text(text) = output else {
                panic!("{context}: expected text output")
            };
            assert!(!text.is_empty(), "{context}: text output must not be empty");
        }
        RenderMode::Scene => {
            let RenderOutput::Scene(scene) = output else {
                panic!("{context}: expected scene output")
            };
            assert!(!scene.primitives.is_empty(), "{context}: scene is empty");
            assert!(
                scene.aspect_ratio.is_finite(),
                "{context}: scene aspect ratio"
            );
        }
        other => panic!("{context}: unsupported declared render mode {other}"),
    }
}

fn assert_scalar_render_conformance(
    catalog: &NativeEnvCatalog,
    descriptor: &NativeEnvDescriptor<'_>,
) {
    let id = descriptor.id();
    for mode in descriptor.capabilities().render_modes() {
        assert!(
            descriptor.capabilities().render_mode(mode).is_supported(),
            "{id} declares unsupported scalar render mode {mode}"
        );
        let cfg = NativeEnvConfig::new(id)
            .with_seed(23)
            .with_render_mode(mode.clone());
        let output = match descriptor.action_kind() {
            NativeActionKind::Discrete => {
                let mut env = catalog.make(cfg).unwrap_or_else(|error| {
                    panic!("{id} scalar mode {mode} construction failed: {error}")
                });
                env.reset().unwrap();
                let output = env.render().unwrap();
                env.close().unwrap();
                output
            }
            NativeActionKind::Continuous => {
                let mut env = catalog.make_continuous(cfg).unwrap_or_else(|error| {
                    panic!("{id} scalar mode {mode} construction failed: {error}")
                });
                env.reset().unwrap();
                let output = env.render().unwrap();
                env.close().unwrap();
                output
            }
            _ => panic!("{id} uses an unknown action family"),
        };
        assert_render_output(output, mode, &format!("{id} scalar mode {mode}"));
    }
}

fn assert_vector_render_conformance(
    catalog: &NativeEnvCatalog,
    descriptor: &NativeEnvDescriptor<'_>,
) {
    let id = descriptor.id();
    for mode in descriptor.capabilities().render_modes() {
        let cfg = NativeVectorEnvConfig::new(id, WORKERS)
            .with_seed(29)
            .with_render_mode(mode.clone());
        let outputs = match descriptor.action_kind() {
            NativeActionKind::Discrete => {
                let mut env = catalog.make_vector(cfg).unwrap_or_else(|error| {
                    panic!("{id} vector mode {mode} construction failed: {error}")
                });
                env.reset(VectorResetOptions::new()).unwrap();
                let outputs = env.render().unwrap();
                env.close().unwrap();
                outputs
            }
            NativeActionKind::Continuous => {
                let mut env = catalog.make_continuous_vector(cfg).unwrap_or_else(|error| {
                    panic!("{id} vector mode {mode} construction failed: {error}")
                });
                env.reset(VectorResetOptions::new()).unwrap();
                let outputs = env.render().unwrap();
                env.close().unwrap();
                outputs
            }
            _ => panic!("{id} uses an unknown action family"),
        };
        assert_eq!(
            outputs.len(),
            WORKERS,
            "{id} vector mode {mode} output count"
        );
        for (worker, output) in outputs.into_iter().enumerate() {
            assert_render_output(
                output,
                mode,
                &format!("{id} vector worker {worker} mode {mode}"),
            );
        }
    }
}

fn assert_scalar_conformance(catalog: &NativeEnvCatalog, descriptor: &NativeEnvDescriptor<'_>) {
    let id = descriptor.id();
    match descriptor.action_schema() {
        NativeSpaceSchema::Discrete { start, n, .. } => {
            let mut env = catalog
                .make(NativeEnvConfig::new(id).with_seed(17))
                .unwrap_or_else(|error| panic!("{id} scalar construction failed: {error}"));
            let action_space: &DiscreteSpace = env.action_space();
            assert_eq!(
                action_space.shape(),
                descriptor.action_schema().shape(),
                "{id} action shape"
            );
            assert_eq!(
                env.render_fps(),
                descriptor.capabilities().render_fps(),
                "{id} render FPS"
            );
            assert_eq!(
                descriptor
                    .action_schema()
                    .discrete_domain()
                    .expect("discrete schema domain")
                    .n(),
                n,
                "{id} action cardinality"
            );
            assert_eq!(action_space.start(), start, "{id} action start");
            assert_eq!(action_space.end(), start + n, "{id} action end");
            assert_eq!(
                descriptor.observation_schema().shape(),
                env.observation_space().shape()
            );
            assert_box_schema(
                descriptor.observation_schema(),
                env.observation_space(),
                &format!("{id} observation"),
            );
            let reset = env.reset().unwrap();
            assert!(
                env.observation_space().contains(&reset.observation),
                "{id} reset observation outside live observation space"
            );
            let action = env.discrete_action(start).unwrap();
            assert!(
                env.action_space().contains(&action),
                "{id} generated action outside live action space"
            );
            let step = env.step(action).unwrap();
            assert!(
                env.observation_space().contains(&step.observation),
                "{id} step observation outside live observation space"
            );
            env.close().unwrap();
        }
        NativeSpaceSchema::Box { .. } => {
            let mut env = catalog
                .make_continuous(NativeEnvConfig::new(id).with_seed(17))
                .unwrap_or_else(|error| panic!("{id} scalar construction failed: {error}"));
            assert_box_schema(
                descriptor.action_schema(),
                env.action_space(),
                &format!("{id} action"),
            );
            assert_eq!(
                env.render_fps(),
                descriptor.capabilities().render_fps(),
                "{id} render FPS"
            );
            assert_box_schema(
                descriptor.observation_schema(),
                env.observation_space(),
                &format!("{id} observation"),
            );
            let reset = env.reset().unwrap();
            assert!(
                env.observation_space().contains(&reset.observation),
                "{id} reset observation outside live observation space"
            );
            let action = env
                .continuous_action_values(vec![
                    0.0;
                    descriptor.action_schema().shape().iter().product()
                ])
                .unwrap();
            assert!(
                env.action_space().contains(&action),
                "{id} generated action outside live action space"
            );
            let step = env.step(action).unwrap();
            assert!(
                env.observation_space().contains(&step.observation),
                "{id} step observation outside live observation space"
            );
            env.close().unwrap();
        }
        _ => panic!("{id} uses an unknown action schema"),
    }
}

fn assert_vector_conformance(catalog: &NativeEnvCatalog, descriptor: &NativeEnvDescriptor<'_>) {
    let id = descriptor.id();
    match descriptor.action_kind() {
        NativeActionKind::Discrete => {
            let mut env = catalog
                .make_vector(NativeVectorEnvConfig::new(id, WORKERS).with_seed(19))
                .unwrap();
            let domain = descriptor
                .action_schema()
                .discrete_domain()
                .expect("discrete schema domain");
            let start = domain.start();
            let n = domain.n();
            assert_eq!(
                env.action_space().shape(),
                descriptor.action_schema().shape()
            );
            assert_eq!(
                env.observation_space().shape(),
                descriptor.observation_schema().shape()
            );
            assert_eq!(
                env.action_space().start(),
                start,
                "{id} vector action start"
            );
            assert_eq!(
                env.action_space().end(),
                start + n,
                "{id} vector action end"
            );
            assert_box_schema(
                descriptor.observation_schema(),
                env.observation_space(),
                &format!("{id} vector observation"),
            );
            assert_eq!(
                discrete_batched_action_shape(env.batched_action_space()),
                &[WORKERS, 1],
                "{id} batched action shape"
            );
            assert_eq!(
                batched_observation_shape(env.batched_observation_space()),
                &[WORKERS]
                    .into_iter()
                    .chain(descriptor.observation_schema().shape().iter().copied())
                    .collect::<Vec<_>>(),
                "{id} batched observation shape"
            );
            assert_eq!(
                env.render_fps(),
                descriptor.capabilities().render_fps(),
                "{id} vector render FPS"
            );
            let reset = env.reset(VectorResetOptions::new()).unwrap();
            assert!(
                env.batched_observation_space()
                    .contains(&reset.observations),
                "{id} batched reset observation outside live observation space"
            );
            let start = descriptor
                .action_schema()
                .discrete_domain()
                .expect("discrete schema domain")
                .start();
            let action = <gymnasium_envs::DiscreteAction as TensorLike<usize>>::from_shape_vec(
                &[WORKERS, 1],
                vec![start; WORKERS],
            )
            .unwrap();
            assert!(
                env.batched_action_space().contains(&action),
                "{id} generated batched action outside live action space"
            );
            let step = env.step(action).unwrap();
            assert!(
                env.batched_observation_space().contains(&step.observations),
                "{id} batched step observation outside live observation space"
            );
            env.close().unwrap();
        }
        NativeActionKind::Continuous => {
            let mut env = catalog
                .make_continuous_vector(NativeVectorEnvConfig::new(id, WORKERS).with_seed(19))
                .unwrap();
            assert_eq!(
                env.action_space().shape(),
                descriptor.action_schema().shape()
            );
            assert_eq!(
                env.observation_space().shape(),
                descriptor.observation_schema().shape()
            );
            assert_box_schema(
                descriptor.action_schema(),
                env.action_space(),
                &format!("{id} vector action"),
            );
            assert_box_schema(
                descriptor.observation_schema(),
                env.observation_space(),
                &format!("{id} vector observation"),
            );
            let mut expected_batched_action_shape = vec![WORKERS];
            expected_batched_action_shape.extend_from_slice(descriptor.action_schema().shape());
            let mut expected_batched_observation_shape = vec![WORKERS];
            expected_batched_observation_shape
                .extend_from_slice(descriptor.observation_schema().shape());
            assert_eq!(
                continuous_batched_action_shape(env.batched_action_space()),
                expected_batched_action_shape,
                "{id} batched action shape"
            );
            assert_eq!(
                batched_observation_shape(env.batched_observation_space()),
                expected_batched_observation_shape,
                "{id} batched observation shape"
            );
            assert_eq!(
                env.render_fps(),
                descriptor.capabilities().render_fps(),
                "{id} vector render FPS"
            );
            let reset = env.reset(VectorResetOptions::new()).unwrap();
            assert!(
                env.batched_observation_space()
                    .contains(&reset.observations),
                "{id} batched reset observation outside live observation space"
            );
            let action_elements = descriptor.action_schema().shape().iter().product::<usize>();
            let mut shape = vec![WORKERS];
            shape.extend_from_slice(descriptor.action_schema().shape());
            let action = <gymnasium_envs::ContinuousAction as TensorLike<f32>>::from_shape_vec(
                &shape,
                vec![0.0; WORKERS * action_elements],
            )
            .unwrap();
            assert!(
                env.batched_action_space().contains(&action),
                "{id} generated batched action outside live action space"
            );
            let step = env.step(action).unwrap();
            assert!(
                env.batched_observation_space().contains(&step.observations),
                "{id} batched step observation outside live observation space"
            );
            env.close().unwrap();
        }
        _ => panic!("{id} uses an unknown action family"),
    }
}

#[test]
fn every_catalog_descriptor_matches_live_scalar_and_vector_spaces() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let descriptors = catalog.descriptors().unwrap();
    let mut actual_ids = catalog.ids();
    actual_ids.sort_unstable();
    assert_eq!(actual_ids, EXPECTED_CATALOG_IDS.to_vec());
    assert_eq!(descriptors.len(), EXPECTED_CATALOG_IDS.len());
    for descriptor in descriptors {
        let schema_kind = match descriptor.action_schema() {
            NativeSpaceSchema::Discrete { .. } => NativeActionKind::Discrete,
            NativeSpaceSchema::Box { .. } => NativeActionKind::Continuous,
            _ => panic!("{} uses an unknown action schema", descriptor.id()),
        };
        assert_eq!(schema_kind, descriptor.action_kind());
        assert_scalar_conformance(&catalog, &descriptor);
        assert_vector_conformance(&catalog, &descriptor);
        assert_scalar_render_conformance(&catalog, &descriptor);
        assert_vector_render_conformance(&catalog, &descriptor);
    }
}

#[test]
fn every_catalog_descriptor_advertises_generic_host_capabilities() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for descriptor in catalog.descriptors().unwrap() {
        let capabilities = descriptor.capabilities();
        assert_eq!(
            capabilities.render_modes(),
            descriptor.spec().render_modes()
        );
        assert!(capabilities.render_mode(&RenderMode::None).is_supported());
        assert!(capabilities.render_mode(&RenderMode::Text).is_supported());
        assert!(capabilities
            .render_mode(&RenderMode::Other("ansi".to_string()))
            .is_supported());
        assert!(capabilities.render_mode(&RenderMode::Scene).is_supported());
        assert!(!capabilities.render_mode(&RenderMode::Image).is_supported());

        assert_eq!(capabilities.execution_scalar(), NativeCapability::Supported);
        assert_eq!(capabilities.execution_vector(), NativeCapability::Supported);
        assert!(capabilities.resident_execution().reason().is_some());

        match descriptor.action_kind() {
            NativeActionKind::Discrete => {
                assert_eq!(capabilities.preview_scalar(), NativeCapability::Supported);
                assert!(capabilities.preview_vector().reason().is_some());
            }
            NativeActionKind::Continuous => {
                assert!(capabilities.preview_scalar().reason().is_some());
                assert!(capabilities.preview_vector().reason().is_some());
            }
            _ => panic!("{} uses an unknown action family", descriptor.id()),
        }

        match descriptor.action_kind() {
            NativeActionKind::Discrete => {
                #[cfg(feature = "dataset")]
                assert_eq!(capabilities.recording_scalar(), NativeCapability::Supported);
                #[cfg(not(feature = "dataset"))]
                assert_eq!(
                    capabilities.recording_scalar().required_feature(),
                    Some("dataset"),
                );
                #[cfg(feature = "dataset")]
                assert_eq!(capabilities.recording_vector(), NativeCapability::Supported);
                #[cfg(not(feature = "dataset"))]
                assert_eq!(
                    capabilities.recording_vector().required_feature(),
                    Some("dataset"),
                );
                #[cfg(feature = "dataset")]
                assert_eq!(
                    capabilities.streaming_recording_scalar(),
                    NativeCapability::Supported
                );
                #[cfg(not(feature = "dataset"))]
                assert_eq!(
                    capabilities.streaming_recording_scalar().required_feature(),
                    Some("dataset"),
                );
                #[cfg(feature = "dataset")]
                assert_eq!(
                    capabilities.streaming_recording_vector(),
                    NativeCapability::Supported
                );
                #[cfg(not(feature = "dataset"))]
                assert_eq!(
                    capabilities.streaming_recording_vector().required_feature(),
                    Some("dataset"),
                );
            }
            NativeActionKind::Continuous => {
                assert!(capabilities.recording_scalar().reason().is_some());
                assert!(capabilities.recording_vector().reason().is_some());
                assert!(capabilities.streaming_recording_scalar().reason().is_some());
                assert!(capabilities.streaming_recording_vector().reason().is_some());
            }
            _ => panic!("{} uses an unknown action family", descriptor.id()),
        }
    }
}
