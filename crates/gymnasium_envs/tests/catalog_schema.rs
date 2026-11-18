//! Catalog-derived schema and capability conformance for all native registrations.
#![cfg(feature = "ndarray")]

use std::collections::BTreeMap;
#[cfg(feature = "rapier")]
use std::f32::consts as f32_consts;
use std::f64::consts as f64_consts;
use std::time::Duration;

use gymnasium_core::space::{BoxBounds, BoxSpace, DiscreteSpace};
use gymnasium_core::{
    BatchSpace, Env, GymnasiumError, InfoValue, RenderMode, RenderOutput, Space, TensorLike,
    VectorEnv, VectorResetOptions,
};
use gymnasium_envs::{
    ContinuousAction, DiscreteAction, NativeActionKind, NativeBoxBounds, NativeCapability,
    NativeEnvCatalog, NativeEnvConfig, NativeEnvDescriptor, NativeEnvVariant, NativeSpaceSchema,
    NativeVectorEnvConfig, Observation,
};

const WORKERS: usize = 2;

#[test]
fn lander_hidden_dynamics_is_a_closed_option() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let mut env = catalog
        .make_continuous(
            NativeEnvConfig::new("rs/physics/lander").with_option("dynamics", "hidden"),
        )
        .unwrap();
    assert_eq!(env.spec().id(), "rs/physics/lander");
    assert_eq!(
        env.spec().options(),
        &BTreeMap::from([
            ("action".to_owned(), "continuous".to_owned()),
            ("dynamics".to_owned(), "hidden".to_owned()),
        ])
    );
    assert_eq!(env.action_space().shape(), &[2]);
    assert_eq!(env.observation_space().shape(), &[7]);
    assert_identical_bounds(env.action_space(), (-1.0, 1.0), "hidden lander action");
    assert_identical_bounds(
        env.observation_space(),
        (-1.0, 1.0),
        "hidden lander observation",
    );
    assert_eq!(env.spec().max_episode_steps(), Some(500));
    env.reset().unwrap();
    let variant = catalog
        .resolve("rs/physics/lander", env.spec().options())
        .unwrap();
    let descriptor = catalog
        .descriptor_with_options(variant.row_id(), variant.options())
        .unwrap();
    assert_scalar_conformance(&catalog, &variant, &descriptor);
    assert_vector_conformance(&catalog, &variant, &descriptor);
    assert_scalar_render_conformance(&catalog, &variant, &descriptor);
    assert_vector_render_conformance(&catalog, &variant, &descriptor);
    let batch = catalog.make_batch(vector_config(&variant)).unwrap();
    assert_eq!(batch.spec().identity(), env.spec().identity());
    let invalid = catalog
        .resolve(
            "rs/physics/lander",
            &BTreeMap::from([
                ("action".to_owned(), "discrete".to_owned()),
                ("dynamics".to_owned(), "hidden".to_owned()),
            ]),
        )
        .unwrap_err()
        .to_string();
    assert!(invalid.contains("legal combinations"), "{invalid}");
    for combination in [
        "action=continuous,dynamics=fixed",
        "action=discrete,dynamics=fixed",
        "action=continuous,dynamics=hidden",
    ] {
        assert!(invalid.contains(combination), "{invalid}");
    }
    assert!(
        catalog
            .resolve("rs/meta/hidden_lander", &BTreeMap::new())
            .is_err()
    );
    #[cfg(not(feature = "rapier"))]
    {
        assert!(!catalog.ids().contains(&"rs/physics/lander"));
        let error = catalog
            .resolve("rs/physics/lander", &BTreeMap::new())
            .unwrap_err();
        assert!(error.to_string().contains("`rapier`"));
    }
}

/// The options selecting a merged row's Gymnasium-exact discrete form.
fn discrete() -> BTreeMap<String, String> {
    BTreeMap::from([("action".to_owned(), "discrete".to_owned())])
}

// Independent public-ID oracle. The matrix below is still descriptor-driven;
// this list only detects replacement or omission of a public registration
// while allowing the catalog to own its iteration order and family dispatch.
const EXPECTED_CATALOG_IDS: [&str; 28] = [
    "rs/fields/cell_garden",
    "rs/fields/echo_locate",
    "rs/fields/fluid_herding",
    "rs/fields/pattern_sculpting",
    "rs/fields/wildfire",
    "rs/maze/maze",
    "rs/swarm/shepherd",
    "rs/arcade/air_hockey",
    "rs/arcade/paddle_ball",
    "rs/arcade/volleyball",
    "rs/board_games/block_tower",
    "rs/board_games/four_in_a_row",
    "rs/board_games/reversi",
    "rs/classic_control/ball_beam",
    "rs/classic_control/cart_pole",
    "rs/classic_control/flappy",
    "rs/classic_control/furuta_pendulum",
    "rs/classic_control/mountain_car",
    "rs/classic_control/pendulum",
    "rs/classic_control/point_mass",
    "rs/classic_control/quadrotor_2d",
    "rs/combinatorial/knapsack",
    "rs/combinatorial/tsp",
    "rs/swarm/flocking",
    "rs/swarm/target_tracking",
    "rs/toy_text/blackjack",
    "rs/toy_text/grid_world",
    "rs/toy_text/taxi",
];

#[cfg(feature = "rapier3d")]
const EXPECTED_RAPIER3D_CATALOG_IDS: [&str; 2] = ["rs/physics/ant", "rs/physics/humanoid"];

#[cfg(feature = "rapier")]
const EXPECTED_RAPIER_CATALOG_IDS: [&str; 9] = [
    "rs/classic_control/acrobot",
    "rs/control_suite/finger_spin",
    "rs/physics/half_cheetah",
    "rs/physics/hopper",
    "rs/physics/lander",
    "rs/physics/pusher",
    "rs/physics/reacher",
    "rs/physics/swimmer",
    "rs/physics/walker2d",
];

// Catalog rows with a lane-batch implementation. The articulated rows (Rapier worlds or the
// analytic chain solver) own a simulation per environment and support scalar/vector
// construction only.
const EXPECTED_BATCH_IDS: [&str; 28] = [
    "rs/fields/cell_garden",
    "rs/fields/echo_locate",
    "rs/fields/fluid_herding",
    "rs/fields/pattern_sculpting",
    "rs/fields/wildfire",
    "rs/maze/maze",
    "rs/swarm/shepherd",
    "rs/arcade/air_hockey",
    "rs/arcade/paddle_ball",
    "rs/arcade/volleyball",
    "rs/board_games/block_tower",
    "rs/board_games/four_in_a_row",
    "rs/board_games/reversi",
    "rs/classic_control/ball_beam",
    "rs/classic_control/cart_pole",
    "rs/classic_control/flappy",
    "rs/classic_control/furuta_pendulum",
    "rs/classic_control/mountain_car",
    "rs/classic_control/pendulum",
    "rs/classic_control/point_mass",
    "rs/classic_control/quadrotor_2d",
    "rs/combinatorial/knapsack",
    "rs/combinatorial/tsp",
    "rs/swarm/flocking",
    "rs/swarm/target_tracking",
    "rs/toy_text/blackjack",
    "rs/toy_text/grid_world",
    "rs/toy_text/taxi",
];

fn discrete_batched_action_shape(space: &BatchSpace<DiscreteSpace>) -> &[usize] {
    <BatchSpace<DiscreteSpace> as Space<usize, DiscreteAction>>::shape(space)
}

fn batched_observation_shape(space: &BatchSpace<BoxSpace<f32>>) -> &[usize] {
    <BatchSpace<BoxSpace<f32>> as Space<f32, Observation>>::shape(space)
}

fn continuous_batched_action_shape(space: &BatchSpace<BoxSpace<f32>>) -> &[usize] {
    <BatchSpace<BoxSpace<f32>> as Space<f32, ContinuousAction>>::shape(space)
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

fn assert_independent_bounds(space: &BoxSpace<f32>, expected: &[(f32, f32)], context: &str) {
    match space.bounds() {
        BoxBounds::Independent(actual) => {
            assert_eq!(actual.as_slice(), expected, "{context} bounds");
        }
        other @ BoxBounds::Identical(_) => {
            panic!("{context} expected independent bounds, got {other:?}")
        }
    }
}

fn assert_identical_bounds(space: &BoxSpace<f32>, expected: (f32, f32), context: &str) {
    match space.bounds() {
        BoxBounds::Identical(actual) => assert_eq!(*actual, expected, "{context} bounds"),
        other @ BoxBounds::Independent(_) => {
            panic!("{context} expected identical bounds, got {other:?}")
        }
    }
}

fn assert_discrete_schema(schema: NativeSpaceSchema, expected_n: usize, context: &str) {
    match schema {
        NativeSpaceSchema::Discrete { shape, start, n } => {
            assert_eq!(shape, &[1], "{context} shape");
            assert_eq!(start, 0, "{context} start");
            assert_eq!(n, expected_n, "{context} cardinality");
        }
        other => panic!("{context} expected discrete schema, got {other:?}"),
    }
}

fn assert_box_schema_bounds(
    schema: NativeSpaceSchema,
    expected_shape: &[usize],
    expected_bounds: NativeBoxBounds,
    context: &str,
) {
    let NativeSpaceSchema::Box { shape, bounds } = schema else {
        panic!("{context} expected box schema, got {schema:?}");
    };
    assert_eq!(shape, expected_shape, "{context} shape");
    assert_eq!(bounds, expected_bounds, "{context} bounds");
}

fn assert_render_output(
    output: RenderOutput,
    mode: &RenderMode,
    expected_background: Option<[u8; 3]>,
    context: &str,
) {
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
        RenderMode::Image => {
            let RenderOutput::RgbArray {
                data,
                width,
                height,
            } = output
            else {
                panic!("{context}: expected RGB output")
            };
            assert!(width > 0 && height > 0, "{context}: empty image dimensions");
            assert_eq!(data.len(), width * height * 3, "{context}: RGB byte count");
            assert!(
                data.as_chunks::<3>()
                    .0
                    .iter()
                    .any(|&pixel| pixel != [0, 0, 0]),
                "{context}: blank image"
            );
            if let Some(background) = expected_background {
                assert!(
                    data.as_chunks::<3>().0.contains(&background),
                    "{context}: missing expected background {background:?}"
                );
            }
        }
        other @ RenderMode::Other(_) => {
            panic!("{context}: unsupported declared render mode {other}")
        }
    }
}

/// The scalar config that builds `variant`: its row and its complete option combination.
fn scalar_config(variant: &NativeEnvVariant) -> NativeEnvConfig {
    NativeEnvConfig::new(variant.row_id()).with_options(variant.options().clone())
}

/// The vector config that builds `variant` with [`WORKERS`] lanes.
fn vector_config(variant: &NativeEnvVariant) -> NativeVectorEnvConfig {
    NativeVectorEnvConfig::new(variant.row_id(), WORKERS).with_options(variant.options().clone())
}

/// Every implementation the catalog builds on the host: each public row's every variant with
/// that variant's descriptor.
fn host_variants(catalog: &NativeEnvCatalog) -> Vec<(NativeEnvVariant, NativeEnvDescriptor<'_>)> {
    catalog
        .host_variants()
        .into_iter()
        .map(|variant| {
            let descriptor = catalog
                .descriptor_with_options(variant.row_id(), variant.options())
                .unwrap();
            (variant, descriptor)
        })
        .collect()
}

fn assert_scalar_render_conformance(
    catalog: &NativeEnvCatalog,
    variant: &NativeEnvVariant,
    descriptor: &NativeEnvDescriptor<'_>,
) {
    let id = descriptor.id();
    for mode in descriptor.capabilities().render_modes() {
        assert!(
            descriptor.capabilities().render_mode(mode).is_supported(),
            "{id} declares unsupported scalar render mode {mode}"
        );
        let cfg = scalar_config(variant)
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
        assert_render_output(
            output,
            mode,
            expected_render_background(id, variant.options()),
            &format!("{id} scalar mode {mode}"),
        );
    }
}

fn assert_vector_render_conformance(
    catalog: &NativeEnvCatalog,
    variant: &NativeEnvVariant,
    descriptor: &NativeEnvDescriptor<'_>,
) {
    let id = descriptor.id();
    for mode in descriptor.capabilities().render_modes() {
        let cfg = vector_config(variant)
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
                expected_render_background(id, variant.options()),
                &format!("{id} vector worker {worker} mode {mode}"),
            );
        }
    }
}

/// The colour a row's frame must contain: its letterbox or its own painted background. The
/// device-task rows paint every pixel from their state (a raycast view or a field), so they have
/// no fixed background.
fn expected_render_background(id: &str, options: &BTreeMap<String, String>) -> Option<[u8; 3]> {
    match id {
        "rs/physics/pusher" => Some([24, 30, 42]),
        "rs/arcade/volleyball" => Some([22, 30, 48]),
        "rs/arcade/air_hockey" => Some([236, 242, 248]),
        "rs/arcade/paddle_ball" => Some([16, 20, 26]),
        "rs/fields/echo_locate" => Some([12, 16, 28]),
        "rs/swarm/shepherd" => Some([70, 120, 60]),
        "rs/physics/lander"
            if options
                .get("dynamics")
                .is_some_and(|value| value == "hidden") =>
        {
            Some([10, 12, 30])
        }
        _ if id.starts_with("rs/maze/") || id.starts_with("rs/fields/") => None,
        _ => Some([0, 0, 0]),
    }
}

fn assert_scalar_conformance(
    catalog: &NativeEnvCatalog,
    variant: &NativeEnvVariant,
    descriptor: &NativeEnvDescriptor<'_>,
) {
    let id = descriptor.id();
    match descriptor.action_schema() {
        NativeSpaceSchema::Discrete { start, n, .. } => {
            let mut env = catalog
                .make(scalar_config(variant).with_seed(17))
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
                .make_continuous(scalar_config(variant).with_seed(17))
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

fn assert_vector_conformance(
    catalog: &NativeEnvCatalog,
    variant: &NativeEnvVariant,
    descriptor: &NativeEnvDescriptor<'_>,
) {
    let id = descriptor.id();
    match descriptor.action_kind() {
        NativeActionKind::Discrete => {
            let mut env = catalog
                .make_vector(vector_config(variant).with_seed(19))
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
            let mut expected_shape = vec![WORKERS];
            expected_shape.extend_from_slice(descriptor.observation_schema().shape());
            assert_eq!(
                batched_observation_shape(env.batched_observation_space()),
                &expected_shape,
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
            let action = <DiscreteAction as TensorLike<usize>>::from_shape_vec(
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
                .make_continuous_vector(vector_config(variant).with_seed(19))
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
            let action = <ContinuousAction as TensorLike<f32>>::from_shape_vec(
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
    // Conformance is asserted by constructing each environment, so this walks the rows the
    // catalog can construct. Resident-only rows are covered by the discovery test below.
    let descriptors = catalog.host_descriptors().unwrap();
    let mut actual_ids = catalog.ids();
    actual_ids.sort_unstable();
    let mut expected_ids = EXPECTED_CATALOG_IDS.to_vec();
    #[cfg(feature = "rapier")]
    expected_ids.extend(EXPECTED_RAPIER_CATALOG_IDS);
    #[cfg(feature = "rapier3d")]
    expected_ids.extend(EXPECTED_RAPIER3D_CATALOG_IDS);
    expected_ids.sort_unstable();
    assert_eq!(actual_ids, expected_ids);
    assert_eq!(descriptors.len(), expected_ids.len());
    // Conformance covers every implementation, so each row's every variant, not only defaults.
    for (variant, descriptor) in host_variants(&catalog) {
        let schema_kind = match descriptor.action_schema() {
            NativeSpaceSchema::Discrete { .. } => NativeActionKind::Discrete,
            NativeSpaceSchema::Box { .. } => NativeActionKind::Continuous,
            _ => panic!("{} uses an unknown action schema", descriptor.id()),
        };
        assert_eq!(schema_kind, descriptor.action_kind());
        assert_scalar_conformance(&catalog, &variant, &descriptor);
        assert_vector_conformance(&catalog, &variant, &descriptor);
        assert_scalar_render_conformance(&catalog, &variant, &descriptor);
        assert_vector_render_conformance(&catalog, &variant, &descriptor);
    }
}

#[test]
fn added_catalog_rows_publish_independently_pinned_space_schemas() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for ((id, options), action_n, observation_shape, observation_bounds) in [
        (
            ("rs/toy_text/grid_world", &[("map", "frozen_lake")][..]),
            4,
            &[16][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
        (
            ("rs/toy_text/grid_world", &[("map", "cliff_walking")][..]),
            4,
            &[1][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 47.0,
            },
        ),
        (
            ("rs/toy_text/taxi", &[][..]),
            6,
            &[4][..],
            NativeBoxBounds::Independent {
                bounds: &[(0.0, 4.0), (0.0, 4.0), (0.0, 4.0), (0.0, 3.0)],
            },
        ),
        (
            ("rs/toy_text/blackjack", &[][..]),
            2,
            &[3][..],
            NativeBoxBounds::Independent {
                bounds: &[(0.0, 32.0), (1.0, 10.0), (0.0, 1.0)],
            },
        ),
        (
            ("rs/toy_text/grid_world", &[][..]),
            4,
            &[5, 5, 5][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
        (
            ("rs/arcade/volleyball", &[][..]),
            6,
            &[12][..],
            NativeBoxBounds::Identical {
                low: f32::NEG_INFINITY,
                high: f32::INFINITY,
            },
        ),
        (
            ("rs/arcade/paddle_ball", &[][..]),
            3,
            &[11][..],
            NativeBoxBounds::Identical {
                low: -1.0,
                high: 1.0,
            },
        ),
        (
            ("rs/maze/maze", &[("task", "beacon")][..]),
            3,
            &[3, 32, 32][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
        (
            ("rs/maze/maze", &[("task", "keys")][..]),
            3,
            &[3, 32, 32][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
        (
            ("rs/maze/maze", &[("task", "recall")][..]),
            3,
            &[3, 32, 32][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
        (
            ("rs/fields/wildfire", &[][..]),
            5,
            &[3, 32, 32][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
        (
            ("rs/fields/cell_garden", &[][..]),
            6,
            &[3, 32, 32][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
        (
            ("rs/board_games/block_tower", &[][..]),
            108,
            &[505][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
        (
            ("rs/board_games/four_in_a_row", &[][..]),
            7,
            &[91][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
        (
            ("rs/board_games/reversi", &[][..]),
            65,
            &[193][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
        (
            ("rs/combinatorial/tsp", &[][..]),
            20,
            &[100][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
        (
            ("rs/combinatorial/knapsack", &[][..]),
            30,
            &[122][..],
            NativeBoxBounds::Identical {
                low: 0.0,
                high: 1.0,
            },
        ),
    ] {
        let options = options
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        let descriptor = catalog.descriptor_with_options(id, &options).unwrap();
        assert_discrete_schema(
            descriptor.action_schema(),
            action_n,
            &format!("{id} action"),
        );
        assert_box_schema_bounds(
            descriptor.observation_schema(),
            observation_shape,
            observation_bounds,
            &format!("{id} observation"),
        );
    }

    for (id, agents, features) in [
        ("rs/swarm/flocking", 64, 34),
        ("rs/swarm/target_tracking", 16, 36),
    ] {
        let descriptor = catalog.descriptor(id).unwrap();
        let unit = NativeBoxBounds::Identical {
            low: -1.0,
            high: 1.0,
        };
        assert_box_schema_bounds(
            descriptor.action_schema(),
            &[agents, 2],
            unit,
            &format!("{id} action"),
        );
        assert_box_schema_bounds(
            descriptor.observation_schema(),
            &[agents, features],
            unit,
            &format!("{id} observation"),
        );
    }

    let air_hockey = catalog.descriptor("rs/arcade/air_hockey").unwrap();
    let unit = NativeBoxBounds::Identical {
        low: -1.0,
        high: 1.0,
    };
    assert_box_schema_bounds(air_hockey.action_schema(), &[2], unit, "AirHockey action");
    assert_box_schema_bounds(
        air_hockey.observation_schema(),
        &[15],
        unit,
        "AirHockey observation",
    );
    for (id, action, observation, (low, high)) in [
        (
            "rs/fields/fluid_herding",
            4,
            &[3, 32, 32][..],
            (0.0_f32, 1.0_f32),
        ),
        (
            "rs/fields/pattern_sculpting",
            3,
            &[3, 32, 32][..],
            (0.0_f32, 1.0_f32),
        ),
        ("rs/fields/echo_locate", 3, &[35][..], (-1.0_f32, 1.0_f32)),
        ("rs/swarm/shepherd", 2, &[103][..], (-1.0_f32, 1.0_f32)),
    ] {
        let descriptor = catalog.descriptor(id).unwrap();
        assert_box_schema_bounds(
            descriptor.action_schema(),
            &[action],
            unit,
            &format!("{id} action"),
        );
        assert_box_schema_bounds(
            descriptor.observation_schema(),
            observation,
            NativeBoxBounds::Identical { low, high },
            &format!("{id} observation"),
        );
    }

    let independent = |id: &str,
                       action: (&[usize], NativeBoxBounds),
                       observation: (&[usize], NativeBoxBounds)| {
        let descriptor = catalog.descriptor(id).unwrap();
        assert_box_schema_bounds(
            descriptor.action_schema(),
            action.0,
            action.1,
            &format!("{id} action"),
        );
        assert_box_schema_bounds(
            descriptor.observation_schema(),
            observation.0,
            observation.1,
            &format!("{id} observation"),
        );
    };
    let unit_action = NativeBoxBounds::Identical {
        low: -1.0,
        high: 1.0,
    };
    independent(
        "rs/classic_control/ball_beam",
        (&[1], unit_action),
        (
            &[5],
            NativeBoxBounds::Independent {
                bounds: &[
                    (-1.0, 1.0),
                    (-5.0, 5.0),
                    (-0.3, 0.3),
                    (-8.0, 8.0),
                    (-0.5, 0.5),
                ],
            },
        ),
    );
    independent(
        "rs/classic_control/furuta_pendulum",
        (&[1], unit_action),
        (
            &[6],
            NativeBoxBounds::Independent {
                bounds: &[
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-30.0, 30.0),
                    (-40.0, 40.0),
                ],
            },
        ),
    );
    independent(
        "rs/classic_control/quadrotor_2d",
        (&[2], unit_action),
        (
            &[9],
            NativeBoxBounds::Independent {
                bounds: &[
                    (-4.0, 4.0),
                    (-3.0, 6.0),
                    (-10.0, 10.0),
                    (-10.0, 10.0),
                    (-1.0, 1.0),
                    (-1.0, 1.0),
                    (-20.0, 20.0),
                    (-2.0, 2.0),
                    (0.0, 3.0),
                ],
            },
        ),
    );

    #[cfg(feature = "rapier")]
    {
        let lander_bounds = NativeBoxBounds::Independent {
            bounds: &[
                (f32::NEG_INFINITY, f32::INFINITY),
                (f32::NEG_INFINITY, f32::INFINITY),
                (f32::NEG_INFINITY, f32::INFINITY),
                (f32::NEG_INFINITY, f32::INFINITY),
                (-1.0, 1.0),
                (-1.0, 1.0),
                (f32::NEG_INFINITY, f32::INFINITY),
                (0.0, 1.0),
                (0.0, 1.0),
            ],
        };
        let lander = catalog
            .descriptor_with_options("rs/physics/lander", &discrete())
            .unwrap();
        assert_discrete_schema(lander.action_schema(), 4, "Lander action");
        assert_box_schema_bounds(
            lander.observation_schema(),
            &[9],
            lander_bounds,
            "Lander observation",
        );
        let lander_continuous = catalog.descriptor("rs/physics/lander").unwrap();
        assert_box_schema_bounds(
            lander_continuous.action_schema(),
            &[2],
            NativeBoxBounds::Independent {
                bounds: &[(0.0, 1.0), (-1.0, 1.0)],
            },
            "LanderContinuous action",
        );
        assert_box_schema_bounds(
            lander_continuous.observation_schema(),
            &[9],
            lander_bounds,
            "LanderContinuous observation",
        );

        let reacher = catalog.descriptor("rs/physics/reacher").unwrap();
        assert_box_schema_bounds(
            reacher.action_schema(),
            &[2],
            NativeBoxBounds::Identical {
                low: -1.0,
                high: 1.0,
            },
            "Reacher action",
        );
        assert_box_schema_bounds(
            reacher.observation_schema(),
            &[14],
            NativeBoxBounds::Independent {
                bounds: &[
                    (-2.0, 2.0),
                    (-2.0, 2.0),
                    (-f32_consts::PI, f32_consts::PI),
                    (-1.0e6, 1.0e6),
                    (-1.0e6, 1.0e6),
                    (-1.0e6, 1.0e6),
                    (-2.0, 2.0),
                    (-2.0, 2.0),
                    (-f32_consts::PI, f32_consts::PI),
                    (-1.0e6, 1.0e6),
                    (-1.0e6, 1.0e6),
                    (-1.0e6, 1.0e6),
                    (-0.75, 0.75),
                    (-0.75, 0.75),
                ],
            },
            "Reacher observation",
        );

        let pusher = catalog.descriptor("rs/physics/pusher").unwrap();
        assert_box_schema_bounds(
            pusher.action_schema(),
            &[2],
            NativeBoxBounds::Identical {
                low: -1.0,
                high: 1.0,
            },
            "Pusher action",
        );
        assert_box_schema_bounds(
            pusher.observation_schema(),
            &[10],
            NativeBoxBounds::Independent {
                bounds: &[
                    (-5.0, 5.0),
                    (-5.0, 5.0),
                    (f32::NEG_INFINITY, f32::INFINITY),
                    (f32::NEG_INFINITY, f32::INFINITY),
                    (-5.0, 5.0),
                    (-5.0, 5.0),
                    (f32::NEG_INFINITY, f32::INFINITY),
                    (f32::NEG_INFINITY, f32::INFINITY),
                    (-5.0, 5.0),
                    (-5.0, 5.0),
                ],
            },
            "Pusher observation",
        );
    }
}

#[test]
fn custom_catalog_instances_publish_instance_spec_metadata() {
    let catalog = NativeEnvCatalog::new().unwrap();

    // Static fields are construction-only because they define spaces or timing. The catalog
    // forwards them into the typed constructor for every action family, and the erased handle
    // publishes metadata derived from that same instance. Descriptor metadata remains the
    // registration default used for discovery and render preflight.
    let mut cart_pole = catalog
        .make_discrete(
            NativeEnvConfig::new("rs/classic_control/cart_pole")
                .with_option("action", "discrete")
                .with_params_map(BTreeMap::from([
                    ("tau".to_string(), InfoValue::F64(0.04)),
                    ("x_threshold".to_string(), InfoValue::F64(3.0)),
                    ("theta_threshold_radians".to_string(), InfoValue::F64(0.5)),
                    ("reset_low".to_string(), InfoValue::F64(-0.08)),
                    ("reset_high".to_string(), InfoValue::F64(0.08)),
                ])),
        )
        .unwrap();
    assert_eq!(cart_pole.render_fps(), Some(25));
    let expected_cart_pole_spec = catalog
        .descriptor_with_options("rs/classic_control/cart_pole", &discrete())
        .unwrap()
        .spec()
        .clone()
        .with_decision_interval(Duration::from_millis(40))
        .unwrap();
    assert_eq!(cart_pole.spec(), &expected_cart_pole_spec);
    assert_independent_bounds(
        cart_pole.observation_space(),
        &[
            (-6.0, 6.0),
            (f32::NEG_INFINITY, f32::INFINITY),
            (-1.0, 1.0),
            (f32::NEG_INFINITY, f32::INFINITY),
        ],
        "custom CartPole observation",
    );
    let reset = cart_pole.reset().unwrap();
    assert!(
        cart_pole.observation_space().contains(&reset.observation),
        "custom CartPole reset must stay inside its live observation space"
    );
    cart_pole.close().unwrap();

    let mut mountain_car = catalog
        .make_discrete(
            NativeEnvConfig::new("rs/classic_control/mountain_car")
                .with_option("action", "discrete")
                .with_params_map(BTreeMap::from([
                    ("min_position".to_string(), InfoValue::F64(-2.0)),
                    ("max_position".to_string(), InfoValue::F64(1.0)),
                    ("max_speed".to_string(), InfoValue::F64(0.1)),
                    ("reset_low".to_string(), InfoValue::F64(-0.8)),
                    ("reset_high".to_string(), InfoValue::F64(-0.6)),
                ])),
        )
        .unwrap();
    assert_eq!(mountain_car.render_fps(), Some(30));
    assert_eq!(mountain_car.spec().decision_interval(), None);
    assert_eq!(
        mountain_car.spec(),
        catalog
            .descriptor_with_options("rs/classic_control/mountain_car", &discrete())
            .unwrap()
            .spec()
    );
    assert_independent_bounds(
        mountain_car.observation_space(),
        &[(-2.0, 1.0), (-0.1, 0.1)],
        "custom MountainCar observation",
    );
    let reset = mountain_car.reset().unwrap();
    assert!(
        mountain_car
            .observation_space()
            .contains(&reset.observation),
        "custom MountainCar reset must stay inside its live observation space"
    );
    mountain_car.close().unwrap();

    let mut acrobot = catalog
        .make_discrete(
            NativeEnvConfig::new("rs/classic_control/acrobot")
                .with_option("action", "discrete")
                .with_params_map(BTreeMap::from([
                    ("dt".to_string(), InfoValue::F64(0.1)),
                    (
                        "max_vel_1".to_string(),
                        InfoValue::F64(2.0 * f64_consts::PI),
                    ),
                    (
                        "max_vel_2".to_string(),
                        InfoValue::F64(4.0 * f64_consts::PI),
                    ),
                    ("reset_bound".to_string(), InfoValue::F64(0.2)),
                ])),
        )
        .unwrap();
    assert_eq!(acrobot.render_fps(), Some(10));
    let expected_acrobot_spec = catalog
        .descriptor_with_options("rs/classic_control/acrobot", &discrete())
        .unwrap()
        .spec()
        .clone()
        .with_decision_interval(Duration::from_millis(100))
        .unwrap();
    assert_eq!(acrobot.spec(), &expected_acrobot_spec);
    assert_independent_bounds(
        acrobot.observation_space(),
        &[
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (
                -(2.0 * f64_consts::PI) as f32,
                (2.0 * f64_consts::PI) as f32,
            ),
            (
                -(4.0 * f64_consts::PI) as f32,
                (4.0 * f64_consts::PI) as f32,
            ),
        ],
        "custom Acrobot observation",
    );
    let reset = acrobot.reset().unwrap();
    assert!(
        acrobot.observation_space().contains(&reset.observation),
        "custom Acrobot reset must stay inside its live observation space"
    );
    acrobot.close().unwrap();

    let mut pendulum = catalog
        .make_continuous(
            NativeEnvConfig::new("rs/classic_control/pendulum").with_params_map(BTreeMap::from([
                ("dt".to_string(), InfoValue::F64(0.1)),
                ("max_speed".to_string(), InfoValue::F64(16.0)),
                ("max_torque".to_string(), InfoValue::F64(4.0)),
                ("reset_thetadot_bound".to_string(), InfoValue::F64(2.0)),
            ])),
        )
        .unwrap();
    assert_eq!(pendulum.render_fps(), Some(10));
    let expected_pendulum_min_reward = -35.48560333251953;
    let expected_pendulum_spec = catalog
        .descriptor("rs/classic_control/pendulum")
        .unwrap()
        .spec()
        .clone()
        .with_decision_interval(Duration::from_millis(100))
        .unwrap()
        .with_reward_range(Some(expected_pendulum_min_reward), Some(0.0))
        .unwrap();
    assert_eq!(pendulum.spec(), &expected_pendulum_spec);
    assert_identical_bounds(
        pendulum.action_space(),
        (-4.0, 4.0),
        "custom Pendulum action",
    );
    assert_independent_bounds(
        pendulum.observation_space(),
        &[(-1.0, 1.0), (-1.0, 1.0), (-16.0, 16.0)],
        "custom Pendulum observation",
    );
    let reset = pendulum.reset().unwrap();
    assert!(
        pendulum.observation_space().contains(&reset.observation),
        "custom Pendulum reset must stay inside its live observation space"
    );
    let pendulum_spec_before_dynamic_write = pendulum.spec().clone();
    pendulum
        .set_params_map(&BTreeMap::from([(
            "gravity".to_string(),
            InfoValue::F64(12.0),
        )]))
        .unwrap();
    assert_eq!(
        pendulum.spec(),
        &pendulum_spec_before_dynamic_write,
        "dynamic parameter writes do not change static instance metadata"
    );
    pendulum.close().unwrap();

    let mut mountain_car_continuous = catalog
        .make_continuous(
            NativeEnvConfig::new("rs/classic_control/mountain_car").with_params_map(
                BTreeMap::from([
                    ("min_position".to_string(), InfoValue::F64(-2.0)),
                    ("max_position".to_string(), InfoValue::F64(1.0)),
                    ("max_speed".to_string(), InfoValue::F64(0.1)),
                    ("min_action".to_string(), InfoValue::F64(-2.0)),
                    ("max_action".to_string(), InfoValue::F64(2.0)),
                    ("reset_low".to_string(), InfoValue::F64(-0.8)),
                    ("reset_high".to_string(), InfoValue::F64(-0.6)),
                ]),
            ),
        )
        .unwrap();
    assert_eq!(mountain_car_continuous.render_fps(), Some(30));
    assert_eq!(mountain_car_continuous.spec().decision_interval(), None);
    let expected_mountain_car_continuous_spec = catalog
        .descriptor("rs/classic_control/mountain_car")
        .unwrap()
        .spec()
        .clone()
        .with_reward_range(Some(f64::from(-0.4_f32)), Some(100.0))
        .unwrap();
    assert_eq!(
        mountain_car_continuous.spec(),
        &expected_mountain_car_continuous_spec
    );
    assert_identical_bounds(
        mountain_car_continuous.action_space(),
        (-2.0, 2.0),
        "custom MountainCarContinuous action",
    );
    assert_independent_bounds(
        mountain_car_continuous.observation_space(),
        &[(-2.0, 1.0), (-0.1, 0.1)],
        "custom MountainCarContinuous observation",
    );
    let reset = mountain_car_continuous.reset().unwrap();
    assert!(
        mountain_car_continuous
            .observation_space()
            .contains(&reset.observation),
        "custom MountainCarContinuous reset must stay inside its live observation space"
    );
    mountain_car_continuous.close().unwrap();

    let mut point_mass = catalog
        .make_continuous(
            NativeEnvConfig::new("rs/classic_control/point_mass").with_params_map(BTreeMap::from(
                [
                    ("arena_bound".to_string(), InfoValue::F64(4.0)),
                    ("max_speed".to_string(), InfoValue::F64(10.0)),
                    ("dt".to_string(), InfoValue::F64(0.1)),
                    ("action_low_x".to_string(), InfoValue::F64(-2.0)),
                    ("action_high_x".to_string(), InfoValue::F64(2.0)),
                    ("action_low_y".to_string(), InfoValue::F64(-3.0)),
                    ("action_high_y".to_string(), InfoValue::F64(3.0)),
                    ("reset_radius_low".to_string(), InfoValue::F64(2.0)),
                    ("reset_radius_high".to_string(), InfoValue::F64(3.0)),
                ],
            )),
        )
        .unwrap();
    assert_eq!(point_mass.render_fps(), Some(10));
    let expected_point_mass_min_reward = -6.306854248046875;
    let expected_point_mass_spec = catalog
        .descriptor("rs/classic_control/point_mass")
        .unwrap()
        .spec()
        .clone()
        .with_decision_interval(Duration::from_millis(100))
        .unwrap()
        .with_reward_range(Some(expected_point_mass_min_reward), Some(0.0))
        .unwrap();
    assert_eq!(point_mass.spec(), &expected_point_mass_spec);
    assert_independent_bounds(
        point_mass.action_space(),
        &[(-2.0, 2.0), (-3.0, 3.0)],
        "custom PointMass action",
    );
    assert_independent_bounds(
        point_mass.observation_space(),
        &[(-4.0, 4.0), (-4.0, 4.0), (-10.0, 10.0), (-10.0, 10.0)],
        "custom PointMass observation",
    );
    let reset = point_mass.reset().unwrap();
    assert!(
        point_mass.observation_space().contains(&reset.observation),
        "custom PointMass reset must stay inside its live observation space"
    );
    point_mass.close().unwrap();

    let mut cart_pole_vector = catalog
        .make_discrete_vector(
            NativeVectorEnvConfig::new("rs/classic_control/cart_pole", 2)
                .with_option("action", "discrete")
                .with_params_map(BTreeMap::from([("tau".to_string(), InfoValue::F64(0.04))])),
        )
        .unwrap();
    assert_eq!(
        cart_pole_vector.spec().decision_interval(),
        Some(Duration::from_millis(40))
    );
    cart_pole_vector.close().unwrap();

    let mut pendulum_vector = catalog
        .make_continuous_vector(
            NativeVectorEnvConfig::new("rs/classic_control/pendulum", 2).with_params_map(
                BTreeMap::from([
                    ("dt".to_string(), InfoValue::F64(0.1)),
                    ("max_speed".to_string(), InfoValue::F64(16.0)),
                    ("max_torque".to_string(), InfoValue::F64(4.0)),
                ]),
            ),
        )
        .unwrap();
    assert_eq!(
        pendulum_vector.spec().decision_interval(),
        Some(Duration::from_millis(100))
    );
    assert_eq!(
        pendulum_vector.spec().reward_range().unwrap().min,
        Some(expected_pendulum_min_reward)
    );
    pendulum_vector.close().unwrap();
}

#[test]
fn every_catalog_descriptor_advertises_generic_host_capabilities() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for variant in catalog.host_variants() {
        let descriptor = catalog
            .descriptor_with_options(variant.row_id(), variant.options())
            .expect("every host variant has a descriptor");

        let capabilities = descriptor.capabilities();
        assert_eq!(
            capabilities.render_modes(),
            descriptor.spec().render_modes()
        );
        assert!(capabilities.render_mode(&RenderMode::None).is_supported());
        assert!(capabilities.render_mode(&RenderMode::Text).is_supported());
        assert!(
            capabilities
                .render_mode(&RenderMode::Other("ansi".to_string()))
                .is_supported()
        );
        assert!(capabilities.render_mode(&RenderMode::Scene).is_supported());
        assert!(capabilities.render_mode(&RenderMode::Image).is_supported());

        assert_eq!(capabilities.execution_scalar(), NativeCapability::Supported);
        assert_eq!(capabilities.execution_vector(), NativeCapability::Supported);

        // A host row advertises a resident twin only when one is actually shipped.
        let discrete = descriptor
            .options()
            .get("action")
            .is_some_and(|value| value == "discrete");
        let has_resident_twin = matches!(
            descriptor.id(),
            "rs/classic_control/flappy"
                | "rs/classic_control/pendulum"
                | "rs/classic_control/point_mass"
                | "rs/classic_control/mountain_car"
        ) || (discrete
            && matches!(
                descriptor.id(),
                "rs/classic_control/cart_pole" | "rs/classic_control/acrobot"
            ));
        if has_resident_twin {
            #[cfg(feature = "cubecl-wgpu")]
            assert_eq!(
                capabilities.resident_execution(),
                NativeCapability::Supported,
                "{} ships a resident twin",
                descriptor.id()
            );
            #[cfg(not(feature = "cubecl-wgpu"))]
            assert_eq!(
                capabilities.resident_execution().required_feature(),
                Some("cubecl-wgpu"),
                "{} ships a resident twin behind a feature",
                descriptor.id()
            );
        } else {
            assert!(capabilities.resident_execution().reason().is_some());
        }

        // Text preview drives every family through the sampled-action
        // catalog door; vector text preview stays unprovided for both.
        assert_eq!(capabilities.preview_scalar(), NativeCapability::Supported);
        assert!(capabilities.preview_vector().reason().is_some());

        // Recording capability is now identical for both action families: the recorder is
        // generic over the action dtype, so a continuous row records exactly like a discrete one.
        // Asserting this outside the family match is the point, not an abbreviation of it.
        assert!(matches!(
            descriptor.action_kind(),
            NativeActionKind::Discrete | NativeActionKind::Continuous
        ));
        #[cfg(feature = "dataset")]
        {
            assert_eq!(capabilities.recording_scalar(), NativeCapability::Supported);
            assert_eq!(capabilities.recording_vector(), NativeCapability::Supported);
            assert_eq!(
                capabilities.streaming_recording_scalar(),
                NativeCapability::Supported
            );
            assert_eq!(
                capabilities.streaming_recording_vector(),
                NativeCapability::Supported
            );
        }
        #[cfg(not(feature = "dataset"))]
        {
            assert_eq!(
                capabilities.recording_scalar().required_feature(),
                Some("dataset"),
            );
            assert_eq!(
                capabilities.recording_vector().required_feature(),
                Some("dataset"),
            );
            assert_eq!(
                capabilities.streaming_recording_scalar().required_feature(),
                Some("dataset"),
            );
            assert_eq!(
                capabilities.streaming_recording_vector().required_feature(),
                Some("dataset"),
            );
        }
    }
}

#[test]
fn catalog_batch_factories_match_the_pinned_host_batch_roster() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for id in catalog.ids() {
        let constructed = catalog.make_batch(NativeVectorEnvConfig::new(id, WORKERS));
        // A row's default combination answers; the batch reports that implementation's ID.
        let implementation = catalog.spec(id).unwrap().id();
        if EXPECTED_BATCH_IDS.contains(&id) {
            let batch = constructed.unwrap_or_else(|error| {
                panic!("{id} must provide its pinned host batch factory: {error}")
            });
            assert_eq!(batch.env_id(), implementation);
            assert_eq!(batch.num_envs(), WORKERS);
        } else {
            assert!(
                matches!(
                    constructed,
                    Err(GymnasiumError::UnsupportedEnvironmentCapability {
                        ref environment_id,
                        capability: "host batch construction",
                    }) if environment_id == implementation
                ),
                "{id} must explicitly refuse host batch construction"
            );
        }
    }
    // Every Rapier row owns a solver world per environment and has no host batch.
    #[cfg(feature = "rapier")]
    let unbatched = EXPECTED_RAPIER_CATALOG_IDS.len();
    #[cfg(feature = "rapier3d")]
    let unbatched = unbatched + EXPECTED_RAPIER3D_CATALOG_IDS.len();
    #[cfg(not(feature = "rapier"))]
    let unbatched = 0;
    assert_eq!(catalog.ids().len(), EXPECTED_BATCH_IDS.len() + unbatched);
}

/// Discovery must name every environment this crate ships, and must stay honest about which ones
/// it can build here.
///
/// The rule this pins is a closure rule in both directions. Every shipped resident environment
/// has exactly one descriptor, so a device implementation cannot exist without being
/// discoverable; and every descriptor that declares resident execution names a concrete type, so
/// discovery cannot promise a twin that does not exist. `CartPoleCubeVectorEnv` is generic over
/// `CartPolePhysics` with two shipped backends, which are two ways to run one environment rather
/// than two environments, so it contributes one descriptor.
#[test]
fn resident_environments_are_discoverable_twins_of_host_rows() {
    // A resident twin: its row, the options that select its host implementation, and that ID.
    type Twin = (
        &'static str,
        &'static [(&'static str, &'static str)],
        &'static str,
    );
    let catalog = NativeEnvCatalog::new().unwrap();

    // The seven shipped resident environments, each the twin of one host implementation, named
    // by its row and the options that select it.
    let twins: [Twin; 7] = [
        (
            "rs/classic_control/cart_pole",
            &[("action", "discrete")],
            "rs/classic_control/cart_pole",
        ),
        (
            "rs/classic_control/mountain_car",
            &[("action", "discrete")],
            "rs/classic_control/mountain_car",
        ),
        (
            "rs/classic_control/acrobot",
            &[("action", "discrete")],
            "rs/classic_control/acrobot",
        ),
        (
            "rs/classic_control/pendulum",
            &[],
            "rs/classic_control/pendulum",
        ),
        (
            "rs/classic_control/mountain_car",
            &[],
            "rs/classic_control/mountain_car",
        ),
        (
            "rs/classic_control/point_mass",
            &[],
            "rs/classic_control/point_mass",
        ),
        (
            "rs/classic_control/flappy",
            &[],
            "rs/classic_control/flappy",
        ),
    ];

    for (row, options, implementation) in twins {
        let options: BTreeMap<String, String> = options
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect();
        let descriptor = catalog
            .descriptor_with_options(row, &options)
            .unwrap_or_else(|error| panic!("{row} {options:?} must be discoverable: {error}"));
        assert_eq!(descriptor.id(), implementation);
        assert!(
            descriptor.capabilities().resident_execution().is_declared(),
            "{implementation} must declare resident execution"
        );
        #[cfg(feature = "rapier")]
        assert!(
            catalog.ids().contains(&row),
            "{row} must be host-constructible"
        );
        assert!(
            catalog.spec_with_options(row, &options).is_ok(),
            "{implementation} must have a registry spec"
        );
    }

    // Flappy was the one resident-only row until it gained a host twin.
    assert_eq!(catalog.resident_only_ids(), [] as [&str; 0]);
    assert_eq!(catalog.all_ids(), catalog.ids());
}

/// A resident-only row advertises no host capability it cannot honour.
#[test]
fn resident_only_rows_advertise_no_host_capability() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for id in catalog.resident_only_ids() {
        let capabilities = catalog.descriptor(id).unwrap().capabilities();
        assert!(capabilities.execution_scalar().reason().is_some());
        assert!(capabilities.execution_vector().reason().is_some());
        assert!(capabilities.preview_scalar().reason().is_some());
        assert!(capabilities.recording_scalar().reason().is_some());
        assert!(capabilities.recording_vector().reason().is_some());
        assert!(capabilities.streaming_recording_scalar().reason().is_some());
        assert!(capabilities.streaming_recording_vector().reason().is_some());
        assert!(capabilities.resident_execution().is_declared());
    }
}

/// The list Python registration exports must stay host-constructible.
///
/// `gymnasium_py` registers `catalog.ids()`. If a resident-only row ever leaked into that list, a
/// Python caller would see an environment that `gymnasium_rs.make` cannot build, so this pins the
/// boundary at the catalog rather than relying on the binding to filter.
#[test]
fn the_python_export_list_contains_no_resident_only_rows() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let exported = catalog.ids();
    for id in catalog.resident_only_ids() {
        assert!(
            !exported.contains(&id),
            "{id} would be exported to Python but cannot be constructed"
        );
    }
    for id in &exported {
        assert!(
            catalog.spec(id).is_ok(),
            "{id} is exported but has no registry spec"
        );
    }
}

/// Independent oracle for the published parameter schema of every catalog row.
///
/// The schema is a published contract: its field names, kinds, order, and mutability class are
/// what a search space, a CLI `--param` name, and a recorded level all quote. This list is
/// deliberately hand-written rather than derived, so renaming a field, reordering the schema, or
/// reclassifying a field's mutability fails here and has to be an intentional contract change.
/// One pinned field: canonical name, kind, and mutability class.
type PinnedField = (&'static str, &'static str, &'static str);

type PinnedIdentity<'identity> = (
    &'identity str,
    &'identity [(&'identity str, &'identity str)],
);
type PinnedParams<'params> = (PinnedIdentity<'params>, &'params [PinnedField]);

const EXPECTED_PARAM_SCHEMAS: [PinnedParams<'static>; 37] = [
    (
        (
            "rs/classic_control/cart_pole",
            &[("action", "continuous"), ("task", "balance")],
        ),
        &[
            ("gravity", "f64", "dynamic"),
            ("mass_cart", "f64", "dynamic"),
            ("mass_pole", "f64", "dynamic"),
            ("pole_length", "f64", "dynamic"),
            ("gear", "f64", "dynamic"),
            ("slider_damping", "f64", "dynamic"),
            ("hinge_damping", "f64", "dynamic"),
            ("dt", "f64", "static"),
        ],
    ),
    (
        (
            "rs/classic_control/cart_pole",
            &[("action", "continuous"), ("task", "swingup")],
        ),
        &[
            ("gravity", "f64", "dynamic"),
            ("mass_cart", "f64", "dynamic"),
            ("mass_pole", "f64", "dynamic"),
            ("pole_length", "f64", "dynamic"),
            ("gear", "f64", "dynamic"),
            ("slider_damping", "f64", "dynamic"),
            ("hinge_damping", "f64", "dynamic"),
            ("dt", "f64", "static"),
        ],
    ),
    (
        ("rs/classic_control/acrobot", &[("action", "discrete")]),
        &[
            ("link_length_1", "f64", "dynamic"),
            ("link_mass_1", "f64", "dynamic"),
            ("link_mass_2", "f64", "dynamic"),
            ("link_com_pos_1", "f64", "dynamic"),
            ("link_com_pos_2", "f64", "dynamic"),
            ("link_moi", "f64", "dynamic"),
            ("gravity", "f64", "dynamic"),
            ("reset_bound", "f64", "dynamic"),
            ("dt", "f64", "static"),
            ("max_vel_1", "f64", "static"),
            ("max_vel_2", "f64", "static"),
            ("torque_magnitude", "f64", "dynamic"),
        ],
    ),
    (
        (
            "rs/classic_control/cart_pole",
            &[("action", "discrete"), ("task", "balance")],
        ),
        &[
            ("gravity", "f64", "dynamic"),
            ("mass_cart", "f64", "dynamic"),
            ("mass_pole", "f64", "dynamic"),
            ("length", "f64", "dynamic"),
            ("force_mag", "f64", "dynamic"),
            ("reset_low", "f64", "dynamic"),
            ("reset_high", "f64", "dynamic"),
            ("sutton_barto_reward", "bool", "dynamic"),
            ("tau", "f64", "static"),
            ("x_threshold", "f64", "static"),
            ("theta_threshold_radians", "f64", "static"),
        ],
    ),
    (
        ("rs/classic_control/mountain_car", &[("action", "discrete")]),
        &[
            ("force", "f64", "dynamic"),
            ("gravity", "f64", "dynamic"),
            ("goal_position", "f64", "dynamic"),
            ("goal_velocity", "f64", "dynamic"),
            ("reset_low", "f64", "dynamic"),
            ("reset_high", "f64", "dynamic"),
            ("min_position", "f64", "static"),
            ("max_position", "f64", "static"),
            ("max_speed", "f64", "static"),
        ],
    ),
    (
        (
            "rs/classic_control/mountain_car",
            &[("action", "continuous")],
        ),
        &[
            ("power", "f64", "dynamic"),
            ("gravity", "f64", "dynamic"),
            ("goal_position", "f64", "dynamic"),
            ("goal_velocity", "f64", "dynamic"),
            ("reset_low", "f64", "dynamic"),
            ("reset_high", "f64", "dynamic"),
            ("min_position", "f64", "static"),
            ("max_position", "f64", "static"),
            ("max_speed", "f64", "static"),
            ("min_action", "f64", "static"),
            ("max_action", "f64", "static"),
        ],
    ),
    (
        ("rs/classic_control/pendulum", &[]),
        &[
            ("gravity", "f64", "dynamic"),
            ("mass", "f64", "dynamic"),
            ("length", "f64", "dynamic"),
            ("reset_theta_bound", "f64", "dynamic"),
            ("reset_thetadot_bound", "f64", "dynamic"),
            ("dt", "f64", "static"),
            ("max_speed", "f64", "static"),
            ("max_torque", "f64", "static"),
        ],
    ),
    (
        ("rs/classic_control/point_mass", &[]),
        &[
            ("drag", "f64", "dynamic"),
            ("action_cost", "f64", "static"),
            ("reset_radius_low", "f64", "dynamic"),
            ("reset_radius_high", "f64", "dynamic"),
            ("arena_bound", "f64", "static"),
            ("max_speed", "f64", "static"),
            ("dt", "f64", "static"),
            ("action_low_x", "f64", "static"),
            ("action_low_y", "f64", "static"),
            ("action_high_x", "f64", "static"),
            ("action_high_y", "f64", "static"),
        ],
    ),
    (
        ("rs/classic_control/flappy", &[]),
        &[
            ("gravity", "f64", "dynamic"),
            ("flap_velocity", "f64", "dynamic"),
            ("scroll_speed", "f64", "dynamic"),
            ("gap_half_height", "f64", "dynamic"),
            ("gap_draw_low", "f64", "dynamic"),
            ("gap_draw_span", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/classic_control/ball_beam", &[]),
        &[
            ("gravity", "f64", "dynamic"),
            ("ball_mass", "f64", "dynamic"),
            ("beam_inertia", "f64", "dynamic"),
            ("max_torque", "f64", "dynamic"),
            ("beam_damping", "f64", "dynamic"),
            ("reset_fraction", "f64", "dynamic"),
            ("target_fraction", "f64", "dynamic"),
            ("dt", "f64", "static"),
            ("beam_length", "f64", "static"),
            ("max_beam_angle", "f64", "static"),
            ("max_ball_speed", "f64", "static"),
            ("max_beam_speed", "f64", "static"),
        ],
    ),
    (
        ("rs/classic_control/furuta_pendulum", &[]),
        &[
            ("gravity", "f64", "dynamic"),
            ("arm_mass", "f64", "dynamic"),
            ("arm_length", "f64", "dynamic"),
            ("pendulum_mass", "f64", "dynamic"),
            ("pendulum_length", "f64", "dynamic"),
            ("arm_damping", "f64", "dynamic"),
            ("pendulum_damping", "f64", "dynamic"),
            ("motor_resistance", "f64", "dynamic"),
            ("motor_constant", "f64", "dynamic"),
            ("max_voltage", "f64", "dynamic"),
            ("arm_angle_limit", "f64", "dynamic"),
            ("reset_perturbation", "f64", "dynamic"),
            ("dt", "f64", "static"),
            ("max_arm_speed", "f64", "static"),
            ("max_pendulum_speed", "f64", "static"),
        ],
    ),
    (
        ("rs/classic_control/quadrotor_2d", &[]),
        &[
            ("gravity", "f64", "dynamic"),
            ("mass", "f64", "dynamic"),
            ("inertia", "f64", "dynamic"),
            ("arm_length", "f64", "dynamic"),
            ("thrust_to_weight", "f64", "dynamic"),
            ("drag", "f64", "dynamic"),
            ("spawn_margin", "f64", "dynamic"),
            ("reset_tilt", "f64", "dynamic"),
            ("dt", "f64", "static"),
            ("arena_half_width", "f64", "static"),
            ("arena_height", "f64", "static"),
            ("max_speed", "f64", "static"),
            ("max_angular_speed", "f64", "static"),
        ],
    ),
    (
        ("rs/toy_text/grid_world", &[("map", "frozen_lake")]),
        &[("slippery_rate", "f64", "dynamic")],
    ),
    (
        ("rs/toy_text/grid_world", &[("map", "cliff_walking")]),
        &[
            ("step_reward", "f64", "dynamic"),
            ("cliff_reward", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/toy_text/taxi", &[]),
        &[
            ("step_reward", "f64", "dynamic"),
            ("illegal_reward", "f64", "dynamic"),
            ("success_reward", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/toy_text/blackjack", &[]),
        &[("natural", "bool", "dynamic"), ("sab", "bool", "dynamic")],
    ),
    (
        ("rs/toy_text/grid_world", &[("map", "grid_world")]),
        &[
            ("slipperiness", "f64", "dynamic"),
            ("step_cost", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/board_games/four_in_a_row", &[]),
        &[
            ("opponent_depth", "i64", "dynamic"),
            ("opponent_noise", "f64", "dynamic"),
            ("agent_first_probability", "f64", "dynamic"),
            ("illegal_reward", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/board_games/block_tower", &[]),
        &[
            ("versus", "bool", "dynamic"),
            ("opponent_noise", "f64", "dynamic"),
            ("agent_first_probability", "f64", "dynamic"),
            ("placement_noise", "f64", "dynamic"),
            ("extraction_drag", "f64", "dynamic"),
            ("illegal_reward", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/board_games/reversi", &[]),
        &[
            ("opponent_depth", "i64", "dynamic"),
            ("opponent_noise", "f64", "dynamic"),
            ("agent_first_probability", "f64", "dynamic"),
            ("illegal_reward", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/combinatorial/tsp", &[]),
        &[("illegal_penalty", "f64", "dynamic")],
    ),
    (
        ("rs/combinatorial/knapsack", &[]),
        &[
            ("capacity", "f64", "dynamic"),
            ("illegal_reward", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/swarm/flocking", &[]),
        &[
            ("arena_size", "f64", "static"),
            ("sensing_radius", "f64", "static"),
            ("collision_distance", "f64", "dynamic"),
            ("max_speed", "f64", "dynamic"),
            ("max_accel", "f64", "dynamic"),
            ("drag", "f64", "dynamic"),
            ("alignment_weight", "f64", "dynamic"),
            ("collision_penalty", "f64", "dynamic"),
            ("isolation_penalty", "f64", "dynamic"),
            ("control_cost", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/swarm/target_tracking", &[]),
        &[
            ("arena_size", "f64", "static"),
            ("tracking_radius", "f64", "dynamic"),
            ("collision_distance", "f64", "dynamic"),
            ("target_speed", "f64", "dynamic"),
            ("target_turn", "f64", "dynamic"),
            ("max_speed", "f64", "dynamic"),
            ("max_accel", "f64", "dynamic"),
            ("drag", "f64", "dynamic"),
            ("collision_penalty", "f64", "dynamic"),
            ("control_cost", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/arcade/volleyball", &[]),
        &[
            ("lives", "i64", "dynamic"),
            ("survival_bonus", "f64", "dynamic"),
            ("opponent_noise", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/arcade/air_hockey", &[]),
        &[
            ("points_to_win", "i64", "dynamic"),
            ("goal_half_width", "f64", "dynamic"),
            ("mallet_speed", "f64", "dynamic"),
            ("mallet_accel", "f64", "dynamic"),
            ("puck_friction", "f64", "dynamic"),
            ("puck_max_speed", "f64", "dynamic"),
            ("wall_restitution", "f64", "dynamic"),
            ("mallet_restitution", "f64", "dynamic"),
            ("possession_limit", "f64", "dynamic"),
            ("opponent_speed", "f64", "dynamic"),
            ("opponent_noise", "f64", "dynamic"),
            ("touch_reward", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/arcade/paddle_ball", &[]),
        &[
            ("points_to_win", "i64", "dynamic"),
            ("paddle_half_height", "f64", "dynamic"),
            ("paddle_speed", "f64", "dynamic"),
            ("serve_speed", "f64", "dynamic"),
            ("speed_up", "f64", "dynamic"),
            ("max_ball_speed", "f64", "dynamic"),
            ("opponent_speed", "f64", "dynamic"),
            ("opponent_noise", "f64", "dynamic"),
            ("hit_reward", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/maze/maze", &[("task", "beacon")]),
        &[
            ("step_cost", "f64", "dynamic"),
            ("forward_speed", "f64", "dynamic"),
            ("turn_angle", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/maze/maze", &[("task", "keys")]),
        &[
            ("step_cost", "f64", "dynamic"),
            ("forward_speed", "f64", "dynamic"),
            ("turn_angle", "f64", "dynamic"),
            ("key_reward", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/maze/maze", &[("task", "recall")]),
        &[
            ("step_cost", "f64", "dynamic"),
            ("forward_speed", "f64", "dynamic"),
            ("turn_angle", "f64", "dynamic"),
            ("wrong_penalty", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/fields/wildfire", &[]),
        &[
            ("spread_rate", "f64", "dynamic"),
            ("wind_strength", "f64", "dynamic"),
            ("burn_time", "i64", "dynamic"),
            ("burn_cost", "f64", "dynamic"),
            ("crew_penalty", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/fields/cell_garden", &[]),
        &[
            ("tick_every", "i64", "dynamic"),
            ("weed_rate", "f64", "dynamic"),
            ("weed_penalty", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/fields/fluid_herding", &[]),
        &[
            ("jet_speed", "f64", "dynamic"),
            ("push", "f64", "dynamic"),
            ("damping", "f64", "dynamic"),
            ("pressure_iterations", "i64", "dynamic"),
            ("success_fraction", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/fields/pattern_sculpting", &[]),
        &[
            ("feed", "f64", "dynamic"),
            ("kill", "f64", "dynamic"),
            ("brush_speed", "f64", "dynamic"),
            ("deposit", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/fields/echo_locate", &[]),
        &[
            ("wave_speed", "f64", "dynamic"),
            ("absorb", "f64", "dynamic"),
            ("probe_speed", "f64", "dynamic"),
            ("ping_amplitude", "f64", "dynamic"),
            ("ping_cooldown", "i64", "dynamic"),
            ("find_radius", "f64", "dynamic"),
            ("step_cost", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/swarm/shepherd", &[]),
        &[
            ("dog_speed", "f64", "dynamic"),
            ("flee_radius", "f64", "dynamic"),
            ("flee_strength", "f64", "dynamic"),
            ("cohesion", "f64", "dynamic"),
            ("separation", "f64", "dynamic"),
            ("jitter", "f64", "dynamic"),
            ("max_speed", "f64", "dynamic"),
            ("pen_target", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/physics/lander", &[("dynamics", "hidden")]),
        &[
            ("gravity_low", "f64", "dynamic"),
            ("gravity_high", "f64", "dynamic"),
            ("max_wind", "f64", "dynamic"),
            ("efficiency_low", "f64", "dynamic"),
            ("efficiency_high", "f64", "dynamic"),
            ("fuel_cost", "f64", "dynamic"),
        ],
    ),
];

#[cfg(feature = "rapier")]
const EXPECTED_RAPIER_PARAM_SCHEMAS: [PinnedParams<'static>; 10] = [
    (
        ("rs/physics/swimmer", &[]),
        &[
            ("forward_reward_weight", "f64", "dynamic"),
            ("ctrl_cost_weight", "f64", "dynamic"),
            ("reset_noise_scale", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/classic_control/acrobot", &[("action", "continuous")]),
        &[("reward_margin", "f64", "dynamic")],
    ),
    (
        ("rs/physics/half_cheetah", &[]),
        &[
            ("forward_reward_weight", "f64", "dynamic"),
            ("ctrl_cost_weight", "f64", "dynamic"),
            ("reset_noise_scale", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/physics/hopper", &[]),
        &[
            ("forward_reward_weight", "f64", "dynamic"),
            ("ctrl_cost_weight", "f64", "dynamic"),
            ("healthy_reward", "f64", "dynamic"),
            ("terminate_when_unhealthy", "bool", "dynamic"),
            ("healthy_state_bound", "f64", "dynamic"),
            ("healthy_z_min", "f64", "dynamic"),
            ("healthy_angle_bound", "f64", "dynamic"),
            ("reset_noise_scale", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/physics/walker2d", &[]),
        &[
            ("forward_reward_weight", "f64", "dynamic"),
            ("ctrl_cost_weight", "f64", "dynamic"),
            ("healthy_reward", "f64", "dynamic"),
            ("terminate_when_unhealthy", "bool", "dynamic"),
            ("healthy_z_min", "f64", "dynamic"),
            ("healthy_z_max", "f64", "dynamic"),
            ("healthy_angle_bound", "f64", "dynamic"),
            ("reset_noise_scale", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/control_suite/finger_spin", &[]),
        &[
            ("spin_velocity", "f64", "dynamic"),
            ("spinner_damping", "f64", "static"),
        ],
    ),
    (
        ("rs/physics/lander", &[("action", "discrete")]),
        &[
            ("gravity", "f64", "dynamic"),
            ("main_thrust", "f64", "dynamic"),
            ("side_torque", "f64", "dynamic"),
            ("dt", "f64", "static"),
        ],
    ),
    (
        ("rs/physics/lander", &[("action", "continuous")]),
        &[
            ("gravity", "f64", "dynamic"),
            ("main_thrust", "f64", "dynamic"),
            ("side_torque", "f64", "dynamic"),
            ("dt", "f64", "static"),
        ],
    ),
    (
        ("rs/physics/reacher", &[]),
        &[
            ("goal_radius", "f64", "dynamic"),
            ("max_torque", "f64", "dynamic"),
            ("joint_damping", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/physics/pusher", &[]),
        &[
            ("pusher_mass", "f64", "dynamic"),
            ("puck_mass", "f64", "dynamic"),
            ("thrust", "f64", "dynamic"),
            ("damping", "f64", "dynamic"),
            ("success_radius", "f64", "dynamic"),
        ],
    ),
];

#[cfg(feature = "rapier3d")]
const EXPECTED_RAPIER3D_PARAM_SCHEMAS: [PinnedParams<'static>; 2] = [
    (
        ("rs/physics/ant", &[]),
        &[
            ("forward_reward_weight", "f64", "dynamic"),
            ("ctrl_cost_weight", "f64", "dynamic"),
            ("healthy_reward", "f64", "dynamic"),
            ("terminate_when_unhealthy", "bool", "dynamic"),
            ("healthy_z_min", "f64", "dynamic"),
            ("healthy_z_max", "f64", "dynamic"),
            ("reset_noise_scale", "f64", "dynamic"),
        ],
    ),
    (
        ("rs/physics/humanoid", &[]),
        &[
            ("forward_reward_weight", "f64", "dynamic"),
            ("ctrl_cost_weight", "f64", "dynamic"),
            ("healthy_reward", "f64", "dynamic"),
            ("terminate_when_unhealthy", "bool", "dynamic"),
            ("healthy_z_min", "f64", "dynamic"),
            ("healthy_z_max", "f64", "dynamic"),
            ("reset_noise_scale", "f64", "dynamic"),
        ],
    ),
];

#[test]
fn every_catalog_row_publishes_its_pinned_parameter_schema() {
    let catalog = NativeEnvCatalog::new().expect("native catalog");
    let expected_schemas = EXPECTED_PARAM_SCHEMAS.to_vec();
    #[cfg(feature = "rapier")]
    let expected_schemas = expected_schemas
        .into_iter()
        .chain(EXPECTED_RAPIER_PARAM_SCHEMAS)
        .collect::<Vec<_>>();
    #[cfg(feature = "rapier3d")]
    let expected_schemas = expected_schemas
        .into_iter()
        .chain(EXPECTED_RAPIER3D_PARAM_SCHEMAS)
        .collect::<Vec<_>>();
    for &((id, options), expected) in &expected_schemas {
        let options = options
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect();
        let descriptor = catalog.descriptor_with_options(id, &options).unwrap();
        let schema = descriptor.params_schema();
        let actual: Vec<PinnedField> = schema
            .fields()
            .iter()
            .map(|field| (field.name, field.kind.as_str(), field.mutability.as_str()))
            .collect();
        assert_eq!(
            actual, expected,
            "{id} publishes a different parameter schema than the pinned contract"
        );
        schema
            .validate_schema()
            .unwrap_or_else(|error| panic!("{id} publishes a malformed schema: {error}"));
    }

    // Every registered implementation is pinned, including one whose row is not listed
    // in this build (acrobot's discrete form without `rapier`).
    let known: Vec<&str> = expected_schemas.iter().map(|((id, _), _)| *id).collect();
    let implementations = catalog.registry().identities();
    for identity in &implementations {
        let id = identity.id();
        assert!(
            known.contains(&id),
            "{id} is a catalog implementation with no pinned parameter schema"
        );
    }
    assert_eq!(implementations.len(), known.len());
}
