#![cfg(feature = "ndarray")]

//! Catalog-derived schema and capability conformance for all native registrations.

use std::{collections::BTreeMap, time::Duration};

use gymnasium_core::{
    space::{BoxBounds, BoxSpace, DiscreteSpace},
    Env, InfoValue, RenderMode, RenderOutput, Space, TensorLike, VectorEnv, VectorResetOptions,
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

fn assert_independent_bounds(space: &BoxSpace<f32>, expected: &[(f32, f32)], context: &str) {
    match space.bounds() {
        BoxBounds::Independent(actual) => {
            assert_eq!(actual.as_slice(), expected, "{context} bounds");
        }
        other => panic!("{context} expected independent bounds, got {other:?}"),
    }
}

fn assert_identical_bounds(space: &BoxSpace<f32>, expected: (f32, f32), context: &str) {
    match space.bounds() {
        BoxBounds::Identical(actual) => assert_eq!(*actual, expected, "{context} bounds"),
        other => panic!("{context} expected identical bounds, got {other:?}"),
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
    // Conformance is asserted by constructing each environment, so this walks the rows the
    // catalog can construct. Resident-only rows are covered by the discovery test below.
    let descriptors = catalog.host_descriptors().unwrap();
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
fn custom_catalog_instances_publish_instance_spec_metadata() {
    let catalog = NativeEnvCatalog::new().unwrap();

    // Static fields are construction-only because they define spaces or timing. The catalog
    // forwards them into the typed constructor for every action family, and the erased handle
    // publishes metadata derived from that same instance. Descriptor metadata remains the
    // registration default used for discovery and render preflight.
    let mut cart_pole = catalog
        .make_discrete(
            NativeEnvConfig::new("rs/classic_control/cart_pole").with_params_map(BTreeMap::from([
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
        .descriptor("rs/classic_control/cart_pole")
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
            NativeEnvConfig::new("rs/classic_control/mountain_car").with_params_map(
                BTreeMap::from([
                    ("min_position".to_string(), InfoValue::F64(-2.0)),
                    ("max_position".to_string(), InfoValue::F64(1.0)),
                    ("max_speed".to_string(), InfoValue::F64(0.1)),
                    ("reset_low".to_string(), InfoValue::F64(-0.8)),
                    ("reset_high".to_string(), InfoValue::F64(-0.6)),
                ]),
            ),
        )
        .unwrap();
    assert_eq!(mountain_car.render_fps(), Some(30));
    assert_eq!(mountain_car.spec().decision_interval(), None);
    assert_eq!(
        mountain_car.spec(),
        catalog
            .descriptor("rs/classic_control/mountain_car")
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
            NativeEnvConfig::new("rs/classic_control/acrobot").with_params_map(BTreeMap::from([
                ("dt".to_string(), InfoValue::F64(0.1)),
                (
                    "max_vel_1".to_string(),
                    InfoValue::F64(2.0 * std::f64::consts::PI),
                ),
                (
                    "max_vel_2".to_string(),
                    InfoValue::F64(4.0 * std::f64::consts::PI),
                ),
                ("reset_bound".to_string(), InfoValue::F64(0.2)),
            ])),
        )
        .unwrap();
    assert_eq!(acrobot.render_fps(), Some(10));
    let expected_acrobot_spec = catalog
        .descriptor("rs/classic_control/acrobot")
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
                -(2.0 * std::f64::consts::PI) as f32,
                (2.0 * std::f64::consts::PI) as f32,
            ),
            (
                -(4.0 * std::f64::consts::PI) as f32,
                (4.0 * std::f64::consts::PI) as f32,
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
    let expected_pendulum_min_reward =
        -(std::f64::consts::PI * std::f64::consts::PI + 0.1 * 16.0 * 16.0 + 0.001 * 4.0 * 4.0);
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
            NativeEnvConfig::new("rs/classic_control/mountain_car_continuous").with_params_map(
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
        .descriptor("rs/classic_control/mountain_car_continuous")
        .unwrap()
        .spec()
        .clone()
        .with_reward_range(Some(-0.4), Some(100.0))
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
    let expected_point_mass_min_reward =
        -((2.0_f64 * 4.0 * 4.0).sqrt() + 0.05 * (2.0 * 2.0 + 3.0 * 3.0));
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
    for descriptor in catalog.host_descriptors().unwrap() {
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

        // A host row advertises a resident twin only when one is actually shipped. The four
        // twins say so; the two without a device implementation still carry a reason.
        let has_resident_twin = matches!(
            descriptor.id(),
            "rs/classic_control/cart_pole"
                | "rs/classic_control/pendulum"
                | "rs/classic_control/mountain_car_continuous"
                | "rs/classic_control/point_mass"
        );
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
fn resident_environments_are_discoverable_but_never_host_constructible() {
    let catalog = NativeEnvCatalog::new().unwrap();

    // The five shipped resident environments: four twins of a host row plus resident-only Flappy.
    let twins = [
        "rs/classic_control/cart_pole",
        "rs/classic_control/pendulum",
        "rs/classic_control/mountain_car_continuous",
        "rs/classic_control/point_mass",
    ];
    let resident_only = ["rs/classic_control/flappy"];

    for id in twins.iter().chain(resident_only.iter()) {
        let descriptor = catalog
            .descriptor(id)
            .unwrap_or_else(|error| panic!("{id} must be discoverable: {error}"));
        assert_eq!(descriptor.id(), *id);
        assert!(
            descriptor.capabilities().resident_execution().is_declared(),
            "{id} must declare resident execution"
        );
    }

    assert_eq!(catalog.resident_only_ids(), resident_only.to_vec());
    assert_eq!(
        catalog.all_ids().len(),
        catalog.ids().len() + resident_only.len()
    );

    // A resident-only row is discoverable through the full list and absent from the constructible
    // one, so no existing consumer of `ids()` starts failing at construction time.
    for id in resident_only {
        assert!(catalog.all_ids().contains(&id), "{id} missing from all_ids");
        assert!(
            !catalog.ids().contains(&id),
            "{id} must not be host-constructible"
        );
        assert!(
            catalog.spec(id).is_err(),
            "{id} must not enter the registry, or Python would export it"
        );

        // Every erased construction door refuses it, and says why.
        let doors: Vec<gymnasium_core::GymnasiumError> = vec![
            catalog
                .make(gymnasium_envs::NativeEnvConfig::new(id))
                .err()
                .expect("make must refuse a resident-only id"),
            catalog
                .make_discrete(gymnasium_envs::NativeEnvConfig::new(id))
                .err()
                .expect("make_discrete must refuse a resident-only id"),
            catalog
                .make_continuous(gymnasium_envs::NativeEnvConfig::new(id))
                .err()
                .expect("make_continuous must refuse a resident-only id"),
            catalog
                .make_vector(gymnasium_envs::NativeVectorEnvConfig::new(id, 2))
                .err()
                .expect("make_vector must refuse a resident-only id"),
            catalog
                .make_continuous_vector(gymnasium_envs::NativeVectorEnvConfig::new(id, 2))
                .err()
                .expect("make_continuous_vector must refuse a resident-only id"),
        ];
        for error in doors {
            assert!(
                matches!(
                    error,
                    gymnasium_core::GymnasiumError::UnsupportedEnvironmentCapability { .. }
                ),
                "{id} must fail as an unsupported capability, not as a lookup miss: {error:?}"
            );
        }
    }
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

const EXPECTED_PARAM_SCHEMAS: [(&str, &[PinnedField]); 7] = [
    (
        "rs/classic_control/acrobot",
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
        "rs/classic_control/cart_pole",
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
        "rs/classic_control/mountain_car",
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
        "rs/classic_control/mountain_car_continuous",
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
        "rs/classic_control/pendulum",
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
        "rs/classic_control/point_mass",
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
        "rs/classic_control/flappy",
        &[
            ("gravity", "f64", "dynamic"),
            ("flap_velocity", "f64", "dynamic"),
            ("scroll_speed", "f64", "dynamic"),
            ("gap_half_height", "f64", "dynamic"),
            ("gap_draw_low", "f64", "dynamic"),
            ("gap_draw_span", "f64", "dynamic"),
        ],
    ),
];

#[test]
fn every_catalog_row_publishes_its_pinned_parameter_schema() {
    let catalog = NativeEnvCatalog::new().expect("native catalog");
    for (id, expected) in EXPECTED_PARAM_SCHEMAS {
        let descriptor = catalog
            .descriptor(id)
            .unwrap_or_else(|error| panic!("{id} resolves to a descriptor: {error}"));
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

    let known: Vec<&str> = EXPECTED_PARAM_SCHEMAS.iter().map(|(id, _)| *id).collect();
    for id in catalog.all_ids() {
        assert!(
            known.contains(&id),
            "{id} is a catalog row with no pinned parameter schema"
        );
    }
}
