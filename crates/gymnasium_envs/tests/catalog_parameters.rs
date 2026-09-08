#![cfg(feature = "ndarray")]

//! Parameters through the erased catalog handles.
//!
//! A catalog consumer never names a typed environment: it holds an erased handle and an ID. If
//! the parameter doors stopped at the typed environments, every randomization or level-design
//! loop would have to defeat the erasure to use them, which is the same as not having them. These
//! tests drive the doors through the erased handles only.

use std::collections::BTreeMap;

use gymnasium_core::{Env, InfoValue, VectorEnv, VectorResetOptions};
use gymnasium_envs::{NativeEnvCatalog, NativeEnvConfig, NativeVectorEnvConfig};

fn catalog() -> NativeEnvCatalog {
    NativeEnvCatalog::new().expect("the native catalog registers")
}

/// Every catalog ID publishes a schema through its erased handle, and the schema is well formed.
#[test]
fn every_catalog_id_publishes_a_well_formed_schema_through_its_erased_handle() {
    let catalog = catalog();
    for descriptor in catalog
        .host_descriptors()
        .expect("every host id resolves to a descriptor")
    {
        let id = descriptor.id();
        let schema = match descriptor.action_kind() {
            gymnasium_envs::NativeActionKind::Discrete => catalog
                .make_discrete(NativeEnvConfig::new(id))
                .expect("discrete environment")
                .params_schema(),
            gymnasium_envs::NativeActionKind::Continuous => catalog
                .make_continuous(NativeEnvConfig::new(id))
                .expect("continuous environment")
                .params_schema(),
            other => panic!("{id} reports an action family this test does not know: {other:?}"),
        };
        schema
            .validate_schema()
            .unwrap_or_else(|error| panic!("{id} publishes a malformed schema: {error}"));
        assert!(
            !schema.fields().is_empty(),
            "{id} publishes an empty schema"
        );
    }
}

/// The map door writes through the erasure and the read door sees it, for both action families.
#[test]
fn an_erased_write_is_visible_through_the_erased_read() {
    let catalog = catalog();

    let mut discrete = catalog
        .make_discrete(NativeEnvConfig::new("rs/classic_control/cartpole").with_seed(3))
        .expect("CartPole");
    assert_eq!(
        discrete.params_map().get("gravity"),
        Some(&InfoValue::F64(9.8))
    );
    discrete
        .set_params_map(&BTreeMap::from([(
            "gravity".to_string(),
            InfoValue::F64(3.7),
        )]))
        .expect("a dynamic write through the erasure");
    assert_eq!(
        discrete.params_map().get("gravity"),
        Some(&InfoValue::F64(3.7))
    );

    let mut continuous = catalog
        .make_continuous(NativeEnvConfig::new("rs/classic_control/pendulum").with_seed(3))
        .expect("Pendulum");
    continuous
        .set_params_text("gravity=3.7, mass=2.0")
        .expect("a text write through the erasure");
    assert_eq!(
        continuous.params_map().get("gravity"),
        Some(&InfoValue::F64(3.7))
    );
    assert_eq!(
        continuous.params_map().get("mass"),
        Some(&InfoValue::F64(2.0))
    );
}

/// An erased write changes the next transition. Without this the doors could be writing into a
/// copy the environment never reads.
#[test]
fn an_erased_write_changes_the_next_transition() {
    let catalog = catalog();
    let observe = |gravity: Option<f64>| -> Vec<f32> {
        let mut env = catalog
            .make_continuous(NativeEnvConfig::new("rs/classic_control/pendulum").with_seed(5))
            .expect("Pendulum");
        env.reset().expect("reset");
        if let Some(gravity) = gravity {
            env.set_params_map(&BTreeMap::from([(
                "gravity".to_string(),
                InfoValue::F64(gravity),
            )]))
            .expect("dynamic write");
        }
        let action = env
            .continuous_action(0.0)
            .expect("a zero torque is inside the action space");
        let step = env.step(action).expect("step");
        step.observation
            .as_slice()
            .expect("contiguous observation")
            .to_vec()
    };
    assert_ne!(observe(None), observe(Some(1.0)));
}

/// Static fields, unknown names, and out-of-domain values are refused through the erasure with
/// the typed environment's own rules, and a refused write changes nothing.
#[test]
fn the_erased_door_keeps_every_refusal_the_typed_door_makes() {
    let catalog = catalog();
    let mut env = catalog
        .make_continuous(NativeEnvConfig::new("rs/classic_control/pendulum"))
        .expect("Pendulum");

    for (name, value, expected) in [
        ("max_torque", 4.0, "static"),
        ("mass", -1.0, "domain"),
        ("friction", 0.1, "unknown parameter"),
    ] {
        let error = env
            .set_params_map(&BTreeMap::from([(name.to_string(), InfoValue::F64(value))]))
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{name}: {error}");
    }
    assert_eq!(env.params_map().get("mass"), Some(&InfoValue::F64(1.0)));
    assert_eq!(
        env.params_map().get("max_torque"),
        Some(&InfoValue::F64(2.0))
    );
}

/// A per-lane write through an erased vector handle retargets exactly one lane.
#[test]
fn an_erased_per_lane_write_changes_only_that_lane() {
    let catalog = catalog();
    let mut env = catalog
        .make_vector(NativeVectorEnvConfig::new("rs/classic_control/cartpole", 3).with_seed(7))
        .expect("CartPole vector");

    env.set_worker_params_map(
        1,
        &BTreeMap::from([("gravity".to_string(), InfoValue::F64(3.7))]),
    )
    .expect("per-lane write");

    assert_eq!(
        env.worker_params_map(0).expect("lane 0").get("gravity"),
        Some(&InfoValue::F64(9.8))
    );
    assert_eq!(
        env.worker_params_map(1).expect("lane 1").get("gravity"),
        Some(&InfoValue::F64(3.7))
    );
    assert_eq!(
        env.worker_params_map(2).expect("lane 2").get("gravity"),
        Some(&InfoValue::F64(9.8))
    );
}

/// A batch write reaches every lane, and a rejected batch write leaves every lane as it was.
#[test]
fn an_erased_batch_write_is_all_or_nothing() {
    let catalog = catalog();
    let mut env = catalog
        .make_continuous_vector(
            NativeVectorEnvConfig::new("rs/classic_control/pendulum", 3).with_seed(7),
        )
        .expect("Pendulum vector");
    env.reset(VectorResetOptions::new()).expect("reset");

    env.set_all_params_map(&BTreeMap::from([(
        "gravity".to_string(),
        InfoValue::F64(3.7),
    )]))
    .expect("batch write");
    for lane in 0..3 {
        assert_eq!(
            env.worker_params_map(lane).expect("lane").get("gravity"),
            Some(&InfoValue::F64(3.7))
        );
    }

    let error = env
        .set_all_params_map(&BTreeMap::from([(
            "max_torque".to_string(),
            InfoValue::F64(4.0),
        )]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("static"), "{error}");
    for lane in 0..3 {
        assert_eq!(
            env.worker_params_map(lane).expect("lane").get("gravity"),
            Some(&InfoValue::F64(3.7)),
            "a rejected batch write must leave every lane exactly as it was"
        );
    }
}

/// Discovery publishes the same schema the constructed environment does, without constructing.
///
/// The resident-only rows matter most here: the erased `make_*` doors refuse them, so a descriptor
/// is the only place a consumer can learn what they can be configured with.
#[test]
fn every_row_publishes_its_schema_through_discovery_including_resident_only_rows() {
    let catalog = catalog();
    for descriptor in catalog
        .descriptors()
        .expect("every id resolves to a descriptor")
    {
        let id = descriptor.id();
        let schema = descriptor.params_schema();
        schema
            .validate_schema()
            .unwrap_or_else(|error| panic!("{id} publishes a malformed schema: {error}"));
        assert!(
            !schema.fields().is_empty(),
            "{id} publishes an empty schema"
        );
    }

    let flappy = catalog
        .descriptor("rs/classic_control/flappy")
        .expect("the resident-only row is discoverable");
    assert!(
        flappy.params_schema().field("gravity").is_some(),
        "the resident-only row publishes its own fields"
    );
}

/// A construction-time override reaches `Env::new`, which is the only place a `Static` field can
/// be written.
#[test]
fn a_construction_override_writes_a_static_field_that_no_later_door_accepts() {
    let catalog = catalog();
    let mut env = catalog
        .make_discrete(
            NativeEnvConfig::new("rs/classic_control/cartpole")
                .with_seed(7)
                .with_param("theta_threshold_radians", 0.3_f64),
        )
        .expect("CartPole with an overridden static field");
    assert_eq!(
        env.params_map().get("theta_threshold_radians"),
        Some(&InfoValue::F64(0.3))
    );

    let mut later = BTreeMap::new();
    later.insert("theta_threshold_radians".to_string(), InfoValue::F64(0.4));
    let error = env
        .set_params_map(&later)
        .expect_err("a static field is not writable after construction");
    assert!(
        error.to_string().contains("theta_threshold_radians"),
        "the refusal names the field: {error}"
    );
}

/// A construction-time override applies to every lane of a vector construction.
#[test]
fn a_construction_override_applies_to_every_vector_lane() {
    let catalog = catalog();
    let env = catalog
        .make_discrete_vector(
            NativeVectorEnvConfig::new("rs/classic_control/cartpole", 3)
                .with_seed(11)
                .with_param("gravity", 3.5_f64),
        )
        .expect("CartPole vector with an overridden field");
    for lane in 0..3 {
        assert_eq!(
            env.worker_params_map(lane)
                .expect("lane index is in range")
                .get("gravity"),
            Some(&InfoValue::F64(3.5)),
            "lane {lane} carries the construction override"
        );
    }
}

/// An unknown or out-of-domain construction override fails before any environment exists.
#[test]
fn a_rejected_construction_override_constructs_nothing() {
    let catalog = catalog();
    let Err(unknown) = catalog
        .make_discrete(NativeEnvConfig::new("rs/classic_control/cartpole").with_param("nope", 1.0))
    else {
        panic!("an unknown name is rejected");
    };
    assert!(
        unknown.to_string().contains("nope"),
        "the refusal names the unknown field: {unknown}"
    );

    let Err(out_of_domain) = catalog.make_continuous(
        NativeEnvConfig::new("rs/classic_control/pendulum").with_param("gravity", -1.0_f64),
    ) else {
        panic!("an out-of-domain value is rejected");
    };
    assert!(
        out_of_domain.to_string().contains("gravity"),
        "the refusal names the out-of-domain field: {out_of_domain}"
    );
}

/// A resident-only row is constructible through the catalog with an override map.
///
/// This is the device door, not the host door: the erased `make_*` doors still refuse the row.
#[test]
#[cfg(feature = "cubecl-wgpu")]
fn a_resident_row_constructs_from_the_catalog_with_an_override_map() {
    use gymnasium_envs::NativeResidentEnvConfig;

    let catalog = catalog();
    let cfg = NativeResidentEnvConfig::new("rs/classic_control/flappy", 2, 5)
        .with_param("gravity", 0.9_f64);
    let env = catalog
        .make_resident_flappy(&cfg, Default::default())
        .expect("resident Flappy constructs on this host");
    drop(env);

    // A host row is refused by the resident door, and the resident row stays refused by the host
    // doors: the two boundaries are named, not merged. The refusal names the row this door
    // builds, because the door chooses the parameter type and a different row would have its
    // override map resolved against the wrong schema.
    let host = NativeResidentEnvConfig::new("rs/classic_control/cart_pole", 2, 5);
    let Err(error) = catalog.make_resident_flappy(&host, Default::default()) else {
        panic!("a host row is not the resident Flappy row");
    };
    assert!(
        error.to_string().contains("rs/classic_control/flappy"),
        "{error}"
    );

    let Err(unknown) = catalog.make_resident_flappy(
        &NativeResidentEnvConfig::new("rs/classic_control/flappy", 2, 5).with_param("nope", 1.0),
        Default::default(),
    ) else {
        panic!("an unknown parameter is refused");
    };
    assert!(unknown.to_string().contains("nope"), "{unknown}");
}
