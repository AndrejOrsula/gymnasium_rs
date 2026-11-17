//! Catalog rows with named options: every legal combination resolves once, at the catalog
//! boundary, to one existing implementation; an unlisted combination and unknown IDs are refused.
#![cfg(feature = "ndarray")]

use std::collections::BTreeMap;

use gymnasium_core::GymnasiumError;
use gymnasium_envs::{NativeActionKind, NativeEnvCatalog, NativeEnvConfig, NativeVectorEnvConfig};

/// One legal combination of a row with options and the implementation it must resolve to,
/// written out independently of the catalog's own tables.
struct Combination {
    row: &'static str,
    options: &'static [(&'static str, &'static str)],
}

const fn combination(
    row: &'static str,
    options: &'static [(&'static str, &'static str)],
) -> Combination {
    Combination { row, options }
}

/// Combinations whose implementations build without the physics features.
const COMBINATIONS: &[Combination] = &[
    combination(
        "rs/classic_control/cart_pole",
        &[("action", "continuous"), ("task", "balance")],
    ),
    combination(
        "rs/classic_control/cart_pole",
        &[("action", "continuous"), ("task", "swingup")],
    ),
    combination(
        "rs/classic_control/cart_pole",
        &[("action", "discrete"), ("task", "balance")],
    ),
    combination("rs/classic_control/acrobot", &[("action", "discrete")]),
    combination(
        "rs/classic_control/mountain_car",
        &[("action", "continuous")],
    ),
    combination("rs/classic_control/mountain_car", &[("action", "discrete")]),
    combination(
        "rs/physics/lander",
        &[("action", "continuous"), ("dynamics", "hidden")],
    ),
    combination("rs/maze/maze", &[("task", "beacon")]),
    combination("rs/maze/maze", &[("task", "keys")]),
    combination("rs/maze/maze", &[("task", "recall")]),
    combination("rs/toy_text/grid_world", &[("map", "grid_world")]),
    combination("rs/toy_text/grid_world", &[("map", "frozen_lake")]),
    combination("rs/toy_text/grid_world", &[("map", "cliff_walking")]),
];

/// Combinations whose implementations need the `rapier` feature.
#[cfg(feature = "rapier")]
const RAPIER_COMBINATIONS: &[Combination] = &[
    combination("rs/classic_control/acrobot", &[("action", "continuous")]),
    combination(
        "rs/physics/lander",
        &[("action", "continuous"), ("dynamics", "fixed")],
    ),
    combination(
        "rs/physics/lander",
        &[("action", "discrete"), ("dynamics", "fixed")],
    ),
];

fn option_map(options: &[(&str, &str)]) -> BTreeMap<String, String> {
    options
        .iter()
        .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
        .collect()
}

fn combinations() -> Vec<&'static Combination> {
    let all = COMBINATIONS.iter();
    #[cfg(feature = "rapier")]
    let all = all.chain(RAPIER_COMBINATIONS);
    all.collect()
}

fn value_error_message(error: GymnasiumError) -> String {
    match error {
        GymnasiumError::ValueError(message) => message,
        other => panic!("expected a ValueError, got {other:?}"),
    }
}

#[cfg(feature = "rapier3d")]
#[test]
fn the_catalog_lists_thirty_nine_public_rows() {
    let catalog = NativeEnvCatalog::new().unwrap();
    assert_eq!(catalog.ids().len(), 39);
}

#[test]
fn public_ids_list_merged_rows_and_never_a_retired_id() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let ids = catalog.ids();
    for row in [
        "rs/classic_control/cart_pole",
        "rs/classic_control/mountain_car",
    ] {
        assert!(ids.contains(&row), "{row} must stay public");
    }
    assert!(ids.contains(&"rs/maze/maze"));
    assert!(ids.contains(&"rs/toy_text/grid_world"));
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), ids.len(), "ids() lists a row twice");
}

#[test]
fn every_declared_combination_resolves_to_its_implementation() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for combination in combinations() {
        let requested = option_map(combination.options);
        let variant = catalog
            .resolve(combination.row, &requested)
            .unwrap_or_else(|error| panic!("{} {requested:?}: {error}", combination.row));
        assert_eq!(variant.row_id(), combination.row);
        assert_eq!(variant.options(), &requested);

        let descriptor = catalog
            .descriptor_with_options(combination.row, &requested)
            .unwrap();
        assert_eq!(descriptor.id(), combination.row);
        assert_eq!(descriptor.options(), &requested);
        // A combination's descriptor is its implementation's, byte for byte.
        let retired_or_self = catalog
            .registry()
            .spec_with_identity(variant.identity())
            .unwrap();
        assert_eq!(descriptor.spec(), retired_or_self);
    }
}

#[test]
fn every_variant_listed_by_the_catalog_is_an_independently_pinned_combination() {
    let catalog = NativeEnvCatalog::new().unwrap();
    // A row is listed only when its default is compiled (acrobot needs
    // `rapier`), so only listed rows' combinations are walked here.
    let ids = catalog.ids();
    let expected: Vec<_> = combinations()
        .into_iter()
        .filter(|combination| ids.contains(&combination.row))
        .collect();
    let mut listed = 0;
    for id in ids.iter().copied() {
        let variants = catalog.variants(id).unwrap();
        if catalog.options(id).unwrap().is_empty() {
            assert_eq!(variants.len(), 1, "{id}");
            assert!(variants[0].options().is_empty());
            assert_eq!(variants[0].row_id(), id);
            continue;
        }
        for variant in variants {
            listed += 1;
            assert!(
                expected
                    .iter()
                    .any(|combination| combination.row == variant.row_id()
                        && option_map(combination.options) == *variant.options()),
                "unpinned variant {variant:?}"
            );
        }
    }
    assert_eq!(listed, expected.len());
}

#[test]
fn omitted_options_take_their_declared_defaults() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let options = catalog.options("rs/classic_control/cart_pole").unwrap();
    let declared: Vec<(&str, &[&str], &str)> = options
        .iter()
        .map(|option| (option.name(), option.values(), option.default()))
        .collect();
    assert_eq!(
        declared,
        [
            ("action", &["continuous", "discrete"][..], "continuous"),
            ("task", &["balance", "swingup"][..], "balance"),
        ]
    );

    let swingup = catalog
        .resolve(
            "rs/classic_control/cart_pole",
            &option_map(&[("task", "swingup")]),
        )
        .unwrap();
    assert_eq!(
        swingup.options(),
        &option_map(&[("action", "continuous"), ("task", "swingup")])
    );
    assert_eq!(swingup.row_id(), "rs/classic_control/cart_pole");

    let default = catalog
        .resolve("rs/toy_text/grid_world", &BTreeMap::new())
        .unwrap();
    assert_eq!(default.row_id(), "rs/toy_text/grid_world");
    assert_eq!(default.options(), &option_map(&[("map", "grid_world")]));
}

#[test]
fn a_row_descriptor_is_its_default_combination() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for (row, implementation) in [
        (
            "rs/classic_control/cart_pole",
            "rs/classic_control/cart_pole",
        ),
        (
            "rs/classic_control/mountain_car",
            "rs/classic_control/mountain_car",
        ),
        ("rs/maze/maze", "rs/maze/maze"),
        ("rs/toy_text/grid_world", "rs/toy_text/grid_world"),
    ] {
        let descriptor = catalog.descriptor(row).unwrap();
        assert_eq!(descriptor.id(), implementation, "{row}");
        assert_eq!(catalog.spec(row).unwrap().id(), implementation, "{row}");
        assert_eq!(catalog.canonical_id(row).unwrap(), row);
    }
    let cart_pole = catalog.descriptor("rs/classic_control/cart_pole").unwrap();
    assert_eq!(cart_pole.action_kind(), NativeActionKind::Continuous);
    assert!(
        catalog
            .continuous_ids()
            .contains(&"rs/classic_control/cart_pole")
    );
    assert!(catalog.discrete_ids().contains(&"rs/maze/maze"));
}

#[test]
fn an_unlisted_combination_is_refused_naming_the_legal_values() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let discrete_swingup = option_map(&[("action", "discrete"), ("task", "swingup")]);
    let message = value_error_message(
        catalog
            .resolve("rs/classic_control/cart_pole", &discrete_swingup)
            .unwrap_err(),
    );
    // The whole lists, so a stray separator or a lost pair shows.
    for expected in [
        "Environment 'rs/classic_control/cart_pole' has no variant action=discrete,task=swingup;",
        "legal combinations: action=continuous,task=balance; action=continuous,task=swingup; \
         action=discrete,task=balance",
    ] {
        assert!(
            message.contains(expected),
            "{expected:?} missing: {message}"
        );
    }
    let Err(construction) = catalog.make_family(
        NativeEnvConfig::new("rs/classic_control/cart_pole").with_options(discrete_swingup),
    ) else {
        panic!("an unlisted combination must not construct");
    };
    assert!(matches!(construction, GymnasiumError::ValueError(_)));
}

#[test]
fn an_unknown_option_or_value_is_refused_naming_the_legal_ones() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let message = value_error_message(
        catalog
            .resolve(
                "rs/classic_control/mountain_car",
                &option_map(&[("action", "hybrid")]),
            )
            .unwrap_err(),
    );
    assert!(message.contains("hybrid"), "{message}");
    assert!(message.contains("continuous, discrete"), "{message}");

    let message = value_error_message(
        catalog
            .resolve("rs/maze/maze", &option_map(&[("map", "keys")]))
            .unwrap_err(),
    );
    assert!(message.contains("'map'"), "{message}");
    assert!(message.contains("task"), "{message}");

    let message = value_error_message(
        catalog
            .resolve(
                "rs/classic_control/pendulum",
                &option_map(&[("action", "discrete")]),
            )
            .unwrap_err(),
    );
    assert!(message.contains("declares no options"), "{message}");

    let message = value_error_message(
        catalog
            .make_family(
                NativeEnvConfig::new("rs/classic_control/pendulum")
                    .with_option("action", "discrete"),
            )
            .err()
            .unwrap(),
    );
    assert!(message.contains("declares no options"), "{message}");
}

#[test]
fn discrete_forms_construct_through_the_action_option() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for (row, implementation) in [
        (
            "rs/classic_control/cart_pole",
            "rs/classic_control/cart_pole",
        ),
        ("rs/classic_control/acrobot", "rs/classic_control/acrobot"),
        (
            "rs/classic_control/mountain_car",
            "rs/classic_control/mountain_car",
        ),
    ] {
        let mut env = catalog
            .make_discrete(
                NativeEnvConfig::new(row)
                    .with_seed(5)
                    .with_option("action", "discrete"),
            )
            .unwrap_or_else(|error| panic!("{row}: {error}"));
        assert_eq!(env.env_id(), implementation);
        gymnasium_core::Env::reset(&mut env).unwrap();

        let vector = catalog
            .make_discrete_vector(
                NativeVectorEnvConfig::new(row, 2)
                    .with_seed(5)
                    .with_option("action", "discrete"),
            )
            .unwrap();
        assert_eq!(vector.env_id(), implementation);
        let batch = catalog
            .make_batch(NativeVectorEnvConfig::new(row, 2).with_option("action", "discrete"))
            .unwrap();
        assert_eq!(batch.env_id(), implementation);
    }
    // The default of every merged row is the continuous form, which the discrete door refuses.
    let refused = catalog
        .make_discrete(NativeEnvConfig::new("rs/classic_control/cart_pole"))
        .err()
        .unwrap();
    assert!(matches!(
        refused,
        GymnasiumError::UnsupportedEnvironmentCapability { .. }
    ));
}

#[test]
fn every_maze_task_routes_to_its_resident_twin_task() {
    use gymnasium_envs::device_tasks::{DeviceTask, MazeBeacon, MazeKeys, MazeRecall};

    let catalog = NativeEnvCatalog::new().unwrap();
    for (task, resident_task_id) in [
        ("beacon", <MazeBeacon as DeviceTask>::ID),
        ("keys", <MazeKeys as DeviceTask>::ID),
        ("recall", <MazeRecall as DeviceTask>::ID),
    ] {
        let variant = catalog
            .resolve("rs/maze/maze", &option_map(&[("task", task)]))
            .unwrap();
        assert_eq!(variant.row_id(), resident_task_id);
    }
}

/// Without `rapier` the acrobot row's default (the Control Suite swing-up) is not compiled, so the
/// row is not listed; its default is still the same combination and is refused naming the
/// feature, while the Gymnasium-exact discrete form keeps working.
#[cfg(not(feature = "rapier"))]
#[test]
fn without_rapier_the_acrobot_default_names_its_feature() {
    let catalog = NativeEnvCatalog::new().unwrap();
    assert!(!catalog.ids().contains(&"rs/classic_control/acrobot"));
    let message = value_error_message(
        catalog
            .resolve("rs/classic_control/acrobot", &BTreeMap::new())
            .unwrap_err(),
    );
    assert!(message.contains("`rapier`"), "{message}");
    assert!(message.contains("action=continuous"), "{message}");
    catalog
        .make_discrete(
            NativeEnvConfig::new("rs/classic_control/acrobot").with_option("action", "discrete"),
        )
        .unwrap();
}
