//! Byte-level golden for the seven classic-control parameter owners.
//!
//! The parameter schemas are a published contract: CLI `--param` names and listings, the Python
//! `params_schema()` dictionaries, catalog descriptors, search spaces and recorded levels all
//! quote them, and the cross-field validation messages are matched by callers and recorded
//! failures. This test renders, for every owner, the complete parameter and level schemas (every
//! field attribute, with round-trip-exact `f64` formatting), the flat-vector index constants, the
//! defaults in both host and device precision, every name and alias lookup, a targeted matrix of
//! validation errors whose first-failure order matters together with the values each accepted
//! case decodes to, and a digest of a deterministic sweep over field-boundary combinations. The output is compared with `tests/fixtures/classic_control_params.txt`.
//!
//! To change the contract on purpose, rerun with `GYMNASIUM_BLESS_PARAMS_GOLDEN=1` to rewrite the
//! fixture, then review the fixture diff as the contract change it is.

use std::fmt::{Debug, Write as _};

use gymnasium_core::{EnvParams, GymnasiumResult, ParamField, ParamKind, ParamSchema};
use gymnasium_envs::NativeEnvCatalog;
use gymnasium_envs::classic_control::acrobot_params as acrobot;
use gymnasium_envs::classic_control::acrobot_params::AcrobotParams;
use gymnasium_envs::classic_control::cart_pole_params as cart_pole;
use gymnasium_envs::classic_control::cart_pole_params::CartPoleParams;
use gymnasium_envs::classic_control::flappy_params as flappy;
use gymnasium_envs::classic_control::flappy_params::FlappyParams;
use gymnasium_envs::classic_control::mountain_car_continuous_params as mountain_car_continuous;
use gymnasium_envs::classic_control::mountain_car_continuous_params::MountainCarContinuousParams;
use gymnasium_envs::classic_control::mountain_car_params as mountain_car;
use gymnasium_envs::classic_control::mountain_car_params::MountainCarParams;
use gymnasium_envs::classic_control::pendulum_params as pendulum;
use gymnasium_envs::classic_control::pendulum_params::PendulumParams;
use gymnasium_envs::classic_control::point_mass_params as point_mass;
use gymnasium_envs::classic_control::point_mass_params::PointMassParams;

const FIXTURE: &str = include_str!("../fixtures/classic_control_params.txt");
const BLESS_VAR: &str = "GYMNASIUM_BLESS_PARAMS_GOLDEN";

/// Cases per owner in the boundary sweep.
const SWEEP_CASES: usize = 2048;

/// One owner's published surface, named independently of the code under test.
struct Owner<'fixture> {
    label: &'fixture str,
    catalog_id: &'fixture str,
    param_schema: ParamSchema,
    level_schema: Option<ParamSchema>,
    indices: &'fixture [(&'fixture str, usize)],
    count: usize,
    /// Targeted validation cases: a label and the field writes applied to the defaults.
    cases: &'fixture [(&'fixture str, &'fixture [(&'fixture str, f64)])],
}

fn result_text<T>(result: &GymnasiumResult<T>) -> String {
    match result {
        Ok(_) => "Ok".to_string(),
        Err(error) => format!("Err({error:?})"),
    }
}

/// Like [`result_text`], but an accepted vector also shows the decoded owner and its re-encoded
/// values, so a decode that maps a value to the wrong field or flag cannot pass as `Ok`.
fn decoded_text<P>(result: &GymnasiumResult<P>) -> String
where
    P: EnvParams + Debug,
{
    match result {
        Ok(params) => format!("Ok({params:?}) values={:?}", params.to_values()),
        Err(error) => format!("Err({error:?})"),
    }
}

fn write_schema(out: &mut String, title: &str, schema: ParamSchema) {
    writeln!(out, "  {title}: {} fields", schema.len()).unwrap();
    for (index, field) in schema.fields().iter().enumerate() {
        writeln!(out, "    [{index}] {field:?}").unwrap();
    }
}

/// FNV-1a over the sweep transcript; stable across platforms and toolchains.
fn fnv1a(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
}

/// Deterministic candidate values for one field: its default, the corners of its default range
/// and domain, and (rarely) a value just outside the domain so schema checks interleave.
fn sweep_value(field: &ParamField, draw: u64) -> f64 {
    if matches!(field.kind, ParamKind::Bool) {
        return [0.0, 1.0, 0.5][(draw % 3) as usize];
    }
    let (low, high) = field.domain;
    let (range_low, range_high) = field.default_range;
    match draw % 16 {
        0..=3 => field.default,
        4..=6 => range_low,
        7..=9 => range_high,
        10 | 11 => low,
        12 | 13 => high,
        14 => f64::midpoint(range_low, range_high),
        _ => high + 1.0,
    }
}

fn dump<P>(out: &mut String, owner: &Owner<'_>, catalog: &NativeEnvCatalog)
where
    P: EnvParams + Debug + Default + PartialEq,
{
    writeln!(out, "== {} ({}) ==", owner.label, owner.catalog_id).unwrap();

    assert_eq!(P::schema(), owner.param_schema, "{} schema()", owner.label);
    let level = owner.level_schema.unwrap_or(owner.param_schema);
    assert_eq!(P::level_schema(), level, "{} level_schema()", owner.label);
    // `catalog_id` names an implementation; publish through the row
    // combination that resolves to it.
    let variant = catalog
        .variants(owner.catalog_id)
        .unwrap_or_else(|error| panic!("{} variants: {error}", owner.catalog_id))
        .into_iter()
        .find(|variant| {
            catalog
                .descriptor_with_options(variant.row_id(), variant.options())
                .unwrap()
                .params_schema()
                == P::schema()
        })
        .unwrap_or_else(|| panic!("{} has no combination", owner.catalog_id));
    let published = catalog
        .descriptor_with_options(owner.catalog_id, variant.options())
        .unwrap_or_else(|error| panic!("{} descriptor: {error}", owner.catalog_id))
        .params_schema();
    assert_eq!(
        published.fields(),
        P::schema().fields(),
        "{} catalog descriptor publishes the owner's schema",
        owner.catalog_id
    );

    write_schema(out, "params", P::schema());
    match owner.level_schema {
        Some(level) => write_schema(out, "level", level),
        None => writeln!(out, "  level: the parameter schema").unwrap(),
    }

    writeln!(out, "  count: {}", owner.count).unwrap();
    assert_eq!(owner.count, P::schema().len(), "{} count", owner.label);
    for &(name, index) in owner.indices {
        writeln!(out, "  index {name} = {index}").unwrap();
    }
    for (index, field) in P::schema().fields().iter().enumerate() {
        for name in std::iter::once(&field.name).chain(field.aliases) {
            let found = P::schema().index_of(name);
            writeln!(out, "  lookup {name} -> {found:?}").unwrap();
            assert_eq!(found, Some(index), "{} lookup {name}", owner.label);
        }
    }

    let defaults = P::defaults();
    assert_eq!(
        defaults,
        P::default(),
        "{} defaults() == default()",
        owner.label
    );
    writeln!(out, "  defaults: {defaults:?}").unwrap();
    writeln!(out, "  values: {:?}", defaults.to_values()).unwrap();
    writeln!(out, "  f32 values: {:?}", defaults.to_f32_values()).unwrap();
    writeln!(out, "  is_default: {}", defaults.is_default()).unwrap();
    writeln!(out, "  text: {}", defaults.to_text()).unwrap();
    writeln!(out, "  validate: {}", result_text(&defaults.validate())).unwrap();

    let schema = P::schema();
    for &(label, writes) in owner.cases {
        let mut values = schema.default_values();
        for &(name, value) in writes {
            let index = schema
                .index_of(name)
                .unwrap_or_else(|| panic!("{} has no field {name}", owner.label));
            values[index] = value;
        }
        let validate = P::from_values(&values).and_then(|params| params.validate());
        let checked = P::from_values_checked(&values);
        writeln!(out, "  case {label}: {writes:?}").unwrap();
        writeln!(out, "    validate: {}", result_text(&validate)).unwrap();
        writeln!(out, "    checked: {}", decoded_text(&checked)).unwrap();
    }
    for (label, values) in [
        ("short vector", vec![0.0; schema.len() - 1]),
        ("long vector", vec![0.0; schema.len() + 1]),
    ] {
        writeln!(
            out,
            "  case {label}: checked: {}",
            result_text(&P::from_values_checked(&values))
        )
        .unwrap();
    }

    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ owner.count as u64;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let (mut validate_errors, mut checked_errors) = (0usize, 0usize);
    let mut distinct = std::collections::BTreeSet::new();
    for _ in 0..SWEEP_CASES {
        let values: Vec<f64> = schema
            .fields()
            .iter()
            .map(|field| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                sweep_value(field, state >> 33)
            })
            .collect();
        let validate = P::from_values(&values).and_then(|params| params.validate());
        let checked = P::from_values_checked(&values);
        validate_errors += usize::from(validate.is_err());
        checked_errors += usize::from(checked.is_err());
        let line = format!(
            "{values:?} {} {}\n",
            result_text(&validate),
            decoded_text(&checked)
        );
        fnv1a(&mut hash, line.as_bytes());
        if let Err(error) = &validate {
            distinct.insert(format!("{error:?}"));
        }
    }
    writeln!(
        out,
        "  sweep: cases={SWEEP_CASES} validate_errors={validate_errors} \
         checked_errors={checked_errors} distinct_validate_errors={} fnv1a=0x{hash:016x}",
        distinct.len()
    )
    .unwrap();
}

fn render() -> String {
    let catalog = NativeEnvCatalog::new().expect("native catalog");
    let mut out = String::new();

    dump::<AcrobotParams>(
        &mut out,
        &Owner {
            label: "AcrobotParams",
            catalog_id: "rs/classic_control/acrobot",
            param_schema: acrobot::ACROBOT_PARAM_SCHEMA,
            level_schema: Some(acrobot::ACROBOT_LEVEL_SCHEMA),
            indices: &[
                ("IDX_LINK_LENGTH_1", acrobot::IDX_LINK_LENGTH_1),
                ("IDX_LINK_MASS_1", acrobot::IDX_LINK_MASS_1),
                ("IDX_LINK_MASS_2", acrobot::IDX_LINK_MASS_2),
                ("IDX_LINK_COM_POS_1", acrobot::IDX_LINK_COM_POS_1),
                ("IDX_LINK_COM_POS_2", acrobot::IDX_LINK_COM_POS_2),
                ("IDX_LINK_MOI", acrobot::IDX_LINK_MOI),
                ("IDX_GRAVITY", acrobot::IDX_GRAVITY),
                ("IDX_RESET_BOUND", acrobot::IDX_RESET_BOUND),
                ("IDX_DT", acrobot::IDX_DT),
                ("IDX_MAX_VEL_1", acrobot::IDX_MAX_VEL_1),
                ("IDX_MAX_VEL_2", acrobot::IDX_MAX_VEL_2),
                ("IDX_TORQUE_MAGNITUDE", acrobot::IDX_TORQUE_MAGNITUDE),
            ],
            count: acrobot::ACROBOT_PARAM_COUNT,
            cases: &[
                (
                    "reset above the tighter limit",
                    &[("reset_bound", 3.0), ("max_vel_1", 2.0)],
                ),
                (
                    "reset above the second limit",
                    &[("reset_bound", 3.0), ("max_vel_2", 1.5)],
                ),
                ("reset out of domain", &[("reset_bound", 4.0)]),
            ],
        },
        &catalog,
    );

    dump::<CartPoleParams>(
        &mut out,
        &Owner {
            label: "CartPoleParams",
            catalog_id: "rs/classic_control/cart_pole",
            param_schema: cart_pole::CART_POLE_PARAM_SCHEMA,
            level_schema: Some(cart_pole::CART_POLE_LEVEL_SCHEMA),
            indices: &[
                ("IDX_GRAVITY", cart_pole::IDX_GRAVITY),
                ("IDX_MASS_CART", cart_pole::IDX_MASS_CART),
                ("IDX_MASS_POLE", cart_pole::IDX_MASS_POLE),
                ("IDX_LENGTH", cart_pole::IDX_LENGTH),
                ("IDX_FORCE_MAG", cart_pole::IDX_FORCE_MAG),
                ("IDX_RESET_LOW", cart_pole::IDX_RESET_LOW),
                ("IDX_RESET_HIGH", cart_pole::IDX_RESET_HIGH),
                (
                    "IDX_SUTTON_BARTO_REWARD",
                    cart_pole::IDX_SUTTON_BARTO_REWARD,
                ),
                ("IDX_TAU", cart_pole::IDX_TAU),
                ("IDX_X_THRESHOLD", cart_pole::IDX_X_THRESHOLD),
                (
                    "IDX_THETA_THRESHOLD_RADIANS",
                    cart_pole::IDX_THETA_THRESHOLD_RADIANS,
                ),
            ],
            count: cart_pole::CART_POLE_PARAM_COUNT,
            cases: &[
                ("empty reset range", &[("reset_low", 0.05)]),
                (
                    "inverted reset range",
                    &[("reset_low", 0.5), ("reset_high", 0.1)],
                ),
                (
                    "reset beyond theta",
                    &[("reset_low", -0.3), ("reset_high", 0.3)],
                ),
                ("reset beyond x", &[("x_threshold", 0.01)]),
                ("reward flag on", &[("sutton_barto_reward", 1.0)]),
                ("reward flag not boolean", &[("sutton_barto_reward", 0.5)]),
                ("gravity out of domain", &[("gravity", -1.0)]),
                ("gravity NaN", &[("gravity", f64::NAN)]),
            ],
        },
        &catalog,
    );

    dump::<FlappyParams>(
        &mut out,
        &Owner {
            label: "FlappyParams",
            catalog_id: "rs/classic_control/flappy",
            param_schema: flappy::FLAPPY_PARAM_SCHEMA,
            level_schema: None,
            indices: &[
                ("IDX_GRAVITY", flappy::IDX_GRAVITY),
                ("IDX_FLAP_VELOCITY", flappy::IDX_FLAP_VELOCITY),
                ("IDX_SCROLL_SPEED", flappy::IDX_SCROLL_SPEED),
                ("IDX_GAP_HALF_HEIGHT", flappy::IDX_GAP_HALF_HEIGHT),
                ("IDX_GAP_DRAW_LOW", flappy::IDX_GAP_DRAW_LOW),
                ("IDX_GAP_DRAW_SPAN", flappy::IDX_GAP_DRAW_SPAN),
            ],
            count: flappy::FLAPPY_PARAM_COUNT,
            cases: &[
                ("draw leaves the frame", &[("gap_draw_span", 14.0)]),
                (
                    "draw leaves the frame fractionally",
                    &[("gap_draw_low", 6.25), ("gap_draw_span", 9.875)],
                ),
                ("draw touches the frame edge", &[("gap_draw_low", 6.0)]),
            ],
        },
        &catalog,
    );

    let track_cases: &[(&str, &[(&str, f64)])] = &[
        ("empty reset range", &[("reset_low", -0.4)]),
        (
            "collapsed track",
            &[("min_position", 0.0), ("max_position", 0.0)],
        ),
        (
            "reset below the track",
            &[("reset_low", -1.2), ("min_position", -1.0)],
        ),
        (
            "reset above the track",
            &[
                ("reset_high", 0.55),
                ("max_position", 0.5),
                ("goal_position", 0.5),
            ],
        ),
        (
            "goal above the track",
            &[("goal_position", 0.55), ("max_position", 0.5)],
        ),
        (
            "goal velocity above the clamp",
            &[("goal_velocity", 0.07), ("max_speed", 0.05)],
        ),
        (
            "negative goal velocity above the clamp",
            &[("goal_velocity", -0.06), ("max_speed", 0.05)],
        ),
        (
            "every track rule at once",
            &[
                ("reset_low", 0.0),
                ("reset_high", -0.1),
                ("min_position", 0.0),
                ("max_position", 0.0),
                ("goal_position", 0.5),
                ("goal_velocity", 0.07),
                ("max_speed", 0.05),
            ],
        ),
        (
            "track rules after the reset range",
            &[
                ("min_position", 0.0),
                ("max_position", 0.0),
                ("goal_position", 0.5),
                ("goal_velocity", 0.07),
                ("max_speed", 0.05),
            ],
        ),
        (
            "goal rules after the track",
            &[
                ("goal_position", 0.55),
                ("max_position", 0.5),
                ("goal_velocity", 0.07),
                ("max_speed", 0.05),
            ],
        ),
        ("force out of domain", &[("force", 0.0)]),
    ];

    dump::<MountainCarParams>(
        &mut out,
        &Owner {
            label: "MountainCarParams",
            catalog_id: "rs/classic_control/mountain_car",
            param_schema: mountain_car::MOUNTAIN_CAR_PARAM_SCHEMA,
            level_schema: Some(mountain_car::MOUNTAIN_CAR_LEVEL_SCHEMA),
            indices: &[
                ("IDX_FORCE", mountain_car::IDX_FORCE),
                ("IDX_GRAVITY", mountain_car::IDX_GRAVITY),
                ("IDX_GOAL_POSITION", mountain_car::IDX_GOAL_POSITION),
                ("IDX_GOAL_VELOCITY", mountain_car::IDX_GOAL_VELOCITY),
                ("IDX_RESET_LOW", mountain_car::IDX_RESET_LOW),
                ("IDX_RESET_HIGH", mountain_car::IDX_RESET_HIGH),
                ("IDX_MIN_POSITION", mountain_car::IDX_MIN_POSITION),
                ("IDX_MAX_POSITION", mountain_car::IDX_MAX_POSITION),
                ("IDX_MAX_SPEED", mountain_car::IDX_MAX_SPEED),
            ],
            count: mountain_car::MOUNTAIN_CAR_PARAM_COUNT,
            cases: track_cases,
        },
        &catalog,
    );

    let continuous_cases: Vec<(&str, &[(&str, f64)])> = track_cases
        .iter()
        .copied()
        .filter(|(label, _)| *label != "force out of domain")
        .chain([
            (
                "collapsed action bounds",
                &[("min_action", 0.0), ("max_action", 0.0)][..],
            ),
            (
                "action bounds after every track rule",
                &[
                    ("reset_low", 0.0),
                    ("reset_high", -0.1),
                    ("min_position", 0.0),
                    ("max_position", 0.0),
                    ("goal_velocity", 0.07),
                    ("max_speed", 0.05),
                    ("min_action", 0.0),
                    ("max_action", 0.0),
                ][..],
            ),
            (
                "action bounds after the goal velocity",
                &[
                    ("goal_velocity", 0.07),
                    ("max_speed", 0.05),
                    ("min_action", 0.0),
                    ("max_action", 0.0),
                ][..],
            ),
            ("power out of domain", &[("power", 0.0)][..]),
        ])
        .collect();
    dump::<MountainCarContinuousParams>(
        &mut out,
        &Owner {
            label: "MountainCarContinuousParams",
            catalog_id: "rs/classic_control/mountain_car",
            param_schema: mountain_car_continuous::MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA,
            level_schema: Some(mountain_car_continuous::MOUNTAIN_CAR_CONTINUOUS_LEVEL_SCHEMA),
            indices: &[
                ("IDX_POWER", mountain_car_continuous::IDX_POWER),
                ("IDX_GRAVITY", mountain_car_continuous::IDX_GRAVITY),
                (
                    "IDX_GOAL_POSITION",
                    mountain_car_continuous::IDX_GOAL_POSITION,
                ),
                (
                    "IDX_GOAL_VELOCITY",
                    mountain_car_continuous::IDX_GOAL_VELOCITY,
                ),
                ("IDX_RESET_LOW", mountain_car_continuous::IDX_RESET_LOW),
                ("IDX_RESET_HIGH", mountain_car_continuous::IDX_RESET_HIGH),
                (
                    "IDX_MIN_POSITION",
                    mountain_car_continuous::IDX_MIN_POSITION,
                ),
                (
                    "IDX_MAX_POSITION",
                    mountain_car_continuous::IDX_MAX_POSITION,
                ),
                ("IDX_MAX_SPEED", mountain_car_continuous::IDX_MAX_SPEED),
                ("IDX_MIN_ACTION", mountain_car_continuous::IDX_MIN_ACTION),
                ("IDX_MAX_ACTION", mountain_car_continuous::IDX_MAX_ACTION),
            ],
            count: mountain_car_continuous::MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT,
            cases: &continuous_cases,
        },
        &catalog,
    );

    dump::<PendulumParams>(
        &mut out,
        &Owner {
            label: "PendulumParams",
            catalog_id: "rs/classic_control/pendulum",
            param_schema: pendulum::PENDULUM_PARAM_SCHEMA,
            level_schema: Some(pendulum::PENDULUM_LEVEL_SCHEMA),
            indices: &[
                ("IDX_GRAVITY", pendulum::IDX_GRAVITY),
                ("IDX_MASS", pendulum::IDX_MASS),
                ("IDX_LENGTH", pendulum::IDX_LENGTH),
                ("IDX_RESET_THETA_BOUND", pendulum::IDX_RESET_THETA_BOUND),
                (
                    "IDX_RESET_THETADOT_BOUND",
                    pendulum::IDX_RESET_THETADOT_BOUND,
                ),
                ("IDX_DT", pendulum::IDX_DT),
                ("IDX_MAX_SPEED", pendulum::IDX_MAX_SPEED),
                ("IDX_MAX_TORQUE", pendulum::IDX_MAX_TORQUE),
            ],
            count: pendulum::PENDULUM_PARAM_COUNT,
            cases: &[
                ("reset velocity above the clamp", &[("max_speed", 0.5)]),
                (
                    "widened reset velocity above the clamp",
                    &[("reset_thetadot_bound", 7.5), ("max_speed", 7.25)],
                ),
                (
                    "reset velocity out of domain",
                    &[("reset_thetadot_bound", 9.0)],
                ),
                ("alias name resolves", &[("g", 3.5)]),
            ],
        },
        &catalog,
    );

    dump::<PointMassParams>(
        &mut out,
        &Owner {
            label: "PointMassParams",
            catalog_id: "rs/classic_control/point_mass",
            param_schema: point_mass::POINT_MASS_PARAM_SCHEMA,
            level_schema: Some(point_mass::POINT_MASS_LEVEL_SCHEMA),
            indices: &[
                ("IDX_DRAG", point_mass::IDX_DRAG),
                ("IDX_ACTION_COST", point_mass::IDX_ACTION_COST),
                ("IDX_RESET_RADIUS_LOW", point_mass::IDX_RESET_RADIUS_LOW),
                ("IDX_RESET_RADIUS_HIGH", point_mass::IDX_RESET_RADIUS_HIGH),
                ("IDX_ARENA_BOUND", point_mass::IDX_ARENA_BOUND),
                ("IDX_MAX_SPEED", point_mass::IDX_MAX_SPEED),
                ("IDX_DT", point_mass::IDX_DT),
                ("IDX_ACTION_LOW_X", point_mass::IDX_ACTION_LOW_X),
                ("IDX_ACTION_LOW_Y", point_mass::IDX_ACTION_LOW_Y),
                ("IDX_ACTION_HIGH_X", point_mass::IDX_ACTION_HIGH_X),
                ("IDX_ACTION_HIGH_Y", point_mass::IDX_ACTION_HIGH_Y),
            ],
            count: point_mass::POINT_MASS_PARAM_COUNT,
            cases: &[
                ("empty reset ring", &[("reset_radius_low", 2.5)]),
                ("ring outside the arena", &[("arena_bound", 2.0)]),
                (
                    "collapsed x action",
                    &[("action_low_x", 0.0), ("action_high_x", 0.0)],
                ),
                (
                    "collapsed y action",
                    &[("action_low_y", 0.0), ("action_high_y", 0.0)],
                ),
                (
                    "every ring and action rule at once",
                    &[
                        ("reset_radius_low", 2.5),
                        ("reset_radius_high", 2.5),
                        ("arena_bound", 2.0),
                        ("action_low_x", 0.0),
                        ("action_high_x", 0.0),
                    ],
                ),
                (
                    "action rule after the arena",
                    &[
                        ("arena_bound", 2.0),
                        ("action_low_y", 0.0),
                        ("action_high_y", 0.0),
                    ],
                ),
            ],
        },
        &catalog,
    );

    out
}

#[test]
fn classic_control_parameter_owners_match_their_byte_golden() {
    let actual = render();
    if std::env::var_os(BLESS_VAR).is_some() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/classic_control_params.txt"
        );
        std::fs::write(path, &actual).expect("rewrite the parameter golden");
        return;
    }
    if actual != FIXTURE {
        let line = actual
            .lines()
            .zip(FIXTURE.lines())
            .position(|(actual, expected)| actual != expected)
            .unwrap_or_else(|| actual.lines().count().min(FIXTURE.lines().count()));
        panic!(
            "the classic-control parameter contract changed (schemas, defaults, index constants \
             or validation messages and their order) at line {}:\n  expected: {:?}\n  actual:   \
             {:?}\nIf the change is intentional, rerun with {BLESS_VAR}=1 and review the diff of \
             tests/fixtures/classic_control_params.txt as a contract change.",
            line + 1,
            FIXTURE.lines().nth(line),
            actual.lines().nth(line),
        );
    }
}
