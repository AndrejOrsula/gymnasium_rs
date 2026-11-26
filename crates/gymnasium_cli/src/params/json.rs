//! `gymnasium.params/1` and `gymnasium.params/3`: one native row's parameter and level schema
//! as JSON.
//!
//! The document is emission only. [`ParamField`] holds `&'static` data and cannot be
//! deserialized, so consumers (atune's `SpaceSchema` import, Oniro's `[train.env_params]`
//! validation) decode it with their own types. Its shape is therefore fixed here, by private
//! `Serialize` structs, rather than by `gymnasium_core`'s optional derives:
//!
//! - Keys appear in declaration order: the document's `schema`, `id`, `options`, `fields`, `init_fields`;
//!   each field's `name`, `aliases`, `kind`, `mutability`, `scale`, `domain`, `default`,
//!   `default_range`, `doc`. Struct serialization fixes that order whatever `serde_json`'s map
//!   features are, and `to_string_pretty` indents by two spaces; the document ends in a newline.
//! - `kind`, `mutability` and `scale` use the core's lowercase `as_str` tokens
//!   (`f64`/`i64`/`bool`, `dynamic`/`static`, `linear`/`log`), the spellings the text codec and
//!   the optimiser DSL already publish, not serde's variant names.
//! - Every number is the field's `f64` transport value in `serde_json`'s shortest round-trip
//!   form, whatever its kind: `5.0`, not `5`; `0.0`/`1.0` for a bool.
//! - JSON has no infinity, so an unbounded domain side is `null` (`-inf` low, `+inf` high). Any
//!   other non-finite value (NaN anywhere, a non-finite default or default-range end, `+inf` as a
//!   low bound or `-inf` as a high one) is refused, never written.
//! - `fields` is the parameter schema in schema order; `init_fields` is the level schema's
//!   [`INIT_PREFIX`] fields in level-schema order. A level schema's other fields must be
//!   parameter fields unchanged, so `fields` already carries them.
//!
//! `gymnasium.params/1` names the public row and describes its default combination.
//! Its additive `options` map records the complete resolved defaults; field schemas retain
//! their existing meaning.
//! `gymnasium.params/3` adds the row's options beside it: keys `schema`, `id`, `options` (each
//! `name`, `values`, `default`, in declaration order) and `variants`, one per legal combination
//! this build registers, default first, each with `options` (the full name-to-value map, in name
//! order), `fields` and `init_fields` under
//! the `/1` field rules. A row without options has an empty `options` list and one variant with
//! an empty map.
//!
//! Version 3 drops version 2's per-variant implementation ID: a variant is the row ID plus its
//! options. Version 2 is retained only at its pinned historical revisions; it is never
//! relabeled as version 3.
//!
//! The specification and a fixture per native row are checked in; no `params --json` flag
//! reaches this outside tests yet.

use std::collections::BTreeMap;

use envs::{
    AirHockeyParams, BallBeamParams, BlackjackParams, BlockTowerParams, CartpoleSwingupParams,
    CellGardenParams, CliffWalkingParams, EchoLocateParams, FlockingParams, FluidHerdingParams,
    FourInARowParams, FrozenLakeParams, FurutaPendulumParams, GridWorldParams, HiddenLanderParams,
    KnapsackParams, MazeBeaconParams, MazeKeysParams, MazeRecallParams, PaddleBallParams,
    PatternSculptingParams, Quadrotor2DParams, ReversiParams, ShepherdParams, TargetTrackingParams,
    TaxiParams, TspParams, VolleyballParams, WildfireParams,
};
use gymnasium::envs::{self, NativeEnvCatalog, NativeEnvDescriptor};
use gymnasium::{EnvParams, INIT_PREFIX, ParamField, ParamSchema};
use serde::Serialize;

use crate::{CliError, CliResult};

/// Document identifier and major version. Additive changes (a new key) stay inside version 1;
/// a breaking change publishes a new identifier alongside this one.
pub(crate) const SCHEMA_ID: &str = "gymnasium.params/1";

/// The options-aware document, published beside [`SCHEMA_ID`].
pub(crate) const SCHEMA_ID_V3: &str = "gymnasium.params/3";

#[derive(Debug, Serialize)]
struct Document<'id> {
    schema: &'static str,
    id: &'id str,
    options: BTreeMap<String, String>,
    fields: Vec<Field>,
    init_fields: Vec<Field>,
}

#[derive(Debug, Serialize)]
struct DocumentV3<'id> {
    schema: &'static str,
    id: &'id str,
    options: Vec<OptionEntry>,
    variants: Vec<Variant>,
}

#[derive(Debug, Serialize)]
struct OptionEntry {
    name: &'static str,
    values: &'static [&'static str],
    default: &'static str,
}

#[derive(Debug, Serialize)]
struct Variant {
    options: BTreeMap<String, String>,
    fields: Vec<Field>,
    init_fields: Vec<Field>,
}

#[derive(Debug, Serialize)]
struct Field {
    name: &'static str,
    aliases: &'static [&'static str],
    kind: &'static str,
    mutability: &'static str,
    scale: &'static str,
    domain: [Option<f64>; 2],
    default: f64,
    default_range: [f64; 2],
    doc: &'static str,
}

impl Field {
    fn new(field: &ParamField) -> CliResult<Self> {
        let (low, high) = field.domain;
        let (range_low, range_high) = field.default_range;
        Ok(Self {
            name: field.name,
            aliases: field.aliases,
            kind: field.kind.as_str(),
            mutability: field.mutability.as_str(),
            scale: field.scale.as_str(),
            domain: [
                domain_bound(field, low, f64::NEG_INFINITY)?,
                domain_bound(field, high, f64::INFINITY)?,
            ],
            default: finite(field, "default", field.default)?,
            default_range: [
                finite(field, "default range low", range_low)?,
                finite(field, "default range high", range_high)?,
            ],
            doc: field.doc,
        })
    }
}

/// A finite bound as itself; the infinity on its own side (`unbounded`) as `null`.
fn domain_bound(field: &ParamField, value: f64, unbounded: f64) -> CliResult<Option<f64>> {
    if value == unbounded {
        return Ok(None);
    }
    finite(field, "domain bound", value).map(Some)
}

fn finite(field: &ParamField, what: &str, value: f64) -> CliResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(CliError::unsupported(format!(
            "parameter `{}` has a non-finite {what} ({value}), which {SCHEMA_ID} cannot encode",
            field.name
        )))
    }
}

/// The `fields` and `init_fields` lists of one implementation's two schemas.
fn field_lists(id: &str, params: ParamSchema, level: ParamSchema) -> CliResult<[Vec<Field>; 2]> {
    let mut init_fields = Vec::new();
    for field in level.fields() {
        if field.name.starts_with(INIT_PREFIX) {
            init_fields.push(Field::new(field)?);
        } else if !params.fields().iter().any(|param| param == field) {
            return Err(CliError::unsupported(format!(
                "environment '{id}' publishes level field `{}`, which is neither an `{INIT_PREFIX}` \
                 field nor an unchanged parameter field",
                field.name
            )));
        }
    }
    let fields = params
        .fields()
        .iter()
        .map(Field::new)
        .collect::<CliResult<_>>()?;
    Ok([fields, init_fields])
}

fn pretty<T: Serialize>(document: &T) -> CliResult<String> {
    let mut rendered = serde_json::to_string_pretty(document).map_err(|error| {
        CliError::unsupported(format!("cannot serialize a params document: {error}"))
    })?;
    rendered.push('\n');
    Ok(rendered)
}

/// Render one environment's `gymnasium.params/1` document from its two schemas.
pub(crate) fn render_document(
    id: &str,
    params: ParamSchema,
    level: ParamSchema,
) -> CliResult<String> {
    let [fields, init_fields] = field_lists(id, params, level)?;
    pretty(&Document {
        schema: SCHEMA_ID,
        id,
        options: BTreeMap::new(),
        fields,
        init_fields,
    })
}

/// Render the `gymnasium.params/1` document of the native row `id` (canonical or alias): the
/// row's ID with its default combination's schemas, as the catalog publishes them.
pub(crate) fn native_document(catalog: &NativeEnvCatalog, id: &str) -> CliResult<String> {
    let descriptor = catalog.descriptor(id)?;
    let (params, level) = implementation_schemas(&descriptor)?;
    let row = catalog_row_id(catalog, id)?;
    let [fields, init_fields] = field_lists(&row, params, level)?;
    pretty(&Document {
        schema: SCHEMA_ID,
        id: &row,
        options: descriptor.options().clone(),
        fields,
        init_fields,
    })
}

/// Render the `gymnasium.params/3` document of the native row `id` (canonical or alias).
pub(crate) fn native_document_v3(catalog: &NativeEnvCatalog, id: &str) -> CliResult<String> {
    let row = catalog_row_id(catalog, id)?;
    let options = catalog
        .options(&row)?
        .iter()
        .map(|option| OptionEntry {
            name: option.name(),
            values: option.values(),
            default: option.default(),
        })
        .collect();
    let variants = row_variants(catalog, &row)?
        .into_iter()
        .map(|(options, descriptor)| {
            let (params, level) = implementation_schemas(&descriptor)?;
            let [fields, init_fields] = field_lists(descriptor.id(), params, level)?;
            Ok(Variant {
                options,
                fields,
                init_fields,
            })
        })
        .collect::<CliResult<_>>()?;
    pretty(&DocumentV3 {
        schema: SCHEMA_ID_V3,
        id: &row,
        options,
        variants,
    })
}

/// Every legal option combination of `row` with the descriptor it resolves to; a resident-only
/// row is its one implementation with no options.
fn row_variants<'a>(
    catalog: &'a NativeEnvCatalog,
    row: &str,
) -> CliResult<Vec<(BTreeMap<String, String>, NativeEnvDescriptor<'a>)>> {
    if catalog.resident_only_ids().contains(&row) {
        return Ok(vec![(BTreeMap::new(), catalog.descriptor(row)?)]);
    }
    catalog
        .variants(row)?
        .into_iter()
        .map(|variant| {
            let descriptor =
                catalog.descriptor_with_options(variant.row_id(), variant.options())?;
            Ok((variant.options().clone(), descriptor))
        })
        .collect()
}

/// The public row an ID names; a resident-only row is its own.
fn catalog_row_id(catalog: &NativeEnvCatalog, id: &str) -> CliResult<String> {
    if catalog.resident_only_ids().contains(&id) {
        return Ok(id.to_owned());
    }
    Ok(catalog.canonical_id(id)?)
}

/// The parameter schema a descriptor publishes, with the level schema of its implementation's
/// parameter owner.
fn implementation_schemas(
    descriptor: &NativeEnvDescriptor<'_>,
) -> CliResult<(ParamSchema, ParamSchema)> {
    let params = descriptor.params_schema();
    let Some((owner_params, level)) = owner_schemas(descriptor.id(), descriptor.options()) else {
        return Err(CliError::unsupported(format!(
            "no level schema owner is known for native implementation '{}'",
            descriptor.id()
        )));
    };
    // The catalog descriptor publishes only the parameter schema, so the level schema comes from
    // the implementation's parameter owner; one mapped to the wrong owner is refused, never
    // emitted.
    if owner_params != params {
        return Err(CliError::unsupported(format!(
            "the parameter owner mapped to native implementation '{}' publishes a different \
             parameter schema than the catalog",
            descriptor.id()
        )));
    }
    Ok((params, level))
}

/// The parameter and level schemas of the parameter owner behind a canonical native ID.
fn owner_schemas(
    id: &str,
    options: &BTreeMap<String, String>,
) -> Option<(ParamSchema, ParamSchema)> {
    use envs::classic_control::acrobot_params::AcrobotParams;
    use envs::classic_control::cart_pole_params::CartPoleParams;
    use envs::classic_control::flappy_params::FlappyParams;
    use envs::classic_control::mountain_car_continuous_params::MountainCarContinuousParams;
    use envs::classic_control::mountain_car_params::MountainCarParams;
    use envs::classic_control::pendulum_params::PendulumParams;
    use envs::classic_control::point_mass_params::PointMassParams;

    fn owner<P: EnvParams>() -> (ParamSchema, ParamSchema) {
        (P::schema(), P::level_schema())
    }

    let value = |name: &str| options.get(name).map(String::as_str);
    match id {
        envs::HIDDEN_LANDER_ID if value("dynamics") == Some("hidden") => {
            return Some(owner::<HiddenLanderParams>());
        }
        envs::CART_POLE_ID => {
            return Some(if value("action") == Some("discrete") {
                owner::<CartPoleParams>()
            } else {
                owner::<CartpoleSwingupParams>()
            });
        }
        envs::ACROBOT_ID => {
            #[cfg(feature = "rapier")]
            if value("action") == Some("continuous") {
                return Some(owner::<envs::AcrobotSwingupParams>());
            }
            return Some(owner::<AcrobotParams>());
        }
        envs::MOUNTAIN_CAR_ID => {
            return Some(if value("action") == Some("discrete") {
                owner::<MountainCarParams>()
            } else {
                owner::<MountainCarContinuousParams>()
            });
        }
        envs::GRID_WORLD_ID => {
            return Some(match value("map") {
                Some("frozen_lake") => owner::<FrozenLakeParams>(),
                Some("cliff_walking") => owner::<CliffWalkingParams>(),
                _ => owner::<GridWorldParams>(),
            });
        }
        envs::MAZE_ID => {
            return Some(match value("task") {
                Some("keys") => owner::<MazeKeysParams>(),
                Some("recall") => owner::<MazeRecallParams>(),
                _ => owner::<MazeBeaconParams>(),
            });
        }
        _ => {}
    }
    Some(match id {
        envs::BALL_BEAM_ID => owner::<BallBeamParams>(),
        envs::FURUTA_PENDULUM_ID => owner::<FurutaPendulumParams>(),
        envs::QUADROTOR_2D_ID => owner::<Quadrotor2DParams>(),
        envs::FLAPPY_ID => owner::<FlappyParams>(),
        envs::PENDULUM_ID => owner::<PendulumParams>(),
        envs::POINT_MASS_ID => owner::<PointMassParams>(),
        envs::BLACKJACK_ID => owner::<BlackjackParams>(),
        envs::TAXI_ID => owner::<TaxiParams>(),
        envs::FOUR_IN_A_ROW_ID => owner::<FourInARowParams>(),
        envs::REVERSI_ID => owner::<ReversiParams>(),
        envs::TSP_ID => owner::<TspParams>(),
        envs::KNAPSACK_ID => owner::<KnapsackParams>(),
        envs::BLOCK_TOWER_ID => owner::<BlockTowerParams>(),
        envs::FLOCKING_ID => owner::<FlockingParams>(),
        envs::TARGET_TRACKING_ID => owner::<TargetTrackingParams>(),
        envs::VOLLEYBALL_ID => owner::<VolleyballParams>(),
        envs::AIR_HOCKEY_ID => owner::<AirHockeyParams>(),
        envs::PADDLE_BALL_ID => owner::<PaddleBallParams>(),
        envs::FLUID_HERDING_ID => owner::<FluidHerdingParams>(),
        envs::WILDFIRE_ID => owner::<WildfireParams>(),
        envs::PATTERN_SCULPTING_ID => owner::<PatternSculptingParams>(),
        envs::CELL_GARDEN_ID => owner::<CellGardenParams>(),
        envs::ECHO_LOCATE_ID => owner::<EchoLocateParams>(),
        envs::SHEPHERD_ID => owner::<ShepherdParams>(),
        #[cfg(feature = "rapier")]
        envs::LANDER_ID => owner::<envs::LanderParams>(),
        #[cfg(feature = "rapier")]
        envs::PUSHER_ID => owner::<envs::PusherParams>(),
        #[cfg(feature = "rapier")]
        envs::REACHER_ID => owner::<envs::ReacherParams>(),
        #[cfg(feature = "rapier")]
        envs::HALF_CHEETAH_ID => owner::<envs::HalfCheetahParams>(),
        #[cfg(feature = "rapier")]
        envs::HOPPER_ID => owner::<envs::HopperParams>(),
        #[cfg(feature = "rapier")]
        envs::WALKER2D_ID => owner::<envs::Walker2dParams>(),
        #[cfg(feature = "rapier")]
        envs::FINGER_SPIN_ID => owner::<envs::FingerSpinParams>(),
        #[cfg(feature = "rapier")]
        envs::SWIMMER_ID => owner::<envs::SwimmerParams>(),
        #[cfg(feature = "rapier3d")]
        envs::ANT_ID => owner::<envs::AntParams>(),
        #[cfg(feature = "rapier3d")]
        envs::HUMANOID_ID => owner::<envs::HumanoidParams>(),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};
    use std::{env, fs};

    use super::*;

    /// Also used by the parameter text output test in `tests/cli/params.rs`.
    const BLESS_PARAMS_FIXTURES: &str = "GYMNASIUM_BLESS_PARAMS_FIXTURES";

    fn fixture_directory() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/params")
    }

    /// The fixture file of a native ID: `/` becomes `__`, so an ID must not itself contain `__`.
    /// `extension` is `json` for `gymnasium.params/1` and `v3.json` for `gymnasium.params/3`.
    fn fixture_file_name(id: &str, extension: &str) -> String {
        assert!(
            !id.contains("__"),
            "{id}: the fixture name mapping ('/' to \"__\") needs IDs without \"__\""
        );
        format!("{}.{extension}", id.replace('/', "__"))
    }

    /// Renders one fixture document of a catalog ID.
    type RenderDocument = fn(&NativeEnvCatalog, &str) -> CliResult<String>;

    /// Every native row's documents are regenerated from its live schemas and compared byte for
    /// byte with `tests/fixtures/params/<id with '/' as "__">.json` (`gymnasium.params/1`) and
    /// `<...>.v3.json` (`gymnasium.params/3`).
    ///
    /// Without the `rapier` and `rapier3d` features the catalog lacks the physics rows, so a
    /// fixture without a catalog row can only be judged stale by a `rapier3d` build.
    #[test]
    fn every_native_row_matches_its_params_json_fixture() {
        let directory = fixture_directory();
        let bless = env::var_os(BLESS_PARAMS_FIXTURES).is_some();
        let catalog = NativeEnvCatalog::new().expect("native catalog");
        if bless {
            for entry in fs::read_dir(&directory).expect("fixture directory") {
                let path = entry.expect("fixture entry").path();
                if path.to_string_lossy().ends_with(".v2.json") {
                    fs::remove_file(path).expect("remove superseded generated v2 fixture");
                }
            }
        }
        let mut expected = BTreeSet::new();
        let mut mismatched = Vec::new();
        for id in catalog.all_ids() {
            let documents: [(&str, RenderDocument); 2] =
                [("json", native_document), ("v3.json", native_document_v3)];
            for (extension, render) in documents {
                let name = fixture_file_name(id, extension);
                let actual = render(&catalog, id).unwrap_or_else(|error| {
                    panic!("{id}: cannot render its params document: {error}")
                });
                let path = directory.join(&name);
                if bless {
                    fs::create_dir_all(&directory).expect("create the params fixture directory");
                    fs::write(&path, &actual).expect("rewrite a params JSON fixture");
                } else if fs::read_to_string(&path).ok().as_deref() != Some(actual.as_str()) {
                    mismatched.push(format!("{id} ({name})"));
                }
                expected.insert(name);
            }
        }
        assert!(
            mismatched.is_empty(),
            "the {SCHEMA_ID} or {SCHEMA_ID_V3} document differs from its fixture for: {}\nIf the change is \
             intentional, rerun with {BLESS_PARAMS_FIXTURES}=1 and review the fixture diff under \
             tests/fixtures/params/ as a schema contract change.",
            mismatched.join(", ")
        );
        let present: BTreeSet<String> = fs::read_dir(&directory)
            .expect("read the params fixture directory")
            .map(|entry| {
                entry
                    .expect("params fixture entry")
                    .file_name()
                    .into_string()
                    .expect("UTF-8 fixture name")
            })
            .filter(|name| {
                Path::new(name)
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
            })
            .collect();
        let missing: Vec<&String> = expected.difference(&present).collect();
        assert!(
            missing.is_empty(),
            "missing params JSON fixtures: {missing:?}"
        );
        #[cfg(feature = "rapier3d")]
        {
            let stale: Vec<&String> = present.difference(&expected).collect();
            assert!(
                stale.is_empty(),
                "params JSON fixtures without a native catalog row (delete them): {stale:?}"
            );
        }
    }

    /// The document's shape: key order, token spellings, number form and the separate
    /// initial-state list, pinned on a synthetic schema independent of any environment.
    #[test]
    fn renders_keys_in_order_with_lowercase_tokens_and_a_separate_init_list() {
        use gymnasium::{ParamKind, ParamMutability, Scale};

        const PARAMS: &[ParamField] = &[
            ParamField::new("gravity", ParamKind::F64, 9.8, (0.1, 20.0))
                .with_aliases(&["g"])
                .with_default_range(5.0, 15.0)
                .with_scale(Scale::Log)
                .with_doc("gravity \"g\""),
            ParamField::new("steps", ParamKind::I64, 10.0, (1.0, 100.0))
                .with_mutability(ParamMutability::Static),
        ];
        const LEVEL: &[ParamField] = &[
            PARAMS[0],
            ParamField::new("init_x", ParamKind::F64, 0.0, (-1.0, 1.0))
                .with_default_range(-0.05, 0.05),
        ];
        let rendered = render_document(
            "rs/test/env",
            ParamSchema::new(PARAMS),
            ParamSchema::new(LEVEL),
        )
        .expect("a finite schema renders");
        let expected = r#"{
  "schema": "gymnasium.params/1",
  "id": "rs/test/env",
  "options": {},
  "fields": [
    {
      "name": "gravity",
      "aliases": [
        "g"
      ],
      "kind": "f64",
      "mutability": "dynamic",
      "scale": "log",
      "domain": [
        0.1,
        20.0
      ],
      "default": 9.8,
      "default_range": [
        5.0,
        15.0
      ],
      "doc": "gravity \"g\""
    },
    {
      "name": "steps",
      "aliases": [],
      "kind": "i64",
      "mutability": "static",
      "scale": "linear",
      "domain": [
        1.0,
        100.0
      ],
      "default": 10.0,
      "default_range": [
        1.0,
        100.0
      ],
      "doc": ""
    }
  ],
  "init_fields": [
    {
      "name": "init_x",
      "aliases": [],
      "kind": "f64",
      "mutability": "dynamic",
      "scale": "linear",
      "domain": [
        -1.0,
        1.0
      ],
      "default": 0.0,
      "default_range": [
        -0.05,
        0.05
      ],
      "doc": ""
    }
  ]
}
"#;
        assert_eq!(rendered, expected);
    }

    /// JSON has no infinity: an unbounded domain side is `null`, and every other non-finite
    /// value is refused rather than written as something a consumer would misread.
    #[test]
    fn unbounded_domain_sides_are_null_and_other_non_finite_values_are_refused() {
        use gymnasium::ParamKind;

        const UNBOUNDED: &[ParamField] = &[ParamField::new(
            "offset",
            ParamKind::F64,
            0.0,
            (f64::NEG_INFINITY, f64::INFINITY),
        )
        .with_default_range(-1.0, 1.0)];
        const REFUSED: &[ParamField] = &[
            // An infinite default range: the range must be finite even when the domain is not.
            ParamField::new("a", ParamKind::F64, 0.0, (f64::NEG_INFINITY, f64::INFINITY)),
            // `+inf` as a low bound is not "unbounded below".
            ParamField::new("b", ParamKind::F64, 0.0, (f64::INFINITY, f64::INFINITY))
                .with_default_range(0.0, 0.0),
            // `-inf` as a high bound is not "unbounded above".
            ParamField::new("c", ParamKind::F64, 0.0, (0.0, f64::NEG_INFINITY))
                .with_default_range(0.0, 0.0),
            ParamField::new("d", ParamKind::F64, f64::NAN, (0.0, 1.0)),
            ParamField::new("e", ParamKind::F64, 0.0, (f64::NAN, 1.0)).with_default_range(0.0, 1.0),
            ParamField::new("f", ParamKind::F64, f64::INFINITY, (0.0, f64::INFINITY))
                .with_default_range(0.0, 1.0),
        ];
        const INIT: &[ParamField] = &[ParamField::new(
            "init_x",
            ParamKind::F64,
            f64::NAN,
            (0.0, 1.0),
        )];
        let schema = ParamSchema::new(UNBOUNDED);
        let rendered = render_document("rs/test/env", schema, schema).expect("renders");
        assert!(
            rendered.contains("\"domain\": [\n        null,\n        null\n      ]"),
            "{rendered}"
        );

        for field in REFUSED {
            let error = Field::new(field).expect_err("a non-finite value must be refused");
            assert!(
                error
                    .to_string()
                    .contains(&format!("parameter `{}`", field.name)),
                "{error}"
            );
        }
        assert!(
            render_document("rs/test/env", ParamSchema::new(&[]), ParamSchema::new(INIT)).is_err()
        );
    }

    /// A level field that is neither `init_*` nor an unchanged parameter field would be lost by
    /// the document's two lists, so it is refused.
    #[test]
    fn a_level_field_that_is_not_an_unchanged_parameter_is_refused() {
        use gymnasium::ParamKind;

        const PARAMS: &[ParamField] =
            &[ParamField::new("gravity", ParamKind::F64, 9.8, (0.1, 20.0))];
        const RENAMED: &[ParamField] = &[ParamField::new("mass", ParamKind::F64, 1.0, (0.1, 2.0))];
        const CHANGED: &[ParamField] =
            &[ParamField::new("gravity", ParamKind::F64, 9.8, (0.1, 20.0)).with_doc("changed")];
        for level in [RENAMED, CHANGED] {
            let error = render_document(
                "rs/test/env",
                ParamSchema::new(PARAMS),
                ParamSchema::new(level),
            )
            .expect_err("a level field outside the parameter schema is refused");
            assert!(error.to_string().contains("level field"), "{error}");
        }
    }
}
