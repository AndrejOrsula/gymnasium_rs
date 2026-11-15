//! The parameter contract as an external consumer sees it.
//!
//! The unit tests inside `gymnasium_core` cover the codec rules against a crate-private double.
//! This suite exists for a different reason: it declares a schema and an [`EnvParams`] impl using
//! only the crate's public re-exports, so a missing export or a `pub(crate)` type that should be
//! public fails here rather than in a downstream crate.

use std::collections::BTreeMap;

use gymnasium_core::space::BoxBounds;
use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, INITIAL_STATE_KEY, IS_SUCCESS_KEY, InfoValue,
    PARAMS_KEY, ParamDistribution, ParamField, ParamKind, ParamMutability, ParamSampler,
    ParamSchema, SamplerRng, Scale, TAG_KEY,
};
use rand::{RngExt, SeedableRng};
use std::sync::Arc;

/// A two-field cart with one coupled pair, so cross-field validation has a witness.
#[derive(Clone, Debug, PartialEq)]
struct CartParams {
    power: f64,
    reset_low: f64,
    reset_high: f64,
    max_lanes: i64,
}

const FIELDS: &[ParamField] = &[
    ParamField::new("power", ParamKind::F64, 0.0015, (1e-5, 1.0))
        .with_scale(Scale::Log)
        .with_default_range(0.0005, 0.005)
        .with_doc("engine power"),
    ParamField::new("reset_low", ParamKind::F64, -0.6, (-1.2, 0.6)).with_default_range(-0.6, -0.5),
    ParamField::new("reset_high", ParamKind::F64, -0.4, (-1.2, 0.6))
        .with_default_range(-0.45, -0.2),
    ParamField::new("max_lanes", ParamKind::I64, 8.0, (1.0, 1024.0))
        .with_mutability(ParamMutability::Static),
];

const SCHEMA: ParamSchema = ParamSchema::new(FIELDS);

impl EnvParams for CartParams {
    fn schema() -> ParamSchema {
        SCHEMA
    }

    fn defaults() -> Self {
        Self {
            power: 0.0015,
            reset_low: -0.6,
            reset_high: -0.4,
            max_lanes: 8,
        }
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.power,
            self.reset_low,
            self.reset_high,
            self.max_lanes as f64,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            power: values[0],
            reset_low: values[1],
            reset_high: values[2],
            max_lanes: values[3] as i64,
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        if self.reset_low >= self.reset_high {
            return Err(GymnasiumError::ValueError(format!(
                "reset_low ({}) must be below reset_high ({})",
                self.reset_low, self.reset_high
            )));
        }
        Ok(())
    }
}

/// One field of every transport kind, plus a static field, for admission and sampler closure.
#[derive(Clone, Debug, PartialEq)]
struct CodecParams {
    real: f64,
    count: i64,
    enabled: bool,
    lanes: i64,
}

const CODEC_FIELDS: &[ParamField] = &[
    ParamField::new("real", ParamKind::F64, 0.0, (-2.0, 2.0)).with_default_range(-1.0, 1.0),
    ParamField::new("count", ParamKind::I64, 2.0, (0.0, 4.0)).with_default_range(1.0, 3.0),
    ParamField::new("enabled", ParamKind::Bool, 0.0, (0.0, 1.0)),
    ParamField::new("lanes", ParamKind::I64, 1.0, (1.0, 8.0))
        .with_mutability(ParamMutability::Static),
];

const CODEC_SCHEMA: ParamSchema = ParamSchema::new(CODEC_FIELDS);

impl EnvParams for CodecParams {
    fn schema() -> ParamSchema {
        CODEC_SCHEMA
    }

    fn defaults() -> Self {
        Self {
            real: 0.0,
            count: 2,
            enabled: false,
            lanes: 1,
        }
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.real,
            self.count as f64,
            f64::from(u8::from(self.enabled)),
            self.lanes as f64,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            real: values[0],
            count: values[1] as i64,
            enabled: values[2] != 0.0,
            lanes: values[3] as i64,
        })
    }
}

const PANIC_FIELDS: &[ParamField] = &[ParamField::new("value", ParamKind::F64, 0.0, (-1.0, 1.0))];
const PANIC_SCHEMA: ParamSchema = ParamSchema::new(PANIC_FIELDS);

#[derive(Clone, Debug)]
struct PanicsPreparingValues;

impl EnvParams for PanicsPreparingValues {
    fn schema() -> ParamSchema {
        PANIC_SCHEMA
    }

    fn defaults() -> Self {
        Self
    }

    fn to_values(&self) -> Vec<f64> {
        panic!("base values unavailable")
    }

    fn from_values(_: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self)
    }
}

#[derive(Clone, Debug)]
struct PanicsReconstructingValues;

impl EnvParams for PanicsReconstructingValues {
    fn schema() -> ParamSchema {
        PANIC_SCHEMA
    }

    fn defaults() -> Self {
        Self
    }

    fn to_values(&self) -> Vec<f64> {
        vec![0.0]
    }

    fn from_values(_: &[f64]) -> GymnasiumResult<Self> {
        panic!("reconstruction unavailable")
    }
}

#[derive(Clone, Debug)]
struct WrongLengthParams;

impl EnvParams for WrongLengthParams {
    fn schema() -> ParamSchema {
        PANIC_SCHEMA
    }

    fn defaults() -> Self {
        Self
    }

    fn to_values(&self) -> Vec<f64> {
        Vec::new()
    }

    fn from_values(_: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self)
    }
}

#[test]
fn schema_is_well_formed_and_default_ranges_are_box_valid() {
    SCHEMA.validate_schema().expect("schema is well formed");

    // Every corner of the default randomization box must satisfy the cross-field constraint, so a
    // sampler never needs to reject a draw it was told to make.
    let low = SCHEMA.fields()[1].default_range;
    let high = SCHEMA.fields()[2].default_range;
    assert!(
        low.1 < high.0,
        "default ranges {low:?} and {high:?} overlap, so some sampled level would be invalid"
    );
}

#[test]
fn every_codec_round_trips_through_the_public_api() {
    use gymnasium_core::ParamWritePolicy;

    let params = CartParams {
        power: 0.002,
        reset_low: -0.5,
        reset_high: -0.3,
        max_lanes: 16,
    };

    let mut via_values = CartParams::from_values_checked(&params.to_values())
        .expect("valid parameter values round trip");
    assert_eq!(via_values, params);

    via_values = CartParams::defaults();
    via_values
        .apply_map(&params.to_map(), ParamWritePolicy::AllowStatic)
        .expect("valid parameter map round trip");
    assert_eq!(via_values, params);

    via_values = CartParams::defaults();
    via_values
        .apply_text(&params.to_text(), false)
        .expect("valid parameter text round trip");
    assert_eq!(via_values, params);
}

#[test]
fn cross_field_constraints_are_enforced_on_every_entry_point() {
    use gymnasium_core::ParamWritePolicy;

    let inverted = [0.0015, -0.3, -0.5, 8.0];
    assert!(CartParams::from_values_checked(&inverted).is_err());

    let mut params = CartParams::defaults();
    let error = params
        .apply_map(
            &BTreeMap::from([("reset_low".to_string(), InfoValue::F64(0.0))]),
            ParamWritePolicy::DynamicOnly,
        )
        .unwrap_err()
        .to_string();
    assert!(error.contains("must be below"), "{error}");
    assert_eq!(params, CartParams::defaults());

    assert!(params.apply_text("reset_low=0.0", true).is_err());
    assert_eq!(params, CartParams::defaults());
}

#[test]
fn static_fields_are_excluded_from_the_search_projection() {
    assert_eq!(SCHEMA.searchable_indices(), vec![0, 1, 2]);
    assert_eq!(SCHEMA.dynamic_indices(), vec![0, 1, 2]);
    assert_eq!(
        SCHEMA.field("max_lanes").unwrap().mutability,
        ParamMutability::Static
    );
}

#[test]
fn provenance_map_is_empty_at_defaults() {
    assert!(CartParams::defaults().to_non_default_map().is_empty());
    let mut params = CartParams::defaults();
    params.power = 0.002;
    assert_eq!(
        params.to_non_default_map().keys().collect::<Vec<_>>(),
        vec!["power"]
    );
}

#[test]
fn default_check_compares_schema_fields_and_preserves_length_validation() {
    assert!(CartParams::defaults().is_default());
    let mut changed = CartParams::defaults();
    changed.power = 0.002;
    assert!(!changed.is_default());
    assert!(!WrongLengthParams.is_default());
}

#[test]
fn reserved_keys_are_published_and_distinct() {
    let keys = [PARAMS_KEY, INITIAL_STATE_KEY, TAG_KEY, IS_SUCCESS_KEY];
    let mut unique = keys.to_vec();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), keys.len(), "reserved keys must be distinct");
    assert_eq!(PARAMS_KEY, "params");
    assert_eq!(INITIAL_STATE_KEY, "initial_state");
    assert_eq!(TAG_KEY, "tag");
    assert_eq!(IS_SUCCESS_KEY, "is_success");
}

#[test]
fn strict_and_parameter_aware_reset_doors_differ_only_in_vocabulary() {
    use gymnasium_core::ParamWritePolicy;

    use gymnasium_core::ResetOptions;

    let plain = ResetOptions::new().with_seed(7);
    assert_eq!(
        plain
            .native_scalar_seed()
            .expect("native scalar seed is available"),
        Some(7)
    );
    let decoded = plain
        .native_scalar_reset()
        .expect("native scalar reset is available");
    assert_eq!(decoded.seed, Some(7));
    assert!(decoded.params.is_none() && decoded.initial_state.is_none() && decoded.tag.is_none());

    let with_params = ResetOptions::new().with_seed(7).with_info(BTreeMap::from([
        (
            PARAMS_KEY.to_string(),
            InfoValue::Map(BTreeMap::from([(
                "power".to_string(),
                InfoValue::F64(0.002),
            )])),
        ),
        (
            INITIAL_STATE_KEY.to_string(),
            InfoValue::List(vec![InfoValue::F64(-0.5), InfoValue::I64(0)]),
        ),
        (
            TAG_KEY.to_string(),
            InfoValue::String("trial-3".to_string()),
        ),
    ]));

    // The strict door refuses the reserved keys, so adding parameter support to one environment
    // never widens what a seed-only sibling accepts.
    assert!(with_params.native_scalar_seed().is_err());

    let decoded = with_params
        .native_scalar_reset()
        .expect("parameterized reset decodes successfully");
    assert_eq!(decoded.seed, Some(7));
    assert_eq!(decoded.initial_state, Some(vec![-0.5, 0.0]));
    assert_eq!(decoded.tag, Some("trial-3"));

    let mut params = CartParams::defaults();
    params
        .apply_map(decoded.params.unwrap(), ParamWritePolicy::DynamicOnly)
        .unwrap();
    assert_eq!(params.power, 0.002);
}

#[test]
fn unreserved_reset_keys_are_reported_as_unsupported() {
    use gymnasium_core::ResetOptions;

    let options = ResetOptions::new().with_info(BTreeMap::from([
        (TAG_KEY.to_string(), InfoValue::String("ok".to_string())),
        ("level".to_string(), InfoValue::I64(2)),
    ]));
    let error = options.native_scalar_reset().unwrap_err();
    match error {
        GymnasiumError::UnsupportedResetOptions { info_keys, .. } => {
            assert_eq!(info_keys, vec!["level".to_string()], "only the unknown key");
        }
        other => panic!("expected UnsupportedResetOptions, got {other:?}"),
    }
}

#[test]
fn reserved_reset_keys_reject_wrongly_typed_payloads() {
    use gymnasium_core::ResetOptions;

    for (key, value) in [
        (PARAMS_KEY, InfoValue::F64(1.0)),
        (INITIAL_STATE_KEY, InfoValue::F64(1.0)),
        (TAG_KEY, InfoValue::I64(1)),
    ] {
        let options =
            ResetOptions::new().with_info(BTreeMap::from([(key.to_string(), value.clone())]));
        let error = options.native_scalar_reset().unwrap_err().to_string();
        assert!(error.contains(key), "{error}");
    }

    let options = ResetOptions::new().with_info(BTreeMap::from([(
        INITIAL_STATE_KEY.to_string(),
        InfoValue::List(vec![InfoValue::String("x".to_string())]),
    )]));
    let error = options.native_scalar_reset().unwrap_err().to_string();
    assert!(error.contains("only numbers"), "{error}");
}

#[test]
fn text_codec_rejects_wrong_length_before_assignment() {
    for length in [0, 1, FIELDS.len() - 1, FIELDS.len() + 1] {
        let mut values = vec![0.0; length];
        assert!(SCHEMA.apply_text(&mut values, "power=0.1", false).is_err());
        assert_eq!(values, vec![0.0; length]);
        assert!(SCHEMA.apply_text(&mut values, "", false).is_err());
    }
}

#[test]
fn schema_edits_leave_the_flat_vector_unchanged_after_late_map_failure() {
    use gymnasium_core::ParamWritePolicy;

    for rejected in [
        BTreeMap::from([
            ("power".to_owned(), InfoValue::F64(0.2)),
            ("reset_high".to_owned(), InfoValue::F64(f64::NAN)),
        ]),
        BTreeMap::from([
            ("power".to_owned(), InfoValue::F64(0.2)),
            ("reset_high".to_owned(), InfoValue::F64(99.0)),
        ]),
        BTreeMap::from([
            ("power".to_owned(), InfoValue::F64(0.2)),
            (
                "reset_high".to_owned(),
                InfoValue::String("invalid".to_owned()),
            ),
        ]),
        BTreeMap::from([
            ("power".to_owned(), InfoValue::F64(0.2)),
            ("unknown".to_owned(), InfoValue::F64(1.0)),
        ]),
    ] {
        let mut values = CartParams::defaults().to_values();
        let before = values.clone();
        assert!(
            SCHEMA
                .apply_map(&mut values, &rejected, ParamWritePolicy::DynamicOnly)
                .is_err()
        );
        assert_eq!(
            values, before,
            "rejected map published an earlier assignment"
        );
    }
}

#[test]
fn schema_edits_leave_the_flat_vector_unchanged_after_late_text_failure() {
    for rejected in [
        "power=0.2 reset_high=NaN",
        "power=0.2 reset_high=99",
        "power=0.2 reset_high=invalid",
        "power=0.2 max_lanes=16",
        "power=0.2 unknown=1",
        "power=0.2 broken",
    ] {
        let mut values = CartParams::defaults().to_values();
        let before = values.clone();
        assert!(SCHEMA.apply_text(&mut values, rejected, true).is_err());
        assert_eq!(
            values, before,
            "rejected text published an earlier assignment"
        );
    }
}

#[test]
fn schema_edits_preserve_alias_assignment_order_and_untouched_fields() {
    use gymnasium_core::ParamWritePolicy;

    const FIELDS: &[ParamField] = &[
        ParamField::new("power", ParamKind::F64, 0.0, (0.0, 10.0)).with_aliases(&["p"]),
        ParamField::new("untouched", ParamKind::F64, 4.0, (0.0, 10.0)),
    ];
    let schema = ParamSchema::new(FIELDS);
    let mut values = schema.default_values();
    schema
        .apply_map(
            &mut values,
            &BTreeMap::from([
                ("power".to_owned(), InfoValue::F64(2.0)),
                ("p".to_owned(), InfoValue::F64(1.0)),
            ]),
            ParamWritePolicy::DynamicOnly,
        )
        .unwrap();
    assert_eq!(values, [2.0, 4.0]); // Map iteration places "power" after "p".
    schema.apply_text(&mut values, "power=2,p=1", true).unwrap();
    assert_eq!(values, [1.0, 4.0]); // Text retains assignment order.
    let before = values.clone();
    assert!(
        schema
            .apply_text(&mut values, "p=3,power=invalid", true)
            .is_err()
    );
    assert_eq!(values, before);
}

#[test]
fn default_distributions_support_pinned_float_and_boolean_ranges() {
    for (name, field, expected) in [
        ("real", CODEC_FIELDS[0].with_default_range(1.5, 1.5), 1.5),
        ("enabled", CODEC_FIELDS[2].with_default_range(1.0, 1.0), 1.0),
        ("enabled", CODEC_FIELDS[2].with_default_range(0.0, 0.0), 0.0),
    ] {
        let sampler = ParamSampler::<CodecParams>::new()
            .with(name, ParamDistribution::from_field(&field))
            .unwrap();
        let mut rng = SamplerRng::seed_from_u64(37);
        for _ in 0..64 {
            let candidate = sampler.sample(&CodecParams::defaults(), &mut rng).unwrap();
            let actual = if name == "real" {
                candidate.real
            } else {
                f64::from(u8::from(candidate.enabled))
            };
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn default_distributions_keep_integer_samples_inside_fractional_ranges() {
    let field = CODEC_FIELDS[1].with_default_range(1.2, 2.8);
    let sampler = ParamSampler::<CodecParams>::new()
        .with("count", ParamDistribution::from_field(&field))
        .unwrap();
    let mut rng = SamplerRng::seed_from_u64(37);
    for _ in 0..64 {
        assert_eq!(
            sampler
                .sample(&CodecParams::defaults(), &mut rng)
                .unwrap()
                .count,
            2
        );
    }
}

#[test]
fn every_transport_kind_accepts_exact_values_and_rejects_lossy_values_atomically() {
    use gymnasium_core::ParamWritePolicy;

    CODEC_SCHEMA.validate_schema().unwrap();

    for values in [
        vec![0.0, 1.5, 0.0, 1.0],
        vec![0.0, 2.0, 2.0, 1.0],
        vec![f64::NAN, 2.0, 0.0, 1.0],
    ] {
        assert!(CodecParams::from_values_checked(&values).is_err());
    }

    let mut params = CodecParams::defaults();
    params
        .apply_map(
            &BTreeMap::from([
                ("real".to_string(), InfoValue::F64(1.25)),
                ("count".to_string(), InfoValue::F64(4.0)),
                ("enabled".to_string(), InfoValue::I64(1)),
            ]),
            ParamWritePolicy::DynamicOnly,
        )
        .unwrap();
    assert_eq!(
        params,
        CodecParams {
            real: 1.25,
            count: 4,
            enabled: true,
            lanes: 1,
        }
    );

    for map in [
        BTreeMap::from([("count".to_string(), InfoValue::F64(1.5))]),
        BTreeMap::from([("enabled".to_string(), InfoValue::F64(2.0))]),
        BTreeMap::from([("real".to_string(), InfoValue::F64(f64::NAN))]),
        BTreeMap::from([("lanes".to_string(), InfoValue::I64(2))]),
    ] {
        let before = params.clone();
        assert!(
            params
                .apply_map(&map, ParamWritePolicy::DynamicOnly)
                .is_err(),
            "map {map:?} was accepted"
        );
        assert_eq!(params, before, "rejected map changed the candidate");
    }

    let before = params.clone();
    assert!(params.apply_text("count=1.5", true).is_err());
    assert_eq!(params, before);
    assert!(params.apply_text("enabled=2", true).is_err());
    assert_eq!(params, before);
}

#[test]
fn sampler_admission_covers_bounds_kinds_and_rejection_without_rng_consumption() {
    let base = CodecParams::defaults();

    let valid = ParamSampler::<CodecParams>::new()
        .with(
            "real",
            ParamDistribution::Uniform {
                low: -2.0,
                high: 2.0,
            },
        )
        .unwrap()
        .with("count", ParamDistribution::Choice(vec![0.0, 4.0]))
        .unwrap()
        .with("enabled", ParamDistribution::Choice(vec![0.0, 1.0]))
        .unwrap();
    let mut rng = SamplerRng::seed_from_u64(17);
    for _ in 0..64 {
        let sampled = valid.sample(&base, &mut rng).unwrap();
        assert!((-2.0..2.0).contains(&sampled.real));
        assert!(matches!(sampled.count, 0 | 4));
    }

    let log_uniform = ParamSampler::<CodecParams>::new()
        .with(
            "real",
            ParamDistribution::LogUniform {
                low: 0.25,
                high: 0.5,
            },
        )
        .unwrap();
    let mut rng = SamplerRng::seed_from_u64(31);
    for _ in 0..64 {
        let sampled = log_uniform.sample(&base, &mut rng).unwrap();
        assert!((0.25..0.5).contains(&sampled.real));
    }

    let defaults = ParamSampler::<CodecParams>::over_default_ranges().unwrap();
    assert_eq!(defaults.field_names(), vec!["real", "count", "enabled"]);
    let mut rng = SamplerRng::seed_from_u64(37);
    for _ in 0..64 {
        let sampled = defaults.sample(&base, &mut rng).unwrap();
        assert!((-1.0..=1.0).contains(&sampled.real));
        assert!((1..=3).contains(&sampled.count));
    }

    let invalid_distributions = [
        ParamDistribution::Fixed(f64::NAN),
        ParamDistribution::Fixed(f64::INFINITY),
        ParamDistribution::Fixed(3.0),
        ParamDistribution::Uniform {
            low: 1.0,
            high: 1.0,
        },
        ParamDistribution::Uniform {
            low: 2.0,
            high: -2.0,
        },
        ParamDistribution::Uniform {
            low: f64::NEG_INFINITY,
            high: f64::INFINITY,
        },
        ParamDistribution::LogUniform {
            low: 0.0,
            high: 1.0,
        },
        ParamDistribution::LogUniform {
            low: 2.0,
            high: 1.0,
        },
        ParamDistribution::Choice(Vec::new()),
        ParamDistribution::Choice(vec![f64::INFINITY]),
        ParamDistribution::Custom(Arc::new(|_| f64::NAN)),
    ];
    for distribution in invalid_distributions {
        let sampler = ParamSampler::<CodecParams>::new()
            .with("real", distribution)
            .unwrap();
        let mut rng = SamplerRng::seed_from_u64(23);
        let mut expected = SamplerRng::seed_from_u64(23);
        assert!(sampler.sample(&base, &mut rng).is_err());
        assert_eq!(rng.random::<u64>(), expected.random::<u64>());
    }

    for (field, distribution) in [
        ("count", ParamDistribution::Fixed(1.5)),
        ("enabled", ParamDistribution::Fixed(2.0)),
    ] {
        let sampler = ParamSampler::<CodecParams>::new()
            .with(field, distribution)
            .unwrap();
        assert!(
            sampler
                .sample(&base, &mut SamplerRng::seed_from_u64(29))
                .is_err()
        );
    }

    assert!(
        ParamSampler::<CodecParams>::new()
            .with("lanes", ParamDistribution::Fixed(2.0))
            .is_err()
    );
}

#[test]
fn sampler_reports_the_panicking_phase_and_preserves_callback_rng_rollback() {
    let fixed = || ParamDistribution::Fixed(0.5);
    let preparing = ParamSampler::<PanicsPreparingValues>::new()
        .with("value", fixed())
        .unwrap();
    let error = preparing
        .sample(&PanicsPreparingValues, &mut SamplerRng::seed_from_u64(41))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("parameter provider panicked while preparing base values"),
        "{error}"
    );

    let reconstructing = ParamSampler::<PanicsReconstructingValues>::new()
        .with("value", fixed())
        .unwrap();
    let error = reconstructing
        .sample(
            &PanicsReconstructingValues,
            &mut SamplerRng::seed_from_u64(43),
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("parameter provider panicked while reconstructing sampled values"),
        "{error}"
    );

    let callback = ParamSampler::<CodecParams>::new()
        .with(
            "real",
            ParamDistribution::Custom(Arc::new(|rng| {
                let _ = rng.random::<u64>();
                panic!("callback exploded")
            })),
        )
        .unwrap();
    let mut rng = SamplerRng::seed_from_u64(47);
    let mut expected = SamplerRng::seed_from_u64(47);
    let error = callback
        .sample(&CodecParams::defaults(), &mut rng)
        .unwrap_err();
    match error {
        GymnasiumError::ValueError(message) => {
            assert_eq!(message, "parameter distribution callback panicked");
        }
        other => panic!("expected callback panic ValueError, got {other:?}"),
    }
    assert_eq!(rng.random::<u64>(), expected.random::<u64>());
}

/// A default range narrower than one `f32` step, such as a pinned field, still yields a
/// sampleable box: its single nearest point rather than crossed bounds.
#[test]
fn a_default_range_narrower_than_an_f32_step_is_published_as_one_point() {
    const PINNED: &[ParamField] =
        &[ParamField::new("drag", ParamKind::F64, 0.1, (0.0, 1.0)).with_default_range(0.1, 0.1)];
    let space = ParamSchema::new(PINNED)
        .box_space()
        .expect("a pinned default range is a valid one-point box");
    match space.bounds() {
        BoxBounds::Independent(bounds) => {
            assert_eq!(bounds, &vec![(0.1f32, 0.1f32)]);
        }
        BoxBounds::Identical(bounds) => assert_eq!(*bounds, (0.1, 0.1)),
    }
}
