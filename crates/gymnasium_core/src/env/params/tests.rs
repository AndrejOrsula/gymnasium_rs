use std::collections::BTreeMap;

use super::{EnvParams, ParamField, ParamKind, ParamMutability, ParamSchema, Scale};
use crate::env::InfoValue;
use crate::{GymnasiumError, Result};

/// One field of each kind plus one `Static` field, so every codec rule has a witness.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ProbeParams {
    pub gravity: f64,
    pub steps: i64,
    pub shaped: bool,
    pub arena: f64,
}

const PROBE_FIELDS: &[ParamField] = &[
    ParamField::new("gravity", ParamKind::F64, 10.0, (0.1, 100.0))
        .with_aliases(&["g"])
        .with_default_range(5.0, 15.0)
        .with_scale(Scale::Log)
        .with_doc("downward acceleration"),
    ParamField::new("steps", ParamKind::I64, 3.0, (1.0, 16.0)),
    ParamField::new("shaped", ParamKind::Bool, 0.0, (0.0, 1.0)),
    ParamField::new("arena", ParamKind::F64, 2.0, (1.0, 4.0))
        .with_mutability(ParamMutability::Static),
];

const PROBE_SCHEMA: ParamSchema = ParamSchema::new(PROBE_FIELDS);

impl EnvParams for ProbeParams {
    fn schema() -> ParamSchema {
        PROBE_SCHEMA
    }

    fn defaults() -> Self {
        Self {
            gravity: 10.0,
            steps: 3,
            shaped: false,
            arena: 2.0,
        }
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.gravity,
            self.steps as f64,
            f64::from(u8::from(self.shaped)),
            self.arena,
        ]
    }

    fn from_values(values: &[f64]) -> Result<Self> {
        Ok(Self {
            gravity: values[0],
            steps: values[1] as i64,
            shaped: values[2] != 0.0,
            arena: values[3],
        })
    }

    fn validate(&self) -> Result<()> {
        if self.shaped && self.steps < 2 {
            return Err(GymnasiumError::ValueError(
                "shaped rewards need at least 2 steps".to_string(),
            ));
        }
        Ok(())
    }
}

#[test]
fn probe_schema_is_well_formed_and_defaults_round_trip() {
    PROBE_SCHEMA.validate_schema().expect("schema is valid");
    assert_eq!(PROBE_SCHEMA.len(), 4);
    assert_eq!(PROBE_SCHEMA.default_values(), vec![10.0, 3.0, 0.0, 2.0]);
    let defaults = ProbeParams::defaults();
    assert!(defaults.is_default());
    assert_eq!(
        ProbeParams::from_values_checked(&defaults.to_values())
            .expect("valid parameter fixture is accepted"),
        defaults
    );
}

#[test]
fn schema_order_drives_every_codec() {
    use crate::ParamWritePolicy;

    let params = ProbeParams {
        gravity: 12.5,
        steps: 4,
        shaped: true,
        arena: 3.0,
    };
    assert_eq!(params.to_text(), "gravity=12.5,steps=4,shaped=true,arena=3");
    let map = params.to_map();
    assert_eq!(map.get("gravity"), Some(&InfoValue::F64(12.5)));
    assert_eq!(map.get("steps"), Some(&InfoValue::I64(4)));
    assert_eq!(map.get("shaped"), Some(&InfoValue::Bool(true)));

    let mut from_map = ProbeParams::defaults();
    from_map
        .apply_map(&map, ParamWritePolicy::AllowStatic)
        .expect("valid parameter fixture is accepted");
    assert_eq!(from_map, params);

    let mut from_text = ProbeParams::defaults();
    from_text
        .apply_text(&params.to_text(), false)
        .expect("valid parameter fixture is accepted");
    assert_eq!(from_text, params);
}

#[test]
fn non_default_map_is_empty_at_defaults_and_partial_otherwise() {
    assert!(ProbeParams::defaults().to_non_default_map().is_empty());
    let mut params = ProbeParams::defaults();
    params.gravity = 11.0;
    let map = params.to_non_default_map();
    assert_eq!(map.len(), 1);
    assert_eq!(map.get("gravity"), Some(&InfoValue::F64(11.0)));
}

#[test]
fn aliases_are_input_only() {
    use crate::ParamWritePolicy;

    let mut params = ProbeParams::defaults();
    params
        .apply_map(
            &BTreeMap::from([("g".to_string(), InfoValue::F64(9.0))]),
            ParamWritePolicy::DynamicOnly,
        )
        .expect("valid parameter fixture is accepted");
    assert_eq!(params.gravity, 9.0);
    assert!(params.to_map().contains_key("gravity"));
    assert!(!params.to_map().contains_key("g"));
}

#[test]
fn unknown_names_are_rejected_and_list_the_schema() {
    use crate::ParamWritePolicy;

    let mut params = ProbeParams::defaults();
    let error = params
        .apply_map(
            &BTreeMap::from([("mass".to_string(), InfoValue::F64(1.0))]),
            ParamWritePolicy::DynamicOnly,
        )
        .expect_err("unknown parameter name must be rejected")
        .to_string();
    assert!(error.contains("unknown parameter `mass`"), "{error}");
    assert!(error.contains("gravity"), "{error}");
    assert_eq!(params, ProbeParams::defaults());
}

#[test]
fn integer_and_bool_fields_accept_only_exact_f64_payloads() {
    use crate::ParamWritePolicy;

    let mut params = ProbeParams::defaults();
    params
        .apply_map(
            &BTreeMap::from([("steps".to_string(), InfoValue::F64(5.0))]),
            ParamWritePolicy::DynamicOnly,
        )
        .expect("valid parameter fixture is accepted");
    assert_eq!(params.steps, 5);

    for (name, value) in [("steps", 5.5), ("shaped", 0.5)] {
        let error = params
            .apply_map(
                &BTreeMap::from([(name.to_string(), InfoValue::F64(value))]),
                ParamWritePolicy::DynamicOnly,
            )
            .expect_err("non-integral integer and boolean values must be rejected")
            .to_string();
        assert!(error.contains(name), "{error}");
    }
    assert_eq!(params.steps, 5);
}

#[test]
fn out_of_domain_values_are_rejected_never_clamped() {
    use crate::ParamWritePolicy;

    let mut params = ProbeParams::defaults();
    let error = params
        .apply_map(
            &BTreeMap::from([("gravity".to_string(), InfoValue::F64(1000.0))]),
            ParamWritePolicy::DynamicOnly,
        )
        .expect_err("out-of-domain parameter value must be rejected")
        .to_string();
    assert!(error.contains("outside its domain"), "{error}");
    assert_eq!(params.gravity, 10.0);
}

#[test]
fn static_fields_are_refused_when_dynamic_writes_are_required() {
    use crate::ParamWritePolicy;

    let mut params = ProbeParams::defaults();
    let error = params
        .apply_map(
            &BTreeMap::from([("arena".to_string(), InfoValue::F64(3.0))]),
            ParamWritePolicy::DynamicOnly,
        )
        .expect_err("static parameter writes must be rejected when required")
        .to_string();
    assert!(error.contains("static"), "{error}");
    assert_eq!(params.arena, 2.0);
    params
        .apply_map(
            &BTreeMap::from([("arena".to_string(), InfoValue::F64(3.0))]),
            ParamWritePolicy::AllowStatic,
        )
        .expect("valid parameter fixture is accepted");
    assert_eq!(params.arena, 3.0);
}

#[test]
fn cross_field_validation_runs_and_leaves_the_value_untouched() {
    use crate::ParamWritePolicy;

    let mut params = ProbeParams::defaults();
    params
        .apply_map(
            &BTreeMap::from([("steps".to_string(), InfoValue::I64(1))]),
            ParamWritePolicy::DynamicOnly,
        )
        .expect("valid parameter fixture is accepted");
    let error = params
        .apply_map(
            &BTreeMap::from([("shaped".to_string(), InfoValue::Bool(true))]),
            ParamWritePolicy::DynamicOnly,
        )
        .expect_err("cross-field validation must reject the invalid parameter combination")
        .to_string();
    assert!(error.contains("at least 2 steps"), "{error}");
    assert!(!params.shaped);
}

#[test]
fn searchable_indices_are_dynamic_f64_fields_only() {
    assert_eq!(PROBE_SCHEMA.dynamic_indices(), vec![0, 1, 2]);
    assert_eq!(PROBE_SCHEMA.searchable_indices(), vec![0]);
}

#[test]
fn text_codec_rejects_malformed_assignments() {
    let mut params = ProbeParams::defaults();
    let error = params
        .apply_text("gravity", false)
        .expect_err("malformed parameter assignment must be rejected")
        .to_string();
    assert!(error.contains("`name=value` form"), "{error}");
    let error = params
        .apply_text("gravity=heavy", false)
        .expect_err("non-numeric parameter literal must be rejected")
        .to_string();
    assert!(error.contains("f64 literal"), "{error}");
}

#[test]
fn text_codec_accepts_whitespace_and_comma_separators() {
    let mut params = ProbeParams::defaults();
    params
        .apply_text("gravity=9.5 steps=4,shaped=true", false)
        .expect("valid parameter fixture is accepted");
    assert_eq!(params.gravity, 9.5);
    assert_eq!(params.steps, 4);
    assert!(params.shaped);
}

#[test]
fn malformed_schemas_are_caught_by_validate_schema() {
    const DOTTED: ParamSchema = ParamSchema::new(&[ParamField::new(
        "env.gravity",
        ParamKind::F64,
        1.0,
        (0.0, 2.0),
    )]);

    const LOG_ZERO: ParamSchema =
        ParamSchema::new(&[
            ParamField::new("gravity", ParamKind::F64, 1.0, (0.0, 2.0)).with_scale(Scale::Log)
        ]);

    const RANGE_OUTSIDE: ParamSchema =
        ParamSchema::new(
            &[ParamField::new("gravity", ParamKind::F64, 1.0, (0.0, 2.0))
                .with_default_range(0.0, 9.0)],
        );

    const DEFAULT_OUTSIDE: ParamSchema =
        ParamSchema::new(&[ParamField::new("gravity", ParamKind::F64, 9.0, (0.0, 2.0))]);

    const BOOL_DOMAIN: ParamSchema =
        ParamSchema::new(&[ParamField::new("shaped", ParamKind::Bool, 0.0, (0.0, 2.0))]);

    const DUPLICATE: ParamSchema = ParamSchema::new(&[
        ParamField::new("g", ParamKind::F64, 1.0, (0.0, 2.0)),
        ParamField::new("gravity", ParamKind::F64, 1.0, (0.0, 2.0)).with_aliases(&["g"]),
    ]);
    assert!(DUPLICATE.validate_schema().is_err());

    assert!(DOTTED.validate_schema().is_err());

    assert!(LOG_ZERO.validate_schema().is_err());

    assert!(RANGE_OUTSIDE.validate_schema().is_err());

    assert!(DEFAULT_OUTSIDE.validate_schema().is_err());

    assert!(BOOL_DOMAIN.validate_schema().is_err());
}

#[test]
fn float_formatting_round_trips_awkward_values() {
    let field = ParamField::new("x", ParamKind::F64, 0.0, (-1e9, 1e9));
    for value in [0.1, 1.0 / 3.0, 1e-7, 12.5, -0.30000000000000004] {
        assert_eq!(
            field
                .parse(&field.format(value))
                .expect("valid parameter fixture is accepted"),
            value
        );
    }
}

#[test]
fn integer_codecs_reject_loss_without_rejecting_exact_large_values() {
    let field = ParamField::new("counter", ParamKind::I64, 0.0, (-1e20, 1e20));
    for value in [9_007_199_254_740_993_i64, -9_007_199_254_740_993, i64::MAX] {
        assert!(field.decode(&InfoValue::I64(value)).is_err(), "{value}");
        assert!(field.parse(&value.to_string()).is_err(), "{value}");
    }
    assert!(
        field
            .decode(&InfoValue::U64(9_007_199_254_740_993))
            .is_err()
    );
    assert!(field.decode(&InfoValue::U64(u64::MAX)).is_err());
    for text in [
        "9007199254740993.0",
        "9007199254740993e0",
        "90071992547409930e-1",
        "1.00000000000000001",
        "1e-9999",
        "9223372036854775808",
    ] {
        assert!(field.parse(text).is_err(), "{text}");
    }
    for value in [
        i64::MIN,
        -9_007_199_254_740_992,
        9_007_199_254_740_994,
        1_i64 << 62,
    ] {
        let transported = field
            .decode(&InfoValue::I64(value))
            .expect("valid parameter fixture is accepted");
        assert_eq!(field.encode(transported), InfoValue::I64(value));
        assert_eq!(
            field
                .parse(&value.to_string())
                .expect("valid parameter fixture is accepted"),
            transported
        );
    }
    for text in [
        "9007199254740994.0",
        "+90071992547409940e-1",
        "09007199254740994",
        "9.007199254740994e15",
    ] {
        assert_eq!(
            field
                .parse(text)
                .expect("valid parameter fixture is accepted"),
            9_007_199_254_740_994.0,
            "{text}"
        );
    }
    for text in [
        "0",
        "-0.0",
        "0e999999999999999999999999999999999999999999999999",
    ] {
        assert_eq!(
            field
                .parse(text)
                .expect("valid parameter fixture is accepted"),
            0.0,
            "{text}"
        );
    }
    let high = -(i64::MIN as f64);
    assert!(field.check(high).is_err());
    assert!(field.check(high.next_down()).is_ok());
    assert!(field.check((i64::MIN as f64).next_down()).is_err());
    assert_eq!(
        field
            .decode(&InfoValue::U64(1_u64 << 62))
            .expect("valid parameter fixture is accepted"),
        (1_u64 << 62) as f64
    );
}
