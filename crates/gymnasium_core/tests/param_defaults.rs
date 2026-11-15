//! Default sampler support and exact transport, including ranges too wide to enumerate.

use gymnasium_core::{
    EnvParams, GymnasiumResult, ParamDistribution, ParamField, ParamKind, ParamSampler,
    ParamSchema, SamplerRng, Scale,
};
use rand::SeedableRng;
use std::iter;

const FIELDS: &[ParamField] = &[ParamField::new(
    "value",
    ParamKind::I64,
    0.0,
    (i64::MIN as f64, -(i64::MIN as f64)),
)];

#[derive(Clone, Debug, PartialEq)]
struct IntegerParams(f64);

impl EnvParams for IntegerParams {
    fn schema() -> ParamSchema {
        ParamSchema::new(FIELDS)
    }
    fn defaults() -> Self {
        Self(0.0)
    }
    fn to_values(&self) -> Vec<f64> {
        vec![self.0]
    }
    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self(values[0]))
    }
}

fn compare_choices(field: ParamField, choices: Vec<f64>) {
    let default = ParamSampler::<IntegerParams>::new()
        .with(
            "value",
            ParamDistribution::try_from_field(&field).expect("valid default distribution"),
        )
        .unwrap();
    let explicit = ParamSampler::<IntegerParams>::new()
        .with("value", ParamDistribution::Choice(choices))
        .unwrap();
    for seed in [0, 1, 19, u64::MAX] {
        let mut default_rng = SamplerRng::seed_from_u64(seed);
        let mut explicit_rng = SamplerRng::seed_from_u64(seed);
        for _ in 0..128 {
            assert_eq!(
                default
                    .sample(&IntegerParams::defaults(), &mut default_rng)
                    .unwrap(),
                explicit
                    .sample(&IntegerParams::defaults(), &mut explicit_rng)
                    .unwrap()
            );
        }
        assert_eq!(
            default_rng.serialize_state(),
            explicit_rng.serialize_state()
        );
    }
}

#[test]
fn integer_defaults_preserve_choice_streams_on_small_and_wide_exact_intervals() {
    for (low, high) in [(-3_i64, 3_i64), (0, 4095), (0, 4096), (-5000, 5000)] {
        compare_choices(
            FIELDS[0].with_default_range(low as f64, high as f64),
            (low..=high).map(|value| value as f64).collect(),
        );
    }
}

#[test]
fn integer_defaults_use_distinct_exact_values_at_precision_boundaries() {
    let boundary = (1_u64 << 53) as f64;
    let minimum = i64::MIN as f64;
    let maximum_exclusive = -minimum;
    for (low, high, expected) in [
        (
            boundary - 1.0,
            boundary + 4.0,
            vec![boundary - 1.0, boundary, boundary + 2.0, boundary + 4.0],
        ),
        (
            -boundary - 4.0,
            -boundary + 1.0,
            vec![-boundary - 4.0, -boundary - 2.0, -boundary, -boundary + 1.0],
        ),
        (
            minimum,
            minimum + 4096.0,
            (0..=4)
                .map(|offset| minimum + f64::from(offset) * 1024.0)
                .collect(),
        ),
        (
            maximum_exclusive - 4096.0,
            maximum_exclusive,
            (1..=4)
                .rev()
                .map(|offset| maximum_exclusive - f64::from(offset) * 1024.0)
                .collect(),
        ),
        (-2.8, -1.2, vec![-2.0]),
    ] {
        compare_choices(FIELDS[0].with_default_range(low, high), expected);
    }
}

#[test]
fn wide_sparse_integer_defaults_match_independently_enumerated_float_neighbors() {
    let boundary = (1_u64 << 53) as f64;
    for first in [boundary - 2048.0, -boundary - 8192.0] {
        let values = iter::successors(Some(first), |value| Some(value.next_up()))
            .take(5000)
            .collect::<Vec<_>>();
        assert!(values.iter().all(|value| value.fract() == 0.0));
        compare_choices(
            FIELDS[0].with_default_range(first, *values.last().expect("test values are non-empty")),
            values,
        );
    }
}

#[test]
fn full_i64_default_range_constructs_and_samples_without_enumerating_its_values() {
    let sampler = ParamSampler::<IntegerParams>::over_default_ranges()
        .expect("valid default parameter ranges");
    let mut rng = SamplerRng::seed_from_u64(123);
    let mut negative = false;
    let mut positive = false;
    let mut sparse = false;
    for _ in 0..256 {
        let value = sampler
            .sample(&IntegerParams::defaults(), &mut rng)
            .unwrap()
            .0;
        assert!(value.is_finite());
        assert!((i64::MIN as f64..-(i64::MIN as f64)).contains(&value));
        assert_eq!((value as i64) as f64, value);
        negative |= value < 0.0;
        positive |= value > 0.0;
        sparse |= value.abs() > (1_u64 << 53) as f64;
    }
    assert!(negative && positive && sparse);
}

#[test]
fn invalid_default_ranges_fail_early_and_legacy_construction_rejects_without_rng_changes() {
    for field in [
        FIELDS[0].with_default_range(0.1, 0.9),
        FIELDS[0].with_default_range(-(i64::MIN as f64), -(i64::MIN as f64)),
        FIELDS[0].with_default_range(2.0, 1.0),
        FIELDS[0].with_default_range(f64::NAN, 1.0),
        ParamField::new("value", ParamKind::Bool, 0.0, (0.0, 1.0)).with_default_range(0.1, 0.9),
        ParamField::new("value", ParamKind::F64, 0.0, (-1.0, 1.0)).with_scale(Scale::Log),
        ParamField::new("value", ParamKind::F64, 0.0, (-1.0, 1.0)).with_default_range(0.0, 2.0),
        ParamField::new("value", ParamKind::I64, 0.5, (0.0, 1.0)),
    ] {
        assert!(
            ParamDistribution::try_from_field(&field).is_err(),
            "{field:?}"
        );
        let sampler = ParamSampler::<IntegerParams>::new()
            .with("value", ParamDistribution::from_field(&field))
            .unwrap();
        let mut rng = SamplerRng::seed_from_u64(11);
        let before = rng.serialize_state();
        assert!(
            sampler
                .sample(&IntegerParams::defaults(), &mut rng)
                .is_err()
        );
        assert_eq!(rng.serialize_state(), before);
    }
}

#[test]
fn default_sampler_rejects_an_empty_integer_support_at_construction() {
    #[derive(Clone)]
    struct UnusableDefaults;
    impl EnvParams for UnusableDefaults {
        fn schema() -> ParamSchema {
            const FIELDS: &[ParamField] =
                &[ParamField::new("value", ParamKind::I64, 0.0, (0.0, 2.0))
                    .with_default_range(0.1, 0.9)];
            ParamSchema::new(FIELDS)
        }
        fn defaults() -> Self {
            Self
        }
        fn to_values(&self) -> Vec<f64> {
            vec![0.0]
        }
        fn from_values(_values: &[f64]) -> GymnasiumResult<Self> {
            Ok(Self)
        }
    }
    assert!(ParamSampler::<UnusableDefaults>::over_default_ranges().is_err());
}
