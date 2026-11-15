//! Regression tests for core metric recording and aggregation.
use std::collections::{BTreeMap, HashMap};

use gymnasium_core::metrics::{
    EPISODE_METRICS_KEY, EpisodeMetric, EpisodeMetrics, MAX_EPISODE_METRIC_ACCUMULATORS,
    MAX_EPISODE_METRICS, MAX_METRIC_NAME_BYTES, MAX_METRIC_PATH_SEGMENT_BYTES,
    MAX_METRIC_PATH_SEGMENTS, MetricReduction, MetricSource, MissingMetric, VectorEpisodeMetrics,
};
use gymnasium_core::{Info, InfoValue};

#[test]
fn info_hash_map_construction_and_borrowed_iteration_preserve_key_order() {
    let entries = [
        ("zeta".to_owned(), InfoValue::U64(3)),
        ("alpha".to_owned(), InfoValue::U64(1)),
        ("middle".to_owned(), InfoValue::U64(2)),
    ];
    let unordered = HashMap::from(entries.clone());
    let info = Info::from_hash_map(unordered.clone());

    assert_eq!(Info::from(unordered), info);
    let canonical = info.into_inner();
    assert_eq!(
        canonical.keys().map(String::as_str).collect::<Vec<_>>(),
        ["alpha", "middle", "zeta"]
    );

    let info = Info::from_iter(entries);
    let borrowed = (&info).into_iter().collect::<Vec<_>>();
    assert_eq!(borrowed, info.iter().collect::<Vec<_>>());
    assert_eq!(
        borrowed
            .iter()
            .map(|(key, _)| key.as_str())
            .collect::<Vec<_>>(),
        ["alpha", "middle", "zeta"]
    );
    assert_eq!(info.get("middle"), Some(&InfoValue::U64(2)));
    assert_eq!(info.iter().count(), 3);
}

fn reward(name: &str, reduction: MetricReduction) -> EpisodeMetric {
    EpisodeMetric::new(name, MetricSource::Reward, reduction).expect("valid reward metric")
}

fn from_info(
    name: &str,
    path: &[&str],
    reduction: MetricReduction,
    missing: MissingMetric,
) -> EpisodeMetric {
    EpisodeMetric::new(
        name,
        MetricSource::Info {
            path: path.iter().map(|key| (*key).to_owned()).collect(),
            missing,
        },
        reduction,
    )
    .unwrap()
}

fn measurement(value: impl Into<InfoValue>) -> Info {
    Info::from_iter([("measurement".to_owned(), value.into())])
}

#[test]
fn episode_metric_reductions_follow_the_actual_sample_sequence() {
    let definitions = vec![
        reward("sum", MetricReduction::Sum),
        reward("mean", MetricReduction::Mean),
        reward("min", MetricReduction::Min),
        reward("max", MetricReduction::Max),
        reward("last", MetricReduction::Last),
    ];
    let mut metrics = EpisodeMetrics::new(definitions).unwrap();
    for (index, value) in [2.0, -1.0, 5.0].into_iter().enumerate() {
        let mut info = Info::new();
        metrics.record(value, index == 2, false, &mut info).unwrap();
        assert_eq!(info.contains_key(EPISODE_METRICS_KEY), index == 2);
    }
    let summary = metrics.summary();
    assert_eq!(summary.length(), 3);
    assert!(metrics.is_complete());
    for (actual, expected) in summary.values().iter().zip([6.0, 2.0, -1.0, 5.0, 5.0]) {
        assert_eq!(actual.value(), Some(expected));
        assert_eq!(actual.count(), 3);
    }
    assert_eq!(summary.values()[0].name(), "sum");
    assert_eq!(summary.values()[1].reduction(), MetricReduction::Mean);
}

#[test]
fn episode_metric_mean_handles_finite_extremes_without_an_overflowing_sum_or_difference() {
    for (samples, expected) in [
        ([f64::MAX, f64::MAX], f64::MAX),
        ([f64::MAX, -f64::MAX], 0.0),
        ([-f64::MAX, f64::MAX], 0.0),
    ] {
        let mut metrics = EpisodeMetrics::new(vec![reward("mean", MetricReduction::Mean)]).unwrap();
        for value in samples {
            metrics
                .record(value, false, false, &mut Info::new())
                .unwrap();
        }
        assert_eq!(metrics.summary().values()[0].value(), Some(expected));
    }
}

#[test]
fn episode_metric_mean_counts_two_exact_zero_samples() {
    let mut metrics = EpisodeMetrics::new(vec![reward("mean", MetricReduction::Mean)]).unwrap();
    metrics.record(0.0, false, false, &mut Info::new()).unwrap();
    metrics.record(0.0, true, false, &mut Info::new()).unwrap();
    let summary = metrics.summary();
    let value = &summary.values()[0];
    assert_eq!(value.count(), 2);
    assert_eq!(value.value(), Some(0.0));
}

#[test]
fn episode_metric_mean_rounds_subnormal_averages_after_combining_samples() {
    let tiny = f64::from_bits(1);
    for (samples, expected) in [
        ([tiny, 0.0], 0.0),
        ([tiny, tiny], tiny),
        ([-tiny, 0.0], -0.0),
        ([tiny, 3.0 * tiny], 2.0 * tiny),
        ([4.0 * tiny, 5.0 * tiny], 4.0 * tiny),
        ([5.0 * tiny, 6.0 * tiny], 6.0 * tiny),
    ] {
        let mut metrics = EpisodeMetrics::new(vec![reward("mean", MetricReduction::Mean)]).unwrap();
        for value in samples {
            metrics
                .record(value, false, false, &mut Info::new())
                .unwrap();
        }
        assert_eq!(
            metrics.summary().values()[0]
                .value()
                .expect("mean metric value is present")
                .to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn episode_metric_missing_values_skip_samples_without_inventing_zero() {
    let mut metrics = EpisodeMetrics::new(vec![
        from_info(
            "mean",
            &["measurement"],
            MetricReduction::Mean,
            MissingMetric::Skip,
        ),
        from_info(
            "missing",
            &["absent"],
            MetricReduction::Sum,
            MissingMetric::Skip,
        ),
    ])
    .unwrap();
    for mut info in [
        measurement(2.0),
        Info::new(),
        measurement(()),
        measurement(8.0),
    ] {
        metrics.record(f64::NAN, false, false, &mut info).unwrap();
    }
    let mut final_info = Info::new();
    metrics.record(0.0, false, true, &mut final_info).unwrap();
    let summary = metrics.summary();
    assert_eq!(summary.length(), 5);
    assert_eq!(summary.values()[0].count(), 2);
    assert_eq!(summary.values()[0].value(), Some(5.0));
    assert_eq!(summary.values()[1].count(), 0);
    assert_eq!(summary.values()[1].value(), None);
    let Some(InfoValue::Map(payload)) = final_info.get(EPISODE_METRICS_KEY) else {
        panic!("missing payload")
    };
    let Some(InfoValue::Map(values)) = payload.get("metrics") else {
        panic!("missing metrics")
    };
    let Some(InfoValue::Map(missing)) = values.get("missing") else {
        panic!("missing named metric")
    };
    assert_eq!(missing.get("value"), Some(&InfoValue::Null));
    assert_eq!(missing.get("count"), Some(&InfoValue::U64(0)));
}

#[test]
fn episode_metric_required_missing_or_malformed_values_leave_state_and_info_unchanged() {
    for missing in [MissingMetric::Error, MissingMetric::Skip] {
        let mut metrics = EpisodeMetrics::new(vec![
            reward("first", MetricReduction::Sum),
            from_info("second", &["measurement"], MetricReduction::Mean, missing),
        ])
        .unwrap();
        let values = [
            InfoValue::F64(f64::NAN),
            InfoValue::F64(f64::INFINITY),
            InfoValue::String("bad".to_owned()),
            InfoValue::List(vec![]),
        ];
        for value in values {
            let mut info = measurement(value);
            let info_bits = format!("{info:?}");
            let before = metrics.clone();
            assert!(metrics.record(2.0, true, false, &mut info).is_err());
            assert_eq!(metrics, before);
            assert_eq!(format!("{info:?}"), info_bits);
        }
    }
    let mut metrics = EpisodeMetrics::new(vec![from_info(
        "required",
        &["measurement"],
        MetricReduction::Last,
        MissingMetric::Error,
    )])
    .unwrap();
    for mut info in [Info::new(), measurement(())] {
        let before = metrics.clone();
        let info_before = info.clone();
        assert!(metrics.record(0.0, false, false, &mut info).is_err());
        assert_eq!(metrics, before);
        assert_eq!(info, info_before);
    }
}

#[test]
fn episode_metric_integer_and_boolean_inputs_are_explicit_and_exact() {
    let mut metrics = EpisodeMetrics::new(vec![from_info(
        "last",
        &["measurement"],
        MetricReduction::Last,
        MissingMetric::Error,
    )])
    .unwrap();
    for (value, expected) in [
        (InfoValue::Bool(true), 1.0),
        (InfoValue::Bool(false), 0.0),
        (InfoValue::I64(-5), -5.0),
        (InfoValue::U64(5), 5.0),
        (InfoValue::U64(1 << 63), (1_u64 << 63) as f64),
        (InfoValue::I64(i64::MIN), i64::MIN as f64),
    ] {
        metrics
            .record(0.0, false, false, &mut measurement(value))
            .unwrap();
        assert_eq!(metrics.summary().values()[0].value(), Some(expected));
    }
    for value in [
        InfoValue::U64((1 << 53) + 1),
        InfoValue::I64(-((1 << 53) + 1)),
        InfoValue::U64(u64::MAX),
        InfoValue::I64(i64::MAX),
    ] {
        let before = metrics.clone();
        assert!(
            metrics
                .record(0.0, false, false, &mut measurement(value))
                .is_err()
        );
        assert_eq!(metrics, before);
    }
}

#[test]
fn episode_metric_paths_are_explicit_segments_not_ambiguous_dotted_strings() {
    let definition = from_info(
        "nested",
        &["measurement.value", "é"],
        MetricReduction::Last,
        MissingMetric::Error,
    );
    let mut metrics = EpisodeMetrics::new(vec![definition]).unwrap();
    let mut info = Info::from_iter([(
        "measurement.value".to_owned(),
        InfoValue::Map(BTreeMap::from([("é".to_owned(), InfoValue::F64(7.0))])),
    )]);
    metrics.record(0.0, false, false, &mut info).unwrap();
    assert_eq!(metrics.summary().values()[0].value(), Some(7.0));
}

#[test]
fn episode_metric_sum_overflow_or_nonfinite_reward_is_transactional() {
    let mut metrics = EpisodeMetrics::new(vec![reward("sum", MetricReduction::Sum)]).unwrap();
    metrics
        .record(f64::MAX, false, false, &mut Info::new())
        .unwrap();
    for value in [f64::MAX, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let before = metrics.clone();
        let mut info = Info::new();
        assert!(metrics.record(value, true, true, &mut info).is_err());
        assert_eq!(metrics, before);
        assert!(info.is_empty());
    }
}

#[test]
fn episode_metric_final_output_preserves_foreign_keys_and_rejects_collisions() {
    let mut metrics = EpisodeMetrics::new(vec![reward("return", MetricReduction::Sum)]).unwrap();
    let mut info = Info::new();
    info.insert(EPISODE_METRICS_KEY, "foreign");
    let before = metrics.clone();
    let info_before = info.clone();
    assert!(metrics.record(3.0, true, false, &mut info).is_err());
    assert_eq!(metrics, before);
    assert_eq!(info, info_before);
    let mut info = measurement(9.0);
    metrics.record(3.0, true, true, &mut info).unwrap();
    assert_eq!(info.get("measurement"), Some(&InfoValue::F64(9.0)));
    let Some(InfoValue::Map(payload)) = info.get(EPISODE_METRICS_KEY) else {
        panic!("missing payload")
    };
    assert_eq!(payload.len(), 3);
    assert_eq!(payload.get("version"), Some(&InfoValue::U64(1)));
    assert_eq!(payload.get("length"), Some(&InfoValue::U64(1)));
    let Some(InfoValue::Map(values)) = payload.get("metrics") else {
        panic!("missing metrics")
    };
    assert_eq!(
        values.get("return"),
        Some(&InfoValue::Map(
            [
                ("reduction".to_owned(), InfoValue::String("sum".to_owned())),
                ("count".to_owned(), InfoValue::U64(1)),
                ("value".to_owned(), InfoValue::F64(3.0)),
            ]
            .into_iter()
            .collect()
        ))
    );
    let before = metrics.clone();
    assert!(metrics.record(1.0, false, false, &mut Info::new()).is_err());
    assert_eq!(metrics, before);
    metrics.reset();
    assert!(!metrics.is_complete());
    assert_eq!(metrics.summary().length(), 0);
    assert_eq!(metrics.summary().values()[0].value(), None);
    metrics.record(2.0, false, true, &mut Info::new()).unwrap();
    assert_eq!(metrics.summary().values()[0].value(), Some(2.0));
}

#[test]
fn episode_metric_catalog_and_paths_enforce_exact_boundaries() {
    for name in ["", "1bad", "Upper", "a.b", "é"] {
        assert!(EpisodeMetric::new(name, MetricSource::Reward, MetricReduction::Sum).is_err());
    }
    assert!(
        EpisodeMetric::new(
            "a".repeat(MAX_METRIC_NAME_BYTES),
            MetricSource::Reward,
            MetricReduction::Sum
        )
        .is_ok()
    );
    assert!(
        EpisodeMetric::new(
            "a".repeat(MAX_METRIC_NAME_BYTES + 1),
            MetricSource::Reward,
            MetricReduction::Sum
        )
        .is_err()
    );
    let valid_path = vec!["a".repeat(MAX_METRIC_PATH_SEGMENT_BYTES); MAX_METRIC_PATH_SEGMENTS];
    for (path, valid) in [
        (valid_path, true),
        (vec![], false),
        (vec![String::new()], false),
        (vec!["a".repeat(MAX_METRIC_PATH_SEGMENT_BYTES + 1)], false),
        (vec!["a".to_owned(); MAX_METRIC_PATH_SEGMENTS + 1], false),
    ] {
        assert_eq!(
            EpisodeMetric::new(
                "name",
                MetricSource::Info {
                    path,
                    missing: MissingMetric::Skip
                },
                MetricReduction::Last
            )
            .is_ok(),
            valid
        );
    }
    assert!(EpisodeMetrics::new(vec![]).is_err());
    let definitions = (0..MAX_EPISODE_METRICS)
        .map(|index| reward(&format!("metric_{index}"), MetricReduction::Sum))
        .collect::<Vec<_>>();
    EpisodeMetrics::new(definitions.clone()).unwrap();
    let mut too_many = definitions;
    too_many.push(reward("extra", MetricReduction::Sum));
    assert!(EpisodeMetrics::new(too_many).is_err());
    assert!(EpisodeMetrics::new(vec![reward("same", MetricReduction::Sum); 2]).is_err());
}

#[test]
fn vector_episode_metric_budget_rejects_empty_overflowing_or_oversized_allocations() {
    let definitions = vec![reward("sum", MetricReduction::Sum); 1];
    assert!(VectorEpisodeMetrics::new(0, definitions.clone()).is_err());
    assert!(VectorEpisodeMetrics::new(usize::MAX, definitions.clone()).is_err());
    assert!(VectorEpisodeMetrics::new(MAX_EPISODE_METRIC_ACCUMULATORS + 1, definitions).is_err());
    assert!(
        VectorEpisodeMetrics::new(
            usize::MAX,
            vec![
                reward("sum", MetricReduction::Sum),
                reward("mean", MetricReduction::Mean)
            ]
        )
        .unwrap_err()
        .to_string()
        .contains("overflow")
    );
    let definitions = (0..MAX_EPISODE_METRICS)
        .map(|index| reward(&format!("metric_{index}"), MetricReduction::Sum))
        .collect::<Vec<_>>();
    assert!(
        VectorEpisodeMetrics::new(
            MAX_EPISODE_METRIC_ACCUMULATORS / MAX_EPISODE_METRICS,
            definitions.clone()
        )
        .is_ok()
    );
    assert!(
        VectorEpisodeMetrics::new(
            MAX_EPISODE_METRIC_ACCUMULATORS / MAX_EPISODE_METRICS + 1,
            definitions
        )
        .is_err()
    );
}
