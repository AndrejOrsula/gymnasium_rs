//! Regression tests for composing reward terms and episode timing.
use gymnasium_core::reward::{
    MAX_REWARD_COMPONENTS, MAX_REWARD_NAME_BYTES, REWARD_BREAKDOWN_KEY, RewardComponent,
    RewardComposer, RewardContribution, RewardInput, RewardNormalization, RewardShape, RewardTerm,
    RewardTiming,
};
use gymnasium_core::{GymnasiumError, Info, InfoValue};

fn constant(name: &str, weight: f64, timing: RewardTiming) -> RewardComponent {
    RewardComponent::new(
        name,
        RewardTerm::new(weight, RewardShape::Constant)
            .expect("a finite weight constructs a constant reward term"),
        timing,
    )
    .unwrap()
}

fn task(normalization: RewardNormalization) -> RewardComposer {
    RewardComposer::new(
        vec![
            constant("tracking", 2.0, RewardTiming::EveryStep),
            RewardComponent::new(
                "effort",
                RewardTerm::new(-1.0, RewardShape::AbsoluteLinear { limit: 1.0 }).unwrap(),
                RewardTiming::EveryStep,
            )
            .unwrap(),
            constant("success", 6.0, RewardTiming::OnTermination),
            constant("end_cost", -2.0, RewardTiming::OnEpisodeEnd),
        ],
        normalization,
    )
    .unwrap()
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= (2e-14 * expected.abs()).max(4.0 * f64::from_bits(1)),
        "{actual} != {expected}"
    );
}

#[test]
fn composition_timing_distinguishes_termination_from_timeout() {
    let composer = task(RewardNormalization::None);
    for (terminated, truncated, total, active) in [
        (false, false, 1.0, [true, true, false, false]),
        (true, false, 5.0, [true, true, true, true]),
        (false, true, -1.0, [true, true, false, true]),
        (true, true, 5.0, [true, true, true, true]),
    ] {
        let result = composer
            .evaluate_detailed(&[0.0, 1.0, 0.0, 0.0], terminated, truncated)
            .unwrap();
        assert_eq!(result.raw_total(), total);
        assert_eq!(result.total(), total);
        assert_eq!(result.contributions().len(), 4);
        for (contribution, expected) in result.contributions().iter().zip(active) {
            assert_eq!(contribution.active(), expected);
            if !expected {
                assert_eq!(contribution.raw(), 0.0);
                assert_eq!(contribution.reward(), 0.0);
            }
        }
        assert_eq!(
            composer
                .evaluate(&[0.0, 1.0, 0.0, 0.0], terminated, truncated)
                .unwrap()
                .to_bits(),
            result.total().to_bits()
        );
    }
    assert_eq!(composer.raw_range().min, Some(-1.0));
    assert_eq!(composer.raw_range().max, Some(8.0));
    assert_eq!(composer.range(), composer.raw_range());
}

#[test]
fn composition_normalizers_have_distinct_closed_form_semantics() {
    for (normalization, ongoing, final_total, contributions) in [
        (RewardNormalization::None, 1.0, 5.0, [2.0, -1.0, 6.0, -2.0]),
        (
            RewardNormalization::PerStepBound,
            1.0 / 11.0,
            5.0 / 11.0,
            [2.0 / 11.0, -1.0 / 11.0, 6.0 / 11.0, -2.0 / 11.0],
        ),
        (
            RewardNormalization::EpisodeBound { max_steps: 4 },
            1.0 / 20.0,
            5.0 / 20.0,
            [0.1, -0.05, 0.3, -0.1],
        ),
        (
            RewardNormalization::DenseHorizon { max_steps: 4 },
            0.25,
            4.25,
            [0.5, -0.25, 6.0, -2.0],
        ),
    ] {
        let composer = task(normalization);
        assert_eq!(composer.normalization(), normalization);
        close(
            composer
                .evaluate(&[0.0, 1.0, 0.0, 0.0], false, false)
                .unwrap(),
            ongoing,
        );
        let result = composer
            .evaluate_detailed(&[0.0, 1.0, 0.0, 0.0], true, false)
            .unwrap();
        assert_eq!(result.raw_total(), 5.0);
        close(result.total(), final_total);
        for (contribution, expected) in result.contributions().iter().zip(contributions) {
            close(contribution.reward(), expected);
        }
        assert_eq!(
            result.total().to_bits(),
            result
                .contributions()
                .iter()
                .map(RewardContribution::reward)
                .sum::<f64>()
                .to_bits()
        );
    }
}

#[test]
fn composition_episode_bound_covers_full_and_short_signed_episodes() {
    for sign in [-1.0, 1.0] {
        let composer = RewardComposer::new(
            vec![
                constant("dense", sign * 2.0, RewardTiming::EveryStep),
                constant("terminal", sign * 6.0, RewardTiming::OnTermination),
            ],
            RewardNormalization::EpisodeBound { max_steps: 4 },
        )
        .unwrap();
        for (steps, terminated, expected) in [
            (4, true, 1.0),
            (2, true, 10.0 / 14.0),
            (4, false, 8.0 / 14.0),
        ] {
            let mut total = 0.0;
            for index in 0..steps {
                let ended = index + 1 == steps;
                total += composer
                    .evaluate(&[0.0, 0.0], ended && terminated, ended && !terminated)
                    .unwrap();
            }
            close(total, sign * expected);
        }
    }
}

#[test]
fn composition_zero_and_subnormal_bounds_do_not_divide_by_zero_or_overflow() {
    for normalization in [
        RewardNormalization::None,
        RewardNormalization::PerStepBound,
        RewardNormalization::EpisodeBound { max_steps: 2 },
        RewardNormalization::DenseHorizon { max_steps: 2 },
    ] {
        let composer = RewardComposer::new(
            vec![constant("off", 0.0, RewardTiming::EveryStep)],
            normalization,
        )
        .unwrap();
        assert_eq!(composer.evaluate(&[f64::MAX], true, true).unwrap(), 0.0);
        assert_eq!(composer.range().min, Some(0.0));
        assert_eq!(composer.range().max, Some(0.0));
    }
    let tiny = f64::from_bits(1);
    for (normalization, expected) in [
        (RewardNormalization::PerStepBound, 1.0),
        (RewardNormalization::EpisodeBound { max_steps: 2 }, 0.5),
    ] {
        let composer = RewardComposer::new(
            vec![constant("tiny", -tiny, RewardTiming::EveryStep)],
            normalization,
        )
        .unwrap();
        assert_eq!(composer.evaluate(&[0.0], false, false).unwrap(), -expected);
        assert_eq!(composer.range().min, Some(-expected));
    }
}

#[test]
fn composition_names_and_order_do_not_infer_event_timing_or_reassociate_sums() {
    let composer = RewardComposer::new(
        vec![
            constant("terminal_dense", 1e16, RewardTiming::EveryStep),
            constant("opposite", -1e16, RewardTiming::EveryStep),
            constant("residual", 1.0, RewardTiming::EveryStep),
        ],
        RewardNormalization::None,
    )
    .unwrap();
    assert_eq!(composer.evaluate(&[0.0; 3], false, false).unwrap(), 1.0);
    let result = composer.evaluate_detailed(&[0.0; 3], false, false).unwrap();
    assert_eq!(result.raw_total(), 1.0);
    assert_eq!(result.total(), 1.0);
    assert_eq!(result.contributions()[0].name(), "terminal_dense");
    assert_eq!(result.contributions()[0].timing(), RewardTiming::EveryStep);
    assert_eq!(composer.components()[0].name(), "terminal_dense");
    assert_eq!(composer.components()[0].term().weight(), 1e16);
    assert_eq!(composer.components()[0].timing(), RewardTiming::EveryStep);
}

#[test]
fn composition_rejects_invalid_catalogs_and_horizons() {
    let term = RewardTerm::new(1.0, RewardShape::Constant).unwrap();
    for name in [
        "",
        "Upper",
        "1first",
        "a.b",
        "a-b",
        "two words",
        "é",
        "_first",
        "a\n",
    ] {
        assert!(
            RewardComponent::new(name, term, RewardTiming::EveryStep).is_err(),
            "{name:?}"
        );
    }
    assert!(
        RewardComponent::new(
            "a".repeat(MAX_REWARD_NAME_BYTES),
            term,
            RewardTiming::EveryStep
        )
        .is_ok()
    );
    assert!(
        RewardComponent::new(
            "a".repeat(MAX_REWARD_NAME_BYTES + 1),
            term,
            RewardTiming::EveryStep
        )
        .is_err()
    );
    assert!(RewardComposer::new(vec![], RewardNormalization::None).is_err());
    assert!(
        RewardComposer::new(
            vec![constant("same", 1.0, RewardTiming::EveryStep); 2],
            RewardNormalization::None
        )
        .is_err()
    );
    let components = (0..MAX_REWARD_COMPONENTS)
        .map(|index| constant(&format!("term_{index}"), 1.0, RewardTiming::EveryStep))
        .collect::<Vec<_>>();
    RewardComposer::new(components.clone(), RewardNormalization::None).unwrap();
    let mut too_many = components;
    too_many.push(constant("extra", 1.0, RewardTiming::EveryStep));
    assert!(RewardComposer::new(too_many, RewardNormalization::None).is_err());
    for normalization in [
        RewardNormalization::EpisodeBound { max_steps: 0 },
        RewardNormalization::DenseHorizon { max_steps: 0 },
    ] {
        assert!(
            RewardComposer::new(
                vec![constant("one", 1.0, RewardTiming::EveryStep)],
                normalization
            )
            .is_err()
        );
    }
}

#[test]
fn composition_rejects_unrepresentable_bounds_even_when_terms_could_cancel() {
    assert!(
        RewardComposer::new(
            vec![
                constant("positive", f64::MAX, RewardTiming::EveryStep),
                constant("negative", -f64::MAX, RewardTiming::EveryStep)
            ],
            RewardNormalization::None,
        )
        .is_err()
    );
    assert!(
        RewardComposer::new(
            vec![constant("large", f64::MAX, RewardTiming::EveryStep)],
            RewardNormalization::EpisodeBound { max_steps: 2 }
        )
        .is_err()
    );
    let only_event = RewardComposer::new(
        vec![constant("large", f64::MAX, RewardTiming::OnEpisodeEnd)],
        RewardNormalization::EpisodeBound {
            max_steps: u32::MAX,
        },
    )
    .unwrap();
    assert_eq!(only_event.evaluate(&[0.0], false, true).unwrap(), 1.0);
}

#[test]
fn composition_rejects_nonfinite_and_wrong_length_inputs_even_if_inactive() {
    let composer = task(RewardNormalization::None);
    for values in [&[][..], &[0.0; 3], &[0.0; 5]] {
        assert!(matches!(
            composer.evaluate(values, false, false),
            Err(GymnasiumError::ValueError(_))
        ));
    }
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            composer
                .evaluate(&[0.0, 1.0, 0.0, invalid], false, false)
                .is_err()
        );
        assert!(
            composer
                .evaluate_detailed(&[0.0, 1.0, 0.0, invalid], false, false)
                .is_err()
        );
    }
    let off = RewardComposer::new(
        vec![constant("off", 0.0, RewardTiming::EveryStep)],
        RewardNormalization::None,
    )
    .unwrap();
    assert!(off.evaluate(&[f64::NAN], false, false).is_err());
}

#[test]
fn composition_skips_only_inactive_transforms_and_keeps_catalog_reusable_after_error() {
    let term = RewardTerm::new(1.0, RewardShape::Gaussian { scale: 1.0 })
        .unwrap()
        .with_input(RewardInput::Distance {
            target: -f64::MAX,
            tolerance: 0.0,
        })
        .unwrap();
    let composer = RewardComposer::new(
        vec![RewardComponent::new("terminal", term, RewardTiming::OnTermination).unwrap()],
        RewardNormalization::None,
    )
    .unwrap();
    assert_eq!(composer.evaluate(&[f64::MAX], false, true).unwrap(), 0.0);
    assert!(
        composer
            .evaluate_detailed(&[f64::MAX], true, false)
            .is_err()
    );
    assert_eq!(composer.evaluate(&[-f64::MAX], true, false).unwrap(), 1.0);
}

#[test]
fn composition_breakdown_is_opt_in_bounded_and_preserves_colliding_info() {
    let composer = task(RewardNormalization::DenseHorizon { max_steps: 4 });
    let result = composer
        .evaluate_detailed(&[0.0, 1.0, 0.0, 0.0], false, true)
        .unwrap();
    let mut info = Info::new();
    info.insert("task", "tracking");
    result.write_info(&mut info).unwrap();
    assert_eq!(info.len(), 2);
    let Some(InfoValue::Map(breakdown)) = info.get(REWARD_BREAKDOWN_KEY) else {
        panic!("missing breakdown")
    };
    assert_eq!(breakdown.len(), 4);
    assert_eq!(breakdown.get("version"), Some(&InfoValue::U64(1)));
    assert_eq!(breakdown.get("raw_total"), Some(&InfoValue::F64(-1.0)));
    assert_eq!(breakdown.get("total"), Some(&InfoValue::F64(-1.75)));
    let Some(InfoValue::Map(terms)) = breakdown.get("terms") else {
        panic!("missing terms")
    };
    assert_eq!(terms.len(), 4);
    assert_eq!(
        terms.get("success"),
        Some(&InfoValue::Map(
            [
                (
                    "timing".to_owned(),
                    InfoValue::String("on_termination".to_owned())
                ),
                ("active".to_owned(), InfoValue::Bool(false)),
                ("raw".to_owned(), InfoValue::F64(0.0)),
                ("reward".to_owned(), InfoValue::F64(0.0)),
            ]
            .into_iter()
            .collect()
        ))
    );
    let before = info.clone();
    assert!(result.write_info(&mut info).is_err());
    assert_eq!(info, before);
    let mut foreign = Info::new();
    foreign.insert(REWARD_BREAKDOWN_KEY, "owned elsewhere");
    let before = foreign.clone();
    assert!(result.write_info(&mut foreign).is_err());
    assert_eq!(foreign, before);
}
