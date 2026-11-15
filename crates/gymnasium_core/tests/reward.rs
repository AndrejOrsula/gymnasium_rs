//! Regression tests for reward shapes and input validation.
use gymnasium_core::GymnasiumError;
use gymnasium_core::reward::{Comparison, Direction, RewardInput, RewardShape, RewardTerm};

fn close(actual: f64, expected: f64) {
    let tolerance = (2e-14 * expected.abs()).max(4.0 * f64::from_bits(1));
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn shapes() -> Vec<RewardShape> {
    vec![
        RewardShape::Constant,
        RewardShape::SignedLinear { limit: 4.0 },
        RewardShape::AbsoluteLinear { limit: 4.0 },
        RewardShape::Quadratic { limit: 4.0 },
        RewardShape::LogCosh { limit: 4.0 },
        RewardShape::Gaussian { scale: 2.0 },
        RewardShape::Laplacian { scale: 2.0 },
        RewardShape::OneMinusTanh { scale: 2.0 },
        RewardShape::Lorentzian { scale: 2.0 },
        RewardShape::Tukey { radius: 2.0 },
        RewardShape::Threshold {
            threshold: 1.0,
            comparison: Comparison::GreaterEqual,
        },
        RewardShape::SoftThreshold {
            threshold: 1.0,
            sharpness: 2.0,
            direction: Direction::Increasing,
        },
    ]
}

#[test]
fn reward_shapes_match_known_numerical_values() {
    for (shape, input, expected) in [
        (RewardShape::Constant, 7.0, 2.0),
        (RewardShape::SignedLinear { limit: 10.0 }, -2.0, -4.0),
        (RewardShape::AbsoluteLinear { limit: 10.0 }, -2.0, 4.0),
        (RewardShape::Quadratic { limit: 10.0 }, -2.0, 8.0),
        (
            RewardShape::LogCosh { limit: 10.0 },
            1.0,
            0.8675616609660544,
        ),
        (
            RewardShape::Gaussian { scale: 2.0 },
            2.0,
            1.2130613194252668,
        ),
        (
            RewardShape::Laplacian { scale: 2.0 },
            2.0,
            0.7357588823428847,
        ),
        (
            RewardShape::OneMinusTanh { scale: 2.0 },
            2.0,
            0.4768116880884703,
        ),
        (RewardShape::Lorentzian { scale: 2.0 }, 2.0, 1.0),
        (RewardShape::Tukey { radius: 2.0 }, 1.0, 1.125),
    ] {
        close(
            RewardTerm::new(2.0, shape)
                .expect("valid reward shape and weight construct a reward term")
                .evaluate(input)
                .expect("the constructed reward term evaluates this finite sample"),
            expected,
        );
    }
}

#[test]
fn reward_log_cosh_handles_signed_moderate_inputs() {
    let term = RewardTerm::new(2.0, RewardShape::LogCosh { limit: 10.0 }).unwrap();
    let expected = 2.0 * 0.5_f64.cosh().ln();
    for input in [0.5, -0.5] {
        close(term.evaluate(input).unwrap(), expected);
    }
}

#[test]
fn reward_cost_caps_apply_after_weighting_and_preserve_signed_input() {
    for shape in [
        RewardShape::AbsoluteLinear { limit: 3.0 },
        RewardShape::Quadratic { limit: 3.0 },
        RewardShape::LogCosh { limit: 3.0 },
    ] {
        let term = RewardTerm::new(-2.0, shape).unwrap();
        assert_eq!(term.evaluate(100.0).unwrap(), -3.0);
        assert_eq!(term.evaluate(-100.0).unwrap(), -3.0);
        assert_eq!(term.range().min, Some(-3.0));
        assert_eq!(term.range().max, Some(0.0));
    }
    let signed = RewardTerm::new(-2.0, RewardShape::SignedLinear { limit: 3.0 }).unwrap();
    assert_eq!(signed.evaluate(-100.0).unwrap(), 3.0);
    assert_eq!(signed.evaluate(100.0).unwrap(), -3.0);
    assert_eq!(signed.range().min, Some(-3.0));
    assert_eq!(signed.range().max, Some(3.0));
}

#[test]
fn reward_tracking_deadband_and_one_sided_barriers_compose() {
    let tracking = RewardTerm::new(1.0, RewardShape::Gaussian { scale: 2.0 })
        .unwrap()
        .with_input(RewardInput::Distance {
            target: 10.0,
            tolerance: 1.0,
        })
        .unwrap();
    for value in [9.0, 9.5, 10.0, 11.0] {
        assert_eq!(tracking.evaluate(value).unwrap(), 1.0);
    }
    close(tracking.evaluate(13.0).unwrap(), 0.6065306597126334);
    assert_eq!(
        tracking.evaluate(7.0).unwrap(),
        tracking.evaluate(13.0).unwrap()
    );

    let cost = RewardTerm::new(-2.0, RewardShape::AbsoluteLinear { limit: 10.0 }).unwrap();
    let upper = cost
        .with_input(RewardInput::Above { threshold: 3.0 })
        .unwrap();
    let lower = cost
        .with_input(RewardInput::Below { threshold: 3.0 })
        .unwrap();
    assert_eq!(upper.evaluate(2.0).unwrap(), 0.0);
    assert_eq!(upper.evaluate(3.0).unwrap(), 0.0);
    assert_eq!(upper.evaluate(5.0).unwrap(), -4.0);
    assert_eq!(lower.evaluate(1.0).unwrap(), -4.0);
    assert_eq!(lower.evaluate(3.0).unwrap(), 0.0);
    assert_eq!(lower.evaluate(4.0).unwrap(), 0.0);
}

#[test]
fn reward_threshold_inclusivity_is_explicit() {
    for (comparison, expected) in [
        (Comparison::Less, [1.0, 0.0, 0.0]),
        (Comparison::LessEqual, [1.0, 1.0, 0.0]),
        (Comparison::Greater, [0.0, 0.0, 1.0]),
        (Comparison::GreaterEqual, [0.0, 1.0, 1.0]),
    ] {
        let term = RewardTerm::new(
            1.0,
            RewardShape::Threshold {
                threshold: 0.0,
                comparison,
            },
        )
        .unwrap();
        for (value, wanted) in [-1.0, 0.0, 1.0].into_iter().zip(expected) {
            assert_eq!(term.evaluate(value).unwrap(), wanted);
        }
    }
}

#[test]
fn reward_logistic_handles_direction_zero_sharpness_and_extreme_tails() {
    for direction in [Direction::Increasing, Direction::Decreasing] {
        let term = RewardTerm::new(
            2.0,
            RewardShape::SoftThreshold {
                threshold: 1.0,
                sharpness: 2.0,
                direction,
            },
        )
        .unwrap();
        assert_eq!(term.evaluate(1.0).unwrap(), 1.0);
        let (low, high) = if direction == Direction::Increasing {
            (0.0, 2.0)
        } else {
            (2.0, 0.0)
        };
        assert_eq!(term.evaluate(-f64::MAX).unwrap(), low);
        assert_eq!(term.evaluate(f64::MAX).unwrap(), high);
        let flat = RewardTerm::new(
            2.0,
            RewardShape::SoftThreshold {
                threshold: -f64::MAX,
                sharpness: 0.0,
                direction,
            },
        )
        .unwrap();
        assert_eq!(flat.evaluate(f64::MAX).unwrap(), 1.0);
    }
}

#[test]
fn reward_gaussian_scales_before_squaring() {
    for scale in [f64::MIN_POSITIVE, 1e-200, 1e200, f64::MAX] {
        let term = RewardTerm::new(1.0, RewardShape::Gaussian { scale }).unwrap();
        assert_eq!(term.evaluate(0.0).unwrap(), 1.0);
        close(term.evaluate(scale).unwrap(), 0.6065306597126334);
        assert_eq!(
            term.evaluate(-scale).unwrap(),
            term.evaluate(scale).unwrap()
        );
    }
}

#[test]
fn reward_weighted_tails_remain_representable() {
    // Decimal high-precision oracles: multiplying a representable weight after an
    // underflowed unit kernel must not destroy a representable final contribution.
    let gaussian = RewardTerm::new(1e308, RewardShape::Gaussian { scale: 1.0 }).unwrap();
    close(gaussian.evaluate(40.0).unwrap(), 3.667874584177687e-40);
    let laplacian = RewardTerm::new(1e308, RewardShape::Laplacian { scale: 1.0 }).unwrap();
    close(laplacian.evaluate(740.0).unwrap(), 4.188739880048049e-14);
    let tanh = RewardTerm::new(1.0, RewardShape::OneMinusTanh { scale: 1.0 }).unwrap();
    close(tanh.evaluate(20.0).unwrap(), 8.496708510583178e-18);
    let lorentzian = RewardTerm::new(1e308, RewardShape::Lorentzian { scale: 1.0 }).unwrap();
    close(lorentzian.evaluate(1e200).unwrap(), 1e-92);
    let lorentzian = RewardTerm::new(1e308, RewardShape::Lorentzian { scale: 0.5 }).unwrap();
    close(lorentzian.evaluate(1e308).unwrap(), 2.5e-309);
    let sigmoid = RewardTerm::new(
        1e308,
        RewardShape::SoftThreshold {
            threshold: 0.0,
            sharpness: 1.0,
            direction: Direction::Increasing,
        },
    )
    .unwrap();
    close(sigmoid.evaluate(-740.0).unwrap(), 4.188739880048049e-14);
}

#[test]
fn reward_soft_threshold_scales_an_overflowing_difference() {
    let increasing = RewardTerm::new(
        1.0,
        RewardShape::SoftThreshold {
            threshold: -1e308,
            sharpness: 1e-308,
            direction: Direction::Increasing,
        },
    )
    .unwrap();
    close(increasing.evaluate(1e308).unwrap(), 0.8807970779778824);
    let decreasing = RewardTerm::new(
        1.0,
        RewardShape::SoftThreshold {
            threshold: 1e308,
            sharpness: 1e-308,
            direction: Direction::Decreasing,
        },
    )
    .unwrap();
    close(decreasing.evaluate(-1e308).unwrap(), 0.8807970779778824);
}

#[test]
fn reward_quadratic_and_log_cosh_do_not_overflow_before_weighting() {
    let quadratic = RewardTerm::new(1e-300, RewardShape::Quadratic { limit: f64::MAX }).unwrap();
    close(quadratic.evaluate(1e200).unwrap(), 1e100);
    let tiny = RewardTerm::new(1e308, RewardShape::LogCosh { limit: f64::MAX }).unwrap();
    close(tiny.evaluate(1e-200).unwrap(), 5e-93);
    let large = RewardTerm::new(1.0, RewardShape::LogCosh { limit: f64::MAX }).unwrap();
    close(large.evaluate(1000.0).unwrap(), 999.3068528194401);
    for shape in [
        RewardShape::AbsoluteLinear { limit: 2.0 },
        RewardShape::Quadratic { limit: 2.0 },
        RewardShape::LogCosh { limit: 2.0 },
    ] {
        assert_eq!(
            RewardTerm::new(f64::MAX, shape)
                .unwrap()
                .evaluate(f64::MAX)
                .unwrap(),
            2.0
        );
    }
}

#[test]
fn reward_compact_support_is_exact_at_and_outside_radius() {
    let term = RewardTerm::new(-2.0, RewardShape::Tukey { radius: 0.5 }).unwrap();
    assert_eq!(term.evaluate(0.0).unwrap(), -2.0);
    for value in [-f64::MAX, -1.0, -0.5, 0.5, 1.0, f64::MAX] {
        assert_eq!(term.evaluate(value).unwrap(), 0.0);
    }
}

#[test]
fn reward_kernels_are_symmetric_monotone_and_bounded() {
    for shape in [
        RewardShape::Gaussian { scale: 1.0 },
        RewardShape::Laplacian { scale: 1.0 },
        RewardShape::OneMinusTanh { scale: 1.0 },
        RewardShape::Lorentzian { scale: 1.0 },
        RewardShape::Tukey { radius: 1.0 },
    ] {
        let term = RewardTerm::new(1.0, shape).unwrap();
        let mut previous = 1.0;
        for value in [0.0, 1e-8, 0.25, 0.5, 1.0, 2.0, 10.0, f64::MAX] {
            let reward = term.evaluate(value).unwrap();
            assert!((0.0..=previous).contains(&reward));
            assert_eq!(reward, term.evaluate(-value).unwrap());
            previous = reward;
        }
    }
    for shape in shapes() {
        for weight in [-f64::MAX, -2.0, -0.0, 0.0, 2.0, f64::MAX] {
            let term = RewardTerm::new(weight, shape).unwrap();
            let range = term.range();
            for value in [-f64::MAX, -1.0, 0.0, 1.0, f64::MAX] {
                let reward = term.evaluate(value).unwrap();
                assert!(reward.is_finite());
                assert!(
                    reward >= range.min.unwrap() && reward <= range.max.unwrap(),
                    "{term:?}: {reward} outside {range:?}"
                );
            }
        }
    }
}

#[test]
fn reward_configuration_rejects_non_finite_and_invalid_parameters() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(RewardTerm::new(bad, RewardShape::Constant).is_err());
        assert!(
            RewardTerm::new(
                1.0,
                RewardShape::Threshold {
                    threshold: bad,
                    comparison: Comparison::Less
                }
            )
            .is_err()
        );
        assert!(
            RewardTerm::new(
                1.0,
                RewardShape::SoftThreshold {
                    threshold: bad,
                    sharpness: 1.0,
                    direction: Direction::Increasing
                }
            )
            .is_err()
        );
    }
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for shape in [
            RewardShape::SignedLinear { limit: bad },
            RewardShape::AbsoluteLinear { limit: bad },
            RewardShape::Quadratic { limit: bad },
            RewardShape::LogCosh { limit: bad },
            RewardShape::Gaussian { scale: bad },
            RewardShape::Laplacian { scale: bad },
            RewardShape::OneMinusTanh { scale: bad },
            RewardShape::Lorentzian { scale: bad },
            RewardShape::Tukey { radius: bad },
        ] {
            assert!(
                RewardTerm::new(0.0, shape).is_err(),
                "disabled terms still validate configuration: {shape:?}"
            );
        }
    }
    for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            RewardTerm::new(
                1.0,
                RewardShape::SoftThreshold {
                    threshold: 0.0,
                    sharpness: bad,
                    direction: Direction::Increasing
                }
            )
            .is_err()
        );
    }
}

#[test]
fn reward_input_configuration_and_overflow_are_rejected() {
    let term = RewardTerm::new(1.0, RewardShape::Constant).unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for input in [
            RewardInput::Above { threshold: bad },
            RewardInput::Below { threshold: bad },
            RewardInput::Distance {
                target: bad,
                tolerance: 0.0,
            },
            RewardInput::Distance {
                target: 0.0,
                tolerance: bad,
            },
        ] {
            assert!(term.with_input(input).is_err());
        }
    }
    assert!(
        term.with_input(RewardInput::Distance {
            target: 0.0,
            tolerance: -1.0
        })
        .is_err()
    );
    for (input, value) in [
        (
            RewardInput::Above {
                threshold: -f64::MAX,
            },
            f64::MAX,
        ),
        (
            RewardInput::Below {
                threshold: f64::MAX,
            },
            -f64::MAX,
        ),
        (
            RewardInput::Distance {
                target: -f64::MAX,
                tolerance: 0.0,
            },
            f64::MAX,
        ),
    ] {
        assert!(matches!(
            term.with_input(input).unwrap().evaluate(value),
            Err(GymnasiumError::ValueError(_))
        ));
    }
}

#[test]
fn reward_disabled_terms_do_not_hide_invalid_samples() {
    for shape in shapes() {
        for weight in [0.0, 1.0] {
            let term = RewardTerm::new(weight, shape).unwrap();
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(matches!(
                    term.evaluate(bad),
                    Err(GymnasiumError::ValueError(_))
                ));
            }
        }
        let term = RewardTerm::new(0.0, shape)
            .unwrap()
            .with_input(RewardInput::Distance {
                target: -f64::MAX,
                tolerance: 0.0,
            })
            .unwrap();
        assert!(!term.enabled());
        assert_eq!(term.evaluate(f64::MAX).unwrap(), 0.0);
        assert_eq!(term.range().min, Some(0.0));
        assert_eq!(term.range().max, Some(0.0));
    }
}

#[test]
fn reward_batch_is_atomic_for_late_errors_and_length_mismatch() {
    let term = RewardTerm::new(1.0, RewardShape::Gaussian { scale: 1.0 }).unwrap();
    let mut output = [7.0, 8.0, 9.0];
    assert!(
        term.evaluate_batch(&[0.0, 1.0, f64::NAN], &mut output)
            .is_err()
    );
    assert_eq!(output, [7.0, 8.0, 9.0]);
    assert!(term.evaluate_batch(&[0.0], &mut output).is_err());
    assert_eq!(output, [7.0, 8.0, 9.0]);
    let term = term
        .with_input(RewardInput::Distance {
            target: -f64::MAX,
            tolerance: 0.0,
        })
        .unwrap();
    assert!(
        term.evaluate_batch(&[-f64::MAX, -f64::MAX, f64::MAX], &mut output)
            .is_err()
    );
    assert_eq!(output, [7.0, 8.0, 9.0]);
}

#[test]
fn reward_batch_matches_scalar_and_accepts_empty_slices() {
    let values = [-100.0, -1.0, 0.0, 1.0, 100.0];
    for shape in shapes() {
        let term = RewardTerm::new(-2.0, shape).unwrap();
        term.evaluate_batch(&[], &mut []).unwrap();
        let mut output = [0.0; 5];
        term.evaluate_batch(&values, &mut output).unwrap();
        for (value, reward) in values.into_iter().zip(output) {
            assert_eq!(reward.to_bits(), term.evaluate(value).unwrap().to_bits());
        }
        assert_eq!(term.weight(), -2.0);
        assert_eq!(term.shape(), shape);
        assert_eq!(term.input(), RewardInput::Value);
    }
}
