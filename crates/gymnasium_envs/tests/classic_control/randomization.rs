//! Sampling, domain randomization, level spaces, and the success signal.
//!
//! These are the surfaces an environment-design or randomization loop drives, and each has one
//! property that makes it safe to turn on. The sampler must replay from a seed. The wrapper must
//! not move the environment's own random stream, or every seeded comparison across the wrapper
//! boundary would differ for a reason unrelated to the parameters. The vector wrapper must redraw
//! the lanes that ended and only those. The level space must describe what the environment
//! actually accepts. The success flag must be off unless asked for, and must appear only on the
//! step that terminates.

use std::collections::BTreeMap;

use gymnasium_core::{
    DomainRandomization, Env, EnvParams, InfoValue, ParamDistribution, ParamSampler,
    ParameterizedEnv, ResetOptions, SyncVectorEnv, VectorAutoResetMode, VectorDomainRandomization,
    VectorEnv, VectorResetOptions,
};
use gymnasium_envs::classic_control::mountain_car_continuous_params::MountainCarContinuousParams;
use gymnasium_envs::classic_control::pendulum_params::PendulumParams;
use gymnasium_envs::{
    AcrobotEnv, CartPoleEnv, MountainCarConfig, MountainCarContinuousConfig,
    MountainCarContinuousEnv, MountainCarEnv, PendulumConfig, PendulumEnv, PointMassEnv,
};
use rand::{make_rng, rngs::StdRng, SeedableRng};

fn pendulum() -> PendulumEnv {
    PendulumEnv::new(PendulumConfig::default().with_seed(9)).unwrap()
}

/// A seeded sampler replays: the same seed draws the same levels in the same order.
#[test]
fn a_seeded_sampler_replays_exactly() {
    let sampler = ParamSampler::<PendulumParams>::new()
        .with(
            "gravity",
            ParamDistribution::Uniform {
                low: 5.0,
                high: 15.0,
            },
        )
        .unwrap()
        .with(
            "mass",
            ParamDistribution::LogUniform {
                low: 0.5,
                high: 2.0,
            },
        )
        .unwrap()
        .with("length", ParamDistribution::Choice(vec![0.5, 1.0, 2.0]))
        .unwrap();

    let draw = |seed: u64| -> Vec<Vec<f64>> {
        let mut rng = StdRng::seed_from_u64(seed);
        let base = PendulumParams::defaults();
        (0..8)
            .map(|_| sampler.sample(&base, &mut rng).unwrap().to_values())
            .collect()
    };

    assert_eq!(draw(4), draw(4));
    assert_ne!(draw(4), draw(5));
}

/// Every draw is checked, never repaired. A distribution that reaches outside a field's domain
/// produces an error, because a clamped level is a level the caller did not ask for and cannot
/// see they got.
#[test]
fn a_draw_outside_the_domain_is_an_error_and_never_a_clamp() {
    let sampler = ParamSampler::<PendulumParams>::new()
        .with("mass", ParamDistribution::Fixed(-1.0))
        .unwrap();
    let error = sampler
        .sample(&PendulumParams::defaults(), &mut make_rng::<StdRng>())
        .unwrap_err()
        .to_string();
    assert!(error.contains("domain"), "{error}");
}

/// A draw that violates a cross-field rule is refused by the owner's own `validate`, which is
/// the only place that rule lives.
#[test]
fn a_draw_that_breaks_a_cross_field_rule_is_refused() {
    let sampler = ParamSampler::<MountainCarContinuousParams>::new()
        .with("reset_low", ParamDistribution::Fixed(0.0))
        .unwrap();
    let error = sampler
        .sample(
            &MountainCarContinuousParams::defaults(),
            &mut make_rng::<StdRng>(),
        )
        .unwrap_err()
        .to_string();
    assert!(error.contains("strictly below"), "{error}");
}

/// A static field cannot be randomized, and the refusal happens when the sampler is built rather
/// than at the first draw, so a sampler that cannot be used says so immediately.
#[test]
fn a_static_field_cannot_be_randomized() {
    let error = ParamSampler::<PendulumParams>::new()
        .with("max_torque", ParamDistribution::Fixed(3.0))
        .unwrap_err()
        .to_string();
    assert!(error.contains("static"), "{error}");
}

/// `over_default_ranges` randomizes exactly the dynamic fields, using each field's own declared
/// range and scale.
#[test]
fn the_default_sampler_covers_every_dynamic_field() {
    let sampler = ParamSampler::<PendulumParams>::over_default_ranges().unwrap();
    assert_eq!(
        sampler.field_names(),
        vec![
            "gravity",
            "mass",
            "length",
            "reset_theta_bound",
            "reset_thetadot_bound"
        ]
    );
    for _ in 0..64 {
        sampler
            .sample(&PendulumParams::defaults(), &mut make_rng::<StdRng>())
            .expect("a draw from the declared default ranges must always be valid");
    }
}

/// An empty randomization wrapper is invisible: the same seed produces the same trajectory,
/// observation for observation, as the unwrapped environment. This is the property that makes it
/// safe to leave the wrapper in place while comparing against a baseline.
#[test]
fn an_empty_randomization_leaves_the_environments_own_draws_untouched() {
    let rollout = |mut env: Box<dyn FnMut(u64) -> Vec<f32>>| env(21);

    let mut bare = pendulum();
    let bare_observations = rollout(Box::new(move |seed| {
        let reset = bare
            .reset_with(ResetOptions::new().with_seed(seed))
            .unwrap();
        let mut values = reset.observation.as_slice().unwrap().to_vec();
        for _ in 0..5 {
            let step = bare.step(PendulumEnv::action(0.1).unwrap()).unwrap();
            values.extend(step.observation.as_slice().unwrap());
        }
        values
    }));

    let mut wrapped = DomainRandomization::new(pendulum(), ParamSampler::new());
    let wrapped_observations = rollout(Box::new(move |seed| {
        let reset = wrapped
            .reset_with(ResetOptions::new().with_seed(seed))
            .unwrap();
        let mut values = reset.observation.as_slice().unwrap().to_vec();
        for _ in 0..5 {
            let step = wrapped.step(PendulumEnv::action(0.1).unwrap()).unwrap();
            values.extend(step.observation.as_slice().unwrap());
        }
        values
    }));

    assert_eq!(bare_observations, wrapped_observations);
}

/// A non-empty randomization draws a fresh level at each reset, reproducibly under a seed, and
/// the level it drew is readable afterwards.
#[test]
fn a_randomized_reset_draws_a_fresh_level_and_reports_it() {
    let sampler = ParamSampler::<PendulumParams>::new()
        .with(
            "gravity",
            ParamDistribution::Uniform {
                low: 1.0,
                high: 20.0,
            },
        )
        .unwrap();

    // Seed once, then let the stream run: the sequence of levels a training loop sees.
    let levels = |seed: u64| -> Vec<f64> {
        let mut env = DomainRandomization::new(pendulum(), sampler.clone());
        env.reset_with(ResetOptions::new().with_seed(seed)).unwrap();
        let mut drawn = vec![env.params().gravity];
        for _ in 0..3 {
            env.reset().unwrap();
            drawn.push(env.params().gravity);
        }
        drawn
    };

    let first = levels(3);
    assert_eq!(first, levels(3), "a seeded randomization must replay");
    assert_ne!(first, levels(4));
    assert!(
        first.windows(2).any(|pair| pair[0] != pair[1]),
        "successive resets must draw different levels: {first:?}"
    );
}

/// Seeding a reset reproduces the whole episode, and the level is part of the episode. A loop
/// that re-seeds every reset is asking for the same episode back, so it gets the same level too.
#[test]
fn re_seeding_every_reset_reproduces_the_same_level() {
    let sampler = ParamSampler::<PendulumParams>::new()
        .with(
            "gravity",
            ParamDistribution::Uniform {
                low: 1.0,
                high: 20.0,
            },
        )
        .unwrap();
    let mut env = DomainRandomization::new(pendulum(), sampler);

    let mut drawn = Vec::new();
    for _ in 0..3 {
        env.reset_with(ResetOptions::new().with_seed(3)).unwrap();
        drawn.push(env.params().gravity);
    }
    assert_eq!(drawn[0], drawn[1]);
    assert_eq!(drawn[1], drawn[2]);
}

/// A caller pinning a level in the reset options is replaying something, and a replay must not be
/// overwritten by a fresh draw.
#[test]
fn an_explicit_level_in_the_reset_options_wins_over_the_draw() {
    let sampler = ParamSampler::<PendulumParams>::new()
        .with(
            "gravity",
            ParamDistribution::Uniform {
                low: 1.0,
                high: 20.0,
            },
        )
        .unwrap();
    let mut env = DomainRandomization::new(pendulum(), sampler);

    env.reset_with(ResetOptions::new().with_seed(3).with_info(BTreeMap::from([(
        "params".to_string(),
        InfoValue::Map(BTreeMap::from([(
            "gravity".to_string(),
            InfoValue::F64(7.25),
        )])),
    )])))
    .unwrap();
    assert_eq!(env.params().gravity, 7.25);
}

/// The vector wrapper gives every lane its own level and redraws exactly the lanes that ended.
#[test]
fn the_vector_wrapper_redraws_only_the_lanes_that_ended() {
    let sampler = ParamSampler::<PendulumParams>::new()
        .with(
            "gravity",
            ParamDistribution::Uniform {
                low: 1.0,
                high: 20.0,
            },
        )
        .unwrap();
    let envs = SyncVectorEnv::from_envs(
        (0..3)
            .map(|index| PendulumEnv::new(PendulumConfig::default().with_seed(index)).unwrap())
            .collect::<Vec<_>>(),
        VectorAutoResetMode::NextStep,
    )
    .unwrap();
    let mut env = VectorDomainRandomization::new(envs, sampler).unwrap();

    env.reset(VectorResetOptions::new().with_worker_seeds(vec![Some(1), Some(2), Some(3)]))
        .unwrap();
    let after_reset: Vec<f64> = (0..3)
        .map(|lane| env.worker_params(lane).unwrap().gravity)
        .collect();
    assert!(
        after_reset[0] != after_reset[1] || after_reset[1] != after_reset[2],
        "each lane must draw its own level, got {after_reset:?}"
    );

    // Pendulum only ends at its 200-step cap, so no lane ends here and no lane is redrawn.
    let actions = gymnasium_core::batch_tensors(&[
        PendulumEnv::action(0.0).unwrap(),
        PendulumEnv::action(0.0).unwrap(),
        PendulumEnv::action(0.0).unwrap(),
    ])
    .unwrap();
    let step = env.step(actions).unwrap();
    assert!(step.auto_reset_mask.iter().all(|ended| !ended));
    let after_step: Vec<f64> = (0..3)
        .map(|lane| env.worker_params(lane).unwrap().gravity)
        .collect();
    assert_eq!(
        after_reset, after_step,
        "a lane that did not end must keep the level it is being scored under"
    );
}

/// The physics surface and the design surface are different spaces, and each describes what its
/// own schema declares.
#[test]
fn the_param_space_and_the_level_space_describe_their_schemas() {
    let param_space = <PendulumEnv as ParameterizedEnv>::param_space().unwrap();
    let level_space = <PendulumEnv as ParameterizedEnv>::level_space().unwrap();

    // Physics only: the five dynamic fields, and none of the three static ones.
    assert_eq!(param_space.shape(), &[5]);
    // Physics plus the two initial-state components.
    assert_eq!(level_space.shape(), &[7]);

    let level_names: Vec<&str> =
        <PendulumEnv as ParameterizedEnv>::level_schema().searchable_names();
    assert_eq!(
        level_names,
        vec![
            "gravity",
            "mass",
            "length",
            "reset_theta_bound",
            "reset_thetadot_bound",
            "init_theta",
            "init_thetadot"
        ]
    );
}

/// Every environment's level schema is well formed and its box is valid at both corners, so a
/// designer told to search it can never propose a level the environment refuses.
#[test]
fn every_level_schema_is_well_formed_and_searchable() {
    fn check<E: Env + ParameterizedEnv>(name: &str) {
        let schema = <E as ParameterizedEnv>::level_schema();
        schema
            .validate_schema()
            .unwrap_or_else(|error| panic!("{name} level schema is malformed: {error}"));
        let space = <E as ParameterizedEnv>::level_space()
            .unwrap_or_else(|error| panic!("{name} has no level space: {error}"));
        assert_eq!(space.shape(), &[schema.searchable_names().len()]);
        assert!(
            schema
                .fields()
                .iter()
                .any(|field| field.name.starts_with("init_")),
            "{name} publishes no initial-state components, so its levels cannot be replayed"
        );
    }

    check::<CartPoleEnv>("CartPole");
    check::<MountainCarEnv>("MountainCar");
    check::<MountainCarContinuousEnv>("MountainCarContinuous");
    check::<PendulumEnv>("Pendulum");
    check::<PointMassEnv>("PointMass");
    check::<AcrobotEnv>("Acrobot");
}

/// A level map splits into the two reset keys it is made of, and a half-specified initial state
/// is refused rather than silently completed.
#[test]
fn a_level_map_splits_into_parameters_and_an_initial_state() {
    let schema = <PendulumEnv as ParameterizedEnv>::level_schema();

    let split = schema
        .split_level_map(&BTreeMap::from([
            ("gravity".to_string(), InfoValue::F64(3.0)),
            ("init_theta".to_string(), InfoValue::F64(0.25)),
            ("init_thetadot".to_string(), InfoValue::F64(-0.5)),
        ]))
        .unwrap();
    assert_eq!(
        split.params,
        BTreeMap::from([("gravity".to_string(), InfoValue::F64(3.0))])
    );
    assert_eq!(split.initial_state, Some(vec![0.25, -0.5]));

    let params_only = schema
        .split_level_map(&BTreeMap::from([(
            "gravity".to_string(),
            InfoValue::F64(3.0),
        )]))
        .unwrap();
    assert_eq!(params_only.initial_state, None);

    let error = schema
        .split_level_map(&BTreeMap::from([(
            "init_theta".to_string(),
            InfoValue::F64(0.25),
        )]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("in full or not at all"), "{error}");
}

/// The success flag is off by default, so no default recording moves, and on request it appears
/// only on the step that terminates.
#[test]
fn the_success_signal_is_opt_in_and_marks_only_the_terminating_step() {
    let run = |report: bool| -> (usize, usize) {
        let mut params = *MountainCarEnv::new(MountainCarConfig::default())
            .unwrap()
            .params();
        // A goal every reachable state satisfies terminates on the first step.
        params.goal_position = -1.2;
        params.goal_velocity = -0.07;
        let mut env = MountainCarEnv::new(
            MountainCarConfig::default()
                .with_seed(2)
                .with_params(params)
                .with_report_success(report),
        )
        .unwrap();
        env.reset_with(ResetOptions::new().with_seed(2)).unwrap();

        let mut terminating = 0;
        let mut flagged = 0;
        for _ in 0..3 {
            let step = env.step(MountainCarEnv::action(0).unwrap()).unwrap();
            if step.terminated {
                terminating += 1;
            }
            if step.info.get("is_success") == Some(&InfoValue::Bool(true)) {
                flagged += 1;
            }
            if step.terminated {
                env.reset_with(ResetOptions::new().with_seed(2)).unwrap();
            }
        }
        (terminating, flagged)
    };

    let (terminating, flagged) = run(false);
    assert!(terminating > 0);
    assert_eq!(flagged, 0, "the signal must be off unless asked for");

    let (terminating, flagged) = run(true);
    assert_eq!(
        flagged, terminating,
        "every terminating step, and only those, carries the flag"
    );
}

/// The continuous sibling reports the same way, so a consumer needs one rule for both.
#[test]
fn the_continuous_mountain_car_reports_success_the_same_way() {
    let mut params = *MountainCarContinuousEnv::new(MountainCarContinuousConfig::default())
        .unwrap()
        .params();
    params.goal_position = -1.2;
    params.goal_velocity = -0.07;
    let mut env = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default()
            .with_seed(2)
            .with_params(params)
            .with_report_success(true),
    )
    .unwrap();
    env.reset_with(ResetOptions::new().with_seed(2)).unwrap();
    let step = env
        .step(MountainCarContinuousEnv::action(0.0).unwrap())
        .unwrap();
    assert!(step.terminated);
    assert_eq!(
        step.info.get("is_success"),
        Some(&InfoValue::Bool(true)),
        "the terminating step must carry the flag"
    );
}

#[test]
fn invalid_distributions_return_errors_without_advancing_rng() {
    use rand::RngExt;
    let distributions = vec![
        ParamDistribution::Uniform {
            low: f64::NAN,
            high: 1.0,
        },
        ParamDistribution::Uniform {
            low: 0.0,
            high: f64::INFINITY,
        },
        ParamDistribution::Uniform {
            low: 1.0,
            high: 1.0,
        },
        ParamDistribution::Uniform {
            low: 2.0,
            high: 1.0,
        },
        ParamDistribution::Uniform {
            low: -f64::MAX,
            high: f64::MAX,
        },
        ParamDistribution::LogUniform {
            low: 0.0,
            high: 1.0,
        },
        ParamDistribution::LogUniform {
            low: 1.0,
            high: f64::INFINITY,
        },
        ParamDistribution::Fixed(f64::NAN),
        ParamDistribution::Choice(vec![]),
        ParamDistribution::Choice(vec![f64::INFINITY]),
    ];
    for distribution in distributions {
        let mut rng = StdRng::seed_from_u64(8);
        let mut expected = StdRng::seed_from_u64(8);
        let sampler = ParamSampler::<PendulumParams>::new()
            .with("gravity", distribution)
            .unwrap();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sampler.sample(&PendulumParams::defaults(), &mut rng)
        }));
        assert!(result.is_ok(), "invalid distribution must not panic");
        assert!(result.unwrap().is_err());
        assert_eq!(rng.random::<u64>(), expected.random::<u64>());
    }
}

#[test]
fn invalid_custom_sample_is_rejected() {
    use std::sync::Arc;
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let sampler = ParamSampler::<PendulumParams>::new()
            .with(
                "gravity",
                ParamDistribution::Custom(Arc::new(move |_| value)),
            )
            .unwrap();
        assert!(sampler
            .sample(&PendulumParams::defaults(), &mut StdRng::seed_from_u64(3))
            .is_err());
    }
}

#[test]
fn later_invalid_distribution_is_admitted_before_any_draw() {
    use rand::RngExt;
    let sampler = ParamSampler::<PendulumParams>::new()
        .with(
            "gravity",
            ParamDistribution::Uniform {
                low: 5.0,
                high: 10.0,
            },
        )
        .unwrap()
        .with("mass", ParamDistribution::Choice(vec![]))
        .unwrap();
    let mut rng = StdRng::seed_from_u64(4);
    let mut expected = StdRng::seed_from_u64(4);
    assert!(sampler
        .sample(&PendulumParams::defaults(), &mut rng)
        .is_err());
    assert_eq!(rng.random::<u64>(), expected.random::<u64>());
}
