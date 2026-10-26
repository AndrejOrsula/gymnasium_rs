use gymnasium_core::metrics::{
    EPISODE_METRICS_KEY, EpisodeMetric, EpisodeMetrics, MetricReduction, MetricSource,
    MissingMetric, VectorEpisodeMetrics,
};
use gymnasium_core::{
    Env, Info, InfoValue, SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorInfo,
    VectorResetOptions, VectorStepInfoSource, VectorStepReturn,
};
use ndarray::{Array, IxDyn};

use crate::CounterEnv;

fn catalog() -> Vec<EpisodeMetric> {
    vec![
        EpisodeMetric::new("return", MetricSource::Reward, MetricReduction::Sum).unwrap(),
        EpisodeMetric::new(
            "state_mean",
            MetricSource::Info {
                path: vec!["state".to_owned()],
                missing: MissingMetric::Error,
            },
            MetricReduction::Mean,
        )
        .unwrap(),
    ]
}

fn value(info: &Info, name: &str) -> (u64, Option<f64>) {
    let Some(InfoValue::Map(payload)) = info.get(EPISODE_METRICS_KEY) else {
        panic!("missing episode metrics")
    };
    let Some(InfoValue::Map(metrics)) = payload.get("metrics") else {
        panic!("missing named metrics")
    };
    let Some(InfoValue::Map(metric)) = metrics.get(name) else {
        panic!("missing {name}")
    };
    let Some(InfoValue::U64(count)) = metric.get("count") else {
        panic!("missing count")
    };
    let number = match metric.get("value") {
        Some(InfoValue::F64(value)) => Some(*value),
        Some(InfoValue::Null) => None,
        _ => panic!("invalid value"),
    };
    (*count, number)
}

#[test]
fn episode_metrics_scalar_observes_real_returns_and_requires_explicit_reset() {
    let mut env = CounterEnv::with(0, 2).unwrap();
    let mut metrics = EpisodeMetrics::new(catalog()).unwrap();
    env.reset().unwrap();
    for _ in 0..2 {
        let mut step = env.step(crate::scalar_action(0)).unwrap();
        metrics.record_step(&mut step).unwrap();
        if step.terminated {
            assert_eq!(value(&step.info, "return"), (2, Some(3.0)));
            assert_eq!(value(&step.info, "state_mean"), (2, Some(1.5)));
        }
    }
    env.reset().unwrap();
    let mut step = env.step(crate::scalar_action(0)).unwrap();
    assert!(metrics.record_step(&mut step).is_err());
    metrics.reset();
    metrics.record_step(&mut step).unwrap();
    assert_eq!(metrics.summary().length(), 1);
}

#[test]
fn episode_metrics_follow_all_autoreset_modes_and_final_info_sources() {
    for mode in [
        VectorAutoResetMode::Disabled,
        VectorAutoResetMode::NextStep,
        VectorAutoResetMode::SameStep,
    ] {
        let mut env = crate::split_env(2, 10, mode);
        let mut metrics = VectorEpisodeMetrics::new(2, catalog()).unwrap();
        let reset = env.reset(VectorResetOptions::new()).unwrap();
        metrics.record_reset(&env, &reset).unwrap();
        assert_eq!(metrics.num_envs(), 2);
        for index in 1..=2 {
            let mut step = env.step(crate::actions(&[0, 0])).unwrap();
            metrics.record_step(&env, &mut step).unwrap();
            if index == 2 {
                let final_info = match mode {
                    VectorAutoResetMode::SameStep => step.final_infos.worker_info(0).unwrap(),
                    _ => step.infos.worker_info(0).unwrap(),
                };
                assert_eq!(value(&final_info, "return"), (2, Some(3.0)));
                assert_eq!(value(&final_info, "state_mean"), (2, Some(1.5)));
                assert!(
                    !step
                        .infos
                        .worker_info(1)
                        .unwrap()
                        .contains_key(EPISODE_METRICS_KEY)
                );
                if mode == VectorAutoResetMode::SameStep {
                    assert!(
                        !step
                            .infos
                            .worker_info(0)
                            .unwrap()
                            .contains_key(EPISODE_METRICS_KEY)
                    );
                }
            }
        }
        if mode == VectorAutoResetMode::Disabled {
            let reset = env
                .reset(VectorResetOptions::new().with_reset_mask(vec![true, false]))
                .unwrap();
            metrics.record_reset(&env, &reset).unwrap();
        }
        let mut step = env.step(crate::actions(&[0, 0])).unwrap();
        if mode == VectorAutoResetMode::NextStep {
            // Placeholders are not metric samples, even when they carry invalid sample values.
            step.rewards[0] = f32::NAN;
            step.infos
                .insert_worker_info(
                    0,
                    Info::from_iter([(
                        "state".to_owned(),
                        InfoValue::String("reset metadata".to_owned()),
                    )]),
                )
                .unwrap();
        }
        metrics.record_step(&env, &mut step).unwrap();
        assert_eq!(
            metrics.summary(0).unwrap().length(),
            u64::from(mode != VectorAutoResetMode::NextStep)
        );
        assert_eq!(metrics.summary(1).unwrap().length(), 3);
        assert_eq!(metrics.summary(1).unwrap().values()[0].value(), Some(6.0));
    }
}

#[test]
fn episode_metrics_partial_reset_abandons_only_selected_partial_episodes() {
    let mut env = crate::split_env(10, 10, VectorAutoResetMode::Disabled);
    let mut metrics = VectorEpisodeMetrics::new(2, catalog()).unwrap();
    let reset = env.reset(VectorResetOptions::new()).unwrap();
    metrics.record_reset(&env, &reset).unwrap();
    for _ in 0..2 {
        let mut step = env_step(&mut env);
        metrics.record_step(&env, &mut step).unwrap();
    }
    let reset = env
        .reset(VectorResetOptions::new().with_reset_mask(vec![true, false]))
        .unwrap();
    metrics.record_reset(&env, &reset).unwrap();
    assert_eq!(metrics.summary(0).unwrap().length(), 0);
    assert_eq!(metrics.summary(1).unwrap().length(), 2);
    assert_eq!(metrics.summary(1).unwrap().values()[0].value(), Some(3.0));
    assert!(metrics.summary(2).is_err());
}

fn env_step(env: &mut SyncVectorEnv<CounterEnv>) -> VectorStepReturn<SyncVectorEnv<CounterEnv>> {
    env.step(crate::actions(&[0, 0])).unwrap()
}

#[test]
fn episode_metrics_late_lane_failure_leaves_all_state_and_info_unchanged() {
    let mut env = crate::split_env(2, 2, VectorAutoResetMode::SameStep);
    let definitions = vec![
        EpisodeMetric::new(
            "sum",
            MetricSource::Info {
                path: vec!["sample".to_owned()],
                missing: MissingMetric::Error,
            },
            MetricReduction::Sum,
        )
        .unwrap(),
    ];
    let mut metrics = VectorEpisodeMetrics::new(2, definitions).unwrap();
    let reset = env.reset(VectorResetOptions::new()).unwrap();
    metrics.record_reset(&env, &reset).unwrap();
    for index in 1..=2 {
        let mut step = env_step(&mut env);
        let source = if index == 1 {
            &mut step.infos
        } else {
            &mut step.final_infos
        };
        source
            .insert_column(
                "sample",
                vec![Some(InfoValue::F64(1.0)), Some(InfoValue::F64(f64::MAX))],
            )
            .unwrap();
        if index == 1 {
            metrics.record_step(&env, &mut step).unwrap();
        } else {
            let before = metrics.clone();
            let infos = step.infos.clone();
            let finals = step.final_infos.clone();
            assert!(metrics.record_step(&env, &mut step).is_err());
            assert_eq!(metrics, before);
            assert_eq!(step.infos, infos);
            assert_eq!(step.final_infos, finals);
            step.final_infos
                .insert_column(
                    "sample",
                    vec![Some(InfoValue::F64(1.0)), Some(InfoValue::F64(-f64::MAX))],
                )
                .unwrap();
            metrics.record_step(&env, &mut step).unwrap();
            assert_eq!(
                value(&step.final_infos.worker_info(0).unwrap(), "sum"),
                (2, Some(2.0))
            );
            assert_eq!(
                value(&step.final_infos.worker_info(1).unwrap(), "sum"),
                (2, Some(0.0))
            );
        }
    }
}

#[test]
fn episode_metrics_late_final_info_collision_preserves_both_columns() {
    let mut env = crate::split_env(1, 1, VectorAutoResetMode::SameStep);
    let mut metrics = VectorEpisodeMetrics::new(2, catalog()).unwrap();
    env.reset(VectorResetOptions::new()).unwrap();
    let mut step = env_step(&mut env);
    step.final_infos
        .insert_worker_info(
            1,
            Info::from_iter([(
                EPISODE_METRICS_KEY.to_owned(),
                InfoValue::String("foreign".to_owned()),
            )]),
        )
        .unwrap();
    let before = metrics.clone();
    let infos = step.infos.clone();
    let finals = step.final_infos.clone();
    assert!(metrics.record_step(&env, &mut step).is_err());
    assert_eq!(metrics, before);
    assert_eq!(step.infos, infos);
    assert_eq!(step.final_infos, finals);
}

#[test]
fn episode_metrics_reject_malformed_masks_info_width_and_mode_before_commit() {
    let mut env = crate::split_env(10, 10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let mut metrics = VectorEpisodeMetrics::new(2, catalog()).unwrap();
    for invalid in 0..3 {
        let mut step = env_step(&mut env);
        match invalid {
            0 => {
                step.truncations.pop();
            }
            1 => {
                step.final_infos = VectorInfo::new(1);
            }
            _ => {
                step.auto_reset_mask[1] = true;
            }
        }
        let before = metrics.clone();
        let infos = step.infos.clone();
        let finals = step.final_infos.clone();
        assert!(metrics.record_step(&env, &mut step).is_err());
        assert_eq!(metrics, before);
        assert_eq!(step.infos, infos);
        assert_eq!(step.final_infos, finals);
    }
    let mut reset = env.reset(VectorResetOptions::new()).unwrap();
    reset.reset_mask.pop();
    let before = metrics.clone();
    assert!(metrics.record_reset(&env, &reset).is_err());
    assert_eq!(metrics, before);
    let mut wrong_width = VectorEpisodeMetrics::new(1, catalog()).unwrap();
    let mut step = env_step(&mut env);
    assert!(wrong_width.record_step(&env, &mut step).is_err());
}

#[test]
fn episode_metrics_leave_observation_validation_with_the_provider_adapter() {
    let mut env = crate::split_env(1, 1, VectorAutoResetMode::SameStep);
    env.reset(VectorResetOptions::new()).unwrap();
    let mut step = env_step(&mut env);
    step.observations = Array::zeros(IxDyn(&[0]));
    let mut metrics = VectorEpisodeMetrics::new(2, catalog()).unwrap();
    metrics.record_step(&env, &mut step).unwrap();
    assert!(step.observations.is_empty());
    assert_eq!(
        value(&step.final_infos.worker_info(0).unwrap(), "return"),
        (1, Some(1.0))
    );
    assert_eq!(
        step.worker_step(0).unwrap().transition_info_source(),
        Some(VectorStepInfoSource::FinalInfos)
    );
}
