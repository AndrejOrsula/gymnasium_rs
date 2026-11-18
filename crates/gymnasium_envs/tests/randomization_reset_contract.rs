//! Independent reset-contract regressions.
//!
//! These tests deliberately put a one-step `TimeLimit` around native Pendulum and CartPole
//! workers.  A reset that is never reached cannot prove autoreset timing, parameter publication,
//! or sampling scope.
#![cfg(feature = "ndarray")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gymnasium_core::{
    DomainRandomization, Env, EnvParams, GymnasiumResult, INITIAL_STATE_KEY, Info, InfoValue,
    PARAMS_KEY, ParamDistribution, ParamSampler, ParameterizedEnv, ResetOptions, SyncVectorEnv,
    TimeLimit, VectorAutoResetMode, VectorDomainRandomization, VectorEnv, VectorResetOptions,
    VectorStepReturn, WrappedEnv,
};
use gymnasium_envs::classic_control::cart_pole_params::CartPoleParams;
use gymnasium_envs::classic_control::pendulum_params::PendulumParams;
use gymnasium_envs::{CartPoleConfig, CartPoleEnv, PendulumConfig, PendulumEnv};
use ndarray::{Array, IxDyn};

type PendulumWorker = WrappedEnv<PendulumEnv>;
type PendulumVector = VectorDomainRandomization<PendulumWorker>;

fn limited_pendulum(seed: u64, params: PendulumParams) -> PendulumWorker {
    WrappedEnv::new(
        PendulumEnv::new(
            PendulumConfig::default()
                .with_seed(seed)
                .with_params(params),
        )
        .expect("environment construction succeeds"),
    )
    .with_wrapper(TimeLimit::new(1))
}

fn limited_cart_pole(seed: u64, params: CartPoleParams) -> WrappedEnv<CartPoleEnv> {
    WrappedEnv::new(
        CartPoleEnv::new(
            CartPoleConfig::default()
                .with_seed(seed)
                .with_params(params),
        )
        .expect("environment construction succeeds"),
    )
    .with_wrapper(TimeLimit::new(1))
}

fn pendulum_actions(count: usize) -> Array<f32, IxDyn> {
    gymnasium_core::batch_tensors(
        &(0..count)
            .map(|_| PendulumEnv::action(0.0).expect("valid action construction succeeds"))
            .collect::<Vec<_>>(),
    )
    .expect("action batch construction succeeds")
}

fn cart_pole_actions(count: usize) -> Array<usize, IxDyn> {
    gymnasium_core::batch_tensors(
        &(0..count)
            .map(|_| CartPoleEnv::action(0).expect("valid action construction succeeds"))
            .collect::<Vec<_>>(),
    )
    .expect("action batch construction succeeds")
}

fn sequence_sampler(counter: &Arc<AtomicUsize>) -> ParamSampler<PendulumParams> {
    let counter = Arc::clone(counter);
    ParamSampler::new()
        .with(
            "gravity",
            ParamDistribution::Custom(Arc::new(move |_| {
                counter.fetch_add(1, Ordering::SeqCst) as f64 + 1.0
            })),
        )
        .expect("sampler configuration succeeds")
}

fn uniform_gravity_sampler() -> ParamSampler<PendulumParams> {
    ParamSampler::new()
        .with(
            "gravity",
            ParamDistribution::Uniform {
                low: 1.0,
                high: 20.0,
            },
        )
        .expect("sampler configuration succeeds")
}

fn limited_pendulum_vector(
    mode: VectorAutoResetMode,
    sampler: ParamSampler<PendulumParams>,
) -> PendulumVector {
    let envs = SyncVectorEnv::from_envs(
        (0..2)
            .map(|index| limited_pendulum(index as u64, PendulumParams::default()))
            .collect::<Vec<_>>(),
        mode,
    )
    .expect("vector environment construction succeeds");
    VectorDomainRandomization::new(envs, sampler).expect("environment construction succeeds")
}

fn reset_params(map: BTreeMap<String, InfoValue>) -> ResetOptions {
    ResetOptions::new().with_info(BTreeMap::from([(
        PARAMS_KEY.to_string(),
        InfoValue::Map(map),
    )]))
}

fn params_map(info: &Info) -> &BTreeMap<String, InfoValue> {
    match info.get(PARAMS_KEY) {
        Some(InfoValue::Map(params)) => params,
        other => panic!("reset info missing parameter map: {other:?}"),
    }
}

fn assert_params_info(info: &Info, params: &PendulumParams) {
    assert_eq!(params_map(info), &params.to_non_default_map());
}

fn assert_pendulum_step_parity(
    bare: &VectorStepReturn<SyncVectorEnv<PendulumWorker>>,
    randomized: &VectorStepReturn<PendulumVector>,
) {
    assert_eq!(
        bare.observations.as_slice(),
        randomized.observations.as_slice()
    );
    assert_eq!(bare.rewards, randomized.rewards);
    assert_eq!(bare.terminations, randomized.terminations);
    assert_eq!(bare.truncations, randomized.truncations);
    assert_eq!(bare.infos, randomized.infos);
    assert_eq!(bare.auto_reset_mask, randomized.auto_reset_mask);
    assert_eq!(
        bare.final_observation_mask,
        randomized.final_observation_mask
    );
    assert_eq!(bare.final_infos, randomized.final_infos);
    assert_eq!(
        bare.final_observations
            .as_ref()
            .map(|observations| observations.as_slice().expect("observation is contiguous")),
        randomized
            .final_observations
            .as_ref()
            .map(|observations| observations.as_slice().expect("observation is contiguous")),
    );
}

#[test]
fn terminal_pendulum_lanes_pin_all_autoreset_timings() {
    for mode in [
        VectorAutoResetMode::SameStep,
        VectorAutoResetMode::NextStep,
        VectorAutoResetMode::Disabled,
    ] {
        let counter = Arc::new(AtomicUsize::new(0));
        let mut env = limited_pendulum_vector(mode, sequence_sampler(&counter));
        env.reset(VectorResetOptions::new())
            .expect("initial vector reset");
        assert_eq!(
            (0..2)
                .map(|lane| env
                    .worker_params(lane)
                    .expect("worker parameters are available")
                    .gravity)
                .collect::<Vec<_>>(),
            vec![1.0, 2.0],
            "mode {mode:?} initial selected lanes"
        );

        let terminal = env
            .step(pendulum_actions(2))
            .expect("one-step limit must truncate");
        assert_eq!(terminal.truncations, vec![true, true], "mode {mode:?}");
        assert_eq!(terminal.final_observation_mask, vec![true, true]);

        match mode {
            VectorAutoResetMode::SameStep => {
                assert_eq!(terminal.auto_reset_mask, vec![true, true]);
                assert_eq!(
                    (0..2)
                        .map(|lane| env
                            .worker_params(lane)
                            .expect("worker parameters are available")
                            .gravity)
                        .collect::<Vec<_>>(),
                    vec![3.0, 4.0],
                );
                let info0 = terminal
                    .infos
                    .worker_info(0)
                    .expect("worker info is available");
                assert_params_info(
                    &info0,
                    env.worker_params(0)
                        .expect("worker parameters are available"),
                );
            }
            VectorAutoResetMode::NextStep => {
                assert_eq!(terminal.auto_reset_mask, vec![false, false]);
                assert_eq!(
                    (0..2)
                        .map(|lane| env
                            .worker_params(lane)
                            .expect("worker parameters are available")
                            .gravity)
                        .collect::<Vec<_>>(),
                    vec![1.0, 2.0],
                );

                let reset = env
                    .step(pendulum_actions(2))
                    .expect("next-step boundary reset");
                assert_eq!(reset.auto_reset_mask, vec![true, true]);
                assert_eq!(reset.truncations, vec![false, false]);
                assert_eq!(
                    (0..2)
                        .map(|lane| env
                            .worker_params(lane)
                            .expect("worker parameters are available")
                            .gravity)
                        .collect::<Vec<_>>(),
                    vec![3.0, 4.0],
                );
                let info0 = reset
                    .infos
                    .worker_info(0)
                    .expect("worker info is available");
                assert_params_info(
                    &info0,
                    env.worker_params(0)
                        .expect("worker parameters are available"),
                );
            }
            VectorAutoResetMode::Disabled => {
                assert_eq!(terminal.auto_reset_mask, vec![false, false]);
                assert!(env.step(pendulum_actions(2)).is_err());
                assert_eq!(
                    (0..2)
                        .map(|lane| env
                            .worker_params(lane)
                            .expect("worker parameters are available")
                            .gravity)
                        .collect::<Vec<_>>(),
                    vec![1.0, 2.0],
                );
                let reset = env
                    .reset(VectorResetOptions::new().with_reset_mask([true, false]))
                    .expect("selected disabled lane reset");
                assert_eq!(reset.reset_mask, vec![true, false]);
                assert_eq!(
                    (0..2)
                        .map(|lane| env
                            .worker_params(lane)
                            .expect("worker parameters are available")
                            .gravity)
                        .collect::<Vec<_>>(),
                    vec![3.0, 2.0],
                );
            }
        }
    }
}

#[test]
fn terminal_cart_pole_lanes_publish_the_reset_level() {
    let params = CartPoleParams::default();
    let envs = SyncVectorEnv::from_envs(
        vec![limited_cart_pole(17, params), limited_cart_pole(18, params)],
        VectorAutoResetMode::SameStep,
    )
    .expect("vector environment construction succeeds");
    let sampler = ParamSampler::<CartPoleParams>::new()
        .with("gravity", ParamDistribution::Fixed(11.0))
        .expect("sampler configuration succeeds");
    let mut env =
        VectorDomainRandomization::new(envs, sampler).expect("environment construction succeeds");

    let reset = env
        .reset(VectorResetOptions::new())
        .expect("environment reset succeeds");
    for lane in 0..2 {
        let info = reset
            .infos
            .worker_info(lane)
            .expect("worker info is available");
        assert_eq!(
            params_map(&info).get("gravity"),
            Some(&InfoValue::F64(11.0)),
        );
        assert_eq!(
            env.worker_params(lane)
                .expect("worker parameters are available")
                .gravity,
            11.0
        );
    }

    let step = env
        .step(cart_pole_actions(2))
        .expect("CartPole TimeLimit(1) must truncate both lanes");
    assert_eq!(step.truncations, vec![true, true]);
    assert_eq!(step.auto_reset_mask, vec![true, true]);
    for lane in 0..2 {
        let info = step
            .infos
            .worker_info(lane)
            .expect("worker info is available");
        assert_eq!(
            params_map(&info).get("gravity"),
            Some(&InfoValue::F64(11.0)),
        );
    }
}

#[test]
fn reset_masks_are_transactional_and_all_false_draws_nothing() {
    let counter = Arc::new(AtomicUsize::new(0));
    let mut env =
        limited_pendulum_vector(VectorAutoResetMode::Disabled, sequence_sampler(&counter));
    env.reset(VectorResetOptions::new())
        .expect("environment reset succeeds");
    let before_params = (0..2)
        .map(|lane| {
            *env.worker_params(lane)
                .expect("worker parameters are available")
        })
        .collect::<Vec<_>>();
    let before_draws = counter.load(Ordering::SeqCst);

    assert!(
        env.reset(VectorResetOptions::new().with_reset_mask([true]))
            .is_err()
    );
    assert!(
        env.reset(
            VectorResetOptions::new()
                .with_reset_mask([true, false])
                .with_worker_seeds([None, Some(99)]),
        )
        .is_err()
    );
    assert_eq!(counter.load(Ordering::SeqCst), before_draws);
    assert_eq!(
        (0..2)
            .map(|lane| *env
                .worker_params(lane)
                .expect("worker parameters are available"))
            .collect::<Vec<_>>(),
        before_params,
    );

    let reset = env
        .reset(VectorResetOptions::new().with_reset_mask([false, false]))
        .expect("an all-false mask is a valid no-op reset");
    assert_eq!(reset.reset_mask, vec![false, false]);
    assert_eq!(counter.load(Ordering::SeqCst), before_draws);
    assert_eq!(
        (0..2)
            .map(|lane| *env
                .worker_params(lane)
                .expect("worker parameters are available"))
            .collect::<Vec<_>>(),
        before_params,
    );
}

#[test]
fn selected_seed_wins_and_a_seed_on_an_excluded_lane_is_rejected_unchanged() {
    let sampler = uniform_gravity_sampler();
    let mut first = limited_pendulum_vector(VectorAutoResetMode::Disabled, sampler.clone());
    let mut second = limited_pendulum_vector(VectorAutoResetMode::Disabled, sampler);
    let initial = VectorResetOptions::new().with_worker_seeds([Some(3), Some(4)]);
    first
        .reset(initial.clone())
        .expect("environment reset succeeds");
    second.reset(initial).expect("environment reset succeeds");

    let before = (0..2)
        .map(|lane| {
            *first
                .worker_params(lane)
                .expect("worker parameters are available")
        })
        .collect::<Vec<_>>();
    assert!(
        first
            .reset(
                VectorResetOptions::new()
                    .with_reset_mask([true, false])
                    .with_worker_seeds([None, Some(99)]),
            )
            .is_err()
    );
    assert_eq!(
        (0..2)
            .map(|lane| *first
                .worker_params(lane)
                .expect("worker parameters are available"))
            .collect::<Vec<_>>(),
        before,
    );

    let first_seed = VectorResetOptions::new()
        .with_reset_mask([true, true])
        .with_worker_seeds([Some(31), Some(99)]);
    let second_seed = VectorResetOptions::new()
        .with_reset_mask([true, true])
        .with_worker_seeds([Some(31), Some(7)]);
    first.reset(first_seed).expect("environment reset succeeds");
    second
        .reset(second_seed)
        .expect("environment reset succeeds");
    assert_eq!(
        (0..2)
            .map(|lane| first
                .worker_params(lane)
                .expect("worker parameters are available")
                .gravity)
            .collect::<Vec<_>>(),
        (0..2)
            .map(|lane| second
                .worker_params(lane)
                .expect("worker parameters are available")
                .gravity)
            .collect::<Vec<_>>(),
        "the lowest selected lane's seed controls the shared sampler stream",
    );

    first
        .reset(VectorResetOptions::new().with_reset_mask([false, true]))
        .expect("environment reset succeeds");
    second
        .reset(VectorResetOptions::new().with_reset_mask([false, true]))
        .expect("environment reset succeeds");
    assert_eq!(
        first
            .worker_params(1)
            .expect("worker parameters are available")
            .gravity,
        second
            .worker_params(1)
            .expect("worker parameters are available")
            .gravity,
        "a higher selected seed must not reseed the stream",
    );
}

#[test]
fn vector_sampling_starts_from_each_lanes_construction_base() {
    let first = PendulumParams {
        mass: 1.0,
        ..PendulumParams::default()
    };
    let second = PendulumParams {
        mass: 2.0,
        ..PendulumParams::default()
    };
    let envs = SyncVectorEnv::from_envs(
        vec![limited_pendulum(1, first), limited_pendulum(2, second)],
        VectorAutoResetMode::Disabled,
    )
    .expect("vector environment construction succeeds");
    let sampler = ParamSampler::<PendulumParams>::new()
        .with("gravity", ParamDistribution::Fixed(6.0))
        .expect("sampler configuration succeeds");
    let mut env =
        VectorDomainRandomization::new(envs, sampler).expect("environment construction succeeds");
    env.reset(VectorResetOptions::new())
        .expect("environment reset succeeds");
    assert_eq!(
        env.worker_params(0)
            .expect("worker parameters are available")
            .mass,
        1.0
    );
    assert_eq!(
        env.worker_params(1)
            .expect("worker parameters are available")
            .mass,
        2.0
    );
    assert_eq!(
        env.worker_params(0)
            .expect("worker parameters are available")
            .gravity,
        6.0
    );
    assert_eq!(
        env.worker_params(1)
            .expect("worker parameters are available")
            .gravity,
        6.0
    );
}

#[test]
fn explicit_partial_and_full_overlays_consume_overwritten_draws() {
    let partial_counter = Arc::new(AtomicUsize::new(0));
    let partial_sampler = sequence_sampler(&partial_counter)
        .with("mass", ParamDistribution::Fixed(2.0))
        .expect("sampler configuration succeeds");
    let mut partial = DomainRandomization::new(
        PendulumEnv::new(PendulumConfig::default()).expect("environment construction succeeds"),
        partial_sampler,
    );
    let partial_reset = partial
        .reset_with(reset_params(BTreeMap::from([(
            "gravity".to_string(),
            InfoValue::F64(9.0),
        )])))
        .expect("environment reset with options succeeds");
    assert_eq!(partial.params().gravity, 9.0);
    assert_eq!(partial.params().mass, 2.0);
    assert_eq!(partial_counter.load(Ordering::SeqCst), 1);
    assert_params_info(&partial_reset.info, partial.params());
    partial.reset().expect("environment reset succeeds");
    assert_eq!(partial_counter.load(Ordering::SeqCst), 2);
    assert_eq!(partial.params().gravity, 2.0);

    let full_counter = Arc::new(AtomicUsize::new(0));
    let full_sampler = ParamSampler::<PendulumParams>::new()
        .with(
            "gravity",
            ParamDistribution::Custom({
                let counter = Arc::clone(&full_counter);
                Arc::new(move |_| counter.fetch_add(1, Ordering::SeqCst) as f64 + 1.0)
            }),
        )
        .expect("sampler configuration succeeds")
        .with(
            "mass",
            ParamDistribution::Custom({
                let counter = Arc::clone(&full_counter);
                Arc::new(move |_| counter.fetch_add(1, Ordering::SeqCst) as f64 + 1.0)
            }),
        )
        .expect("sampler configuration succeeds");
    let mut full = DomainRandomization::new(
        PendulumEnv::new(PendulumConfig::default()).expect("environment construction succeeds"),
        full_sampler,
    );
    let target = BTreeMap::from([
        ("gravity".to_string(), InfoValue::F64(6.0)),
        ("mass".to_string(), InfoValue::F64(0.75)),
        ("length".to_string(), InfoValue::F64(1.25)),
        ("reset_theta_bound".to_string(), InfoValue::F64(1.5)),
        ("reset_thetadot_bound".to_string(), InfoValue::F64(0.5)),
    ]);
    let full_reset = full
        .reset_with(reset_params(target.clone()))
        .expect("environment reset with options succeeds");
    assert_eq!(full.params().to_non_default_map(), target);
    assert_eq!(full_counter.load(Ordering::SeqCst), 2);
    assert_params_info(&full_reset.info, full.params());
    full.reset().expect("environment reset succeeds");
    assert_eq!(full_counter.load(Ordering::SeqCst), 4);
    assert_eq!(full.params().gravity, 3.0);
    assert_eq!(full.params().mass, 4.0);
}

#[test]
fn invalid_scalar_reset_leaves_params_and_sampler_stream_unchanged() {
    let sampler = uniform_gravity_sampler();
    let mut subject = DomainRandomization::new(
        PendulumEnv::new(PendulumConfig::default()).expect("environment construction succeeds"),
        sampler.clone(),
    );
    let mut control = DomainRandomization::new(
        PendulumEnv::new(PendulumConfig::default()).expect("environment construction succeeds"),
        sampler,
    );
    let initial = ResetOptions::new().with_seed(77);
    subject
        .reset_with(initial.clone())
        .expect("environment reset with options succeeds");
    control
        .reset_with(initial)
        .expect("environment reset with options succeeds");
    let before = *subject.params();

    let invalid = ResetOptions::new()
        .with_seed(999)
        .with_info(BTreeMap::from([
            (
                PARAMS_KEY.to_string(),
                InfoValue::Map(BTreeMap::from([(
                    "gravity".to_string(),
                    InfoValue::F64(7.0),
                )])),
            ),
            (
                INITIAL_STATE_KEY.to_string(),
                InfoValue::List(vec![InfoValue::F64(0.0)]),
            ),
        ]));
    assert!(subject.reset_with(invalid).is_err());
    assert_eq!(*subject.params(), before);

    let subject_reset = subject.reset().expect("environment reset succeeds");
    let control_reset = control.reset().expect("environment reset succeeds");
    assert_eq!(subject.params(), control.params());
    assert_eq!(
        subject_reset.observation.as_slice(),
        control_reset.observation.as_slice(),
        "failed initial-state preflight must not consume either RNG",
    );
}

#[test]
fn invalid_vector_reset_leaves_params_and_sampler_stream_unchanged() {
    let sampler = uniform_gravity_sampler();
    let mut subject = limited_pendulum_vector(VectorAutoResetMode::Disabled, sampler.clone());
    let mut control = limited_pendulum_vector(VectorAutoResetMode::Disabled, sampler);
    let initial = VectorResetOptions::new().with_worker_seeds([Some(12), Some(13)]);
    subject
        .reset(initial.clone())
        .expect("environment reset succeeds");
    control.reset(initial).expect("environment reset succeeds");
    let before = (0..2)
        .map(|lane| {
            *subject
                .worker_params(lane)
                .expect("worker parameters are available")
        })
        .collect::<Vec<_>>();

    let invalid = ResetOptions::new().with_info(BTreeMap::from([
        (
            PARAMS_KEY.to_string(),
            InfoValue::Map(BTreeMap::from([(
                "gravity".to_string(),
                InfoValue::F64(7.0),
            )])),
        ),
        (
            INITIAL_STATE_KEY.to_string(),
            InfoValue::List(vec![InfoValue::F64(0.0)]),
        ),
    ]));
    assert!(
        subject
            .reset(
                VectorResetOptions::new()
                    .with_reset_mask([true, false])
                    .with_worker_options([invalid, ResetOptions::new()]),
            )
            .is_err()
    );
    assert_eq!(
        (0..2)
            .map(|lane| *subject
                .worker_params(lane)
                .expect("worker parameters are available"))
            .collect::<Vec<_>>(),
        before,
    );

    let subject_reset = subject
        .reset(VectorResetOptions::new().with_reset_mask([true, false]))
        .expect("environment reset succeeds");
    let control_reset = control
        .reset(VectorResetOptions::new().with_reset_mask([true, false]))
        .expect("environment reset succeeds");
    assert_eq!(
        subject
            .worker_params(0)
            .expect("worker parameters are available")
            .gravity,
        control
            .worker_params(0)
            .expect("worker parameters are available")
            .gravity,
    );
    assert_eq!(
        subject_reset.observations.as_slice(),
        control_reset.observations.as_slice(),
        "failed vector preflight must not consume sampler or environment RNG",
    );
}

#[test]
fn empty_vector_sampler_preserves_terminal_baseline_trajectory() {
    let bare_envs = SyncVectorEnv::from_envs(
        vec![
            limited_pendulum(31, PendulumParams::default()),
            limited_pendulum(32, PendulumParams::default()),
        ],
        VectorAutoResetMode::NextStep,
    )
    .expect("vector environment construction succeeds");
    let randomized_envs = SyncVectorEnv::from_envs(
        vec![
            limited_pendulum(31, PendulumParams::default()),
            limited_pendulum(32, PendulumParams::default()),
        ],
        VectorAutoResetMode::NextStep,
    )
    .expect("vector environment construction succeeds");
    let mut bare = bare_envs;
    let mut randomized = VectorDomainRandomization::new(randomized_envs, ParamSampler::new())
        .expect("environment construction succeeds");
    let options = VectorResetOptions::new().with_worker_seeds([Some(101), Some(102)]);
    let bare_reset = bare
        .reset(options.clone())
        .expect("environment reset succeeds");
    let randomized_reset = randomized
        .reset(options)
        .expect("environment reset succeeds");
    assert_eq!(bare_reset.reset_mask, randomized_reset.reset_mask);
    assert_eq!(
        bare_reset.observations.as_slice(),
        randomized_reset.observations.as_slice(),
    );
    assert_eq!(bare_reset.infos, randomized_reset.infos);

    let first_bare = bare
        .step(pendulum_actions(2))
        .expect("environment step succeeds");
    let first_randomized = randomized
        .step(pendulum_actions(2))
        .expect("environment step succeeds");
    assert_pendulum_step_parity(&first_bare, &first_randomized);
    let second_bare = bare
        .step(pendulum_actions(2))
        .expect("environment step succeeds");
    let second_randomized = randomized
        .step(pendulum_actions(2))
        .expect("environment step succeeds");
    assert_pendulum_step_parity(&second_bare, &second_randomized);
}

/// A vector randomizer installs each worker's level before that worker's reset, so a full reset
/// must recover a vector whose worker failed: the parameter write that stages the recovering
/// reset is accepted while the worker's provider state is unknown.
#[test]
fn vector_randomization_recovers_a_failed_worker_with_a_full_reset() {
    use std::sync::atomic::AtomicBool;

    use gymnasium_core::space::SpaceSampleUniform;
    use gymnasium_core::{GymnasiumError, Wrapper};
    use gymnasium_envs::{PointMassConfig, PointMassEnv};

    struct FailOnce(Arc<AtomicBool>);

    impl Wrapper<PointMassEnv> for FailOnce {
        fn post_step(&mut self, _env: &PointMassEnv) -> GymnasiumResult<()> {
            if self.0.swap(false, Ordering::SeqCst) {
                return Err(GymnasiumError::ValueError("injected".into()));
            }
            Ok(())
        }
    }

    let armed = Arc::new(AtomicBool::new(false));
    let worker = |flag: Arc<AtomicBool>| {
        WrappedEnv::new(
            PointMassEnv::new(PointMassConfig::default())
                .expect("environment construction succeeds"),
        )
        .with_wrapper(FailOnce(flag))
    };
    let envs = SyncVectorEnv::from_envs(
        vec![
            worker(armed.clone()),
            worker(Arc::new(AtomicBool::new(false))),
        ],
        VectorAutoResetMode::Disabled,
    )
    .expect("vector environment construction succeeds");
    let sampler = ParamSampler::new()
        .with(
            "drag",
            ParamDistribution::Uniform {
                low: 0.05,
                high: 0.25,
            },
        )
        .expect("sampler configuration succeeds");
    let mut vector =
        VectorDomainRandomization::new(envs, sampler).expect("environment construction succeeds");
    vector
        .reset(VectorResetOptions::default())
        .expect("environment reset succeeds");
    armed.store(true, Ordering::SeqCst);
    let actions = vector
        .batched_action_space()
        .sample_seeded(1)
        .expect("seeded action sampling succeeds");
    assert!(
        vector.step(actions).is_err(),
        "the injected failure poisons"
    );
    vector
        .reset(VectorResetOptions::default())
        .expect("a full reset recovers the failed worker");
    let actions = vector
        .batched_action_space()
        .sample_seeded(2)
        .expect("seeded action sampling succeeds");
    vector.step(actions).expect("the recovered vector steps");
}
