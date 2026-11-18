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
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use gymnasium_core::space::BoxBounds;
use gymnasium_core::{
    DomainRandomization, Env, EnvParams, EnvironmentOperation, GymnasiumError, GymnasiumResult,
    InfoValue, MutationDisposition, PARAMS_KEY, ParamDistribution, ParamSampler, ParameterizedEnv,
    RenderOutput, ResetOptions, ResetReturn, SamplerRng, StepReturn, SyncVectorEnv, TimeLimit,
    VectorAutoResetMode, VectorDomainRandomization, VectorEnv, VectorResetOptions, WrappedEnv,
    Wrapper,
};
use gymnasium_envs::classic_control::mountain_car_continuous_params::MountainCarContinuousParams;
use gymnasium_envs::classic_control::pendulum_params::PendulumParams;
use gymnasium_envs::{
    AcrobotEnv, CartPoleEnv, MountainCarConfig, MountainCarContinuousConfig,
    MountainCarContinuousEnv, MountainCarEnv, PendulumConfig, PendulumEnv, PointMassEnv,
};
use ndarray::{Array, IxDyn};
use rand::SeedableRng;

fn pendulum() -> PendulumEnv {
    PendulumEnv::new(PendulumConfig::default().with_seed(9)).unwrap()
}

#[test]
fn log_uniform_rejects_rounded_endpoint_without_consuming_rng() {
    let low = 1.0_f64;
    let high = low.next_up();
    let sampler = ParamSampler::<PendulumParams>::new()
        .with("mass", ParamDistribution::LogUniform { low, high })
        .unwrap();
    let mut accepted = 0;
    let mut rejected = 0;
    for seed in 0..100 {
        let mut rng = SamplerRng::seed_from_u64(seed);
        let before = rng.serialize_state();
        match sampler.sample(&PendulumParams::default(), &mut rng) {
            Ok(params) => {
                assert!((low..high).contains(&params.mass));
                accepted += 1;
            }
            Err(GymnasiumError::ValueError(_)) => {
                assert_eq!(rng.serialize_state(), before);
                assert!(
                    sampler
                        .sample(&PendulumParams::default(), &mut rng)
                        .is_err()
                );
                assert_eq!(rng.serialize_state(), before);
                rejected += 1;
            }
            Err(error) => panic!("unexpected sampler error: {error}"),
        }
    }
    assert!(
        accepted > 0 && rejected > 0,
        "both outcomes must occur; accepted {accepted}, rejected {rejected}"
    );
}

#[test]
fn randomization_can_pin_zero_reset_widths() {
    let sampler = ParamSampler::<PendulumParams>::new()
        .with("reset_theta_bound", ParamDistribution::Fixed(0.0))
        .unwrap()
        .with("reset_thetadot_bound", ParamDistribution::Fixed(0.0))
        .unwrap();
    let mut env = DomainRandomization::new(pendulum(), sampler);
    assert_eq!(
        env.reset().unwrap().observation.as_slice().unwrap(),
        &[1.0, 0.0, 0.0]
    );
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
        .unwrap()
}

fn limited_pendulum(seed: u64, params: PendulumParams) -> WrappedEnv<PendulumEnv> {
    limited_pendulum_with_limit(seed, params, 1)
}

fn limited_pendulum_with_limit(
    seed: u64,
    params: PendulumParams,
    max_steps: u64,
) -> WrappedEnv<PendulumEnv> {
    WrappedEnv::new(
        PendulumEnv::new(
            PendulumConfig::default()
                .with_seed(seed)
                .with_params(params),
        )
        .unwrap(),
    )
    .with_wrapper(TimeLimit::new(max_steps))
}

fn two_pendulum_actions() -> Array<f32, IxDyn> {
    gymnasium_core::batch_tensors(&[
        PendulumEnv::action(0.0).unwrap(),
        PendulumEnv::action(0.0).unwrap(),
    ])
    .unwrap()
}

struct FailingReset {
    fail: Arc<AtomicBool>,
}

impl Wrapper<PendulumEnv> for FailingReset {
    fn pre_reset(&mut self, _env: &PendulumEnv) -> GymnasiumResult<()> {
        if self.fail.load(Ordering::SeqCst) {
            return Err(GymnasiumError::ValueError(
                "injected randomization reset failure".to_string(),
            ));
        }
        Ok(())
    }
}

struct CountingPendulum {
    inner: PendulumEnv,
    setter_calls: Arc<AtomicUsize>,
    refuse_after_first: bool,
}

impl CountingPendulum {
    fn new(seed: u64, setter_calls: Arc<AtomicUsize>, refuse_after_first: bool) -> Self {
        Self {
            inner: PendulumEnv::new(PendulumConfig::default().with_seed(seed)).unwrap(),
            setter_calls,
            refuse_after_first,
        }
    }
}

impl Env for CountingPendulum {
    type DType = <PendulumEnv as Env>::DType;
    type TensorLike = <PendulumEnv as Env>::TensorLike;
    type ActionDType = <PendulumEnv as Env>::ActionDType;
    type ActionTensorLike = <PendulumEnv as Env>::ActionTensorLike;
    type Config = PendulumConfig;
    type ActionSpace = <PendulumEnv as Env>::ActionSpace;
    type ObservationSpace = <PendulumEnv as Env>::ObservationSpace;
    type RewardType = <PendulumEnv as Env>::RewardType;
    type InfoType = <PendulumEnv as Env>::InfoType;

    fn action_space(&self) -> &Self::ActionSpace {
        self.inner.action_space()
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        self.inner.observation_space()
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self {
            inner: PendulumEnv::new(cfg)?,
            setter_calls: Arc::new(AtomicUsize::new(0)),
            refuse_after_first: false,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let step = self.inner.step(action)?;
        Ok(StepReturn {
            observation: step.observation,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
            info: step.info,
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        let reset = self.inner.reset()?;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        self.inner.preflight_reset_with(options)
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        use gymnasium_core::ParamWritePolicy;

        if options.info().contains_key(PARAMS_KEY) {
            let request = options.native_scalar_reset()?;
            if let Some(map) = request.params {
                let mut params = *self.params();
                params.apply_map(map, ParamWritePolicy::DynamicOnly)?;
                self.set_params(params)?;
            }
        }
        let reset = self.inner.reset_with(options)?;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        self.inner.render()
    }

    fn render_fps(&self) -> Option<u32> {
        self.inner.render_fps()
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.inner.close()
    }
}

impl ParameterizedEnv for CountingPendulum {
    type Params = PendulumParams;

    fn params(&self) -> &Self::Params {
        self.inner.params()
    }

    fn validate_params(&self, params: &Self::Params) -> GymnasiumResult<()> {
        self.inner.validate_params(params)
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        self.inner.validate_reset_candidate(params, initial_state)
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        let calls = self.setter_calls.fetch_add(1, Ordering::SeqCst) + 1;
        if self.refuse_after_first && calls > 1 {
            return Err(GymnasiumError::ValueError(
                "setter called twice for one reset".to_string(),
            ));
        }
        self.inner.set_params(params)
    }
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
        let mut rng = SamplerRng::seed_from_u64(seed);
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
        .sample(
            &PendulumParams::defaults(),
            &mut rand::make_rng::<SamplerRng>(),
        )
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
            &mut rand::make_rng::<SamplerRng>(),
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
            .sample(
                &PendulumParams::defaults(),
                &mut rand::make_rng::<SamplerRng>(),
            )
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

#[test]
fn scalar_provider_reset_failure_marks_randomizer_unknown() {
    let fail = Arc::new(AtomicBool::new(false));
    let base = WrappedEnv::new(pendulum()).with_wrapper(FailingReset { fail: fail.clone() });
    let sampler = ParamSampler::<PendulumParams>::new()
        .with("gravity", ParamDistribution::Fixed(5.0))
        .unwrap();
    let mut env = DomainRandomization::new(base, sampler);
    env.reset().unwrap();

    fail.store(true, Ordering::SeqCst);
    let Err(error) = env.reset() else {
        panic!("provider reset failure must be reported")
    };
    assert!(matches!(
        error,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Reset,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        }
    ));
    assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
    assert!(matches!(
        env.step(PendulumEnv::action(0.0).unwrap()),
        Err(GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        })
    ));
}

#[test]
fn scalar_randomization_consumes_reserved_params_after_one_setter_call() {
    let setter_calls = Arc::new(AtomicUsize::new(0));
    let base = CountingPendulum::new(9, setter_calls.clone(), true);
    let sampler = ParamSampler::<PendulumParams>::new()
        .with("gravity", ParamDistribution::Fixed(5.0))
        .unwrap();
    let mut env = DomainRandomization::new(base, sampler);
    let options = ResetOptions::new().with_info(BTreeMap::from([(
        PARAMS_KEY.to_string(),
        InfoValue::Map(BTreeMap::from([(
            "gravity".to_string(),
            InfoValue::F64(7.25),
        )])),
    )]));

    env.reset_with(options)
        .expect("reserved params must be consumed after installation");
    assert_eq!(setter_calls.load(Ordering::SeqCst), 1);
    assert_eq!(env.params().gravity, 7.25);
}

#[test]
fn vector_randomization_consumes_reserved_params_after_one_setter_call_per_lane() {
    let first_calls = Arc::new(AtomicUsize::new(0));
    let second_calls = Arc::new(AtomicUsize::new(0));
    let envs = SyncVectorEnv::from_envs(
        vec![
            CountingPendulum::new(1, first_calls.clone(), true),
            CountingPendulum::new(2, second_calls.clone(), true),
        ],
        VectorAutoResetMode::Disabled,
    )
    .unwrap();
    let sampler = ParamSampler::<PendulumParams>::new()
        .with("gravity", ParamDistribution::Fixed(5.0))
        .unwrap();
    let mut env = VectorDomainRandomization::new(envs, sampler).unwrap();
    let worker_options = [7.25, 8.5].map(|gravity| {
        ResetOptions::new().with_info(BTreeMap::from([(
            PARAMS_KEY.to_string(),
            InfoValue::Map(BTreeMap::from([(
                "gravity".to_string(),
                InfoValue::F64(gravity),
            )])),
        )]))
    });

    env.reset(VectorResetOptions::new().with_worker_options(worker_options))
        .expect("reserved params must be consumed after per-lane installation");
    assert_eq!(first_calls.load(Ordering::SeqCst), 1);
    assert_eq!(second_calls.load(Ordering::SeqCst), 1);
    assert_eq!(env.worker_params(0).unwrap().gravity, 7.25);
    assert_eq!(env.worker_params(1).unwrap().gravity, 8.5);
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

fn limited_vector(
    mode: VectorAutoResetMode,
    counter: &Arc<AtomicUsize>,
) -> VectorDomainRandomization<WrappedEnv<PendulumEnv>> {
    let params = PendulumParams::default();
    let envs = SyncVectorEnv::from_envs(
        (0..2)
            .map(|index| limited_pendulum(index as u64, params))
            .collect::<Vec<_>>(),
        mode,
    )
    .unwrap();
    VectorDomainRandomization::new(envs, sequence_sampler(counter)).unwrap()
}

#[test]
fn vector_randomization_prepares_next_step_only_at_the_next_reset() {
    let counter = Arc::new(AtomicUsize::new(0));
    let mut env = limited_vector(VectorAutoResetMode::NextStep, &counter);
    env.reset(VectorResetOptions::new().with_worker_seeds([Some(1), Some(2)]))
        .unwrap();
    assert_eq!(
        (0..2)
            .map(|lane| env.worker_params(lane).unwrap().gravity)
            .collect::<Vec<_>>(),
        vec![1.0, 2.0]
    );

    let first = env.step(two_pendulum_actions()).unwrap();
    assert_eq!(first.truncations, vec![true, true]);
    assert_eq!(first.auto_reset_mask, vec![false, false]);
    assert_eq!(
        (0..2)
            .map(|lane| env.worker_params(lane).unwrap().gravity)
            .collect::<Vec<_>>(),
        vec![1.0, 2.0],
        "a completed lane keeps its level until the reset boundary"
    );

    let second = env.step(two_pendulum_actions()).unwrap();
    assert_eq!(second.auto_reset_mask, vec![true, true]);
    assert_eq!(
        (0..2)
            .map(|lane| env.worker_params(lane).unwrap().gravity)
            .collect::<Vec<_>>(),
        vec![3.0, 4.0]
    );
}

#[test]
fn vector_randomization_prepares_only_the_ended_lane_in_a_mixed_batch() {
    let counter = Arc::new(AtomicUsize::new(0));
    let params = PendulumParams::default();
    let envs = SyncVectorEnv::from_envs(
        vec![
            limited_pendulum_with_limit(1, params, 1),
            limited_pendulum_with_limit(2, params, 2),
        ],
        VectorAutoResetMode::NextStep,
    )
    .unwrap();
    let mut env = VectorDomainRandomization::new(envs, sequence_sampler(&counter)).unwrap();
    env.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(
        (0..2)
            .map(|lane| env.worker_params(lane).unwrap().gravity)
            .collect::<Vec<_>>(),
        vec![1.0, 2.0]
    );

    let first = env.step(two_pendulum_actions()).unwrap();
    assert_eq!(first.truncations, vec![true, false]);
    assert_eq!(first.auto_reset_mask, vec![false, false]);
    assert_eq!(env.worker_params(0).unwrap().gravity, 1.0);
    assert_eq!(env.worker_params(1).unwrap().gravity, 2.0);

    let second = env.step(two_pendulum_actions()).unwrap();
    assert_eq!(second.auto_reset_mask, vec![true, false]);
    assert_eq!(second.truncations, vec![false, true]);
    assert_eq!(env.worker_params(0).unwrap().gravity, 3.0);
    assert_eq!(env.worker_params(1).unwrap().gravity, 2.0);

    let third = env.step(two_pendulum_actions()).unwrap();
    assert_eq!(third.auto_reset_mask, vec![false, true]);
    assert_eq!(env.worker_params(0).unwrap().gravity, 3.0);
    assert_eq!(env.worker_params(1).unwrap().gravity, 4.0);
}

#[test]
fn vector_randomization_prepares_same_step_after_terminal_data_is_staged() {
    let counter = Arc::new(AtomicUsize::new(0));
    let mut env = limited_vector(VectorAutoResetMode::SameStep, &counter);
    env.reset(VectorResetOptions::new()).unwrap();

    let step = env.step(two_pendulum_actions()).unwrap();
    assert_eq!(step.truncations, vec![true, true]);
    assert_eq!(step.auto_reset_mask, vec![true, true]);
    assert_eq!(step.final_observation_mask, vec![true, true]);
    assert_eq!(
        (0..2)
            .map(|lane| env.worker_params(lane).unwrap().gravity)
            .collect::<Vec<_>>(),
        vec![3.0, 4.0],
        "same-step preparation follows each successful terminal step"
    );
}

#[test]
fn disabled_vector_randomization_waits_for_an_explicit_selected_reset() {
    let counter = Arc::new(AtomicUsize::new(0));
    let mut env = limited_vector(VectorAutoResetMode::Disabled, &counter);
    env.reset(VectorResetOptions::new()).unwrap();
    env.step(two_pendulum_actions()).unwrap();
    assert_eq!(
        (0..2)
            .map(|lane| env.worker_params(lane).unwrap().gravity)
            .collect::<Vec<_>>(),
        vec![1.0, 2.0]
    );

    let reset = env
        .reset(VectorResetOptions::new().with_reset_mask([true, false]))
        .unwrap();
    assert_eq!(reset.reset_mask, vec![true, false]);
    assert_eq!(
        (0..2)
            .map(|lane| env.worker_params(lane).unwrap().gravity)
            .collect::<Vec<_>>(),
        vec![3.0, 2.0],
        "an explicit mask retargets only its selected lane"
    );
}

#[test]
fn vector_randomization_keeps_each_lane_construction_base() {
    let first = PendulumParams {
        mass: 1.0,
        ..PendulumParams::default()
    };
    let second = PendulumParams {
        mass: 2.0,
        ..PendulumParams::default()
    };
    let envs = SyncVectorEnv::from_envs(
        vec![
            PendulumEnv::new(PendulumConfig::default().with_params(first)).unwrap(),
            PendulumEnv::new(PendulumConfig::default().with_params(second)).unwrap(),
        ],
        VectorAutoResetMode::NextStep,
    )
    .unwrap();
    let sampler = ParamSampler::<PendulumParams>::new()
        .with("gravity", ParamDistribution::Fixed(5.0))
        .unwrap();
    let mut env = VectorDomainRandomization::new(envs, sampler).unwrap();
    env.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(env.worker_params(0).unwrap().mass, 1.0);
    assert_eq!(env.worker_params(1).unwrap().mass, 2.0);
    assert_eq!(env.worker_params(0).unwrap().gravity, 5.0);
    assert_eq!(env.worker_params(1).unwrap().gravity, 5.0);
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
        let BoxBounds::Independent(bounds) = space.bounds() else {
            panic!("{name} level space should carry one bound per field");
        };
        for (field, &(low, high)) in schema.searchable_fields().zip(bounds) {
            for corner in [low, high] {
                field.check(f64::from(corner)).unwrap_or_else(|error| {
                    panic!("{name} level space corner {corner} is refused: {error}")
                });
            }
        }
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

#[test]
fn reset_input_builders_leave_rejected_values_and_rng_at_the_native_owner() {
    use gymnasium_envs::PointMassConfig;

    let parameter = |name: &str, value: InfoValue| {
        ResetOptions::new().with_params(BTreeMap::from([(name.to_owned(), value)]))
    };
    for invalid in [
        parameter("drag", InfoValue::String("invalid".to_owned())),
        parameter("drag", InfoValue::F64(f64::NAN)),
        parameter("dt", InfoValue::F64(0.1)),
        parameter("reset_radius_low", InfoValue::F64(2.9)),
        ResetOptions::new().with_initial_state([]),
        ResetOptions::new().with_initial_state([4.0, 0.0, 0.0, 0.0]),
        ResetOptions::new().with_initial_state([0.0, f64::INFINITY, 0.0, 0.0]),
    ] {
        let mut env = PointMassEnv::new(PointMassConfig::default().with_seed(17)).unwrap();
        let mut reference = PointMassEnv::new(PointMassConfig::default().with_seed(17)).unwrap();
        assert_eq!(
            env.reset().unwrap().observation,
            reference.reset().unwrap().observation
        );
        let state = env.state();
        let params = *env.params();
        let invalid = invalid.with_seed(999).with_tag("must-not-apply");
        // Structural preflight does not own candidate parameter/state validation. The native
        // reset must reject these before applying the requested seed, tag or parameters.
        assert!(env.reset_with(invalid).is_err());
        assert_eq!(env.state(), state);
        assert_eq!(*env.params(), params);
        assert_eq!(
            env.reset().unwrap().observation,
            reference.reset().unwrap().observation
        );
        env.close().unwrap();
        reference.close().unwrap();
    }
}

#[test]
fn split_level_reset_inputs_replay_scalar_and_selected_vector_lanes() {
    use gymnasium_envs::PointMassConfig;

    let request = |x: f64| {
        PointMassEnv::level_schema()
            .split_level_map(&BTreeMap::from([
                ("drag".to_owned(), InfoValue::F64(0.3)),
                ("init_x".to_owned(), InfoValue::F64(x)),
                ("init_y".to_owned(), InfoValue::F64(-0.5)),
                ("init_vx".to_owned(), InfoValue::F64(0.25)),
                ("init_vy".to_owned(), InfoValue::F64(0.0)),
            ]))
            .unwrap()
            .into_reset_options()
            .with_seed(71)
            .with_tag("fixed-level")
    };
    let mut scalar = PointMassEnv::new(PointMassConfig::default()).unwrap();
    let mut vector = SyncVectorEnv::from_envs(
        vec![
            PointMassEnv::new(PointMassConfig::default()).unwrap(),
            PointMassEnv::new(PointMassConfig::default()).unwrap(),
        ],
        VectorAutoResetMode::Disabled,
    )
    .unwrap();
    let scalar_reset = scalar.reset_with(request(1.0)).unwrap();
    let vector_reset = vector
        .reset(VectorResetOptions::new().with_worker_options(vec![request(1.0); 2]))
        .unwrap();
    for lane in 0..2 {
        assert_eq!(
            &vector_reset.observations.as_slice().unwrap()[lane * 4..(lane + 1) * 4],
            scalar_reset.observation.as_slice().unwrap()
        );
        assert_eq!(
            vector_reset.infos.worker_info(lane).unwrap(),
            scalar_reset.info
        );
    }
    for _ in 0..3 {
        let action = PointMassEnv::action(-0.25, 0.5).unwrap();
        let actions = gymnasium_core::batch_tensors(&[action.clone(), action.clone()]).unwrap();
        let scalar_step = scalar.step(action).unwrap();
        let vector_step = vector.step(actions).unwrap();
        for lane in 0..2 {
            assert_eq!(
                &vector_step.observations.as_slice().unwrap()[lane * 4..(lane + 1) * 4],
                scalar_step.observation.as_slice().unwrap()
            );
            assert_eq!(vector_step.rewards[lane], scalar_step.reward);
        }
    }
    let reset = vector
        .reset(
            VectorResetOptions::new()
                .with_reset_mask(vec![true, false])
                .with_worker_options(vec![request(-1.0), ResetOptions::new()]),
        )
        .unwrap();
    assert_eq!(reset.reset_mask, vec![true, false]);
    assert_eq!(
        &reset.observations.as_slice().unwrap()[..4],
        &[-1.0, -0.5, 0.25, 0.0]
    );
    assert_eq!(
        &reset.observations.as_slice().unwrap()[4..],
        scalar
            .state()
            .unwrap()
            .observation()
            .unwrap()
            .as_slice()
            .unwrap()
    );
    assert!(reset.infos.worker_info(1).unwrap().is_empty());
    scalar.close().unwrap();
    vector.close().unwrap();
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
        let mut rng = SamplerRng::seed_from_u64(8);
        let mut expected = SamplerRng::seed_from_u64(8);
        let sampler = ParamSampler::<PendulumParams>::new()
            .with("gravity", distribution)
            .unwrap();
        let result = sampler.sample(&PendulumParams::defaults(), &mut rng);
        assert!(result.is_err());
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
        assert!(
            sampler
                .sample(
                    &PendulumParams::defaults(),
                    &mut SamplerRng::seed_from_u64(3)
                )
                .is_err()
        );
    }
}

#[test]
fn rejected_custom_draws_and_panics_leave_the_sampler_stream_unchanged() {
    use rand::RngExt;

    let mut rng = SamplerRng::seed_from_u64(23);
    let mut expected = SamplerRng::seed_from_u64(23);
    let sampler = ParamSampler::<PendulumParams>::new()
        .with(
            "gravity",
            ParamDistribution::Custom(Arc::new(|rng| {
                let _ = rng.random::<u64>();
                f64::NAN
            })),
        )
        .unwrap();
    assert!(
        sampler
            .sample(&PendulumParams::defaults(), &mut rng)
            .is_err()
    );
    assert_eq!(rng.random::<u64>(), expected.random::<u64>());

    let mut rng = SamplerRng::seed_from_u64(25);
    let mut expected = SamplerRng::seed_from_u64(25);
    let sampler = ParamSampler::<MountainCarContinuousParams>::new()
        .with(
            "reset_low",
            ParamDistribution::Custom(Arc::new(|rng| {
                let _ = rng.random::<u64>();
                0.0
            })),
        )
        .unwrap();
    assert!(
        sampler
            .sample(&MountainCarContinuousParams::defaults(), &mut rng)
            .is_err()
    );
    assert_eq!(rng.random::<u64>(), expected.random::<u64>());

    let mut rng = SamplerRng::seed_from_u64(24);
    let mut expected = SamplerRng::seed_from_u64(24);
    let sampler = ParamSampler::<PendulumParams>::new()
        .with(
            "gravity",
            ParamDistribution::Custom(Arc::new(|rng| {
                let _ = rng.random::<u64>();
                panic!("custom sampler panic")
            })),
        )
        .unwrap();
    assert!(
        sampler
            .sample(&PendulumParams::defaults(), &mut rng)
            .is_err()
    );
    assert_eq!(rng.random::<u64>(), expected.random::<u64>());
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
    let mut rng = SamplerRng::seed_from_u64(4);
    let mut expected = SamplerRng::seed_from_u64(4);
    assert!(
        sampler
            .sample(&PendulumParams::defaults(), &mut rng)
            .is_err()
    );
    assert_eq!(rng.random::<u64>(), expected.random::<u64>());
}

#[test]
fn closing_a_randomized_env_again_after_a_successful_close_is_a_no_op() {
    let mut env = DomainRandomization::new(pendulum(), ParamSampler::new());
    env.reset().unwrap();
    env.close().unwrap();
    env.close().unwrap();
    assert_eq!(env.disposition(), MutationDisposition::Closed);
}
