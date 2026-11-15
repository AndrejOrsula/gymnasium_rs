//! Regression tests for environment registration and factory resolution.
#![cfg(feature = "ndarray")]

use gymnasium_core::OptionsRole;
use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    BoxDynEnv, Env, EnvConfig, EnvFactory, EnvSource, EnvSpec, GymnasiumResult, Registry,
    ResetReturn, RewardRange, RewardSemantics, StepReturn, registration,
};
use ndarray::{Array, IxDyn};
use std::any;
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::Mutex;
use std::time::Duration;

static GLOBAL_REGISTRY_TEST_LOCK: Mutex<()> = Mutex::new(());

type ArrayF32 = Array<f32, IxDyn>;

#[derive(Clone, Copy)]
struct CounterConfig;

impl EnvConfig for CounterConfig {}

#[derive(Clone, Copy)]
struct WrongConfig;

struct CounterEnv {
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    steps: u64,
}

struct CounterFactory {
    initial_steps: u64,
}

impl EnvFactory<CounterEnv> for CounterFactory {
    fn create(&self, _config: CounterConfig) -> GymnasiumResult<CounterEnv> {
        Ok(CounterEnv {
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -100.0, 100.0)?,
            steps: self.initial_steps,
        })
    }
}

impl CounterEnv {
    fn action() -> ArrayF32 {
        Array::from_vec(vec![0.0]).into_dyn()
    }

    fn observation(steps: u64) -> ArrayF32 {
        Array::from_vec(vec![steps as f32]).into_dyn()
    }
}

impl Env for CounterEnv {
    type DType = f32;
    type TensorLike = ArrayF32;
    type ActionDType = f32;
    type ActionTensorLike = ArrayF32;
    type Config = CounterConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = ();

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self {
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -100.0, 100.0)?,
            steps: 0,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        self.steps += 1;
        Ok(StepReturn {
            observation: Self::observation(self.steps),
            reward: self.steps as f32,
            terminated: false,
            truncated: false,
            info: (),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.steps = 0;
        Ok(ResetReturn {
            observation: Self::observation(0),
            info: (),
        })
    }
}

fn rust_spec(id: &str) -> EnvSpec {
    EnvSpec::new_rs(id, any::type_name::<CounterEnv>()).unwrap()
}

fn error_string<T>(result: GymnasiumResult<T>) -> String {
    match result {
        Ok(_) => panic!("expected error"),
        Err(err) => err.to_string(),
    }
}

#[test]
fn env_spec_preserves_python_ids_and_rejects_invalid_rust_ids() {
    for id in [
        "cart_pole",
        "rs",
        "rs/",
        "rs/classic-control/cart-pole",
        "rs/classic_control/CartPole",
        "rs/classic_control/cart__pole",
        "rs/classic_control/cart_pole_v1",
        "rs/classic_control/v1",
    ] {
        assert!(
            EnvSpec::new_rs(id, "entry").is_err(),
            "expected invalid Rust ID: {id}"
        );
    }

    let py_spec = EnvSpec::new_python("CartPole-v1", "gymnasium.envs.classic_control:CartPoleEnv")
        .unwrap()
        .with_alias("CartPole-v0")
        .unwrap();

    assert_eq!(py_spec.id(), "CartPole-v1");
    assert_eq!(py_spec.aliases(), &["CartPole-v0".to_string()]);
    assert_eq!(py_spec.source(), &EnvSource::Python);
}

#[test]
fn env_spec_timing_and_reward_semantics_are_explicit_and_validated() {
    let base = rust_spec("rs/registration/timing");
    assert_eq!(base.decision_interval(), None);
    assert_eq!(base.action_repeat(), None);
    assert_eq!(base.reward_semantics(), None);

    let spec = base
        .with_decision_interval(Duration::from_millis(20))
        .unwrap()
        .with_action_repeat(NonZeroU32::new(4).unwrap())
        .with_reward_semantics(RewardSemantics::Rate);
    assert_eq!(spec.decision_interval(), Some(Duration::from_millis(20)));
    assert_eq!(spec.action_repeat(), NonZeroU32::new(4));
    assert_eq!(spec.reward_semantics(), Some(RewardSemantics::Rate));

    let error = error_string(
        rust_spec("rs/registration/zero_interval").with_decision_interval(Duration::ZERO),
    );
    assert!(error.contains("decision_interval must be greater than zero"));
}

#[test]
fn reward_range_rejects_nan_bounds_but_keeps_unbounded_ranges() {
    assert!(RewardRange::new(Some(f64::NAN), Some(1.0)).is_err());
    assert!(RewardRange::new(Some(0.0), Some(f64::NAN)).is_err());
    assert!(RewardRange::new(Some(f64::NAN), None).is_err());
    assert!(RewardRange::new(None, Some(f64::NAN)).is_err());

    let error = error_string(
        rust_spec("rs/registration/nan_reward").with_reward_range(Some(f64::NAN), None),
    );
    assert!(error.contains("NaN"), "{error}");

    // Unbounded (infinite) reward ranges stay representable; only NaN is meaningless.
    RewardRange::new(Some(f64::NEG_INFINITY), Some(f64::INFINITY)).unwrap();
    RewardRange::new(None, None).unwrap();
    RewardRange::new(Some(-1.0), Some(1.0)).unwrap();
}

#[test]
fn owned_registry_registers_specs_resolves_aliases_and_rejects_duplicates() {
    let mut registry = Registry::new();
    let spec = rust_spec("rs/registration/counter")
        .with_alias("rs/registration/counter_alias")
        .unwrap()
        .with_package_version("0.1.0")
        .with_provider("gymnasium_rs");

    registry.register::<CounterEnv>(spec).unwrap();

    assert_eq!(registry.ids(), vec!["rs/registration/counter"]);
    assert_eq!(
        registry.aliases(),
        vec![("rs/registration/counter_alias", "rs/registration/counter")]
    );
    assert_eq!(
        registry
            .spec("rs/registration/counter_alias")
            .unwrap()
            .package_version(),
        Some("0.1.0")
    );
    assert_eq!(
        registry
            .spec("rs/registration/counter_alias")
            .unwrap()
            .provider(),
        Some("gymnasium_rs")
    );

    let mut alias_env = registry
        .make_raw::<CounterEnv>("rs/registration/counter_alias", CounterConfig)
        .unwrap();
    let reset = alias_env.reset().unwrap();
    assert_eq!(reset.observation.as_slice_memory_order().unwrap(), &[0.0]);

    let duplicate_error =
        error_string(registry.register::<CounterEnv>(rust_spec("rs/registration/counter")));
    assert!(duplicate_error.contains("already registered"));

    let alias_conflict = rust_spec("rs/registration/other_counter")
        .with_alias("rs/registration/counter_alias")
        .unwrap();
    let alias_error = error_string(registry.register::<CounterEnv>(alias_conflict));
    assert!(alias_error.contains("already registered"));
}

#[test]
fn registry_accepts_an_explicit_environment_factory() {
    let mut registry = Registry::new();
    registry
        .register_with_factory::<CounterEnv, _>(
            rust_spec("rs/registration/factory"),
            CounterFactory { initial_steps: 41 },
        )
        .unwrap();

    let mut env = registry
        .make_raw::<CounterEnv>("rs/registration/factory", CounterConfig)
        .unwrap();
    let step = env.step(CounterEnv::action()).unwrap();
    assert_eq!(step.reward, 42.0);
}

#[test]
fn global_factory_runs_after_the_registry_lock_is_released() {
    const ENV_ID: &str = "rs/registration/global_factory_reentrant";

    let _serial = GLOBAL_REGISTRY_TEST_LOCK.lock().unwrap();
    registration::register_with_factory::<CounterEnv, _>(rust_spec(ENV_ID), |config| {
        let write_guard = registration::global_registry()
            .try_write()
            .expect("global factory must run without a retained registry read lock");
        drop(write_guard);
        CounterEnv::new(config)
    })
    .unwrap();

    let mut env = registration::make_raw::<CounterEnv>(ENV_ID, CounterConfig).unwrap();
    assert_eq!(env.step(CounterEnv::action()).unwrap().reward, 1.0);
}

#[test]
fn registry_reports_unknown_ids_and_wrong_config_types() {
    let mut registry = Registry::new();
    registry
        .register::<CounterEnv>(rust_spec("rs/registration/errors"))
        .unwrap();

    let unknown =
        error_string(registry.make_raw::<CounterEnv>("rs/registration/missing", CounterConfig));
    assert!(unknown.contains("not found"));

    let wrong_config = error_string(
        registry
            .make_raw_boxed_config::<CounterEnv>("rs/registration/errors", Box::new(WrongConfig)),
    );
    assert!(wrong_config.contains("Wrong config type"));
    assert!(wrong_config.contains(any::type_name::<CounterConfig>()));
}

/// A second environment type sharing `CounterConfig`, so only the requested type differs.
struct SameConfigEnv(CounterEnv);

impl Env for SameConfigEnv {
    type DType = f32;
    type TensorLike = ArrayF32;
    type ActionDType = f32;
    type ActionTensorLike = ArrayF32;
    type Config = CounterConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = ();

    fn action_space(&self) -> &Self::ActionSpace {
        self.0.action_space()
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        self.0.observation_space()
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self> {
        CounterEnv::new(cfg).map(Self)
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        unreachable!("never stepped")
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        unreachable!("never reset")
    }
}

#[test]
fn registry_refuses_a_wrong_environment_type_before_running_the_factory() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let factory_calls = Arc::clone(&calls);
    let mut registry = Registry::new();
    registry
        .register_with_factory::<CounterEnv, _>(rust_spec("rs/registration/typed"), move |config| {
            factory_calls.fetch_add(1, Ordering::SeqCst);
            CounterEnv::new(config)
        })
        .unwrap();

    let error =
        error_string(registry.make_raw::<SameConfigEnv>("rs/registration/typed", CounterConfig));
    assert!(error.contains("cannot be downcast"), "{error}");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "the provider was created and dropped"
    );

    registry
        .make_raw::<CounterEnv>("rs/registration/typed", CounterConfig)
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn registry_make_applies_time_limit_without_changing_raw_constructors() {
    let mut registry = Registry::new();
    let spec = rust_spec("rs/registration/time_limit")
        .with_max_episode_steps(2)
        .unwrap();
    registry.register::<CounterEnv>(spec).unwrap();

    let mut wrapped = registry
        .make::<CounterEnv>("rs/registration/time_limit", CounterConfig)
        .unwrap();
    wrapped.reset().unwrap();
    assert!(!wrapped.step(CounterEnv::action()).unwrap().truncated);
    assert!(wrapped.step(CounterEnv::action()).unwrap().truncated);

    let mut raw = CounterEnv::new(CounterConfig).unwrap();
    raw.reset().unwrap();
    raw.step(CounterEnv::action()).unwrap();
    assert!(!raw.step(CounterEnv::action()).unwrap().truncated);

    let mut registry_raw = registry
        .make_raw::<CounterEnv>("rs/registration/time_limit", CounterConfig)
        .unwrap();
    registry_raw.reset().unwrap();
    registry_raw.step(CounterEnv::action()).unwrap();
    assert!(!registry_raw.step(CounterEnv::action()).unwrap().truncated);
}

#[test]
fn registry_make_dyn_uses_wrapped_env_boundary() {
    let mut registry = Registry::new();
    let spec = rust_spec("rs/registration/dyn_time_limit")
        .with_max_episode_steps(1)
        .unwrap();
    registry.register::<CounterEnv>(spec).unwrap();

    let mut env: BoxDynEnv<f32, ArrayF32, f32, ArrayF32, f32> = registry
        .make_dyn::<CounterEnv>("rs/registration/dyn_time_limit", CounterConfig)
        .unwrap();

    env.reset().unwrap();
    let step = env.step(CounterEnv::action()).unwrap();
    assert_eq!(step.reward, 1.0);
    assert!(step.truncated);
}

#[test]
fn owned_and_global_registries_are_isolated() {
    let _serial = GLOBAL_REGISTRY_TEST_LOCK.lock().unwrap();
    let mut owned = Registry::new();
    owned
        .register::<CounterEnv>(rust_spec("rs/registration/owned_only"))
        .unwrap();

    assert!(
        registration::make_raw::<CounterEnv>("rs/registration/owned_only", CounterConfig).is_err()
    );

    registration::register_with_spec::<CounterEnv>(rust_spec("rs/registration/global_only"))
        .unwrap();

    assert!(
        owned
            .make_raw::<CounterEnv>("rs/registration/global_only", CounterConfig)
            .is_err()
    );

    let mut global_env =
        registration::make_raw::<CounterEnv>("rs/registration/global_only", CounterConfig).unwrap();
    let reset = global_env.reset().unwrap();
    assert_eq!(reset.observation.as_slice_memory_order().unwrap(), &[0.0]);
}

#[test]
fn reward_threshold_is_optional_finite_metadata() {
    let spec = rust_spec("rs/registration/threshold");
    assert_eq!(spec.reward_threshold(), None);

    let spec = spec.with_reward_threshold(-110.0).unwrap();
    assert_eq!(spec.reward_threshold(), Some(-110.0));

    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = rust_spec("rs/registration/threshold")
            .with_reward_threshold(invalid)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("reward_threshold must be finite"),
            "{error}"
        );
    }
}

#[test]
fn registry_distinguishes_resolved_options_under_one_public_row() {
    let mut registry = Registry::new();
    let make_spec = |task: &str| {
        EnvSpec::new_rs("rs/test/row", "CounterEnv")
            .unwrap()
            .with_options(
                BTreeMap::from([("task".into(), task.into())]),
                if task == "first" {
                    OptionsRole::Default
                } else {
                    OptionsRole::NonDefault
                },
            )
    };
    let first = make_spec("first");
    let second = make_spec("second");
    registry
        .register_with_factory::<CounterEnv, _>(first.clone(), CounterFactory { initial_steps: 10 })
        .unwrap();
    registry
        .register_with_factory::<CounterEnv, _>(
            second.clone(),
            CounterFactory { initial_steps: 20 },
        )
        .unwrap();
    assert_eq!(registry.ids(), ["rs/test/row"]);
    assert_eq!(registry.identities(), [first.identity(), second.identity()]);
    assert_ne!(first.identity(), second.identity());
    assert_eq!(
        registry.spec_with_identity(second.identity()).unwrap(),
        &second
    );
    let mut env = registry
        .make_with_identity::<CounterEnv>(second.identity(), CounterConfig)
        .unwrap();
    assert_eq!(env.step(CounterEnv::action()).unwrap().reward, 21.0);
    assert!(registry.register::<CounterEnv>(second).is_err());
}

#[test]
fn option_registration_does_not_invent_a_default() {
    let mut registry = Registry::new();
    let spec = rust_spec("rs/test/declared_default")
        .with_options(
            BTreeMap::from([("action".into(), "discrete".into())]),
            OptionsRole::NonDefault,
        )
        .with_alias("rs/test/default_alias")
        .unwrap();
    registry.register::<CounterEnv>(spec.clone()).unwrap();
    assert!(
        registry.spec(spec.id()).is_err(),
        "a variant must not become the row default"
    );
    assert!(
        registry
            .make::<CounterEnv>(spec.id(), CounterConfig)
            .is_err()
    );
    assert!(!registry.contains(spec.id()));
    assert!(registry.spec("rs/test/default_alias").is_err());
    assert!(
        registry
            .register::<CounterEnv>(
                rust_spec("rs/test/another_row")
                    .with_alias(spec.id())
                    .unwrap()
            )
            .is_err()
    );
    assert_eq!(registry.ids(), [] as [&str; 0]);
    assert_eq!(registry.spec_with_identity(spec.identity()).unwrap(), &spec);
    let default = rust_spec(spec.id()).with_options(
        BTreeMap::from([("action".into(), "continuous".into())]),
        OptionsRole::Default,
    );
    registry.register::<CounterEnv>(default.clone()).unwrap();
    assert_eq!(registry.spec(spec.id()).unwrap(), &default);
    assert_eq!(registry.spec("rs/test/default_alias").unwrap(), &default);
    assert!(
        registry
            .register::<CounterEnv>(rust_spec(spec.id()).with_options(
                BTreeMap::from([("action".into(), "another".into())]),
                OptionsRole::Default
            ))
            .is_err()
    );
    assert_eq!(registry.spec(spec.id()).unwrap(), &default);
}
