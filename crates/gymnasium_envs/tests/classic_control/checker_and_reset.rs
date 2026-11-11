//! Checker and reset-options policy: every native env passes the strict
//! checker, unsupported reset info is rejected before any mutation (concrete,
//! erased, and CheckedEnv surfaces agree), and one-shot reset seeds reproduce
//! construction-time seeding.

use gymnasium_core::{CheckOptions, Env, EnvExt, ResetOptions, SyncVectorEnv, VectorAutoResetMode};
use gymnasium_envs::{
    ACROBOT_ID, AcrobotConfig, AcrobotEnv, CART_POLE_ID, CartPoleConfig, CartPoleEnv, FlappyConfig,
    FlappyEnv, MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_ID, MountainCarConfig,
    MountainCarContinuousConfig, MountainCarContinuousEnv, MountainCarEnv, NativeEnvCatalog,
    NativeEnvConfig, PENDULUM_ID, POINT_MASS_ID, PendulumConfig, PendulumEnv, PointMassConfig,
    PointMassEnv,
};

use crate::support;

/// A vector admits every worker through `preflight_reset_with` before the first one resets, so a
/// state `reset_with` would refuse must fail there or earlier workers reset and the vector poisons.
#[test]
fn reset_preflight_refuses_what_reset_refuses() {
    fn assert_preflight_matches_reset<E: Env>(mut env: E) {
        let options = || ResetOptions::new().with_initial_state(vec![f64::NAN]);
        assert!(
            env.reset_with(options()).is_err(),
            "reset accepted the state"
        );
        assert!(env.preflight_reset_with(&options()).is_err());
    }
    assert_preflight_matches_reset(CartPoleEnv::new(CartPoleConfig::default()).unwrap());
    assert_preflight_matches_reset(MountainCarEnv::new(MountainCarConfig::default()).unwrap());
    assert_preflight_matches_reset(
        MountainCarContinuousEnv::new(MountainCarContinuousConfig::default()).unwrap(),
    );
    assert_preflight_matches_reset(AcrobotEnv::new(AcrobotConfig::default()).unwrap());
    assert_preflight_matches_reset(PendulumEnv::new(PendulumConfig::default()).unwrap());
    assert_preflight_matches_reset(PointMassEnv::new(PointMassConfig::default()).unwrap());
    assert_preflight_matches_reset(FlappyEnv::new(FlappyConfig::default()).unwrap());
}

#[test]
fn checked_envs_pass_strict_checker() {
    let mut cart_pole = CartPoleEnv::new(CartPoleConfig::default().with_seed(7))
        .unwrap()
        .checked();
    let report =
        gymnasium_core::check_env(&mut cart_pole, CheckOptions::strict().with_seed(1)).unwrap();
    assert!(report.is_ok(), "{report:?}");

    let mut mountain_car = MountainCarEnv::new(MountainCarConfig::default().with_seed(7))
        .unwrap()
        .checked();
    let report =
        gymnasium_core::check_env(&mut mountain_car, CheckOptions::strict().with_seed(2)).unwrap();
    assert!(report.is_ok(), "{report:?}");

    let mut acrobot = AcrobotEnv::new(AcrobotConfig::default().with_seed(7))
        .unwrap()
        .checked();
    let report =
        gymnasium_core::check_env(&mut acrobot, CheckOptions::strict().with_seed(3)).unwrap();
    assert!(report.is_ok(), "{report:?}");

    let mut pendulum = PendulumEnv::new(PendulumConfig::default().with_seed(7))
        .unwrap()
        .checked();
    let report =
        gymnasium_core::check_env(&mut pendulum, CheckOptions::strict().with_seed(4)).unwrap();
    assert!(report.is_ok(), "{report:?}");

    let mut mountain_car_continuous =
        MountainCarContinuousEnv::new(MountainCarContinuousConfig::default().with_seed(7))
            .unwrap()
            .checked();
    let report = gymnasium_core::check_env(
        &mut mountain_car_continuous,
        CheckOptions::strict().with_seed(5),
    )
    .unwrap();
    assert!(report.is_ok(), "{report:?}");

    let mut point_mass = PointMassEnv::new(PointMassConfig::default().with_seed(7))
        .unwrap()
        .checked();
    let report =
        gymnasium_core::check_env(&mut point_mass, CheckOptions::strict().with_seed(6)).unwrap();
    assert!(report.is_ok(), "{report:?}");
}

macro_rules! native_scalar_reset_policy_test {
    ($test_name:ident, $env:ty, $config:ty) => {
        #[test]
        fn $test_name() {
            let mut env = <$env>::new(<$config>::default().with_seed(7)).unwrap();
            env.reset().unwrap();
            let before = env.state();

            support::assert_reset_info_rejected(env.reset_with(support::reset_info_options()));
            assert_eq!(env.state(), before, "rejected reset must not mutate state");

            let mut expected = <$env>::new(<$config>::default().with_seed(7)).unwrap();
            expected.reset().unwrap();
            expected.reset().unwrap();
            env.reset().unwrap();
            assert_eq!(
                env.state(),
                expected.state(),
                "rejected reset must not reseed or advance the RNG"
            );

            let mut seeded = <$env>::new(<$config>::default().with_seed(42)).unwrap();
            seeded.reset().unwrap();
            env.reset_with(ResetOptions::new().with_seed(42)).unwrap();
            assert_eq!(
                env.state(),
                seeded.state(),
                "native scalar reset must continue to support one-shot seeds"
            );
        }
    };
}

native_scalar_reset_policy_test!(
    acrobot_reset_with_info_rejects_before_mutation_and_seed_still_works,
    AcrobotEnv,
    AcrobotConfig
);
native_scalar_reset_policy_test!(
    cart_pole_reset_with_info_rejects_before_mutation_and_seed_still_works,
    CartPoleEnv,
    CartPoleConfig
);
native_scalar_reset_policy_test!(
    mountain_car_reset_with_info_rejects_before_mutation_and_seed_still_works,
    MountainCarEnv,
    MountainCarConfig
);
native_scalar_reset_policy_test!(
    mountain_car_continuous_reset_with_info_rejects_before_mutation_and_seed_still_works,
    MountainCarContinuousEnv,
    MountainCarContinuousConfig
);
native_scalar_reset_policy_test!(
    pendulum_reset_with_info_rejects_before_mutation_and_seed_still_works,
    PendulumEnv,
    PendulumConfig
);
native_scalar_reset_policy_test!(
    point_mass_reset_with_info_rejects_before_mutation_and_seed_still_works,
    PointMassEnv,
    PointMassConfig
);

#[test]
fn erased_discrete_reset_with_matches_concrete_variants() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let options = ResetOptions::new().with_seed(42);

    for env_id in [CART_POLE_ID, MOUNTAIN_CAR_ID, ACROBOT_ID] {
        let expected = match env_id {
            CART_POLE_ID => {
                let mut env = CartPoleEnv::new(CartPoleConfig::default().with_seed(7)).unwrap();
                support::assert_reset_info_rejected(env.reset_with(support::reset_info_options()));
                env.reset_with(options.clone()).unwrap().observation
            }
            MOUNTAIN_CAR_ID => {
                let mut env =
                    MountainCarEnv::new(MountainCarConfig::default().with_seed(7)).unwrap();
                support::assert_reset_info_rejected(env.reset_with(support::reset_info_options()));
                env.reset_with(options.clone()).unwrap().observation
            }
            ACROBOT_ID => {
                let mut env = AcrobotEnv::new(AcrobotConfig::default().with_seed(7)).unwrap();
                support::assert_reset_info_rejected(env.reset_with(support::reset_info_options()));
                env.reset_with(options.clone()).unwrap().observation
            }
            _ => unreachable!("unexpected discrete environment {env_id}"),
        };

        let mut erased = catalog
            .make_discrete(
                NativeEnvConfig::new(env_id)
                    .with_option("action", "discrete")
                    .with_seed(7),
            )
            .unwrap();
        support::assert_reset_info_rejected(erased.reset_with(support::reset_info_options()));
        let actual = erased.reset_with(options.clone()).unwrap().observation;
        assert_eq!(actual, expected, "reset parity failed for {env_id}");
    }
}

#[test]
fn erased_continuous_reset_with_matches_concrete_variants() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let options = ResetOptions::new().with_seed(42);

    for env_id in [PENDULUM_ID, MOUNTAIN_CAR_CONTINUOUS_ID, POINT_MASS_ID] {
        let expected = match env_id {
            PENDULUM_ID => {
                let mut env = PendulumEnv::new(PendulumConfig::default().with_seed(7)).unwrap();
                support::assert_reset_info_rejected(env.reset_with(support::reset_info_options()));
                env.reset_with(options.clone()).unwrap().observation
            }
            MOUNTAIN_CAR_CONTINUOUS_ID => {
                let mut env = MountainCarContinuousEnv::new(
                    MountainCarContinuousConfig::default().with_seed(7),
                )
                .unwrap();
                support::assert_reset_info_rejected(env.reset_with(support::reset_info_options()));
                env.reset_with(options.clone()).unwrap().observation
            }
            POINT_MASS_ID => {
                let mut env = PointMassEnv::new(PointMassConfig::default().with_seed(7)).unwrap();
                support::assert_reset_info_rejected(env.reset_with(support::reset_info_options()));
                env.reset_with(options.clone()).unwrap().observation
            }
            _ => unreachable!("unexpected continuous environment {env_id}"),
        };

        let mut erased = catalog
            .make_continuous(NativeEnvConfig::new(env_id).with_seed(7))
            .unwrap();
        support::assert_reset_info_rejected(erased.reset_with(support::reset_info_options()));
        let actual = erased.reset_with(options.clone()).unwrap().observation;
        assert_eq!(actual, expected, "reset parity failed for {env_id}");
    }
}

#[test]
fn cart_pole_reset_with_seed_reproduces_construction_time_seed_trajectory() {
    let mut baseline = CartPoleEnv::new(CartPoleConfig::default().with_seed(42)).unwrap();
    baseline.reset().unwrap();
    let baseline_state = baseline.state().unwrap();

    let mut reused = CartPoleEnv::new(CartPoleConfig::default().with_seed(999)).unwrap();
    reused.reset().unwrap();
    assert_ne!(
        reused.state().unwrap(),
        baseline_state,
        "sanity check: different construction-time seeds must diverge"
    );

    reused
        .reset_with(ResetOptions::new().with_seed(42))
        .unwrap();
    assert_eq!(
        reused.state().unwrap(),
        baseline_state,
        "reset_with(seed=42) must reproduce the initial state of EnvConfig::seed(42)"
    );

    // Physics is deterministic given a matching initial state, so identical actions from here
    // must reproduce an identical trajectory on both envs.
    let actions: Vec<usize> = (0..50).map(|t| usize::from(t % 2 == 0)).collect();
    for &action in &actions {
        let step_baseline = baseline.step(CartPoleEnv::action(action).unwrap()).unwrap();
        let step_reused = reused.step(CartPoleEnv::action(action).unwrap()).unwrap();
        assert_eq!(step_baseline.reward, step_reused.reward);
        assert_eq!(step_baseline.terminated, step_reused.terminated);
        assert_eq!(step_baseline.truncated, step_reused.truncated);
        assert_eq!(baseline.state(), reused.state());
        if step_baseline.terminated || step_baseline.truncated {
            break;
        }
    }
}

#[test]
fn checked_env_reset_with_forwards_options_to_inner_env() {
    let mut baseline = CartPoleEnv::new(CartPoleConfig::default().with_seed(42)).unwrap();
    baseline.reset().unwrap();
    let baseline_state = baseline.state().unwrap();

    let mut checked = CartPoleEnv::new(CartPoleConfig::default().with_seed(999))
        .unwrap()
        .checked();
    checked.reset().unwrap();
    assert_ne!(
        checked.inner().state().unwrap(),
        baseline_state,
        "sanity check: different construction-time seeds must diverge"
    );

    // If `CheckedEnv` relied on the `Env::reset_with` default (`let _ = options; self.reset()`),
    // this would silently drop the seed and the inner state would stay wherever the previous
    // reset left it, not reproduce `baseline_state`.
    checked
        .reset_with(ResetOptions::new().with_seed(42))
        .unwrap();
    assert_eq!(
        checked.inner().state().unwrap(),
        baseline_state,
        "CheckedEnv::reset_with must forward options to the inner env instead of dropping them"
    );
}

/// The opt-in factory checkers (two-instance determinism plus the same-instance reseed probe of
/// Gymnasium's `check_reset_seed_determinism`) pass every bundled classic-control env, scalar and
/// in a `SyncVectorEnv` under each autoreset mode.
#[test]
fn bundled_envs_pass_the_factory_determinism_and_reseed_probes() {
    fn strict(seed: u64) -> CheckOptions {
        CheckOptions::strict().with_seed(seed)
    }
    for seed in [0, 123] {
        for report in [
            gymnasium_core::check_env_with_factory(
                || CartPoleEnv::new(CartPoleConfig::default().with_seed(7)).map(EnvExt::checked),
                strict(seed),
            ),
            gymnasium_core::check_env_with_factory(
                || {
                    MountainCarEnv::new(MountainCarConfig::default().with_seed(7))
                        .map(EnvExt::checked)
                },
                strict(seed),
            ),
            gymnasium_core::check_env_with_factory(
                || AcrobotEnv::new(AcrobotConfig::default().with_seed(7)).map(EnvExt::checked),
                strict(seed),
            ),
            gymnasium_core::check_env_with_factory(
                || PendulumEnv::new(PendulumConfig::default().with_seed(7)).map(EnvExt::checked),
                strict(seed),
            ),
            gymnasium_core::check_env_with_factory(
                || {
                    MountainCarContinuousEnv::new(
                        MountainCarContinuousConfig::default().with_seed(7),
                    )
                    .map(EnvExt::checked)
                },
                strict(seed),
            ),
            gymnasium_core::check_env_with_factory(
                || PointMassEnv::new(PointMassConfig::default().with_seed(7)).map(EnvExt::checked),
                strict(seed),
            ),
        ] {
            let report = report.expect("factory checker returns a report");
            assert!(report.is_ok(), "{report:?}");
        }

        for mode in [
            VectorAutoResetMode::NextStep,
            VectorAutoResetMode::SameStep,
            VectorAutoResetMode::Disabled,
        ] {
            let report = gymnasium_core::check_vector_env_with_factory(
                || {
                    let envs = (0..3)
                        .map(|index| CartPoleEnv::new(CartPoleConfig::default().with_seed(index)))
                        .collect::<Result<Vec<_>, _>>()?;
                    SyncVectorEnv::from_envs(envs, mode)
                },
                strict(seed),
            );
            let report = report.expect("vector factory checker returns a report");
            assert!(report.is_ok(), "{mode:?}: {report:?}");
        }
    }
}
