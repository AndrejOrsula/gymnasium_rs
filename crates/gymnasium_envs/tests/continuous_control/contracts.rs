//! The core checkers' environment and parameter contracts, applied to every row of this suite.

use gymnasium_core::{
    CheckOptions, Env, EnvExt, EnvParams, check_env, check_parameterized_env,
    check_params_reset_stability,
};
use gymnasium_envs::{
    BallBeamConfig, BallBeamEnv, BallBeamParams, CartpoleBalanceEnv, CartpoleBalanceSparseEnv,
    CartpoleSwingupConfig, CartpoleSwingupEnv, CartpoleSwingupParams, CartpoleSwingupSparseEnv,
    DoubleCartPoleConfig, DoubleCartPoleEnv, DoubleCartPoleParams, FurutaPendulumConfig,
    FurutaPendulumEnv, FurutaPendulumParams, Quadrotor2DConfig, Quadrotor2DEnv, Quadrotor2DParams,
};

macro_rules! contract_tests {
    ($module:ident, $env:ty, $config:ty, $params:ty, $perturb:expr) => {
        mod $module {
            use super::*;

            fn env(seed: u64) -> $env {
                <$env>::new(<$config>::default().with_seed(seed)).expect("seeded environment")
            }

            /// Lifecycle checks (step or reset after close) need the `CheckedEnv` layer, as for
            /// the other classic-control rows.
            #[test]
            fn passes_the_strict_environment_checker() {
                let mut checked = env(1).checked();
                let report = check_env(&mut checked, CheckOptions::strict().with_seed(1))
                    .expect("checker runs");
                assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
            }

            #[test]
            fn conforms_to_the_parameter_contract() {
                let mut env = env(4);
                env.reset().expect("reset");
                let report = check_parameterized_env(&mut env, CheckOptions::warning())
                    .expect("checker runs");
                assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
            }

            #[test]
            fn a_parameter_write_leaves_the_reset_stream_untouched() {
                let mut perturbation = <$params>::defaults();
                let apply: fn(&mut $params) = $perturb;
                apply(&mut perturbation);
                let report = check_params_reset_stability(
                    &mut env(7),
                    CheckOptions::warning().with_seed(13),
                    perturbation,
                )
                .expect("checker runs");
                assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
            }
        }
    };
}

contract_tests!(
    double_cart_pole,
    DoubleCartPoleEnv,
    DoubleCartPoleConfig,
    DoubleCartPoleParams,
    |params| params.mass_pole_2 = 0.2
);
contract_tests!(
    ball_beam,
    BallBeamEnv,
    BallBeamConfig,
    BallBeamParams,
    |params| params.ball_mass = 0.2
);
contract_tests!(
    furuta_pendulum,
    FurutaPendulumEnv,
    FurutaPendulumConfig,
    FurutaPendulumParams,
    |params| params.max_voltage = 8.0
);
contract_tests!(
    quadrotor_2d,
    Quadrotor2DEnv,
    Quadrotor2DConfig,
    Quadrotor2DParams,
    |params| params.thrust_to_weight = 2.5
);
contract_tests!(
    cartpole_swingup,
    CartpoleSwingupEnv,
    CartpoleSwingupConfig,
    CartpoleSwingupParams,
    |params| params.gear = 12.0
);
contract_tests!(
    cartpole_swingup_sparse,
    CartpoleSwingupSparseEnv,
    CartpoleSwingupConfig,
    CartpoleSwingupParams,
    |params| params.gear = 12.0
);
contract_tests!(
    cartpole_balance,
    CartpoleBalanceEnv,
    CartpoleSwingupConfig,
    CartpoleSwingupParams,
    |params| params.gear = 12.0
);
contract_tests!(
    cartpole_balance_sparse,
    CartpoleBalanceSparseEnv,
    CartpoleSwingupConfig,
    CartpoleSwingupParams,
    |params| params.gear = 12.0
);
