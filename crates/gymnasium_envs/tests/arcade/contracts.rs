//! The core checkers' environment and parameter contracts, applied to every arcade row.

use gymnasium_core::{CheckOptions, Env, EnvExt, EnvParams};
use gymnasium_envs::{
    AirHockeyConfig, AirHockeyEnv, AirHockeyParams, PaddleBallConfig, PaddleBallEnv,
    PaddleBallParams, VolleyballConfig, VolleyballEnv, VolleyballParams,
};

macro_rules! contract_tests {
    ($module:ident, $env:ty, $config:ty, $params:ty, $perturb:expr) => {
        mod $module {
            use super::*;

            fn env(seed: u64) -> $env {
                <$env>::new(<$config>::default().with_seed(seed)).expect("seeded environment")
            }

            #[test]
            fn passes_the_strict_environment_checker() {
                let mut checked = env(1).checked();
                let report =
                    gymnasium_core::check_env(&mut checked, CheckOptions::strict().with_seed(1))
                        .expect("checker runs");
                assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
            }

            #[test]
            fn conforms_to_the_parameter_contract() {
                let mut env = env(4);
                env.reset().expect("reset");
                let report =
                    gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning())
                        .expect("checker runs");
                assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
            }

            #[test]
            fn a_parameter_write_leaves_the_reset_stream_untouched() {
                let mut perturbation = <$params>::defaults();
                let apply: fn(&mut $params) = $perturb;
                apply(&mut perturbation);
                let report = gymnasium_core::check_params_reset_stability(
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
    volleyball,
    VolleyballEnv,
    VolleyballConfig,
    VolleyballParams,
    |params| params.opponent_noise = 0.5
);
contract_tests!(
    air_hockey,
    AirHockeyEnv,
    AirHockeyConfig,
    AirHockeyParams,
    |params| params.puck_friction = 1.0
);
contract_tests!(
    paddle_ball,
    PaddleBallEnv,
    PaddleBallConfig,
    PaddleBallParams,
    |params| params.serve_speed = 1.5
);
