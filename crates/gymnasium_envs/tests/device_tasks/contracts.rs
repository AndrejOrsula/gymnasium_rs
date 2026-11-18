//! The core checkers' environment and parameter contracts, applied to every device-task row,
//! plus the `key` reset field and random-play bounds.

use gymnasium_core::{CheckOptions, Env, EnvExt, EnvParams, Space};
use gymnasium_envs::{
    CellGardenConfig, CellGardenEnv, CellGardenParams, CellGardenState, EchoLocateConfig,
    EchoLocateEnv, EchoLocateParams, EchoLocateState, FluidHerdingConfig, FluidHerdingEnv,
    FluidHerdingParams, FluidHerdingState, HiddenLanderConfig, HiddenLanderEnv, HiddenLanderParams,
    HiddenLanderState, MazeBeaconConfig, MazeBeaconEnv, MazeBeaconParams, MazeBeaconState,
    MazeKeysConfig, MazeKeysEnv, MazeKeysParams, MazeKeysState, MazeRecallConfig, MazeRecallEnv,
    MazeRecallParams, MazeRecallState, PatternSculptingConfig, PatternSculptingEnv,
    PatternSculptingParams, PatternSculptingState, ShepherdConfig, ShepherdEnv, ShepherdParams,
    ShepherdState, WildfireConfig, WildfireEnv, WildfireParams, WildfireState,
};

use super::Mix;

/// One random action for the row's action kind, from a discrete count or a box width.
trait RandomAction: Env {
    fn random(mix: &mut Mix) -> Self::ActionTensorLike;
}

macro_rules! discrete {
    ($env:ty, $n:expr) => {
        impl RandomAction for $env {
            fn random(mix: &mut Mix) -> Self::ActionTensorLike {
                <$env>::action(vec![mix.below($n)]).expect("action")
            }
        }
    };
}

macro_rules! continuous {
    ($env:ty, $d:expr) => {
        impl RandomAction for $env {
            fn random(mix: &mut Mix) -> Self::ActionTensorLike {
                <$env>::action((0..$d).map(|_| mix.signed()).collect()).expect("action")
            }
        }
    };
}

discrete!(MazeBeaconEnv, 3);
discrete!(MazeKeysEnv, 3);
discrete!(MazeRecallEnv, 3);
discrete!(WildfireEnv, 5);
discrete!(CellGardenEnv, 6);
continuous!(FluidHerdingEnv, 4);
continuous!(PatternSculptingEnv, 3);
continuous!(EchoLocateEnv, 3);
continuous!(ShepherdEnv, 2);
continuous!(HiddenLanderEnv, 2);

macro_rules! contract_tests {
    ($module:ident, $env:ty, $config:ty, $params:ty, $state:ty, $perturb:expr, $steps:expr) => {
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

            #[test]
            fn a_pinned_key_replays_the_episode_and_random_play_stays_in_bounds() {
                let run = |seed: u64| {
                    let mut env = <$env>::new(
                        <$config>::default()
                            .with_seed(seed)
                            .with_initial_state(<$state>::spawned(0xc0ffee)),
                    )
                    .expect("pinned environment");
                    let first = crate::values(&env.reset().expect("reset").observation);
                    let mut mix = Mix(3);
                    let mut trace = vec![first];
                    for _ in 0..$steps {
                        let step = env
                            .step(<$env as RandomAction>::random(&mut mix))
                            .expect("step");
                        let observation = crate::values(&step.observation);
                        assert!(observation.iter().all(|v| v.is_finite()));
                        assert!(env.observation_space().contains(&step.observation));
                        assert!(step.reward.is_finite());
                        trace.push(observation);
                        if step.terminated {
                            break;
                        }
                    }
                    trace
                };
                // The environment seed no longer matters once the key is pinned.
                assert_eq!(run(1), run(2));
            }
        }
    };
}

contract_tests!(
    maze_beacon,
    MazeBeaconEnv,
    MazeBeaconConfig,
    MazeBeaconParams,
    MazeBeaconState,
    |p| p.step_cost = 0.02,
    60
);
contract_tests!(
    maze_keys,
    MazeKeysEnv,
    MazeKeysConfig,
    MazeKeysParams,
    MazeKeysState,
    |p| p.key_reward = 0.25,
    60
);
contract_tests!(
    maze_recall,
    MazeRecallEnv,
    MazeRecallConfig,
    MazeRecallParams,
    MazeRecallState,
    |p| p.wrong_penalty = 0.5,
    60
);
contract_tests!(
    fluid_herding,
    FluidHerdingEnv,
    FluidHerdingConfig,
    FluidHerdingParams,
    FluidHerdingState,
    |p| p.push = 1.0,
    30
);
contract_tests!(
    wildfire,
    WildfireEnv,
    WildfireConfig,
    WildfireParams,
    WildfireState,
    |p| p.spread_rate = 0.4,
    60
);
contract_tests!(
    pattern_sculpting,
    PatternSculptingEnv,
    PatternSculptingConfig,
    PatternSculptingParams,
    PatternSculptingState,
    |p| p.feed = 0.03,
    30
);
contract_tests!(
    cell_garden,
    CellGardenEnv,
    CellGardenConfig,
    CellGardenParams,
    CellGardenState,
    |p| p.tick_every = 2,
    60
);
contract_tests!(
    echo_locate,
    EchoLocateEnv,
    EchoLocateConfig,
    EchoLocateParams,
    EchoLocateState,
    |p| p.wave_speed = 0.4,
    40
);
contract_tests!(
    shepherd,
    ShepherdEnv,
    ShepherdConfig,
    ShepherdParams,
    ShepherdState,
    |p| p.dog_speed = 0.8,
    60
);
contract_tests!(
    hidden_lander,
    HiddenLanderEnv,
    HiddenLanderConfig,
    HiddenLanderParams,
    HiddenLanderState,
    |p| p.max_wind = 1.0,
    200
);
