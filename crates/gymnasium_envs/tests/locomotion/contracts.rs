//! Contracts every planar Rapier row must honor, applied by one macro per row.

use gymnasium_core::{
    CheckOptions, Env, EnvExt, EnvParams, RenderMode, RenderOutput, ResetOptions, Space, check_env,
    check_parameterized_env, check_params_reset_stability,
};
use gymnasium_envs::*;

macro_rules! row_contracts {
    ($module:ident, $env:ty, $config:ty, $params:ty, $nu:expr, $perturb:expr) => {
        mod $module {
            use super::*;

            fn env(seed: u64) -> $env {
                <$env>::new(<$config>::default().with_seed(seed)).expect("seeded environment")
            }

            fn action(step: usize) -> ContinuousAction {
                let values: Vec<f32> = (0..$nu)
                    .map(|j| ((step as f32) * 0.37 + j as f32 * 1.3).sin() * 0.8)
                    .collect();
                <$env>::action(&values).expect("action")
            }

            /// Lifecycle checks (step or reset after close) need the `CheckedEnv` layer.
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
            fn a_reward_parameter_write_leaves_the_reset_stream_untouched() {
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

            #[test]
            fn seeded_runs_are_identical_and_observations_stay_in_space() {
                let (mut a, mut b) = (env(9), env(9));
                assert_eq!(
                    a.reset().expect("reset").observation,
                    b.reset().expect("reset").observation
                );
                for step in 0..40 {
                    let ra = a.step(action(step)).expect("step");
                    let rb = b.step(action(step)).expect("step");
                    assert_eq!(ra.observation, rb.observation, "step {step}");
                    assert_eq!(ra.reward, rb.reward, "step {step}");
                    assert!(
                        a.observation_space().contains(&ra.observation),
                        "step {step}"
                    );
                    assert!(ra.reward.is_finite());
                    if ra.terminated {
                        break;
                    }
                }
            }

            #[test]
            fn every_declared_parameter_endpoint_rolls_out() {
                let defaults = <$params>::default().to_values();
                for (index, field) in <$params>::schema().fields().iter().enumerate() {
                    for endpoint in [field.domain.0, field.domain.1] {
                        let mut values = defaults.clone();
                        values[index] = endpoint;
                        let params = <$params>::from_values_checked(&values)
                            .unwrap_or_else(|error| panic!("{} = {endpoint}: {error}", field.name));
                        let mut env =
                            <$env>::new(<$config>::default().with_params(params).with_seed(5))
                                .expect("endpoint environment");
                        env.reset().expect("endpoint reset");
                        for step in 0..60 {
                            let result = env.step(action(step)).expect("endpoint step");
                            assert!(
                                env.observation_space().contains(&result.observation),
                                "{} = {endpoint}: step {step} left the observation space",
                                field.name
                            );
                            if result.terminated {
                                env.reset().expect("endpoint re-reset");
                            }
                        }
                    }
                }
            }

            #[test]
            fn pinned_states_round_trip_and_refusals_are_atomic() {
                let mut env = env(2);
                env.reset().expect("reset");
                for step in 0..5 {
                    env.step(action(step)).expect("step");
                }
                let live = env.state().expect("live state");
                let values: Vec<f64> = live.qpos.iter().chain(live.qvel.iter()).copied().collect();
                env.reset_with(ResetOptions::default().with_initial_state(values.clone()))
                    .expect("pinned reset");
                let pinned = env.state().expect("pinned state");
                for (read, written) in pinned.qpos.iter().chain(pinned.qvel.iter()).zip(&values) {
                    assert!((read - written).abs() < 1.0e-9, "{read} vs {written}");
                }
                let mut wrong_length = values.clone();
                wrong_length.pop();
                assert!(
                    env.reset_with(ResetOptions::default().with_initial_state(wrong_length))
                        .is_err()
                );
                let mut non_finite = values.clone();
                non_finite[0] = f64::NAN;
                assert!(
                    env.reset_with(ResetOptions::default().with_initial_state(non_finite))
                        .is_err()
                );
                assert_eq!(env.state(), Some(pinned));
                let bad = <$env>::action(&[f32::NAN; $nu]).expect("action");
                assert!(env.step(bad).is_err());
                assert_eq!(env.state(), Some(pinned));
            }

            #[test]
            fn stateless_scene_replays_the_render() {
                let mut env = <$env>::new(
                    <$config>::default()
                        .with_render_mode(RenderMode::Scene)
                        .with_seed(6),
                )
                .expect("scene env");
                env.reset().expect("reset");
                for step in 0..3 {
                    let result = env.step(action(step)).expect("step");
                    let RenderOutput::Scene(scene) = env.render().expect("render") else {
                        panic!("expected a scene");
                    };
                    let obs = result.observation.as_slice().expect("contiguous");
                    let replay = <$env>::scene_from_observation(obs, None).expect("replay");
                    assert_eq!(scene, replay, "step {step}");
                }
                assert!(<$env>::scene_from_observation(&[0.0; 3], None).is_none());
            }
        }
    };
}

row_contracts!(
    half_cheetah,
    HalfCheetahEnv,
    HalfCheetahConfig,
    HalfCheetahParams,
    6,
    |p| {
        p.ctrl_cost_weight = 0.2;
    }
);
row_contracts!(hopper, HopperEnv, HopperConfig, HopperParams, 3, |p| {
    p.healthy_reward = 2.0;
});
row_contracts!(
    walker2d,
    Walker2dEnv,
    Walker2dConfig,
    Walker2dParams,
    6,
    |p| {
        p.healthy_reward = 2.0;
    }
);
row_contracts!(
    cheetah_run,
    CheetahRunEnv,
    CheetahRunConfig,
    CheetahRunParams,
    6,
    |p| {
        p.run_speed = 5.0;
    }
);
row_contracts!(
    walker_walk,
    WalkerWalkEnv,
    WalkerWalkConfig,
    WalkerWalkParams,
    6,
    |p| {
        p.move_speed = 2.0;
    }
);
row_contracts!(
    walker_run,
    WalkerRunEnv,
    WalkerRunConfig,
    WalkerRunParams,
    6,
    |p| {
        p.stand_height = 1.0;
    }
);
row_contracts!(
    finger_spin,
    FingerSpinEnv,
    FingerSpinConfig,
    FingerSpinParams,
    2,
    |p| {
        p.spin_velocity = 10.0;
    }
);
row_contracts!(
    inverted_pendulum,
    InvertedPendulumEnv,
    InvertedPendulumConfig,
    InvertedPendulumParams,
    1,
    |p| {
        p.healthy_angle_bound = 0.3;
    }
);
row_contracts!(
    inverted_double_pendulum,
    InvertedDoublePendulumEnv,
    InvertedDoublePendulumConfig,
    InvertedDoublePendulumParams,
    1,
    |p| {
        p.healthy_reward = 5.0;
    }
);
row_contracts!(swimmer, SwimmerEnv, SwimmerConfig, SwimmerParams, 2, |p| {
    p.ctrl_cost_weight = 1.0e-3;
});
row_contracts!(
    walker_stand,
    WalkerStandEnv,
    WalkerStandConfig,
    WalkerStandParams,
    6,
    |p| {
        p.stand_height = 1.0;
    }
);
row_contracts!(
    pendulum_swingup,
    PendulumSwingupEnv,
    PendulumSwingupConfig,
    PendulumSwingupParams,
    1,
    |p| {
        p.upright_angle_deg = 20.0;
    }
);
row_contracts!(
    acrobot_swingup,
    AcrobotSwingupEnv,
    AcrobotSwingupConfig,
    AcrobotSwingupParams,
    1,
    |p| {
        p.reward_margin = 2.0;
    }
);
row_contracts!(
    acrobot_swingup_sparse,
    AcrobotSwingupSparseEnv,
    AcrobotSwingupSparseConfig,
    AcrobotSwingupSparseParams,
    1,
    |p| {
        p.target_radius = 0.3;
    }
);
row_contracts!(
    reacher_easy,
    ReacherEasyEnv,
    ReacherEasyConfig,
    ReacherEasyParams,
    2,
    |p| {
        p.reward_margin = 0.05;
    }
);
row_contracts!(
    reacher_hard,
    ReacherHardEnv,
    ReacherHardConfig,
    ReacherHardParams,
    2,
    |p| {
        p.reward_margin = 0.05;
    }
);
row_contracts!(
    point_mass_easy,
    PointMassEasyEnv,
    PointMassEasyConfig,
    PointMassEasyParams,
    2,
    |p| {
        p.target_size = 0.02;
    }
);
row_contracts!(
    swimmer6,
    Swimmer6Env,
    Swimmer6Config,
    Swimmer6Params,
    5,
    |p| {
        p.margin_radii = 4.0;
    }
);
row_contracts!(
    swimmer15,
    Swimmer15Env,
    Swimmer15Config,
    Swimmer15Params,
    14,
    |p| {
        p.margin_radii = 4.0;
    }
);
row_contracts!(
    cartpole_two_poles,
    CartpoleTwoPolesEnv,
    CartpoleTwoPolesConfig,
    CartpoleTwoPolesParams,
    1,
    |p| {
        p.velocity_margin = 4.0;
    }
);
row_contracts!(
    cartpole_three_poles,
    CartpoleThreePolesEnv,
    CartpoleThreePolesConfig,
    CartpoleThreePolesParams,
    1,
    |p| {
        p.velocity_margin = 4.0;
    }
);
row_contracts!(
    hopper_stand,
    HopperStandEnv,
    HopperStandConfig,
    HopperStandParams,
    4,
    |p| {
        p.stand_height = 0.65;
    }
);
row_contracts!(
    hopper_hop,
    HopperHopEnv,
    HopperHopConfig,
    HopperHopParams,
    4,
    |p| {
        p.hop_speed = 1.5;
    }
);
#[cfg(feature = "rapier3d")]
row_contracts!(ant, AntEnv, AntConfig, AntParams, 8, |p| {
    p.ctrl_cost_weight = 0.25;
});
#[cfg(feature = "rapier3d")]
row_contracts!(
    humanoid,
    HumanoidEnv,
    HumanoidConfig,
    HumanoidParams,
    17,
    |p| {
        p.healthy_reward = 4.0;
    }
);
#[cfg(feature = "rapier3d")]
row_contracts!(
    humanoid_standup,
    HumanoidStandupEnv,
    HumanoidStandupConfig,
    HumanoidStandupParams,
    17,
    |p| {
        p.uph_cost_weight = 0.5;
    }
);
