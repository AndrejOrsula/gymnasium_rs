//! Environment parameters: ownership, construction and reset values, between-step updates, and
//! stickiness.
//!
//! These pin the properties an environment-design or randomization loop depends on. Each one is
//! written so that it fails for a specific, nameable reason rather than by comparing a whole
//! trajectory, because a whole-trajectory comparison tells you something changed without telling
//! you what.

use std::env;
use std::f64::consts as f64_consts;
use std::time::Duration;

use gymnasium_core::{CheckOptions, Env, EnvParams, InfoValue, ParameterizedEnv, ResetOptions};
use gymnasium_envs::classic_control::acrobot_params::AcrobotParams;
use gymnasium_envs::classic_control::pendulum_params::PendulumParams;
use gymnasium_envs::classic_control::{ContinuousAction, DiscreteAction};
use gymnasium_envs::{PendulumConfig, PendulumEnv};

use std::collections::BTreeMap;

fn env() -> PendulumEnv {
    PendulumEnv::new(PendulumConfig::default().with_seed(7)).unwrap()
}

#[test]
fn zero_reset_widths_are_singletons_at_every_parameter_door() {
    use gymnasium_envs::{AcrobotConfig, AcrobotEnv};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    for (theta, velocity) in [(0.0, 1.0), (1.0, 0.0), (0.0, 0.0)] {
        for door in ["constructor", "setter", "reset"] {
            let params = PendulumParams {
                reset_theta_bound: theta,
                reset_thetadot_bound: velocity,
                ..PendulumParams::default()
            };
            let config = PendulumConfig::default().with_seed(7);
            let mut env = PendulumEnv::new(if door == "constructor" {
                config.with_params(params)
            } else {
                config
            })
            .unwrap();
            if door == "setter" {
                env.set_params(params).unwrap();
            }
            if door == "reset" {
                env.reset_with(ResetOptions::new().with_info(BTreeMap::from([(
                    "params".to_owned(),
                    InfoValue::Map(BTreeMap::from([
                        ("reset_theta_bound".to_owned(), InfoValue::F64(theta)),
                        ("reset_thetadot_bound".to_owned(), InfoValue::F64(velocity)),
                    ])),
                )])))
                .unwrap();
            } else {
                env.reset().unwrap();
            }
            let mut rng = StdRng::seed_from_u64(7);
            let expected_theta = if theta == 0.0 {
                0.0
            } else {
                rng.random_range(-theta..theta)
            };
            let expected_velocity = if velocity == 0.0 {
                0.0
            } else {
                rng.random_range(-velocity..velocity)
            };
            let state = env.state().unwrap();
            assert_eq!(
                (state.theta, state.thetadot),
                (expected_theta, expected_velocity)
            );
            // Singleton fields consume no draw; the next nonzero reset continues the stream.
            env.set_params(PendulumParams::default()).unwrap();
            env.reset().unwrap();
            let defaults = PendulumParams::default();
            assert_eq!(
                env.state().unwrap().theta,
                rng.random_range(-defaults.reset_theta_bound..defaults.reset_theta_bound)
            );
            assert_eq!(
                env.state().unwrap().thetadot,
                rng.random_range(-defaults.reset_thetadot_bound..defaults.reset_thetadot_bound)
            );
        }
    }
    for door in ["constructor", "setter", "reset"] {
        let params = AcrobotParams {
            reset_bound: 0.0,
            ..Default::default()
        };
        let config = AcrobotConfig::default().with_seed(7);
        let mut env = AcrobotEnv::new(if door == "constructor" {
            config.with_params(params)
        } else {
            config
        })
        .unwrap();
        if door == "setter" {
            env.set_params(params).unwrap();
        }
        if door == "reset" {
            env.reset_with(ResetOptions::new().with_info(BTreeMap::from([(
                "params".to_owned(),
                InfoValue::Map(BTreeMap::from([(
                    "reset_bound".to_owned(),
                    InfoValue::F64(0.0),
                )])),
            )])))
            .unwrap();
        } else {
            env.reset().unwrap();
        }
        assert_eq!(
            env.state().unwrap(),
            gymnasium_envs::AcrobotState::new(0.0, 0.0, 0.0, 0.0)
        );
        env.set_params(AcrobotParams::default()).unwrap();
        let mut control = AcrobotEnv::new(AcrobotConfig::default().with_seed(7)).unwrap();
        assert_eq!(
            env.reset().unwrap().observation,
            control.reset().unwrap().observation
        );
    }
}

#[test]
fn acrobot_rejects_nonfinite_integration_without_changing_state() {
    use gymnasium_core::GymnasiumError;
    use gymnasium_envs::{AcrobotConfig, AcrobotEnv, AcrobotState};

    let unstable = AcrobotParams {
        link_mass_1: 1e-6,
        link_mass_2: 1e6,
        link_length_1: 1e6,
        link_com_pos_1: 1e-6,
        link_com_pos_2: 1e6,
        link_moi: 1e-6,
        ..AcrobotParams::default()
    };
    for (params, initial) in [
        (
            AcrobotParams::default(),
            AcrobotState::new(f64::MAX, f64::MAX, 0.0, 0.0),
        ),
        (unstable, AcrobotState::new(0.0, 0.0, 0.0, 0.0)),
    ] {
        params.validate().unwrap();
        AcrobotParams::schema()
            .check_values(&params.to_values())
            .unwrap();
        let mut env = AcrobotEnv::new(
            AcrobotConfig::default()
                .with_params(params)
                .with_initial_state(initial),
        )
        .unwrap();
        env.reset().unwrap();
        let before = env.state();
        for _ in 0..2 {
            let error = env
                .step(AcrobotEnv::action(1).unwrap())
                .expect_err("non-finite integration must fail");
            assert!(
                matches!(error, GymnasiumError::EnvLifecycleError(_)),
                "{error}"
            );
            assert_eq!(env.state(), before);
        }
        env.set_params(AcrobotParams::default()).unwrap();
        env.reset_with(ResetOptions::new().with_info(BTreeMap::from([(
            "initial_state".to_owned(),
            InfoValue::List(vec![InfoValue::F64(0.0); 4]),
        )])))
        .unwrap();
        assert!(
            env.step(AcrobotEnv::action(1).unwrap())
                .unwrap()
                .observation
                .iter()
                .all(|x| x.is_finite())
        );
    }
}

fn torque(value: f32) -> ContinuousAction {
    PendulumEnv::action(value).unwrap()
}

#[test]
fn pendulum_conforms_to_the_parameter_contract() {
    let mut env = env();
    env.reset().unwrap();
    let report =
        gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
    assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
}

#[test]
fn a_parameter_write_leaves_the_reset_stream_untouched() {
    let mut env = env();
    let mut perturbation = PendulumParams::defaults();
    perturbation.gravity = 3.0;
    let report = gymnasium_core::check_params_reset_stability(
        &mut env,
        CheckOptions::warning().with_seed(11),
        perturbation,
    )
    .unwrap();
    assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
}

/// Changing gravity mid-episode changes the very next transition and nothing before it.
#[test]
fn a_between_step_parameter_change_takes_effect_on_the_next_step() {
    let mut baseline = env();
    let mut retargeted = env();

    let first_baseline = baseline
        .reset_with(ResetOptions::new().with_seed(3))
        .unwrap();
    let first_retargeted = retargeted
        .reset_with(ResetOptions::new().with_seed(3))
        .unwrap();
    assert_eq!(
        first_baseline.observation.as_slice().unwrap(),
        first_retargeted.observation.as_slice().unwrap(),
        "the two environments must start identically"
    );

    // One shared step, so the states are still equal when the write lands.
    let before_baseline = baseline.step(torque(0.5)).unwrap();
    let before_retargeted = retargeted.step(torque(0.5)).unwrap();
    assert_eq!(
        before_baseline.observation.as_slice().unwrap(),
        before_retargeted.observation.as_slice().unwrap()
    );

    retargeted
        .set_params_map(&BTreeMap::from([("g".to_string(), InfoValue::F64(1.0))]))
        .unwrap();
    assert_eq!(retargeted.params().gravity, 1.0);

    let after_baseline = baseline.step(torque(0.5)).unwrap();
    let after_retargeted = retargeted.step(torque(0.5)).unwrap();
    assert_ne!(
        after_baseline.observation.as_slice().unwrap(),
        after_retargeted.observation.as_slice().unwrap(),
        "a gravity change must alter the next transition"
    );
}

#[test]
fn parameters_are_sticky_across_resets() {
    let mut env = env();
    env.set_params_map(&BTreeMap::from([(
        "gravity".to_string(),
        InfoValue::F64(2.5),
    )]))
    .unwrap();

    for _ in 0..3 {
        env.reset_with(ResetOptions::new().with_seed(1)).unwrap();
        assert_eq!(
            env.params().gravity,
            2.5,
            "a reset must not restore default parameters"
        );
    }
}

/// A pinned initial state must consume no draw, or replaying a recorded level would desynchronise
/// every later draw in the episode.
#[test]
fn a_pinned_initial_state_consumes_no_random_draw() {
    let pinned = ResetOptions::new().with_seed(5).with_info(BTreeMap::from([(
        "initial_state".to_string(),
        InfoValue::List(vec![InfoValue::F64(0.25), InfoValue::F64(-0.5)]),
    )]));

    let mut pinned_env = env();
    let reset = pinned_env.reset_with(pinned).unwrap();
    let observation = reset.observation.as_slice().unwrap().to_vec();
    assert!((observation[0] - 0.25_f32.cos()).abs() < 1e-6);
    assert!((observation[2] - (-0.5)).abs() < 1e-6);

    // The next draw after a pinned reset must equal the FIRST draw of a freshly seeded episode,
    // which is only true if the pinned reset drew nothing.
    let after_pinned = pinned_env
        .reset_with(ResetOptions::new().with_info(BTreeMap::new()))
        .unwrap();

    let mut fresh_env = env();
    let first_seeded_draw = fresh_env
        .reset_with(ResetOptions::new().with_seed(5))
        .unwrap();
    assert_eq!(
        after_pinned.observation.as_slice().unwrap(),
        first_seeded_draw.observation.as_slice().unwrap(),
        "a pinned reset must leave the random stream where the seed put it, so the next draw is \
         the stream's first"
    );
}

#[test]
fn reset_options_apply_parameters_before_the_state_is_drawn() {
    let mut env = env();
    let reset = env
        .reset_with(ResetOptions::new().with_seed(9).with_info(BTreeMap::from([(
            "params".to_string(),
            InfoValue::Map(BTreeMap::from([(
                "reset_thetadot_bound".to_string(),
                InfoValue::F64(0.001),
            )])),
        )])))
        .unwrap();

    // If the parameters were applied after the draw, the velocity would come from the default
    // bound of 1.0 and would almost surely exceed this.
    let thetadot = reset.observation.as_slice().unwrap()[2];
    assert!(
        thetadot.abs() <= 0.001,
        "reset parameters must apply before the draw, got thetadot={thetadot}"
    );
}

#[test]
fn a_default_reset_records_no_parameter_provenance() {
    let mut env = env();
    let reset = env.reset_with(ResetOptions::new().with_seed(2)).unwrap();
    assert!(
        reset.info.is_empty(),
        "a default environment must record exactly what it recorded before parameters existed: {:?}",
        reset.info
    );
}

#[test]
fn a_non_default_reset_records_only_what_differs_and_echoes_the_tag() {
    let mut env =
        PendulumEnv::new(PendulumConfig::default().with_seed(2).with_gravity(4.0)).unwrap();
    let reset = env
        .reset_with(ResetOptions::new().with_info(BTreeMap::from([(
            "tag".to_string(),
            InfoValue::String("level-7".to_string()),
        )])))
        .unwrap();

    let Some(InfoValue::Map(params)) = reset.info.get("params") else {
        panic!("expected parameter provenance, got {:?}", reset.info);
    };
    assert_eq!(
        params.keys().collect::<Vec<_>>(),
        vec!["gravity"],
        "only the fields that differ from the defaults are recorded"
    );
    assert_eq!(params.get("gravity"), Some(&InfoValue::F64(4.0)));
    assert_eq!(
        reset.info.get("tag"),
        Some(&InfoValue::String("level-7".to_string()))
    );
}

#[test]
fn static_parameters_are_refused_after_construction() {
    let mut env = env();
    let mut params = *env.params();
    params.max_torque = 4.0;
    let error = env.set_params(params).unwrap_err().to_string();
    assert!(error.contains("static"), "{error}");
    assert_eq!(env.params().max_torque, 2.0);

    assert!(
        env.set_params_map(&BTreeMap::from([(
            "max_torque".to_string(),
            InfoValue::F64(4.0)
        )]))
        .is_err()
    );
}

#[test]
fn an_out_of_domain_parameter_is_rejected_and_never_clamped() {
    let mut env = env();
    let error = env
        .set_params_map(&BTreeMap::from([(
            "mass".to_string(),
            InfoValue::F64(-1.0),
        )]))
        .unwrap_err()
        .to_string();
    assert!(error.contains("domain"), "{error}");
    assert_eq!(env.params().mass, 1.0, "a rejected write changes nothing");
}

#[test]
fn an_unknown_reset_parameter_is_rejected_rather_than_ignored() {
    let mut env = env();
    let outcome = env.reset_with(ResetOptions::new().with_info(BTreeMap::from([(
        "params".to_string(),
        InfoValue::Map(BTreeMap::from([(
            "friction".to_string(),
            InfoValue::F64(0.1),
        )])),
    )])));
    let error = match outcome {
        Ok(_) => panic!("an unknown parameter must be rejected, not ignored"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("unknown parameter `friction`"), "{error}");
}

mod mountain_car_continuous {
    use super::*;
    use gymnasium_envs::classic_control::mountain_car_continuous_params::MountainCarContinuousParams;
    use gymnasium_envs::{MountainCarContinuousConfig, MountainCarContinuousEnv};

    fn env() -> MountainCarContinuousEnv {
        MountainCarContinuousEnv::new(MountainCarContinuousConfig::default().with_seed(4)).unwrap()
    }

    #[test]
    fn it_conforms_to_the_parameter_contract() {
        let mut env = env();
        env.reset().unwrap();
        let report =
            gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    #[test]
    fn a_parameter_write_leaves_the_reset_stream_untouched() {
        let mut env = env();
        let mut perturbation = MountainCarContinuousParams::defaults();
        perturbation.power = 0.003;
        let report = gymnasium_core::check_params_reset_stability(
            &mut env,
            CheckOptions::warning().with_seed(13),
            perturbation,
        )
        .unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    /// Moving the goal is the curriculum knob this environment exists to offer, so it must change
    /// termination without touching either published space.
    #[test]
    fn moving_the_goal_changes_termination_and_no_space() {
        let mut env = env();
        let observation_space_before = format!("{:?}", Env::observation_space(&env));
        let action_space_before = format!("{:?}", Env::action_space(&env));

        // The goal test has to move BOTH knobs: the car starts at rest and the first step gives
        // it a negative velocity, so a goal position alone would still fail the velocity clause.
        env.set_params_map(&BTreeMap::from([
            ("goal_position".to_string(), InfoValue::F64(-1.2)),
            ("goal_velocity".to_string(), InfoValue::F64(-0.07)),
        ]))
        .unwrap();

        assert_eq!(
            observation_space_before,
            format!("{:?}", Env::observation_space(&env))
        );
        assert_eq!(
            action_space_before,
            format!("{:?}", Env::action_space(&env))
        );

        // With the goal moved behind the start, the very first step terminates.
        env.reset_with(ResetOptions::new().with_seed(1)).unwrap();
        let step = env
            .step(MountainCarContinuousEnv::action(0.0).unwrap())
            .unwrap();
        assert!(
            step.terminated,
            "a goal that every reachable state satisfies must terminate immediately"
        );
    }

    #[test]
    fn an_inverted_reset_range_is_refused_at_the_door() {
        let mut env = env();
        let error = env
            .set_params_map(&BTreeMap::from([(
                "reset_low".to_string(),
                InfoValue::F64(-0.1),
            )]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("strictly below"), "{error}");
        assert_eq!(
            env.params().reset_low,
            -0.6,
            "a rejected write changes nothing"
        );
    }

    #[test]
    fn space_bounds_are_refused_after_construction() {
        let mut env = env();
        let mut params = *env.params();
        params.max_speed = 0.1;
        let error = env.set_params(params).unwrap_err().to_string();
        assert!(error.contains("static"), "{error}");
        assert_eq!(env.params().max_speed, 0.07);
    }
}

mod cart_pole {
    use super::*;
    use gymnasium_envs::classic_control::cart_pole_params::CartPoleParams;
    use gymnasium_envs::{CartPoleConfig, CartPoleEnv};

    fn env() -> CartPoleEnv {
        CartPoleEnv::new(CartPoleConfig::default().with_seed(21)).unwrap()
    }

    #[test]
    fn it_conforms_to_the_parameter_contract() {
        let mut env = env();
        env.reset().unwrap();
        let report =
            gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    /// Extreme accepted parameters can drive the f64 state past the f32 range. The step must
    /// refuse that state rather than publish an infinite f32 observation.
    #[test]
    fn a_state_beyond_the_f32_range_is_refused_instead_of_published() {
        use gymnasium_core::TensorLike;

        let mut params = CartPoleParams::defaults();
        params.tau = 1.0;
        params.force_mag = 1e6;
        params.mass_cart = 1e-6;
        params.mass_pole = 1e-6;
        params.length = 1e-6;
        let mut env =
            CartPoleEnv::new(CartPoleConfig::default().with_seed(21).with_params(params)).unwrap();
        env.reset().unwrap();

        let mut refused = false;
        for _ in 0..8 {
            if let Ok(step) = env.step(CartPoleEnv::action(1).unwrap()) {
                assert!(
                    step.observation
                        .to_vec()
                        .unwrap()
                        .iter()
                        .all(|value| value.is_finite()),
                    "published a non-finite observation"
                );
            } else {
                refused = true;
                break;
            }
        }
        assert!(refused, "the runaway state was never refused");
    }

    #[test]
    fn a_parameter_write_leaves_the_reset_stream_untouched() {
        let mut env = env();
        let mut perturbation = CartPoleParams::defaults();
        perturbation.mass_pole = 0.3;
        let report = gymnasium_core::check_params_reset_stability(
            &mut env,
            CheckOptions::warning().with_seed(17),
            perturbation,
        )
        .unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    /// The reward variant is the one boolean field in the workspace, so it pins the exactness rule
    /// the map codec applies to non-`F64` kinds.
    #[test]
    fn the_boolean_reward_variant_travels_through_the_map_codec() {
        let mut env = env();
        assert!(!env.params().sutton_barto_reward);

        env.set_params_map(&BTreeMap::from([(
            "sutton_barto_reward".to_string(),
            InfoValue::Bool(true),
        )]))
        .unwrap();
        assert!(env.params().sutton_barto_reward);

        // An optimiser that only speaks `f64` needs no shim, provided the value is exact.
        env.set_params_map(&BTreeMap::from([(
            "sutton_barto_reward".to_string(),
            InfoValue::F64(0.0),
        )]))
        .unwrap();
        assert!(!env.params().sutton_barto_reward);

        let error = env
            .set_params_map(&BTreeMap::from([(
                "sutton_barto_reward".to_string(),
                InfoValue::F64(0.5),
            )]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("bool"), "{error}");
    }

    /// The reward variant changes what a terminated step pays, and nothing else.
    #[test]
    fn the_reward_variant_changes_the_terminating_reward() {
        let mut env = env();
        env.set_params_map(&BTreeMap::from([
            ("sutton_barto_reward".to_string(), InfoValue::Bool(true)),
            // A threshold this tight terminates on the first step from any legal reset.
            ("force_mag".to_string(), InfoValue::F64(600.0)),
        ]))
        .unwrap();
        env.reset_with(ResetOptions::new().with_seed(3)).unwrap();

        let mut step = env.step(CartPoleEnv::action(1).unwrap()).unwrap();
        let mut guard = 0;
        while !step.terminated && guard < 50 {
            step = env.step(CartPoleEnv::action(1).unwrap()).unwrap();
            guard += 1;
        }
        assert!(step.terminated, "the episode must terminate to be scored");
        assert_eq!(
            step.reward, -1.0,
            "the Sutton and Barto variant pays -1 on termination and 0 elsewhere"
        );
    }

    #[test]
    fn space_defining_parameters_are_refused_after_construction() {
        let mut env = env();
        let mut params = *env.params();
        params.x_threshold = 1.0;
        let error = env.set_params(params).unwrap_err().to_string();
        assert!(error.contains("static"), "{error}");
        assert_eq!(env.params().x_threshold, 2.4);
    }
}

mod mountain_car {
    use super::*;
    use gymnasium_envs::classic_control::mountain_car_params::MountainCarParams;
    use gymnasium_envs::{MountainCarConfig, MountainCarEnv};

    fn env() -> MountainCarEnv {
        MountainCarEnv::new(MountainCarConfig::default().with_seed(23)).unwrap()
    }

    #[test]
    fn it_conforms_to_the_parameter_contract() {
        let mut env = env();
        env.reset().unwrap();
        let report =
            gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    #[test]
    fn a_parameter_write_leaves_the_reset_stream_untouched() {
        let mut env = env();
        let mut perturbation = MountainCarParams::defaults();
        perturbation.force = 0.002;
        let report = gymnasium_core::check_params_reset_stability(
            &mut env,
            CheckOptions::warning().with_seed(19),
            perturbation,
        )
        .unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    /// Moving the goal behind the start is the curriculum knob, and it must move no space.
    #[test]
    fn moving_the_goal_changes_termination_and_no_space() {
        let mut env = env();
        let observation_space_before = format!("{:?}", Env::observation_space(&env));
        let action_space_before = format!("{:?}", Env::action_space(&env));

        env.set_params_map(&BTreeMap::from([
            ("goal_position".to_string(), InfoValue::F64(-1.2)),
            ("goal_velocity".to_string(), InfoValue::F64(-0.07)),
        ]))
        .unwrap();

        assert_eq!(
            observation_space_before,
            format!("{:?}", Env::observation_space(&env))
        );
        assert_eq!(
            action_space_before,
            format!("{:?}", Env::action_space(&env))
        );

        env.reset_with(ResetOptions::new().with_seed(1)).unwrap();
        let step = env.step(MountainCarEnv::action(0).unwrap()).unwrap();
        assert!(
            step.terminated,
            "a goal every reachable state satisfies must terminate immediately"
        );
    }

    #[test]
    fn space_bounds_are_refused_after_construction() {
        let mut env = env();
        let mut params = *env.params();
        params.max_position = 1.0;
        let error = env.set_params(params).unwrap_err().to_string();
        assert!(error.contains("static"), "{error}");
        assert_eq!(env.params().max_position, 0.6);
    }
}

mod point_mass {
    use super::*;
    use gymnasium_envs::classic_control::point_mass_params::PointMassParams;
    use gymnasium_envs::{PointMassConfig, PointMassEnv};

    fn env() -> PointMassEnv {
        PointMassEnv::new(PointMassConfig::default().with_seed(29)).unwrap()
    }

    #[test]
    fn it_conforms_to_the_parameter_contract() {
        let mut env = env();
        env.reset().unwrap();
        let report =
            gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    #[test]
    fn a_parameter_write_leaves_the_reset_stream_untouched() {
        let mut env = env();
        let mut perturbation = PointMassParams::defaults();
        perturbation.drag = 0.2;
        let report = gymnasium_core::check_params_reset_stability(
            &mut env,
            CheckOptions::warning().with_seed(31),
            perturbation,
        )
        .unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    /// Drag is the dynamics knob a randomization loop reaches for, and it must bite immediately.
    #[test]
    fn a_drag_change_takes_effect_on_the_next_step() {
        let mut baseline = env();
        let mut retargeted = env();
        baseline
            .reset_with(ResetOptions::new().with_seed(5))
            .unwrap();
        retargeted
            .reset_with(ResetOptions::new().with_seed(5))
            .unwrap();

        retargeted
            .set_params_map(&BTreeMap::from([("drag".to_string(), InfoValue::F64(0.9))]))
            .unwrap();

        // Drag acts on velocity, and both start at rest, so the first step is identical by
        // construction: the difference appears on the second.
        baseline
            .step(PointMassEnv::action(1.0, 0.0).unwrap())
            .unwrap();
        retargeted
            .step(PointMassEnv::action(1.0, 0.0).unwrap())
            .unwrap();
        let a = baseline
            .step(PointMassEnv::action(1.0, 0.0).unwrap())
            .unwrap();
        let b = retargeted
            .step(PointMassEnv::action(1.0, 0.0).unwrap())
            .unwrap();
        assert_ne!(
            a.observation.as_slice().unwrap(),
            b.observation.as_slice().unwrap(),
            "a drag change must alter the transition that follows it"
        );
    }

    #[test]
    fn space_defining_parameters_are_refused_after_construction() {
        let mut env = env();
        let mut params = *env.params();
        params.action_high_x = 2.0;
        let error = env.set_params(params).unwrap_err().to_string();
        assert!(error.contains("static"), "{error}");
        assert_eq!(env.params().action_high_x, 1.0);
    }
}

mod acrobot {
    use super::*;
    use gymnasium_envs::{AcrobotConfig, AcrobotEnv};

    fn env() -> AcrobotEnv {
        AcrobotEnv::new(AcrobotConfig::default().with_seed(37)).unwrap()
    }

    #[test]
    fn it_conforms_to_the_parameter_contract() {
        let mut env = env();
        env.reset().unwrap();
        let report =
            gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    #[test]
    fn a_parameter_write_leaves_the_reset_stream_untouched() {
        let mut env = env();
        let mut perturbation = AcrobotParams::defaults();
        perturbation.link_mass_2 = 1.5;
        let report = gymnasium_core::check_params_reset_stability(
            &mut env,
            CheckOptions::warning().with_seed(41),
            perturbation,
        )
        .unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    /// Acrobot's state has four values while its observation has six, so check pinned states in
    /// state coordinates and verify pinning consumes no random draw.
    #[test]
    fn a_pinned_initial_state_is_installed_exactly_and_consumes_no_draw() {
        let mut env = env();
        let reset = env
            .reset_with(
                ResetOptions::new()
                    .with_seed(43)
                    .with_info(BTreeMap::from([(
                        "initial_state".to_string(),
                        InfoValue::List(vec![
                            InfoValue::F64(0.3),
                            InfoValue::F64(-0.2),
                            InfoValue::F64(0.5),
                            InfoValue::F64(-0.4),
                        ]),
                    )])),
            )
            .unwrap();

        let observation = reset.observation.as_slice().unwrap().to_vec();
        assert!((observation[0] - 0.3_f32.cos()).abs() < 1e-6);
        assert!((observation[1] - 0.3_f32.sin()).abs() < 1e-6);
        assert!((observation[4] - 0.5).abs() < 1e-6);
        assert!((observation[5] - (-0.4)).abs() < 1e-6);

        let after_pinned = env
            .reset_with(ResetOptions::new().with_info(BTreeMap::new()))
            .unwrap();
        let mut fresh = AcrobotEnv::new(AcrobotConfig::default().with_seed(37)).unwrap();
        let first_seeded_draw = fresh.reset_with(ResetOptions::new().with_seed(43)).unwrap();
        assert_eq!(
            after_pinned.observation.as_slice().unwrap(),
            first_seeded_draw.observation.as_slice().unwrap(),
            "a pinned reset must leave the random stream where the seed put it"
        );
    }

    #[test]
    fn a_pinned_state_outside_the_velocity_limits_is_refused() {
        let mut env = env();
        let outcome = env.reset_with(ResetOptions::new().with_info(BTreeMap::from([(
            "initial_state".to_string(),
            InfoValue::List(vec![
                InfoValue::F64(0.0),
                InfoValue::F64(0.0),
                InfoValue::F64(1.0e3),
                InfoValue::F64(0.0),
            ]),
        )])));
        let error = match outcome {
            Ok(_) => panic!("a velocity outside the observation space must be refused"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("dtheta1"), "{error}");
    }

    #[test]
    fn a_pinned_state_with_nonfinite_angles_is_refused() {
        let mut env = env();
        env.reset().unwrap();
        let previous = env.state();

        for (theta1, theta2, field) in [(f64::NAN, 0.0, "theta1"), (0.0, f64::INFINITY, "theta2")] {
            let outcome = env.reset_with(ResetOptions::new().with_info(BTreeMap::from([(
                "initial_state".to_string(),
                InfoValue::List(vec![
                    InfoValue::F64(theta1),
                    InfoValue::F64(theta2),
                    InfoValue::F64(0.0),
                    InfoValue::F64(0.0),
                ]),
            )])));
            let error = match outcome {
                Ok(_) => panic!("a non-finite {field} must be refused"),
                Err(error) => error.to_string(),
            };
            assert!(error.contains(field), "{error}");
            assert_eq!(env.state(), previous, "a rejected pin changes no state");
        }
    }

    #[test]
    fn an_invalid_reset_candidate_does_not_commit_seed_or_parameters() {
        let mut subject = env();
        let mut reference = env();
        subject
            .reset_with(ResetOptions::new().with_seed(11))
            .unwrap();
        reference
            .reset_with(ResetOptions::new().with_seed(11))
            .unwrap();
        let previous_state = subject.state();

        let error =
            match subject.reset_with(ResetOptions::new().with_seed(99).with_info(BTreeMap::from([
                (
                    "params".to_string(),
                    InfoValue::Map(BTreeMap::from([(
                        "torque_magnitude".to_string(),
                        InfoValue::F64(5.0),
                    )])),
                ),
                (
                    "initial_state".to_string(),
                    InfoValue::List(vec![
                        InfoValue::F64(f64::NAN),
                        InfoValue::F64(0.0),
                        InfoValue::F64(0.0),
                        InfoValue::F64(0.0),
                    ]),
                ),
            ]))) {
                Ok(_) => panic!("an invalid reset candidate must be refused"),
                Err(error) => error.to_string(),
            };
        assert!(error.contains("theta1"), "{error}");
        assert_eq!(subject.state(), previous_state);
        assert_eq!(subject.params().torque_magnitude, 1.0);

        let next = subject.reset().unwrap();
        let expected = reference.reset().unwrap();
        assert_eq!(next.observation, expected.observation);
        assert_eq!(next.info, expected.info);
    }

    #[test]
    fn space_defining_parameters_are_refused_after_construction() {
        let mut env = env();
        let mut params = *env.params();
        params.max_vel_1 = 1.0;
        let error = env.set_params(params).unwrap_err().to_string();
        assert!(error.contains("static"), "{error}");
        assert_eq!(env.params().max_vel_1, 4.0 * f64_consts::PI);
    }

    /// The torque behind each discrete action is a dynamics knob, not a space: the action space
    /// stays `{0, 1, 2}` however hard the actuator pushes, so a randomization loop may write it.
    #[test]
    fn the_torque_magnitude_is_writable_and_changes_the_next_transition() {
        let mut baseline = env();
        let mut retargeted = env();
        baseline
            .reset_with(ResetOptions::new().with_seed(47))
            .unwrap();
        retargeted
            .reset_with(ResetOptions::new().with_seed(47))
            .unwrap();

        let action_space_before = format!("{:?}", Env::action_space(&retargeted));
        retargeted
            .set_params_map(&BTreeMap::from([(
                "torque_magnitude".to_string(),
                InfoValue::F64(5.0),
            )]))
            .unwrap();
        assert_eq!(
            action_space_before,
            format!("{:?}", Env::action_space(&retargeted))
        );

        let a = baseline.step(AcrobotEnv::action(2).unwrap()).unwrap();
        let b = retargeted.step(AcrobotEnv::action(2).unwrap()).unwrap();
        assert_ne!(
            a.observation.as_slice().unwrap(),
            b.observation.as_slice().unwrap(),
            "a stronger actuator must change the next transition"
        );
    }
}

mod flappy {
    use super::*;
    use gymnasium_envs::classic_control::flappy_params::FlappyParams;
    use gymnasium_envs::{FlappyConfig, FlappyEnv};

    fn env() -> FlappyEnv {
        FlappyEnv::new(FlappyConfig::default().with_seed(53)).unwrap()
    }

    fn act(action: usize) -> DiscreteAction {
        FlappyEnv::action(action).unwrap()
    }

    #[test]
    fn it_conforms_to_the_parameter_contract() {
        let mut env = env();
        env.reset().unwrap();
        let report =
            gymnasium_core::check_parameterized_env(&mut env, CheckOptions::warning()).unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    /// The perturbation narrows the gap draw itself, so a write that leaked into the reset stream
    /// would show up as a different gap in the continuation.
    #[test]
    fn a_parameter_write_leaves_the_reset_stream_untouched() {
        let mut env = env();
        let mut perturbation = FlappyParams::defaults();
        perturbation.gap_draw_span = 6.0;
        let report = gymnasium_core::check_params_reset_stability(
            &mut env,
            CheckOptions::warning().with_seed(59),
            perturbation,
        )
        .unwrap();
        assert!(report.is_ok(), "unexpected issues: {:?}", report.issues());
    }

    /// Gravity and scroll speed accrue from the next step, and the flap velocity is assigned by
    /// the next flap; nothing already integrated moves.
    #[test]
    fn a_between_step_parameter_change_takes_effect_on_the_next_step() {
        let mut baseline = env();
        let mut retargeted = env();
        baseline
            .reset_with(ResetOptions::new().with_seed(61))
            .unwrap();
        retargeted
            .reset_with(ResetOptions::new().with_seed(61))
            .unwrap();

        // One shared glide, so the states are still equal when the write lands.
        baseline.step(act(0)).unwrap();
        retargeted.step(act(0)).unwrap();
        let shared = retargeted.state().unwrap();
        assert_eq!(baseline.state().unwrap(), shared);

        retargeted
            .set_params_map(&BTreeMap::from([
                ("g".to_string(), InfoValue::F64(1.5)),
                ("scroll_speed".to_string(), InfoValue::F64(2.0)),
            ]))
            .unwrap();
        assert_eq!(
            retargeted.state().unwrap(),
            shared,
            "a write must not move the state already integrated"
        );

        let glide_baseline = baseline.step(act(0)).unwrap();
        let glide_retargeted = retargeted.step(act(0)).unwrap();
        let next = retargeted.state().unwrap();
        assert_eq!(next.bird_vy, shared.bird_vy + 1.5);
        assert_eq!(next.bird_y, shared.bird_y + shared.bird_vy + 1.5);
        assert_eq!(next.pipe_x, shared.pipe_x - 2.0);
        assert_eq!(next.gap_y, shared.gap_y, "no respawn is due yet");
        assert_eq!(
            baseline.state().unwrap().pipe_x,
            shared.pipe_x - 1.0,
            "the baseline keeps the default scroll speed"
        );
        assert_ne!(
            glide_baseline.observation.as_slice().unwrap(),
            glide_retargeted.observation.as_slice().unwrap(),
            "stronger gravity and a faster scroll must change the next frame"
        );

        retargeted
            .set_params_map(&BTreeMap::from([(
                "flap_velocity".to_string(),
                InfoValue::F64(-3.5),
            )]))
            .unwrap();
        baseline.step(act(1)).unwrap();
        retargeted.step(act(1)).unwrap();
        assert_eq!(baseline.state().unwrap().bird_vy, -2.0);
        assert_eq!(
            retargeted.state().unwrap().bird_vy,
            -3.5,
            "a flap assigns the new velocity rather than accumulating it"
        );
    }

    /// No per-field domain can see that `gap_draw_low + gap_draw_span` leaves the frame, so the
    /// cross-field check is the only thing standing between the write and an unsolvable level.
    /// `set_params_map` and `reset_with` must reject it before changing parameters or state.
    #[test]
    fn a_gap_draw_leaving_the_frame_is_refused_at_both_doors_without_changing_state() {
        let mut env = env();
        env.reset_with(ResetOptions::new().with_seed(67)).unwrap();
        env.step(act(0)).unwrap();
        let state = env.state();
        let params = *env.params();

        // Each field is inside its own domain; only their sum is outside the frame.
        let out_of_frame = BTreeMap::from([
            ("gap_draw_low".to_string(), InfoValue::F64(10.0)),
            ("gap_draw_span".to_string(), InfoValue::F64(8.0)),
        ]);
        let error = env.set_params_map(&out_of_frame).unwrap_err().to_string();
        assert!(error.contains("gap_draw_low"), "{error}");
        assert!(error.contains("outside the 16-unit frame"), "{error}");
        assert_eq!(*env.params(), params, "a rejected write changes nothing");
        assert_eq!(
            env.state(),
            state,
            "a rejected write leaves the state alone"
        );

        let outcome = env.reset_with(ResetOptions::new().with_seed(71).with_info(BTreeMap::from(
            [("params".to_string(), InfoValue::Map(out_of_frame))],
        )));
        let error = match outcome {
            Ok(_) => panic!("a reset carrying an unsolvable gap draw must be refused"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("outside the 16-unit frame"), "{error}");
        assert_eq!(*env.params(), params, "a rejected reset publishes nothing");
        assert_eq!(env.state(), state, "a rejected reset installs no state");
    }
}

#[test]
fn pendulum_custom_static_bounds_match_spaces_and_initial_state() {
    use gymnasium_core::Space;
    use gymnasium_envs::PendulumState;
    for (speed, torque_limit, velocity) in [(16.0, 4.0, 12.0), (2.0, 1.0, 1.5)] {
        let params = PendulumParams {
            max_speed: speed,
            max_torque: torque_limit,
            dt: 0.1,
            ..PendulumParams::defaults()
        };
        let mut env = PendulumEnv::new(
            PendulumConfig::default()
                .with_params(params)
                .with_initial_state(PendulumState::new(0.0, velocity)),
        )
        .unwrap();
        let reset = env.reset().unwrap();
        assert!(env.observation_space().contains(&reset.observation));
        assert_eq!(env.render_fps(), Some(10));
        assert!(
            env.action_space()
                .contains(&torque(torque_limit as f32 * 0.9))
        );
        assert!(
            !env.action_space()
                .contains(&torque(torque_limit as f32 * 1.1))
        );
        assert!(
            PendulumEnv::new(
                PendulumConfig::default()
                    .with_params(params)
                    .with_initial_state(PendulumState::new(0.0, speed + 0.1))
            )
            .is_err()
        );
    }
    assert_eq!(
        PendulumEnv::spec().unwrap().decision_interval(),
        Some(Duration::from_millis(50)),
        "registered EnvSpec keeps the type-level default interval"
    );
}

#[test]
fn finite_out_of_space_actions_clip_dynamics_and_only_reference_rows_price_the_raw_action() {
    use gymnasium_core::Space;
    use gymnasium_envs::{
        MountainCarContinuousConfig, MountainCarContinuousEnv, MountainCarContinuousState,
        PointMassConfig, PointMassEnv, PointMassState,
    };

    // Gymnasium clips the action before dynamics but computes MountainCarContinuous's penalty
    // from the raw action. The native reward is f32, so a finite f32::MAX penalty is finite in
    // the f64 calculation and narrows to -infinity at the public reward boundary.
    let initial_car = MountainCarContinuousState::new(-0.5, 0.0);
    let mut extreme_car = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default().with_initial_state(initial_car),
    )
    .unwrap();
    let mut clipped_car = MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default().with_initial_state(initial_car),
    )
    .unwrap();
    extreme_car.reset().unwrap();
    clipped_car.reset().unwrap();
    let extreme = extreme_car
        .step(MountainCarContinuousEnv::action(f32::MAX).unwrap())
        .unwrap();
    let clipped = clipped_car
        .step(MountainCarContinuousEnv::action(1.0).unwrap())
        .unwrap();
    assert_eq!(extreme_car.state(), clipped_car.state());
    assert_eq!(extreme.observation, clipped.observation);
    assert!(extreme.reward.is_infinite() && extreme.reward.is_sign_negative());
    assert!(
        extreme_car
            .observation_space()
            .contains(&extreme.observation)
    );

    // PointMass is a native task with no reference to reproduce: the whole step, its penalty
    // included, sees the per-dimension clipped action, so an extreme action matches the
    // corresponding in-space one exactly.
    let initial_point = PointMassState::new(0.0, 0.0, 0.0, 0.0);
    let mut extreme_point =
        PointMassEnv::new(PointMassConfig::default().with_initial_state(initial_point)).unwrap();
    let mut clipped_point =
        PointMassEnv::new(PointMassConfig::default().with_initial_state(initial_point)).unwrap();
    extreme_point.reset().unwrap();
    clipped_point.reset().unwrap();
    let extreme = extreme_point
        .step(PointMassEnv::action(f32::MAX, f32::MIN).unwrap())
        .unwrap();
    let clipped = clipped_point
        .step(PointMassEnv::action(1.0, -2.0).unwrap())
        .unwrap();
    assert_eq!(extreme_point.state(), clipped_point.state());
    assert_eq!(extreme.observation, clipped.observation);
    assert_eq!(extreme.reward, clipped.reward);
    assert!(
        extreme_point
            .observation_space()
            .contains(&extreme.observation)
    );
}

#[test]
fn mountain_car_continuous_initial_state_obeys_instance_bounds() {
    use gymnasium_core::Space;
    use gymnasium_envs::classic_control::mountain_car_continuous_params::MountainCarContinuousParams;
    use gymnasium_envs::{
        MountainCarContinuousConfig, MountainCarContinuousEnv, MountainCarContinuousState,
    };
    for speed in [0.05, 0.1] {
        let params = MountainCarContinuousParams {
            max_speed: speed,
            ..MountainCarContinuousParams::defaults()
        };
        assert!(
            MountainCarContinuousEnv::new(
                MountainCarContinuousConfig::default()
                    .with_params(params)
                    .with_initial_state(MountainCarContinuousState::new(-0.5, speed + 0.01))
            )
            .is_err()
        );
        let mut env = MountainCarContinuousEnv::new(
            MountainCarContinuousConfig::default()
                .with_params(params)
                .with_initial_state(MountainCarContinuousState::new(-0.5, speed)),
        )
        .unwrap();
        let reset = env.reset().unwrap();
        assert!(env.observation_space().contains(&reset.observation));
    }
}

#[test]
fn acrobot_extreme_finite_angles_finish_in_bounded_time() {
    use std::process::Command;
    use std::thread;
    use std::time::{Duration, Instant};
    const CHILD: &str = "GYMNASIUM_ACROBOT_EXTREME_CHILD";
    if env::var_os(CHILD).is_some() {
        use gymnasium_envs::{AcrobotConfig, AcrobotEnv, AcrobotState};
        for angle in [f64::MAX, -f64::MAX, 1e20, -1e20] {
            let mut env = AcrobotEnv::new(
                AcrobotConfig::default()
                    .with_initial_state(AcrobotState::new(angle, -angle, 0.0, 0.0)),
            )
            .unwrap();
            env.reset().unwrap();
            let step = env.step(AcrobotEnv::action(1).unwrap()).unwrap();
            assert!(step.observation.iter().all(|value| value.is_finite()));
        }
        return;
    }
    let mut child = Command::new(env::current_exe().expect("resolve the test executable path"))
        .args([
            "--exact",
            "parameters::acrobot_extreme_finite_angles_finish_in_bounded_time",
        ])
        .env(CHILD, "1")
        .spawn()
        .expect("spawn the bounded Acrobot child test");
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(status) = child
            .try_wait()
            .expect("poll the bounded Acrobot child test")
        {
            assert!(status.success());
            break;
        }
        if Instant::now() >= deadline {
            child.kill().expect("stop the timed out Acrobot child test");
            child.wait().expect("reap the timed out Acrobot child test");
            panic!("Acrobot step exceeded five seconds for finite angles");
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn cart_pole_batch_static_rejection_preserves_previous_lanes() {
    use gymnasium_core::{MutationDisposition, SyncVectorEnv, VectorAutoResetMode};
    use gymnasium_envs::{CartPoleConfig, CartPoleEnv};
    let mut vector = SyncVectorEnv::from_envs(
        (0..2)
            .map(|_| CartPoleEnv::new(CartPoleConfig::default()).unwrap())
            .collect(),
        VectorAutoResetMode::SameStep,
    )
    .unwrap();
    let mut first = *vector.worker_params(0).unwrap();
    first.gravity = 4.0;
    let mut second = *vector.worker_params(1).unwrap();
    second.tau = 0.03;
    let error = vector.set_all_params(&[first, second]).unwrap_err();
    assert!(
        matches!(error, gymnasium_core::GymnasiumError::VectorOperationError {
        failed_worker: Some(1), disposition: MutationDisposition::Unchanged, ref committed_workers, ..
    } if committed_workers.is_empty())
    );
    assert_eq!(vector.worker_params(0).unwrap().gravity, 9.8);
    assert_eq!(vector.worker_params(1).unwrap().tau, 0.02);
}
