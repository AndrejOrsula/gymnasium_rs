#![cfg(all(feature = "rapier", target_arch = "wasm32", target_os = "unknown"))]

//! Bounded native CPU environment smoke under Node.js; this is neither browser nor WebGPU
//! evidence. Reproduce with Node 24 and `wasm-bindgen-test-runner 0.2.129`:
//! `env CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=/path/to/wasm-bindgen-test-runner-0.2.129 cargo test --locked --offline -p gymnasium_envs --no-default-features --features ndarray,rapier --target wasm32-unknown-unknown --test native_cpu_wasm`.

use gymnasium_core::{Env, GymnasiumError, InfoValue, ResetOptions, Space};
use gymnasium_envs::{
    CartPoleSwingUpConfig, CartPoleSwingUpEnv, CartPoleSwingUpState, ContinuousAction,
    FrozenLakeConfig, FrozenLakeEnv, FrozenLakeParams, FrozenLakeState, LanderConfig,
    LanderContinuousConfig, LanderContinuousEnv, LanderEnv, LanderState, NativeEnvCatalog,
    NativeEnvConfig, NativeSpaceSchema, NativeVectorEnvConfig, PusherConfig, PusherEnv,
    PusherParams, PusherState, TaxiConfig, TaxiEnv, TaxiState, VectorizationMode,
};
use ndarray::{Array, IxDyn};
use wasm_bindgen_test::wasm_bindgen_test;

const NEW_IDS: [&str; 61] = [
    "rs/toy_text/frozen_lake",
    "rs/toy_text/cliff_walking",
    "rs/toy_text/taxi",
    "rs/toy_text/blackjack",
    "rs/toy_text/grid_world",
    "rs/classic_control/cart_pole_swing_up",
    "rs/classic_control/double_cart_pole",
    "rs/classic_control/ball_beam",
    "rs/classic_control/furuta_pendulum",
    "rs/classic_control/quadrotor_2d",
    "rs/physics/lander",
    "rs/physics/lander_continuous",
    "rs/physics/reacher",
    "rs/physics/pusher",
    "rs/control_suite/cartpole_swingup",
    "rs/physics/half_cheetah",
    "rs/physics/hopper",
    "rs/physics/walker2d",
    "rs/control_suite/cheetah_run",
    "rs/control_suite/walker_walk",
    "rs/control_suite/walker_run",
    "rs/control_suite/finger_spin",
    "rs/control_suite/cartpole_swingup_sparse",
    "rs/control_suite/cartpole_balance",
    "rs/control_suite/cartpole_balance_sparse",
    "rs/physics/inverted_pendulum",
    "rs/physics/inverted_double_pendulum",
    "rs/physics/swimmer",
    "rs/control_suite/walker_stand",
    "rs/control_suite/pendulum_swingup",
    "rs/control_suite/acrobot_swingup",
    "rs/control_suite/acrobot_swingup_sparse",
    "rs/control_suite/reacher_easy",
    "rs/control_suite/reacher_hard",
    "rs/control_suite/point_mass_easy",
    "rs/control_suite/swimmer_swimmer6",
    "rs/control_suite/swimmer_swimmer15",
    "rs/control_suite/cartpole_two_poles",
    "rs/control_suite/cartpole_three_poles",
    "rs/control_suite/hopper_stand",
    "rs/control_suite/hopper_hop",
    "rs/board_games/four_in_a_row",
    "rs/board_games/reversi",
    "rs/combinatorial/tsp",
    "rs/combinatorial/knapsack",
    "rs/board_games/block_tower",
    "rs/arcade/volleyball",
    "rs/arcade/air_hockey",
    "rs/arcade/paddle_ball",
    "rs/maze/beacon",
    "rs/maze/keys",
    "rs/maze/recall",
    "rs/fields/fluid_herding",
    "rs/fields/wildfire",
    "rs/fields/pattern_sculpting",
    "rs/fields/cell_garden",
    "rs/fields/echo_locate",
    "rs/swarm/shepherd",
    "rs/meta/hidden_lander",
    "rs/swarm/flocking",
    "rs/swarm/target_tracking",
];

#[wasm_bindgen_test]
fn all_new_catalog_environments_run_bounded_seeded_cpu_rollouts() {
    let catalog = NativeEnvCatalog::new().expect("native catalog registers");
    let mut case_count = 0;
    let mut total_steps = 0;

    for id in NEW_IDS {
        let descriptor = catalog.descriptor(id).expect("new catalog ID exists");
        let seed = 0x5741_534D;
        let mut left = catalog.make(NativeEnvConfig::new(id).with_seed(seed)).ok();
        let mut right = catalog.make(NativeEnvConfig::new(id).with_seed(seed)).ok();
        let mut left_continuous = catalog
            .make_continuous(NativeEnvConfig::new(id).with_seed(seed))
            .ok();
        let mut right_continuous = catalog
            .make_continuous(NativeEnvConfig::new(id).with_seed(seed))
            .ok();

        let mut case_steps = 0;
        match descriptor.action_schema() {
            NativeSpaceSchema::Discrete { start, n, .. } => {
                let a = left.as_mut().expect("discrete catalog construction");
                let b = right.as_mut().expect("discrete twin construction");
                let reset_a = a
                    .reset_with(ResetOptions::new().with_seed(seed))
                    .expect("seeded reset succeeds");
                let reset_b = b
                    .reset_with(ResetOptions::new().with_seed(seed))
                    .expect("seeded reset succeeds");
                assert_eq!(reset_a.observation, reset_b.observation, "{id} reset twin");
                assert!(
                    a.observation_space().contains(&reset_a.observation),
                    "{id} reset space"
                );
                let mut observation_a = reset_a.observation;
                let mut observation_b = reset_b.observation;

                for index in 0..12 {
                    let action = a
                        .discrete_action(start + index % n)
                        .expect("discrete_action succeeds");
                    assert!(a.action_space().contains(&action), "{id} action space");
                    let step_a = a.step(action.clone()).expect("step succeeds");
                    let step_b = b.step(action).expect("step succeeds");
                    assert_eq!(
                        step_a.observation, step_b.observation,
                        "{id} observation twin"
                    );
                    assert_eq!(step_a.reward, step_b.reward, "{id} reward twin");
                    assert_eq!(
                        step_a.terminated, step_b.terminated,
                        "{id} termination twin"
                    );
                    assert_eq!(step_a.truncated, step_b.truncated, "{id} truncation twin");
                    assert!(step_a.reward.is_finite(), "{id} finite reward");
                    assert!(
                        step_a.observation.iter().all(|value| value.is_finite()),
                        "{id} finite observation"
                    );
                    assert!(
                        a.observation_space().contains(&step_a.observation),
                        "{id} step space"
                    );
                    observation_a = step_a.observation;
                    observation_b = step_b.observation;
                    case_steps += 1;
                    if step_a.terminated || step_a.truncated {
                        break;
                    }
                }
                assert_eq!(observation_a, observation_b, "{id} final observation twin");
            }
            NativeSpaceSchema::Box { shape, .. } => {
                let a = left_continuous
                    .as_mut()
                    .expect("continuous catalog construction");
                let b = right_continuous
                    .as_mut()
                    .expect("continuous twin construction");
                let reset_a = a
                    .reset_with(ResetOptions::new().with_seed(seed))
                    .expect("seeded reset succeeds");
                let reset_b = b
                    .reset_with(ResetOptions::new().with_seed(seed))
                    .expect("seeded reset succeeds");
                assert_eq!(reset_a.observation, reset_b.observation, "{id} reset twin");
                assert!(
                    a.observation_space().contains(&reset_a.observation),
                    "{id} reset space"
                );
                let action: ContinuousAction = Array::zeros(IxDyn(shape));
                assert!(a.action_space().contains(&action), "{id} action space");

                for _ in 0..12 {
                    let step_a = a.step(action.clone()).expect("step succeeds");
                    let step_b = b.step(action.clone()).expect("step succeeds");
                    assert_eq!(
                        step_a.observation, step_b.observation,
                        "{id} observation twin"
                    );
                    assert_eq!(step_a.reward, step_b.reward, "{id} reward twin");
                    assert_eq!(
                        step_a.terminated, step_b.terminated,
                        "{id} termination twin"
                    );
                    assert_eq!(step_a.truncated, step_b.truncated, "{id} truncation twin");
                    assert!(step_a.reward.is_finite(), "{id} finite reward");
                    assert!(
                        step_a.observation.iter().all(|value| value.is_finite()),
                        "{id} finite observation"
                    );
                    assert!(
                        a.observation_space().contains(&step_a.observation),
                        "{id} step space"
                    );
                    case_steps += 1;
                    if step_a.terminated || step_a.truncated {
                        break;
                    }
                }
            }
            _ => panic!("{id} has an unsupported action schema"),
        }
        assert!(case_steps > 0, "{id} must execute a transition");
        total_steps += case_steps;
        case_count += 1;
        println!("WASM_CPU_CASE id={id} steps={case_steps}");
    }

    assert_eq!(
        case_count,
        NEW_IDS.len(),
        "every listed catalog addition ran"
    );
    assert!(
        total_steps >= case_count,
        "nonzero total environment transitions"
    );
    println!("WASM_CPU_TOTAL cases={case_count} steps={total_steps}");
}

#[wasm_bindgen_test]
fn asynchronous_vectors_are_refused_on_wasm32() {
    let catalog = NativeEnvCatalog::new().expect("native catalog constructs");
    for id in ["rs/toy_text/frozen_lake", "rs/physics/lander_continuous"] {
        let cfg =
            NativeVectorEnvConfig::new(id, 2).with_vectorization_mode(VectorizationMode::Async);
        let Err(error) = catalog.make_family_vector(cfg) else {
            panic!("{id}: wasm32 has no worker threads for an asynchronous vector");
        };
        assert!(
            matches!(
                &error,
                GymnasiumError::UnsupportedEnvironmentCapability {
                    environment_id,
                    capability: "asynchronous vectors on wasm32",
                } if environment_id == id
            ),
            "{id}: {error}"
        );
    }
}

#[wasm_bindgen_test]
fn deterministic_toy_and_swing_up_terminal_paths_report_expected_results() {
    let mut lake = FrozenLakeEnv::new(FrozenLakeConfig {
        params: FrozenLakeParams { slippery_rate: 0.0 },
        initial_state: Some(FrozenLakeState::new(14)),
        ..FrozenLakeConfig::default()
    })
    .expect("environment construction succeeds");
    lake.reset().expect("reset succeeds");
    let goal = lake
        .step(FrozenLakeEnv::action(2).expect("action succeeds"))
        .expect("step succeeds");
    assert!(goal.terminated);
    assert!(!goal.truncated);
    assert_eq!(goal.reward, 1.0);
    assert_eq!(lake.state(), Some(FrozenLakeState::new(15)));

    let mut taxi =
        TaxiEnv::new(TaxiConfig::default().with_initial_state(TaxiState::new(4, 3, 4, 3)))
            .expect("environment construction succeeds");
    taxi.reset().expect("reset succeeds");
    let delivered = taxi
        .step(TaxiEnv::action(5).expect("action succeeds"))
        .expect("step succeeds");
    assert!(delivered.terminated);
    assert!(!delivered.truncated);
    assert_eq!(delivered.reward, 20.0);
    assert_eq!(taxi.state(), Some(TaxiState::new(4, 3, 3, 3)));

    let start = CartPoleSwingUpState::new(2.39, 10.0, 0.0, 0.0);
    let mut swing =
        CartPoleSwingUpEnv::new(CartPoleSwingUpConfig::default().with_initial_state(start))
            .expect("environment construction with initial state succeeds");
    swing.reset().expect("reset succeeds");
    let terminal = swing
        .step(CartPoleSwingUpEnv::action(1.0).expect("action succeeds"))
        .expect("step succeeds");
    assert!(terminal.terminated);
    assert!(!terminal.truncated);
    assert!(terminal.observation[0] > 2.4);
}

#[wasm_bindgen_test]
fn lander_touchdown_threshold_and_hard_impact_match_both_action_families() {
    for (speed, expected_reason, success) in [(2.0, "landed", true), (2.0001, "impact", false)] {
        let initial = LanderState::new(0.0, 0.0, 0.0, -speed, 0.0, 0.0);
        let mut discrete = LanderEnv::new(LanderConfig::default().with_initial_state(initial))
            .expect("environment construction with initial state succeeds");
        let mut continuous =
            LanderContinuousEnv::new(LanderContinuousConfig::default().with_initial_state(initial))
                .expect("environment construction with initial state succeeds");
        discrete.reset().expect("reset succeeds");
        continuous.reset().expect("reset succeeds");

        let mut discrete_step = discrete
            .step(LanderEnv::action(0).expect("action succeeds"))
            .expect("step succeeds");
        let mut continuous_step = continuous
            .step(LanderContinuousEnv::action(0.0, 0.0).expect("action succeeds"))
            .expect("step succeeds");
        if !success {
            assert!(discrete_step.terminated, "discrete speed {speed}");
            assert!(continuous_step.terminated, "continuous speed {speed}");
        }
        assert_eq!(
            discrete_step.info.get("termination_reason"),
            Some(&InfoValue::String(expected_reason.into())),
            "discrete speed {speed}"
        );
        assert_eq!(
            continuous_step.info.get("termination_reason"),
            Some(&InfoValue::String(expected_reason.into())),
            "continuous speed {speed}"
        );

        if success {
            for _ in 0..3 {
                if !discrete_step.terminated {
                    discrete_step = discrete
                        .step(LanderEnv::action(0).expect("action succeeds"))
                        .expect("step succeeds");
                }
                if !continuous_step.terminated {
                    continuous_step = continuous
                        .step(LanderContinuousEnv::action(0.0, 0.0).expect("action succeeds"))
                        .expect("step succeeds");
                }
            }
            assert!(
                discrete_step.terminated,
                "discrete speed {speed} must settle"
            );
            assert!(
                continuous_step.terminated,
                "continuous speed {speed} must settle"
            );
            assert!(!discrete_step.truncated);
            assert!(!continuous_step.truncated);
            assert_eq!(
                discrete_step.info.get("is_success"),
                Some(&InfoValue::Bool(true))
            );
            assert_eq!(
                continuous_step.info.get("is_success"),
                Some(&InfoValue::Bool(true))
            );
        } else {
            assert!(!discrete_step.truncated);
            assert!(!continuous_step.truncated);
            assert_eq!(discrete_step.info.get("is_success"), None);
            assert_eq!(continuous_step.info.get("is_success"), None);
        }
    }

    let hard_impact = LanderState::new(0.0, 0.1, 0.0, -10.0, 0.0, 0.0);
    let mut discrete = LanderEnv::new(LanderConfig::default().with_initial_state(hard_impact))
        .expect("environment construction with initial state succeeds");
    let mut continuous =
        LanderContinuousEnv::new(LanderContinuousConfig::default().with_initial_state(hard_impact))
            .expect("environment construction with initial state succeeds");
    discrete.reset().expect("reset succeeds");
    continuous.reset().expect("reset succeeds");
    let discrete_step = discrete
        .step(LanderEnv::action(0).expect("action succeeds"))
        .expect("step succeeds");
    let continuous_step = continuous
        .step(LanderContinuousEnv::action(0.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    for info in [&discrete_step.info, &continuous_step.info] {
        assert_eq!(
            info.get("termination_reason"),
            Some(&InfoValue::String("impact".into()))
        );
    }
    assert!(discrete_step.terminated && continuous_step.terminated);
    assert!(!discrete_step.truncated && !continuous_step.truncated);
}

fn pusher_state(values: [f64; 10]) -> PusherState {
    PusherState::new(values)
}

fn run_pusher_wall_fixture(
    label: &str,
    params: PusherParams,
    initial_state: PusherState,
    actions: &[(f32, f32)],
    expected_decisions: usize,
) {
    const WALL_CENTER_LIMIT: f64 = 4.55;

    let mut env = PusherEnv::new(PusherConfig {
        params,
        initial_state: Some(initial_state),
        ..PusherConfig::default()
    })
    .expect("environment construction succeeds");
    env.reset().expect("reset succeeds");
    let mut actual_decisions = 0;

    for (index, &(x, y)) in actions.iter().cycle().take(expected_decisions).enumerate() {
        let step = env
            .step(PusherEnv::action(x, y).expect("action succeeds"))
            .expect("step succeeds");
        let state = env.state().expect("state succeeds");
        assert!(
            step.reward.is_finite() && step.observation.iter().all(|value| value.is_finite()),
            "{label} decision {index}: non-finite reward or observation"
        );
        assert!(
            env.observation_space().contains(&step.observation),
            "{label} decision {index}: observation outside space"
        );
        assert!(
            [state.pusher_x, state.pusher_y, state.puck_x, state.puck_y]
                .into_iter()
                .all(|position| position.is_finite() && position.abs() <= WALL_CENTER_LIMIT),
            "{label} decision {index}: wall bound violated by {state:?}"
        );
        actual_decisions += 1;
        if step.terminated || step.truncated {
            break;
        }
    }

    assert_eq!(
        actual_decisions, expected_decisions,
        "{label} must reach the original failing decision"
    );
}

#[wasm_bindgen_test]
fn pusher_force_coast_wall_corners_and_goal_work_on_native_cpu() {
    let params = PusherParams {
        damping: 0.0,
        ..PusherParams::default()
    };
    let initial = pusher_state([-2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 2.0]);
    let mut env = PusherEnv::new(PusherConfig {
        params,
        initial_state: Some(initial),
        ..PusherConfig::default()
    })
    .expect("environment construction succeeds");
    env.reset().expect("reset succeeds");
    env.step(PusherEnv::action(1.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    let pulse = env.state().expect("state succeeds");
    let expected_velocity = params.thrust / params.pusher_mass * 0.02;
    assert!((pulse.pusher_vx - expected_velocity).abs() <= 1.0e-12);
    env.step(PusherEnv::action(0.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    assert_eq!(
        env.state().expect("state succeeds").pusher_vx,
        pulse.pusher_vx
    );

    let corner_start = pusher_state([-4.5, -4.5, -2.0, -2.0, -3.35, -3.35, -2.0, -2.0, 4.5, 4.5]);
    let corner_actions = [
        (1.0, 1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (-1.0, -1.0),
        (0.0, 0.0),
    ];
    run_pusher_wall_fixture(
        "corner-impact mass/thrust endpoint",
        PusherParams {
            pusher_mass: 0.1,
            puck_mass: 20.0,
            thrust: 100.0,
            damping: 0.0,
            success_radius: 0.1,
        },
        corner_start,
        &corner_actions,
        5,
    );

    let collision_start = pusher_state([-3.0, 0.0, 1.5, 0.0, -2.2, 0.0, 0.0, 0.0, 4.5, 0.0]);
    let collision_actions = [(1.0, 0.0), (1.0, 0.2), (1.0, -0.2), (1.0, 0.0)];
    run_pusher_wall_fixture(
        "collision-drive damping/thrust endpoint",
        PusherParams {
            pusher_mass: 0.1,
            puck_mass: 0.1,
            thrust: 100.0,
            damping: 20.0,
            success_radius: 0.1,
        },
        collision_start,
        &collision_actions,
        16,
    );

    let mut goal = PusherEnv::new(PusherConfig::default().with_initial_state(pusher_state([
        -2.0, 2.0, 0.0, 0.0, 0.46, 0.0, -2.0, 0.0, 0.0, 0.0,
    ])))
    .expect("environment construction with initial state succeeds");
    goal.reset().expect("reset succeeds");
    let success = goal
        .step(PusherEnv::action(0.0, 0.0).expect("action succeeds"))
        .expect("step succeeds");
    assert!(success.terminated);
    assert!(!success.truncated);
    assert_eq!(success.info.get("is_success"), Some(&InfoValue::Bool(true)));
}
