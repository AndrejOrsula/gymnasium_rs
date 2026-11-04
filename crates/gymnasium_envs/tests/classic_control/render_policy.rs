//! Render-mode + render-fps policy: declared fps values, typed scene output on
//! scalar and vector surfaces, capability errors for undeclared/non-text modes
//! (without state mutation), and pre-construction rejection of undeclared
//! render modes.

use gymnasium_core::{
    Env, GymnasiumError, RenderMode, RenderOutput, VectorEnv, VectorResetOptions,
};
use gymnasium_envs::{
    ACROBOT_ID, AcrobotConfig, AcrobotEnv, CART_POLE_ID, CartPoleConfig, CartPoleEnv, FLAPPY_ID,
    MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_ID, MountainCarConfig, MountainCarContinuousConfig,
    MountainCarContinuousEnv, MountainCarEnv, NativeActionKind, NativeEnvCatalog, NativeEnvConfig,
    NativeVectorEnvConfig, PENDULUM_ID, POINT_MASS_ID, PendulumConfig, PendulumEnv,
    PointMassConfig, PointMassEnv,
};

use crate::support::assert_opaque_render_lifecycle_error;

fn rgb_parts(output: RenderOutput) -> (Vec<u8>, usize, usize) {
    let RenderOutput::RgbArray {
        data,
        width,
        height,
    } = output
    else {
        panic!("expected RGB pixels");
    };
    (data, width, height)
}

#[test]
fn cart_pole_render_fps_matches_tau() {
    let env = CartPoleEnv::new(CartPoleConfig::default()).unwrap();
    // TAU = 0.02s per step, so the natural playback rate is 1 / 0.02 = 50 fps.
    assert_eq!(env.render_fps(), Some(50));
}

#[test]
fn pendulum_render_fps_matches_dt() {
    let env = PendulumEnv::new(PendulumConfig::default()).unwrap();
    // DT = 0.05s per step, so the natural playback rate is 1 / 0.05 = 20 fps.
    assert_eq!(env.render_fps(), Some(20));
}

#[test]
fn acrobot_render_fps_matches_dt() {
    let env = AcrobotEnv::new(AcrobotConfig::default()).unwrap();
    // DT = 0.2s per step, so the natural playback rate is 1 / 0.2 = 5 fps.
    assert_eq!(env.render_fps(), Some(5));
}

#[test]
fn point_mass_render_fps_matches_dt() {
    let env = PointMassEnv::new(PointMassConfig::default()).unwrap();
    // DT = 0.05s per step, so the natural playback rate is 1 / 0.05 = 20 fps.
    assert_eq!(env.render_fps(), Some(20));
}

#[test]
fn mountain_car_render_fps_matches_gymnasium_metadata() {
    let env = MountainCarEnv::new(MountainCarConfig::default()).unwrap();
    assert_eq!(env.render_fps(), Some(30));

    let env = MountainCarContinuousEnv::new(MountainCarContinuousConfig::default()).unwrap();
    assert_eq!(env.render_fps(), Some(30));
}

#[test]
fn native_catalog_render_fps_dispatch_covers_both_action_families() {
    let catalog = NativeEnvCatalog::new().unwrap();

    for descriptor in catalog.host_descriptors().unwrap() {
        let env_id = descriptor.id();
        // The descriptor is the catalog's single FPS owner. Per-env tests
        // above pin the physics metadata; this matrix catches wrapper/factory
        // forwarding drift without another ID roster in the test.
        let expected = descriptor.capabilities().render_fps();
        assert!(expected.is_some(), "{env_id} must advertise render FPS");

        match descriptor.action_kind() {
            NativeActionKind::Discrete => {
                let mut scalar = catalog.make(NativeEnvConfig::new(env_id)).unwrap();
                assert_eq!(scalar.render_fps(), expected, "scalar {env_id}");
                scalar.close().unwrap();

                let mut vector = catalog
                    .make_vector(NativeVectorEnvConfig::new(env_id, 2))
                    .unwrap();
                assert_eq!(vector.render_fps(), expected, "vector {env_id}");
                vector.close().unwrap();
            }
            NativeActionKind::Continuous => {
                let mut scalar = catalog
                    .make_continuous(NativeEnvConfig::new(env_id))
                    .unwrap();
                assert_eq!(scalar.render_fps(), expected, "scalar {env_id}");
                scalar.close().unwrap();

                let mut vector = catalog
                    .make_continuous_vector(NativeVectorEnvConfig::new(env_id, 2))
                    .unwrap();
                assert_eq!(vector.render_fps(), expected, "vector {env_id}");
                vector.close().unwrap();
            }
            other => panic!("unexpected action family {other:?} for {env_id}"),
        }
    }
}

#[test]
fn native_catalog_scene_mode_is_typed_for_all_classic_control_envs() {
    let catalog = NativeEnvCatalog::new().unwrap();

    for env_id in catalog.discrete_ids() {
        assert!(
            catalog
                .spec(env_id)
                .unwrap()
                .render_modes()
                .contains(&RenderMode::Scene)
        );
        let mut env = catalog
            .make(
                NativeEnvConfig::new(env_id)
                    .with_seed(7)
                    .with_render_mode(RenderMode::Scene),
            )
            .unwrap();
        assert_opaque_render_lifecycle_error(env.render().unwrap_err());
        env.reset().unwrap();
        let RenderOutput::Scene(scene) = env.render().unwrap() else {
            panic!("{env_id} must return typed scene output");
        };
        assert!(!scene.primitives.is_empty(), "{env_id}");
        assert!(scene.aspect_ratio.is_finite(), "{env_id}");
        env.close().unwrap();
    }

    for env_id in catalog.continuous_ids() {
        assert!(
            catalog
                .spec(env_id)
                .unwrap()
                .render_modes()
                .contains(&RenderMode::Scene)
        );
        let mut env = catalog
            .make_continuous(
                NativeEnvConfig::new(env_id)
                    .with_seed(7)
                    .with_render_mode(RenderMode::Scene),
            )
            .unwrap();
        assert_opaque_render_lifecycle_error(env.render().unwrap_err());
        env.reset().unwrap();
        let RenderOutput::Scene(scene) = env.render().unwrap() else {
            panic!("{env_id} must return typed scene output");
        };
        assert!(!scene.primitives.is_empty(), "{env_id}");
        assert!(scene.aspect_ratio.is_finite(), "{env_id}");
        env.close().unwrap();
    }
}

#[test]
fn native_catalog_render_mode_none_stays_none_before_and_after_reset() {
    let catalog = NativeEnvCatalog::new().unwrap();

    for env_id in catalog.discrete_ids() {
        let mut env = catalog
            .make(NativeEnvConfig::new(env_id).with_seed(7))
            .unwrap();
        assert!(
            matches!(env.render().unwrap(), RenderOutput::None),
            "{env_id}"
        );
        env.reset().unwrap();
        assert!(
            matches!(env.render().unwrap(), RenderOutput::None),
            "{env_id}"
        );
        env.close().unwrap();
    }

    for env_id in catalog.continuous_ids() {
        let mut env = catalog
            .make_continuous(NativeEnvConfig::new(env_id).with_seed(7))
            .unwrap();
        assert!(
            matches!(env.render().unwrap(), RenderOutput::None),
            "{env_id}"
        );
        env.reset().unwrap();
        assert!(
            matches!(env.render().unwrap(), RenderOutput::None),
            "{env_id}"
        );
        env.close().unwrap();
    }
}

#[test]
fn host_rgb_images_have_expected_sizes_and_repeat_for_the_same_state() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for descriptor in catalog.host_descriptors().unwrap() {
        let env_id = descriptor.id();
        let (expected_width, expected_height) = match env_id {
            CART_POLE_ID
            | MOUNTAIN_CAR_ID
            | MOUNTAIN_CAR_CONTINUOUS_ID
            | "rs/classic_control/cart_pole_swing_up"
            | "rs/classic_control/ball_beam"
            | "rs/physics/lander"
            | "rs/physics/lander_continuous" => (600, 400),
            // The default track and reach (2.4 m + 1 m each side) at a fixed 400-pixel height.
            "rs/classic_control/double_cart_pole" => (1180, 400),
            // The default 4 m x 3 m arena at a fixed 450-pixel height.
            "rs/classic_control/quadrotor_2d" => (600, 450),
            "rs/physics/half_cheetah"
            | "rs/physics/hopper"
            | "rs/physics/walker2d"
            | "rs/physics/ant"
            | "rs/physics/humanoid"
            | "rs/physics/humanoid_standup"
            | "rs/physics/inverted_pendulum"
            | "rs/physics/inverted_double_pendulum"
            | "rs/physics/swimmer" => (480, 480),
            "rs/control_suite/cartpole_swingup"
            | "rs/control_suite/cheetah_run"
            | "rs/control_suite/walker_walk"
            | "rs/control_suite/walker_run"
            | "rs/control_suite/finger_spin"
            | "rs/control_suite/cartpole_swingup_sparse"
            | "rs/control_suite/cartpole_balance"
            | "rs/control_suite/cartpole_balance_sparse"
            | "rs/control_suite/walker_stand"
            | "rs/control_suite/pendulum_swingup"
            | "rs/control_suite/acrobot_swingup"
            | "rs/control_suite/acrobot_swingup_sparse"
            | "rs/control_suite/cartpole_two_poles"
            | "rs/control_suite/cartpole_three_poles"
            | "rs/control_suite/hopper_stand"
            | "rs/control_suite/hopper_hop" => (320, 240),
            "rs/control_suite/reacher_easy"
            | "rs/control_suite/reacher_hard"
            | "rs/control_suite/point_mass_easy"
            | "rs/control_suite/swimmer_swimmer6"
            | "rs/control_suite/swimmer_swimmer15" => (240, 240),
            PENDULUM_ID
            | ACROBOT_ID
            | "rs/classic_control/furuta_pendulum"
            | "rs/toy_text/grid_world"
            | "rs/physics/reacher"
            | "rs/physics/pusher" => (500, 500),
            POINT_MASS_ID | FLAPPY_ID | "rs/toy_text/frozen_lake" => (400, 400),
            "rs/toy_text/cliff_walking" => (1200, 400),
            "rs/toy_text/taxi" => (550, 350),
            "rs/toy_text/blackjack" => (600, 500),
            "rs/board_games/four_in_a_row" => (490, 420),
            "rs/board_games/reversi" | "rs/combinatorial/tsp" => (480, 480),
            "rs/combinatorial/knapsack" => (480, 360),
            "rs/board_games/block_tower" => (480, 640),
            "rs/arcade/volleyball" | "rs/arcade/air_hockey" => (800, 400),
            "rs/arcade/paddle_ball" => (640, 480),
            "rs/maze/beacon"
            | "rs/maze/keys"
            | "rs/maze/recall"
            | "rs/fields/fluid_herding"
            | "rs/fields/wildfire"
            | "rs/fields/pattern_sculpting"
            | "rs/fields/cell_garden"
            | "rs/fields/echo_locate"
            | "rs/swarm/shepherd" => (512, 512),
            "rs/meta/hidden_lander" => (600, 400),
            "rs/swarm/flocking" | "rs/swarm/target_tracking" => (500, 500),
            other => panic!("missing RGB dimensions for {other}"),
        };
        let config = NativeEnvConfig::new(env_id)
            .with_seed(71)
            .with_render_mode(RenderMode::Image);
        let output = match descriptor.action_kind() {
            NativeActionKind::Discrete => {
                let mut env = catalog.make(config).unwrap();
                assert_opaque_render_lifecycle_error(env.render().unwrap_err());
                env.reset().unwrap();
                let first = rgb_parts(env.render().unwrap());
                let second = rgb_parts(env.render().unwrap());
                env.close().unwrap();
                assert_eq!(first, second, "{env_id} render should be deterministic");
                first
            }
            NativeActionKind::Continuous => {
                let mut env = catalog.make_continuous(config).unwrap();
                assert_opaque_render_lifecycle_error(env.render().unwrap_err());
                env.reset().unwrap();
                let first = rgb_parts(env.render().unwrap());
                let second = rgb_parts(env.render().unwrap());
                env.close().unwrap();
                assert_eq!(first, second, "{env_id} render should be deterministic");
                first
            }
            other => panic!("unexpected action family {other:?}"),
        };
        let (data, width, height) = output;
        assert_eq!(
            (width, height),
            (expected_width, expected_height),
            "{env_id}"
        );
        assert!(
            data.as_chunks::<3>()
                .0
                .iter()
                .any(|&pixel| pixel != [0, 0, 0]),
            "{env_id} is blank"
        );
        if matches!(
            env_id,
            CART_POLE_ID
                | MOUNTAIN_CAR_ID
                | MOUNTAIN_CAR_CONTINUOUS_ID
                | PENDULUM_ID
                | ACROBOT_ID
                | POINT_MASS_ID
                | FLAPPY_ID
        ) {
            assert!(
                data.as_chunks::<3>().0.contains(&[0, 0, 0]),
                "{env_id} lacks black background"
            );
        }
    }
}

#[test]
fn host_cart_pole_vector_rgb_returns_one_frame_per_lane() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let mut env = catalog
        .make_vector(
            NativeVectorEnvConfig::new(CART_POLE_ID, 2)
                .with_seed(13)
                .with_render_mode(RenderMode::Image),
        )
        .unwrap();
    env.reset(VectorResetOptions::new()).unwrap();
    let frames = env.render().unwrap();
    assert_eq!(frames.len(), 2);
    for frame in frames {
        let RenderOutput::RgbArray {
            data,
            width,
            height,
        } = frame
        else {
            panic!("host vector lane must return RGB pixels");
        };
        assert_eq!((width, height), (600, 400));
        assert!(
            data.as_chunks::<3>()
                .0
                .iter()
                .any(|&pixel| pixel != [0, 0, 0])
        );
    }
    env.close().unwrap();
}

#[test]
fn native_catalog_vector_scene_mode_returns_one_typed_scene_per_worker() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let worker_count = 2;

    for env_id in catalog.discrete_ids() {
        let mut env = catalog
            .make_vector(
                NativeVectorEnvConfig::new(env_id, worker_count)
                    .with_seed(7)
                    .with_render_mode(RenderMode::Scene),
            )
            .unwrap();
        env.reset(VectorResetOptions::new()).unwrap();
        let outputs = env.render().unwrap();
        assert_eq!(outputs.len(), worker_count, "{env_id}");
        assert!(
            outputs
                .iter()
                .all(|output| matches!(output, RenderOutput::Scene(scene) if !scene.primitives.is_empty())),
            "{env_id}"
        );
        env.close().unwrap();
    }

    for env_id in catalog.continuous_ids() {
        let mut env = catalog
            .make_continuous_vector(
                NativeVectorEnvConfig::new(env_id, worker_count)
                    .with_seed(7)
                    .with_render_mode(RenderMode::Scene),
            )
            .unwrap();
        env.reset(VectorResetOptions::new()).unwrap();
        let outputs = env.render().unwrap();
        assert_eq!(outputs.len(), worker_count, "{env_id}");
        assert!(
            outputs
                .iter()
                .all(|output| matches!(output, RenderOutput::Scene(scene) if !scene.primitives.is_empty())),
            "{env_id}"
        );
        env.close().unwrap();
    }
}

#[test]
fn render_text_is_a_capability_error_for_non_text_output_without_mutating_state() {
    let catalog = NativeEnvCatalog::new().unwrap();

    // Scalar discrete env constructed without any render output.
    let mut env = catalog
        .make(NativeEnvConfig::new(CART_POLE_ID).with_seed(7))
        .unwrap();
    env.reset().unwrap();
    let error = env.render_text().unwrap_err();
    match &error {
        GymnasiumError::UnsupportedEnvironmentCapability {
            environment_id,
            capability,
        } => {
            assert_eq!(environment_id, CART_POLE_ID);
            assert!(capability.contains("'none'"), "{capability}");
            assert!(
                capability.contains("no environment state was mutated"),
                "{capability}"
            );
        }
        other => panic!("expected a capability error, got {other:?}"),
    }
    // The failed conversion must not have touched environment state.
    let step = env.step(env.discrete_action(0).unwrap()).unwrap();
    assert_eq!(step.observation.shape(), &[4]);
    env.close().unwrap();

    // Scalar discrete env holding a typed scene: the scene must not be
    // silently flattened into empty text.
    let mut env = catalog
        .make(
            NativeEnvConfig::new(CART_POLE_ID)
                .with_seed(7)
                .with_render_mode(RenderMode::Scene),
        )
        .unwrap();
    env.reset().unwrap();
    let error = env.render_text().unwrap_err();
    assert!(
        matches!(
            &error,
            GymnasiumError::UnsupportedEnvironmentCapability { capability, .. }
                if capability.contains("'scene'")
        ),
        "{error:?}"
    );
    assert!(matches!(env.render().unwrap(), RenderOutput::Scene(_)));
    env.close().unwrap();

    // Scalar continuous env without render output.
    let mut env = catalog
        .make_continuous(NativeEnvConfig::new(PENDULUM_ID).with_seed(7))
        .unwrap();
    env.reset().unwrap();
    let error = env.render_text().unwrap_err();
    assert!(
        matches!(
            &error,
            GymnasiumError::UnsupportedEnvironmentCapability { environment_id, .. }
                if environment_id == PENDULUM_ID
        ),
        "{error:?}"
    );
    env.close().unwrap();

    // Vector env without render output: per-worker conversion fails the same way.
    let mut env = catalog
        .make_vector(NativeVectorEnvConfig::new(CART_POLE_ID, 2).with_seed(7))
        .unwrap();
    env.reset(VectorResetOptions::new()).unwrap();
    let error = env.render_texts().unwrap_err();
    assert!(
        matches!(
            &error,
            GymnasiumError::UnsupportedEnvironmentCapability { environment_id, .. }
                if environment_id == CART_POLE_ID
        ),
        "{error:?}"
    );
    env.close().unwrap();
}

#[test]
fn unknown_render_modes_are_rejected_before_construction_with_exact_diagnostics() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let Err(error) = catalog.make_continuous(
        NativeEnvConfig::new(PENDULUM_ID)
            .with_render_mode(RenderMode::Other("holographic".to_string())),
    ) else {
        panic!("undeclared continuous render mode must fail before construction");
    };
    assert!(
        matches!(
            &error,
            GymnasiumError::InvalidConfigError(message)
                if message.contains("'holographic'") && message.contains(PENDULUM_ID)
        ),
        "{error:?}"
    );

    // The Python-parity 'ansi' alias of the declared text mode keeps working.
    let mut env = catalog
        .make(
            NativeEnvConfig::new(CART_POLE_ID)
                .with_seed(7)
                .with_render_mode(RenderMode::Other("ansi".to_string())),
        )
        .unwrap();
    env.reset().unwrap();
    let text = env.render_text().unwrap();
    assert!(text.contains("CartPole x="), "{text}");
    env.close().unwrap();
}

#[test]
fn every_classic_control_env_renders_its_own_labelled_text() {
    fn label_for(env_id: &str) -> &'static str {
        match env_id {
            CART_POLE_ID => "CartPole x=",
            MOUNTAIN_CAR_ID => "MountainCar position=",
            MOUNTAIN_CAR_CONTINUOUS_ID => "MountainCarContinuous position=",
            PENDULUM_ID => "Pendulum theta=",
            POINT_MASS_ID => "PointMass x=",
            ACROBOT_ID => "Acrobot theta1=",
            FLAPPY_ID => "Flappy bird_y=",
            "rs/toy_text/frozen_lake" => "FrozenLake\n",
            "rs/toy_text/cliff_walking" => "CliffWalking\n",
            "rs/toy_text/taxi" => "+---------+\n",
            "rs/toy_text/blackjack" => "Blackjack player=",
            "rs/toy_text/grid_world" => "GridWorld\n",
            "rs/classic_control/cart_pole_swing_up" => "CartPoleSwingUp x=",
            "rs/classic_control/double_cart_pole" => "DoubleCartPole x=",
            "rs/classic_control/ball_beam" => "BallBeam r=",
            "rs/classic_control/furuta_pendulum" => "FurutaPendulum theta=",
            "rs/classic_control/quadrotor_2d" => "Quadrotor2D x=",
            "rs/control_suite/cartpole_swingup" => "CartpoleSwingup x=",
            "rs/physics/half_cheetah" => "HalfCheetah x=",
            "rs/physics/hopper" => "Hopper x=",
            "rs/physics/walker2d" => "Walker2d x=",
            "rs/physics/ant" => "Ant x=",
            "rs/physics/humanoid" => "Humanoid x=",
            "rs/physics/humanoid_standup" => "HumanoidStandup x=",
            "rs/control_suite/cheetah_run" => "CheetahRun x=",
            "rs/control_suite/walker_walk" => "WalkerWalk x=",
            "rs/control_suite/walker_run" => "WalkerRun x=",
            "rs/control_suite/finger_spin" => "FingerSpin proximal=",
            "rs/control_suite/cartpole_swingup_sparse" => "CartpoleSwingupSparse x=",
            "rs/control_suite/cartpole_balance" => "CartpoleBalance x=",
            "rs/control_suite/cartpole_balance_sparse" => "CartpoleBalanceSparse x=",
            "rs/control_suite/walker_stand" => "WalkerStand x=",
            "rs/control_suite/pendulum_swingup" => "PendulumSwingup hinge=",
            "rs/control_suite/acrobot_swingup" => "AcrobotSwingup shoulder=",
            "rs/control_suite/acrobot_swingup_sparse" => "AcrobotSwingupSparse shoulder=",
            "rs/control_suite/reacher_easy" => "ReacherEasy shoulder=",
            "rs/control_suite/reacher_hard" => "ReacherHard shoulder=",
            "rs/control_suite/point_mass_easy" => "PointMassEasy root_x=",
            "rs/control_suite/swimmer_swimmer6" => "Swimmer6 rootx=",
            "rs/control_suite/swimmer_swimmer15" => "Swimmer15 rootx=",
            "rs/control_suite/cartpole_two_poles" => "CartpoleTwoPoles slider=",
            "rs/control_suite/cartpole_three_poles" => "CartpoleThreePoles slider=",
            "rs/control_suite/hopper_stand" => "HopperStand x=",
            "rs/control_suite/hopper_hop" => "HopperHop x=",
            "rs/physics/inverted_pendulum" => "InvertedPendulum slider=",
            "rs/physics/inverted_double_pendulum" => "InvertedDoublePendulum slider=",
            "rs/physics/swimmer" => "Swimmer slider1=",
            "rs/physics/lander" => "Lander x=",
            "rs/physics/lander_continuous" => "LanderContinuous x=",
            "rs/physics/reacher" => "Reacher shoulder=",
            "rs/physics/pusher" => "Pusher pusher=",
            "rs/board_games/four_in_a_row" => "FourInARow (X agent, O opponent)\n",
            "rs/board_games/reversi" => "Reversi (X agent ",
            "rs/combinatorial/tsp" => "Tsp visited ",
            "rs/combinatorial/knapsack" => "Knapsack value=",
            "rs/board_games/block_tower" => "BlockTower (grades 1-4, ",
            "rs/arcade/volleyball" => "Volleyball  lives 5 (agent) : 5 (opponent)",
            "rs/arcade/air_hockey" => "AirHockey  score 0 (agent) : 0 (opponent)",
            "rs/arcade/paddle_ball" => "PaddleBall  score 0 (agent) : 0 (opponent)",
            "rs/maze/beacon" => "MazeBeacon  step 0  at (",
            "rs/maze/keys" => "MazeKeys  step 0  at (",
            "rs/maze/recall" => "MazeRecall  step 0  at (",
            "rs/fields/fluid_herding" => "FluidHerding  step 0  jet (",
            "rs/fields/wildfire" => "Wildfire  step 0  crew (",
            "rs/fields/pattern_sculpting" => "PatternSculpting  step 0  target ",
            "rs/fields/cell_garden" => "CellGarden  step 0  tick 0 (next in 3)",
            "rs/fields/echo_locate" => "EchoLocate  step 0  probe (",
            "rs/swarm/shepherd" => "Shepherd  step 0  dog (",
            "rs/meta/hidden_lander" => "HiddenLander  step 0  at (",
            "rs/swarm/flocking" => "Flocking agents=",
            "rs/swarm/target_tracking" => "TargetTracking trackers=",
            other => panic!("unhandled catalog env {other}; add its render label here"),
        }
    }

    fn assert_labelled(env_id: &str, text: &str) {
        let label = label_for(env_id);
        assert!(
            text.starts_with(label),
            "{env_id} must render its own labelled text, got {text:?}"
        );
        match env_id {
            "rs/toy_text/frozen_lake" | "rs/toy_text/grid_world" => assert!(
                text.contains('@'),
                "{env_id} render must mark the agent position, got {text:?}"
            ),
            "rs/toy_text/cliff_walking" => assert!(
                text.contains('A'),
                "{env_id} render must mark the agent position, got {text:?}"
            ),
            "rs/toy_text/taxi" => assert!(
                text.contains('t') || text.contains('T'),
                "{env_id} render must mark the taxi, got {text:?}"
            ),
            _ => assert!(
                text.chars().any(|c| c.is_ascii_digit()),
                "{env_id} render must carry numeric state, got {text:?}"
            ),
        }
    }

    // Each env is checked for its own label and for a numeric field, so an empty
    // string, a constant, or another env's output all fail.
    let catalog = NativeEnvCatalog::new().unwrap();

    // Discrete and continuous families construct through different doors, so
    // both are walked from the catalog's own id lists rather than a hand-kept
    // list that could silently drift from the registry.
    for env_id in catalog.discrete_ids() {
        let mut env = catalog
            .make(
                NativeEnvConfig::new(env_id)
                    .with_seed(7)
                    .with_render_mode(RenderMode::Text),
            )
            .unwrap();
        env.reset().unwrap();
        assert_labelled(env_id, &env.render_text().unwrap());
        env.close().unwrap();
    }

    for env_id in catalog.continuous_ids() {
        let mut env = catalog
            .make_continuous(
                NativeEnvConfig::new(env_id)
                    .with_seed(7)
                    .with_render_mode(RenderMode::Text),
            )
            .unwrap();
        env.reset().unwrap();
        assert_labelled(env_id, &env.render_text().unwrap());
        env.close().unwrap();
    }
}

#[test]
fn declared_render_modes_construct_for_every_catalog_environment_family() {
    let catalog = NativeEnvCatalog::new().unwrap();

    for descriptor in catalog.host_descriptors().unwrap() {
        let env_id = descriptor.id().to_string();
        let declared = descriptor.spec().render_modes().to_vec();
        assert!(!declared.is_empty(), "{env_id}");

        for mode in &declared {
            let scalar_cfg = NativeEnvConfig::new(&env_id)
                .with_seed(3)
                .with_render_mode(mode.clone());
            let vector_cfg = NativeVectorEnvConfig::new(&env_id, 1)
                .with_seed(3)
                .with_render_mode(mode.clone());
            match descriptor.action_kind() {
                NativeActionKind::Discrete => {
                    let mut env = catalog.make(scalar_cfg).unwrap_or_else(|error| {
                        panic!("{env_id} declared mode '{mode}' must construct: {error}")
                    });
                    env.close().unwrap();
                    let mut env = catalog.make_vector(vector_cfg).unwrap_or_else(|error| {
                        panic!("{env_id} declared mode '{mode}' must construct a vector: {error}")
                    });
                    env.close().unwrap();
                }
                NativeActionKind::Continuous => {
                    let mut env = catalog.make_continuous(scalar_cfg).unwrap_or_else(|error| {
                        panic!("{env_id} declared mode '{mode}' must construct: {error}")
                    });
                    env.close().unwrap();
                    let mut env =
                        catalog
                            .make_continuous_vector(vector_cfg)
                            .unwrap_or_else(|error| {
                                panic!(
                                    "{env_id} declared mode '{mode}' must construct a vector: \
                                     {error}"
                                )
                            });
                    env.close().unwrap();
                }
                other => panic!("unexpected action family {other:?}"),
            }
        }

        assert!(
            declared.contains(&RenderMode::Image),
            "{env_id} must advertise host RGB rendering"
        );
    }
}
