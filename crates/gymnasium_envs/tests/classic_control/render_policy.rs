//! Render-mode + render-fps policy: declared fps values, typed scene output on
//! scalar and vector surfaces, capability errors for undeclared/non-text modes
//! (without state mutation), and pre-construction rejection of undeclared
//! render modes.

use gymnasium_core::{
    Env, GymnasiumError, RenderMode, RenderOutput, VectorEnv, VectorResetOptions,
};
use gymnasium_envs::{
    ACROBOT_ID, AcrobotConfig, AcrobotEnv, CART_POLE_ID, CartPoleConfig, CartPoleEnv, FLAPPY_ID,
    MOUNTAIN_CAR_ID, MountainCarConfig, MountainCarContinuousConfig, MountainCarContinuousEnv,
    MountainCarEnv, NativeActionKind, NativeEnvCatalog, NativeEnvConfig, NativeEnvVariant,
    NativeVectorEnvConfig, PENDULUM_ID, POINT_MASS_ID, PendulumConfig, PendulumEnv,
    PointMassConfig, PointMassEnv,
};

use crate::support;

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

    for variant in catalog.host_variants() {
        let descriptor = catalog
            .descriptor_with_options(variant.row_id(), variant.options())
            .expect("every host variant has a descriptor");

        let env_id = descriptor.id();
        // The descriptor is the catalog's single FPS owner. Per-env tests
        // above pin the physics metadata; this matrix catches wrapper/factory
        // forwarding drift without another ID roster in the test.
        let expected = descriptor.capabilities().render_fps();
        assert!(expected.is_some(), "{env_id} must advertise render FPS");

        match descriptor.action_kind() {
            NativeActionKind::Discrete => {
                let mut scalar = catalog
                    .make(NativeEnvConfig::new(env_id).with_options(variant.options().clone()))
                    .unwrap();
                assert_eq!(scalar.render_fps(), expected, "scalar {env_id}");
                scalar.close().unwrap();

                let mut vector = catalog
                    .make_vector(
                        NativeVectorEnvConfig::new(env_id, 2)
                            .with_options(variant.options().clone()),
                    )
                    .unwrap();
                assert_eq!(vector.render_fps(), expected, "vector {env_id}");
                vector.close().unwrap();
            }
            NativeActionKind::Continuous => {
                let mut scalar = catalog
                    .make_continuous(
                        NativeEnvConfig::new(env_id).with_options(variant.options().clone()),
                    )
                    .unwrap();
                assert_eq!(scalar.render_fps(), expected, "scalar {env_id}");
                scalar.close().unwrap();

                let mut vector = catalog
                    .make_continuous_vector(
                        NativeVectorEnvConfig::new(env_id, 2)
                            .with_options(variant.options().clone()),
                    )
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
        support::assert_opaque_render_lifecycle_error(env.render().unwrap_err());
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
        support::assert_opaque_render_lifecycle_error(env.render().unwrap_err());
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
    for variant in catalog.host_variants() {
        let descriptor = catalog
            .descriptor_with_options(variant.row_id(), variant.options())
            .expect("every host variant has a descriptor");

        let env_id = descriptor.id();
        let (expected_width, expected_height) = match render_key(&variant) {
            CART_POLE_ID
            | MOUNTAIN_CAR_ID
            | "mountain_car_continuous"
            | "rs/classic_control/ball_beam"
            | "rs/physics/lander"
            | "lander_continuous" => (600, 400),
            // The default 4 m x 3 m arena at a fixed 450-pixel height.
            "rs/classic_control/quadrotor_2d" => (600, 450),
            "rs/physics/half_cheetah"
            | "rs/physics/hopper"
            | "rs/physics/walker2d"
            | "rs/physics/ant"
            | "rs/physics/humanoid"
            | "rs/physics/swimmer" => (480, 480),
            "cartpole_swingup"
            | "rs/control_suite/finger_spin"
            | "cartpole_balance"
            | "acrobot_swingup" => (320, 240),
            PENDULUM_ID
            | ACROBOT_ID
            | "rs/classic_control/furuta_pendulum"
            | "rs/toy_text/grid_world"
            | "rs/physics/reacher"
            | "rs/physics/pusher" => (500, 500),
            POINT_MASS_ID | FLAPPY_ID | "frozen_lake" => (400, 400),
            "cliff_walking" => (1200, 400),
            "rs/toy_text/taxi" => (550, 350),
            "rs/toy_text/blackjack" => (600, 500),
            "rs/board_games/four_in_a_row" => (490, 420),
            "rs/board_games/reversi" | "rs/combinatorial/tsp" => (480, 480),
            "rs/combinatorial/knapsack" => (480, 360),
            "rs/board_games/block_tower" => (480, 640),
            "rs/arcade/volleyball" | "rs/arcade/air_hockey" => (800, 400),
            "rs/arcade/paddle_ball" => (640, 480),
            "maze_beacon"
            | "maze_keys"
            | "maze_recall"
            | "rs/fields/fluid_herding"
            | "rs/fields/wildfire"
            | "rs/fields/pattern_sculpting"
            | "rs/fields/cell_garden"
            | "rs/fields/echo_locate"
            | "rs/swarm/shepherd" => (512, 512),
            "hidden_lander" => (600, 400),
            "rs/swarm/flocking" | "rs/swarm/target_tracking" => (500, 500),
            other => panic!("missing RGB dimensions for {other}"),
        };
        let config = NativeEnvConfig::new(env_id)
            .with_options(variant.options().clone())
            .with_seed(71)
            .with_render_mode(RenderMode::Image);
        let output = match descriptor.action_kind() {
            NativeActionKind::Discrete => {
                let mut env = catalog.make(config).unwrap();
                support::assert_opaque_render_lifecycle_error(env.render().unwrap_err());
                env.reset().unwrap();
                let first = rgb_parts(env.render().unwrap());
                let second = rgb_parts(env.render().unwrap());
                env.close().unwrap();
                assert_eq!(first, second, "{env_id} render should be deterministic");
                first
            }
            NativeActionKind::Continuous => {
                let mut env = catalog.make_continuous(config).unwrap();
                support::assert_opaque_render_lifecycle_error(env.render().unwrap_err());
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
            render_key(&variant),
            CART_POLE_ID
                | MOUNTAIN_CAR_ID
                | "mountain_car_continuous"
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
                .with_option("action", "discrete")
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
        .make(
            NativeEnvConfig::new(CART_POLE_ID)
                .with_option("action", "discrete")
                .with_seed(7),
        )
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
                .with_option("action", "discrete")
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
        .make_vector(
            NativeVectorEnvConfig::new(CART_POLE_ID, 2)
                .with_option("action", "discrete")
                .with_seed(7),
        )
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
                .with_option("action", "discrete")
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
            "mountain_car_continuous" => "MountainCarContinuous position=",
            PENDULUM_ID => "Pendulum theta=",
            POINT_MASS_ID => "PointMass x=",
            ACROBOT_ID => "Acrobot theta1=",
            FLAPPY_ID => "Flappy bird_y=",
            "frozen_lake" => "FrozenLake\n",
            "cliff_walking" => "CliffWalking\n",
            "rs/toy_text/taxi" => "+---------+\n",
            "rs/toy_text/blackjack" => "Blackjack player=",
            "rs/toy_text/grid_world" => "GridWorld\n",
            "rs/classic_control/ball_beam" => "BallBeam r=",
            "rs/classic_control/furuta_pendulum" => "FurutaPendulum theta=",
            "rs/classic_control/quadrotor_2d" => "Quadrotor2D x=",
            "cartpole_swingup" => "CartpoleSwingup x=",
            "rs/physics/half_cheetah" => "HalfCheetah x=",
            "rs/physics/hopper" => "Hopper x=",
            "rs/physics/walker2d" => "Walker2d x=",
            "rs/physics/ant" => "Ant x=",
            "rs/physics/humanoid" => "Humanoid x=",
            "rs/control_suite/finger_spin" => "FingerSpin proximal=",
            "cartpole_balance" => "CartpoleBalance x=",
            "acrobot_swingup" => "AcrobotSwingup shoulder=",
            "rs/physics/swimmer" => "Swimmer slider1=",
            "rs/physics/lander" => "Lander x=",
            "lander_continuous" => "LanderContinuous x=",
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
            "maze_beacon" => "MazeBeacon  step 0  at (",
            "maze_keys" => "MazeKeys  step 0  at (",
            "maze_recall" => "MazeRecall  step 0  at (",
            "rs/fields/fluid_herding" => "FluidHerding  step 0  jet (",
            "rs/fields/wildfire" => "Wildfire  step 0  crew (",
            "rs/fields/pattern_sculpting" => "PatternSculpting  step 0  target ",
            "rs/fields/cell_garden" => "CellGarden  step 0  tick 0 (next in 3)",
            "rs/fields/echo_locate" => "EchoLocate  step 0  probe (",
            "rs/swarm/shepherd" => "Shepherd  step 0  dog (",
            "hidden_lander" => "HiddenLander  step 0  at (",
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
            "frozen_lake" | "rs/toy_text/grid_world" => assert!(
                text.contains('@'),
                "{env_id} render must mark the agent position, got {text:?}"
            ),
            "cliff_walking" => assert!(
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

    // Every combination of every public row is walked from the catalog's own
    // variant list rather than a hand-kept list that could silently drift from
    // the registry; each implementation renders under its own label.
    for variant in catalog.host_variants() {
        let mut env = catalog
            .make_family(
                NativeEnvConfig::new(variant.row_id())
                    .with_options(variant.options().clone())
                    .with_seed(7)
                    .with_render_mode(RenderMode::Text),
            )
            .unwrap();
        env.reset().unwrap();
        assert_eq!(env.env_id(), variant.row_id());
        assert_labelled(render_key(&variant), &env.render_text().unwrap());
        env.close().unwrap();
    }
}

#[test]
fn declared_render_modes_construct_for_every_catalog_environment_family() {
    let catalog = NativeEnvCatalog::new().unwrap();

    for variant in catalog.host_variants() {
        let descriptor = catalog
            .descriptor_with_options(variant.row_id(), variant.options())
            .expect("every host variant has a descriptor");

        let env_id = descriptor.id().to_string();
        let declared = descriptor.spec().render_modes().to_vec();
        assert!(!declared.is_empty(), "{env_id}");

        for mode in &declared {
            let scalar_cfg = NativeEnvConfig::new(&env_id)
                .with_options(variant.options().clone())
                .with_seed(3)
                .with_render_mode(mode.clone());
            let vector_cfg = NativeVectorEnvConfig::new(&env_id, 1)
                .with_options(variant.options().clone())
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

/// Independent expected renderer for a public identity; never used to construct an environment.
fn render_key(variant: &NativeEnvVariant) -> &str {
    let value = |name: &str| variant.options().get(name).map(String::as_str);
    match variant.row_id() {
        CART_POLE_ID if value("action") == Some("continuous") => {
            if value("task") == Some("swingup") {
                "cartpole_swingup"
            } else {
                "cartpole_balance"
            }
        }
        ACROBOT_ID if value("action") == Some("continuous") => "acrobot_swingup",
        MOUNTAIN_CAR_ID if value("action") == Some("continuous") => "mountain_car_continuous",
        "rs/physics/lander" if value("dynamics") == Some("hidden") => "hidden_lander",
        "rs/physics/lander" if value("action") == Some("continuous") => "lander_continuous",
        "rs/toy_text/grid_world" => match value("map") {
            Some("frozen_lake") => "frozen_lake",
            Some("cliff_walking") => "cliff_walking",
            _ => variant.row_id(),
        },
        "rs/maze/maze" => match value("task") {
            Some("keys") => "maze_keys",
            Some("recall") => "maze_recall",
            _ => "maze_beacon",
        },
        _ => variant.row_id(),
    }
}
