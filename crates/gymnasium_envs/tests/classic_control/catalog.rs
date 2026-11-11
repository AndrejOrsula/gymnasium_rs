//! Native catalog behavior: id/alias ownership, descriptors covering every
//! registered action family, truthful typed factories (discrete vs continuous),
//! type-erased scalar/vector construction, text frames, and text previews.

use gymnasium_core::{
    Env, GymnasiumError, InfoValue, Registry, RenderMode, RenderOutput, TensorLike, VectorEnv,
    VectorResetOptions,
};
use gymnasium_envs::classic_control::{self, DiscreteAction};
use gymnasium_envs::{
    CART_POLE_ID, ContinuousAction, MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_ID, NativeActionKind,
    NativeEnvCatalog, NativeEnvConfig, NativeEnvKind, NativeTextPreview, NativeTextPreviewConfig,
    NativeVectorEnvConfig, PENDULUM_ID, POINT_MASS_ID,
};
use rand::rngs::StdRng;
use std::collections::BTreeMap;
use std::time::Duration;

#[test]
fn pendulum_catalog_descriptor_and_typed_factories_are_truthful() {
    let catalog = NativeEnvCatalog::new().unwrap();
    assert!(catalog.ids().contains(&PENDULUM_ID));
    assert!(NativeEnvKind::all().all(|kind| kind.id() != PENDULUM_ID));
    assert_eq!(
        catalog.descriptor(PENDULUM_ID).unwrap().action_kind(),
        NativeActionKind::Continuous
    );
    assert!(catalog.kind(PENDULUM_ID).is_err());
    assert!(matches!(
        catalog.make(NativeEnvConfig::new(PENDULUM_ID)),
        Err(GymnasiumError::UnsupportedEnvironmentCapability {
            ref environment_id,
            capability: "discrete-action scalar construction",
        }) if environment_id == PENDULUM_ID
    ));

    let mut env = catalog
        .make_continuous(NativeEnvConfig::new(PENDULUM_ID).with_seed(7))
        .unwrap();
    let reset = env.reset().unwrap();
    assert_eq!(reset.observation.shape(), &[3]);
    let step = env.step(env.continuous_action(0.0).unwrap()).unwrap();
    assert!(!step.terminated);

    let mut vector = catalog
        .make_continuous_vector(NativeVectorEnvConfig::new(PENDULUM_ID, 2).with_seed(11))
        .unwrap();
    let reset = vector.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(reset.observations.shape(), &[2, 3]);
    let actions =
        <ContinuousAction as TensorLike<f32>>::from_shape_vec(&[2, 1], vec![0.0, 0.5]).unwrap();
    assert_eq!(vector.step(actions).unwrap().rewards.len(), 2);
}

#[test]
fn mountaincarcontinuous_catalog_descriptor_and_typed_factories_are_truthful() {
    let catalog = NativeEnvCatalog::new().unwrap();
    // The retired id is a deprecated alias of the mountain_car row's default.
    assert!(!catalog.ids().contains(&MOUNTAIN_CAR_CONTINUOUS_ID));
    assert!(catalog.ids().contains(&MOUNTAIN_CAR_ID));
    assert_eq!(
        catalog.spec(MOUNTAIN_CAR_ID).unwrap().id(),
        MOUNTAIN_CAR_CONTINUOUS_ID
    );
    assert!(NativeEnvKind::all().all(|kind| kind.id() != MOUNTAIN_CAR_CONTINUOUS_ID));
    assert_eq!(
        catalog
            .descriptor(MOUNTAIN_CAR_CONTINUOUS_ID)
            .unwrap()
            .action_kind(),
        NativeActionKind::Continuous
    );
    assert!(catalog.kind(MOUNTAIN_CAR_CONTINUOUS_ID).is_err());
    assert!(
        catalog
            .make(NativeEnvConfig::new(MOUNTAIN_CAR_CONTINUOUS_ID))
            .is_err()
    );

    let mut env = catalog
        .make_continuous(NativeEnvConfig::new(MOUNTAIN_CAR_CONTINUOUS_ID).with_seed(7))
        .unwrap();
    env.reset().unwrap();
    let step = env.step(env.continuous_action(0.0).unwrap()).unwrap();
    assert!(!step.terminated);
}

#[test]
fn point_mass_action_space_reports_per_dim_differing_bounds() {
    // The per-dimension bounds exerciser: PointMass is the roster's one env whose
    // continuous action bounds DIFFER per dimension (`ax ∈ [-1, 1]`, `ay ∈ [-2, 2]`), so a
    // consumer that collapses bounds to one scalar cannot represent it. Pendulum is the
    // contrast case: 1-dim, a single identical bound pair.
    use gymnasium_core::space::BoxBounds;

    let catalog = NativeEnvCatalog::new().unwrap();
    assert!(catalog.ids().contains(&POINT_MASS_ID));
    assert_eq!(
        catalog.descriptor(POINT_MASS_ID).unwrap().action_kind(),
        NativeActionKind::Continuous
    );

    let env = catalog
        .make_continuous(NativeEnvConfig::new(POINT_MASS_ID).with_seed(3))
        .unwrap();
    let space = env.action_space();
    assert_eq!(space.shape(), &[2]);
    match space.bounds() {
        BoxBounds::Independent(bounds) => {
            assert_eq!(bounds.as_slice(), &[(-1.0, 1.0), (-2.0, 2.0)]);
            let (low_0, high_0) = bounds[0];
            let (low_1, high_1) = bounds[1];
            assert!(
                (low_0, high_0) != (low_1, high_1),
                "the exerciser env must carry genuinely per-dim-DIFFERING bounds"
            );
            // Symmetric per dim (the resident trait's tanh-scaling contract).
            assert_eq!(low_0, -high_0);
            assert_eq!(low_1, -high_1);
        }
        other @ BoxBounds::Identical(_) => {
            panic!("PointMass must declare independent per-dim bounds, got {other:?}")
        }
    }

    let pendulum = catalog
        .make_continuous(NativeEnvConfig::new(PENDULUM_ID).with_seed(3))
        .unwrap();
    match pendulum.action_space().bounds() {
        BoxBounds::Identical((low, high)) => {
            assert_eq!((*low, *high), (-2.0, 2.0));
        }
        other @ BoxBounds::Independent(_) => {
            panic!("the 1-dim contrast env keeps a single identical bound pair: {other:?}")
        }
    }
}

#[test]
fn native_catalog_resolves_aliases_and_builds_type_erased_scalar_envs() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let native_kinds = NativeEnvKind::all().collect::<Vec<_>>();
    let expected_native_kinds = vec![
        NativeEnvKind::CartPole,
        NativeEnvKind::MountainCar,
        NativeEnvKind::Acrobot,
        NativeEnvKind::Flappy,
        NativeEnvKind::FrozenLake,
        NativeEnvKind::CliffWalking,
        NativeEnvKind::Taxi,
        NativeEnvKind::Blackjack,
        NativeEnvKind::GridWorld,
        NativeEnvKind::FourInARow,
        NativeEnvKind::Reversi,
        NativeEnvKind::Tsp,
        NativeEnvKind::Knapsack,
        NativeEnvKind::BlockTower,
        NativeEnvKind::Volleyball,
        NativeEnvKind::PaddleBall,
        NativeEnvKind::MazeBeacon,
        NativeEnvKind::MazeKeys,
        NativeEnvKind::MazeRecall,
        NativeEnvKind::Wildfire,
        NativeEnvKind::CellGarden,
    ];
    #[cfg(feature = "rapier")]
    let expected_native_kinds = expected_native_kinds
        .into_iter()
        .chain([NativeEnvKind::Lander])
        .collect::<Vec<_>>();
    assert_eq!(native_kinds, expected_native_kinds,);
    // Every kind names one implementation; the four that share their row's id
    // (cart_pole, mountain_car, acrobot, lander) are that row's action=discrete.
    for kind in native_kinds {
        let variant = catalog
            .variants(kind.id())
            .unwrap()
            .into_iter()
            .find(|variant| variant.implementation_id() == kind.id())
            .unwrap_or_else(|| panic!("{} is reachable through a combination", kind.id()));
        assert_eq!(
            catalog
                .kind_with_options(variant.row_id(), variant.options())
                .unwrap(),
            kind
        );
    }
    let discrete = BTreeMap::from([("action".to_owned(), "discrete".to_owned())]);

    // The legacy alias means what the row id means: the continuous default.
    assert!(catalog.kind("rs/classic_control/cartpole").is_err());
    assert_eq!(
        catalog
            .kind_with_options("rs/classic_control/cartpole", &discrete)
            .unwrap(),
        NativeEnvKind::CartPole,
    );
    assert_eq!(
        catalog
            .spec_with_options("rs/classic_control/cartpole", &discrete)
            .unwrap()
            .id(),
        CART_POLE_ID,
    );

    let mut env = catalog
        .make(
            NativeEnvConfig::new("rs/classic_control/cartpole")
                .with_option("action", "discrete")
                .with_seed(7)
                .with_render_mode(RenderMode::Text),
        )
        .unwrap();
    assert_eq!(env.env_id(), CART_POLE_ID);
    assert_eq!(env.action_space().end(), 2);
    assert_eq!(env.observation_space().shape(), &[4]);

    let reset = env.reset().unwrap();
    assert_eq!(reset.observation.shape(), &[4]);

    let step = env.step(env.discrete_action(1).unwrap()).unwrap();
    assert_eq!(step.observation.shape(), &[4]);
    assert_eq!(step.reward, 1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);

    let text = env.render_text().unwrap();
    assert!(text.contains("CartPole x="), "{text}");
    env.close().unwrap();
}

#[test]
fn classic_control_register_all_uses_the_catalog_registration_owner() {
    let mut registry = Registry::new();
    classic_control::register_all(&mut registry).unwrap();
    let catalog = NativeEnvCatalog::new().unwrap();

    // The compatibility registration door must be exactly the catalog's
    // implementation registry, including aliases and every spec field. This
    // catches a future parallel hand-maintained registration list before it can
    // drift from discovery. The public rows each resolve to one registered
    // implementation.
    assert_eq!(registry.ids(), catalog.registry().ids());
    for id in catalog.ids() {
        assert!(
            registry.spec(catalog.spec(id).unwrap().id()).is_ok(),
            "{id}"
        );
    }
    assert_eq!(registry.aliases(), catalog.aliases());
    for id in registry.ids() {
        assert_eq!(
            registry.spec(id).unwrap(),
            catalog.registry().spec(id).unwrap()
        );
    }
}

#[test]
fn catalog_owns_native_namespace_ids_and_every_resolved_alias() {
    let catalog = NativeEnvCatalog::new().unwrap();

    assert_eq!(NativeEnvCatalog::ID_NAMESPACE, "rs/");
    for id in catalog.ids() {
        assert!(catalog.owns_env_id(id), "{id}");
    }
    for (alias, _) in catalog.aliases() {
        assert!(catalog.owns_env_id(alias), "{alias}");
    }

    // Unresolved IDs in the native namespace stay native-owned so their
    // diagnostics name the native registry.
    assert!(catalog.owns_env_id("rs/never_registered"));
    assert!(catalog.spec("rs/never_registered").is_err());

    // Foreign provider IDs are not claimed.
    assert!(!catalog.owns_env_id("CartPole-v1"));
    assert!(!catalog.owns_env_id(""));
}

#[test]
fn native_catalog_descriptors_cover_every_registered_action_family() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let descriptors = catalog.host_descriptors().unwrap();
    assert_eq!(catalog.ids().len(), descriptors.len());
    // Descriptors carry the implementation id of each row's default; the
    // kind lists name the public rows in the same order.
    let row_ids = catalog.ids();
    let rows_of_kind = |kind| {
        row_ids
            .iter()
            .zip(&descriptors)
            .filter(|(_, descriptor)| descriptor.action_kind() == kind)
            .map(|(id, _)| *id)
            .collect::<Vec<_>>()
    };
    let discrete_ids = rows_of_kind(NativeActionKind::Discrete);
    let continuous_ids = rows_of_kind(NativeActionKind::Continuous);
    assert_eq!(
        catalog.ids().len(),
        discrete_ids.len() + continuous_ids.len()
    );
    assert_eq!(catalog.discrete_ids(), discrete_ids);
    assert_eq!(catalog.continuous_ids(), continuous_ids);
    for (id, descriptor) in row_ids.iter().zip(&descriptors) {
        assert_eq!(catalog.spec(id).unwrap().id(), descriptor.spec().id());
    }
}

#[test]
fn native_catalog_builds_vector_envs_and_text_frames_without_callers_matching_env_ids() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let mut env = catalog
        .make_vector(
            NativeVectorEnvConfig::new("rs/classic_control/mountaincar", 3)
                .with_option("action", "discrete")
                .with_seed(11)
                .with_render_mode(RenderMode::Text),
        )
        .unwrap();

    assert_eq!(env.env_id(), MOUNTAIN_CAR_ID);
    assert_eq!(env.num_envs(), 3);
    assert_eq!(env.action_space().end(), 3);
    assert_eq!(env.observation_space().shape(), &[2]);

    let reset = env.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(reset.observations.shape(), &[3, 2]);

    let action =
        <DiscreteAction as TensorLike<usize>>::from_shape_vec(&[3, 1], vec![0_usize, 1, 2])
            .unwrap();
    let step = env.step(action).unwrap();
    assert_eq!(step.observations.shape(), &[3, 2]);
    assert_eq!(step.rewards, vec![-1.0; 3]);

    // The id-only convenience renders the row's default combination.
    let frames = catalog
        .text_frames("rs/classic_control/mountaincar", 3, 17)
        .unwrap();
    assert_eq!(frames.len(), 3);
    assert!(
        frames
            .iter()
            .all(|frame: &String| frame.contains("MountainCarContinuous position=")),
        "{frames:?}"
    );
}

#[test]
fn native_text_preview_builds_titled_focused_frames_without_cli_assembly() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let preview = NativeTextPreview::render(
        &catalog,
        NativeTextPreviewConfig::new("rs/classic_control/mountaincar")
            .with_option("action", "discrete")
            .with_count(3)
            .with_seed(17)
            .with_focus(Some(1)),
    )
    .unwrap();

    assert_eq!(preview.spec().id(), MOUNTAIN_CAR_ID);
    let frames = preview.frames();
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[0].title(), "rs/classic_control/mountain_car #0");
    assert_eq!(frames[1].title(), "rs/classic_control/mountain_car #1");
    assert_eq!(frames[2].title(), "rs/classic_control/mountain_car #2");
    assert!(!frames[0].focused());
    assert!(frames[1].focused());
    assert!(!frames[2].focused());
    assert!(
        frames
            .iter()
            .all(|frame| frame.text().contains("MountainCar position=")),
    );
}

#[test]
fn native_text_preview_reports_constructed_static_metadata() {
    let catalog = NativeEnvCatalog::new().unwrap();
    let preview = NativeTextPreview::render(
        &catalog,
        NativeTextPreviewConfig::new(PENDULUM_ID).with_params_map(BTreeMap::from([
            ("dt".to_string(), InfoValue::F64(0.1)),
            ("max_speed".to_string(), InfoValue::F64(16.0)),
            ("max_torque".to_string(), InfoValue::F64(4.0)),
        ])),
    )
    .unwrap();

    assert_eq!(
        preview.spec().decision_interval(),
        Some(Duration::from_millis(100))
    );
    let reward_range = preview.spec().reward_range().unwrap();
    assert_eq!(reward_range.min, Some(-35.48560333251953));
    assert_eq!(reward_range.max, Some(0.0));
}

#[test]
fn native_text_preview_rejects_focus_outside_grid() {
    let catalog = NativeEnvCatalog::new().unwrap();

    let err = NativeTextPreview::render(
        &catalog,
        NativeTextPreviewConfig::new("rs/classic_control/cart_pole")
            .with_option("action", "discrete")
            .with_count(2)
            .with_focus(Some(2)),
    )
    .unwrap_err();

    let message = err.to_string();
    assert!(message.contains("focus 2"), "{message}");
    assert!(message.contains("2 tile"), "{message}");
}

#[test]
fn native_text_preview_covers_every_catalog_family() {
    let catalog = NativeEnvCatalog::new().unwrap();
    for variant in catalog.host_variants() {
        let descriptor = catalog
            .descriptor_with_options(variant.row_id(), variant.options())
            .expect("every host variant has a descriptor");

        let id = descriptor.id();
        assert!(
            descriptor.capabilities().preview_scalar().is_supported(),
            "{id} preview disposition"
        );
        let frames = NativeTextPreview::render(
            &catalog,
            NativeTextPreviewConfig::new(id)
                .with_options(variant.options().clone())
                .with_count(2)
                .with_seed(5),
        )
        .map_or_else(
            |error| panic!("{id} text preview failed: {error}"),
            NativeTextPreview::into_text_frames,
        );
        assert_eq!(frames.len(), 2, "{id}");
        assert!(
            frames.iter().all(|frame| !frame.trim().is_empty()),
            "{id} produced an empty frame: {frames:?}"
        );
    }
}

#[test]
fn family_erased_scalar_and_vector_drivers_replay_the_typed_families() {
    use gymnasium_core::space::SpaceSampleUniform;
    use rand::SeedableRng;

    let catalog = NativeEnvCatalog::new().unwrap();
    for variant in catalog.host_variants() {
        let descriptor = catalog
            .descriptor_with_options(variant.row_id(), variant.options())
            .expect("every host variant has a descriptor");

        let id = descriptor.id();
        let mut env = catalog
            .make_family(
                NativeEnvConfig::new(id)
                    .with_options(variant.options().clone())
                    .with_seed(3)
                    .with_render_mode(RenderMode::Scene),
            )
            .unwrap_or_else(|error| panic!("{id} family construction failed: {error}"));
        assert_eq!(env.action_kind(), descriptor.action_kind());
        assert_eq!(env.env_id(), id);
        assert_eq!(
            env.observation_shape(),
            descriptor.observation_schema().shape()
        );
        assert_eq!(
            env.as_discrete().is_some(),
            descriptor.action_kind() == NativeActionKind::Discrete
        );

        let reset = env.reset().unwrap();
        assert_eq!(
            reset.observation.shape(),
            descriptor.observation_schema().shape()
        );
        let mut rng = StdRng::seed_from_u64(9);
        let step = env.step_sampled(&mut rng).unwrap();
        assert_eq!(
            step.observation.shape(),
            descriptor.observation_schema().shape()
        );
        assert!(step.reward.is_finite(), "{id}");
        assert!(
            matches!(env.render().unwrap(), RenderOutput::Scene(_)),
            "{id}"
        );
        assert!(env.render_fps().is_some(), "{id}");
        env.close().unwrap();

        // The family driver draws from the same seeded stream as the typed
        // family, so both observe the same transition.
        let mut typed_rng = StdRng::seed_from_u64(9);
        let typed_observation = match descriptor.action_kind() {
            NativeActionKind::Discrete => {
                let mut typed = catalog
                    .make_discrete(
                        NativeEnvConfig::new(id)
                            .with_options(variant.options().clone())
                            .with_seed(3),
                    )
                    .unwrap();
                typed.reset().unwrap();
                let action =
                    SpaceSampleUniform::sample(typed.action_space(), &mut typed_rng).unwrap();
                typed.step(action).unwrap().observation
            }
            NativeActionKind::Continuous => {
                let mut typed = catalog
                    .make_continuous(
                        NativeEnvConfig::new(id)
                            .with_options(variant.options().clone())
                            .with_seed(3),
                    )
                    .unwrap();
                typed.reset().unwrap();
                let action =
                    SpaceSampleUniform::sample(typed.action_space(), &mut typed_rng).unwrap();
                typed.step(action).unwrap().observation
            }
            _ => panic!("{id} uses an unknown action family"),
        };
        assert_eq!(
            step.observation.to_vec().unwrap(),
            typed_observation.to_vec().unwrap(),
            "{id} family driver diverged from the typed family"
        );

        let mut vector = catalog
            .make_family_vector(
                NativeVectorEnvConfig::new(id, 2)
                    .with_options(variant.options().clone())
                    .with_seed(3)
                    .with_render_mode(RenderMode::Scene),
            )
            .unwrap_or_else(|error| panic!("{id} family vector construction failed: {error}"));
        assert_eq!(vector.num_envs(), 2);
        assert_eq!(vector.action_kind(), descriptor.action_kind());
        assert_eq!(
            vector.observation_shape(),
            descriptor.observation_schema().shape()
        );
        let reset = vector.reset(VectorResetOptions::new()).unwrap();
        assert_eq!(reset.reset_mask(), &[true, true]);
        assert_eq!(reset.observations().shape()[0], 2);

        let mut too_few = [StdRng::seed_from_u64(1)];
        let error = vector
            .step_sampled_per_worker(too_few.iter_mut())
            .expect_err("one RNG for two workers must be rejected");
        assert!(error.to_string().contains("one RNG per worker"), "{error}");

        let mut rngs = [StdRng::seed_from_u64(1), StdRng::seed_from_u64(2)];
        let step = vector.step_sampled_per_worker(rngs.iter_mut()).unwrap();
        assert_eq!(step.rewards().len(), 2);
        assert_eq!(step.terminations().len(), 2);
        assert_eq!(step.truncations().len(), 2);
        assert_eq!(step.worker_steps(2).unwrap().len(), 2);
        assert_eq!(step.observations().shape()[0], 2);
        let scenes = vector.render().unwrap();
        assert_eq!(scenes.len(), 2);
        assert!(
            scenes
                .iter()
                .all(|output| matches!(output, RenderOutput::Scene(_))),
            "{id}"
        );
        vector.close().unwrap();
    }
}
