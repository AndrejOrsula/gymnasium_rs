//! Host batch environments against their oracles.
//!
//! A host batch claims that lane `i` follows worker `i` of the catalog's sync vector bit for bit
//! (same seeds, parameters, episode limit and autoreset mode), and that each lane steps, clips,
//! renders and accepts parameter writes exactly as the scalar environment does. These tests hold
//! the batch to both oracles for every batch-capable host row and every autoreset mode, and pin its
//! all-or-nothing failure contract.
#![cfg(feature = "ndarray")]

use std::collections::BTreeMap;

use gymnasium_core::{
    GymnasiumError, InfoValue, RenderMode, RenderOutput, ResetOptions, VectorAutoResetMode,
    VectorEnv, VectorResetOptions, VectorStepReturn,
};
use gymnasium_envs::catalog::NativeFamilyAction;
use gymnasium_envs::{
    AnyNativeBatchEnv, NativeActionKind, NativeBoxBounds, NativeEnvCatalog, NativeEnvConfig,
    NativeVectorEnvConfig, Observation,
};

const MODES: [VectorAutoResetMode; 3] = [
    VectorAutoResetMode::NextStep,
    VectorAutoResetMode::SameStep,
    VectorAutoResetMode::Disabled,
];

/// Enough steps for every row to end an episode under random play: CartPole and Flappy terminate,
/// and every row's registered limit (at most MountainCarContinuous's 999) is reached.
const STEPS: usize = 1_010;
const LANES: usize = 4;

fn catalog() -> NativeEnvCatalog {
    NativeEnvCatalog::new().expect("the native catalog registers")
}

/// One host row's identity and action family.
struct HostRow {
    id: String,
    options: BTreeMap<String, String>,
    kind: NativeActionKind,
}

/// Every batch-capable combination of every public row: the row id, the options that
/// select the combination, and its action family.
fn host_ids() -> Vec<HostRow> {
    let catalog = catalog();
    catalog
        .host_variants()
        .into_iter()
        .filter(|variant| {
            catalog
                .supports_batch_with_options(variant.row_id(), variant.options())
                .expect("host row capability resolves")
        })
        .map(|variant| {
            let kind = catalog
                .descriptor_with_options(variant.row_id(), variant.options())
                .expect("host row descriptor resolves")
                .action_kind();
            HostRow {
                id: variant.row_id().to_owned(),
                options: variant.options().clone(),
                kind,
            }
        })
        .collect()
}

/// SplitMix64: a dependency-free action stream.
struct Mix(u64);

impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// One row's action domain, read from its published schema.
enum Domain {
    Discrete(usize),
    Box(Vec<(f32, f32)>),
}

fn domain(id: &str, options: &BTreeMap<String, String>) -> Domain {
    let catalog = catalog();
    let schema = catalog
        .descriptor_with_options(id, options)
        .expect("host id")
        .action_schema();
    if let Some(domain) = schema.discrete_domain() {
        return Domain::Discrete(domain.n());
    }
    let len: usize = schema.shape().iter().product();
    match schema.bounds() {
        Some(NativeBoxBounds::Identical { low, high }) => Domain::Box(vec![(low, high); len]),
        Some(NativeBoxBounds::Independent { bounds }) => Domain::Box(bounds.to_vec()),
        other => panic!("{id}: unexpected action bounds {other:?}"),
    }
}

/// `lanes` uniform in-bounds actions (`scale` 1) or actions spread `scale` times wider.
fn discrete_actions(n: usize, mix: &mut Mix, lanes: usize) -> Vec<usize> {
    (0..lanes)
        .map(|_| (mix.next() % n as u64) as usize)
        .collect()
}

fn continuous_actions(bounds: &[(f32, f32)], mix: &mut Mix, lanes: usize, scale: f32) -> Vec<f32> {
    bounds
        .iter()
        .cycle()
        .take(lanes * bounds.len())
        .map(|(low, high)| {
            let mid = 0.5 * (low + high);
            let half = 0.5 * (high - low) * scale;
            let unit = mix.unit();
            (mid - half + 2.0 * half * unit).clamp(mid - half, mid + half)
        })
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn vector_config(id: &str, mode: VectorAutoResetMode) -> NativeVectorEnvConfig {
    let config = NativeVectorEnvConfig::new(id, LANES)
        .with_seed(17)
        .with_auto_reset_mode(mode);
    // Default arcade matches outlast the window, so play them to one point and autoreset runs.
    match id {
        "rs/arcade/volleyball" => config.with_param("lives", 1_i64),
        "rs/arcade/air_hockey" | "rs/arcade/paddle_ball" => {
            config.with_param("points_to_win", 1_i64)
        }
        _ => config,
    }
}

/// Compare one vector step with the batch's published step.
fn assert_step_matches<V>(
    context: &str,
    step: &VectorStepReturn<V>,
    batch: &AnyNativeBatchEnv,
    mode: VectorAutoResetMode,
) where
    V: VectorEnv<BatchedTensorLike = Observation, RewardType = f32>,
{
    let observations = step
        .observations
        .as_slice()
        .expect("vector observations are standard layout");
    assert_eq!(
        bits(observations),
        bits(batch.observations()),
        "{context}: observations"
    );
    assert_eq!(
        bits(&step.rewards),
        bits(batch.rewards()),
        "{context}: rewards"
    );
    assert_eq!(
        step.terminations,
        batch.terminations(),
        "{context}: terminations"
    );
    assert_eq!(
        step.truncations,
        batch.truncations(),
        "{context}: truncations"
    );
    assert_eq!(
        step.auto_reset_mask,
        batch.reset_mask(),
        "{context}: reset mask"
    );
    if mode == VectorAutoResetMode::SameStep
        && let Some(finals) = &step.final_observations
    {
        let finals = finals.as_slice().expect("standard layout");
        let len = batch.observation_len();
        for (lane, ended) in step.final_observation_mask.iter().enumerate() {
            if *ended {
                let row = lane * len..(lane + 1) * len;
                assert_eq!(
                    bits(&finals[row.clone()]),
                    bits(&batch.final_observations()[row]),
                    "{context}: final observation of lane {lane}"
                );
            }
        }
    }
}

/// Under `Disabled`, reset the lanes that ended on both sides and compare the reset.
fn reset_ended<V>(context: &str, vector: &mut V, batch: &mut AnyNativeBatchEnv)
where
    V: VectorEnv<BatchedTensorLike = Observation, RewardType = f32>,
{
    let ended: Vec<bool> = batch
        .terminations()
        .iter()
        .zip(batch.truncations())
        .map(|(terminated, truncated)| *terminated || *truncated)
        .collect();
    if !ended.contains(&true) {
        return;
    }
    let reset = vector
        .reset(VectorResetOptions::new().with_reset_mask(ended.clone()))
        .expect("masked vector reset");
    for (lane, ended) in ended.iter().enumerate() {
        if *ended {
            batch.reset_lane(lane, None).expect("lane reset");
        }
    }
    let observations = reset.observations.as_slice().expect("standard layout");
    assert_eq!(
        bits(observations),
        bits(batch.observations()),
        "{context}: masked reset"
    );
}

#[test]
fn every_lane_follows_its_catalog_vector_worker_in_every_autoreset_mode() {
    let catalog = catalog();
    for HostRow { id, options, kind } in host_ids() {
        let domain = domain(&id, &options);
        for mode in MODES {
            let mut batch = catalog
                .make_batch(vector_config(&id, mode).with_options(options.clone()))
                .expect("host batch");
            assert_eq!(batch.num_envs(), LANES);
            assert_eq!(batch.action_kind(), kind);
            assert_eq!(batch.auto_reset_mode(), mode);
            batch.reset().expect("batch reset");
            let mut mix = Mix(0xa5a5);
            let mut ended_any = false;
            match (&domain, kind) {
                (Domain::Discrete(n), NativeActionKind::Discrete) => {
                    let mut vector = catalog
                        .make_discrete_vector(
                            vector_config(&id, mode).with_options(options.clone()),
                        )
                        .expect("vector");
                    // A batched space's shape is the lane count, then one lane's shape.
                    let action_shape = [LANES, 1];
                    let reset = vector.reset(VectorResetOptions::new()).expect("reset");
                    assert_eq!(
                        bits(reset.observations.as_slice().expect("as_slice succeeds")),
                        bits(batch.observations()),
                        "{id} {mode:?}: reset"
                    );
                    for step_index in 0..STEPS {
                        let context = format!("{id} {mode:?} step {step_index}");
                        let actions = discrete_actions(*n, &mut mix, LANES);
                        let tensor = ndarray::Array::from_shape_vec(
                            ndarray::IxDyn(&action_shape),
                            actions.clone(),
                        )
                        .expect("action tensor");
                        let step = vector.step(tensor).expect("vector step");
                        batch.step_discrete(&actions).expect("batch step");
                        assert_step_matches(&context, &step, &batch, mode);
                        ended_any |= step
                            .terminations
                            .iter()
                            .chain(&step.truncations)
                            .any(|e| *e);
                        if mode == VectorAutoResetMode::Disabled {
                            reset_ended(&context, &mut vector, &mut batch);
                        }
                    }
                }
                (Domain::Box(bounds), NativeActionKind::Continuous) => {
                    let mut vector = catalog
                        .make_continuous_vector(
                            vector_config(&id, mode).with_options(options.clone()),
                        )
                        .expect("vector");
                    // The lane count, then one lane's (possibly multi-dimensional) action shape.
                    let mut action_shape = vec![LANES];
                    action_shape.extend_from_slice(
                        catalog
                            .descriptor(&id)
                            .expect("host id")
                            .action_schema()
                            .shape(),
                    );
                    let reset = vector.reset(VectorResetOptions::new()).expect("reset");
                    assert_eq!(
                        bits(reset.observations.as_slice().expect("as_slice succeeds")),
                        bits(batch.observations()),
                        "{id} {mode:?}: reset"
                    );
                    for step_index in 0..STEPS {
                        let context = format!("{id} {mode:?} step {step_index}");
                        let actions = continuous_actions(bounds, &mut mix, LANES, 1.0);
                        let tensor = ndarray::Array::from_shape_vec(
                            ndarray::IxDyn(&action_shape),
                            actions.clone(),
                        )
                        .expect("action tensor");
                        let step = vector.step(tensor).expect("vector step");
                        batch.step_continuous(&actions).expect("batch step");
                        assert_step_matches(&context, &step, &batch, mode);
                        ended_any |= step
                            .terminations
                            .iter()
                            .chain(&step.truncations)
                            .any(|e| *e);
                        if mode == VectorAutoResetMode::Disabled {
                            reset_ended(&context, &mut vector, &mut batch);
                        }
                    }
                }
                _ => panic!("{id}: schema and descriptor disagree on the action family"),
            }
            assert!(
                ended_any,
                "{id} {mode:?}: no episode ended, so autoreset went untested"
            );
        }
    }
}

/// Lanes against scalar environments: out-of-bounds continuous actions clip as the scalar
/// environment clips them, every lane's scene is the scalar render, and the display rate is the
/// scalar `render_fps`.
#[test]
fn every_lane_steps_clips_and_renders_like_its_scalar_environment() {
    let catalog = catalog();
    let seeds = [Some(5), Some(6), Some(7)];
    for HostRow { id, options, kind } in host_ids() {
        let domain = domain(&id, &options);
        let mut batch = catalog
            .make_batch(
                NativeVectorEnvConfig::new(&id, seeds.len())
                    .with_options(options.clone())
                    .with_worker_seeds(seeds)
                    .with_auto_reset_mode(VectorAutoResetMode::SameStep),
            )
            .expect("host batch");
        batch.reset().expect("batch reset");
        let mut scalars: Vec<_> = seeds
            .iter()
            .map(|seed| {
                let mut env = catalog
                    .make_family(
                        NativeEnvConfig::new(&id)
                            .with_options(options.clone())
                            .with_optional_seed(*seed)
                            .with_render_mode(RenderMode::Scene),
                    )
                    .expect("scalar");
                env.reset().expect("scalar reset");
                env
            })
            .collect();
        let mut mix = Mix(0x5eed);
        for step_index in 0..300 {
            let context = format!("{id} step {step_index}");
            let per_lane: Vec<NativeFamilyAction> = match (&domain, kind) {
                (Domain::Discrete(n), NativeActionKind::Discrete) => {
                    let actions = discrete_actions(*n, &mut mix, seeds.len());
                    batch.step_discrete(&actions).expect("batch step");
                    actions
                        .into_iter()
                        .map(NativeFamilyAction::Discrete)
                        .collect()
                }
                (Domain::Box(bounds), NativeActionKind::Continuous) => {
                    // Three times wider than the bounds: about two thirds of the values clip.
                    let actions = continuous_actions(bounds, &mut mix, seeds.len(), 3.0);
                    batch.step_continuous(&actions).expect("batch step");
                    actions
                        .chunks_exact(bounds.len())
                        .map(|chunk| NativeFamilyAction::Continuous(chunk.to_vec()))
                        .collect()
                }
                _ => panic!("{id}: schema and descriptor disagree on the action family"),
            };
            for (lane, (env, action)) in scalars.iter_mut().zip(per_lane).enumerate() {
                let step = env.step_action(action).expect("scalar step");
                let lane_context = format!("{context} lane {lane}");
                assert_eq!(
                    step.reward.to_bits(),
                    batch.rewards()[lane].to_bits(),
                    "{lane_context}: reward"
                );
                assert_eq!(
                    step.terminated,
                    batch.terminations()[lane],
                    "{lane_context}"
                );
                assert_eq!(step.truncated, batch.truncations()[lane], "{lane_context}");
                let observation = if step.terminated || step.truncated {
                    let len = batch.observation_len();
                    assert_eq!(
                        bits(step.observation.as_slice().expect("as_slice succeeds")),
                        bits(&batch.final_observations()[lane * len..(lane + 1) * len]),
                        "{lane_context}: final observation"
                    );
                    env.reset().expect("scalar reset").observation
                } else {
                    step.observation
                };
                assert_eq!(
                    bits(observation.as_slice().expect("as_slice succeeds")),
                    bits(
                        batch.lane_observation(lane).unwrap_or_else(|| {
                            panic!("{lane_context}: lane observation exists")
                        }),
                    ),
                    "{lane_context}: observation"
                );
                if step_index % 37 == 0 {
                    let RenderOutput::Scene(scene) = env.render().expect("scalar render") else {
                        panic!("{lane_context}: scalar scene render returned another frame");
                    };
                    assert_eq!(
                        scene,
                        batch.lane_scene(lane).unwrap_or_else(|error| {
                            panic!("{lane_context}: lane scene exists: {error}")
                        }),
                        "{lane_context}: scene"
                    );
                    assert_eq!(
                        env.render_fps(),
                        Some(batch.lane_frame_rate(lane).unwrap_or_else(|error| {
                            panic!("{lane_context}: lane frame rate exists: {error}")
                        }),),
                        "{lane_context}: frame rate"
                    );
                }
            }
        }
    }
}

#[test]
fn a_refused_step_changes_no_lane() {
    let catalog = catalog();
    let mut cart_pole = catalog
        .make_batch(
            vector_config("rs/classic_control/cart_pole", MODES[0])
                .with_option("action", "discrete"),
        )
        .expect("make_batch succeeds");
    cart_pole.reset().expect("reset succeeds");
    cart_pole
        .step_discrete(&[0, 1, 0, 1])
        .expect("step_discrete succeeds");
    let snapshot = |batch: &AnyNativeBatchEnv| {
        (
            bits(batch.observations()),
            bits(batch.rewards()),
            batch.terminations().to_vec(),
            batch.reset_mask().to_vec(),
            (0..LANES)
                .map(|lane| batch.elapsed_steps(lane).expect("elapsed_steps succeeds"))
                .collect::<Vec<_>>(),
        )
    };
    let before = snapshot(&cart_pole);
    let error = cart_pole.step_discrete(&[0, 1, 2, 0]).unwrap_err();
    assert!(
        matches!(&error, GymnasiumError::ValueError(message) if message.starts_with("lane 2: ")),
        "{error}"
    );
    assert!(cart_pole.step_discrete(&[0, 1, 0]).is_err(), "short action");
    assert!(
        matches!(
            cart_pole.step_continuous(&[0.0; LANES]),
            Err(GymnasiumError::UnsupportedEnvironmentCapability { .. })
        ),
        "wrong family"
    );
    assert_eq!(snapshot(&cart_pole), before);
    // The batch still steps from where it was.
    cart_pole
        .step_discrete(&[1, 1, 1, 1])
        .expect("step_discrete succeeds");
    assert_eq!(
        cart_pole.elapsed_steps(0).expect("elapsed_steps succeeds"),
        2
    );

    let mut point_mass = catalog
        .make_batch(vector_config("rs/classic_control/point_mass", MODES[0]))
        .expect("make_batch succeeds");
    point_mass.reset().expect("reset succeeds");
    let before = bits(point_mass.observations());
    let mut actions = vec![0.5; LANES * 2];
    actions[5] = f32::NAN;
    let error = point_mass.step_continuous(&actions).unwrap_err();
    assert!(error.to_string().contains("lane 2: "), "{error}");
    assert!(
        matches!(
            point_mass.step_discrete(&[0; LANES]),
            Err(GymnasiumError::UnsupportedEnvironmentCapability { .. })
        ),
        "wrong family"
    );
    assert_eq!(bits(point_mass.observations()), before);
}

#[test]
fn lifecycle_misuse_is_refused() {
    let catalog = catalog();
    let mut batch = catalog
        .make_batch(
            vector_config(
                "rs/classic_control/cart_pole",
                VectorAutoResetMode::Disabled,
            )
            .with_option("action", "discrete"),
        )
        .expect("make_batch succeeds");
    assert!(!batch.is_reset());
    for error in [
        batch.step_discrete(&[0; LANES]).unwrap_err(),
        batch.reset_lane(0, None).unwrap_err(),
        batch.lane_scene(0).unwrap_err(),
    ] {
        assert!(
            matches!(error, GymnasiumError::EnvLifecycleError(_)),
            "{error}"
        );
    }
    batch.reset().expect("reset succeeds");
    assert!(batch.reset_mask().iter().all(|reset| *reset));
    assert!(batch.reset_lane(LANES, None).is_err(), "out of range");
    assert!(batch.lane_observation(LANES).is_none());
    // Push until a lane ends: under Disabled the next step is refused until that lane resets.
    let mut steps = 0;
    while !batch.terminations().iter().any(|terminated| *terminated) {
        batch
            .step_discrete(&[1; LANES])
            .expect("step_discrete succeeds");
        steps += 1;
        assert!(steps < 500, "no pole fell");
    }
    let ended = batch
        .terminations()
        .iter()
        .position(|t| *t)
        .expect("terminating lane exists");
    let error = batch.step_discrete(&[1; LANES]).unwrap_err();
    assert!(
        matches!(&error, GymnasiumError::EnvLifecycleError(message) if message.contains(&format!("lane {ended}"))),
        "{error}"
    );
    for lane in 0..LANES {
        if batch.terminations()[lane] {
            batch.reset_lane(lane, None).expect("reset_lane succeeds");
        }
    }
    batch
        .step_discrete(&[0; LANES])
        .expect("step_discrete succeeds");
}

#[test]
fn a_seeded_lane_reset_matches_a_seeded_scalar_reset() {
    let catalog = catalog();
    for HostRow { id, options, .. } in host_ids() {
        let mut batch = catalog
            .make_batch(
                NativeVectorEnvConfig::new(&id, 3)
                    .with_options(options.clone())
                    .with_seed(1),
            )
            .expect("environment construction succeeds");
        batch.reset().expect("reset succeeds");
        batch.reset_lane(1, Some(99)).expect("reset_lane succeeds");
        assert_eq!(batch.reset_mask(), [true, true, true]);
        let mut scalar = catalog
            .make_family(NativeEnvConfig::new(&id).with_options(options.clone()))
            .expect("native family environment constructs");
        let reset = scalar
            .reset_with(ResetOptions::new().with_seed(99))
            .expect("environment construction succeeds");
        assert_eq!(
            bits(reset.observation.as_slice().expect("as_slice succeeds")),
            bits(
                batch
                    .lane_observation(1)
                    .expect("lane_observation succeeds")
            ),
            "{id}"
        );
        // The next unseeded reset continues the reseeded stream, as the scalar's does.
        batch.reset_lane(1, None).expect("reset_lane succeeds");
        let reset = scalar.reset().expect("reset succeeds");
        assert_eq!(
            bits(reset.observation.as_slice().expect("as_slice succeeds")),
            bits(
                batch
                    .lane_observation(1)
                    .expect("lane_observation succeeds")
            ),
            "{id}"
        );
    }
}

#[test]
fn lane_parameter_writes_follow_the_scalar_rule() {
    let catalog = catalog();
    let id = "rs/classic_control/cart_pole";
    let mut batch = catalog
        .make_batch(
            NativeVectorEnvConfig::new(id, 2)
                .with_option("action", "discrete")
                .with_worker_seeds([Some(3), Some(3)]),
        )
        .expect("batch construction succeeds");
    batch.reset().expect("reset succeeds");
    let mut scalar = catalog
        .make_family(
            NativeEnvConfig::new(id)
                .with_option("action", "discrete")
                .with_seed(3),
        )
        .expect("environment construction succeeds");
    scalar.reset().expect("reset succeeds");

    let write = BTreeMap::from([("length".to_owned(), InfoValue::F64(0.9))]);
    batch
        .set_lane_params_map(1, &write)
        .expect("set_lane_params_map succeeds");
    scalar
        .set_params_map(&write)
        .expect("set_params_map succeeds");
    assert_eq!(
        batch.lane_params_map(1).expect("lane_params_map succeeds"),
        scalar.params_map()
    );
    assert_ne!(
        batch.lane_params_map(0).expect("lane_params_map succeeds"),
        batch.lane_params_map(1).expect("lane_params_map succeeds")
    );
    for step_index in 0..8 {
        batch
            .step_discrete(&[1, 1])
            .expect("step_discrete succeeds");
        let step = scalar
            .step_action(NativeFamilyAction::Discrete(1))
            .expect("scalar step succeeds");
        assert_eq!(
            bits(step.observation.as_slice().expect("as_slice succeeds")),
            bits(
                batch
                    .lane_observation(1)
                    .expect("lane_observation succeeds")
            ),
            "step {step_index}"
        );
    }
    assert_ne!(
        bits(
            batch
                .lane_observation(0)
                .expect("lane_observation succeeds")
        ),
        bits(
            batch
                .lane_observation(1)
                .expect("lane_observation succeeds")
        ),
        "the written lane diverged from its twin"
    );

    // Refusals change nothing: a value outside the domain, an unknown name, a static field.
    let before = batch.lane_params_map(1).expect("lane_params_map succeeds");
    let nan = BTreeMap::from([("length".to_owned(), InfoValue::F64(f64::NAN))]);
    assert!(batch.set_lane_params_map(1, &nan).is_err());
    let unknown = BTreeMap::from([("no_such".to_owned(), InfoValue::F64(1.0))]);
    assert!(batch.set_lane_params_map(1, &unknown).is_err());
    assert!(
        batch.set_lane_params_map(2, &write).is_err(),
        "out of range"
    );
    let schema = batch.params_schema();
    let mut refused_static = false;
    for field in schema.fields() {
        if field.mutability.is_dynamic() {
            continue;
        }
        let value = if field.default_range.1 == field.default {
            field.default_range.0
        } else {
            field.default_range.1
        };
        let map = BTreeMap::from([(field.name.to_owned(), InfoValue::F64(value))]);
        assert!(scalar.set_params_map(&map).is_err(), "{}", field.name);
        assert!(
            batch.set_lane_params_map(1, &map).is_err(),
            "{}",
            field.name
        );
        refused_static = true;
    }
    assert!(refused_static, "CartPole publishes Static fields to refuse");
    assert_eq!(
        batch.lane_params_map(1).expect("lane_params_map succeeds"),
        before
    );
}

#[test]
fn the_batch_door_admits_like_the_vector_door() {
    let catalog = catalog();
    let id = "rs/classic_control/pendulum";
    assert!(
        catalog
            .make_batch(NativeVectorEnvConfig::new(id, 0))
            .is_err()
    );
    assert!(
        catalog
            .make_batch(NativeVectorEnvConfig::new("rs/no_such_env", 2))
            .is_err()
    );
    assert!(
        catalog
            .make_batch(NativeVectorEnvConfig::new(id, 2).with_worker_seeds([Some(1)]))
            .is_err()
    );
    assert!(
        catalog
            .make_batch(NativeVectorEnvConfig::new(id, 2).with_render_mode(RenderMode::Scene))
            .is_err(),
        "a batch takes no render mode"
    );
    assert!(
        catalog
            .make_batch(NativeVectorEnvConfig::new(id, 2).with_param("no_such", 1.0))
            .is_err()
    );
    // Construction-time overrides reach every lane, static fields included.
    let batch = catalog
        .make_batch(NativeVectorEnvConfig::new(id, 2).with_param("gravity", 4.0))
        .expect("batch construction succeeds");
    for lane in 0..2 {
        assert_eq!(
            batch
                .lane_params_map(lane)
                .expect("lane_params_map succeeds")
                .get("gravity"),
            Some(&InfoValue::F64(4.0))
        );
    }
    assert_eq!(batch.env_id(), id);
    assert_eq!(batch.max_episode_steps(), Some(200));
    assert_eq!(batch.observation_shape(), [3]);
    assert_eq!(batch.action_dim(), 1);
}

#[cfg(feature = "rapier")]
#[test]
fn owned_physics_rows_refuse_batch_construction_with_a_typed_error() {
    let catalog = catalog();
    for id in [
        "rs/physics/lander",
        "rs/physics/reacher",
        "rs/physics/pusher",
        "rs/physics/half_cheetah",
        "rs/physics/hopper",
        "rs/physics/walker2d",
        "rs/control_suite/finger_spin",
        "rs/physics/swimmer",
        "rs/classic_control/acrobot",
        #[cfg(feature = "rapier3d")]
        "rs/physics/ant",
        #[cfg(feature = "rapier3d")]
        "rs/physics/humanoid",
    ] {
        assert!(
            !catalog.supports_batch(id).expect("physics row resolves"),
            "{id}"
        );
        assert!(
            matches!(
                catalog.make_batch(NativeVectorEnvConfig::new(id, 2)),
                Err(GymnasiumError::UnsupportedEnvironmentCapability {
                    environment_id,
                    capability: "host batch construction",
                }) if environment_id == catalog.spec(id).unwrap().id()
            ),
            "{id} must report its unavailable host batch capability"
        );
    }
}
