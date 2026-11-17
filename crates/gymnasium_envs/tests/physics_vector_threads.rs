//! Threaded Rapier vector steps against serial ones. Every worker owns its world, so
//! `SyncVectorEnv::step_threaded` must return bit-identical outputs to `VectorEnv::step` for the
//! same seeds and actions, at 1, 8, 64 and 1,024 lanes and through autoresets in both modes; the
//! catalog's Rapier-gated rows, which step threaded, must match a serial vector built from the
//! registry: Lander and Pusher, and one articulated row per mechanism (the planar Gymnasium
//! Hopper, the analytic-chain Gymnasium Swimmer and, with `rapier3d`, the spatial Ant) at 64
//! lanes in both autoreset modes.
#![cfg(feature = "rapier")]

use std::num::NonZeroUsize;
use std::thread;

use gymnasium_core::{
    Env, GymnasiumResult, Info, Registry, SyncVectorEnv, TimeLimit, VectorAutoResetMode, VectorEnv,
    VectorInfo, VectorResetOptions, VectorStepReturn, WrappedEnv,
};
use gymnasium_envs::physics::{
    LANDER_ID, LanderConfig, LanderContinuousConfig, LanderContinuousEnv, LanderEnv, PUSHER_ID,
    PusherConfig, PusherEnv, ReacherConfig, ReacherEnv, register_lander, register_pusher,
};
use gymnasium_envs::{NativeEnvCatalog, NativeVectorEnvConfig};
use ndarray::{ArrayD, IxDyn};

type Obs = ArrayD<f32>;

const SEED: u64 = 0x5eed_0b5e;

/// Everything a vector step returns, floats as bits.
#[derive(Debug, PartialEq)]
struct Snapshot {
    observations: Vec<u32>,
    rewards: Vec<u32>,
    terminations: Vec<bool>,
    truncations: Vec<bool>,
    infos: VectorInfo,
    auto_reset_mask: Vec<bool>,
    final_observation_mask: Vec<bool>,
    final_observations: Option<Vec<u32>>,
    final_infos: VectorInfo,
}

fn bits(values: &Obs) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn snapshot<V>(step: &VectorStepReturn<V>) -> Snapshot
where
    V: VectorEnv<BatchedTensorLike = Obs, RewardType = f32>,
{
    Snapshot {
        observations: bits(&step.observations),
        rewards: step.rewards.iter().map(|reward| reward.to_bits()).collect(),
        terminations: step.terminations.clone(),
        truncations: step.truncations.clone(),
        infos: step.infos.clone(),
        auto_reset_mask: step.auto_reset_mask.clone(),
        final_observation_mask: step.final_observation_mask.clone(),
        final_observations: step.final_observations.as_ref().map(bits),
        final_infos: step.final_infos.clone(),
    }
}

/// `SplitMix64`: an action stream independent of the environments' own generators.
struct Mix(u64);

impl Mix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[low, 1)`.
    fn uniform(&mut self, low: f32) -> f32 {
        let unit = (self.next_u64() >> 40) as f32 / (1_u64 << 24) as f32;
        (1.0 - low).mul_add(unit, low)
    }
}

/// One Rapier row: how to build a seeded environment and a batched action.
struct Row<E: Env> {
    name: &'static str,
    make: fn(u64) -> GymnasiumResult<E>,
    actions: fn(usize, &mut Mix) -> E::ActionTensorLike,
}

fn discrete_actions(lanes: usize, mix: &mut Mix) -> ArrayD<usize> {
    ArrayD::from_shape_vec(
        IxDyn(&[lanes, 1]),
        (0..lanes).map(|_| (mix.next_u64() % 4) as usize).collect(),
    )
    .expect("discrete action tensor shape matches")
}

/// Both Lander thrusters in `[0, 1)`, inside the continuous Lander's bounds.
fn thrust_actions(lanes: usize, mix: &mut Mix) -> ArrayD<f32> {
    ArrayD::from_shape_vec(
        IxDyn(&[lanes, 2]),
        (0..2 * lanes).map(|_| mix.uniform(0.0)).collect(),
    )
    .expect("thrust action tensor shape matches")
}

fn torque_actions(lanes: usize, mix: &mut Mix) -> ArrayD<f32> {
    ArrayD::from_shape_vec(
        IxDyn(&[lanes, 2]),
        (0..2 * lanes).map(|_| mix.uniform(-1.0)).collect(),
    )
    .expect("torque action tensor shape matches")
}

fn lander() -> Row<LanderEnv> {
    Row {
        name: "lander",
        make: |seed| {
            LanderEnv::new(LanderConfig {
                seed: Some(seed),
                ..LanderConfig::default()
            })
        },
        actions: discrete_actions,
    }
}

fn lander_continuous() -> Row<LanderContinuousEnv> {
    Row {
        name: "lander_continuous",
        make: |seed| {
            LanderContinuousEnv::new(LanderContinuousConfig {
                seed: Some(seed),
                ..LanderContinuousConfig::default()
            })
        },
        actions: thrust_actions,
    }
}

fn reacher() -> Row<ReacherEnv> {
    Row {
        name: "reacher",
        make: |seed| {
            ReacherEnv::new(ReacherConfig {
                seed: Some(seed),
                ..ReacherConfig::default()
            })
        },
        actions: torque_actions,
    }
}

fn pusher() -> Row<PusherEnv> {
    Row {
        name: "pusher",
        make: |seed| {
            PusherEnv::new(PusherConfig {
                seed: Some(seed),
                ..PusherConfig::default()
            })
        },
        actions: torque_actions,
    }
}

/// A reset vector of `lanes` worlds seeded `SEED + lane`, each truncated after `limit` steps so
/// every run crosses autoresets.
fn vector<E>(
    row: &Row<E>,
    lanes: usize,
    limit: u64,
    mode: VectorAutoResetMode,
) -> SyncVectorEnv<WrappedEnv<E>>
where
    E: Env<InfoType = Info> + 'static,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    let make = row.make;
    let mut env = SyncVectorEnv::from_env_fns(
        (0..lanes as u64).map(|lane| {
            move || -> GymnasiumResult<WrappedEnv<E>> {
                Ok(WrappedEnv::new(make(SEED + lane)?).with_wrapper(TimeLimit::new(limit)))
            }
        }),
        mode,
    )
    .expect("vector construction succeeds");
    env.reset(VectorResetOptions::new())
        .expect("vector reset succeeds");
    env
}

/// Step one serial vector and one threaded vector per entry of `thread_counts` in lockstep for
/// `steps` steps and require every output to match bit for bit.
fn assert_threaded_matches_serial<E>(
    row: &Row<E>,
    lanes: usize,
    steps: usize,
    limit: u64,
    mode: VectorAutoResetMode,
    thread_counts: &[NonZeroUsize],
) where
    E: Env<InfoType = Info, TensorLike = Obs, RewardType = f32> + Send + 'static,
    E::ActionTensorLike: Clone + Send,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    let mut serial = vector(row, lanes, limit, mode);
    let mut threaded = thread_counts
        .iter()
        .map(|&threads| (threads, vector(row, lanes, limit, mode)))
        .collect::<Vec<_>>();
    let mut mix = Mix(SEED ^ lanes as u64);
    let mut ended = 0_usize;
    for step in 0..steps {
        let actions = (row.actions)(lanes, &mut mix);
        let expected = snapshot(
            &serial
                .step(actions.clone())
                .expect("serial vector step succeeds"),
        );
        for (threads, env) in &mut threaded {
            let actual = snapshot(
                &env.step_threaded(actions.clone(), *threads)
                    .expect("threaded vector step succeeds"),
            );
            assert!(
                actual == expected,
                "{} at {lanes} lanes, {threads} threads, {mode:?}: step {step} diverged",
                row.name
            );
        }
        ended += expected
            .final_observation_mask
            .iter()
            .filter(|&&end| end)
            .count();
    }
    assert!(
        ended >= lanes,
        "{} at {lanes} lanes: only {ended} episodes ended, so the run crossed no autoreset",
        row.name
    );
}

fn threads(count: usize) -> NonZeroUsize {
    NonZeroUsize::new(count).expect("thread count is nonzero")
}

fn available() -> NonZeroUsize {
    thread::available_parallelism().unwrap_or(NonZeroUsize::MIN)
}

fn assert_row<E>(row: &Row<E>, huge_mode: VectorAutoResetMode)
where
    E: Env<InfoType = Info, TensorLike = Obs, RewardType = f32> + Send + 'static,
    E::ActionTensorLike: Clone + Send,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    for mode in [VectorAutoResetMode::NextStep, VectorAutoResetMode::SameStep] {
        for lanes in [1, 8, 64] {
            assert_threaded_matches_serial(row, lanes, 16, 5, mode, &[threads(3), available()]);
        }
    }
    // 1,024 worlds are slow in a debug build: three steps, truncated after two, still end and
    // autoreset every lane.
    assert_threaded_matches_serial(row, 1_024, 3, 2, huge_mode, &[available()]);
}

#[test]
fn threaded_lander_steps_match_serial_steps() {
    assert_row(&lander(), VectorAutoResetMode::NextStep);
}

#[test]
fn threaded_lander_continuous_steps_match_serial_steps() {
    assert_row(&lander_continuous(), VectorAutoResetMode::SameStep);
}

#[test]
fn threaded_reacher_steps_match_serial_steps() {
    assert_row(&reacher(), VectorAutoResetMode::NextStep);
}

#[test]
fn threaded_pusher_steps_match_serial_steps() {
    assert_row(&pusher(), VectorAutoResetMode::SameStep);
}

/// A serial vector of registry-built (registered wrappers included) environments, seeded as the
/// catalog seeds its workers. `options` is the row's complete option combination: a registry
/// resolves a bare row ID only to the combination declared default, which a lone non-default
/// registration (discrete Lander) is not.
fn registry_vector<E>(
    register: fn(&mut Registry) -> GymnasiumResult<()>,
    id: &str,
    options: &[(&str, &str)],
    config: fn(u64) -> E::Config,
    seeds: &[u64],
) -> SyncVectorEnv<WrappedEnv<E>>
where
    E: Env<InfoType = Info> + 'static,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    let mut registry = Registry::new();
    register(&mut registry).expect("physics environment registers");
    let registry = &registry;
    let identity = &gymnasium_core::EnvIdentity::new(
        id,
        options
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect(),
    );
    let mut env = SyncVectorEnv::from_env_fns(
        seeds
            .iter()
            .map(|&seed| move || registry.make_with_identity::<E>(identity, config(seed))),
        VectorAutoResetMode::NextStep,
    )
    .expect("registry vector construction succeeds");
    env.reset(VectorResetOptions::new())
        .expect("registry vector reset succeeds");
    env
}

const CATALOG_STEPS: usize = 40;

fn catalog_seeds() -> Vec<u64> {
    (0..8).map(|lane| SEED + 17 * lane).collect()
}

fn catalog_config(id: &str) -> NativeVectorEnvConfig {
    NativeVectorEnvConfig::new(id, 8)
        .with_worker_seeds(catalog_seeds().into_iter().map(Some).collect::<Vec<_>>())
        .with_auto_reset_mode(VectorAutoResetMode::NextStep)
}

#[test]
fn the_catalog_lander_vector_matches_a_serial_registry_vector() {
    let catalog = NativeEnvCatalog::new().expect("native catalog registers");
    let mut actual = catalog
        .make_vector(catalog_config(LANDER_ID).with_option("action", "discrete"))
        .expect("catalog Lander vector constructs");
    actual
        .reset(VectorResetOptions::new())
        .expect("catalog Lander vector resets");
    let mut expected = registry_vector::<LanderEnv>(
        register_lander,
        LANDER_ID,
        &[("action", "discrete"), ("dynamics", "fixed")],
        |seed| LanderConfig {
            seed: Some(seed),
            ..LanderConfig::default()
        },
        &catalog_seeds(),
    );
    let mut mix = Mix(SEED);
    for step in 0..CATALOG_STEPS {
        let actions = discrete_actions(8, &mut mix);
        assert_eq!(
            snapshot(
                &actual
                    .step(actions.clone())
                    .expect("catalog Lander vector step succeeds")
            ),
            snapshot(
                &expected
                    .step(actions)
                    .expect("registry Lander vector step succeeds")
            ),
            "catalog Lander diverged at step {step}"
        );
    }
}

#[test]
fn the_catalog_pusher_vector_matches_a_serial_registry_vector() {
    let catalog = NativeEnvCatalog::new().expect("native catalog registers");
    let mut actual = catalog
        .make_continuous_vector(catalog_config(PUSHER_ID))
        .expect("catalog Pusher vector constructs");
    actual
        .reset(VectorResetOptions::new())
        .expect("catalog Pusher vector resets");
    let mut expected = registry_vector::<PusherEnv>(
        register_pusher,
        PUSHER_ID,
        &[],
        |seed| PusherConfig {
            seed: Some(seed),
            ..PusherConfig::default()
        },
        &catalog_seeds(),
    );
    let mut mix = Mix(SEED);
    for step in 0..CATALOG_STEPS {
        let actions = torque_actions(8, &mut mix);
        assert_eq!(
            snapshot(
                &actual
                    .step(actions.clone())
                    .expect("catalog Pusher vector step succeeds")
            ),
            snapshot(
                &expected
                    .step(actions)
                    .expect("registry Pusher vector step succeeds")
            ),
            "catalog Pusher diverged at step {step}"
        );
    }
}

/// Step the catalog's threaded vector of an articulated row against a serial registry vector of
/// the same seeds for [`CATALOG_STEPS`] steps at 64 lanes, in `mode`.
macro_rules! articulated_catalog_matches {
    ($env:ty, $config:ty, $id:expr, $nu:expr, $mode:expr) => {{
        const LANES: usize = 64;
        let seeds: Vec<u64> = (0..LANES as u64).map(|lane| SEED + 31 * lane).collect();
        let catalog = NativeEnvCatalog::new().expect("native catalog registers");
        let mut actual = catalog
            .make_continuous_vector(
                NativeVectorEnvConfig::new($id, LANES)
                    .with_worker_seeds(seeds.iter().copied().map(Some).collect::<Vec<_>>())
                    .with_auto_reset_mode($mode),
            )
            .expect("catalog vector constructs");
        actual
            .reset(VectorResetOptions::new())
            .expect("catalog vector resets");
        let mut registry = Registry::new();
        <$env>::register(&mut registry).expect("row registers");
        let registry = &registry;
        let mut expected = SyncVectorEnv::from_env_fns(
            seeds.iter().map(|&seed| {
                move || registry.make::<$env>($id, <$config>::default().with_seed(seed))
            }),
            $mode,
        )
        .expect("registry vector construction succeeds");
        expected
            .reset(VectorResetOptions::new())
            .expect("registry vector resets");
        let mut mix = Mix(SEED);
        for step in 0..CATALOG_STEPS {
            let actions = ArrayD::from_shape_vec(
                IxDyn(&[LANES, $nu]),
                (0..LANES * $nu).map(|_| mix.uniform(-1.0)).collect(),
            )
            .expect("action tensor shape matches");
            assert_eq!(
                snapshot(&actual.step(actions.clone()).expect("catalog step succeeds")),
                snapshot(&expected.step(actions).expect("registry step succeeds")),
                "{} diverged at step {step} in {:?}",
                $id,
                $mode
            );
        }
    }};
}

#[test]
fn the_catalog_articulated_vectors_match_serial_registry_vectors() {
    use gymnasium_envs::{
        HOPPER_ID, HopperConfig, HopperEnv, SWIMMER_ID, SwimmerConfig, SwimmerEnv,
    };

    for mode in [VectorAutoResetMode::NextStep, VectorAutoResetMode::SameStep] {
        articulated_catalog_matches!(HopperEnv, HopperConfig, HOPPER_ID, 3, mode);
        articulated_catalog_matches!(SwimmerEnv, SwimmerConfig, SWIMMER_ID, 2, mode);
    }
}

#[cfg(feature = "rapier3d")]
#[test]
fn the_catalog_ant_vector_matches_a_serial_registry_vector() {
    use gymnasium_envs::{ANT_ID, AntConfig, AntEnv};

    for mode in [VectorAutoResetMode::NextStep, VectorAutoResetMode::SameStep] {
        articulated_catalog_matches!(AntEnv, AntConfig, ANT_ID, 8, mode);
    }
}
