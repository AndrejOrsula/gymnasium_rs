use gymnasium_core::{Env, GymnasiumResult, Registry, SyncVectorEnv, WrappedEnv};

use crate::classic_control::{
    register_acrobot, register_cart_pole, register_mountain_car, AcrobotEnv, CartPoleEnv,
    ClassicConfig, MountainCarEnv, ACROBOT_ID, CART_POLE_ID, MOUNTAIN_CAR_ID,
};

use super::{NativeEnvConfig, NativeVectorEnvConfig};

/// Closed set of DISCRETE-ACTION Rust-native environments shipped by
/// `gymnasium_envs` (the type-erased catalog surface; continuous envs like
/// Pendulum live outside it — see the module doc of `catalog`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeEnvKind {
    CartPole,
    MountainCar,
    Acrobot,
}

impl NativeEnvKind {
    const ALL: [Self; 3] = [Self::CartPole, Self::MountainCar, Self::Acrobot];

    pub fn all() -> impl Iterator<Item = Self> {
        Self::ALL.into_iter()
    }

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::CartPole => CART_POLE_ID,
            Self::MountainCar => MOUNTAIN_CAR_ID,
            Self::Acrobot => ACROBOT_ID,
        }
    }

    pub(super) fn from_canonical_id(id: &str) -> Option<Self> {
        ADAPTERS
            .iter()
            .find(|adapter| adapter.id == id)
            .map(|adapter| adapter.kind)
    }
}

pub(super) enum AnyNativeEnvInner {
    CartPole(WrappedEnv<CartPoleEnv>),
    MountainCar(WrappedEnv<MountainCarEnv>),
    Acrobot(WrappedEnv<AcrobotEnv>),
}

pub(super) enum AnyNativeVectorEnvInner {
    CartPole(SyncVectorEnv<WrappedEnv<CartPoleEnv>>),
    MountainCar(SyncVectorEnv<WrappedEnv<MountainCarEnv>>),
    Acrobot(SyncVectorEnv<WrappedEnv<AcrobotEnv>>),
}

pub(super) struct NativeEnvAdapter {
    kind: NativeEnvKind,
    id: &'static str,
    register: fn(&mut Registry) -> GymnasiumResult<()>,
    make: fn(&Registry, &NativeEnvConfig) -> GymnasiumResult<AnyNativeEnvInner>,
    make_vector: fn(
        &Registry,
        &NativeVectorEnvConfig,
        Vec<Option<u64>>,
    ) -> GymnasiumResult<AnyNativeVectorEnvInner>,
}

impl NativeEnvAdapter {
    pub(super) const fn kind(&self) -> NativeEnvKind {
        self.kind
    }

    pub(super) fn make(
        &self,
        registry: &Registry,
        cfg: &NativeEnvConfig,
    ) -> GymnasiumResult<AnyNativeEnvInner> {
        (self.make)(registry, cfg)
    }

    pub(super) fn make_vector(
        &self,
        registry: &Registry,
        cfg: &NativeVectorEnvConfig,
        seeds: Vec<Option<u64>>,
    ) -> GymnasiumResult<AnyNativeVectorEnvInner> {
        (self.make_vector)(registry, cfg, seeds)
    }
}

/// Register exactly the envs the catalog can construct (the discrete adapters).
/// Continuous-action envs are intentionally absent so the catalog's discovery
/// surface (`ids`/`spec`/`aliases`) never advertises an id `make` would reject.
pub(super) fn register_catalog_envs(registry: &mut Registry) -> GymnasiumResult<()> {
    for adapter in &ADAPTERS {
        (adapter.register)(registry)?;
    }
    Ok(())
}

pub(super) fn adapter_for_kind(kind: NativeEnvKind) -> &'static NativeEnvAdapter {
    ADAPTERS
        .iter()
        .find(|adapter| adapter.kind == kind)
        .expect("every NativeEnvKind has a catalog adapter")
}

pub(super) fn adapter_for_id(id: &str) -> Option<&'static NativeEnvAdapter> {
    NativeEnvKind::from_canonical_id(id).map(adapter_for_kind)
}

const ADAPTERS: [NativeEnvAdapter; 3] = [
    NativeEnvAdapter {
        kind: NativeEnvKind::CartPole,
        id: CART_POLE_ID,
        register: register_cart_pole,
        make: make_cart_pole,
        make_vector: make_cart_pole_vector,
    },
    NativeEnvAdapter {
        kind: NativeEnvKind::MountainCar,
        id: MOUNTAIN_CAR_ID,
        register: register_mountain_car,
        make: make_mountain_car,
        make_vector: make_mountain_car_vector,
    },
    NativeEnvAdapter {
        kind: NativeEnvKind::Acrobot,
        id: ACROBOT_ID,
        register: register_acrobot,
        make: make_acrobot,
        make_vector: make_acrobot_vector,
    },
];

/// Build one scalar env of type `E` from a catalog config, wrapping the result
/// in the matching `AnyNativeEnvInner` variant. Every discrete env's factory is
/// this call with a different `E`/`wrap`.
fn make_scalar<E>(
    registry: &Registry,
    cfg: &NativeEnvConfig,
    wrap: fn(WrappedEnv<E>) -> AnyNativeEnvInner,
) -> GymnasiumResult<AnyNativeEnvInner>
where
    E: Env + 'static,
    E::Config: ClassicConfig,
{
    let env_cfg = E::Config::from_seed_render(cfg.seed(), cfg.render_mode().clone());
    registry.make::<E>(cfg.env_id(), env_cfg).map(wrap)
}

/// Vector counterpart of [`make_scalar`]: build one env of type `E` per seed and
/// wrap them in a `SyncVectorEnv`.
fn make_scalar_vector<E>(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
    wrap: fn(SyncVectorEnv<WrappedEnv<E>>) -> AnyNativeVectorEnvInner,
) -> GymnasiumResult<AnyNativeVectorEnvInner>
where
    E: Env + 'static,
    E::Config: ClassicConfig,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    let envs = seeds
        .into_iter()
        .map(|seed| {
            registry.make::<E>(
                cfg.env_id(),
                E::Config::from_seed_render(seed, cfg.render_mode().clone()),
            )
        })
        .collect::<GymnasiumResult<Vec<_>>>()?;
    SyncVectorEnv::from_envs(envs, cfg.auto_reset_mode()).map(wrap)
}

fn make_cart_pole(
    registry: &Registry,
    cfg: &NativeEnvConfig,
) -> GymnasiumResult<AnyNativeEnvInner> {
    make_scalar::<CartPoleEnv>(registry, cfg, AnyNativeEnvInner::CartPole)
}

fn make_cart_pole_vector(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
) -> GymnasiumResult<AnyNativeVectorEnvInner> {
    make_scalar_vector::<CartPoleEnv>(registry, cfg, seeds, AnyNativeVectorEnvInner::CartPole)
}

fn make_mountain_car(
    registry: &Registry,
    cfg: &NativeEnvConfig,
) -> GymnasiumResult<AnyNativeEnvInner> {
    make_scalar::<MountainCarEnv>(registry, cfg, AnyNativeEnvInner::MountainCar)
}

fn make_mountain_car_vector(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
) -> GymnasiumResult<AnyNativeVectorEnvInner> {
    make_scalar_vector::<MountainCarEnv>(registry, cfg, seeds, AnyNativeVectorEnvInner::MountainCar)
}

fn make_acrobot(registry: &Registry, cfg: &NativeEnvConfig) -> GymnasiumResult<AnyNativeEnvInner> {
    make_scalar::<AcrobotEnv>(registry, cfg, AnyNativeEnvInner::Acrobot)
}

fn make_acrobot_vector(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
) -> GymnasiumResult<AnyNativeVectorEnvInner> {
    make_scalar_vector::<AcrobotEnv>(registry, cfg, seeds, AnyNativeVectorEnvInner::Acrobot)
}
