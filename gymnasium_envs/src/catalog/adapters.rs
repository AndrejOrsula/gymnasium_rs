use gymnasium_core::{GymnasiumResult, Registry, RenderMode, SyncVectorEnv, WrappedEnv};

use crate::classic_control::{
    CartPoleConfig, CartPoleEnv, DiscreteAction, MountainCarConfig, MountainCarEnv, CART_POLE_ID,
    MOUNTAIN_CAR_ID,
};

use super::{NativeEnvConfig, NativeVectorEnvConfig};

/// Closed set of Rust-native environments shipped by `gymnasium_envs`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeEnvKind {
    CartPole,
    MountainCar,
}

impl NativeEnvKind {
    const ALL: [Self; 2] = [Self::CartPole, Self::MountainCar];

    pub fn all() -> impl Iterator<Item = Self> {
        Self::ALL.into_iter()
    }

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::CartPole => CART_POLE_ID,
            Self::MountainCar => MOUNTAIN_CAR_ID,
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
}

pub(super) enum AnyNativeVectorEnvInner {
    CartPole(SyncVectorEnv<WrappedEnv<CartPoleEnv>>),
    MountainCar(SyncVectorEnv<WrappedEnv<MountainCarEnv>>),
}

pub(super) struct NativeEnvAdapter {
    kind: NativeEnvKind,
    id: &'static str,
    make: fn(&Registry, &NativeEnvConfig) -> GymnasiumResult<AnyNativeEnvInner>,
    make_vector: fn(
        &Registry,
        &NativeVectorEnvConfig,
        Vec<Option<u64>>,
    ) -> GymnasiumResult<AnyNativeVectorEnvInner>,
    discrete_action: fn(usize) -> GymnasiumResult<DiscreteAction>,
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

    pub(super) fn discrete_action(&self, action: usize) -> GymnasiumResult<DiscreteAction> {
        (self.discrete_action)(action)
    }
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

const ADAPTERS: [NativeEnvAdapter; 2] = [
    NativeEnvAdapter {
        kind: NativeEnvKind::CartPole,
        id: CART_POLE_ID,
        make: make_cart_pole,
        make_vector: make_cart_pole_vector,
        discrete_action: CartPoleEnv::action,
    },
    NativeEnvAdapter {
        kind: NativeEnvKind::MountainCar,
        id: MOUNTAIN_CAR_ID,
        make: make_mountain_car,
        make_vector: make_mountain_car_vector,
        discrete_action: MountainCarEnv::action,
    },
];

fn make_cart_pole(
    registry: &Registry,
    cfg: &NativeEnvConfig,
) -> GymnasiumResult<AnyNativeEnvInner> {
    let env_cfg = cart_pole_config(cfg.seed(), cfg.render_mode().clone());
    registry
        .make::<CartPoleEnv>(cfg.env_id(), env_cfg)
        .map(AnyNativeEnvInner::CartPole)
}

fn make_mountain_car(
    registry: &Registry,
    cfg: &NativeEnvConfig,
) -> GymnasiumResult<AnyNativeEnvInner> {
    let env_cfg = mountain_car_config(cfg.seed(), cfg.render_mode().clone());
    registry
        .make::<MountainCarEnv>(cfg.env_id(), env_cfg)
        .map(AnyNativeEnvInner::MountainCar)
}

fn make_cart_pole_vector(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
) -> GymnasiumResult<AnyNativeVectorEnvInner> {
    let envs = seeds
        .into_iter()
        .map(|seed| {
            registry.make::<CartPoleEnv>(
                cfg.env_id(),
                cart_pole_config(seed, cfg.render_mode().clone()),
            )
        })
        .collect::<GymnasiumResult<Vec<_>>>()?;
    SyncVectorEnv::from_envs(envs, cfg.auto_reset_mode()).map(AnyNativeVectorEnvInner::CartPole)
}

fn make_mountain_car_vector(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
) -> GymnasiumResult<AnyNativeVectorEnvInner> {
    let envs = seeds
        .into_iter()
        .map(|seed| {
            registry.make::<MountainCarEnv>(
                cfg.env_id(),
                mountain_car_config(seed, cfg.render_mode().clone()),
            )
        })
        .collect::<GymnasiumResult<Vec<_>>>()?;
    SyncVectorEnv::from_envs(envs, cfg.auto_reset_mode()).map(AnyNativeVectorEnvInner::MountainCar)
}

fn cart_pole_config(seed: Option<u64>, render_mode: RenderMode) -> CartPoleConfig {
    let mut cfg = CartPoleConfig::default().with_render_mode(render_mode);
    if let Some(seed) = seed {
        cfg = cfg.with_seed(seed);
    }
    cfg
}

fn mountain_car_config(seed: Option<u64>, render_mode: RenderMode) -> MountainCarConfig {
    let mut cfg = MountainCarConfig::default().with_render_mode(render_mode);
    if let Some(seed) = seed {
        cfg = cfg.with_seed(seed);
    }
    cfg
}
