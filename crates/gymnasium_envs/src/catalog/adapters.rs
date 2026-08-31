use gymnasium_core::{Env, GymnasiumResult, Registry, SyncVectorEnv, WrappedEnv};

use crate::classic_control::{
    register_acrobot, register_cart_pole, register_mountain_car, register_mountain_car_continuous,
    register_pendulum, register_point_mass, AcrobotEnv, CartPoleEnv, ClassicConfig,
    MountainCarContinuousEnv, MountainCarEnv, PendulumEnv, PointMassEnv, ACROBOT_ID, CART_POLE_ID,
    MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_ID, PENDULUM_ID, POINT_MASS_ID,
};

use super::{NativeActionKind, NativeEnvConfig, NativeVectorEnvConfig};

/// Closed set retained for the legacy discrete-action catalog surface.
///
/// Full discovery, including continuous environments, uses
/// `NativeEnvDescriptor` and `NativeActionKind`.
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

pub(super) enum AnyNativeContinuousEnvInner {
    Pendulum(WrappedEnv<PendulumEnv>),
    MountainCarContinuous(WrappedEnv<MountainCarContinuousEnv>),
    PointMass(WrappedEnv<PointMassEnv>),
}

pub(super) enum AnyNativeContinuousVectorEnvInner {
    Pendulum(SyncVectorEnv<WrappedEnv<PendulumEnv>>),
    MountainCarContinuous(SyncVectorEnv<WrappedEnv<MountainCarContinuousEnv>>),
    PointMass(SyncVectorEnv<WrappedEnv<PointMassEnv>>),
}

pub(super) struct NativeEnvAdapter {
    kind: NativeEnvKind,
    make: fn(&Registry, &NativeEnvConfig) -> GymnasiumResult<AnyNativeEnvInner>,
    make_vector: fn(
        &Registry,
        &NativeVectorEnvConfig,
        Vec<Option<u64>>,
    ) -> GymnasiumResult<AnyNativeVectorEnvInner>,
}

pub(super) struct NativeContinuousEnvAdapter {
    make: fn(&Registry, &NativeEnvConfig) -> GymnasiumResult<AnyNativeContinuousEnvInner>,
    make_vector: fn(
        &Registry,
        &NativeVectorEnvConfig,
        Vec<Option<u64>>,
    ) -> GymnasiumResult<AnyNativeContinuousVectorEnvInner>,
}

/// The single action-family construction owner of one registration entry.
pub(super) enum NativeFamilyAdapter {
    Discrete(NativeEnvAdapter),
    Continuous(NativeContinuousEnvAdapter),
}

impl NativeFamilyAdapter {
    pub(super) const fn action_kind(&self) -> NativeActionKind {
        match self {
            Self::Discrete(_) => NativeActionKind::Discrete,
            Self::Continuous(_) => NativeActionKind::Continuous,
        }
    }

    const fn discrete(&self) -> Option<&NativeEnvAdapter> {
        match self {
            Self::Discrete(adapter) => Some(adapter),
            Self::Continuous(_) => None,
        }
    }

    const fn continuous(&self) -> Option<&NativeContinuousEnvAdapter> {
        match self {
            Self::Continuous(adapter) => Some(adapter),
            Self::Discrete(_) => None,
        }
    }
}

/// One native environment's complete catalog registration.
///
/// Each entry owns everything a catalog addition needs: the canonical ID, the
/// spec registration (identity, aliases, episode limits, and the declared
/// typed render support consumed by the catalog's construction preflight), and
/// the single action-family construction adapter. Adding a native environment
/// means adding exactly one entry here; [`super::NativeEnvCatalog::new`]
/// verifies that the registered registry contents and this table stay a
/// one-to-one match.
pub(super) struct NativeEnvRegistration {
    id: &'static str,
    register: fn(&mut Registry) -> GymnasiumResult<()>,
    adapter: NativeFamilyAdapter,
}

impl NativeContinuousEnvAdapter {
    pub(super) fn make(
        &self,
        registry: &Registry,
        cfg: &NativeEnvConfig,
    ) -> GymnasiumResult<AnyNativeContinuousEnvInner> {
        (self.make)(registry, cfg)
    }

    pub(super) fn make_vector(
        &self,
        registry: &Registry,
        cfg: &NativeVectorEnvConfig,
        seeds: Vec<Option<u64>>,
    ) -> GymnasiumResult<AnyNativeContinuousVectorEnvInner> {
        (self.make_vector)(registry, cfg, seeds)
    }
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

/// Register every environment owned by the registration table.
pub(super) fn register_catalog_envs(registry: &mut Registry) -> GymnasiumResult<()> {
    for registration in &REGISTRATIONS {
        (registration.register)(registry)?;
    }
    Ok(())
}

/// Canonical IDs owned by the registration table, in registration order.
pub(super) fn registration_ids() -> impl Iterator<Item = &'static str> {
    REGISTRATIONS.iter().map(|registration| registration.id)
}

fn registration_for_id(id: &str) -> Option<&'static NativeEnvRegistration> {
    REGISTRATIONS
        .iter()
        .find(|registration| registration.id == id)
}

pub(super) fn action_kind_for_id(id: &str) -> Option<NativeActionKind> {
    registration_for_id(id).map(|registration| registration.adapter.action_kind())
}

pub(super) fn adapter_for_id(id: &str) -> Option<&'static NativeEnvAdapter> {
    registration_for_id(id).and_then(|registration| registration.adapter.discrete())
}

pub(super) fn continuous_adapter_for_id(id: &str) -> Option<&'static NativeContinuousEnvAdapter> {
    registration_for_id(id).and_then(|registration| registration.adapter.continuous())
}

/// The one registration table: spec registration, action family, and
/// scalar/vector construction for every native environment.
const REGISTRATIONS: [NativeEnvRegistration; 6] = [
    NativeEnvRegistration {
        id: CART_POLE_ID,
        register: register_cart_pole,
        adapter: NativeFamilyAdapter::Discrete(NativeEnvAdapter {
            kind: NativeEnvKind::CartPole,
            make: make_cart_pole,
            make_vector: make_cart_pole_vector,
        }),
    },
    NativeEnvRegistration {
        id: MOUNTAIN_CAR_ID,
        register: register_mountain_car,
        adapter: NativeFamilyAdapter::Discrete(NativeEnvAdapter {
            kind: NativeEnvKind::MountainCar,
            make: make_mountain_car,
            make_vector: make_mountain_car_vector,
        }),
    },
    NativeEnvRegistration {
        id: ACROBOT_ID,
        register: register_acrobot,
        adapter: NativeFamilyAdapter::Discrete(NativeEnvAdapter {
            kind: NativeEnvKind::Acrobot,
            make: make_acrobot,
            make_vector: make_acrobot_vector,
        }),
    },
    NativeEnvRegistration {
        id: PENDULUM_ID,
        register: register_pendulum,
        adapter: NativeFamilyAdapter::Continuous(NativeContinuousEnvAdapter {
            make: make_pendulum,
            make_vector: make_pendulum_vector,
        }),
    },
    NativeEnvRegistration {
        id: MOUNTAIN_CAR_CONTINUOUS_ID,
        register: register_mountain_car_continuous,
        adapter: NativeFamilyAdapter::Continuous(NativeContinuousEnvAdapter {
            make: make_mountain_car_continuous,
            make_vector: make_mountain_car_continuous_vector,
        }),
    },
    NativeEnvRegistration {
        id: POINT_MASS_ID,
        register: register_point_mass,
        adapter: NativeFamilyAdapter::Continuous(NativeContinuousEnvAdapter {
            make: make_point_mass,
            make_vector: make_point_mass_vector,
        }),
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

fn make_continuous_scalar<E>(
    registry: &Registry,
    cfg: &NativeEnvConfig,
    wrap: fn(WrappedEnv<E>) -> AnyNativeContinuousEnvInner,
) -> GymnasiumResult<AnyNativeContinuousEnvInner>
where
    E: Env + 'static,
    E::Config: ClassicConfig,
{
    let env_cfg = E::Config::from_seed_render(cfg.seed(), cfg.render_mode().clone());
    registry.make::<E>(cfg.env_id(), env_cfg).map(wrap)
}

fn make_continuous_vector<E>(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
    wrap: fn(SyncVectorEnv<WrappedEnv<E>>) -> AnyNativeContinuousVectorEnvInner,
) -> GymnasiumResult<AnyNativeContinuousVectorEnvInner>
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

fn make_pendulum(
    registry: &Registry,
    cfg: &NativeEnvConfig,
) -> GymnasiumResult<AnyNativeContinuousEnvInner> {
    make_continuous_scalar::<PendulumEnv>(registry, cfg, AnyNativeContinuousEnvInner::Pendulum)
}

fn make_pendulum_vector(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
) -> GymnasiumResult<AnyNativeContinuousVectorEnvInner> {
    make_continuous_vector::<PendulumEnv>(
        registry,
        cfg,
        seeds,
        AnyNativeContinuousVectorEnvInner::Pendulum,
    )
}

fn make_mountain_car_continuous(
    registry: &Registry,
    cfg: &NativeEnvConfig,
) -> GymnasiumResult<AnyNativeContinuousEnvInner> {
    make_continuous_scalar::<MountainCarContinuousEnv>(
        registry,
        cfg,
        AnyNativeContinuousEnvInner::MountainCarContinuous,
    )
}

fn make_mountain_car_continuous_vector(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
) -> GymnasiumResult<AnyNativeContinuousVectorEnvInner> {
    make_continuous_vector::<MountainCarContinuousEnv>(
        registry,
        cfg,
        seeds,
        AnyNativeContinuousVectorEnvInner::MountainCarContinuous,
    )
}

fn make_point_mass(
    registry: &Registry,
    cfg: &NativeEnvConfig,
) -> GymnasiumResult<AnyNativeContinuousEnvInner> {
    make_continuous_scalar::<PointMassEnv>(registry, cfg, AnyNativeContinuousEnvInner::PointMass)
}

fn make_point_mass_vector(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
) -> GymnasiumResult<AnyNativeContinuousVectorEnvInner> {
    make_continuous_vector::<PointMassEnv>(
        registry,
        cfg,
        seeds,
        AnyNativeContinuousVectorEnvInner::PointMass,
    )
}
