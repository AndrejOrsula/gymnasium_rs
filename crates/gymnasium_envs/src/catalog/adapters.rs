use std::collections::BTreeMap;

use gymnasium_core::{
    Env, EnvParams, GymnasiumResult, InfoValue, ParamSchema, Registry, RenderMode, SyncVectorEnv,
    WrappedEnv,
};

use crate::classic_control::{
    ACROBOT_ID, AcrobotEnv, CART_POLE_ID, CartPoleEnv, ClassicConfig, FLAPPY_ID, FlappyEnv,
    MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_ID, MountainCarContinuousEnv, MountainCarEnv,
    PENDULUM_ID, POINT_MASS_ID, PendulumEnv, PointMassEnv, acrobot_params::AcrobotParams,
    cart_pole_params::CartPoleParams, flappy_params::FlappyParams,
    mountain_car_continuous_params::MountainCarContinuousParams,
    mountain_car_params::MountainCarParams, pendulum_params::PendulumParams,
    point_mass_params::PointMassParams, register_acrobot, register_cart_pole, register_flappy,
    register_mountain_car, register_mountain_car_continuous, register_pendulum,
    register_point_mass,
};

use super::{
    NativeActionKind, NativeBoxBounds, NativeCapability, NativeEnvCapabilities, NativeEnvConfig,
    NativeSpaceSchema, NativeVectorEnvConfig,
};

/// Closed set retained for the legacy discrete-action catalog surface.
///
/// Full discovery, including continuous environments, uses
/// `NativeEnvDescriptor` and `NativeActionKind`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeEnvKind {
    CartPole,
    MountainCar,
    Acrobot,
    Flappy,
}

impl NativeEnvKind {
    const ALL: [Self; 4] = [
        Self::CartPole,
        Self::MountainCar,
        Self::Acrobot,
        Self::Flappy,
    ];

    pub fn all() -> impl Iterator<Item = Self> {
        Self::ALL.into_iter()
    }

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::CartPole => CART_POLE_ID,
            Self::MountainCar => MOUNTAIN_CAR_ID,
            Self::Acrobot => ACROBOT_ID,
            Self::Flappy => FLAPPY_ID,
        }
    }
}

pub(super) enum AnyNativeEnvInner {
    CartPole(WrappedEnv<CartPoleEnv>),
    MountainCar(WrappedEnv<MountainCarEnv>),
    Acrobot(WrappedEnv<AcrobotEnv>),
    Flappy(WrappedEnv<FlappyEnv>),
}

pub(super) enum AnyNativeVectorEnvInner {
    CartPole(SyncVectorEnv<WrappedEnv<CartPoleEnv>>),
    MountainCar(SyncVectorEnv<WrappedEnv<MountainCarEnv>>),
    Acrobot(SyncVectorEnv<WrappedEnv<AcrobotEnv>>),
    Flappy(SyncVectorEnv<WrappedEnv<FlappyEnv>>),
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
    action_schema: NativeSpaceSchema,
    observation_schema: NativeSpaceSchema,
    capabilities: NativeEnvCapabilities,
    /// Parameter schema this row publishes during discovery, before construction.
    params_schema: fn() -> ParamSchema,
}

impl NativeEnvRegistration {
    pub(super) const fn descriptor_metadata(
        &self,
    ) -> (NativeSpaceSchema, NativeSpaceSchema, NativeEnvCapabilities) {
        (
            self.action_schema,
            self.observation_schema,
            self.capabilities,
        )
    }

    pub(super) const fn action_kind(&self) -> NativeActionKind {
        self.adapter.action_kind()
    }

    /// The row's parameter-schema constructor, forwarded to the descriptor owner.
    pub(super) const fn params_schema_fn(&self) -> fn() -> ParamSchema {
        self.params_schema
    }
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

/// A catalog row with no host implementation.
///
/// Resident-only rows are discoverable and carry truthful capabilities, but they are deliberately
/// absent from the [`Registry`]: registering them would export them to Python and would make the
/// erased `make_*` doors look constructible. Discovery says the environment exists and what it
/// needs; construction stays on the concrete device-aware type.
pub(super) struct NativeResidentRegistration {
    pub(super) id: &'static str,
    pub(super) entry_point: &'static str,
    /// The action family is derived from `action_schema`, exactly as it is for host rows, so it
    /// is deliberately not stored twice.
    pub(super) action_schema: NativeSpaceSchema,
    pub(super) observation_schema: NativeSpaceSchema,
    pub(super) capabilities: NativeEnvCapabilities,
    /// Parameter schema this resident row publishes during discovery.
    pub(super) params_schema: fn() -> ParamSchema,
}

/// Flappy is a 16x16 single-channel pixel environment with a two-action discrete space.
const FLAPPY_ACTION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Discrete {
    shape: &[1],
    start: 0,
    n: 2,
};

const FLAPPY_OBSERVATION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Box {
    shape: &[1, 16, 16],
    bounds: NativeBoxBounds::Identical {
        low: 0.0,
        high: 1.0,
    },
};

/// Rows that ship no host implementation. Empty since Flappy gained its host twin; the seam stays
/// so discovery keeps refusing host construction for any future device-only row.
const RESIDENT_REGISTRATIONS: [NativeResidentRegistration; 0] = [];

/// Canonical IDs of the rows that ship no host implementation, in table order.
pub(super) fn resident_registration_ids() -> impl Iterator<Item = &'static str> {
    RESIDENT_REGISTRATIONS
        .iter()
        .map(|registration| registration.id)
}

pub(super) fn resident_registration_for_id(
    id: &str,
) -> Option<&'static NativeResidentRegistration> {
    RESIDENT_REGISTRATIONS
        .iter()
        .find(|registration| registration.id == id)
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

pub(super) fn registration_for_id(id: &str) -> Option<&'static NativeEnvRegistration> {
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

const SHAPE_1: &[usize] = &[1];
const SHAPE_2: &[usize] = &[2];
const SHAPE_3: &[usize] = &[3];
const SHAPE_4: &[usize] = &[4];
const SHAPE_6: &[usize] = &[6];

/// Keep this list in lockstep with `classic_control::finish_spec`: these are
/// the modes every host classic-control implementation actually dispatches.
const CLASSIC_CONTROL_RENDER_MODES: &[RenderMode] = &[
    RenderMode::None,
    RenderMode::Text,
    RenderMode::Human,
    RenderMode::Scene,
];

const CART_POLE_THETA_BOUND: f32 = (12.0_f64 * 2.0 * std::f64::consts::PI / 360.0 * 2.0) as f32;
// The published observation bounds normalize against the schema defaults, not against a
// constructed environment's parameters, so a descriptor stays byte-stable.
const ACROBOT_MAX_VEL_1: f32 = crate::classic_control::acrobot_params::DEFAULT_MAX_VEL_1 as f32;
const ACROBOT_MAX_VEL_2: f32 = crate::classic_control::acrobot_params::DEFAULT_MAX_VEL_2 as f32;

const CART_POLE_OBSERVATION_BOUNDS: &[(f32, f32)] = &[
    (-4.8, 4.8),
    (f32::NEG_INFINITY, f32::INFINITY),
    (-CART_POLE_THETA_BOUND, CART_POLE_THETA_BOUND),
    (f32::NEG_INFINITY, f32::INFINITY),
];
const MOUNTAIN_CAR_OBSERVATION_BOUNDS: &[(f32, f32)] = &[(-1.2, 0.6), (-0.07, 0.07)];
const ACROBOT_OBSERVATION_BOUNDS: &[(f32, f32)] = &[
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-ACROBOT_MAX_VEL_1, ACROBOT_MAX_VEL_1),
    (-ACROBOT_MAX_VEL_2, ACROBOT_MAX_VEL_2),
];
const PENDULUM_OBSERVATION_BOUNDS: &[(f32, f32)] = &[(-1.0, 1.0), (-1.0, 1.0), (-8.0, 8.0)];
const MOUNTAIN_CAR_CONTINUOUS_OBSERVATION_BOUNDS: &[(f32, f32)] = &[(-1.2, 0.6), (-0.07, 0.07)];
const POINT_MASS_ACTION_BOUNDS: &[(f32, f32)] = &[(-1.0, 1.0), (-2.0, 2.0)];
const POINT_MASS_OBSERVATION_BOUNDS: &[(f32, f32)] =
    &[(-3.0, 3.0), (-3.0, 3.0), (-5.0, 5.0), (-5.0, 5.0)];

const CART_POLE_ACTION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Discrete {
    shape: SHAPE_1,
    start: 0,
    n: 2,
};
const MOUNTAIN_CAR_ACTION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Discrete {
    shape: SHAPE_1,
    start: 0,
    n: 3,
};
const ACROBOT_ACTION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Discrete {
    shape: SHAPE_1,
    start: 0,
    n: 3,
};
const PENDULUM_ACTION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Box {
    shape: SHAPE_1,
    bounds: super::NativeBoxBounds::Identical {
        low: -2.0,
        high: 2.0,
    },
};
const MOUNTAIN_CAR_CONTINUOUS_ACTION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Box {
    shape: SHAPE_1,
    bounds: super::NativeBoxBounds::Identical {
        low: -1.0,
        high: 1.0,
    },
};
const POINT_MASS_ACTION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Box {
    shape: SHAPE_2,
    bounds: super::NativeBoxBounds::Independent {
        bounds: POINT_MASS_ACTION_BOUNDS,
    },
};

const CART_POLE_OBSERVATION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Box {
    shape: SHAPE_4,
    bounds: super::NativeBoxBounds::Independent {
        bounds: CART_POLE_OBSERVATION_BOUNDS,
    },
};
const MOUNTAIN_CAR_OBSERVATION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Box {
    shape: SHAPE_2,
    bounds: super::NativeBoxBounds::Independent {
        bounds: MOUNTAIN_CAR_OBSERVATION_BOUNDS,
    },
};
const ACROBOT_OBSERVATION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Box {
    shape: SHAPE_6,
    bounds: super::NativeBoxBounds::Independent {
        bounds: ACROBOT_OBSERVATION_BOUNDS,
    },
};
const PENDULUM_OBSERVATION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Box {
    shape: SHAPE_3,
    bounds: super::NativeBoxBounds::Independent {
        bounds: PENDULUM_OBSERVATION_BOUNDS,
    },
};
const MOUNTAIN_CAR_CONTINUOUS_OBSERVATION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Box {
    shape: SHAPE_2,
    bounds: super::NativeBoxBounds::Independent {
        bounds: MOUNTAIN_CAR_CONTINUOUS_OBSERVATION_BOUNDS,
    },
};
const POINT_MASS_OBSERVATION_SCHEMA: NativeSpaceSchema = NativeSpaceSchema::Box {
    shape: SHAPE_4,
    bounds: super::NativeBoxBounds::Independent {
        bounds: POINT_MASS_OBSERVATION_BOUNDS,
    },
};

const fn dataset_capability() -> NativeCapability {
    if cfg!(feature = "dataset") {
        NativeCapability::Supported
    } else {
        NativeCapability::RequiresFeature { feature: "dataset" }
    }
}

const VECTOR_PREVIEW_UNSUPPORTED: NativeCapability = NativeCapability::Unsupported {
    reason: "vector text preview is not provided by the native catalog",
};
const RESIDENT_EXECUTION_UNSUPPORTED: NativeCapability = NativeCapability::Unsupported {
    reason: "this environment ships no device-resident implementation",
};

/// Whether a device-resident twin of this row can execute here.
///
/// A resident row is discoverable but never constructible through the erased `make_*` doors: its
/// implementation is a concrete device-aware type with a `(num_envs, seed, device)` constructor
/// that external consumers hold directly. Discovery says the twin exists and what it needs;
/// construction stays typed.
const fn resident_capability() -> NativeCapability {
    if cfg!(feature = "cubecl-wgpu") {
        NativeCapability::Supported
    } else {
        NativeCapability::RequiresFeature {
            feature: "cubecl-wgpu",
        }
    }
}

const fn discrete_capabilities_with_resident(
    fps: u32,
    resident_execution: NativeCapability,
) -> NativeEnvCapabilities {
    NativeEnvCapabilities::new(
        CLASSIC_CONTROL_RENDER_MODES,
        Some(fps),
        NativeCapability::Supported,
        VECTOR_PREVIEW_UNSUPPORTED,
        dataset_capability(),
        dataset_capability(),
        dataset_capability(),
        dataset_capability(),
        NativeCapability::Supported,
        NativeCapability::Supported,
        resident_execution,
    )
}

const fn continuous_capabilities_with_resident(
    fps: u32,
    resident_execution: NativeCapability,
) -> NativeEnvCapabilities {
    NativeEnvCapabilities::new(
        CLASSIC_CONTROL_RENDER_MODES,
        Some(fps),
        NativeCapability::Supported,
        VECTOR_PREVIEW_UNSUPPORTED,
        dataset_capability(),
        dataset_capability(),
        dataset_capability(),
        dataset_capability(),
        NativeCapability::Supported,
        NativeCapability::Supported,
        resident_execution,
    )
}

const fn discrete_capabilities(fps: u32) -> NativeEnvCapabilities {
    NativeEnvCapabilities::new(
        CLASSIC_CONTROL_RENDER_MODES,
        Some(fps),
        NativeCapability::Supported,
        VECTOR_PREVIEW_UNSUPPORTED,
        dataset_capability(),
        dataset_capability(),
        dataset_capability(),
        dataset_capability(),
        NativeCapability::Supported,
        NativeCapability::Supported,
        RESIDENT_EXECUTION_UNSUPPORTED,
    )
}

const CART_POLE_CAPABILITIES: NativeEnvCapabilities =
    discrete_capabilities_with_resident(50, resident_capability());
const MOUNTAIN_CAR_CAPABILITIES: NativeEnvCapabilities = discrete_capabilities(30);
const ACROBOT_CAPABILITIES: NativeEnvCapabilities = discrete_capabilities(5);
const FLAPPY_CAPABILITIES: NativeEnvCapabilities =
    discrete_capabilities_with_resident(30, resident_capability());
const PENDULUM_CAPABILITIES: NativeEnvCapabilities =
    continuous_capabilities_with_resident(20, resident_capability());
const MOUNTAIN_CAR_CONTINUOUS_CAPABILITIES: NativeEnvCapabilities =
    continuous_capabilities_with_resident(30, resident_capability());
const POINT_MASS_CAPABILITIES: NativeEnvCapabilities =
    continuous_capabilities_with_resident(20, resident_capability());

/// The one registration table: spec registration, static action/observation
/// schemas, capability dispositions, and scalar/vector construction for every
/// native environment.
const REGISTRATIONS: [NativeEnvRegistration; 7] = [
    NativeEnvRegistration {
        id: CART_POLE_ID,
        register: register_cart_pole,
        adapter: NativeFamilyAdapter::Discrete(NativeEnvAdapter {
            kind: NativeEnvKind::CartPole,
            make: make_cart_pole,
            make_vector: make_cart_pole_vector,
        }),
        action_schema: CART_POLE_ACTION_SCHEMA,
        observation_schema: CART_POLE_OBSERVATION_SCHEMA,
        capabilities: CART_POLE_CAPABILITIES,
        params_schema: CartPoleParams::schema,
    },
    NativeEnvRegistration {
        id: MOUNTAIN_CAR_ID,
        register: register_mountain_car,
        adapter: NativeFamilyAdapter::Discrete(NativeEnvAdapter {
            kind: NativeEnvKind::MountainCar,
            make: make_mountain_car,
            make_vector: make_mountain_car_vector,
        }),
        action_schema: MOUNTAIN_CAR_ACTION_SCHEMA,
        observation_schema: MOUNTAIN_CAR_OBSERVATION_SCHEMA,
        capabilities: MOUNTAIN_CAR_CAPABILITIES,
        params_schema: MountainCarParams::schema,
    },
    NativeEnvRegistration {
        id: ACROBOT_ID,
        register: register_acrobot,
        adapter: NativeFamilyAdapter::Discrete(NativeEnvAdapter {
            kind: NativeEnvKind::Acrobot,
            make: make_acrobot,
            make_vector: make_acrobot_vector,
        }),
        action_schema: ACROBOT_ACTION_SCHEMA,
        observation_schema: ACROBOT_OBSERVATION_SCHEMA,
        capabilities: ACROBOT_CAPABILITIES,
        params_schema: AcrobotParams::schema,
    },
    NativeEnvRegistration {
        id: PENDULUM_ID,
        register: register_pendulum,
        adapter: NativeFamilyAdapter::Continuous(NativeContinuousEnvAdapter {
            make: make_pendulum,
            make_vector: make_pendulum_vector,
        }),
        action_schema: PENDULUM_ACTION_SCHEMA,
        observation_schema: PENDULUM_OBSERVATION_SCHEMA,
        capabilities: PENDULUM_CAPABILITIES,
        params_schema: PendulumParams::schema,
    },
    NativeEnvRegistration {
        id: MOUNTAIN_CAR_CONTINUOUS_ID,
        register: register_mountain_car_continuous,
        adapter: NativeFamilyAdapter::Continuous(NativeContinuousEnvAdapter {
            make: make_mountain_car_continuous,
            make_vector: make_mountain_car_continuous_vector,
        }),
        action_schema: MOUNTAIN_CAR_CONTINUOUS_ACTION_SCHEMA,
        observation_schema: MOUNTAIN_CAR_CONTINUOUS_OBSERVATION_SCHEMA,
        capabilities: MOUNTAIN_CAR_CONTINUOUS_CAPABILITIES,
        params_schema: MountainCarContinuousParams::schema,
    },
    NativeEnvRegistration {
        id: POINT_MASS_ID,
        register: register_point_mass,
        adapter: NativeFamilyAdapter::Continuous(NativeContinuousEnvAdapter {
            make: make_point_mass,
            make_vector: make_point_mass_vector,
        }),
        action_schema: POINT_MASS_ACTION_SCHEMA,
        observation_schema: POINT_MASS_OBSERVATION_SCHEMA,
        capabilities: POINT_MASS_CAPABILITIES,
        params_schema: PointMassParams::schema,
    },
    NativeEnvRegistration {
        id: FLAPPY_ID,
        register: register_flappy,
        adapter: NativeFamilyAdapter::Discrete(NativeEnvAdapter {
            kind: NativeEnvKind::Flappy,
            make: make_flappy,
            make_vector: make_flappy_vector,
        }),
        action_schema: FLAPPY_ACTION_SCHEMA,
        observation_schema: FLAPPY_OBSERVATION_SCHEMA,
        capabilities: FLAPPY_CAPABILITIES,
        params_schema: FlappyParams::schema,
    },
];

/// Apply a construction-time parameter override map to a classic-control config.
///
/// Static fields are writable here and only here, so the map is applied with
/// the dynamic-only restriction lifted. An empty map leaves the config exactly
/// as `from_seed_render` built it, so the no-override path is unchanged.
fn apply_param_overrides<C>(
    cfg: &mut C,
    overrides: &BTreeMap<String, InfoValue>,
) -> GymnasiumResult<()>
where
    C: ClassicConfig,
{
    if overrides.is_empty() {
        return Ok(());
    }
    let params = cfg.params_mut();
    let mut values = params.to_values();
    C::Params::schema().apply_map(&mut values, overrides, false)?;
    *params = C::Params::from_values_checked(&values)?;
    Ok(())
}

/// Build the registered scalar env, with its `TimeLimit` unless the config opts out.
fn make_wrapped<E>(
    registry: &Registry,
    cfg: &NativeEnvConfig,
    env_cfg: E::Config,
) -> GymnasiumResult<WrappedEnv<E>>
where
    E: Env + 'static,
{
    if cfg.applies_time_limit() {
        registry.make::<E>(cfg.env_id(), env_cfg)
    } else {
        registry
            .make_raw::<E>(cfg.env_id(), env_cfg)
            .map(WrappedEnv::new)
    }
}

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
    let mut env_cfg = E::Config::from_seed_render(cfg.seed(), cfg.render_mode().clone());
    apply_param_overrides(&mut env_cfg, cfg.params())?;
    make_wrapped::<E>(registry, cfg, env_cfg).map(wrap)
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
    let env_id = cfg.env_id();
    let render_mode = cfg.render_mode().clone();
    let overrides = cfg.params().clone();
    let env_fns = seeds.into_iter().map(move |seed| {
        let render_mode = render_mode.clone();
        let overrides = overrides.clone();
        move || {
            let mut env_cfg = E::Config::from_seed_render(seed, render_mode.clone());
            apply_param_overrides(&mut env_cfg, &overrides)?;
            registry.make::<E>(env_id, env_cfg)
        }
    });
    SyncVectorEnv::from_env_fns(env_fns, cfg.auto_reset_mode()).map(wrap)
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

fn make_flappy(registry: &Registry, cfg: &NativeEnvConfig) -> GymnasiumResult<AnyNativeEnvInner> {
    make_scalar::<FlappyEnv>(registry, cfg, AnyNativeEnvInner::Flappy)
}

fn make_flappy_vector(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
) -> GymnasiumResult<AnyNativeVectorEnvInner> {
    make_scalar_vector::<FlappyEnv>(registry, cfg, seeds, AnyNativeVectorEnvInner::Flappy)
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
    let mut env_cfg = E::Config::from_seed_render(cfg.seed(), cfg.render_mode().clone());
    apply_param_overrides(&mut env_cfg, cfg.params())?;
    make_wrapped::<E>(registry, cfg, env_cfg).map(wrap)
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
    let env_id = cfg.env_id();
    let render_mode = cfg.render_mode().clone();
    let overrides = cfg.params().clone();
    let env_fns = seeds.into_iter().map(move |seed| {
        let render_mode = render_mode.clone();
        let overrides = overrides.clone();
        move || {
            let mut env_cfg = E::Config::from_seed_render(seed, render_mode.clone());
            apply_param_overrides(&mut env_cfg, &overrides)?;
            registry.make::<E>(env_id, env_cfg)
        }
    });
    SyncVectorEnv::from_env_fns(env_fns, cfg.auto_reset_mode()).map(wrap)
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
