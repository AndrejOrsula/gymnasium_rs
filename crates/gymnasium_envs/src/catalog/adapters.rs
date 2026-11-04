use std::collections::BTreeMap;

use gymnasium_core::{
    Env, EnvParams, GymnasiumResult, InfoValue, ParamSchema, Registry, SyncVectorEnv, WrappedEnv,
};

use crate::arcade::{
    AirHockey, AirHockeyEnv, PaddleBall, PaddleBallEnv, Volleyball, VolleyballEnv,
};
use crate::board_games::{
    BlockTower, BlockTowerEnv, FourInARow, FourInARowEnv, Reversi, ReversiEnv,
};
use crate::classic_control::acrobot_params::AcrobotParams;
use crate::classic_control::batch::HostBatchEnv;
use crate::classic_control::cart_pole_params::CartPoleParams;
use crate::classic_control::flappy_params::FlappyParams;
use crate::classic_control::lanes::LaneDynamics;
use crate::classic_control::mountain_car_continuous_params::MountainCarContinuousParams;
use crate::classic_control::mountain_car_params::MountainCarParams;
use crate::classic_control::pendulum_params::PendulumParams;
use crate::classic_control::point_mass_params::PointMassParams;
use crate::classic_control::{
    ACROBOT_ID, AcrobotEnv, CART_POLE_ID, CLASSIC_CONTROL_RENDER_MODES, CartPoleEnv, ClassicConfig,
    FLAPPY_ID, FlappyEnv, MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_ID, MountainCarContinuousEnv,
    MountainCarEnv, PENDULUM_ID, POINT_MASS_ID, PendulumEnv, PointMassEnv, register_acrobot,
    register_cart_pole, register_flappy, register_mountain_car, register_mountain_car_continuous,
    register_pendulum, register_point_mass,
};
use crate::combinatorial::{Knapsack, KnapsackEnv, Tsp, TspEnv};
use crate::device_tasks::{
    CellGarden, CellGardenEnv, Device, EchoLocate, EchoLocateEnv, FluidHerding, FluidHerdingEnv,
    HiddenLander, HiddenLanderEnv, MazeBeacon, MazeBeaconEnv, MazeKeys, MazeKeysEnv, MazeRecall,
    MazeRecallEnv, PatternSculpting, PatternSculptingEnv, Shepherd, ShepherdEnv, Wildfire,
    WildfireEnv,
};
use crate::masked::MaskedTask;
use crate::swarm::{Flocking, FlockingEnv, SwarmTask, TargetTracking, TargetTrackingEnv};
use crate::task_env::HostTask;
use crate::toy_text::{
    BLACKJACK_ID, BlackjackEnv, BlackjackParams, CLIFF_WALKING_ID, CliffWalkingEnv,
    CliffWalkingParams, FROZEN_LAKE_ID, FrozenLakeEnv, FrozenLakeParams, GRID_WORLD_ID,
    GridWorldEnv, GridWorldParams, TAXI_ID, TaxiEnv, TaxiParams,
};

use super::erased::{
    AnyNativeBatchEnvInner, AnyNativeContinuousEnvInner, AnyNativeContinuousVectorEnvInner,
    AnyNativeEnvInner, AnyNativeVectorEnvInner, BatchRow, HostRow,
};
use super::{
    NativeActionKind, NativeBoxBounds, NativeCapability, NativeEnvCapabilities, NativeEnvConfig,
    NativeSpaceSchema, NativeVectorEnvConfig,
};
use crate::classic_control::{
    BALL_BEAM_ID, BallBeamEnv, BallBeamParams, CART_POLE_SWING_UP_ID, CartPoleSwingUpEnv,
    CartPoleSwingUpParams, DOUBLE_CART_POLE_ID, DoubleCartPoleEnv, DoubleCartPoleParams,
    FURUTA_PENDULUM_ID, FurutaPendulumEnv, FurutaPendulumParams, QUADROTOR_2D_ID, Quadrotor2DEnv,
    Quadrotor2DParams,
};
#[cfg(feature = "rapier")]
use crate::control_suite::{
    ACROBOT_SWINGUP_ID, ACROBOT_SWINGUP_SPARSE_ID, AcrobotSwingupEnv, AcrobotSwingupParams,
    AcrobotSwingupSparseEnv, AcrobotSwingupSparseParams, PENDULUM_SWINGUP_ID, POINT_MASS_EASY_ID,
    PendulumSwingupEnv, PendulumSwingupParams, PointMassEasyEnv, PointMassEasyParams,
    REACHER_EASY_ID, REACHER_HARD_ID, ReacherEasyEnv, ReacherEasyParams, ReacherHardEnv,
    ReacherHardParams, WALKER_STAND_ID, WalkerStandEnv, WalkerStandParams,
};
#[cfg(feature = "rapier")]
use crate::control_suite::{
    CARTPOLE_THREE_POLES_ID, CARTPOLE_TWO_POLES_ID, CartpoleThreePolesEnv,
    CartpoleThreePolesParams, CartpoleTwoPolesEnv, CartpoleTwoPolesParams, HOPPER_HOP_ID,
    HOPPER_STAND_ID, HopperHopEnv, HopperHopParams, HopperStandEnv, HopperStandParams, SWIMMER6_ID,
    SWIMMER15_ID, Swimmer6Env, Swimmer6Params, Swimmer15Env, Swimmer15Params,
};
#[cfg(feature = "rapier")]
use crate::control_suite::{
    CHEETAH_RUN_ID, CheetahRunEnv, CheetahRunParams, FINGER_SPIN_ID, FingerSpinEnv,
    FingerSpinParams, WALKER_RUN_ID, WALKER_WALK_ID, WalkerRunEnv, WalkerRunParams, WalkerWalkEnv,
    WalkerWalkParams,
};
use crate::control_suite::{
    CartpoleBalanceEnv, CartpoleBalanceSparseEnv, CartpoleEnv, CartpoleSwingupEnv,
    CartpoleSwingupParams, CartpoleSwingupSparseEnv, CartpoleTask,
};
#[cfg(feature = "rapier")]
use crate::physics::lander::{
    register as register_lander, register_continuous as register_lander_continuous,
};
#[cfg(feature = "rapier3d")]
use crate::physics::{
    ANT_ID, AntEnv, AntParams, HUMANOID_ID, HUMANOID_STANDUP_ID, HumanoidEnv, HumanoidParams,
    HumanoidStandupEnv, HumanoidStandupParams,
};
#[cfg(feature = "rapier")]
use crate::physics::{
    HALF_CHEETAH_ID, HOPPER_ID, HalfCheetahEnv, HalfCheetahParams, HopperEnv, HopperParams,
    WALKER2D_ID, Walker2dEnv, Walker2dParams,
};
#[cfg(feature = "rapier")]
use crate::physics::{
    INVERTED_DOUBLE_PENDULUM_ID, INVERTED_PENDULUM_ID, InvertedDoublePendulumEnv,
    InvertedDoublePendulumParams, InvertedPendulumEnv, InvertedPendulumParams, SWIMMER_ID,
    SwimmerEnv, SwimmerParams,
};
#[cfg(feature = "rapier")]
use crate::physics::{
    LANDER_CONTINUOUS_ID, LANDER_ID, LanderContinuousEnv, LanderEnv, LanderParams, PUSHER_ID,
    PusherEnv, PusherParams, REACHER_ID, ReacherEnv, ReacherParams, register_pusher,
    register_reacher,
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
    FrozenLake,
    CliffWalking,
    Taxi,
    Blackjack,
    GridWorld,
    FourInARow,
    Reversi,
    Tsp,
    Knapsack,
    BlockTower,
    Volleyball,
    PaddleBall,
    MazeBeacon,
    MazeKeys,
    MazeRecall,
    Wildfire,
    CellGarden,
    #[cfg(feature = "rapier")]
    Lander,
}

impl NativeEnvKind {
    const ALL: &[Self] = &[
        Self::CartPole,
        Self::MountainCar,
        Self::Acrobot,
        Self::Flappy,
        Self::FrozenLake,
        Self::CliffWalking,
        Self::Taxi,
        Self::Blackjack,
        Self::GridWorld,
        Self::FourInARow,
        Self::Reversi,
        Self::Tsp,
        Self::Knapsack,
        Self::BlockTower,
        Self::Volleyball,
        Self::PaddleBall,
        Self::MazeBeacon,
        Self::MazeKeys,
        Self::MazeRecall,
        Self::Wildfire,
        Self::CellGarden,
        #[cfg(feature = "rapier")]
        Self::Lander,
    ];

    pub fn all() -> impl Iterator<Item = Self> {
        Self::ALL.iter().copied()
    }

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::CartPole => CART_POLE_ID,
            Self::MountainCar => MOUNTAIN_CAR_ID,
            Self::Acrobot => ACROBOT_ID,
            Self::Flappy => FLAPPY_ID,
            Self::FrozenLake => FROZEN_LAKE_ID,
            Self::CliffWalking => CLIFF_WALKING_ID,
            Self::Taxi => TAXI_ID,
            Self::Blackjack => BLACKJACK_ID,
            Self::GridWorld => GRID_WORLD_ID,
            Self::FourInARow => crate::board_games::FOUR_IN_A_ROW_ID,
            Self::Reversi => crate::board_games::REVERSI_ID,
            Self::Tsp => crate::combinatorial::TSP_ID,
            Self::Knapsack => crate::combinatorial::KNAPSACK_ID,
            Self::BlockTower => crate::board_games::BLOCK_TOWER_ID,
            Self::Volleyball => crate::arcade::VOLLEYBALL_ID,
            Self::PaddleBall => crate::arcade::PADDLE_BALL_ID,
            Self::MazeBeacon => crate::device_tasks::MAZE_BEACON_ID,
            Self::MazeKeys => crate::device_tasks::MAZE_KEYS_ID,
            Self::MazeRecall => crate::device_tasks::MAZE_RECALL_ID,
            Self::Wildfire => crate::device_tasks::WILDFIRE_ID,
            Self::CellGarden => crate::device_tasks::CELL_GARDEN_ID,
            #[cfg(feature = "rapier")]
            Self::Lander => LANDER_ID,
        }
    }
}

/// Scalar and vector construction of one row's host environment into its family's inner enums.
///
/// Both factories are the generic host factories below instantiated for the row's environment
/// type, so the only per-row construction fact is the type itself.
pub(super) struct HostAdapter<S, V> {
    make: fn(&Registry, &NativeEnvConfig) -> GymnasiumResult<S>,
    make_vector: fn(&Registry, &NativeVectorEnvConfig, Vec<Option<u64>>) -> GymnasiumResult<V>,
}

/// Host batch construction of one row: the config, its lane seeds, and the registered episode
/// limit.
pub(super) type BatchFactory = fn(
    &NativeVectorEnvConfig,
    &[Option<u64>],
    Option<u64>,
) -> GymnasiumResult<AnyNativeBatchEnvInner>;

impl<S, V> HostAdapter<S, V> {
    /// The adapter of the roster row whose environment type is `E`.
    pub(super) const fn of<E>() -> Self
    where
        E: HostRow<Scalar = S, Vector = V, InfoType = gymnasium_core::Info>
            + super::erased::HostInstanceSpec
            + Send
            + 'static,
        E::InfoType: Into<gymnasium_core::Info>,
        E::TensorLike: Send,
        E::ActionTensorLike: Send,
        E::RewardType: Send,
        E::ActionSpace: Send,
        E::ObservationSpace: Send,
        E::Config: ClassicConfig,
        E::ActionSpace: Clone,
        E::ObservationSpace: Clone,
    {
        Self {
            make: make_host::<E>,
            make_vector: make_host_vector::<E>,
        }
    }

    pub(super) fn make(&self, registry: &Registry, cfg: &NativeEnvConfig) -> GymnasiumResult<S> {
        (self.make)(registry, cfg)
    }

    pub(super) fn make_vector(
        &self,
        registry: &Registry,
        cfg: &NativeVectorEnvConfig,
        seeds: Vec<Option<u64>>,
    ) -> GymnasiumResult<V> {
        (self.make_vector)(registry, cfg, seeds)
    }
}

/// Construction adapter of a discrete-action row.
pub(super) type DiscreteHostAdapter = HostAdapter<AnyNativeEnvInner, AnyNativeVectorEnvInner>;

/// Construction adapter of a continuous-action row.
pub(super) type ContinuousHostAdapter =
    HostAdapter<AnyNativeContinuousEnvInner, AnyNativeContinuousVectorEnvInner>;

/// The single action-family construction owner of one registration entry.
pub(super) enum NativeFamilyAdapter {
    Discrete(DiscreteHostAdapter),
    Continuous(ContinuousHostAdapter),
}

impl NativeFamilyAdapter {
    pub(super) const fn action_kind(&self) -> NativeActionKind {
        match self {
            Self::Discrete(_) => NativeActionKind::Discrete,
            Self::Continuous(_) => NativeActionKind::Continuous,
        }
    }

    const fn discrete(&self) -> Option<&DiscreteHostAdapter> {
        match self {
            Self::Discrete(adapter) => Some(adapter),
            Self::Continuous(_) => None,
        }
    }

    const fn continuous(&self) -> Option<&ContinuousHostAdapter> {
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
/// means adding exactly one entry here (built from its [`CatalogRow`] facts) and
/// one roster row in `erased`; [`super::NativeEnvCatalog::new`] verifies that the
/// registered registry contents and this table stay a one-to-one match.
pub(super) struct NativeEnvRegistration {
    id: &'static str,
    register: fn(&mut Registry) -> GymnasiumResult<()>,
    adapter: NativeFamilyAdapter,
    batch_factory: Option<BatchFactory>,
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

    pub(super) const fn supports_batch(&self) -> bool {
        self.batch_factory.is_some()
    }

    /// The row's parameter-schema constructor, forwarded to the descriptor owner.
    pub(super) const fn params_schema_fn(&self) -> fn() -> ParamSchema {
        self.params_schema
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
    for registration in REGISTRATIONS {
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

pub(super) fn batch_factory_for_id(id: &str) -> Option<BatchFactory> {
    registration_for_id(id).and_then(|registration| registration.batch_factory)
}

pub(super) fn adapter_for_id(id: &str) -> Option<&'static DiscreteHostAdapter> {
    registration_for_id(id).and_then(|registration| registration.adapter.discrete())
}

pub(super) fn continuous_adapter_for_id(id: &str) -> Option<&'static ContinuousHostAdapter> {
    registration_for_id(id).and_then(|registration| registration.adapter.continuous())
}

/// A scalar discrete domain `0..n`, the action space of every discrete row.
const fn discrete_actions(n: usize) -> NativeSpaceSchema {
    NativeSpaceSchema::Discrete {
        shape: &[1],
        start: 0,
        n,
    }
}

/// An f32 box whose every element shares one bound pair.
const fn uniform_box(shape: &'static [usize], low: f32, high: f32) -> NativeSpaceSchema {
    NativeSpaceSchema::Box {
        shape,
        bounds: NativeBoxBounds::Identical { low, high },
    }
}

/// An f32 box with one bound pair per flattened element.
const fn per_element_box(
    shape: &'static [usize],
    bounds: &'static [(f32, f32)],
) -> NativeSpaceSchema {
    NativeSpaceSchema::Box {
        shape,
        bounds: NativeBoxBounds::Independent { bounds },
    }
}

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

/// Capabilities every host classic-control row shares; rows differ only in their natural
/// playback rate and whether a device-resident twin exists.
const fn classic_capabilities(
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

const fn native_capabilities(fps: u32) -> NativeEnvCapabilities {
    classic_capabilities(
        fps,
        NativeCapability::Unsupported {
            reason: "this environment has no device-resident implementation",
        },
    )
}

/// One host environment's static catalog facts, declared together per environment type.
///
/// Construction is not listed here: it is the roster's [`HostRow::ADAPTER`] for the same type.
/// [`host_row`] assembles these into the environment's registration entry.
trait CatalogRow: HostRow {
    const ID: &'static str;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()>;
    const ACTION_SCHEMA: NativeSpaceSchema;
    const OBSERVATION_SCHEMA: NativeSpaceSchema;
    const CAPABILITIES: NativeEnvCapabilities;
    const PARAMS_SCHEMA: fn() -> ParamSchema;
    const BATCH_FACTORY: Option<BatchFactory>;
}

const fn host_row<E: CatalogRow>() -> NativeEnvRegistration {
    NativeEnvRegistration {
        id: E::ID,
        register: E::REGISTER,
        adapter: E::ADAPTER,
        batch_factory: E::BATCH_FACTORY,
        action_schema: E::ACTION_SCHEMA,
        observation_schema: E::OBSERVATION_SCHEMA,
        capabilities: E::CAPABILITIES,
        params_schema: E::PARAMS_SCHEMA,
    }
}

// The published observation bounds normalize against the schema defaults, not against a
// constructed environment's parameters, so a descriptor stays byte-stable.
const CART_POLE_THETA_BOUND: f32 = (12.0_f64 * 2.0 * std::f64::consts::PI / 360.0 * 2.0) as f32;
const ACROBOT_MAX_VEL_1: f32 = crate::classic_control::acrobot_params::DEFAULT_MAX_VEL_1 as f32;
const ACROBOT_MAX_VEL_2: f32 = crate::classic_control::acrobot_params::DEFAULT_MAX_VEL_2 as f32;

impl CatalogRow for CartPoleEnv {
    const ID: &'static str = CART_POLE_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = register_cart_pole;
    const ACTION_SCHEMA: NativeSpaceSchema = discrete_actions(2);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[4],
        &[
            (-4.8, 4.8),
            (f32::NEG_INFINITY, f32::INFINITY),
            (-CART_POLE_THETA_BOUND, CART_POLE_THETA_BOUND),
            (f32::NEG_INFINITY, f32::INFINITY),
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = classic_capabilities(50, resident_capability());
    const PARAMS_SCHEMA: fn() -> ParamSchema = CartPoleParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for MountainCarEnv {
    const ID: &'static str = MOUNTAIN_CAR_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = register_mountain_car;
    const ACTION_SCHEMA: NativeSpaceSchema = discrete_actions(3);
    const OBSERVATION_SCHEMA: NativeSpaceSchema =
        per_element_box(&[2], &[(-1.2, 0.6), (-0.07, 0.07)]);
    const CAPABILITIES: NativeEnvCapabilities = classic_capabilities(30, resident_capability());
    const PARAMS_SCHEMA: fn() -> ParamSchema = MountainCarParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for AcrobotEnv {
    const ID: &'static str = ACROBOT_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = register_acrobot;
    const ACTION_SCHEMA: NativeSpaceSchema = discrete_actions(3);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[6],
        &[
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-ACROBOT_MAX_VEL_1, ACROBOT_MAX_VEL_1),
            (-ACROBOT_MAX_VEL_2, ACROBOT_MAX_VEL_2),
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = classic_capabilities(5, resident_capability());
    const PARAMS_SCHEMA: fn() -> ParamSchema = AcrobotParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for PendulumEnv {
    const ID: &'static str = PENDULUM_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = register_pendulum;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[1], -2.0, 2.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema =
        per_element_box(&[3], &[(-1.0, 1.0), (-1.0, 1.0), (-8.0, 8.0)]);
    const CAPABILITIES: NativeEnvCapabilities = classic_capabilities(20, resident_capability());
    const PARAMS_SCHEMA: fn() -> ParamSchema = PendulumParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for MountainCarContinuousEnv {
    const ID: &'static str = MOUNTAIN_CAR_CONTINUOUS_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = register_mountain_car_continuous;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[1], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema =
        per_element_box(&[2], &[(-1.2, 0.6), (-0.07, 0.07)]);
    const CAPABILITIES: NativeEnvCapabilities = classic_capabilities(30, resident_capability());
    const PARAMS_SCHEMA: fn() -> ParamSchema = MountainCarContinuousParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for PointMassEnv {
    const ID: &'static str = POINT_MASS_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = register_point_mass;
    const ACTION_SCHEMA: NativeSpaceSchema = per_element_box(&[2], &[(-1.0, 1.0), (-2.0, 2.0)]);
    const OBSERVATION_SCHEMA: NativeSpaceSchema =
        per_element_box(&[4], &[(-3.0, 3.0), (-3.0, 3.0), (-5.0, 5.0), (-5.0, 5.0)]);
    const CAPABILITIES: NativeEnvCapabilities = classic_capabilities(20, resident_capability());
    const PARAMS_SCHEMA: fn() -> ParamSchema = PointMassParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

/// Flappy is a 16x16 single-channel pixel environment with a two-action discrete space.
impl CatalogRow for FlappyEnv {
    const ID: &'static str = FLAPPY_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = register_flappy;
    const ACTION_SCHEMA: NativeSpaceSchema = discrete_actions(2);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = uniform_box(&[1, 16, 16], 0.0, 1.0);
    const CAPABILITIES: NativeEnvCapabilities = classic_capabilities(30, resident_capability());
    const PARAMS_SCHEMA: fn() -> ParamSchema = FlappyParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for FrozenLakeEnv {
    const ID: &'static str = FROZEN_LAKE_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
        crate::toy_text::frozen_lake::register;
    const ACTION_SCHEMA: NativeSpaceSchema = discrete_actions(4);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = uniform_box(&[16], 0.0, 1.0);
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(10);
    const PARAMS_SCHEMA: fn() -> ParamSchema = FrozenLakeParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for CliffWalkingEnv {
    const ID: &'static str = CLIFF_WALKING_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
        crate::toy_text::cliff_walking::register;
    const ACTION_SCHEMA: NativeSpaceSchema = discrete_actions(4);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = uniform_box(&[1], 0.0, 47.0);
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(4);
    const PARAMS_SCHEMA: fn() -> ParamSchema = CliffWalkingParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for TaxiEnv {
    const ID: &'static str = TAXI_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = crate::toy_text::taxi::register;
    const ACTION_SCHEMA: NativeSpaceSchema = discrete_actions(6);
    const OBSERVATION_SCHEMA: NativeSpaceSchema =
        per_element_box(&[4], &[(0.0, 4.0), (0.0, 4.0), (0.0, 4.0), (0.0, 3.0)]);
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(4);
    const PARAMS_SCHEMA: fn() -> ParamSchema = TaxiParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for BlackjackEnv {
    const ID: &'static str = BLACKJACK_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = crate::toy_text::blackjack::register;
    const ACTION_SCHEMA: NativeSpaceSchema = discrete_actions(2);
    const OBSERVATION_SCHEMA: NativeSpaceSchema =
        per_element_box(&[3], &[(0.0, 32.0), (1.0, 10.0), (0.0, 1.0)]);
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(4);
    const PARAMS_SCHEMA: fn() -> ParamSchema = BlackjackParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for GridWorldEnv {
    const ID: &'static str = GRID_WORLD_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
        crate::toy_text::grid_world::register;
    const ACTION_SCHEMA: NativeSpaceSchema = discrete_actions(4);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = uniform_box(&[5, 5, 5], 0.0, 1.0);
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(10);
    const PARAMS_SCHEMA: fn() -> ParamSchema = GridWorldParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for CartPoleSwingUpEnv {
    const ID: &'static str = CART_POLE_SWING_UP_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
        crate::classic_control::cart_pole_swing_up::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[1], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[5],
        &[
            (-4.8, 4.8),
            (-10.0, 10.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-15.0, 15.0),
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(50);
    const PARAMS_SCHEMA: fn() -> ParamSchema = CartPoleSwingUpParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for DoubleCartPoleEnv {
    const ID: &'static str = DOUBLE_CART_POLE_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
        crate::classic_control::double_cart_pole::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[1], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[8],
        &[
            (-4.8, 4.8),
            (-10.0, 10.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-20.0, 20.0),
            (-20.0, 20.0),
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(50);
    const PARAMS_SCHEMA: fn() -> ParamSchema = DoubleCartPoleParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for BallBeamEnv {
    const ID: &'static str = BALL_BEAM_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
        crate::classic_control::ball_beam::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[1], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[5],
        &[
            (-1.0, 1.0),
            (-5.0, 5.0),
            (-0.3, 0.3),
            (-8.0, 8.0),
            (-0.5, 0.5),
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(50);
    const PARAMS_SCHEMA: fn() -> ParamSchema = BallBeamParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for FurutaPendulumEnv {
    const ID: &'static str = FURUTA_PENDULUM_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
        crate::classic_control::furuta_pendulum::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[1], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[6],
        &[
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-30.0, 30.0),
            (-40.0, 40.0),
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(50);
    const PARAMS_SCHEMA: fn() -> ParamSchema = FurutaPendulumParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

impl CatalogRow for Quadrotor2DEnv {
    const ID: &'static str = QUADROTOR_2D_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
        crate::classic_control::quadrotor_2d::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[2], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[9],
        &[
            (-4.0, 4.0),
            (-3.0, 6.0),
            (-10.0, 10.0),
            (-10.0, 10.0),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (-20.0, 20.0),
            (-2.0, 2.0),
            (0.0, 3.0),
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(50);
    const PARAMS_SCHEMA: fn() -> ParamSchema = Quadrotor2DParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
}

const UNBOUNDED: (f32, f32) = (f32::NEG_INFINITY, f32::INFINITY);
#[cfg(feature = "rapier")]
const CLIPPED_VELOCITY: (f32, f32) = (-10.0, 10.0);

/// One catalog row per Control Suite cartpole task; they share every schema.
macro_rules! cartpole_row {
    ($env:ty) => {
        impl CatalogRow for $env {
            const ID: &'static str = <<$env as CartpoleRowTask>::Task as CartpoleTask>::ID;
            const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
                crate::control_suite::cartpole::register_task::<<$env as CartpoleRowTask>::Task>;
            const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[1], -1.0, 1.0);
            const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
                &[5],
                &[UNBOUNDED, (-1.0, 1.0), (-1.0, 1.0), UNBOUNDED, UNBOUNDED],
            );
            const CAPABILITIES: NativeEnvCapabilities = native_capabilities(100);
            const PARAMS_SCHEMA: fn() -> ParamSchema = CartpoleSwingupParams::schema;
            const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
        }
    };
}

/// Names a cartpole environment's task marker.
trait CartpoleRowTask {
    type Task: CartpoleTask;
}

impl<V: CartpoleTask> CartpoleRowTask for CartpoleEnv<V> {
    type Task = V;
}

cartpole_row!(CartpoleSwingupEnv);
cartpole_row!(CartpoleSwingupSparseEnv);
cartpole_row!(CartpoleBalanceEnv);
cartpole_row!(CartpoleBalanceSparseEnv);

/// One catalog row of a masked discrete (`MaskedEnv`) task: `Discrete(n)` actions and a `[0, 1]`
/// observation box whose tail is the action mask.
macro_rules! masked_row {
    ($env:ty, $task:ty) => {
        impl CatalogRow for $env {
            const ID: &'static str = <$task as MaskedTask>::ID;
            const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
                crate::masked::register_task::<$task>;
            const ACTION_SCHEMA: NativeSpaceSchema =
                discrete_actions(<$task as MaskedTask>::NUM_ACTIONS);
            const OBSERVATION_SCHEMA: NativeSpaceSchema =
                uniform_box(<$task as MaskedTask>::OBSERVATION_SHAPE, 0.0, 1.0);
            const CAPABILITIES: NativeEnvCapabilities =
                native_capabilities(<$task as MaskedTask>::FRAME_RATE);
            const PARAMS_SCHEMA: fn() -> ParamSchema =
                <<$task as MaskedTask>::Params as EnvParams>::schema;
            const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
        }
    };
}

masked_row!(FourInARowEnv, FourInARow);
masked_row!(ReversiEnv, Reversi);
masked_row!(TspEnv, Tsp);
masked_row!(KnapsackEnv, Knapsack);
masked_row!(BlockTowerEnv, BlockTower);

/// One catalog row of a swarm (`SwarmEnv`) task: `[agents, 2]` commands in `[-1, 1]` and an
/// `[agents, features]` observation in `[-1, 1]`.
macro_rules! swarm_row {
    ($env:ty, $task:ty) => {
        impl CatalogRow for $env {
            const ID: &'static str = <$task as SwarmTask>::ID;
            const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
                crate::swarm::register_task::<$task>;
            const ACTION_SCHEMA: NativeSpaceSchema =
                uniform_box(<$task as SwarmTask>::ACTION_SHAPE, -1.0, 1.0);
            const OBSERVATION_SCHEMA: NativeSpaceSchema =
                uniform_box(<$task as SwarmTask>::OBSERVATION_SHAPE, -1.0, 1.0);
            const CAPABILITIES: NativeEnvCapabilities = native_capabilities(10);
            const PARAMS_SCHEMA: fn() -> ParamSchema =
                <<$task as SwarmTask>::Params as EnvParams>::schema;
            const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
        }
    };
}

swarm_row!(FlockingEnv, Flocking);
swarm_row!(TargetTrackingEnv, TargetTracking);

/// One catalog row of a host-engine (`HostTaskEnv`) task: its action kind's schema and a uniform
/// observation box.
macro_rules! task_row {
    ($env:ty, $task:ty, $actions:expr) => {
        impl CatalogRow for $env {
            const ID: &'static str = <$task as HostTask>::ID;
            const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> =
                crate::task_env::register_task::<$task>;
            const ACTION_SCHEMA: NativeSpaceSchema = $actions;
            const OBSERVATION_SCHEMA: NativeSpaceSchema = uniform_box(
                <$task as HostTask>::OBSERVATION_SHAPE,
                <$task as HostTask>::OBSERVATION_BOUNDS.0,
                <$task as HostTask>::OBSERVATION_BOUNDS.1,
            );
            const CAPABILITIES: NativeEnvCapabilities =
                native_capabilities(<$task as HostTask>::FRAME_RATE);
            const PARAMS_SCHEMA: fn() -> ParamSchema =
                <<$task as HostTask>::Params as EnvParams>::schema;
            const BATCH_FACTORY: Option<BatchFactory> = Some(make_host_batch::<Self>);
        }
    };
}

task_row!(VolleyballEnv, Volleyball, discrete_actions(6));
task_row!(AirHockeyEnv, AirHockey, uniform_box(&[2], -1.0, 1.0));
task_row!(PaddleBallEnv, PaddleBall, discrete_actions(3));
task_row!(MazeBeaconEnv, Device<MazeBeacon>, discrete_actions(3));
task_row!(MazeKeysEnv, Device<MazeKeys>, discrete_actions(3));
task_row!(MazeRecallEnv, Device<MazeRecall>, discrete_actions(3));
task_row!(WildfireEnv, Device<Wildfire>, discrete_actions(5));
task_row!(CellGardenEnv, Device<CellGarden>, discrete_actions(6));
task_row!(
    FluidHerdingEnv,
    Device<FluidHerding>,
    uniform_box(&[4], -1.0, 1.0)
);
task_row!(
    PatternSculptingEnv,
    Device<PatternSculpting>,
    uniform_box(&[3], -1.0, 1.0)
);
task_row!(
    EchoLocateEnv,
    Device<EchoLocate>,
    uniform_box(&[3], -1.0, 1.0)
);
task_row!(ShepherdEnv, Device<Shepherd>, uniform_box(&[2], -1.0, 1.0));
task_row!(
    HiddenLanderEnv,
    Device<HiddenLander>,
    uniform_box(&[2], -1.0, 1.0)
);

/// One catalog row of an articulated (`LocomotionEnv`) task with a uniform action box.
#[cfg(feature = "rapier")]
macro_rules! articulated_row {
    ($env:ty, $id:expr, $params:ty, [$nu:literal, $bound:expr], $observation:expr, $fps:literal) => {
        impl CatalogRow for $env {
            const ID: &'static str = $id;
            const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = Self::register;
            const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[$nu], -$bound, $bound);
            const OBSERVATION_SCHEMA: NativeSpaceSchema = $observation;
            const CAPABILITIES: NativeEnvCapabilities = native_capabilities($fps);
            const PARAMS_SCHEMA: fn() -> ParamSchema = <$params>::schema;
            const BATCH_FACTORY: Option<BatchFactory> = None;
        }
    };
}

#[cfg(feature = "rapier")]
const UNIT: (f32, f32) = (-1.0, 1.0);

#[cfg(feature = "rapier3d")]
articulated_row!(
    HumanoidStandupEnv,
    HUMANOID_STANDUP_ID,
    HumanoidStandupParams,
    [17, 0.4],
    uniform_box(&[45], f32::NEG_INFINITY, f32::INFINITY),
    67
);

#[cfg(feature = "rapier")]
articulated_row!(
    InvertedPendulumEnv,
    INVERTED_PENDULUM_ID,
    InvertedPendulumParams,
    [1, 3.0],
    uniform_box(&[4], f32::NEG_INFINITY, f32::INFINITY),
    25
);
#[cfg(feature = "rapier")]
articulated_row!(
    InvertedDoublePendulumEnv,
    INVERTED_DOUBLE_PENDULUM_ID,
    InvertedDoublePendulumParams,
    [1, 1.0],
    per_element_box(
        &[11],
        &[
            UNBOUNDED,
            UNIT,
            UNIT,
            UNIT,
            UNIT,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
        ],
    ),
    20
);
#[cfg(feature = "rapier")]
articulated_row!(
    SwimmerEnv,
    SWIMMER_ID,
    SwimmerParams,
    [2, 1.0],
    uniform_box(&[8], f32::NEG_INFINITY, f32::INFINITY),
    25
);
#[cfg(feature = "rapier")]
articulated_row!(
    PendulumSwingupEnv,
    PENDULUM_SWINGUP_ID,
    PendulumSwingupParams,
    [1, 1.0],
    per_element_box(&[3], &[UNIT, UNIT, UNBOUNDED]),
    50
);
#[cfg(feature = "rapier")]
const ACROBOT_SUITE_OBSERVATION: NativeSpaceSchema =
    per_element_box(&[6], &[UNIT, UNIT, UNIT, UNIT, UNBOUNDED, UNBOUNDED]);
#[cfg(feature = "rapier")]
articulated_row!(
    AcrobotSwingupEnv,
    ACROBOT_SWINGUP_ID,
    AcrobotSwingupParams,
    [1, 1.0],
    ACROBOT_SUITE_OBSERVATION,
    100
);
#[cfg(feature = "rapier")]
articulated_row!(
    AcrobotSwingupSparseEnv,
    ACROBOT_SWINGUP_SPARSE_ID,
    AcrobotSwingupSparseParams,
    [1, 1.0],
    ACROBOT_SUITE_OBSERVATION,
    100
);
#[cfg(feature = "rapier")]
articulated_row!(
    ReacherEasyEnv,
    REACHER_EASY_ID,
    ReacherEasyParams,
    [2, 1.0],
    uniform_box(&[6], f32::NEG_INFINITY, f32::INFINITY),
    50
);
#[cfg(feature = "rapier")]
articulated_row!(
    ReacherHardEnv,
    REACHER_HARD_ID,
    ReacherHardParams,
    [2, 1.0],
    uniform_box(&[6], f32::NEG_INFINITY, f32::INFINITY),
    50
);
#[cfg(feature = "rapier")]
articulated_row!(
    PointMassEasyEnv,
    POINT_MASS_EASY_ID,
    PointMassEasyParams,
    [2, 1.0],
    uniform_box(&[4], f32::NEG_INFINITY, f32::INFINITY),
    50
);
#[cfg(feature = "rapier")]
articulated_row!(
    WalkerStandEnv,
    WALKER_STAND_ID,
    WalkerStandParams,
    [6, 1.0],
    WALKER_SUITE_OBSERVATION,
    40
);

#[cfg(feature = "rapier")]
articulated_row!(
    Swimmer6Env,
    SWIMMER6_ID,
    Swimmer6Params,
    [5, 1.0],
    uniform_box(&[25], f32::NEG_INFINITY, f32::INFINITY),
    33
);
#[cfg(feature = "rapier")]
articulated_row!(
    Swimmer15Env,
    SWIMMER15_ID,
    Swimmer15Params,
    [14, 1.0],
    uniform_box(&[61], f32::NEG_INFINITY, f32::INFINITY),
    33
);
#[cfg(feature = "rapier")]
articulated_row!(
    CartpoleTwoPolesEnv,
    CARTPOLE_TWO_POLES_ID,
    CartpoleTwoPolesParams,
    [1, 1.0],
    per_element_box(
        &[8],
        &[
            UNBOUNDED, UNIT, UNIT, UNIT, UNIT, UNBOUNDED, UNBOUNDED, UNBOUNDED,
        ],
    ),
    100
);
#[cfg(feature = "rapier")]
articulated_row!(
    CartpoleThreePolesEnv,
    CARTPOLE_THREE_POLES_ID,
    CartpoleThreePolesParams,
    [1, 1.0],
    per_element_box(
        &[11],
        &[
            UNBOUNDED, UNIT, UNIT, UNIT, UNIT, UNIT, UNIT, UNBOUNDED, UNBOUNDED, UNBOUNDED,
            UNBOUNDED,
        ],
    ),
    100
);
#[cfg(feature = "rapier")]
const HOPPER_SUITE_OBSERVATION: NativeSpaceSchema = per_element_box(
    &[15],
    &[
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        (0.0, f32::INFINITY),
        (0.0, f32::INFINITY),
    ],
);
#[cfg(feature = "rapier")]
articulated_row!(
    HopperStandEnv,
    HOPPER_STAND_ID,
    HopperStandParams,
    [4, 1.0],
    HOPPER_SUITE_OBSERVATION,
    50
);
#[cfg(feature = "rapier")]
articulated_row!(
    HopperHopEnv,
    HOPPER_HOP_ID,
    HopperHopParams,
    [4, 1.0],
    HOPPER_SUITE_OBSERVATION,
    50
);

#[cfg(feature = "rapier")]
impl CatalogRow for HalfCheetahEnv {
    const ID: &'static str = HALF_CHEETAH_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = Self::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[6], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema =
        uniform_box(&[17], f32::NEG_INFINITY, f32::INFINITY);
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(20);
    const PARAMS_SCHEMA: fn() -> ParamSchema = HalfCheetahParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier")]
impl CatalogRow for HopperEnv {
    const ID: &'static str = HOPPER_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = Self::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[3], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[11],
        &[
            UNBOUNDED,
            UNBOUNDED,
            UNBOUNDED,
            UNBOUNDED,
            UNBOUNDED,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(125);
    const PARAMS_SCHEMA: fn() -> ParamSchema = HopperParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier")]
impl CatalogRow for Walker2dEnv {
    const ID: &'static str = WALKER2D_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = Self::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[6], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[17],
        &[
            UNBOUNDED,
            UNBOUNDED,
            UNBOUNDED,
            UNBOUNDED,
            UNBOUNDED,
            UNBOUNDED,
            UNBOUNDED,
            UNBOUNDED,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
            CLIPPED_VELOCITY,
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(125);
    const PARAMS_SCHEMA: fn() -> ParamSchema = Walker2dParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier")]
impl CatalogRow for CheetahRunEnv {
    const ID: &'static str = CHEETAH_RUN_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = Self::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[6], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema =
        uniform_box(&[17], f32::NEG_INFINITY, f32::INFINITY);
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(100);
    const PARAMS_SCHEMA: fn() -> ParamSchema = CheetahRunParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier")]
const WALKER_SUITE_OBSERVATION: NativeSpaceSchema = per_element_box(
    &[24],
    &[
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
        UNBOUNDED,
    ],
);

#[cfg(feature = "rapier")]
impl CatalogRow for WalkerWalkEnv {
    const ID: &'static str = WALKER_WALK_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = Self::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[6], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = WALKER_SUITE_OBSERVATION;
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(40);
    const PARAMS_SCHEMA: fn() -> ParamSchema = WalkerWalkParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier")]
impl CatalogRow for WalkerRunEnv {
    const ID: &'static str = WALKER_RUN_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = Self::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[6], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = WALKER_SUITE_OBSERVATION;
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(40);
    const PARAMS_SCHEMA: fn() -> ParamSchema = WalkerRunParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier")]
impl CatalogRow for FingerSpinEnv {
    const ID: &'static str = FINGER_SPIN_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = Self::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[2], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[9],
        &[
            UNBOUNDED,
            UNBOUNDED,
            (-0.14, 0.14),
            (-0.14, 0.14),
            UNBOUNDED,
            UNBOUNDED,
            UNBOUNDED,
            (0.0, f32::INFINITY),
            (0.0, f32::INFINITY),
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(50);
    const PARAMS_SCHEMA: fn() -> ParamSchema = FingerSpinParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier3d")]
impl CatalogRow for AntEnv {
    const ID: &'static str = ANT_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = Self::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[8], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema =
        uniform_box(&[27], f32::NEG_INFINITY, f32::INFINITY);
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(20);
    const PARAMS_SCHEMA: fn() -> ParamSchema = AntParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier3d")]
impl CatalogRow for HumanoidEnv {
    const ID: &'static str = HUMANOID_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = Self::register;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[17], -0.4, 0.4);
    const OBSERVATION_SCHEMA: NativeSpaceSchema =
        uniform_box(&[45], f32::NEG_INFINITY, f32::INFINITY);
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(67);
    const PARAMS_SCHEMA: fn() -> ParamSchema = HumanoidParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier")]
impl CatalogRow for LanderEnv {
    const ID: &'static str = LANDER_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = register_lander;
    const ACTION_SCHEMA: NativeSpaceSchema = discrete_actions(4);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[9],
        &[
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (-1.0, 1.0),
            (-1.0, 1.0),
            (f32::NEG_INFINITY, f32::INFINITY),
            (0.0, 1.0),
            (0.0, 1.0),
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(50);
    const PARAMS_SCHEMA: fn() -> ParamSchema = LanderParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier")]
impl CatalogRow for LanderContinuousEnv {
    const ID: &'static str = LANDER_CONTINUOUS_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = register_lander_continuous;
    const ACTION_SCHEMA: NativeSpaceSchema = per_element_box(&[2], &[(0.0, 1.0), (-1.0, 1.0)]);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = <LanderEnv as CatalogRow>::OBSERVATION_SCHEMA;
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(50);
    const PARAMS_SCHEMA: fn() -> ParamSchema = LanderParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier")]
impl CatalogRow for ReacherEnv {
    const ID: &'static str = REACHER_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = register_reacher;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[2], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[14],
        &[
            (-2.0, 2.0),
            (-2.0, 2.0),
            (-std::f32::consts::PI, std::f32::consts::PI),
            (-1.0e6, 1.0e6),
            (-1.0e6, 1.0e6),
            (-1.0e6, 1.0e6),
            (-2.0, 2.0),
            (-2.0, 2.0),
            (-std::f32::consts::PI, std::f32::consts::PI),
            (-1.0e6, 1.0e6),
            (-1.0e6, 1.0e6),
            (-1.0e6, 1.0e6),
            (-0.75, 0.75),
            (-0.75, 0.75),
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(60);
    const PARAMS_SCHEMA: fn() -> ParamSchema = ReacherParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

#[cfg(feature = "rapier")]
impl CatalogRow for PusherEnv {
    const ID: &'static str = PUSHER_ID;
    const REGISTER: fn(&mut Registry) -> GymnasiumResult<()> = register_pusher;
    const ACTION_SCHEMA: NativeSpaceSchema = uniform_box(&[2], -1.0, 1.0);
    const OBSERVATION_SCHEMA: NativeSpaceSchema = per_element_box(
        &[10],
        &[
            (-5.0, 5.0),
            (-5.0, 5.0),
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (-5.0, 5.0),
            (-5.0, 5.0),
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (-5.0, 5.0),
            (-5.0, 5.0),
        ],
    );
    const CAPABILITIES: NativeEnvCapabilities = native_capabilities(50);
    const PARAMS_SCHEMA: fn() -> ParamSchema = PusherParams::schema;
    const BATCH_FACTORY: Option<BatchFactory> = None;
}

/// The one registration table: spec registration, static action/observation
/// schemas, capability dispositions, and scalar/vector construction for every
/// native environment, in registration order.
const REGISTRATIONS: &[NativeEnvRegistration] = &[
    host_row::<CartPoleEnv>(),
    host_row::<MountainCarEnv>(),
    host_row::<AcrobotEnv>(),
    host_row::<PendulumEnv>(),
    host_row::<MountainCarContinuousEnv>(),
    host_row::<PointMassEnv>(),
    host_row::<FlappyEnv>(),
    host_row::<FrozenLakeEnv>(),
    host_row::<CliffWalkingEnv>(),
    host_row::<TaxiEnv>(),
    host_row::<BlackjackEnv>(),
    host_row::<GridWorldEnv>(),
    host_row::<CartPoleSwingUpEnv>(),
    host_row::<DoubleCartPoleEnv>(),
    host_row::<BallBeamEnv>(),
    host_row::<FurutaPendulumEnv>(),
    host_row::<Quadrotor2DEnv>(),
    host_row::<CartpoleSwingupEnv>(),
    host_row::<CartpoleSwingupSparseEnv>(),
    host_row::<CartpoleBalanceEnv>(),
    host_row::<CartpoleBalanceSparseEnv>(),
    host_row::<FourInARowEnv>(),
    host_row::<ReversiEnv>(),
    host_row::<TspEnv>(),
    host_row::<KnapsackEnv>(),
    host_row::<BlockTowerEnv>(),
    host_row::<FlockingEnv>(),
    host_row::<TargetTrackingEnv>(),
    host_row::<VolleyballEnv>(),
    host_row::<AirHockeyEnv>(),
    host_row::<PaddleBallEnv>(),
    host_row::<MazeBeaconEnv>(),
    host_row::<MazeKeysEnv>(),
    host_row::<MazeRecallEnv>(),
    host_row::<WildfireEnv>(),
    host_row::<CellGardenEnv>(),
    host_row::<FluidHerdingEnv>(),
    host_row::<PatternSculptingEnv>(),
    host_row::<EchoLocateEnv>(),
    host_row::<ShepherdEnv>(),
    host_row::<HiddenLanderEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<LanderEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<LanderContinuousEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<ReacherEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<PusherEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<HalfCheetahEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<HopperEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<Walker2dEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<CheetahRunEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<WalkerWalkEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<WalkerRunEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<FingerSpinEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<InvertedPendulumEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<InvertedDoublePendulumEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<SwimmerEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<WalkerStandEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<PendulumSwingupEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<AcrobotSwingupEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<AcrobotSwingupSparseEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<ReacherEasyEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<ReacherHardEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<PointMassEasyEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<Swimmer6Env>(),
    #[cfg(feature = "rapier")]
    host_row::<Swimmer15Env>(),
    #[cfg(feature = "rapier")]
    host_row::<CartpoleTwoPolesEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<CartpoleThreePolesEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<HopperStandEnv>(),
    #[cfg(feature = "rapier")]
    host_row::<HopperHopEnv>(),
    #[cfg(feature = "rapier3d")]
    host_row::<AntEnv>(),
    #[cfg(feature = "rapier3d")]
    host_row::<HumanoidEnv>(),
    #[cfg(feature = "rapier3d")]
    host_row::<HumanoidStandupEnv>(),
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

/// Build one scalar env of roster type `E` from a catalog config and wrap it in
/// its family's inner variant. Every row's scalar factory is this function.
fn make_host<E>(registry: &Registry, cfg: &NativeEnvConfig) -> GymnasiumResult<E::Scalar>
where
    E: HostRow + 'static,
    E::Config: ClassicConfig,
{
    let mut env_cfg = E::Config::from_seed_render(cfg.seed(), cfg.render_mode().clone());
    apply_param_overrides(&mut env_cfg, cfg.params())?;
    make_wrapped::<E>(registry, cfg, env_cfg).map(E::wrap)
}

/// Vector counterpart of [`make_host`]: build one env of type `E` per seed and
/// wrap them in a `SyncVectorEnv` held by the family's vector variant.
fn make_host_vector<E>(
    registry: &Registry,
    cfg: &NativeVectorEnvConfig,
    seeds: Vec<Option<u64>>,
) -> GymnasiumResult<E::Vector>
where
    E: HostRow<InfoType = gymnasium_core::Info> + super::erased::HostInstanceSpec + Send + 'static,
    E::TensorLike: Send,
    E::ActionTensorLike: Send,
    E::RewardType: Send,
    E::ActionSpace: Send,
    E::ObservationSpace: Send,
    E::Config: ClassicConfig,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    let env_id = cfg.env_id();
    let render_mode = cfg.render_mode();
    let overrides = cfg.params();
    let env_fns = seeds.into_iter().map(move |seed| {
        move || {
            let mut env_cfg = E::Config::from_seed_render(seed, render_mode.clone());
            apply_param_overrides(&mut env_cfg, overrides)?;
            registry.make::<E>(env_id, env_cfg)
        }
    });
    let envs = SyncVectorEnv::from_env_fns(env_fns, cfg.auto_reset_mode())?;
    super::erased::CatalogVector::new(
        envs,
        cfg.vectorization_mode(),
        registry.spec(cfg.env_id())?.clone(),
    )
    .map(E::wrap_vector)
}

/// Batch counterpart of [`make_host_vector`]: the same per-lane seeds and construction-time
/// overrides, with the registered episode limit counted by the batch itself.
fn make_host_batch<E>(
    cfg: &NativeVectorEnvConfig,
    seeds: &[Option<u64>],
    max_episode_steps: Option<u64>,
) -> GymnasiumResult<AnyNativeBatchEnvInner>
where
    E: BatchRow + Env,
    E::Config: ClassicConfig<Params = <E as LaneDynamics>::Params>,
{
    let mut env_cfg = E::Config::from_seed_render(None, gymnasium_core::RenderMode::None);
    apply_param_overrides(&mut env_cfg, cfg.params())?;
    HostBatchEnv::<E>::new(
        *env_cfg.params_mut(),
        seeds,
        max_episode_steps,
        cfg.auto_reset_mode(),
    )
    .map(E::wrap_batch)
}
