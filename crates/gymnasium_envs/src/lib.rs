//! Rust-native environments for `gymnasium_rs`.

#[cfg(feature = "ndarray")]
use gymnasium_core::{GymnasiumResult, Registry};

#[cfg(feature = "ndarray")]
pub mod arcade;
#[cfg(feature = "ndarray")]
pub mod board_games;
#[cfg(feature = "ndarray")]
pub mod catalog;
#[cfg(feature = "ndarray")]
pub mod classic_control;
#[cfg(feature = "ndarray")]
mod cleanup;
#[cfg(feature = "ndarray")]
pub mod combinatorial;
#[cfg(feature = "ndarray")]
pub mod control_suite;
#[cfg(feature = "ndarray")]
pub mod device_tasks;
#[cfg(feature = "ndarray")]
pub mod masked;
#[cfg(feature = "rapier")]
pub mod physics;
#[cfg(feature = "ndarray")]
pub mod preview;
#[cfg(all(feature = "ndarray", feature = "dataset"))]
pub mod rollout;
#[cfg(feature = "ndarray")]
pub mod swarm;
#[cfg(feature = "ndarray")]
pub mod task_env;
#[cfg(feature = "ndarray")]
mod task_params;
#[cfg(feature = "ndarray")]
mod threading;
#[cfg(feature = "ndarray")]
pub mod toy_text;

#[cfg(feature = "ndarray")]
pub use arcade::{
    AIR_HOCKEY_ID, AirHockeyConfig, AirHockeyEnv, AirHockeyParams, AirHockeyState, Body,
    PADDLE_BALL_ID, PaddleBallConfig, PaddleBallEnv, PaddleBallParams, PaddleBallState,
    VOLLEYBALL_ID, VolleyballConfig, VolleyballEnv, VolleyballParams, VolleyballState,
};
#[cfg(feature = "ndarray")]
pub use board_games::{
    BLOCK_TOWER_ID, BlockTowerConfig, BlockTowerEnv, BlockTowerParams, BlockTowerState,
    FOUR_IN_A_ROW_ID, FourInARowConfig, FourInARowEnv, FourInARowParams, FourInARowState,
    REVERSI_ID, ReversiConfig, ReversiEnv, ReversiParams, ReversiState, TOWER_BLOCKS, TOWER_LEVELS,
    TOWER_SLOTS, TowerOutcome,
};
#[cfg(feature = "ndarray")]
pub use catalog::{
    AnyNativeBatchEnv, AnyNativeContinuousEnv, AnyNativeContinuousVectorEnv, AnyNativeEnv,
    AnyNativeFamilyEnv, AnyNativeFamilyVectorEnv, AnyNativeVectorEnv, NativeActionKind,
    NativeBoxBounds, NativeCapability, NativeDiscreteDomain, NativeEnvCapabilities,
    NativeEnvCatalog, NativeEnvConfig, NativeEnvDescriptor, NativeEnvKind, NativeFamilyAction,
    NativeFamilyVectorReset, NativeFamilyVectorStep, NativeResidentEnvConfig, NativeSpaceSchema,
    NativeVectorEnvConfig, VectorizationMode,
};
#[cfg(feature = "ndarray")]
pub use classic_control::acrobot::{
    ACROBOT_ID, ACROBOT_MAX_EPISODE_STEPS, AcrobotConfig, AcrobotEnv, AcrobotState,
};
#[cfg(feature = "ndarray")]
pub use classic_control::ball_beam::{
    BALL_BEAM_ID, BALL_BEAM_MAX_EPISODE_STEPS, BallBeamConfig, BallBeamEnv, BallBeamParams,
    BallBeamState,
};
#[cfg(feature = "ndarray")]
pub use classic_control::cart_pole::{
    CART_POLE_ID, CART_POLE_MAX_EPISODE_STEPS, CartPoleConfig, CartPoleEnv, CartPoleState,
};
#[cfg(feature = "cubecl-cpu")]
pub use classic_control::cart_pole_cubecl::{
    CpuHostCartPoleVectorEnv, CpuResidentCartPole, CubeCartPoleVectorEnv,
};
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use classic_control::cart_pole_cubecl::{DeviceStep, ResidentCartPole, ResidentRollout};
#[cfg(feature = "cubecl-wgpu")]
#[expect(
    deprecated,
    reason = "the deprecated host aliases stay exported for compatibility"
)]
pub use classic_control::cart_pole_cubecl::{
    WgpuCartPoleVectorEnv, WgpuHostCartPoleVectorEnv, WgpuResidentCartPole,
};
#[cfg(feature = "ndarray")]
pub use classic_control::cart_pole_swing_up::{
    CART_POLE_SWING_UP_ID, CartPoleSwingUpConfig, CartPoleSwingUpEnv, CartPoleSwingUpParams,
    CartPoleSwingUpState,
};
#[cfg(feature = "ndarray")]
pub use classic_control::double_cart_pole::{
    DOUBLE_CART_POLE_ID, DOUBLE_CART_POLE_MAX_EPISODE_STEPS, DoubleCartPoleConfig,
    DoubleCartPoleEnv, DoubleCartPoleParams, DoubleCartPoleState,
};
#[cfg(feature = "ndarray")]
pub use classic_control::flappy::{
    FLAPPY_ID, FLAPPY_MAX_EPISODE_STEPS, FlappyConfig, FlappyEnv, FlappyState,
};
#[cfg(feature = "ndarray")]
pub use classic_control::flappy_features::{FLAPPY_FEATURES_V1_ID, FlappyFeaturesV1};
#[cfg(feature = "ndarray")]
pub use classic_control::furuta_pendulum::{
    FURUTA_PENDULUM_ID, FURUTA_PENDULUM_MAX_EPISODE_STEPS, FurutaPendulumConfig, FurutaPendulumEnv,
    FurutaPendulumParams, FurutaPendulumState,
};
#[cfg(feature = "ndarray")]
pub use classic_control::mountain_car::{
    MOUNTAIN_CAR_ID, MOUNTAIN_CAR_MAX_EPISODE_STEPS, MountainCarConfig, MountainCarEnv,
    MountainCarState,
};
#[cfg(feature = "ndarray")]
pub use classic_control::mountain_car_continuous::{
    MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS,
    MountainCarContinuousConfig, MountainCarContinuousEnv, MountainCarContinuousState,
};
#[cfg(feature = "ndarray")]
pub use classic_control::pendulum::{
    PENDULUM_ID, PENDULUM_MAX_EPISODE_STEPS, PendulumConfig, PendulumEnv, PendulumState,
};
#[cfg(feature = "ndarray")]
pub use classic_control::point_mass::{
    POINT_MASS_ID, POINT_MASS_MAX_EPISODE_STEPS, PointMassConfig, PointMassEnv, PointMassState,
};
#[cfg(feature = "ndarray")]
pub use classic_control::quadrotor_2d::{
    QUADROTOR_2D_ID, QUADROTOR_2D_MAX_EPISODE_STEPS, Quadrotor2DConfig, Quadrotor2DEnv,
    Quadrotor2DParams, Quadrotor2DState,
};
#[cfg(feature = "ndarray")]
pub use classic_control::{
    ContinuousAction, DiscreteAction, Observation, scene_from_obs, scene_from_obs_with_params,
};
#[cfg(feature = "cubecl-cpu")]
pub use classic_control::{
    CpuResidentAcrobot, CpuResidentFlappy, CpuResidentMountainCar,
    CpuResidentMountainCarContinuous, CpuResidentPendulum, CpuResidentPointMass,
};
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use classic_control::{
    ResidentAcrobot, ResidentContinuousEnv, ResidentDiscreteEnv, ResidentFlappy,
    ResidentMountainCar, ResidentMountainCarContinuous, ResidentPendulum, ResidentPixelEnv,
    ResidentPointMass, ResidentSceneEnv,
};
#[cfg(feature = "cubecl-wgpu")]
pub use classic_control::{
    WgpuResidentAcrobot, WgpuResidentFlappy, WgpuResidentMountainCar,
    WgpuResidentMountainCarContinuous, WgpuResidentPendulum, WgpuResidentPointMass,
};
#[cfg(feature = "ndarray")]
pub use combinatorial::{
    KNAPSACK_ID, KNAPSACK_ITEMS, KnapsackConfig, KnapsackEnv, KnapsackParams, KnapsackState,
    TSP_CITIES, TSP_ID, TspConfig, TspEnv, TspParams, TspState,
};
#[cfg(feature = "rapier")]
pub use control_suite::{
    ACROBOT_SWINGUP_ID, ACROBOT_SWINGUP_SPARSE_ID, AcrobotSwingupConfig, AcrobotSwingupEnv,
    AcrobotSwingupParams, AcrobotSwingupSparseConfig, AcrobotSwingupSparseEnv,
    AcrobotSwingupSparseParams, AcrobotSwingupState, PENDULUM_SWINGUP_ID, POINT_MASS_EASY_ID,
    PendulumSwingupConfig, PendulumSwingupEnv, PendulumSwingupParams, PendulumSwingupState,
    PointMassEasyConfig, PointMassEasyEnv, PointMassEasyParams, PointMassEasyState,
    REACHER_EASY_ID, REACHER_HARD_ID, ReacherEasyConfig, ReacherEasyEnv, ReacherEasyParams,
    ReacherHardConfig, ReacherHardEnv, ReacherHardParams, ReacherSuiteState, WALKER_STAND_ID,
    WalkerStandConfig, WalkerStandEnv, WalkerStandParams,
};
#[cfg(feature = "ndarray")]
pub use control_suite::{
    CARTPOLE_BALANCE_ID, CARTPOLE_BALANCE_SPARSE_ID, CARTPOLE_SWINGUP_ID,
    CARTPOLE_SWINGUP_MAX_EPISODE_STEPS, CARTPOLE_SWINGUP_SPARSE_ID, CartpoleBalanceEnv,
    CartpoleBalanceSparseEnv, CartpoleEnv, CartpoleSwingupConfig, CartpoleSwingupEnv,
    CartpoleSwingupParams, CartpoleSwingupSparseEnv, CartpoleSwingupState, CartpoleTask,
};
#[cfg(feature = "rapier")]
pub use control_suite::{
    CARTPOLE_THREE_POLES_ID, CARTPOLE_TWO_POLES_ID, CartpoleThreePolesConfig,
    CartpoleThreePolesEnv, CartpoleThreePolesParams, CartpoleThreePolesState,
    CartpoleTwoPolesConfig, CartpoleTwoPolesEnv, CartpoleTwoPolesParams, CartpoleTwoPolesState,
    HOPPER_HOP_ID, HOPPER_STAND_ID, HopperHopConfig, HopperHopEnv, HopperHopParams,
    HopperStandConfig, HopperStandEnv, HopperStandParams, HopperSuiteState, SWIMMER6_ID,
    SWIMMER15_ID, Swimmer6Config, Swimmer6Env, Swimmer6Params, Swimmer6State, Swimmer15Config,
    Swimmer15Env, Swimmer15Params, Swimmer15State,
};
#[cfg(feature = "rapier")]
pub use control_suite::{
    CHEETAH_RUN_ID, CheetahRunConfig, CheetahRunEnv, CheetahRunParams, CheetahRunState,
    FINGER_SPIN_ID, FingerSpinConfig, FingerSpinEnv, FingerSpinParams, FingerSpinState,
    WALKER_RUN_ID, WALKER_WALK_ID, WalkerRunConfig, WalkerRunEnv, WalkerRunParams, WalkerState,
    WalkerWalkConfig, WalkerWalkEnv, WalkerWalkParams,
};
#[cfg(feature = "cubecl-cpu")]
pub use device_tasks::resident::{
    CpuResidentCellGarden, CpuResidentEchoLocate, CpuResidentFluidHerding, CpuResidentHiddenLander,
    CpuResidentMazeBeacon, CpuResidentMazeKeys, CpuResidentMazeRecall, CpuResidentPatternSculpting,
    CpuResidentShepherd, CpuResidentWildfire,
};
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use device_tasks::resident::{
    ResidentCellGarden, ResidentEchoLocate, ResidentFluidHerding, ResidentHiddenLander,
    ResidentMazeBeacon, ResidentMazeKeys, ResidentMazeRecall, ResidentPatternSculpting,
    ResidentShepherd, ResidentWildfire,
};
#[cfg(feature = "cubecl-wgpu")]
pub use device_tasks::resident::{
    WgpuResidentCellGarden, WgpuResidentEchoLocate, WgpuResidentFluidHerding,
    WgpuResidentHiddenLander, WgpuResidentMazeBeacon, WgpuResidentMazeKeys, WgpuResidentMazeRecall,
    WgpuResidentPatternSculpting, WgpuResidentShepherd, WgpuResidentWildfire,
};
#[cfg(feature = "ndarray")]
pub use device_tasks::{
    CELL_GARDEN_ID, CellGardenConfig, CellGardenEnv, CellGardenParams, CellGardenState,
    DeviceState, ECHO_LOCATE_ID, EchoLocateConfig, EchoLocateEnv, EchoLocateParams,
    EchoLocateState, FLUID_HERDING_ID, FluidHerdingConfig, FluidHerdingEnv, FluidHerdingParams,
    FluidHerdingState, HIDDEN_LANDER_ID, HiddenLanderConfig, HiddenLanderEnv, HiddenLanderParams,
    HiddenLanderState, MAZE_BEACON_ID, MAZE_KEYS_ID, MAZE_RECALL_ID, MazeBeaconConfig,
    MazeBeaconEnv, MazeBeaconParams, MazeBeaconState, MazeKeysConfig, MazeKeysEnv, MazeKeysParams,
    MazeKeysState, MazeRecallConfig, MazeRecallEnv, MazeRecallParams, MazeRecallState,
    PATTERN_SCULPTING_ID, PatternSculptingConfig, PatternSculptingEnv, PatternSculptingParams,
    PatternSculptingState, SHEPHERD_ID, ShepherdConfig, ShepherdEnv, ShepherdParams, ShepherdState,
    WILDFIRE_ID, WildfireConfig, WildfireEnv, WildfireParams, WildfireState,
};
#[cfg(feature = "ndarray")]
pub use masked::{ACTION_MASK_KEY, ILLEGAL_ACTION_KEY};
#[cfg(feature = "rapier3d")]
pub use physics::{
    ANT_ID, AntConfig, AntEnv, AntParams, AntState, HUMANOID_ID, HUMANOID_STANDUP_ID,
    HumanoidConfig, HumanoidEnv, HumanoidParams, HumanoidStandupConfig, HumanoidStandupEnv,
    HumanoidStandupParams, HumanoidState,
};
#[cfg(feature = "rapier")]
pub use physics::{
    HALF_CHEETAH_ID, HOPPER_ID, HalfCheetahConfig, HalfCheetahEnv, HalfCheetahParams,
    HalfCheetahState, HopperConfig, HopperEnv, HopperParams, HopperState, WALKER2D_ID,
    Walker2dConfig, Walker2dEnv, Walker2dParams, Walker2dState,
};
#[cfg(feature = "rapier")]
pub use physics::{
    INVERTED_DOUBLE_PENDULUM_ID, INVERTED_PENDULUM_ID, InvertedDoublePendulumConfig,
    InvertedDoublePendulumEnv, InvertedDoublePendulumParams, InvertedDoublePendulumState,
    InvertedPendulumConfig, InvertedPendulumEnv, InvertedPendulumParams, InvertedPendulumState,
    SWIMMER_ID, SwimmerConfig, SwimmerEnv, SwimmerParams, SwimmerState,
};
#[cfg(feature = "rapier")]
pub use physics::{
    LANDER_CONTINUOUS_ID, LANDER_ID, LanderConfig, LanderContinuousConfig, LanderContinuousEnv,
    LanderEnv, LanderParams, LanderState, PUSHER_ID, PusherConfig, PusherEnv, PusherParams,
    PusherState, REACHER_ID, ReacherConfig, ReacherEnv, ReacherParams, ReacherState,
};
#[cfg(feature = "ndarray")]
pub use preview::{NativeTextFrame, NativeTextPreview, NativeTextPreviewConfig};
#[cfg(all(feature = "ndarray", feature = "dataset"))]
pub use rollout::{
    NativeRecordedRollout, NativeRecordedStep, NativeRecordedVectorRollout,
    NativeRecordedVectorStep, NativeRolloutChunking, NativeRolloutConfig, NativeRolloutRecorder,
    NativeStreamedRolloutReport, NativeVectorRolloutConfig,
};
#[cfg(feature = "ndarray")]
pub use swarm::{
    AGENT_REWARDS_KEY, FLOCKING_AGENTS, FLOCKING_ID, FlockingConfig, FlockingEnv, FlockingParams,
    FlockingState, TARGET_TRACKING_AGENTS, TARGET_TRACKING_ID, TARGET_TRACKING_TARGETS,
    TargetTrackingConfig, TargetTrackingEnv, TargetTrackingParams, TargetTrackingState,
};
#[cfg(feature = "ndarray")]
pub use toy_text::{
    BLACKJACK_ID, BlackjackConfig, BlackjackEnv, BlackjackParams, BlackjackState, CLIFF_WALKING_ID,
    CliffWalkingConfig, CliffWalkingEnv, CliffWalkingParams, CliffWalkingState, FROZEN_LAKE_ID,
    FrozenLakeConfig, FrozenLakeEnv, FrozenLakeParams, FrozenLakeState, GRID_WORLD_ID,
    GridWorldConfig, GridWorldEnv, GridWorldParams, GridWorldState, TAXI_ID, TAXI_STATE_COUNT,
    TAXI_STATE_INDEX_V1_ID, TaxiConfig, TaxiEnv, TaxiParams, TaxiState, taxi_state_index,
};

/// Registers every host catalog environment in `registry`.
///
/// # Errors
///
/// Returns [`gymnasium_core::GymnasiumError::RegistrationError`] if `registry` already holds
/// one of the catalog's IDs or aliases, or if after registration it holds any environment
/// outside the catalog's registration table: the closure check requires a registry that
/// contains only catalog rows. Rows registered before the failure stay registered.
#[cfg(feature = "ndarray")]
pub fn register_all(registry: &mut Registry) -> GymnasiumResult<()> {
    catalog::register_all(registry)
}
