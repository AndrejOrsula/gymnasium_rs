//! Tasks after the DeepMind Control Suite (Tassa et al. 2018, "DeepMind Control Suite"), the
//! standard benchmark for pixel-based and state-based continuous control.
//!
//! Each row follows its suite task (`domain-task`) for the action and observation layout, reward
//! shaping (`rewards`), reset distribution, control interval and 1,000-step episode, and renders
//! RGB frames for pixel-based learning. Cartpole is an analytic host row; Pendulum, Acrobot,
//! Reacher and Point-mass run on this crate's analytic planar multibody solver and Cheetah, Walker
//! and Finger on its Rapier 2D articulated-body simulation (both behind the `rapier` feature,
//! which carries the shared articulated-task layer), so there is no MuJoCo trajectory-parity
//! claim. IDs carry no version suffix.

#[cfg(feature = "rapier")]
pub mod acrobot;
pub mod cartpole;
#[cfg(feature = "rapier")]
pub mod cheetah;
#[cfg(feature = "rapier")]
pub mod finger;
#[cfg(feature = "rapier")]
pub mod pendulum;
#[cfg(feature = "rapier")]
pub mod point_mass;
#[cfg(feature = "rapier")]
pub mod reacher;
pub(crate) mod rewards;
#[cfg(feature = "rapier")]
pub mod walker;

#[cfg(feature = "rapier")]
pub use acrobot::{
    ACROBOT_SWINGUP_ID, ACROBOT_SWINGUP_SPARSE_ID, AcrobotSwingupConfig, AcrobotSwingupEnv,
    AcrobotSwingupParams, AcrobotSwingupSparseConfig, AcrobotSwingupSparseEnv,
    AcrobotSwingupSparseParams, AcrobotSwingupState,
};
pub use cartpole::{
    CARTPOLE_BALANCE_ID, CARTPOLE_BALANCE_SPARSE_ID, CARTPOLE_SWINGUP_ID,
    CARTPOLE_SWINGUP_MAX_EPISODE_STEPS, CARTPOLE_SWINGUP_SPARSE_ID, CartpoleBalanceEnv,
    CartpoleBalanceSparseEnv, CartpoleEnv, CartpoleSwingupConfig, CartpoleSwingupEnv,
    CartpoleSwingupParams, CartpoleSwingupSparseEnv, CartpoleSwingupState, CartpoleTask,
};
#[cfg(feature = "rapier")]
pub use cheetah::{
    CHEETAH_RUN_ID, CheetahRunConfig, CheetahRunEnv, CheetahRunParams, CheetahRunState,
};
#[cfg(feature = "rapier")]
pub use finger::{
    FINGER_SPIN_ID, FingerSpinConfig, FingerSpinEnv, FingerSpinParams, FingerSpinState,
};
#[cfg(feature = "rapier")]
pub use pendulum::{
    PENDULUM_SWINGUP_ID, PendulumSwingupConfig, PendulumSwingupEnv, PendulumSwingupParams,
    PendulumSwingupState,
};
#[cfg(feature = "rapier")]
pub use point_mass::{
    POINT_MASS_EASY_ID, PointMassEasyConfig, PointMassEasyEnv, PointMassEasyParams,
    PointMassEasyState,
};
#[cfg(feature = "rapier")]
pub use reacher::{
    REACHER_EASY_ID, REACHER_HARD_ID, ReacherEasyConfig, ReacherEasyEnv, ReacherEasyParams,
    ReacherHardConfig, ReacherHardEnv, ReacherHardParams, ReacherSuiteState,
};
#[cfg(feature = "rapier")]
pub use walker::{
    WALKER_RUN_ID, WALKER_STAND_ID, WALKER_WALK_ID, WalkerRunConfig, WalkerRunEnv, WalkerRunParams,
    WalkerStandConfig, WalkerStandEnv, WalkerStandParams, WalkerState, WalkerWalkConfig,
    WalkerWalkEnv, WalkerWalkParams,
};
