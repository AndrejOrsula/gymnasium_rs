//! Tasks after the DeepMind Control Suite (Tassa et al. 2018, "DeepMind Control Suite"), the
//! standard benchmark for pixel-based and state-based continuous control.
//!
//! Each row follows its suite task (`domain-task`) for the action and observation layout, reward
//! shaping (`rewards`), reset distribution, control interval and 1,000-step episode, and renders
//! RGB frames for pixel-based learning. The Cartpoles are analytic host rows; Acrobot runs on
//! this crate's analytic planar multibody solver and Finger on its Rapier 2D articulated-body
//! simulation (both behind the `rapier` feature, which carries the shared articulated-task
//! layer), so there is no MuJoCo trajectory-parity claim. Rewards price the
//! action as given, as the suite's `physics.control()` does; the actuators see it clipped. IDs
//! carry no version suffix.

#[cfg(feature = "rapier")]
pub mod acrobot;
pub mod cartpole;
#[cfg(feature = "rapier")]
pub mod finger;
pub(crate) mod rewards;

#[cfg(feature = "rapier")]
pub use acrobot::{
    ACROBOT_SWINGUP_ID, AcrobotSwingupConfig, AcrobotSwingupEnv, AcrobotSwingupParams,
    AcrobotSwingupState,
};
pub use cartpole::{
    CARTPOLE_BALANCE_ID, CARTPOLE_SWINGUP_ID, CARTPOLE_SWINGUP_MAX_EPISODE_STEPS,
    CartpoleBalanceEnv, CartpoleEnv, CartpoleSwingupConfig, CartpoleSwingupEnv,
    CartpoleSwingupParams, CartpoleSwingupState, CartpoleTask,
};
#[cfg(feature = "rapier")]
pub use finger::{
    FINGER_SPIN_ID, FingerSpinConfig, FingerSpinEnv, FingerSpinParams, FingerSpinState,
};
