//! Tasks after the DeepMind Control Suite (Tassa et al. 2018, "DeepMind Control Suite"), the
//! standard benchmark for pixel-based and state-based continuous control.
//!
//! Each row follows its suite task (`domain-task`) for the action and observation layout, reward
//! shaping (`rewards`), reset distribution, control interval and 1,000-step episode, and renders
//! RGB frames for pixel-based learning. Cartpole is an analytic host row; Cheetah, Walker and
//! Finger run on this crate's Rapier 2D articulated-body simulation (`rapier` feature), so there
//! is no MuJoCo trajectory-parity claim. IDs carry no version suffix.

pub mod cartpole;
#[cfg(feature = "rapier")]
pub mod cheetah;
#[cfg(feature = "rapier")]
pub mod finger;
pub(crate) mod rewards;
#[cfg(feature = "rapier")]
pub mod walker;

pub use cartpole::{
    CARTPOLE_SWINGUP_ID, CARTPOLE_SWINGUP_MAX_EPISODE_STEPS, CartpoleSwingupConfig,
    CartpoleSwingupEnv, CartpoleSwingupParams, CartpoleSwingupState,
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
pub use walker::{
    WALKER_RUN_ID, WALKER_WALK_ID, WalkerRunConfig, WalkerRunEnv, WalkerRunParams, WalkerState,
    WalkerWalkConfig, WalkerWalkEnv, WalkerWalkParams,
};
