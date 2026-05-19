//! Rust-native environments for `gymnasium_rs`.

#[cfg(feature = "ndarray")]
pub mod classic_control;

#[cfg(feature = "ratatui")]
pub mod ratatui;

#[cfg(feature = "ndarray")]
pub use classic_control::{
    cart_pole::{
        CartPoleConfig, CartPoleEnv, CartPoleState, CART_POLE_ID, CART_POLE_MAX_EPISODE_STEPS,
    },
    mountain_car::{
        MountainCarConfig, MountainCarEnv, MountainCarState, MOUNTAIN_CAR_ID,
        MOUNTAIN_CAR_MAX_EPISODE_STEPS,
    },
};

#[cfg(feature = "ndarray")]
pub fn register_all(
    registry: &mut gymnasium_core::Registry,
) -> gymnasium_core::GymnasiumResult<()> {
    classic_control::register_all(registry)
}
