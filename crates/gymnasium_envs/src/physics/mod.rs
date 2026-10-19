//! Rapier-backed native 2D physics environments.
//!
//! Trace-path math, meaning anything that feeds a published observation, reward, flag, info
//! value or physics state, calls the `libm` crate instead of std's platform `f64` transcendentals
//! (`sin`, `cos`, `hypot` and the like), just as Rapier's `enhanced-determinism` feature does for
//! the solver, so traces match bit for bit across architectures. Renderers that only decode
//! published observations for drawing may keep std math.

pub mod lander;
pub mod pusher;
pub mod reacher;
mod world;

pub use lander::{
    LANDER_CONTINUOUS_ID, LANDER_ID, LanderConfig, LanderContinuousConfig, LanderContinuousEnv,
    LanderEnv, LanderParams, LanderState, register_lander, register_lander_continuous,
};
pub use pusher::{
    PUSHER_ID, PusherConfig, PusherEnv, PusherParams, PusherState, register as register_pusher,
};
pub use reacher::{
    REACHER_ID, ReacherConfig, ReacherEnv, ReacherParams, ReacherState,
    register as register_reacher,
};
