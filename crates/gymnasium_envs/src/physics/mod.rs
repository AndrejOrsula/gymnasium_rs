//! Native physics environments: the Rapier 2D rows (Lander, Reacher, Pusher and the planar
//! Gymnasium MuJoCo and Control Suite locomotion rows), the Rapier 3D rows (Ant, Humanoid and
//! HumanoidStandup, behind `rapier3d`) and the contact-free rows on the analytic planar chain
//! solver (`chain`), which calls no Rapier code but shares the articulated-task layer behind
//! `rapier`.
//!
//! Trace-path math, meaning anything that feeds a published observation, reward, flag, info
//! value or physics state, calls the `libm` crate instead of std's platform `f64` transcendentals
//! (`sin`, `cos`, `hypot` and the like), just as Rapier's `enhanced-determinism` feature does for
//! the solver, so traces match bit for bit across architectures. Renderers that only decode
//! published observations for drawing may keep std math.

pub(crate) mod chain;
pub(crate) mod chain_models;
pub mod gym_chain;
pub mod gym_locomotion;
#[cfg(feature = "rapier3d")]
pub mod gym_spatial;
pub mod lander;
pub(crate) mod locomotion;
pub(crate) mod models;
pub(crate) mod planar;
pub mod pusher;
pub mod reacher;
#[cfg(feature = "rapier3d")]
pub(crate) mod spatial;
mod world;

pub use gym_chain::{
    INVERTED_DOUBLE_PENDULUM_ID, INVERTED_PENDULUM_ID, InvertedDoublePendulumConfig,
    InvertedDoublePendulumEnv, InvertedDoublePendulumParams, InvertedDoublePendulumState,
    InvertedPendulumConfig, InvertedPendulumEnv, InvertedPendulumParams, InvertedPendulumState,
    SWIMMER_ID, SwimmerConfig, SwimmerEnv, SwimmerParams, SwimmerState,
};
pub use gym_locomotion::{
    HALF_CHEETAH_ID, HOPPER_ID, HalfCheetahConfig, HalfCheetahEnv, HalfCheetahParams,
    HalfCheetahState, HopperConfig, HopperEnv, HopperParams, HopperState, WALKER2D_ID,
    Walker2dConfig, Walker2dEnv, Walker2dParams, Walker2dState,
};
#[cfg(feature = "rapier3d")]
pub use gym_spatial::{
    ANT_ID, AntConfig, AntEnv, AntParams, AntState, HUMANOID_ID, HUMANOID_STANDUP_ID,
    HumanoidConfig, HumanoidEnv, HumanoidParams, HumanoidStandupConfig, HumanoidStandupEnv,
    HumanoidStandupParams, HumanoidState,
};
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
