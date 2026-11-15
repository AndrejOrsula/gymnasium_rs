//! Multi-agent swarm rows: many point-mass agents controlled together, with per-agent
//! observations and rewards, on one generic [`SwarmEnv`] over a [`SwarmTask`].
//!
//! # Multi-agent layout
//!
//! A row with `N` agents takes a `Box([N, 2])` action in `[-1, 1]` (each agent's planar
//! acceleration command; values outside are clipped) and publishes a `Box([N, K])` observation in
//! `[-1, 1]` whose row `i` is agent `i`'s egocentric view: its own position and velocity, then its
//! nearest neighbours (and, where the task has them, targets) relative to itself. Rows are
//! homogeneous, so one policy can be shared across agents by applying it to every row (parameter
//! sharing), and a vector or host batch carries `num_envs x N` agents in one contiguous buffer.
//!
//! The scalar reward is the mean of the agents' rewards; every scalar step `Info` lists the
//! individual rewards under `agent_rewards` (in agent order) beside the task's swarm metrics.
//!
//! # Dynamics
//!
//! Agents are double integrators: each fixed `0.1 s` step applies the clipped command times
//! `max_accel` and linear drag to the velocity (semi-implicit Euler), limits the speed to
//! `max_speed`, then moves the agent. State lives in structure-of-arrays `f32` buffers and every
//! step uses only `+`, `-`, `*`, `/` and `sqrt`, which IEEE 754 rounds exactly, so trajectories
//! are bit-identical across targets. Neighbour queries bucket agents into a uniform grid of cells
//! no smaller than the sensing radius with one counting sort (`CellList`), so a query scans the
//! 3 x 3 block of cells around an agent instead of the whole swarm.

pub mod flocking;
pub mod target_tracking;

pub use flocking::{
    FLOCKING_AGENTS, FLOCKING_ID, Flocking, FlockingConfig, FlockingEnv, FlockingParams,
    FlockingState,
};
pub use target_tracking::{
    TARGET_TRACKING_AGENTS, TARGET_TRACKING_ID, TARGET_TRACKING_TARGETS, TargetTracking,
    TargetTrackingConfig, TargetTrackingEnv, TargetTrackingParams, TargetTrackingState,
};

mod swarm_env;

use gymnasium_core::space::BoxSpace;
use rand::rngs::StdRng;

pub use swarm_env::{AGENT_REWARDS_KEY, SWARM_DT, SwarmConfig, SwarmTask, register_task};
pub(crate) use swarm_env::{
    CellList, Motion, Nearest, agent_fields, decode_entities, unit, unit_direction,
};

// Defined here rather than in `swarm_env`: `any::type_name` of this type is each row's published
// `EnvSpec::entry_point`, so its path must stay `swarm::SwarmEnv`. The implementation lives in
// `swarm_env`.
/// A swarm row: `Box([T::AGENTS, 2])` actions and a `Box([T::AGENTS, T::FEATURES])`
/// observation (see the [module documentation](crate::swarm)).
#[derive(Debug)]
pub struct SwarmEnv<T: SwarmTask> {
    /// Boxed with the state below: a pinned swarm state is kilobytes.
    cfg: Box<SwarmConfig<T>>,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    /// Boxed: a swarm state is a kilobyte or more, and the erased catalog enums hold
    /// environments inline.
    state: Option<Box<T::State>>,
}
