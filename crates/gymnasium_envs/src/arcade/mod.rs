//! Two-player arcade sports rows: the agent plays one side of a planar ball game against a
//! built-in scripted opponent. Each row is a [`crate::task_env::HostTask`] that supplies the
//! game's physics, serve distribution, opponent, observation and presentation.
//!
//! # Rows
//!
//! - `rs/arcade/volleyball` ([`volleyball`]): two dome-shaped players either side of a fence keep
//!   a ball off their floor, with the court, physics, `Discrete(6)` action table and 12-value
//!   observation of the open-source `slimevolleygym` benchmark.
//! - `rs/arcade/air_hockey` ([`air_hockey`]): a mallet driven by `Box([2])` velocity commands
//!   strikes a puck into the opponent's goal on a low-friction table.
//! - `rs/arcade/paddle_ball` ([`paddle_ball`]): the two-paddle table-tennis video game, with
//!   `Discrete(3)` paddle moves and speed-up and angled returns.
//!
//! # Scoring and determinism
//!
//! Continuous commands are clipped to `[-1, 1]`. Each step advances the game by one decision
//! under the agent's action and the opponent's reply, and pays `+1` for each point the agent
//! wins and `-1` for each it loses (plus any per-task shaping). The step that ends the match (a
//! side reaching its target or losing its last life) reports `terminated`.
//!
//! All physics runs in `f64` with `+`, `-`, `*`, `/` and `sqrt` only, which IEEE 754 rounds
//! exactly, so seeded trajectories are bit-identical across targets; the opponent's randomness
//! and every serve draw from the environment's stream a fixed number of times per step.

pub mod air_hockey;
pub mod paddle_ball;
pub mod volleyball;

pub use air_hockey::{
    AIR_HOCKEY_ID, AirHockey, AirHockeyConfig, AirHockeyEnv, AirHockeyParams, AirHockeyState,
};
pub use paddle_ball::{
    PADDLE_BALL_ID, PaddleBall, PaddleBallConfig, PaddleBallEnv, PaddleBallParams, PaddleBallState,
};
pub use volleyball::{
    VOLLEYBALL_ID, Volleyball, VolleyballConfig, VolleyballEnv, VolleyballParams, VolleyballState,
};

mod body;

pub use body::Body;
pub(crate) use body::{arc_points, count, uniform, uniform_in};
