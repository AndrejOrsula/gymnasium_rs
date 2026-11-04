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

use rand::rngs::StdRng;

/// One body's planar position and velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
}

impl Body {
    pub(crate) const fn at(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            vx: 0.0,
            vy: 0.0,
        }
    }

    /// This body seen from the side whose direction is `dir` (`1` right, `-1` left).
    pub(crate) fn seen_from(self, dir: f64) -> [f64; 4] {
        [self.x * dir, self.y, self.vx * dir, self.vy]
    }

    pub(crate) fn finite(self) -> bool {
        [self.x, self.y, self.vx, self.vy]
            .iter()
            .all(|value| value.is_finite())
    }

    pub(crate) fn speed(self) -> f64 {
        (self.vx * self.vx + self.vy * self.vy).sqrt()
    }
}

/// A uniform draw in `[0, 1)`.
pub(crate) fn uniform(rng: &mut StdRng) -> f64 {
    use rand::RngExt;

    rng.random_range(0.0..1.0)
}

/// A uniform draw in `[low, high)`.
pub(crate) fn uniform_in(rng: &mut StdRng, low: f64, high: f64) -> f64 {
    low + (high - low) * uniform(rng)
}

/// A count reset field: a non-negative integral value, or `u32::MAX` (which every row's
/// validation refuses) for any other.
pub(crate) fn count(value: f64) -> u32 {
    if value.fract() == 0.0 && (0.0..f64::from(u32::MAX)).contains(&value) {
        value as u32
    } else {
        u32::MAX
    }
}

/// `segments + 1` points of an elliptical arc (radii in frame units per axis) counter-clockwise
/// from `start` over `sweep` radians, for scenes only.
pub(crate) fn arc_points(
    centre: (f32, f32),
    radius: (f32, f32),
    start: f32,
    sweep: f32,
    segments: usize,
) -> Vec<(f32, f32)> {
    let step = sweep / segments as f32;
    (0..=segments)
        .map(|index| {
            let angle = start + step * index as f32;
            (
                centre.0 + radius.0 * angle.cos(),
                centre.1 + radius.1 * angle.sin(),
            )
        })
        .collect()
}
