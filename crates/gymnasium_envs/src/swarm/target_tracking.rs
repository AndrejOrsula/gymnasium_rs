//! Cooperative multi-target tracking: 16 trackers keep 8 wandering targets under watch in a
//! walled square.
//!
//! Targets move at `target_speed` along a heading that wanders by up to `target_turn` per step
//! (a uniform perturbation of the unit heading, renormalized) and bounce off the walls; trackers
//! are double integrators that also bounce. A target is covered while some tracker is within
//! `tracking_radius`. Tracker `i`'s reward after a step is the covered fraction of the targets
//! (shared by the team), minus `collision_penalty` per other tracker closer than
//! `collision_distance`, minus `control_cost * |u_i|^2` of its clipped command; the team reward
//! is the trackers' mean. No state terminates; the episode lasts 500 steps of 0.1 s.
//!
//! Observation `Box([16, 36])` in `[-1, 1]`, per tracker: its position over `arena_size / 2`, its
//! velocity over `max_speed`, then the 4 nearest targets and the 4 nearest other trackers,
//! nearest first, each as `[dx / arena_size, dy / arena_size, dvx / (2 max_speed),
//! dvy / (2 max_speed)]`, every feature saturating at the bounds. The scalar info adds `coverage`, `collisions` (tracker pairs closer
//! than `collision_distance`) and `mean_nearest_distance` (each target's distance to its nearest
//! tracker, averaged).

use std::array;

use gymnasium_core::{
    GymnasiumError, GymnasiumResult, Info, InfoValue, Primitive, Registry, Scene,
};
use rand::rngs::StdRng;

use super::{
    Motion, Nearest, SWARM_DT, SwarmConfig, SwarmEnv, SwarmTask, agent_fields, decode_entities,
};
use crate::task_params::{ResetState, task_params};

/// Registration ID of the target-tracking row.
pub const TARGET_TRACKING_ID: &str = "rs/swarm/target_tracking";
/// Controlled trackers.
pub const TARGET_TRACKING_AGENTS: usize = 16;
/// Wandering targets.
pub const TARGET_TRACKING_TARGETS: usize = 8;

/// Arena-to-frame scale of the scene.
const SCENE_SCALE: f32 = 0.95;
const NAME: &str = "TargetTracking";
const AGENTS: usize = TARGET_TRACKING_AGENTS;
const TARGETS: usize = TARGET_TRACKING_TARGETS;
const SENSED: usize = 4;
const FEATURES: usize = 4 + 4 * SENSED * 2;
const SPEED_SLACK: f32 = 1.0e-5;
const HEADING_SLACK: f32 = 1.0e-3;

task_params! {
    /// Target-tracking geometry, dynamics and reward parameters.
    TargetTrackingParams {
        /// Side of the walled square.
        arena_size: f64 = (F64, 10.0, (4.0, 40.0), (8.0, 12.0), Static, "side of the walled square arena"),
        /// Distance within which a tracker covers a target.
        tracking_radius: f64 = (F64, 1.0, (0.1, 5.0), (0.75, 1.25), Dynamic, "distance within which a tracker covers a target"),
        /// Distance below which two trackers count as colliding.
        collision_distance: f64 = (F64, 0.3, (0.0, 2.0), (0.2, 0.4), Dynamic, "distance below which two trackers collide"),
        /// Target speed.
        target_speed: f64 = (F64, 0.5, (0.0, 2.0), (0.3, 0.7), Dynamic, "target speed"),
        /// Largest per-step perturbation of a target's unit heading, per axis.
        target_turn: f64 = (F64, 0.3, (0.0, 2.0), (0.1, 0.5), Dynamic, "largest per-step perturbation of a target heading"),
        /// Tracker speed limit.
        max_speed: f64 = (F64, 1.0, (0.1, 5.0), (0.8, 1.2), Dynamic, "tracker speed limit"),
        /// Tracker acceleration of a full command.
        max_accel: f64 = (F64, 1.0, (0.1, 10.0), (0.8, 1.2), Dynamic, "tracker acceleration of a full command"),
        /// Tracker linear drag rate.
        drag: f64 = (F64, 0.1, (0.0, 5.0), (0.0, 0.2), Dynamic, "tracker linear drag rate"),
        /// Penalty per colliding tracker.
        collision_penalty: f64 = (F64, 0.5, (0.0, 5.0), (0.25, 0.75), Dynamic, "penalty per colliding tracker"),
        /// Weight of the squared clipped command.
        control_cost: f64 = (F64, 0.01, (0.0, 1.0), (0.0, 0.05), Dynamic, "weight of the squared command"),
    }
}

/// Trackers and targets in structure-of-arrays form, plus the trackers' rewards of the step that
/// produced the state. Positions are centred: the walls sit at `+- arena_size / 2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetTrackingState {
    /// Tracker positions.
    pub x: [f32; AGENTS],
    /// Tracker vertical positions.
    pub y: [f32; AGENTS],
    /// Tracker velocities.
    pub vx: [f32; AGENTS],
    /// Tracker vertical velocities.
    pub vy: [f32; AGENTS],
    /// Target positions.
    pub target_x: [f32; TARGETS],
    /// Target vertical positions.
    pub target_y: [f32; TARGETS],
    /// Target unit headings.
    pub target_hx: [f32; TARGETS],
    /// Target vertical unit headings.
    pub target_hy: [f32; TARGETS],
    /// Each tracker's reward of the step that produced this state (zero after a reset).
    pub rewards: [f32; AGENTS],
}

impl TargetTrackingState {
    fn tracker_distance(&self, a: usize, b: usize) -> f32 {
        let (dx, dy) = (self.x[b] - self.x[a], self.y[b] - self.y[a]);
        dx * dx + dy * dy
    }

    fn target_distance(&self, agent: usize, target: usize) -> f32 {
        let (dx, dy) = (
            self.target_x[target] - self.x[agent],
            self.target_y[target] - self.y[agent],
        );
        dx * dx + dy * dy
    }

    /// Each target's squared distance to its nearest tracker.
    fn nearest_tracker(&self) -> [f32; TARGETS] {
        array::from_fn(|target| {
            (0..AGENTS)
                .map(|agent| self.target_distance(agent, target))
                .fold(f32::INFINITY, f32::min)
        })
    }

    /// The fraction of targets some tracker covers.
    #[must_use]
    pub fn coverage(&self, tracking_radius: f64) -> f64 {
        let radius = tracking_radius as f32;
        let covered = self
            .nearest_tracker()
            .iter()
            .filter(|distance| **distance <= radius * radius)
            .count();
        covered as f64 / TARGETS as f64
    }

    fn collisions(&self, agent: usize, collision_distance: f32) -> u32 {
        (0..AGENTS)
            .filter(|other| {
                *other != agent
                    && self.tracker_distance(agent, *other)
                        < collision_distance * collision_distance
            })
            .count() as u32
    }
}

/// Reflect `position` (moving by `velocity`) off walls at `+- half`.
fn bounce(position: f32, velocity: f32, half: f32) -> (f32, f32) {
    if position > half {
        ((2.0 * half - position).max(-half), -velocity)
    } else if position < -half {
        ((-2.0 * half - position).min(half), -velocity)
    } else {
        (position, velocity)
    }
}

/// The target-tracking task marker; see [`TargetTrackingEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct TargetTracking;

/// Cooperative multi-target tracking: `Box([16, 2])` acceleration commands, `Box([16, 36])`
/// per-tracker observations, the trackers' mean reward.
pub type TargetTrackingEnv = SwarmEnv<TargetTracking>;
/// Construction options for [`TargetTrackingEnv`].
pub type TargetTrackingConfig = SwarmConfig<TargetTracking>;

macro_rules! target_fields {
    ($($index:literal)*) => {
        [$(
            concat!("target_", $index, "_x"),
            concat!("target_", $index, "_y"),
            concat!("target_", $index, "_hx"),
            concat!("target_", $index, "_hy"),
        )*]
    };
}

const TRACKER_FIELDS: [&str; 4 * AGENTS] =
    agent_fields!("tracker"; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
const TARGET_FIELDS: [&str; 4 * TARGETS] = target_fields!(0 1 2 3 4 5 6 7);
const FIELD_NAMES: [&str; 4 * (AGENTS + TARGETS)] = {
    let mut names = [""; 4 * (AGENTS + TARGETS)];
    let mut index = 0;
    while index < names.len() {
        names[index] = if index < 4 * AGENTS {
            TRACKER_FIELDS[index]
        } else {
            TARGET_FIELDS[index - 4 * AGENTS]
        };
        index += 1;
    }
    names
};

impl ResetState for TargetTrackingState {
    type Params = TargetTrackingParams;
    const ENV_NAME: &'static str = NAME;
    /// `tracker_<i>_x`, `_y`, `_vx`, `_vy` per tracker, then `target_<j>_x`, `_y`, `_hx`, `_hy`
    /// per target.
    const FIELD_NAMES: &'static [&'static str] = &FIELD_NAMES;

    fn from_fields(values: &[f64]) -> Option<Self> {
        if values.len() != FIELD_NAMES.len() {
            return None;
        }
        let [x, y, vx, vy] = decode_entities::<AGENTS>(&values[..4 * AGENTS])?;
        let [target_x, target_y, target_hx, target_hy] =
            decode_entities::<TARGETS>(&values[4 * AGENTS..])?;
        Some(Self {
            x,
            y,
            vx,
            vy,
            target_x,
            target_y,
            target_hx,
            target_hy,
            rewards: [0.0; AGENTS],
        })
    }

    fn validate(&self, params: &TargetTrackingParams) -> GymnasiumResult<()> {
        let half = (params.arena_size / 2.0) as f32;
        let inside = |value: f32| value.is_finite() && (-half..=half).contains(&value);
        let refuse = |what: String| {
            Err(GymnasiumError::InvalidConfigError(format!(
                "{NAME} initial_state: {what} (exact f32 values)"
            )))
        };
        let limit = params.max_speed as f32 * (1.0 + SPEED_SLACK);
        for agent in 0..AGENTS {
            if !inside(self.x[agent]) || !inside(self.y[agent]) {
                return refuse(format!("tracker {agent} must lie inside the walls"));
            }
            let speed = (self.vx[agent] * self.vx[agent] + self.vy[agent] * self.vy[agent]).sqrt();
            if !speed.is_finite() || speed > limit {
                return refuse(format!("tracker {agent} must not exceed max_speed"));
            }
        }
        for target in 0..TARGETS {
            if !inside(self.target_x[target]) || !inside(self.target_y[target]) {
                return refuse(format!("target {target} must lie inside the walls"));
            }
            let norm = (self.target_hx[target] * self.target_hx[target]
                + self.target_hy[target] * self.target_hy[target])
                .sqrt();
            if !norm.is_finite() || (norm - 1.0).abs() > HEADING_SLACK {
                return refuse(format!("target {target} heading must be a unit vector"));
            }
        }
        Ok(())
    }
}

impl SwarmTask for TargetTracking {
    type Params = TargetTrackingParams;
    type State = TargetTrackingState;

    const ID: &'static str = TARGET_TRACKING_ID;
    const NAME: &'static str = NAME;
    const AGENTS: usize = AGENTS;
    const FEATURES: usize = FEATURES;
    const OBSERVATION_SHAPE: &'static [usize] = &[AGENTS, FEATURES];
    const ACTION_SHAPE: &'static [usize] = &[AGENTS, 2];
    const MAX_EPISODE_STEPS: u64 = 500;
    // Release-build cloud-host host-batch timing (8 lanes, one thread, legal random actions),
    // 2026-11-04, where CartPole ran 72 ns against its 19 ns; not a reference-host record. Sizes
    // splits only.
    const LANE_STEP_NS: u64 = 5_800;
    const RENDER_SIZE: (usize, usize) = (500, 500);
    // Best: every target covered. Worst: none covered, all 15 other trackers colliding
    // (`collision_penalty` = 0.5 each) and the largest command (`control_cost` 0.01 × |u|² ≤ 2):
    // -7.52, rounded outward for `f32` sums.
    const REWARD_RANGE: (f64, f64) = (-7.53, 1.0);

    /// Trackers at rest, uniform in the square (`x` then `y` each); then each target uniform in
    /// the square with a uniform heading.
    fn sample(params: &TargetTrackingParams, rng: &mut StdRng) -> TargetTrackingState {
        use rand::RngExt;

        let half = params.arena_size / 2.0;
        let mut draw = || rng.random_range(-half..half) as f32;
        let mut state = TargetTrackingState {
            x: [0.0; AGENTS],
            y: [0.0; AGENTS],
            vx: [0.0; AGENTS],
            vy: [0.0; AGENTS],
            target_x: [0.0; TARGETS],
            target_y: [0.0; TARGETS],
            target_hx: [0.0; TARGETS],
            target_hy: [0.0; TARGETS],
            rewards: [0.0; AGENTS],
        };
        for agent in 0..AGENTS {
            state.x[agent] = draw();
            state.y[agent] = draw();
        }
        for target in 0..TARGETS {
            state.target_x[target] = rng.random_range(-half..half) as f32;
            state.target_y[target] = rng.random_range(-half..half) as f32;
            (state.target_hx[target], state.target_hy[target]) = super::unit_direction(rng);
        }
        state
    }

    fn advance(
        params: &TargetTrackingParams,
        state: &TargetTrackingState,
        commands: &[f32],
        rng: &mut StdRng,
    ) -> (TargetTrackingState, f64) {
        use rand::RngExt;

        let half = (params.arena_size / 2.0) as f32;
        let motion = Motion {
            max_accel: params.max_accel as f32,
            max_speed: params.max_speed as f32,
            drag: params.drag as f32,
        };
        let mut next = *state;
        let mut effort = [0.0_f32; AGENTS];
        for agent in 0..AGENTS {
            let command = [commands[2 * agent], commands[2 * agent + 1]];
            let ([vx, vy, dx, dy], squared) =
                motion.step(state.vx[agent], state.vy[agent], command);
            (next.x[agent], next.vx[agent]) = bounce(state.x[agent] + dx, vx, half);
            (next.y[agent], next.vy[agent]) = bounce(state.y[agent] + dy, vy, half);
            effort[agent] = squared;
        }
        let turn = params.target_turn as f32;
        let speed = params.target_speed as f32;
        for target in 0..TARGETS {
            // Two draws per target, whatever the turn rate.
            let (ux, uy) = (
                rng.random_range(-1.0..1.0_f64) as f32,
                rng.random_range(-1.0..1.0_f64) as f32,
            );
            let (hx, hy) = (
                state.target_hx[target] + turn * ux,
                state.target_hy[target] + turn * uy,
            );
            let norm = (hx * hx + hy * hy).sqrt();
            let (hx, hy) = if norm > 1.0e-6 {
                (hx / norm, hy / norm)
            } else {
                (state.target_hx[target], state.target_hy[target])
            };
            let step = speed * SWARM_DT;
            (next.target_x[target], next.target_hx[target]) =
                bounce(state.target_x[target] + step * hx, hx, half);
            (next.target_y[target], next.target_hy[target]) =
                bounce(state.target_y[target] + step * hy, hy, half);
        }
        let coverage = next.coverage(params.tracking_radius) as f32;
        let collision = params.collision_distance as f32;
        let mut total = 0.0_f64;
        for (agent, effort) in effort.iter().enumerate() {
            let reward = coverage
                - params.collision_penalty as f32 * next.collisions(agent, collision) as f32
                - params.control_cost as f32 * effort;
            next.rewards[agent] = reward;
            total += f64::from(reward);
        }
        (next, total / AGENTS as f64)
    }

    fn agent_rewards(state: &TargetTrackingState) -> &[f32] {
        &state.rewards
    }

    fn write_observation(
        params: &TargetTrackingParams,
        state: &TargetTrackingState,
        out: &mut [f32],
    ) {
        let extent = params.arena_size as f32;
        let speed = params.max_speed as f32;
        let target_speed = params.target_speed as f32;
        for (agent, row) in out.as_chunks_mut::<FEATURES>().0.iter_mut().enumerate() {
            row[0] = super::unit(2.0 * state.x[agent] / extent);
            row[1] = super::unit(2.0 * state.y[agent] / extent);
            row[2] = super::unit(state.vx[agent] / speed);
            row[3] = super::unit(state.vy[agent] / speed);
            let mut targets = Nearest::<SENSED>::new();
            for target in 0..TARGETS {
                targets.offer(target, state.target_distance(agent, target));
            }
            let mut trackers = Nearest::<SENSED>::new();
            for other in (0..AGENTS).filter(|other| *other != agent) {
                trackers.offer(other, state.tracker_distance(agent, other));
            }
            for (slot, target) in targets.indices().enumerate() {
                let cell = &mut row[4 + 4 * slot..4 + 4 * (slot + 1)];
                cell[0] = super::unit((state.target_x[target] - state.x[agent]) / extent);
                cell[1] = super::unit((state.target_y[target] - state.y[agent]) / extent);
                cell[2] = super::unit(
                    (target_speed * state.target_hx[target] - state.vx[agent]) / (2.0 * speed),
                );
                cell[3] = super::unit(
                    (target_speed * state.target_hy[target] - state.vy[agent]) / (2.0 * speed),
                );
            }
            let base = 4 + 4 * SENSED;
            for (slot, other) in trackers.indices().enumerate() {
                let cell = &mut row[base + 4 * slot..base + 4 * (slot + 1)];
                cell[0] = super::unit((state.x[other] - state.x[agent]) / extent);
                cell[1] = super::unit((state.y[other] - state.y[agent]) / extent);
                cell[2] = super::unit((state.vx[other] - state.vx[agent]) / (2.0 * speed));
                cell[3] = super::unit((state.vy[other] - state.vy[agent]) / (2.0 * speed));
            }
        }
    }

    fn info(params: &TargetTrackingParams, state: &TargetTrackingState, info: &mut Info) {
        let collision = params.collision_distance as f32;
        let collisions: u64 = (0..AGENTS)
            .map(|agent| u64::from(state.collisions(agent, collision)))
            .sum();
        let mean_nearest = state
            .nearest_tracker()
            .iter()
            .map(|distance| f64::from(distance.sqrt()))
            .sum::<f64>()
            / TARGETS as f64;
        info.insert(
            "coverage",
            InfoValue::F64(state.coverage(params.tracking_radius)),
        );
        info.insert("collisions", InfoValue::U64(collisions / 2));
        info.insert("mean_nearest_distance", InfoValue::F64(mean_nearest));
    }

    fn text(params: &TargetTrackingParams, state: &TargetTrackingState) -> String {
        let mut info = Info::new();
        Self::info(params, state, &mut info);
        let value = |key: &str| match info.get(key) {
            Some(InfoValue::F64(value)) => *value,
            Some(InfoValue::U64(value)) => *value as f64,
            _ => 0.0,
        };
        format!(
            "{NAME} trackers={AGENTS} targets={TARGETS} coverage={:.6} collisions={} \
             mean_nearest_distance={:.6}\n",
            value("coverage"),
            value("collisions"),
            value("mean_nearest_distance"),
        )
    }

    /// Trackers with their coverage disc, and every tracker's sensed targets as dots (green
    /// when inside that tracker's disc).
    fn scene_from_observation(params: &TargetTrackingParams, observation: &[f32]) -> Option<Scene> {
        // The tracking radius in observation units (positions over half the side).
        let radius = (2.0 * params.tracking_radius / params.arena_size) as f32;
        // The arena fills 95% of the frame, leaving the background visible around it.
        let mut primitives = vec![Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 1.9,
            height: 1.9,
            color: [236, 240, 245, 255],
        }];
        let mut trackers = Vec::with_capacity(2 * AGENTS);
        let mut targets = Vec::with_capacity(SENSED * AGENTS);
        for row in observation.as_chunks::<FEATURES>().0 {
            let (x, y) = (SCENE_SCALE * row[0], SCENE_SCALE * row[1]);
            primitives.push(Primitive::Circle {
                x,
                y,
                radius: SCENE_SCALE * radius,
                color: [60, 110, 200, 40],
            });
            trackers.push(Primitive::Circle {
                x,
                y,
                radius: 0.025,
                color: [60, 110, 200, 255],
            });
            for slot in 0..SENSED {
                let cell = &row[4 + 4 * slot..4 + 4 * (slot + 1)];
                // Relative positions are over the whole side; the scene spans it as 2 units.
                let (tx, ty) = (
                    x + SCENE_SCALE * 2.0 * cell[0],
                    y + SCENE_SCALE * 2.0 * cell[1],
                );
                let covered = (2.0 * cell[0]).hypot(2.0 * cell[1]) <= radius;
                targets.push(Primitive::Circle {
                    x: tx,
                    y: ty,
                    radius: 0.02,
                    color: if covered {
                        [55, 170, 90, 255]
                    } else {
                        [235, 90, 55, 255]
                    },
                });
            }
        }
        primitives.extend(trackers);
        primitives.extend(targets);
        Some(Scene {
            primitives,
            aspect_ratio: 1.0,
        })
    }
}

/// Stateless scene entry point: the trackers and their sensed targets an observation shows, or
/// `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    TargetTrackingEnv::scene_from_observation(observation, params)
}

/// Register [`TargetTrackingEnv`] under [`TARGET_TRACKING_ID`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    super::register_task::<TargetTracking>(registry)
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    #[test]
    fn bounce_reflects_off_both_walls() {
        assert_eq!(bounce(5.5, 1.0, 5.0), (4.5, -1.0));
        assert_eq!(bounce(-5.25, -1.0, 5.0), (-4.75, 1.0));
        assert_eq!(bounce(1.0, 1.0, 5.0), (1.0, 1.0));
    }

    #[test]
    fn trackers_on_every_target_cover_all_of_them() {
        let params = TargetTrackingParams {
            target_speed: 0.0,
            ..TargetTrackingParams::default()
        };
        let mut rng = StdRng::seed_from_u64(11);
        let mut state = TargetTracking::sample(&params, &mut rng);
        // Park a tracker on each target and spread the rest along a far edge.
        for agent in 0..AGENTS {
            if agent < TARGETS {
                state.x[agent] = state.target_x[agent];
                state.y[agent] = state.target_y[agent];
            } else {
                state.x[agent] = -4.5 + 0.6 * (agent - TARGETS) as f32;
                state.y[agent] = -4.9;
            }
        }
        let (next, _) = TargetTracking::advance(&params, &state, &[0.0; 2 * AGENTS], &mut rng);
        assert_eq!(next.coverage(params.tracking_radius), 1.0);
        let free: Vec<f32> = (TARGETS..AGENTS).map(|agent| next.rewards[agent]).collect();
        // Uncrowded trackers earn exactly the shared coverage.
        assert!(free.contains(&1.0), "{free:?}");
    }

    #[test]
    fn targets_keep_unit_headings_and_stay_inside() {
        let params = TargetTrackingParams::default();
        let mut rng = StdRng::seed_from_u64(12);
        let mut state = TargetTracking::sample(&params, &mut rng);
        for _ in 0..2_000 {
            state = TargetTracking::advance(&params, &state, &[1.0; 2 * AGENTS], &mut rng).0;
        }
        ResetState::validate(&state, &params).unwrap();
    }
}
