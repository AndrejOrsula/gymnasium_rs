//! Decentralized flocking: 64 agents on a periodic square learn to move together without
//! crowding.
//!
//! Each agent senses only the neighbours within `sensing_radius` on the torus (the square's
//! edges wrap). Agent `i`'s reward after a step is
//!
//! `alignment_weight * mean_j (v_i . v_j) / max_speed^2` over its sensed neighbours (or
//! `-isolation_penalty` with none), minus `collision_penalty` per sensed neighbour closer than
//! `collision_distance` (collisions are found among the sensed neighbours, so a
//! `collision_distance` above `sensing_radius` counts only pairs within `sensing_radius`), minus
//! `control_cost * |u_i|^2` of its clipped command,
//!
//! so moving fast in a common direction pays most, and the swarm's reward is the agents' mean. No
//! state terminates; the episode lasts 500 steps of 0.1 s.
//!
//! Observation `Box([64, 34])` in `[-1, 1]`, per agent: its position (`2 x / arena_size - 1`,
//! same for `y`), its velocity over `max_speed`, then its 6 nearest sensed neighbours, nearest
//! first, each as `[present, dx / sensing_radius, dy / sensing_radius, dvx / (2 max_speed),
//! dvy / (2 max_speed)]` (all zero for an empty slot). The scalar info adds `polarization` (the
//! norm of the mean heading, `1` for a perfectly aligned flock), `collisions` (sensed pairs closer
//! than `collision_distance`) and `mean_neighbours`.

use gymnasium_core::{
    GymnasiumError, GymnasiumResult, Info, InfoValue, Primitive, Registry, Scene,
};
use rand::rngs::StdRng;

use super::{
    CellList, Motion, Nearest, SwarmConfig, SwarmEnv, SwarmTask, agent_fields, decode_entities,
};
use crate::task_params::{ResetState, task_params};

/// Registration ID of the flocking row.
pub const FLOCKING_ID: &str = "rs/swarm/flocking";
/// Agents in the flock.
pub const FLOCKING_AGENTS: usize = 64;

/// Arena-to-frame scale of the scene.
const SCENE_SCALE: f32 = 0.95;
const NAME: &str = "Flocking";
const AGENTS: usize = FLOCKING_AGENTS;
const NEIGHBOURS: usize = 6;
const FEATURES: usize = 4 + 5 * NEIGHBOURS;
/// Relative slack on the speed limit for a pinned state (a live state's rescaled speed can land
/// an ulp above it).
const SPEED_SLACK: f32 = 1.0e-5;

task_params! {
    /// Flocking geometry, dynamics and reward parameters.
    FlockingParams {
        /// Side of the periodic square.
        arena_size: f64 = (F64, 10.0, (4.0, 40.0), (8.0, 12.0), Static, "side of the periodic square arena"),
        /// Distance within which an agent senses a neighbour.
        sensing_radius: f64 = (F64, 2.0, (0.5, 5.0), (1.5, 2.5), Static, "distance within which an agent senses a neighbour"),
        /// Distance below which two agents count as colliding.
        collision_distance: f64 = (F64, 0.4, (0.0, 2.0), (0.3, 0.5), Dynamic, "distance below which two agents collide"),
        /// Speed limit.
        max_speed: f64 = (F64, 1.0, (0.1, 5.0), (0.8, 1.2), Dynamic, "speed limit"),
        /// Acceleration of a full command.
        max_accel: f64 = (F64, 1.0, (0.1, 10.0), (0.8, 1.2), Dynamic, "acceleration of a full command"),
        /// Linear drag rate.
        drag: f64 = (F64, 0.1, (0.0, 5.0), (0.0, 0.2), Dynamic, "linear drag rate"),
        /// Weight of the velocity-alignment term.
        alignment_weight: f64 = (F64, 1.0, (0.0, 2.0), (0.5, 1.5), Dynamic, "weight of the velocity alignment term"),
        /// Penalty per colliding neighbour.
        collision_penalty: f64 = (F64, 1.0, (0.0, 5.0), (0.5, 1.5), Dynamic, "penalty per colliding neighbour"),
        /// Penalty for sensing no neighbour.
        isolation_penalty: f64 = (F64, 0.5, (0.0, 2.0), (0.25, 0.75), Dynamic, "penalty for sensing no neighbour"),
        /// Weight of the squared clipped command.
        control_cost: f64 = (F64, 0.01, (0.0, 1.0), (0.0, 0.05), Dynamic, "weight of the squared command"),
    }
}

impl FlockingParams {
    fn motion(&self) -> Motion {
        Motion {
            max_accel: self.max_accel as f32,
            max_speed: self.max_speed as f32,
            drag: self.drag as f32,
        }
    }
}

/// The flock in structure-of-arrays form, plus the agents' rewards of the step that produced it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlockingState {
    /// Positions in `[0, arena_size)`.
    pub x: [f32; AGENTS],
    /// Vertical positions in `[0, arena_size)`.
    pub y: [f32; AGENTS],
    /// Velocities.
    pub vx: [f32; AGENTS],
    /// Vertical velocities.
    pub vy: [f32; AGENTS],
    /// Each agent's reward of the step that produced this state (zero after a reset).
    pub rewards: [f32; AGENTS],
}

/// One agent's view of its sensed neighbourhood.
struct Neighbourhood {
    nearest: Nearest<NEIGHBOURS>,
    sensed: u32,
    alignment: f32,
    collisions: u32,
}

impl FlockingState {
    fn grid(&self, params: &FlockingParams) -> CellList<AGENTS> {
        CellList::build(
            &self.x,
            &self.y,
            &self.vx,
            &self.vy,
            params.arena_size as f32,
            params.sensing_radius as f32,
        )
    }

    /// Agent `agent`'s sensed neighbourhood. The candidate loop is branch-light: every
    /// candidate's torus displacement, distance and contributions are computed unconditionally
    /// and masked, and only a sensed neighbour reaches the nearest-K insertion. Nearest entries
    /// are the grid's sorted slots.
    fn neighbourhood(
        &self,
        params: &FlockingParams,
        grid: &CellList<AGENTS>,
        agent: usize,
    ) -> Neighbourhood {
        let extent = params.arena_size as f32;
        let half = extent / 2.0;
        let radius = params.sensing_radius as f32;
        let (radius2, collision2) = (
            radius * radius,
            (params.collision_distance * params.collision_distance) as f32,
        );
        let speed_scale = (params.max_speed * params.max_speed) as f32;
        let (px, py, pvx, pvy) = (self.x[agent], self.y[agent], self.vx[agent], self.vy[agent]);
        let fold = |delta: f32| {
            delta
                - extent * (f32::from(u8::from(delta > half)) - f32::from(u8::from(delta < -half)))
        };
        let mut view = Neighbourhood {
            nearest: Nearest::new(),
            sensed: 0,
            alignment: 0.0,
            collisions: 0,
        };
        grid.for_ranges(px, py, |range| {
            for slot in range {
                let dx = fold(grid.x[slot] - px);
                let dy = fold(grid.y[slot] - py);
                let distance = dx * dx + dy * dy;
                let sensed = distance <= radius2 && usize::from(grid.members[slot]) != agent;
                let weight = f32::from(u8::from(sensed));
                view.sensed += u32::from(sensed);
                view.alignment +=
                    weight * (pvx * grid.vx[slot] + pvy * grid.vy[slot]) / speed_scale;
                view.collisions += u32::from(sensed && distance < collision2);
                if sensed {
                    view.nearest.offer(slot, distance);
                }
            }
        });
        view
    }

    fn displacement(extent: f32, from: f32, to: f32) -> f32 {
        let mut delta = to - from;
        if delta > extent / 2.0 {
            delta -= extent;
        } else if delta < -extent / 2.0 {
            delta += extent;
        }
        delta
    }

    /// The heading order parameter: the norm of the agents' mean unit velocity.
    #[must_use]
    pub fn polarization(&self) -> f64 {
        let (mut sx, mut sy) = (0.0_f64, 0.0_f64);
        for agent in 0..AGENTS {
            let speed = f64::from(self.vx[agent]).hypot(f64::from(self.vy[agent]));
            if speed > 0.0 {
                sx += f64::from(self.vx[agent]) / speed;
                sy += f64::from(self.vy[agent]) / speed;
            }
        }
        sx.hypot(sy) / AGENTS as f64
    }
}

/// The flocking task marker; see [`FlockingEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Flocking;

/// Decentralized flocking: `Box([64, 2])` acceleration commands, `Box([64, 34])` per-agent
/// observations, the agents' mean reward.
pub type FlockingEnv = SwarmEnv<Flocking>;
/// Construction options for [`FlockingEnv`].
pub type FlockingConfig = SwarmConfig<Flocking>;

const FIELD_NAMES: [&str; 4 * AGENTS] = agent_fields!("agent";
    0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33
    34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63);

impl ResetState for FlockingState {
    type Params = FlockingParams;
    const ENV_NAME: &'static str = NAME;
    /// `agent_<i>_x`, `_y`, `_vx`, `_vy` per agent.
    const FIELD_NAMES: &'static [&'static str] = &FIELD_NAMES;

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [x, y, vx, vy] = decode_entities::<AGENTS>(values)?;
        Some(Self {
            x,
            y,
            vx,
            vy,
            rewards: [0.0; AGENTS],
        })
    }

    fn validate(&self, params: &FlockingParams) -> GymnasiumResult<()> {
        let extent = params.arena_size as f32;
        let limit = params.max_speed as f32 * (1.0 + SPEED_SLACK);
        for agent in 0..AGENTS {
            let inside = |value: f32| value.is_finite() && (0.0..extent).contains(&value);
            if !inside(self.x[agent]) || !inside(self.y[agent]) {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "{NAME} initial_state: agent {agent} must lie in [0, arena_size)^2 (exact f32 values)"
                )));
            }
            let speed = (self.vx[agent] * self.vx[agent] + self.vy[agent] * self.vy[agent]).sqrt();
            if !speed.is_finite() || speed > limit {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "{NAME} initial_state: agent {agent} must not exceed max_speed (exact f32 values)"
                )));
            }
        }
        Ok(())
    }
}

impl SwarmTask for Flocking {
    type Params = FlockingParams;
    type State = FlockingState;

    const ID: &'static str = FLOCKING_ID;
    const NAME: &'static str = NAME;
    const AGENTS: usize = AGENTS;
    const FEATURES: usize = FEATURES;
    const OBSERVATION_SHAPE: &'static [usize] = &[AGENTS, FEATURES];
    const ACTION_SHAPE: &'static [usize] = &[AGENTS, 2];
    const MAX_EPISODE_STEPS: u64 = 500;
    // Release-build cloud-host host-batch timing (8 lanes, one thread, legal random actions),
    // 2026-11-04, where CartPole ran 72 ns against its 19 ns; not a reference-host record. Sizes
    // splits only.
    const LANE_STEP_NS: u64 = 50_000;
    const RENDER_SIZE: (usize, usize) = (500, 500);
    // Best: perfect alignment (`alignment_weight` = 1). Worst: anti-alignment (1, above the 0.5
    // isolation penalty), all 63 other agents colliding (`collision_penalty` = 1 each) and the
    // largest command (`control_cost` 0.01 × |u|² ≤ 2): -64.02, rounded outward for `f32` sums.
    const REWARD_RANGE: (f64, f64) = (-64.03, 1.0);

    /// Per agent: `x`, `y` uniform in the square, then a uniform heading and a speed
    /// uniform in `[0, max_speed)`.
    fn sample(params: &FlockingParams, rng: &mut StdRng) -> FlockingState {
        use rand::RngExt;

        let extent = params.arena_size;
        let mut state = FlockingState {
            x: [0.0; AGENTS],
            y: [0.0; AGENTS],
            vx: [0.0; AGENTS],
            vy: [0.0; AGENTS],
            rewards: [0.0; AGENTS],
        };
        for agent in 0..AGENTS {
            state.x[agent] = wrap(rng.random_range(0.0..extent) as f32, extent as f32);
            state.y[agent] = wrap(rng.random_range(0.0..extent) as f32, extent as f32);
            let (hx, hy) = super::unit_direction(rng);
            let speed = rng.random_range(0.0..params.max_speed) as f32;
            state.vx[agent] = hx * speed;
            state.vy[agent] = hy * speed;
        }
        state
    }

    fn advance(
        params: &FlockingParams,
        state: &FlockingState,
        commands: &[f32],
        _rng: &mut StdRng,
    ) -> (FlockingState, f64) {
        let motion = params.motion();
        let extent = params.arena_size as f32;
        let mut next = *state;
        let mut effort = [0.0_f32; AGENTS];
        for agent in 0..AGENTS {
            let command = [commands[2 * agent], commands[2 * agent + 1]];
            let ([vx, vy, dx, dy], squared) =
                motion.step(state.vx[agent], state.vy[agent], command);
            next.vx[agent] = vx;
            next.vy[agent] = vy;
            next.x[agent] = wrap(state.x[agent] + dx, extent);
            next.y[agent] = wrap(state.y[agent] + dy, extent);
            effort[agent] = squared;
        }
        let grid = next.grid(params);
        let mut total = 0.0_f64;
        for (agent, effort) in effort.iter().enumerate() {
            let view = next.neighbourhood(params, &grid, agent);
            let order = if view.sensed == 0 {
                -params.isolation_penalty as f32
            } else {
                params.alignment_weight as f32 * view.alignment / view.sensed as f32
            };
            let reward = order
                - params.collision_penalty as f32 * view.collisions as f32
                - params.control_cost as f32 * effort;
            next.rewards[agent] = reward;
            total += f64::from(reward);
        }
        (next, total / AGENTS as f64)
    }

    fn agent_rewards(state: &FlockingState) -> &[f32] {
        &state.rewards
    }

    fn write_observation(params: &FlockingParams, state: &FlockingState, out: &mut [f32]) {
        let extent = params.arena_size as f32;
        let radius = params.sensing_radius as f32;
        let speed = params.max_speed as f32;
        let grid = state.grid(params);
        for (agent, row) in out.as_chunks_mut::<FEATURES>().0.iter_mut().enumerate() {
            row.fill(0.0);
            row[0] = super::unit(2.0 * state.x[agent] / extent - 1.0);
            row[1] = super::unit(2.0 * state.y[agent] / extent - 1.0);
            row[2] = super::unit(state.vx[agent] / speed);
            row[3] = super::unit(state.vy[agent] / speed);
            let view = state.neighbourhood(params, &grid, agent);
            for (index, slot) in view.nearest.indices().enumerate() {
                let cell = &mut row[4 + 5 * index..4 + 5 * (index + 1)];
                cell[0] = 1.0;
                cell[1] = super::unit(
                    FlockingState::displacement(extent, state.x[agent], grid.x[slot]) / radius,
                );
                cell[2] = super::unit(
                    FlockingState::displacement(extent, state.y[agent], grid.y[slot]) / radius,
                );
                cell[3] = super::unit((grid.vx[slot] - state.vx[agent]) / (2.0 * speed));
                cell[4] = super::unit((grid.vy[slot] - state.vy[agent]) / (2.0 * speed));
            }
        }
    }

    fn info(params: &FlockingParams, state: &FlockingState, info: &mut Info) {
        let grid = state.grid(params);
        let (mut collisions, mut sensed) = (0_u64, 0_u64);
        for agent in 0..AGENTS {
            let view = state.neighbourhood(params, &grid, agent);
            collisions += u64::from(view.collisions);
            sensed += u64::from(view.sensed);
        }
        info.insert("polarization", InfoValue::F64(state.polarization()));
        info.insert("collisions", InfoValue::U64(collisions / 2));
        info.insert(
            "mean_neighbours",
            InfoValue::F64(sensed as f64 / AGENTS as f64),
        );
    }

    fn text(params: &FlockingParams, state: &FlockingState) -> String {
        let mut info = Info::new();
        Self::info(params, state, &mut info);
        let value = |key: &str| match info.get(key) {
            Some(InfoValue::F64(value)) => *value,
            Some(InfoValue::U64(value)) => *value as f64,
            _ => 0.0,
        };
        format!(
            "{NAME} agents={AGENTS} polarization={:.6} collisions={} mean_neighbours={:.6}\n",
            value("polarization"),
            value("collisions"),
            value("mean_neighbours"),
        )
    }

    /// Agents as dots with a heading tick, and a red link between each agent and every sensed
    /// neighbour closer than `collision_distance`.
    fn scene_from_observation(params: &FlockingParams, observation: &[f32]) -> Option<Scene> {
        let collision = (params.collision_distance / params.sensing_radius) as f32;
        let to_scene = SCENE_SCALE * (params.sensing_radius / params.arena_size * 2.0) as f32;
        // The arena fills 95% of the frame, leaving the background visible around it.
        let mut primitives = vec![Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 1.9,
            height: 1.9,
            color: [18, 24, 38, 255],
        }];
        let mut agents = Vec::with_capacity(2 * AGENTS);
        for row in observation.as_chunks::<FEATURES>().0 {
            let (x, y) = (SCENE_SCALE * row[0], SCENE_SCALE * row[1]);
            for slot in 0..NEIGHBOURS {
                let cell = &row[4 + 5 * slot..4 + 5 * (slot + 1)];
                match cell[0] {
                    0.0 => {
                        if cell[1..].iter().any(|value| *value != 0.0) {
                            return None;
                        }
                    }
                    1.0 => {
                        if cell[1].hypot(cell[2]) < collision {
                            primitives.push(Primitive::Line {
                                x1: x,
                                y1: y,
                                x2: x + cell[1] * to_scene,
                                y2: y + cell[2] * to_scene,
                                width: 0.006,
                                color: [235, 80, 70, 255],
                            });
                        }
                    }
                    _ => return None,
                }
            }
            agents.push(Primitive::Line {
                x1: x,
                y1: y,
                x2: x + 0.05 * row[2],
                y2: y + 0.05 * row[3],
                width: 0.008,
                color: [120, 200, 240, 255],
            });
            agents.push(Primitive::Circle {
                x,
                y,
                radius: 0.018,
                color: [240, 245, 250, 255],
            });
        }
        primitives.extend(agents);
        Some(Scene {
            primitives,
            aspect_ratio: 1.0,
        })
    }
}

/// `value` folded into `[0, extent)`.
fn wrap(value: f32, extent: f32) -> f32 {
    let folded = value - extent * (value / extent).floor();
    if folded >= extent || folded < 0.0 {
        0.0
    } else {
        folded
    }
}

/// Stateless scene entry point: the flock an observation shows, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    FlockingEnv::scene_from_observation(observation, params)
}

/// Register [`FlockingEnv`] under [`FLOCKING_ID`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    super::register_task::<Flocking>(registry)
}

#[cfg(test)]
mod tests {
    use std::array;

    use rand::SeedableRng;

    use super::*;

    #[test]
    fn wrap_folds_into_the_square() {
        assert_eq!(wrap(10.5, 10.0), 0.5);
        assert_eq!(wrap(-0.25, 10.0), 9.75);
        assert_eq!(wrap(3.0, 10.0), 3.0);
        assert!((0.0..10.0).contains(&wrap(-1.0e-9, 10.0)));
    }

    #[test]
    fn an_aligned_lattice_pays_full_alignment_and_no_penalty() {
        // An 8 x 8 lattice of spacing 1.25 (no collisions, four or more sensed neighbours),
        // every agent at full speed along +x with a zero command.
        let params = FlockingParams::default();
        let mut state = FlockingState {
            x: array::from_fn(|agent| 0.6 + 1.25 * (agent % 8) as f32),
            y: array::from_fn(|agent| 0.6 + 1.25 * (agent / 8) as f32),
            vx: [1.0; AGENTS],
            vy: [0.0; AGENTS],
            rewards: [0.0; AGENTS],
        };
        ResetState::validate(&state, &params).unwrap();
        let mut rng = StdRng::seed_from_u64(0);
        // Drag slows the flock slightly; full alignment is then (1 - 0.1 * 0.1)^2.
        let (next, reward) = Flocking::advance(&params, &state, &[0.0; 2 * AGENTS], &mut rng);
        let expected = (1.0 - 0.01_f64).powi(2);
        assert!((reward - expected).abs() < 1.0e-5, "{reward}");
        assert!((next.polarization() - 1.0).abs() < 1.0e-9);
        state = next;
        assert!(
            state
                .rewards
                .iter()
                .all(|r| (f64::from(*r) - expected).abs() < 1.0e-5)
        );
    }

    #[test]
    fn neighbour_features_see_across_the_wrapped_edge() {
        let params = FlockingParams::default();
        let mut state = FlockingState {
            x: [5.0; AGENTS],
            y: array::from_fn(|agent| 0.15 * agent as f32),
            vx: [0.0; AGENTS],
            vy: [0.0; AGENTS],
            rewards: [0.0; AGENTS],
        };
        // Agents 0 and 1 sit on either side of the x = 0 seam.
        state.x[0] = 9.9;
        state.y[0] = 0.0;
        state.x[1] = 0.1;
        state.y[1] = 0.0;
        state.x[2..].fill(5.0);
        let mut observation = vec![0.0; AGENTS * FEATURES];
        Flocking::write_observation(&params, &state, &mut observation);
        let row = &observation[..FEATURES];
        assert_eq!(row[4], 1.0);
        assert!((row[5] - 0.1).abs() < 1.0e-5, "{}", row[5]);
        assert_eq!(row[6], 0.0);
        assert!(scene_from_observation(&observation, None).is_some());
    }
}
