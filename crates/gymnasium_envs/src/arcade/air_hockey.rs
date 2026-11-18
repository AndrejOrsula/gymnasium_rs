//! Air hockey: a driven mallet strikes a puck into the opponent's goal on a low-friction table.
//!
//! The table spans `x` in `[-1, 1]` and `y` in `[-0.5, 0.5]`; each end wall has a goal mouth of
//! half-width `goal_half_width` around `y = 0`. The agent's mallet (radius `0.05`) defends the
//! right goal (`x = 1`) and is confined to the right half, the opponent's to the left. The puck
//! (radius `0.03`) slows by `puck_friction` per second, is limited to `puck_max_speed`, keeps
//! `wall_restitution` of its normal speed off a wall and bounces off a mallet as off an
//! infinitely heavy moving disc with restitution `mallet_restitution`. Each `1/30 s` decision is
//! integrated in four substeps.
//!
//! **Actions** `Box([2])` in `[-1, 1]` (finite values outside are clipped): the mallet's target
//! velocity as a fraction of `mallet_speed`, capped to the unit disc. The mallet accelerates towards it at no more than
//! `mallet_accel`.
//!
//! A point is scored when the puck's centre crosses an end line inside the goal mouth; the side
//! that conceded then receives the puck at rest in its half (`x = +-0.5`, `y ~ U(-0.25, 0.25)`)
//! and both mallets return to `x = +-0.8`. The opening serve goes to a uniformly drawn side. A
//! puck that stays in one half for `possession_limit` seconds is a possession foul: it is served
//! to the other side without a point. The built-in opponent (left) defends its goal line while
//! the puck is away, and otherwise circles behind the puck and drives it at the agent's goal at
//! `opponent_speed` times `mallet_speed`; with probability `opponent_noise` per step it sends a
//! uniformly random command instead.
//!
//! **Observation** `Box([15])` in `[-1, 1]`: the agent's mallet `x, 2 y, vx / 5, vy / 5`, the
//! puck `x, 2 y, vx / 10, vy / 10`, the opponent's mallet (same scaling), the possession clock as
//! a fraction of `possession_limit`, and both scores over `points_to_win`.
//!
//! **Rewards** `+1` per goal scored, `-1` per goal conceded, plus `touch_reward` for each step in
//! which the agent's mallet strikes the puck (an approaching contact; a resting one does not
//! count). The match terminates when a side reaches
//! `points_to_win`; the registered limit truncates it after 3,600 steps (two minutes). The info
//! carries `score`, `opponent_score` and `touched`.

use core::cmp;
use std::fmt::Write as _;

use gymnasium_core::{
    GymnasiumError, GymnasiumResult, Info, InfoValue, Primitive, Registry, Scene,
};
use rand::rngs::StdRng;

use super::{Body, body};
use crate::task_env;
use crate::task_env::{ContinuousActions, HostTask, HostTaskConfig, HostTaskEnv};
use crate::task_params::{ResetState, task_params};

/// Registration ID of the air-hockey row.
pub const AIR_HOCKEY_ID: &str = "rs/arcade/air_hockey";

const NAME: &str = "AirHockey";
const HALF_LENGTH: f64 = 1.0;
const HALF_WIDTH: f64 = 0.5;
const PUCK_RADIUS: f64 = 0.03;
const MALLET_RADIUS: f64 = 0.05;
const DT: f64 = 1.0 / 30.0;
const SUBSTEPS: usize = 4;
const H: f64 = DT / SUBSTEPS as f64;
/// Mallets' rest position after a serve.
const HOME_X: f64 = 0.8;
/// Served puck position.
const SERVE_X: f64 = 0.5;
const SERVE_SPREAD: f64 = 0.25;
/// Observation scales of mallet and puck velocities (the domains' largest speeds).
const MALLET_SCALE: f64 = 5.0;
const PUCK_SCALE: f64 = 10.0;
/// The opponent's defensive line and steering gain.
const DEFEND_X: f64 = 0.85;
const STEER_GAIN: f64 = 12.0;

task_params! {
    /// Air-hockey table, mallet, puck, rule, reward and opponent parameters.
    AirHockeyParams {
        /// Goals a side needs to win the match.
        points_to_win: u32 = (I64, 7, (1.0, 21.0), (3.0, 7.0), Dynamic, "goals a side needs to win the match"),
        /// Half-width of each goal mouth.
        goal_half_width: f64 = (F64, 0.15, (0.05, 0.45), (0.12, 0.2), Dynamic, "half-width of each goal mouth"),
        /// Largest mallet speed.
        mallet_speed: f64 = (F64, 3.0, (0.5, 5.0), (2.5, 3.5), Dynamic, "largest mallet speed, per second"),
        /// Largest mallet acceleration.
        mallet_accel: f64 = (F64, 30.0, (1.0, 100.0), (20.0, 40.0), Dynamic, "largest mallet acceleration, per second squared"),
        /// Fraction of the puck's speed lost per second.
        puck_friction: f64 = (F64, 0.2, (0.0, 5.0), (0.1, 0.4), Dynamic, "fraction of the puck's speed lost per second"),
        /// Largest puck speed.
        puck_max_speed: f64 = (F64, 6.0, (1.0, 10.0), (5.0, 7.0), Dynamic, "largest puck speed, per second"),
        /// Fraction of the normal speed a wall returns.
        wall_restitution: f64 = (F64, 0.9, (0.0, 1.0), (0.8, 0.95), Dynamic, "fraction of the puck's normal speed a wall returns"),
        /// Restitution of a mallet strike.
        mallet_restitution: f64 = (F64, 0.8, (0.0, 1.0), (0.6, 0.9), Dynamic, "restitution of a mallet strike"),
        /// Seconds the puck may stay in one half before it is served to the other.
        possession_limit: f64 = (F64, 7.0, (1.0, 60.0), (5.0, 10.0), Dynamic, "seconds the puck may stay in one half before it is served to the other side"),
        /// The opponent's top speed as a fraction of `mallet_speed`.
        opponent_speed: f64 = (F64, 0.6, (0.0, 1.0), (0.4, 0.8), Dynamic, "the opponent's top speed as a fraction of mallet_speed"),
        /// Probability the opponent sends a uniformly random command in a step.
        opponent_noise: f64 = (F64, 0.0, (0.0, 1.0), (0.0, 0.3), Dynamic, "probability the opponent sends a uniformly random command in a step"),
        /// Reward of a step in which the agent's mallet strikes the puck.
        touch_reward: f64 = (F64, 0.0, (0.0, 0.1), (0.0, 0.02), Dynamic, "reward of a step in which the agent's mallet strikes the puck"),
    }
}

impl AirHockeyParams {
    fn possession_steps(&self) -> u32 {
        (self.possession_limit / DT).round() as u32
    }
}

/// An air-hockey match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AirHockeyState {
    /// The agent's mallet, in the right half.
    pub mallet: Body,
    /// The opponent's mallet, in the left half.
    pub opponent: Body,
    /// The puck's position and velocity.
    pub puck: Body,
    /// Steps the puck has stayed in its current half.
    pub possession: u32,
    /// Points scored by the agent.
    pub score: u32,
    /// Points scored by the opponent.
    pub opponent_score: u32,
    /// Whether the agent's mallet struck the puck in the step that produced this state; not a
    /// reset field.
    pub touched: bool,
}

/// Registered air-hockey environment.
pub type AirHockeyEnv = HostTaskEnv<AirHockey>;
/// Construction options for [`AirHockeyEnv`].
pub type AirHockeyConfig = HostTaskConfig<AirHockey>;

/// Marker type of the air-hockey row.
#[derive(Clone, Copy, Debug)]
pub struct AirHockey;

/// Whether `x` lies in the agent's half.
fn agent_half(x: f64) -> bool {
    x > 0.0
}

/// Serve the puck at rest to the side `side` (`1` the agent, `-1` the opponent) and send both
/// mallets home (one draw).
fn serve(state: &mut AirHockeyState, side: f64, rng: &mut StdRng) {
    state.puck = Body::at(
        side * SERVE_X,
        body::uniform_in(rng, -SERVE_SPREAD, SERVE_SPREAD),
    );
    state.mallet = Body::at(HOME_X, 0.0);
    state.opponent = Body::at(-HOME_X, 0.0);
    state.possession = 0;
}

/// Accelerate a mallet towards `target` velocity and move it inside its half (`dir` `1` right).
fn drive(mallet: &mut Body, target: (f64, f64), accel: f64, dir: f64) {
    let (mut dvx, mut dvy) = (target.0 - mallet.vx, target.1 - mallet.vy);
    let change = (dvx * dvx + dvy * dvy).sqrt();
    let limit = accel * H;
    if change > limit {
        dvx = dvx / change * limit;
        dvy = dvy / change * limit;
    }
    mallet.vx += dvx;
    mallet.vy += dvy;
    mallet.x += mallet.vx * H;
    mallet.y += mallet.vy * H;
    let (near, far) = (MALLET_RADIUS, HALF_LENGTH - MALLET_RADIUS);
    let along = mallet.x * dir;
    if along < near || along > far {
        mallet.x = dir * along.clamp(near, far);
        mallet.vx = 0.0;
    }
    let side = HALF_WIDTH - MALLET_RADIUS;
    if mallet.y.abs() > side {
        mallet.y = mallet.y.clamp(-side, side);
        mallet.vy = 0.0;
    }
}

/// A command's target velocity: the command (each component in `[-1, 1]`) capped to the unit
/// disc, times `speed`.
fn target_velocity(command: (f64, f64), speed: f64) -> (f64, f64) {
    let norm = (command.0 * command.0 + command.1 * command.1).sqrt();
    let scale = if norm > 1.0 { speed / norm } else { speed };
    (command.0 * scale, command.1 * scale)
}

fn limit_speed(body: &mut Body, limit: f64) {
    let speed = body.speed();
    if speed > limit {
        body.vx = body.vx / speed * limit;
        body.vy = body.vy / speed * limit;
    }
}

/// Resolve the puck against a mallet over one substep, from the substep's start positions
/// (`puck_from`, `mallet_from`) to the current ones; whether the mallet struck the puck (an
/// approaching contact).
///
/// The contact is swept: the normal is taken where the relative motion first reaches the contact
/// distance, so a fast closing pair cannot pass through each other within a substep and push the
/// puck out of the mallet's far side. A pair already overlapping at the start (a puck pressed
/// against a rail) keeps its starting normal.
fn strike(
    puck: &mut Body,
    puck_from: (f64, f64),
    mallet: Body,
    mallet_from: (f64, f64),
    params: &AirHockeyParams,
    dir: f64,
) -> bool {
    let restitution = params.mallet_restitution;
    let reach = PUCK_RADIUS + MALLET_RADIUS;
    let (sx, sy) = (puck_from.0 - mallet_from.0, puck_from.1 - mallet_from.1);
    let (ex, ey) = (puck.x - mallet.x, puck.y - mallet.y);
    let (mx, my) = (ex - sx, ey - sy);
    let start2 = sx * sx + sy * sy;
    let (cx, cy) = if start2 < reach * reach {
        // Touching (or, by rounding, just inside) at the start: a pair that has separated by
        // the end is free; one still overlapping keeps the starting normal.
        if ex * ex + ey * ey >= reach * reach {
            return false;
        }
        (sx, sy)
    } else {
        // The first root of |s + t m| = reach in [0, 1], if any.
        let a = mx * mx + my * my;
        let b = sx * mx + sy * my;
        let c = start2 - reach * reach;
        let disc = b * b - a * c;
        if a <= 0.0 || disc < 0.0 {
            return false;
        }
        let t = (-b - disc.sqrt()) / a;
        if !(0.0..=1.0).contains(&t) {
            return false;
        }
        (sx + t * mx, sy + t * my)
    };
    let distance = (cx * cx + cy * cy).sqrt();
    let (nx, ny) = if distance > 0.0 {
        (cx / distance, cy / distance)
    } else {
        (-dir, 0.0)
    };
    puck.x = mallet.x + nx * reach;
    puck.y = mallet.y + ny * reach;
    let normal = (puck.vx - mallet.vx) * nx + (puck.vy - mallet.vy) * ny;
    if normal < 0.0 {
        puck.vx -= (1.0 + restitution) * normal * nx;
        puck.vy -= (1.0 + restitution) * normal * ny;
    }
    hold_on_table(puck, params);
    normal < 0.0
}

/// Keep a puck a mallet just pushed against a rail or end wall on the table: put it on the wall and
/// bounce any outward velocity. Without this the next wall reflection would mirror it back into
/// the mallet. The goal mouths stay open.
fn hold_on_table(puck: &mut Body, params: &AirHockeyParams) {
    let side = HALF_WIDTH - PUCK_RADIUS;
    let e = params.wall_restitution;
    if puck.y.abs() > side {
        puck.y = puck.y.clamp(-side, side);
        if puck.vy * puck.y > 0.0 {
            puck.vy = -puck.vy * e;
        }
    }
    let end = HALF_LENGTH - PUCK_RADIUS;
    if puck.y.abs() >= params.goal_half_width && puck.x.abs() > end {
        puck.x = puck.x.clamp(-end, end);
        if puck.vx * puck.x > 0.0 {
            puck.vx = -puck.vx * e;
        }
    }
}

/// The puck's `y` where its substep path from `from` crosses the line `x = line`.
fn crossing(from: (f64, f64), puck: &Body, line: f64) -> f64 {
    let dx = puck.x - from.0;
    if dx == 0.0 {
        return puck.y;
    }
    from.1 + (puck.y - from.1) * (line - from.0) / dx
}

/// Bounce the puck off the side walls and the end walls outside the goal mouths: `1` when it
/// crossed the agent's goal line (`x = 1`) inside the mouth, `-1` the opponent's, else `0`.
/// Crossings are judged where the substep's path (from `from`) meets each line, not at its end.
fn walls(puck: &mut Body, from: (f64, f64), params: &AirHockeyParams) -> i32 {
    let side = HALF_WIDTH - PUCK_RADIUS;
    let e = params.wall_restitution;
    let mouth = params.goal_half_width;
    let end = HALF_LENGTH - PUCK_RADIUS;
    for sign in [1.0, -1.0] {
        let (x0, x1) = (from.0 * sign, puck.x * sign);
        if x0 < HALF_LENGTH && x1 >= HALF_LENGTH {
            let entered = x0 > end || crossing(from, puck, sign * end).abs() < mouth;
            if entered && crossing(from, puck, sign * HALF_LENGTH).abs() < mouth {
                return if sign > 0.0 { 1 } else { -1 };
            }
        }
    }
    if puck.y > side {
        puck.y = 2.0 * side - puck.y;
        puck.vy = -puck.vy * e;
    } else if puck.y < -side {
        puck.y = -2.0 * side - puck.y;
        puck.vy = -puck.vy * e;
    }
    // Past the end wall's plane: inside the mouth channel only when the path entered it through
    // the mouth (or started in it) and is still between the posts.
    let past = puck.x.abs() > end;
    if past {
        let sign = puck.x.signum();
        let started_inside = from.0 * sign > end && from.1.abs() < mouth;
        let entered = started_inside || crossing(from, puck, sign * end).abs() < mouth;
        if entered && puck.y.abs() < mouth {
            return 0;
        }
    } else {
        return 0;
    }
    if puck.x > end {
        puck.x = 2.0 * end - puck.x;
        puck.vx = -puck.vx * e;
    } else if puck.x < -end {
        puck.x = -2.0 * end - puck.x;
        puck.vx = -puck.vx * e;
    }
    0
}

/// The scripted mallet's command from its own side's view (defending `x = 1`, attacking
/// `x = -1`, where `defender` guards), each component in `[-1, 1]`. Shots aim at the half of the
/// goal mouth away from the defending mallet.
fn scripted_command(own: Body, puck: Body, defender: Body, goal_half_width: f64) -> (f64, f64) {
    let reach = PUCK_RADIUS + MALLET_RADIUS;
    let target = if puck.x <= 0.0 {
        (
            DEFEND_X,
            (puck.y * 0.6).clamp(-goal_half_width, goal_half_width),
        )
    } else if puck.vx > 1.0 && puck.x > own.x - reach {
        // A shot is coming past: block the line to the goal.
        (
            DEFEND_X.max(puck.x + reach),
            puck.y.clamp(-goal_half_width, goal_half_width),
        )
    } else if own.x < puck.x + 0.5 * reach {
        // The puck is between the mallet and its goal: go round it.
        let around = if own.y >= puck.y { 1.0 } else { -1.0 };
        (puck.x + 2.0 * reach, puck.y + around * 1.5 * reach)
    } else {
        // Behind the puck: line up with the opponent's goal and drive through.
        let aim = if defender.y > 0.0 { -0.6 } else { 0.6 } * goal_half_width;
        let (ax, ay) = (puck.x + HALF_LENGTH, puck.y - aim);
        let norm = (ax * ax + ay * ay).sqrt().max(1.0e-9);
        let (dx, dy) = (ax / norm, ay / norm);
        let (rx, ry) = (own.x - puck.x, own.y - puck.y);
        let along = rx * dx + ry * dy;
        let across = (rx * dy - ry * dx).abs();
        if along > 0.0 && across < 0.5 * reach {
            (puck.x - 0.3 * dx, puck.y - 0.3 * dy)
        } else {
            (puck.x + 1.2 * reach * dx, puck.y + 1.2 * reach * dy)
        }
    };
    (
        ((target.0 - own.x) * STEER_GAIN).clamp(-1.0, 1.0),
        ((target.1 - own.y) * STEER_GAIN).clamp(-1.0, 1.0),
    )
}

fn mirrored(body: Body) -> Body {
    Body {
        x: -body.x,
        y: body.y,
        vx: -body.vx,
        vy: body.vy,
    }
}

impl AirHockeyState {
    fn check(&self, params: &AirHockeyParams) -> Result<(), String> {
        for (name, body, dir) in [
            ("mallet", self.mallet, 1.0),
            ("opponent", self.opponent, -1.0),
        ] {
            if !body.finite() {
                return Err(format!("{name} values must be finite"));
            }
            let along = body.x * dir;
            if !(MALLET_RADIUS..=HALF_LENGTH - MALLET_RADIUS).contains(&along)
                || body.y.abs() > HALF_WIDTH - MALLET_RADIUS
            {
                return Err(format!(
                    "{name} must lie inside its half, {MALLET_RADIUS} from every edge"
                ));
            }
            if body.speed() > params.mallet_speed + 1.0e-9 {
                return Err(format!("{name} speed must be at most mallet_speed"));
            }
        }
        let puck = self.puck;
        if !puck.finite() {
            return Err("puck values must be finite".into());
        }
        if puck.x.abs() >= HALF_LENGTH || puck.y.abs() > HALF_WIDTH - PUCK_RADIUS {
            return Err(format!(
                "puck must lie on the table, |x| < {HALF_LENGTH}, |y| <= {}",
                HALF_WIDTH - PUCK_RADIUS
            ));
        }
        if puck.speed() > params.puck_max_speed + 1.0e-9 {
            return Err("puck speed must be at most puck_max_speed".into());
        }
        if self.possession >= params.possession_steps() {
            return Err(format!(
                "possession must be below {} steps",
                params.possession_steps()
            ));
        }
        if self.score >= params.points_to_win && self.opponent_score >= params.points_to_win
            || self.score > params.points_to_win
            || self.opponent_score > params.points_to_win
        {
            return Err(format!(
                "scores must be at most points_to_win ({}), and not both",
                params.points_to_win
            ));
        }
        Ok(())
    }
}

impl ResetState for AirHockeyState {
    type Params = AirHockeyParams;
    const ENV_NAME: &'static str = NAME;
    const FIELD_NAMES: &'static [&'static str] = &[
        "mallet_x",
        "mallet_y",
        "mallet_vx",
        "mallet_vy",
        "opponent_x",
        "opponent_y",
        "opponent_vx",
        "opponent_vy",
        "puck_x",
        "puck_y",
        "puck_vx",
        "puck_vy",
        "possession",
        "score",
        "opponent_score",
    ];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [
            mx,
            my,
            mvx,
            mvy,
            ox,
            oy,
            ovx,
            ovy,
            px,
            py,
            pvx,
            pvy,
            possession,
            score,
            other,
        ] = *values
        else {
            return None;
        };
        Some(Self {
            mallet: Body {
                x: mx,
                y: my,
                vx: mvx,
                vy: mvy,
            },
            opponent: Body {
                x: ox,
                y: oy,
                vx: ovx,
                vy: ovy,
            },
            puck: Body {
                x: px,
                y: py,
                vx: pvx,
                vy: pvy,
            },
            possession: body::count(possession),
            score: body::count(score),
            opponent_score: body::count(other),
            touched: false,
        })
    }

    fn validate(&self, params: &AirHockeyParams) -> GymnasiumResult<()> {
        self.check(params).map_err(|reason| {
            GymnasiumError::InvalidConfigError(format!("{NAME} initial_state: {reason}"))
        })
    }
}

const SCENE_ASPECT: f32 = 2.0;

fn to_frame(x: f64, y: f64) -> (f32, f32) {
    (x as f32, (y / HALF_WIDTH) as f32)
}

/// Score pips along the top edge of a half (`dir` `1` right).
fn pips(primitives: &mut Vec<Primitive>, score: u32, dir: f32, color: [u8; 4]) {
    for index in 0..score.min(21) {
        primitives.push(Primitive::Circle {
            x: dir * (0.08 + 0.06 * index as f32),
            y: 0.9,
            radius: 0.018,
            color,
        });
    }
}

impl HostTask for AirHockey {
    type Params = AirHockeyParams;
    type State = AirHockeyState;
    type Actions = ContinuousActions<2>;

    const ID: &'static str = AIR_HOCKEY_ID;
    const NAME: &'static str = NAME;
    const OBSERVATION_SHAPE: &'static [usize] = &[15];
    const OBSERVATION_LEN: usize = 15;
    const OBSERVATION_BOUNDS: (f32, f32) = (-1.0, 1.0);
    const MAX_EPISODE_STEPS: u64 = 3_600;
    // Release-build cloud-host serial host-batch timing (128 lanes, one thread, mixed actions,
    // 3000 steps, best of 3), 2026-11-04; not a reference-host record. Sizes splits only.
    const LANE_STEP_NS: u64 = 190;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-1.0), Some(1.0));
    const FRAME_RATE: u32 = 30;
    const RENDER_SIZE: (usize, usize) = (800, 400);

    fn sample(_params: &AirHockeyParams, rng: &mut StdRng) -> AirHockeyState {
        let side = if body::uniform(rng) < 0.5 { 1.0 } else { -1.0 };
        let mut state = AirHockeyState {
            mallet: Body::at(HOME_X, 0.0),
            opponent: Body::at(-HOME_X, 0.0),
            puck: Body::at(0.0, 0.0),
            possession: 0,
            score: 0,
            opponent_score: 0,
            touched: false,
        };
        serve(&mut state, side, rng);
        state
    }

    fn advance(
        params: &AirHockeyParams,
        state: &AirHockeyState,
        action: &[f32],
        rng: &mut StdRng,
    ) -> (AirHockeyState, f64) {
        let command =
            |index: usize| f64::from(action.get(index).copied().unwrap_or(0.0)).clamp(-1.0, 1.0);
        let agent_target = target_velocity((command(0), command(1)), params.mallet_speed);
        let (noise, cx, cy) = (body::uniform(rng), body::uniform(rng), body::uniform(rng));
        let opponent_command = if noise < params.opponent_noise {
            (2.0 * cx - 1.0, 2.0 * cy - 1.0)
        } else {
            let (x, y) = scripted_command(
                mirrored(state.opponent),
                mirrored(state.puck),
                mirrored(state.mallet),
                params.goal_half_width,
            );
            (-x, y)
        };
        let opponent_target = target_velocity(
            opponent_command,
            params.opponent_speed * params.mallet_speed,
        );
        let mut next = *state;
        next.touched = false;
        let mut goal = 0;
        for _ in 0..SUBSTEPS {
            let mallet_from = (next.mallet.x, next.mallet.y);
            let opponent_from = (next.opponent.x, next.opponent.y);
            drive(&mut next.mallet, agent_target, params.mallet_accel, 1.0);
            drive(
                &mut next.opponent,
                opponent_target,
                params.mallet_accel,
                -1.0,
            );
            let puck = &mut next.puck;
            let from = (puck.x, puck.y);
            let keep = (1.0 - params.puck_friction * H).max(0.0);
            puck.vx *= keep;
            puck.vy *= keep;
            limit_speed(puck, params.puck_max_speed);
            puck.x += puck.vx * H;
            puck.y += puck.vy * H;
            next.touched |= strike(puck, from, next.mallet, mallet_from, params, 1.0);
            strike(puck, from, next.opponent, opponent_from, params, -1.0);
            limit_speed(puck, params.puck_max_speed);
            goal = walls(puck, from, params);
            if goal != 0 {
                break;
            }
        }
        let mut reward = if next.touched {
            params.touch_reward
        } else {
            0.0
        };
        match goal.cmp(&0) {
            cmp::Ordering::Equal => {
                if agent_half(next.puck.x) == agent_half(state.puck.x) {
                    next.possession += 1;
                } else {
                    next.possession = 0;
                }
                if next.possession >= params.possession_steps() {
                    let side = if agent_half(next.puck.x) { -1.0 } else { 1.0 };
                    serve(&mut next, side, rng);
                }
            }
            cmp::Ordering::Greater => {
                next.opponent_score += 1;
                reward -= 1.0;
                serve(&mut next, 1.0, rng);
            }
            cmp::Ordering::Less => {
                next.score += 1;
                reward += 1.0;
                serve(&mut next, -1.0, rng);
            }
        }
        (next, reward)
    }

    fn terminated(params: &AirHockeyParams, state: &AirHockeyState) -> bool {
        state.score >= params.points_to_win || state.opponent_score >= params.points_to_win
    }

    fn write_observation(params: &AirHockeyParams, state: &AirHockeyState, out: &mut [f32]) {
        let mut values = Vec::with_capacity(15);
        for (body, scale) in [
            (state.mallet, MALLET_SCALE),
            (state.puck, PUCK_SCALE),
            (state.opponent, MALLET_SCALE),
        ] {
            values.extend([
                body.x / HALF_LENGTH,
                body.y / HALF_WIDTH,
                body.vx / scale,
                body.vy / scale,
            ]);
        }
        let points = f64::from(params.points_to_win);
        values.extend([
            f64::from(state.possession) / f64::from(params.possession_steps().max(1)),
            f64::from(state.score) / points,
            f64::from(state.opponent_score) / points,
        ]);
        for (slot, value) in out.iter_mut().zip(values) {
            *slot = value.clamp(-1.0, 1.0) as f32;
        }
    }

    fn info(_params: &AirHockeyParams, state: &AirHockeyState, info: &mut Info) {
        info.insert("score", InfoValue::I64(i64::from(state.score)));
        info.insert(
            "opponent_score",
            InfoValue::I64(i64::from(state.opponent_score)),
        );
        info.insert("touched", InfoValue::Bool(state.touched));
    }

    fn text(params: &AirHockeyParams, state: &AirHockeyState) -> String {
        let mut text = format!(
            "{NAME}  score {} (agent) : {} (opponent), first to {}\n",
            state.score, state.opponent_score, params.points_to_win
        );
        for (name, body) in [
            ("puck", state.puck),
            ("mallet", state.mallet),
            ("opponent", state.opponent),
        ] {
            let _ = writeln!(
                text,
                "{name:>8} at ({:6.3}, {:6.3}) moving ({:6.2}, {:6.2})",
                body.x, body.y, body.vx, body.vy
            );
        }
        let _ = writeln!(
            text,
            "possession {:.1} s of {:.1} s",
            f64::from(state.possession) * DT,
            params.possession_limit
        );
        text
    }

    fn scene_from_observation(params: &AirHockeyParams, observation: &[f32]) -> Option<Scene> {
        let position = |index: usize| {
            to_frame(
                f64::from(observation[index]) * HALF_LENGTH,
                f64::from(observation[index + 1]) * HALF_WIDTH,
            )
        };
        let points = f64::from(params.points_to_win);
        let score = |index: usize| (f64::from(observation[index]) * points).round() as u32;
        let (_, mouth) = to_frame(0.0, params.goal_half_width);
        let line = [210, 220, 236, 255];
        let mut primitives = vec![
            Primitive::Rect {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: 2.0,
                color: [236, 242, 248, 255],
            },
            Primitive::Line {
                x1: 0.0,
                y1: -1.0,
                x2: 0.0,
                y2: 1.0,
                width: 0.006,
                color: line,
            },
            Primitive::Circle {
                x: 0.0,
                y: 0.0,
                radius: 0.15,
                color: [214, 226, 240, 255],
            },
            Primitive::Circle {
                x: 0.0,
                y: 0.0,
                radius: 0.14,
                color: [236, 242, 248, 255],
            },
        ];
        for dir in [-1.0_f32, 1.0] {
            primitives.push(Primitive::Rect {
                x: dir * 0.99,
                y: 0.0,
                width: 0.02,
                height: 2.0 * mouth,
                color: [40, 48, 64, 255],
            });
        }
        pips(&mut primitives, score(13), 1.0, [64, 160, 150, 255]);
        pips(&mut primitives, score(14), -1.0, [214, 96, 72, 255]);
        let radius = |r: f64| (r / HALF_LENGTH) as f32;
        let (opponent, mallet, puck) = (position(8), position(0), position(4));
        for ((x, y), r, color) in [
            (opponent, MALLET_RADIUS, [214, 96, 72, 255]),
            (mallet, MALLET_RADIUS, [64, 160, 150, 255]),
            (puck, PUCK_RADIUS, [30, 34, 44, 255]),
        ] {
            primitives.push(Primitive::Circle {
                x,
                y,
                radius: radius(r),
                color,
            });
        }
        Some(Scene {
            primitives,
            aspect_ratio: SCENE_ASPECT,
        })
    }
}

/// Draw the scene of an air-hockey observation, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    AirHockeyEnv::scene_from_observation(observation, params)
}

/// Register [`AirHockeyEnv`] under [`AIR_HOCKEY_ID`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    task_env::register_task::<AirHockey>(registry)
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    #[test]
    fn a_wall_bounce_keeps_the_restitution_share_of_the_normal_speed() {
        let params = AirHockeyParams::default();
        let mut puck = Body {
            x: 0.3,
            y: HALF_WIDTH - PUCK_RADIUS + 0.01,
            vx: 1.0,
            vy: 2.0,
        };
        assert_eq!(
            walls(&mut puck, (0.29, HALF_WIDTH - PUCK_RADIUS - 0.01), &params),
            0
        );
        assert!((puck.vy + 2.0 * params.wall_restitution).abs() < 1e-12);
        assert_eq!(puck.vx, 1.0);
        assert!((puck.y - (HALF_WIDTH - PUCK_RADIUS - 0.01)).abs() < 1e-12);
    }

    #[test]
    fn a_strike_from_rest_sends_the_puck_along_the_centre_line() {
        let mut puck = Body::at(0.0, 0.0);
        let mallet = Body {
            x: 0.07,
            y: 0.0,
            vx: -2.0,
            vy: 0.0,
        };
        let params = AirHockeyParams {
            mallet_restitution: 0.8,
            ..AirHockeyParams::default()
        };
        assert!(strike(
            &mut puck,
            (0.0, 0.0),
            mallet,
            (0.07 + 2.0 * H, 0.0),
            &params,
            1.0
        ));
        assert!((puck.vx + 3.6).abs() < 1e-12, "{puck:?}");
        assert_eq!(puck.vy, 0.0);
    }

    /// A puck and mallet closing faster than the contact distance per substep still collide:
    /// the puck bounces back off the mallet's near side instead of passing through.
    #[test]
    fn a_fast_closing_puck_cannot_pass_through_a_mallet() {
        let params = AirHockeyParams::default();
        let (puck_from, mallet_from) = ((0.5, 0.0), (0.6, 0.0));
        let mut puck = Body {
            x: 0.5 + 10.0 * H,
            y: 0.0,
            vx: 10.0,
            vy: 0.0,
        };
        let mallet = Body {
            x: 0.6 - 5.0 * H,
            y: 0.0,
            vx: -5.0,
            vy: 0.0,
        };
        // Both centres passed each other within the substep.
        assert!(puck.x > mallet.x);
        assert!(strike(
            &mut puck,
            puck_from,
            mallet,
            mallet_from,
            &params,
            1.0
        ));
        assert!(puck.x < mallet.x, "{puck:?}");
        assert!(puck.vx < 0.0, "{puck:?}");
    }

    /// A puck pressed against a rail by a mallet stays on the table, on the mallet's far side.
    #[test]
    fn a_puck_pinned_against_a_rail_stays_on_the_table() {
        let params = AirHockeyParams::default();
        let side = HALF_WIDTH - PUCK_RADIUS;
        let mut puck = Body::at(0.0, 0.46);
        let mallet = Body {
            x: 0.0,
            y: 0.42,
            vx: 0.0,
            vy: 2.4,
        };
        assert!(strike(
            &mut puck,
            (0.0, 0.46),
            mallet,
            (0.0, 0.42 - 2.4 * H),
            &params,
            1.0
        ));
        assert_eq!(puck.y, side);
        assert!(puck.vy <= 0.0);
        assert_eq!(walls(&mut puck, (0.0, 0.46), &params), 0);
        assert_eq!(puck.y, side);
    }

    /// Goals are judged where the path crosses the line: a puck entering the mouth counts even if
    /// its substep ends beside a post, and one passing beside a post never sneaks into the mouth.
    #[test]
    fn goal_crossings_are_judged_along_the_path() {
        let params = AirHockeyParams::default();
        let mouth = params.goal_half_width;
        let mut through = Body {
            x: 1.02,
            y: mouth + 0.01,
            vx: 3.0,
            vy: 1.0,
        };
        assert_eq!(walls(&mut through, (0.99, 0.0), &params), 1);
        let mut beside = Body {
            x: 0.98,
            y: mouth - 0.01,
            vx: 2.0,
            vy: -6.0,
        };
        assert_eq!(walls(&mut beside, (0.96, mouth + 0.05), &params), 0);
        assert!(beside.x < HALF_LENGTH - PUCK_RADIUS);
        assert!(beside.vx < 0.0);
        let mut left = Body {
            x: -1.01,
            y: 0.0,
            vx: -3.0,
            vy: 0.0,
        };
        assert_eq!(walls(&mut left, (-0.98, 0.0), &params), -1);
    }

    #[test]
    fn the_scripted_opponent_beats_an_idle_agent() {
        let params = AirHockeyParams::default();
        let mut wins = 0;
        for seed in 0..6 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut state = AirHockey::sample(&params, &mut rng);
            for _ in 0..3_600 {
                if AirHockey::terminated(&params, &state) {
                    break;
                }
                state = AirHockey::advance(&params, &state, &[0.0, 0.0], &mut rng).0;
            }
            wins += u32::from(state.opponent_score > state.score);
        }
        assert_eq!(wins, 6);
    }
}
