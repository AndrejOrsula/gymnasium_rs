//! Paddle ball: the two-paddle table-tennis video game.
//!
//! The court spans `x` in `[-1, 1]` and `y` in `[-0.75, 0.75]`. The agent's paddle (half-height
//! `paddle_half_height`, `0.03` thick) stands at `x = 0.92`, the opponent's at `x = -0.92`. The
//! ball (radius `0.02`) bounces off the top and bottom walls without loss; a paddle returns it
//! at an angle set by where it struck (up to 60 degrees from the paddle's normal at the paddle's
//! tip) and `speed_up` times faster, up to `max_ball_speed`. Its motion is solved exactly between
//! events (wall, paddle face and goal-line crossings), so no speed tunnels through a paddle.
//!
//! **Actions** `Discrete(3)`: `0` hold, `1` move up, `2` move down, at `paddle_speed`.
//!
//! A point is scored when the ball crosses an end line (`x = +-1`) behind a paddle. Each point is
//! served from the centre line at `y ~ U(-0.3, 0.3)` towards the side that conceded the last one
//! (a uniformly drawn side for the first) at `serve_speed`, with a slope `U(-0.5, 0.5)`, after
//! holding the ball still for 15 steps. The built-in opponent (left) moves at `opponent_speed`
//! towards where the ball will reach its paddle (folding the walls' reflections) once the ball
//! is in its half and coming, offset by an aim it redraws each time the agent returns the ball,
//! and drifts after the ball otherwise; with probability `opponent_noise` per step it makes a uniformly random move instead.
//!
//! **Observation** `Box([11])` in `[-1, 1]`: the ball's `x, y / 0.75, vx / 4, vy / 4`, the
//! agent's paddle `y / 0.75, vy / 3`, the opponent's paddle (same scaling), the serve hold as a
//! fraction of 15 steps, and both scores over `points_to_win`.
//!
//! **Rewards** `+1` per point won, `-1` per point lost, plus `hit_reward` for each return by the
//! agent's paddle. The match terminates when a side reaches `points_to_win`; the registered limit
//! truncates it after 10,000 steps. The info carries `score`, `opponent_score` and `hit`.

use gymnasium_core::{
    GymnasiumError, GymnasiumResult, Info, InfoValue, Primitive, Registry, Scene,
};
use rand::rngs::StdRng;

use super::{Body, body};
use crate::task_env;
use crate::task_env::{DiscreteActions, HostTask, HostTaskConfig, HostTaskEnv};
use crate::task_params::{ResetState, task_params};

/// Registration ID of the paddle-ball row.
pub const PADDLE_BALL_ID: &str = "rs/arcade/paddle_ball";

const NAME: &str = "PaddleBall";
const HALF_LENGTH: f64 = 1.0;
const HALF_HEIGHT: f64 = 0.75;
const PADDLE_X: f64 = 0.92;
const PADDLE_HALF_THICKNESS: f64 = 0.015;
const BALL_RADIUS: f64 = 0.02;
const DT: f64 = 1.0 / 30.0;
const SERVE_DELAY: u32 = 15;
const SERVE_SPREAD: f64 = 0.3;
const SERVE_SLOPE: f64 = 0.5;
/// Slope of a return off a paddle's tip, `tan(60 degrees)`.
const MAX_RETURN_SLOPE: f64 = 1.732_050_807_568_877_2;
/// Ball centre's `x` at contact with the agent's paddle face (the opponent's is its negative).
const FACE: f64 = PADDLE_X - PADDLE_HALF_THICKNESS - BALL_RADIUS;
/// Ball centre's `|y|` at contact with a wall.
const WALL: f64 = HALF_HEIGHT - BALL_RADIUS;
/// Observation scales of ball and paddle velocities (the domains' largest speeds).
const BALL_SCALE: f64 = 4.0;
const PADDLE_SCALE: f64 = 3.0;
/// Events one step resolves at most (a return, a few wall bounces and a goal).
const MAX_EVENTS: usize = 16;

const HOLD: usize = 0;
const UP: usize = 1;
const DOWN: usize = 2;

task_params! {
    /// Paddle-ball court, ball, reward and opponent parameters.
    PaddleBallParams {
        /// Points a side needs to win the match.
        points_to_win: u32 = (I64, 11, (1.0, 21.0), (5.0, 11.0), Dynamic, "points a side needs to win the match"),
        /// Half-height of each paddle.
        paddle_half_height: f64 = (F64, 0.12, (0.04, 0.3), (0.1, 0.15), Dynamic, "half-height of each paddle"),
        /// Speed of the agent's paddle.
        paddle_speed: f64 = (F64, 1.5, (0.5, 3.0), (1.2, 1.8), Dynamic, "speed of the agent's paddle, per second"),
        /// Speed of a served ball.
        serve_speed: f64 = (F64, 1.0, (0.3, 2.0), (0.8, 1.2), Dynamic, "speed of a served ball, per second"),
        /// Factor a return multiplies the ball's speed by.
        speed_up: f64 = (F64, 1.1, (1.0, 1.2), (1.05, 1.15), Dynamic, "factor each return multiplies the ball's speed by"),
        /// Largest ball speed.
        max_ball_speed: f64 = (F64, 3.0, (0.5, 4.0), (2.5, 3.5), Dynamic, "largest ball speed, per second"),
        /// Speed of the opponent's paddle.
        opponent_speed: f64 = (F64, 0.7, (0.0, 3.0), (0.5, 0.9), Dynamic, "speed of the opponent's paddle, per second"),
        /// Probability the opponent makes a uniformly random move in a step.
        opponent_noise: f64 = (F64, 0.0, (0.0, 1.0), (0.0, 0.3), Dynamic, "probability the opponent makes a uniformly random move in a step"),
        /// Reward of each return by the agent's paddle.
        hit_reward: f64 = (F64, 0.0, (0.0, 0.1), (0.0, 0.02), Dynamic, "reward of each return by the agent's paddle"),
    }
}

/// A paddle-ball match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PaddleBallState {
    /// The ball's position and velocity.
    pub ball: Body,
    /// The agent's paddle centre and velocity.
    pub paddle: f64,
    /// The agent paddle's vertical velocity.
    pub paddle_velocity: f64,
    /// The opponent's paddle centre and velocity.
    pub opponent: f64,
    /// The opponent paddle's vertical velocity.
    pub opponent_velocity: f64,
    /// Steps the ball is still held for the serve.
    pub serve_delay: u32,
    /// Points scored by the agent.
    pub score: u32,
    /// Points scored by the opponent.
    pub opponent_score: u32,
    /// The opponent's aim, as a fraction of its paddle's half-height, in `[-1, 1]`.
    pub opponent_aim: f64,
    /// Whether the agent's paddle returned the ball in the step that produced this state; not a
    /// reset field.
    pub hit: bool,
}

/// Registered paddle-ball environment.
pub type PaddleBallEnv = HostTaskEnv<PaddleBall>;
/// Construction options for [`PaddleBallEnv`].
pub type PaddleBallConfig = HostTaskConfig<PaddleBall>;

/// Marker type of the paddle-ball row.
#[derive(Clone, Copy, Debug)]
pub struct PaddleBall;

/// Hold a fresh ball on the centre line, aimed at `side` (`1` the agent): two draws.
fn serve(state: &mut PaddleBallState, params: &PaddleBallParams, side: f64, rng: &mut StdRng) {
    let y = body::uniform_in(rng, -SERVE_SPREAD, SERVE_SPREAD);
    let slope = body::uniform_in(rng, -SERVE_SLOPE, SERVE_SLOPE);
    let speed = params.serve_speed.min(params.max_ball_speed);
    let norm = (1.0 + slope * slope).sqrt();
    state.ball = Body {
        x: 0.0,
        y,
        vx: side * speed / norm,
        vy: slope * speed / norm,
    };
    state.serve_delay = SERVE_DELAY;
}

/// Move a paddle by `velocity` for one step inside the court; the realized velocity.
fn slide(position: &mut f64, velocity: f64, half: f64) -> f64 {
    let start = *position;
    let limit = HALF_HEIGHT - half;
    *position = (start + velocity * DT).clamp(-limit, limit);
    (*position - start) / DT
}

/// Where a ball at `ball` moving left reaches `x = -FACE`, folding wall reflections.
fn intercept(ball: Body) -> f64 {
    if ball.vx >= 0.0 {
        return ball.y;
    }
    let time = (ball.x + FACE) / -ball.vx;
    let raw = ball.y + ball.vy * time + WALL;
    // A pinned, all but still ball never arrives: hold the paddle on its line.
    if !raw.is_finite() {
        return ball.y;
    }
    let period = 4.0 * WALL;
    let folded = raw.rem_euclid(period);
    let folded = if folded > 2.0 * WALL {
        period - folded
    } else {
        folded
    };
    folded - WALL
}

/// The ball's flight for one step against the paddles at `paddles` (agent, opponent): the goal
/// result (`1` the ball crossed the agent's end line, `-1` the opponent's, else `0`) and which
/// paddles returned it.
fn fly(ball: &mut Body, paddles: (f64, f64), params: &PaddleBallParams) -> (i32, bool, bool) {
    let mut remaining = DT;
    let (mut agent_hit, mut opponent_hit) = (false, false);
    let reach = params.paddle_half_height + BALL_RADIUS;
    for _ in 0..MAX_EVENTS {
        let wall = if ball.vy > 0.0 {
            (WALL - ball.y) / ball.vy
        } else if ball.vy < 0.0 {
            (-WALL - ball.y) / ball.vy
        } else {
            f64::INFINITY
        };
        let (face, goal) = if ball.vx > 0.0 {
            (
                if ball.x < FACE {
                    (FACE - ball.x) / ball.vx
                } else {
                    f64::INFINITY
                },
                (HALF_LENGTH - ball.x) / ball.vx,
            )
        } else if ball.vx < 0.0 {
            (
                if ball.x > -FACE {
                    (-FACE - ball.x) / ball.vx
                } else {
                    f64::INFINITY
                },
                (-HALF_LENGTH - ball.x) / ball.vx,
            )
        } else {
            (f64::INFINITY, f64::INFINITY)
        };
        let time = wall.min(face).min(goal);
        if time > remaining {
            ball.x += ball.vx * remaining;
            ball.y += ball.vy * remaining;
            break;
        }
        ball.x += ball.vx * time;
        ball.y += ball.vy * time;
        remaining -= time;
        if time == goal {
            ball.x = HALF_LENGTH * ball.vx.signum();
            return (if ball.vx > 0.0 { 1 } else { -1 }, agent_hit, opponent_hit);
        }
        if time == wall {
            ball.y = WALL * ball.vy.signum();
            ball.vy = -ball.vy;
            continue;
        }
        let dir = ball.vx.signum();
        ball.x = FACE * dir;
        let paddle = if dir > 0.0 { paddles.0 } else { paddles.1 };
        let offset = ball.y - paddle;
        if offset.abs() <= reach {
            let speed = (ball.speed() * params.speed_up).min(params.max_ball_speed);
            let slope = (offset / reach).clamp(-1.0, 1.0) * MAX_RETURN_SLOPE;
            let norm = (1.0 + slope * slope).sqrt();
            ball.vx = -dir * speed / norm;
            ball.vy = slope * speed / norm;
            if dir > 0.0 {
                agent_hit = true;
            } else {
                opponent_hit = true;
            }
        }
    }
    (0, agent_hit, opponent_hit)
}

/// The scripted paddle's velocity from its own side's view (defending `x = -1`).
fn scripted_velocity(
    own: f64,
    ball: Body,
    aim: f64,
    serving: bool,
    params: &PaddleBallParams,
) -> f64 {
    let target = if ball.vx < 0.0 && ball.x < 0.0 && !serving {
        intercept(ball) - aim * params.paddle_half_height * 0.8
    } else {
        0.5 * ball.y
    };
    let step = params.opponent_speed * DT;
    let offset = target - own;
    if offset.abs() <= step {
        offset / DT
    } else {
        params.opponent_speed * offset.signum()
    }
}

impl PaddleBallState {
    fn check(&self, params: &PaddleBallParams) -> Result<(), String> {
        let ball = self.ball;
        if !ball.finite() {
            return Err("ball values must be finite".into());
        }
        if ball.x.abs() >= HALF_LENGTH || ball.y.abs() > WALL {
            return Err(format!(
                "ball must lie on the court, |x| < {HALF_LENGTH}, |y| <= {WALL}"
            ));
        }
        if ball.speed() > params.max_ball_speed.max(params.serve_speed) + 1.0e-9 {
            return Err("ball speed must be at most max_ball_speed".into());
        }
        let limit = HALF_HEIGHT - params.paddle_half_height;
        for (name, position, velocity, top) in [
            (
                "paddle",
                self.paddle,
                self.paddle_velocity,
                params.paddle_speed,
            ),
            (
                "opponent",
                self.opponent,
                self.opponent_velocity,
                params.opponent_speed,
            ),
        ] {
            if !position.is_finite() || position.abs() > limit {
                return Err(format!("{name} must lie in [-{limit}, {limit}]"));
            }
            if !velocity.is_finite() || velocity.abs() > top + 1.0e-9 {
                return Err(format!("{name} velocity must be at most its speed ({top})"));
            }
        }
        if self.serve_delay > SERVE_DELAY {
            return Err(format!("serve_delay must be at most {SERVE_DELAY}"));
        }
        if !self.opponent_aim.is_finite() || self.opponent_aim.abs() > 1.0 {
            return Err("opponent_aim must lie in [-1, 1]".into());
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

impl ResetState for PaddleBallState {
    type Params = PaddleBallParams;
    const ENV_NAME: &'static str = NAME;
    const FIELD_NAMES: &'static [&'static str] = &[
        "ball_x",
        "ball_y",
        "ball_vx",
        "ball_vy",
        "paddle_y",
        "paddle_vy",
        "opponent_y",
        "opponent_vy",
        "serve_delay",
        "score",
        "opponent_score",
        "opponent_aim",
    ];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [
            bx,
            by,
            bvx,
            bvy,
            paddle,
            paddle_vy,
            opponent,
            opponent_vy,
            delay,
            score,
            other,
            aim,
        ] = *values
        else {
            return None;
        };
        Some(Self {
            ball: Body {
                x: bx,
                y: by,
                vx: bvx,
                vy: bvy,
            },
            paddle,
            paddle_velocity: paddle_vy,
            opponent,
            opponent_velocity: opponent_vy,
            serve_delay: body::count(delay),
            score: body::count(score),
            opponent_score: body::count(other),
            opponent_aim: aim,
            hit: false,
        })
    }

    fn validate(&self, params: &PaddleBallParams) -> GymnasiumResult<()> {
        self.check(params).map_err(|reason| {
            GymnasiumError::InvalidConfigError(format!("{NAME} initial_state: {reason}"))
        })
    }
}

const SCENE_ASPECT: f32 = 4.0 / 3.0;

fn frame_y(y: f64) -> f32 {
    (y / HALF_HEIGHT) as f32
}

impl HostTask for PaddleBall {
    type Params = PaddleBallParams;
    type State = PaddleBallState;
    type Actions = DiscreteActions<3>;

    const ID: &'static str = PADDLE_BALL_ID;
    const NAME: &'static str = NAME;
    const OBSERVATION_SHAPE: &'static [usize] = &[11];
    const OBSERVATION_LEN: usize = 11;
    const OBSERVATION_BOUNDS: (f32, f32) = (-1.0, 1.0);
    const MAX_EPISODE_STEPS: u64 = 10_000;
    // Release-build cloud-host serial host-batch timing (128 lanes, one thread, mixed actions,
    // 3000 steps, best of 3), 2026-11-04; not a reference-host record. Sizes splits only.
    const LANE_STEP_NS: u64 = 60;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-1.0), Some(1.0));
    const FRAME_RATE: u32 = 30;
    const RENDER_SIZE: (usize, usize) = (640, 480);

    fn sample(params: &PaddleBallParams, rng: &mut StdRng) -> PaddleBallState {
        let side = if body::uniform(rng) < 0.5 { 1.0 } else { -1.0 };
        let mut state = PaddleBallState {
            ball: Body::at(0.0, 0.0),
            paddle: 0.0,
            paddle_velocity: 0.0,
            opponent: 0.0,
            opponent_velocity: 0.0,
            serve_delay: 0,
            score: 0,
            opponent_score: 0,
            opponent_aim: 0.0,
            hit: false,
        };
        serve(&mut state, params, side, rng);
        state
    }

    fn advance(
        params: &PaddleBallParams,
        state: &PaddleBallState,
        action: &[usize],
        rng: &mut StdRng,
    ) -> (PaddleBallState, f64) {
        let (noise, pick, aim) = (body::uniform(rng), body::uniform(rng), body::uniform(rng));
        let mut next = *state;
        let half = params.paddle_half_height;
        let agent_velocity = match action.first().copied().unwrap_or(HOLD) {
            UP => params.paddle_speed,
            DOWN => -params.paddle_speed,
            _ => 0.0,
        };
        let opponent_velocity = if noise < params.opponent_noise {
            match ((pick * 3.0) as usize).min(2) {
                UP => params.opponent_speed,
                DOWN => -params.opponent_speed,
                _ => 0.0,
            }
        } else {
            scripted_velocity(
                state.opponent,
                state.ball,
                state.opponent_aim,
                state.serve_delay > 0,
                params,
            )
        };
        next.paddle_velocity = slide(&mut next.paddle, agent_velocity, half);
        next.opponent_velocity = slide(&mut next.opponent, opponent_velocity, half);
        next.hit = false;
        let mut reward = 0.0;
        if next.serve_delay > 0 {
            next.serve_delay -= 1;
            return (next, reward);
        }
        let (goal, agent_hit, _) = fly(&mut next.ball, (next.paddle, next.opponent), params);
        if agent_hit {
            next.hit = true;
            next.opponent_aim = 2.0 * aim - 1.0;
            reward += params.hit_reward;
        }
        if goal > 0 {
            next.opponent_score += 1;
            reward -= 1.0;
            serve(&mut next, params, 1.0, rng);
        } else if goal < 0 {
            next.score += 1;
            reward += 1.0;
            serve(&mut next, params, -1.0, rng);
        }
        (next, reward)
    }

    fn terminated(params: &PaddleBallParams, state: &PaddleBallState) -> bool {
        state.score >= params.points_to_win || state.opponent_score >= params.points_to_win
    }

    fn write_observation(params: &PaddleBallParams, state: &PaddleBallState, out: &mut [f32]) {
        let points = f64::from(params.points_to_win);
        let values = [
            state.ball.x / HALF_LENGTH,
            state.ball.y / HALF_HEIGHT,
            state.ball.vx / BALL_SCALE,
            state.ball.vy / BALL_SCALE,
            state.paddle / HALF_HEIGHT,
            state.paddle_velocity / PADDLE_SCALE,
            state.opponent / HALF_HEIGHT,
            state.opponent_velocity / PADDLE_SCALE,
            f64::from(state.serve_delay) / f64::from(SERVE_DELAY),
            f64::from(state.score) / points,
            f64::from(state.opponent_score) / points,
        ];
        for (slot, value) in out.iter_mut().zip(values) {
            *slot = value.clamp(-1.0, 1.0) as f32;
        }
    }

    fn info(_params: &PaddleBallParams, state: &PaddleBallState, info: &mut Info) {
        info.insert("score", InfoValue::I64(i64::from(state.score)));
        info.insert(
            "opponent_score",
            InfoValue::I64(i64::from(state.opponent_score)),
        );
        info.insert("hit", InfoValue::Bool(state.hit));
    }

    fn text(params: &PaddleBallParams, state: &PaddleBallState) -> String {
        use std::fmt::Write as _;

        let mut text = format!(
            "{NAME}  score {} (agent) : {} (opponent), first to {}",
            state.score, state.opponent_score, params.points_to_win
        );
        if state.serve_delay > 0 {
            let _ = write!(text, "  serve in {}", state.serve_delay);
        }
        let _ = writeln!(text);
        let ball = state.ball;
        let _ = writeln!(
            text,
            "    ball at ({:6.3}, {:6.3}) moving ({:6.3}, {:6.3})",
            ball.x, ball.y, ball.vx, ball.vy
        );
        let _ = writeln!(
            text,
            "  paddle at {:6.3}, opponent at {:6.3}",
            state.paddle, state.opponent
        );
        text
    }

    fn scene_from_observation(params: &PaddleBallParams, observation: &[f32]) -> Option<Scene> {
        let value = |index: usize| f64::from(observation[index]);
        let points = f64::from(params.points_to_win);
        let half = frame_y(params.paddle_half_height);
        let paddle_width = (2.0 * PADDLE_HALF_THICKNESS) as f32;
        let bright = [232, 236, 240, 255];
        let mut primitives = vec![Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 2.0,
            height: 2.0,
            color: [16, 20, 26, 255],
        }];
        for segment in 0..10 {
            primitives.push(Primitive::Rect {
                x: 0.0,
                y: -0.9 + 0.2 * segment as f32,
                width: 0.01,
                height: 0.1,
                color: [90, 98, 110, 255],
            });
        }
        for (index, dir, color) in [
            (9, 1.0_f32, [92, 200, 184, 255]),
            (10, -1.0, [236, 120, 92, 255]),
        ] {
            let score = (value(index) * points).round() as u32;
            for pip in 0..score.min(21) {
                primitives.push(Primitive::Rect {
                    x: dir * (0.1 + 0.04 * pip as f32),
                    y: 0.9,
                    width: 0.025,
                    height: 0.025 * SCENE_ASPECT,
                    color,
                });
            }
        }
        for (position, dir) in [(value(4), 1.0_f32), (value(6), -1.0)] {
            primitives.push(Primitive::Rect {
                x: dir * PADDLE_X as f32,
                y: position as f32,
                width: paddle_width,
                height: 2.0 * half,
                color: bright,
            });
        }
        let side = (2.0 * BALL_RADIUS) as f32;
        primitives.push(Primitive::Rect {
            x: value(0) as f32,
            y: value(1) as f32,
            width: side,
            height: side * SCENE_ASPECT,
            color: bright,
        });
        Some(Scene {
            primitives,
            aspect_ratio: SCENE_ASPECT,
        })
    }
}

/// Draw the scene of a paddle-ball observation, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    PaddleBallEnv::scene_from_observation(observation, params)
}

/// Register [`PaddleBallEnv`] under [`PADDLE_BALL_ID`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    task_env::register_task::<PaddleBall>(registry)
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    /// A pinned ball that all but stands still never arrives: the opponent holds its line
    /// instead of chasing a non-finite intercept.
    #[test]
    fn a_still_ball_has_a_finite_intercept() {
        let ball = Body {
            x: 0.3,
            y: 0.1,
            vx: -1.0e-310,
            vy: 0.0,
        };
        assert_eq!(intercept(ball), 0.1);
    }

    #[test]
    fn the_folded_intercept_matches_a_stepped_flight() {
        let ball = Body {
            x: 0.5,
            y: 0.1,
            vx: -0.9,
            vy: 2.3,
        };
        let predicted = intercept(ball);
        let mut stepped = ball;
        let total = (stepped.x + FACE) / 0.9;
        let mut left = total;
        while left > 0.0 {
            let dt = left.min(1.0e-4);
            stepped.y += stepped.vy * dt;
            if stepped.y.abs() > WALL {
                stepped.y = WALL.copysign(stepped.y) * 2.0 - stepped.y;
                stepped.vy = -stepped.vy;
            }
            left -= dt;
        }
        assert!(
            (predicted - stepped.y).abs() < 1.0e-3,
            "{predicted} vs {}",
            stepped.y
        );
    }

    #[test]
    fn a_tip_return_leaves_at_sixty_degrees_and_faster() {
        let params = PaddleBallParams::default();
        let reach = params.paddle_half_height + BALL_RADIUS;
        let mut ball = Body {
            x: FACE - 0.01,
            y: reach,
            vx: 1.0,
            vy: 0.0,
        };
        let (goal, hit, _) = fly(&mut ball, (0.0, 0.0), &params);
        assert_eq!((goal, hit), (0, true));
        assert!((ball.speed() - params.speed_up).abs() < 1e-12);
        assert!((ball.vy / -ball.vx - MAX_RETURN_SLOPE).abs() < 1e-9);
    }

    #[test]
    fn the_scripted_opponent_beats_an_idle_agent() {
        let params = PaddleBallParams::default();
        let mut rng = StdRng::seed_from_u64(3);
        let mut state = PaddleBall::sample(&params, &mut rng);
        for _ in 0..10_000 {
            if PaddleBall::terminated(&params, &state) {
                break;
            }
            state = PaddleBall::advance(&params, &state, &[HOLD], &mut rng).0;
        }
        assert_eq!(state.opponent_score, params.points_to_win);
        assert!(state.score < 3, "{state:?}");
    }
}
