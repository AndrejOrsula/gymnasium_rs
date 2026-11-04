//! Volleyball: two dome-shaped players either side of a low fence keep a ball off their floor.
//!
//! The court, physics, action table and observation follow the open-source `slimevolleygym`
//! benchmark (D. Ha, 2020; Apache-2.0), so policies trained on its state observation transfer:
//! a `48 x 48` court whose floor is `1.5` high, a fence `1` wide and `3.5` high capped by a
//! half-unit round stub, players of radius `1.5` that run at `17.5` and jump at `13.5`, a ball of
//! radius `0.5` under gravity `-29.4` limited to speed `22.5`, `1/30 s` per step, and elastic
//! circle bounces that push the ball out in `0.1` nudges. A serve holds the ball still at
//! `(0, 12)` for 30 steps, then releases it with velocity `U(-20, 20) x U(10, 25)`.
//!
//! The agent plays the right side (`x > 0`); the built-in opponent plays the left with a
//! scripted policy: it predicts where the ball will come down on its side, stands just behind
//! that point, and jumps when the falling ball is close overhead. With probability
//! `opponent_noise` per step it presses a uniformly random button combination instead. This is
//! not `slimevolleygym`'s recurrent baseline, so scores against the two opponents differ.
//!
//! **Actions** `Discrete(6)`, `slimevolleygym`'s Atari table: `0` no-op, `1` forward (towards
//! the fence), `2` forward + jump, `3` jump, `4` backward + jump, `5` backward.
//!
//! **Observation** `Box([12])`, unbounded: the agent's `x, y, vx, vy`, the ball's
//! `x, y, vx, vy` and the opponent's `x, y, vx, vy`, each divided by 10, in the agent's frame
//! (the opponent's `x` and `vx` mirrored, so it reads as if it stood on the agent's side). Unlike
//! `slimevolleygym`, the step that scores publishes the new serve rather than repeating the
//! previous observation.
//!
//! **Rewards** `+1` when the ball lands on the opponent's floor, `-1` when it lands on the
//! agent's, plus `survival_bonus` every step. Each side starts with `lives` lives and loses one
//! per point conceded; the match terminates when either side has none, and the registered limit
//! truncates it after 3,000 steps. The info carries `lives`, `opponent_lives`, `serve_delay`,
//! `opponent_action` (the opponent's action index this step) and `opponent_observation` (the
//! 12 values from the opponent's side).

use std::fmt::Write as _;

use gymnasium_core::{GymnasiumError, GymnasiumResult, Info, InfoValue, Primitive, Scene};
use rand::rngs::StdRng;

use super::{Body, arc_points, count, uniform, uniform_in};
use crate::task_env::{DiscreteActions, HostTask, HostTaskConfig, HostTaskEnv};
use crate::task_params::{ResetState, task_params};

/// Registration ID of the volleyball row.
pub const VOLLEYBALL_ID: &str = "rs/arcade/volleyball";

const NAME: &str = "Volleyball";
/// Court width and height.
const COURT: f64 = 24.0 * 2.0;
/// Floor height.
const GROUND: f64 = 1.5;
const FENCE_WIDTH: f64 = 1.0;
const FENCE_HEIGHT: f64 = 3.5;
const PLAYER_SPEED_X: f64 = 10.0 * 1.75;
const PLAYER_SPEED_Y: f64 = 10.0 * 1.35;
const MAX_BALL_SPEED: f64 = 15.0 * 1.5;
const DT: f64 = 1.0 / 30.0;
const NUDGE: f64 = 0.1;
const GRAVITY: f64 = -9.8 * 2.0 * 1.5;
const PLAYER_RADIUS: f64 = 1.5;
const BALL_RADIUS: f64 = 0.5;
const STUB_RADIUS: f64 = FENCE_WIDTH / 2.0;
/// Steps a serve holds the ball still.
const SERVE_DELAY: u32 = 30;
/// Serve position height.
const SERVE_HEIGHT: f64 = COURT / 4.0;
const OBSERVATION_SCALE: f64 = 10.0;
/// Nudges a bounce may take to separate the ball (it needs at most 20 from any reachable
/// overlap).
const MAX_NUDGES: usize = 1_000;
/// Steps the opponent's ball prediction looks ahead.
const LOOKAHEAD: usize = 90;
/// Largest speed a pinned body may have.
const MAX_PINNED_SPEED: f64 = 100.0;

/// `[forward, backward, jump]` per action, `slimevolleygym`'s Atari table.
const ACTION_TABLE: [[bool; 3]; 6] = [
    [false, false, false],
    [true, false, false],
    [true, false, true],
    [false, false, true],
    [false, true, true],
    [false, true, false],
];
/// Action indices the scripted opponent composes.
const NOOP: usize = 0;
const FORWARD: usize = 1;
const FORWARD_JUMP: usize = 2;
const JUMP: usize = 3;
const BACKWARD_JUMP: usize = 4;
const BACKWARD: usize = 5;

task_params! {
    /// Volleyball match, reward and opponent parameters.
    VolleyballParams {
        /// Lives each side starts a match with.
        lives: u32 = (I64, 5, (1.0, 20.0), (3.0, 7.0), Dynamic, "lives each side starts a match with; a conceded point costs one"),
        /// Reward added to every step.
        survival_bonus: f64 = (F64, 0.0, (0.0, 0.1), (0.0, 0.02), Dynamic, "reward added to every step (slimevolleygym's survival wrapper uses 0.01)"),
        /// Probability the opponent presses a random button combination in a step.
        opponent_noise: f64 = (F64, 0.0, (0.0, 1.0), (0.0, 0.3), Dynamic, "probability the opponent presses a uniformly random button combination in a step"),
    }
}

/// A volleyball match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolleyballState {
    /// The agent's player, on the right (`x > 0`).
    pub agent: Body,
    /// The opponent's player, on the left (`x < 0`).
    pub opponent: Body,
    pub ball: Body,
    /// Steps the ball is still held at the serve position.
    pub serve_delay: u32,
    /// The agent's remaining lives.
    pub lives: u32,
    /// The opponent's remaining lives.
    pub opponent_lives: u32,
    /// The opponent's action index in the step that produced this state (`0` after a reset);
    /// not a reset field.
    pub opponent_action: u8,
}

/// Registered volleyball environment.
pub type VolleyballEnv = HostTaskEnv<Volleyball>;
/// Construction options for [`VolleyballEnv`].
pub type VolleyballConfig = HostTaskConfig<Volleyball>;

/// Marker type of the volleyball row.
#[derive(Clone, Copy, Debug)]
pub struct Volleyball;

/// A fresh serve: the ball held at `(0, 12)` with its release velocity drawn (two draws).
fn serve(rng: &mut StdRng) -> (Body, u32) {
    let vx = uniform_in(rng, -20.0, 20.0);
    let vy = uniform_in(rng, 10.0, 25.0);
    (
        Body {
            x: 0.0,
            y: SERVE_HEIGHT,
            vx,
            vy,
        },
        SERVE_DELAY,
    )
}

/// Advance a player facing `dir` under `action` for one step.
fn update_player(player: &mut Body, dir: f64, action: usize) {
    let [forward, backward, jump] = ACTION_TABLE[action];
    let desired_vx = match (forward, backward) {
        (true, false) => -PLAYER_SPEED_X,
        (false, true) => PLAYER_SPEED_X,
        _ => 0.0,
    };
    let desired_vy = if jump { PLAYER_SPEED_Y } else { 0.0 };
    player.vy += GRAVITY * DT;
    if player.y <= GROUND + NUDGE * DT {
        player.vy = desired_vy;
    }
    player.vx = desired_vx * dir;
    player.x += player.vx * DT;
    player.y += player.vy * DT;
    if player.y <= GROUND {
        player.y = GROUND;
        player.vy = 0.0;
    }
    if player.x * dir <= FENCE_WIDTH / 2.0 + PLAYER_RADIUS {
        player.vx = 0.0;
        player.x = dir * (FENCE_WIDTH / 2.0 + PLAYER_RADIUS);
    }
    if player.x * dir >= COURT / 2.0 - PLAYER_RADIUS {
        player.vx = 0.0;
        player.x = dir * (COURT / 2.0 - PLAYER_RADIUS);
    }
}

/// Gravity, the speed limit and the move of a released ball; returns its position before the
/// move.
fn fly(ball: &mut Body) -> (f64, f64) {
    ball.vy += GRAVITY * DT;
    let mag2 = ball.vx * ball.vx + ball.vy * ball.vy;
    if mag2 > MAX_BALL_SPEED * MAX_BALL_SPEED {
        let mag = mag2.sqrt();
        ball.vx = ball.vx / mag * MAX_BALL_SPEED;
        ball.vy = ball.vy / mag * MAX_BALL_SPEED;
    }
    let previous = (ball.x, ball.y);
    ball.x += ball.vx * DT;
    ball.y += ball.vy * DT;
    previous
}

fn colliding(ball: Body, centre: (f64, f64), radius: f64) -> bool {
    let (dx, dy) = (centre.0 - ball.x, centre.1 - ball.y);
    let reach = BALL_RADIUS + radius;
    reach * reach > dx * dx + dy * dy
}

/// Bounce the ball off a circle at `centre` moving at `velocity`, if they overlap: nudge it out
/// along the centre line, then reflect the relative velocity's normal part.
fn bounce(ball: &mut Body, centre: (f64, f64), velocity: (f64, f64), radius: f64) {
    if !colliding(*ball, centre, radius) {
        return;
    }
    let (abx, aby) = (ball.x - centre.0, ball.y - centre.1);
    let distance = (abx * abx + aby * aby).sqrt();
    let (nx, ny) = if distance > 0.0 {
        (abx / distance, aby / distance)
    } else {
        (0.0, 1.0)
    };
    for _ in 0..MAX_NUDGES {
        if !colliding(*ball, centre, radius) {
            break;
        }
        ball.x += nx * NUDGE;
        ball.y += ny * NUDGE;
    }
    let (mut ux, mut uy) = (ball.vx - velocity.0, ball.vy - velocity.1);
    let un = ux * nx + uy * ny;
    ux -= nx * (un * 2.0);
    uy -= ny * (un * 2.0);
    ball.vx = ux + velocity.0;
    ball.vy = uy + velocity.1;
}

/// Bounce the ball off the walls, ceiling, floor and fence: `-1` when it reaches the floor at
/// `x <= 0`, `1` when it reaches the floor at `x > 0`, else `0`.
fn check_edges(ball: &mut Body, previous_x: f64) -> i32 {
    let r = BALL_RADIUS;
    if ball.x <= r - COURT / 2.0 {
        ball.vx = -ball.vx;
        ball.x = r - COURT / 2.0 + NUDGE * DT;
    }
    if ball.x >= COURT / 2.0 - r {
        ball.vx = -ball.vx;
        ball.x = COURT / 2.0 - r - NUDGE * DT;
    }
    if ball.y <= r + GROUND {
        ball.vy = -ball.vy;
        ball.y = r + GROUND + NUDGE * DT;
        return if ball.x <= 0.0 { -1 } else { 1 };
    }
    if ball.y >= COURT - r {
        ball.vy = -ball.vy;
        ball.y = COURT - r - NUDGE * DT;
    }
    let face = FENCE_WIDTH / 2.0 + r;
    if ball.x <= face && previous_x > face && ball.y <= FENCE_HEIGHT {
        ball.vx = -ball.vx;
        ball.x = face + NUDGE * DT;
    }
    if ball.x >= -face && previous_x < -face && ball.y <= FENCE_HEIGHT {
        ball.vx = -ball.vx;
        ball.x = -face - NUDGE * DT;
    }
    0
}

/// The ball's motion of one step without players: release or hold, the fence stub, then the
/// edges. Returns the edge result.
fn ball_step(ball: &mut Body, serve_delay: &mut u32) -> i32 {
    let previous_x = if *serve_delay == 0 {
        fly(ball).0
    } else {
        *serve_delay -= 1;
        ball.x
    };
    bounce(ball, (0.0, FENCE_HEIGHT), (0.0, 0.0), STUB_RADIUS);
    check_edges(ball, previous_x)
}

/// The scripted player's action from its own side's view (own side `x > 0`, the fence at
/// `x = 0`, forward towards `-x`).
fn scripted_action(own: [f64; 4], ball: [f64; 4], serve_delay: u32) -> usize {
    let [x, y, _, _] = own;
    let mut predicted = Body {
        x: ball[0],
        y: ball[1],
        vx: ball[2],
        vy: ball[3],
    };
    let mut delay = serve_delay;
    let contact_height = y + PLAYER_RADIUS + BALL_RADIUS;
    let mut landing = None;
    for _ in 0..LOOKAHEAD {
        let falling = predicted.vy < 0.0;
        if predicted.x > 0.0 && falling && predicted.y <= contact_height {
            landing = Some(predicted.x);
            break;
        }
        if ball_step(&mut predicted, &mut delay) != 0 {
            landing = Some(predicted.x);
            break;
        }
    }
    let home = COURT / 4.0;
    let target = match landing {
        // Stand a little behind the ball so the bounce sends it towards the fence.
        Some(spot) if spot > 0.0 => (spot + 0.6).clamp(
            FENCE_WIDTH / 2.0 + PLAYER_RADIUS,
            COURT / 2.0 - PLAYER_RADIUS,
        ),
        _ => home,
    };
    let (dx, dy) = (ball[0] - x, ball[1] - y);
    let near = ball[0] > 0.0 && dx.abs() < 2.5 && dy > 0.0 && dy < 5.5 && ball[3] < 0.0;
    let jump = near && y <= GROUND + NUDGE * DT;
    let offset = target - x;
    match (offset < -0.4, offset > 0.4, jump) {
        (true, _, false) => FORWARD,
        (true, _, true) => FORWARD_JUMP,
        (_, true, false) => BACKWARD,
        (_, true, true) => BACKWARD_JUMP,
        (false, false, true) => JUMP,
        (false, false, false) => NOOP,
    }
}

/// One full game step of the court under both sides' actions: the next state's bodies and delay,
/// and the edge result (`-1` the ball landed on the opponent's floor at `x <= 0`, `1` on the
/// agent's).
fn game_step(
    state: &VolleyballState,
    action: usize,
    opponent_action: usize,
) -> (VolleyballState, i32) {
    let mut next = *state;
    update_player(&mut next.opponent, -1.0, opponent_action);
    update_player(&mut next.agent, 1.0, action);
    let mut ball = next.ball;
    let previous_x = if next.serve_delay == 0 {
        fly(&mut ball).0
    } else {
        next.serve_delay -= 1;
        ball.x
    };
    for player in [next.opponent, next.agent] {
        bounce(
            &mut ball,
            (player.x, player.y),
            (player.vx, player.vy),
            PLAYER_RADIUS,
        );
    }
    bounce(&mut ball, (0.0, FENCE_HEIGHT), (0.0, 0.0), STUB_RADIUS);
    let edge = check_edges(&mut ball, previous_x);
    next.ball = ball;
    (next, edge)
}

impl VolleyballState {
    /// The opening position: players at `x = -+12` on the floor and a ball held for serve.
    fn opening(params: &VolleyballParams, ball: Body, serve_delay: u32) -> Self {
        Self {
            agent: Body::at(COURT / 4.0, GROUND),
            opponent: Body::at(-COURT / 4.0, GROUND),
            ball,
            serve_delay,
            lives: params.lives,
            opponent_lives: params.lives,
            opponent_action: 0,
        }
    }

    /// The 12 observation values of the side facing `dir`, before scaling.
    fn view(&self, dir: f64) -> [f64; 12] {
        let (own, other) = if dir > 0.0 {
            (self.agent, self.opponent)
        } else {
            (self.opponent, self.agent)
        };
        let mut values = [0.0; 12];
        values[..4].copy_from_slice(&own.seen_from(dir));
        values[4..8].copy_from_slice(&self.ball.seen_from(dir));
        values[8..].copy_from_slice(&other.seen_from(-dir));
        values
    }

    fn check(&self, params: &VolleyballParams) -> Result<(), String> {
        let half = COURT / 2.0 - PLAYER_RADIUS;
        let near = FENCE_WIDTH / 2.0 + PLAYER_RADIUS;
        for (name, body, dir) in [
            ("agent", self.agent, 1.0),
            ("opponent", self.opponent, -1.0),
        ] {
            if !body.finite() {
                return Err(format!("{name} values must be finite"));
            }
            if !(near..=half).contains(&(body.x * dir)) {
                return Err(format!(
                    "{name} x must lie on its own side, {near} to {half} from the fence centre"
                ));
            }
            if !(GROUND..=COURT).contains(&body.y) {
                return Err(format!("{name} y must lie in [{GROUND}, {COURT}]"));
            }
            if body.speed() > MAX_PINNED_SPEED {
                return Err(format!("{name} speed must be at most {MAX_PINNED_SPEED}"));
            }
        }
        let ball = self.ball;
        if !ball.finite() {
            return Err("ball values must be finite".into());
        }
        let wall = COURT / 2.0 - BALL_RADIUS;
        if ball.x.abs() > wall || !(GROUND + BALL_RADIUS..=COURT - BALL_RADIUS).contains(&ball.y) {
            return Err(format!(
                "ball must lie inside the court, |x| <= {wall}, y in [{}, {}]",
                GROUND + BALL_RADIUS,
                COURT - BALL_RADIUS
            ));
        }
        if ball.speed() > MAX_PINNED_SPEED {
            return Err(format!("ball speed must be at most {MAX_PINNED_SPEED}"));
        }
        if self.serve_delay > SERVE_DELAY {
            return Err(format!("serve_delay must be at most {SERVE_DELAY}"));
        }
        for (name, lives) in [
            ("lives", self.lives),
            ("opponent_lives", self.opponent_lives),
        ] {
            if lives == 0 || lives > params.lives {
                return Err(format!("{name} must lie in [1, {}]", params.lives));
            }
        }
        Ok(())
    }
}

impl ResetState for VolleyballState {
    type Params = VolleyballParams;
    const ENV_NAME: &'static str = NAME;
    const FIELD_NAMES: &'static [&'static str] = &[
        "agent_x",
        "agent_y",
        "agent_vx",
        "agent_vy",
        "opponent_x",
        "opponent_y",
        "opponent_vx",
        "opponent_vy",
        "ball_x",
        "ball_y",
        "ball_vx",
        "ball_vy",
        "serve_delay",
        "lives",
        "opponent_lives",
    ];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [
            ax,
            ay,
            avx,
            avy,
            ox,
            oy,
            ovx,
            ovy,
            bx,
            by,
            bvx,
            bvy,
            delay,
            lives,
            other,
        ] = *values
        else {
            return None;
        };
        Some(Self {
            agent: Body {
                x: ax,
                y: ay,
                vx: avx,
                vy: avy,
            },
            opponent: Body {
                x: ox,
                y: oy,
                vx: ovx,
                vy: ovy,
            },
            ball: Body {
                x: bx,
                y: by,
                vx: bvx,
                vy: bvy,
            },
            serve_delay: count(delay),
            lives: count(lives),
            opponent_lives: count(other),
            opponent_action: 0,
        })
    }

    fn validate(&self, params: &VolleyballParams) -> GymnasiumResult<()> {
        self.check(params).map_err(|reason| {
            GymnasiumError::InvalidConfigError(format!("{NAME} initial_state: {reason}"))
        })
    }
}

/// Court-to-frame scale of the scene: the court's width spans the frame, which shows its lower
/// half.
const SCENE_ASPECT: f32 = 2.0;

fn to_frame(x: f64, y: f64) -> (f32, f32) {
    ((x / (COURT / 2.0)) as f32, (y / (COURT / 4.0) - 1.0) as f32)
}

fn frame_length(length: f64) -> f32 {
    (length / (COURT / 2.0)) as f32
}

impl HostTask for Volleyball {
    type Params = VolleyballParams;
    type State = VolleyballState;
    type Actions = DiscreteActions<6>;

    const ID: &'static str = VOLLEYBALL_ID;
    const NAME: &'static str = NAME;
    const OBSERVATION_SHAPE: &'static [usize] = &[12];
    const OBSERVATION_LEN: usize = 12;
    const OBSERVATION_BOUNDS: (f32, f32) = (f32::NEG_INFINITY, f32::INFINITY);
    const MAX_EPISODE_STEPS: u64 = 3_000;
    // Release-build cloud-host serial host-batch timing (128 lanes, one thread, mixed actions,
    // 3000 steps, best of 3), 2026-11-04; not a reference-host record. Sizes splits only.
    const LANE_STEP_NS: u64 = 330;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-1.0), Some(1.0));
    const FRAME_RATE: u32 = 30;
    const RENDER_SIZE: (usize, usize) = (800, 400);

    fn sample(params: &VolleyballParams, rng: &mut StdRng) -> VolleyballState {
        let (ball, delay) = serve(rng);
        VolleyballState::opening(params, ball, delay)
    }

    fn advance(
        params: &VolleyballParams,
        state: &VolleyballState,
        action: &[usize],
        rng: &mut StdRng,
    ) -> (VolleyballState, f64) {
        let action = action.first().copied().unwrap_or(NOOP);
        let (noise, pick) = (uniform(rng), uniform(rng));
        let opponent_action = if noise < params.opponent_noise {
            ((pick * 6.0) as usize).min(5)
        } else {
            let view = state.view(-1.0);
            scripted_action(
                [view[0], view[1], view[2], view[3]],
                [view[4], view[5], view[6], view[7]],
                state.serve_delay,
            )
        };
        let (mut next, edge) = game_step(state, action, opponent_action);
        next.opponent_action = opponent_action as u8;
        let mut reward = params.survival_bonus;
        if edge != 0 {
            let (ball, delay) = serve(rng);
            next.ball = ball;
            next.serve_delay = delay;
            if edge < 0 {
                next.opponent_lives = next.opponent_lives.saturating_sub(1);
                reward += 1.0;
            } else {
                next.lives = next.lives.saturating_sub(1);
                reward -= 1.0;
            }
        }
        (next, reward)
    }

    fn terminated(_params: &VolleyballParams, state: &VolleyballState) -> bool {
        state.lives == 0 || state.opponent_lives == 0
    }

    fn write_observation(_params: &VolleyballParams, state: &VolleyballState, out: &mut [f32]) {
        for (slot, value) in out.iter_mut().zip(state.view(1.0)) {
            *slot = (value / OBSERVATION_SCALE) as f32;
        }
    }

    fn info(_params: &VolleyballParams, state: &VolleyballState, info: &mut Info) {
        info.insert("lives", InfoValue::I64(i64::from(state.lives)));
        info.insert(
            "opponent_lives",
            InfoValue::I64(i64::from(state.opponent_lives)),
        );
        info.insert("serve_delay", InfoValue::I64(i64::from(state.serve_delay)));
        info.insert(
            "opponent_action",
            InfoValue::I64(i64::from(state.opponent_action)),
        );
        info.insert(
            "opponent_observation",
            InfoValue::List(
                state
                    .view(-1.0)
                    .iter()
                    .map(|value| InfoValue::F64(f64::from((value / OBSERVATION_SCALE) as f32)))
                    .collect(),
            ),
        );
    }

    fn text(_params: &VolleyballParams, state: &VolleyballState) -> String {
        let mut text = format!(
            "{NAME}  lives {} (agent) : {} (opponent)",
            state.lives, state.opponent_lives
        );
        if state.serve_delay > 0 {
            let _ = write!(text, "  serve in {}", state.serve_delay);
        }
        let _ = writeln!(text);
        for (name, body) in [
            ("ball", state.ball),
            ("agent", state.agent),
            ("opponent", state.opponent),
        ] {
            let _ = writeln!(
                text,
                "{name:>8} at ({:6.2}, {:5.2}) moving ({:6.2}, {:6.2})",
                body.x, body.y, body.vx, body.vy
            );
        }
        text
    }

    fn scene_from_observation(_params: &VolleyballParams, observation: &[f32]) -> Option<Scene> {
        let value = |index: usize| f64::from(observation[index]) * OBSERVATION_SCALE;
        let (agent, ball) = ((value(0), value(1)), (value(4), value(5)));
        let opponent = (-value(8), value(9));
        let (ground_x, ground_y) = to_frame(0.0, GROUND / 2.0);
        let (_, fence_y) = to_frame(0.0, f64::midpoint(GROUND, FENCE_HEIGHT));
        let stub = to_frame(0.0, FENCE_HEIGHT);
        let dome = |centre: (f64, f64), color: [u8; 4]| {
            let centre = to_frame(centre.0, centre.1);
            let radius = frame_length(PLAYER_RADIUS);
            Primitive::Polygon {
                points: arc_points(
                    centre,
                    (radius, radius * SCENE_ASPECT),
                    0.0,
                    std::f32::consts::PI,
                    24,
                ),
                color,
            }
        };
        let (ball_x, ball_y) = to_frame(ball.0, ball.1);
        let primitives = vec![
            Primitive::Rect {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: 2.0,
                color: [22, 30, 48, 255],
            },
            dome(opponent, [236, 112, 84, 255]),
            dome(agent, [64, 196, 178, 255]),
            Primitive::Rect {
                x: 0.0,
                y: fence_y,
                width: frame_length(FENCE_WIDTH),
                height: frame_length(FENCE_HEIGHT - GROUND) * SCENE_ASPECT,
                color: [196, 170, 120, 255],
            },
            Primitive::Circle {
                x: stub.0,
                y: stub.1,
                radius: frame_length(STUB_RADIUS),
                color: [196, 170, 120, 255],
            },
            Primitive::Circle {
                x: ball_x,
                y: ball_y.min(1.0),
                radius: frame_length(BALL_RADIUS),
                color: [250, 214, 92, 255],
            },
            Primitive::Rect {
                x: ground_x,
                y: ground_y,
                width: 2.0,
                height: frame_length(GROUND) * SCENE_ASPECT,
                color: [96, 104, 112, 255],
            },
        ];
        Some(Scene {
            primitives,
            aspect_ratio: SCENE_ASPECT,
        })
    }
}

/// Draw the scene of a volleyball observation, or `None` for a malformed one.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    VolleyballEnv::scene_from_observation(observation, params)
}

/// Register [`VolleyballEnv`] under [`VOLLEYBALL_ID`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register(registry: &mut gymnasium_core::Registry) -> GymnasiumResult<()> {
    crate::task_env::register_task::<Volleyball>(registry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn play(policy: impl Fn(&VolleyballState) -> usize, seed: u64) -> (f64, u64) {
        let params = VolleyballParams::default();
        let mut rng = StdRng::seed_from_u64(seed);
        let mut state = Volleyball::sample(&params, &mut rng);
        let (mut total, mut steps) = (0.0, 0);
        while !Volleyball::terminated(&params, &state) && steps < 3_000 {
            let (next, reward) = Volleyball::advance(&params, &state, &[policy(&state)], &mut rng);
            state = next;
            total += reward;
            steps += 1;
        }
        (total, steps)
    }

    #[test]
    fn a_player_cannot_cross_the_fence_or_leave_the_court() {
        let mut player = Body::at(3.0, GROUND);
        for _ in 0..60 {
            update_player(&mut player, 1.0, FORWARD);
        }
        assert_eq!(player.x, FENCE_WIDTH / 2.0 + PLAYER_RADIUS);
        for _ in 0..120 {
            update_player(&mut player, 1.0, BACKWARD_JUMP);
        }
        assert_eq!(player.x, COURT / 2.0 - PLAYER_RADIUS);
        assert!(player.y >= GROUND);
    }

    #[test]
    fn a_jump_peaks_at_the_ballistic_height() {
        let mut player = Body::at(10.0, GROUND);
        update_player(&mut player, 1.0, JUMP);
        let mut peak = player.y;
        while player.y > GROUND {
            update_player(&mut player, 1.0, NOOP);
            peak = peak.max(player.y);
        }
        let ballistic = PLAYER_SPEED_Y * PLAYER_SPEED_Y / (2.0 * -GRAVITY);
        assert!((peak - GROUND - ballistic).abs() < 0.3, "{peak}");
    }

    #[test]
    fn the_scripted_opponent_beats_an_idle_agent_and_ties_itself() {
        let idle = (0..8).map(|seed| play(|_| NOOP, seed).0).sum::<f64>() / 8.0;
        assert!(idle < -4.0, "idle agent mean {idle}");
        let mirror = |state: &VolleyballState| {
            let view = state.view(1.0);
            scripted_action(
                [view[0], view[1], view[2], view[3]],
                [view[4], view[5], view[6], view[7]],
                state.serve_delay,
            )
        };
        let mirrored: Vec<(f64, u64)> = (0..8).map(|seed| play(mirror, seed)).collect();
        let mean = mirrored.iter().map(|(score, _)| score).sum::<f64>() / 8.0;
        let steps = mirrored.iter().map(|(_, steps)| *steps).sum::<u64>() / 8;
        assert!(mean.abs() < 2.5, "mirrored mean {mean}");
        assert!(steps > 300, "mirrored rallies last {steps} steps");
    }
}
