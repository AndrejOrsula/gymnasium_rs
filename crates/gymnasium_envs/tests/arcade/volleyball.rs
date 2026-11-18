//! The volleyball row against a line-by-line transcription of `slimevolleygym`'s Python game loop
//! (`Particle`, `Agent` and `Game.step`, slimevolleygym/slimevolley.py, Apache-2.0): every
//! published transition is replayed from the published state, with the opponent's action the
//! info reports, and must agree bit for bit.

use gymnasium_core::Env;
use gymnasium_envs::{Body, VolleyballConfig, VolleyballEnv, VolleyballParams, VolleyballState};

use super::Mix;

// The module constants of slimevolley.py, spelled as there.
const REF_W: f64 = 24.0 * 2.0;
const REF_H: f64 = REF_W;
const REF_U: f64 = 1.5;
const REF_WALL_WIDTH: f64 = 1.0;
const REF_WALL_HEIGHT: f64 = 3.5;
const PLAYER_SPEED_X: f64 = 10.0 * 1.75;
const PLAYER_SPEED_Y: f64 = 10.0 * 1.35;
const MAX_BALL_SPEED: f64 = 15.0 * 1.5;
const TIMESTEP: f64 = 1.0 / 30.0;
const NUDGE: f64 = 0.1;
const FRICTION: f64 = 1.0;
const GRAVITY: f64 = -9.8 * 2.0 * 1.5;

/// `SlimeVolleyEnv.action_table`.
const ACTION_TABLE: [[u8; 3]; 6] = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 0, 1],
    [0, 0, 1],
    [0, 1, 1],
    [0, 1, 0],
];

#[derive(Clone, Copy, Debug)]
struct Particle {
    x: f64,
    y: f64,
    prev_x: f64,
    prev_y: f64,
    vx: f64,
    vy: f64,
    r: f64,
}

impl Particle {
    fn new(x: f64, y: f64, vx: f64, vy: f64, r: f64) -> Self {
        Self {
            x,
            y,
            prev_x: x,
            prev_y: y,
            vx,
            vy,
            r,
        }
    }

    fn move_(&mut self) {
        self.prev_x = self.x;
        self.prev_y = self.y;
        self.x += self.vx * TIMESTEP;
        self.y += self.vy * TIMESTEP;
    }

    fn apply_acceleration(&mut self, ax: f64, ay: f64) {
        self.vx += ax * TIMESTEP;
        self.vy += ay * TIMESTEP;
    }

    fn check_edges(&mut self) -> i32 {
        if self.x <= (self.r - REF_W / 2.0) {
            self.vx *= -FRICTION;
            self.x = self.r - REF_W / 2.0 + NUDGE * TIMESTEP;
        }
        if self.x >= (REF_W / 2.0 - self.r) {
            self.vx *= -FRICTION;
            self.x = REF_W / 2.0 - self.r - NUDGE * TIMESTEP;
        }
        if self.y <= (self.r + REF_U) {
            self.vy *= -FRICTION;
            self.y = self.r + REF_U + NUDGE * TIMESTEP;
            return if self.x <= 0.0 { -1 } else { 1 };
        }
        if self.y >= (REF_H - self.r) {
            self.vy *= -FRICTION;
            self.y = REF_H - self.r - NUDGE * TIMESTEP;
        }
        if (self.x <= (REF_WALL_WIDTH / 2.0 + self.r))
            && (self.prev_x > (REF_WALL_WIDTH / 2.0 + self.r))
            && (self.y <= REF_WALL_HEIGHT)
        {
            self.vx *= -FRICTION;
            self.x = REF_WALL_WIDTH / 2.0 + self.r + NUDGE * TIMESTEP;
        }
        if (self.x >= (-REF_WALL_WIDTH / 2.0 - self.r))
            && (self.prev_x < (-REF_WALL_WIDTH / 2.0 - self.r))
            && (self.y <= REF_WALL_HEIGHT)
        {
            self.vx *= -FRICTION;
            self.x = -REF_WALL_WIDTH / 2.0 - self.r - NUDGE * TIMESTEP;
        }
        0
    }

    fn get_dist2(&self, p: (f64, f64)) -> f64 {
        let dy = p.1 - self.y;
        let dx = p.0 - self.x;
        dx * dx + dy * dy
    }

    fn is_colliding(&self, p: (f64, f64), pr: f64) -> bool {
        let r = self.r + pr;
        r * r > self.get_dist2(p)
    }

    fn bounce(&mut self, p: (f64, f64), pv: (f64, f64), pr: f64) {
        let mut abx = self.x - p.0;
        let mut aby = self.y - p.1;
        let norm = (abx * abx + aby * aby).sqrt();
        abx /= norm;
        aby /= norm;
        let nx = abx;
        let ny = aby;
        abx *= NUDGE;
        aby *= NUDGE;
        while self.is_colliding(p, pr) {
            self.x += abx;
            self.y += aby;
        }
        let mut ux = self.vx - pv.0;
        let mut uy = self.vy - pv.1;
        let un = ux * nx + uy * ny;
        let reflect_x = nx * (un * 2.0);
        let reflect_y = ny * (un * 2.0);
        ux -= reflect_x;
        uy -= reflect_y;
        self.vx = ux + pv.0;
        self.vy = uy + pv.1;
    }

    fn limit_speed(&mut self, min_speed: f64, max_speed: f64) {
        let mag2 = self.vx * self.vx + self.vy * self.vy;
        if mag2 > (max_speed * max_speed) {
            let mag = mag2.sqrt();
            self.vx /= mag;
            self.vy /= mag;
            self.vx *= max_speed;
            self.vy *= max_speed;
        }
        if mag2 < (min_speed * min_speed) {
            let mag = mag2.sqrt();
            self.vx /= mag;
            self.vy /= mag;
            self.vx *= min_speed;
            self.vy *= min_speed;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Agent {
    dir: f64,
    x: f64,
    y: f64,
    r: f64,
    vx: f64,
    vy: f64,
    desired_vx: f64,
    desired_vy: f64,
}

impl Agent {
    fn new(dir: f64, body: Body) -> Self {
        Self {
            dir,
            x: body.x,
            y: body.y,
            r: 1.5,
            vx: body.vx,
            vy: body.vy,
            desired_vx: 0.0,
            desired_vy: 0.0,
        }
    }

    fn set_action(&mut self, action: [u8; 3]) {
        let forward = action[0] > 0;
        let backward = action[1] > 0;
        let jump = action[2] > 0;
        self.desired_vx = 0.0;
        self.desired_vy = 0.0;
        if forward && !backward {
            self.desired_vx = -PLAYER_SPEED_X;
        }
        if backward && !forward {
            self.desired_vx = PLAYER_SPEED_X;
        }
        if jump {
            self.desired_vy = PLAYER_SPEED_Y;
        }
    }

    fn move_(&mut self) {
        self.x += self.vx * TIMESTEP;
        self.y += self.vy * TIMESTEP;
    }

    fn update(&mut self) {
        self.vy += GRAVITY * TIMESTEP;
        if self.y <= REF_U + NUDGE * TIMESTEP {
            self.vy = self.desired_vy;
        }
        self.vx = self.desired_vx * self.dir;
        self.move_();
        if self.y <= REF_U {
            self.y = REF_U;
            self.vy = 0.0;
        }
        if self.x * self.dir <= (REF_WALL_WIDTH / 2.0 + self.r) {
            self.vx = 0.0;
            self.x = self.dir * (REF_WALL_WIDTH / 2.0 + self.r);
        }
        if self.x * self.dir >= (REF_W / 2.0 - self.r) {
            self.vx = 0.0;
            self.x = self.dir * (REF_W / 2.0 - self.r);
        }
    }

    fn body(&self) -> Body {
        Body {
            x: self.x,
            y: self.y,
            vx: self.vx,
            vy: self.vy,
        }
    }
}

/// `Game.step` from a published state: the bodies after the step, the (negated) result and the
/// number of player bounces.
fn python_step(
    state: &VolleyballState,
    action: usize,
    other: usize,
) -> (Body, Body, Body, i32, usize) {
    let mut agent_left = Agent::new(-1.0, state.opponent);
    let mut agent_right = Agent::new(1.0, state.agent);
    let b = state.ball;
    let mut ball = Particle::new(b.x, b.y, b.vx, b.vy, 0.5);
    let fence_stub = Particle::new(0.0, REF_WALL_HEIGHT, 0.0, 0.0, REF_WALL_WIDTH / 2.0);
    agent_left.set_action(ACTION_TABLE[other]);
    agent_right.set_action(ACTION_TABLE[action]);
    agent_left.update();
    agent_right.update();
    // DelayScreen.status(): the ball moves once the delay has run out.
    if state.serve_delay == 0 {
        ball.apply_acceleration(0.0, GRAVITY);
        ball.limit_speed(0.0, MAX_BALL_SPEED);
        ball.move_();
    }
    let mut bounces = 0;
    for agent in [agent_left, agent_right] {
        if ball.is_colliding((agent.x, agent.y), agent.r) {
            bounces += 1;
            ball.bounce((agent.x, agent.y), (agent.vx, agent.vy), agent.r);
        }
    }
    if ball.is_colliding((fence_stub.x, fence_stub.y), fence_stub.r) {
        ball.bounce((fence_stub.x, fence_stub.y), (0.0, 0.0), fence_stub.r);
    }
    let result = -ball.check_edges();
    let ball = Body {
        x: ball.x,
        y: ball.y,
        vx: ball.vx,
        vy: ball.vy,
    };
    (agent_left.body(), agent_right.body(), ball, result, bounces)
}

/// `Agent.updateState` then `RelativeState.getObservation` for the side facing `dir`.
fn python_observation(own: Body, ball: Body, other: Body, dir: f64) -> Vec<f64> {
    [
        own.x * dir,
        own.y,
        own.vx * dir,
        own.vy,
        ball.x * dir,
        ball.y,
        ball.vx * dir,
        ball.vy,
        other.x * -dir,
        other.y,
        other.vx * -dir,
        other.vy,
    ]
    .iter()
    .map(|value| value / 10.0)
    .collect()
}

fn narrowed(values: &[f64]) -> Vec<f32> {
    values.iter().map(|value| *value as f32).collect()
}

#[test]
fn every_transition_matches_the_transcribed_python_game_loop() {
    let params = VolleyballParams {
        survival_bonus: 0.01,
        opponent_noise: 0.3,
        ..VolleyballParams::default()
    };
    let (mut points, mut contacts, mut checked) = (0, 0, 0);
    for seed in 0..6 {
        let mut env = VolleyballEnv::new(
            VolleyballConfig::default()
                .with_seed(seed)
                .with_params(params),
        )
        .expect("environment");
        let reset = env.reset().expect("reset");
        let state = env.state().expect("state");
        assert_eq!((state.ball.x, state.ball.y), (0.0, 12.0));
        assert_eq!(state.serve_delay, 30);
        assert_eq!(
            super::values(&reset.observation),
            narrowed(&python_observation(
                state.agent,
                state.ball,
                state.opponent,
                1.0
            ))
        );
        let mut mix = Mix(seed + 11);
        let mut before = state;
        for _ in 0..3_000 {
            // Half random buttons, half chasing the ball (forward is towards -x on this side).
            let action = if mix.below(2) == 0 {
                mix.below(6)
            } else {
                let close = (before.ball.x - before.agent.x).abs() < 3.0;
                match (before.ball.x < before.agent.x, close) {
                    (true, false) => 1,
                    (true, true) => 2,
                    (false, true) => 4,
                    (false, false) => 5,
                }
            };
            let step = env
                .step(VolleyballEnv::action(vec![action]).expect("action"))
                .expect("step");
            let after = env.state().expect("state");
            let other = usize::try_from(super::int(&step.info, "opponent_action")).expect("action");
            let (left, right, ball, result, bounces) = python_step(&before, action, other);
            assert_eq!((after.opponent, after.agent), (left, right), "players");
            contacts += bounces;
            assert_eq!(
                f64::from(step.reward),
                f64::from((f64::from(result) + params.survival_bonus) as f32)
            );
            if result == 0 {
                assert_eq!(after.ball, ball, "ball");
                assert_eq!(after.serve_delay, before.serve_delay.saturating_sub(1));
                assert_eq!(
                    (after.lives, after.opponent_lives),
                    (before.lives, before.opponent_lives)
                );
            } else {
                points += 1;
                // A new match: the ball held at the serve spot with a fresh release velocity.
                assert_eq!((after.ball.x, after.ball.y), (0.0, 12.0));
                assert!((-20.0..20.0).contains(&after.ball.vx));
                assert!((10.0..25.0).contains(&after.ball.vy));
                assert_eq!(after.serve_delay, 30);
                let (lost, won) = if result > 0 { (0, 1) } else { (1, 0) };
                assert_eq!(after.lives, before.lives - lost);
                assert_eq!(after.opponent_lives, before.opponent_lives - won);
            }
            assert_eq!(
                super::values(&step.observation),
                narrowed(&python_observation(
                    after.agent,
                    after.ball,
                    after.opponent,
                    1.0
                ))
            );
            assert_eq!(
                super::floats(&step.info, "opponent_observation"),
                python_observation(after.opponent, after.ball, after.agent, -1.0)
                    .iter()
                    .map(|value| f64::from(*value as f32))
                    .collect::<Vec<_>>()
            );
            assert_eq!(super::int(&step.info, "lives"), i64::from(after.lives));
            checked += 1;
            before = after;
            if step.terminated {
                assert!(after.lives == 0 || after.opponent_lives == 0);
                break;
            }
            assert!(after.lives > 0 && after.opponent_lives > 0);
        }
    }
    assert!(points >= 20, "only {points} points");
    assert!(contacts >= 60, "only {contacts} contacts");
    assert!(checked > 2_000, "only {checked} transitions");
}

#[test]
fn a_random_agent_loses_to_the_scripted_opponent() {
    let mut total = 0.0;
    for seed in 0..4 {
        let mut env =
            VolleyballEnv::new(VolleyballConfig::default().with_seed(seed)).expect("environment");
        env.reset().expect("reset");
        let mut mix = Mix(seed);
        for _ in 0..3_000 {
            let step = env
                .step(VolleyballEnv::action(vec![mix.below(6)]).expect("action"))
                .expect("step");
            total += f64::from(step.reward);
            if step.terminated {
                break;
            }
        }
    }
    assert!(total / 4.0 < -4.0, "random agent mean {}", total / 4.0);
}

#[test]
fn pinned_positions_must_keep_each_player_on_its_side() {
    let state = VolleyballState {
        agent: Body {
            x: 12.0,
            y: 1.5,
            vx: 0.0,
            vy: 0.0,
        },
        opponent: Body {
            x: -12.0,
            y: 1.5,
            vx: 0.0,
            vy: 0.0,
        },
        ball: Body {
            x: 3.0,
            y: 8.0,
            vx: -4.0,
            vy: 0.0,
        },
        serve_delay: 0,
        lives: 2,
        opponent_lives: 5,
        opponent_action: 0,
    };
    let mut env = VolleyballEnv::new(VolleyballConfig::default().with_initial_state(state))
        .expect("a pinned position");
    env.reset().expect("reset");
    assert_eq!(env.state().map(|state| state.lives), Some(2));
    for broken in [
        VolleyballState {
            agent: Body {
                x: -5.0,
                ..state.agent
            },
            ..state
        },
        VolleyballState {
            ball: Body {
                y: 1.0,
                ..state.ball
            },
            ..state
        },
        VolleyballState { lives: 0, ..state },
        VolleyballState { lives: 6, ..state },
        VolleyballState {
            serve_delay: 31,
            ..state
        },
    ] {
        assert!(
            VolleyballEnv::new(VolleyballConfig::default().with_initial_state(broken)).is_err(),
            "{broken:?}"
        );
    }
}
