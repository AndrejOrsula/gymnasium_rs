//! The paddle-ball row through its public step: lossless wall reflections, flat and angled
//! returns that speed the ball up, missed balls, serves towards the conceding side, the match's
//! end, and random-play invariants.

use gymnasium_core::{Env, StepReturn};
use gymnasium_envs::{Body, PaddleBallConfig, PaddleBallEnv, PaddleBallParams, PaddleBallState};

use super::Mix;

const DT: f64 = 1.0 / 30.0;
/// The ball centre's `x` at contact with the agent's paddle face: `0.92 - 0.015 - 0.02`.
const FACE: f64 = 0.92 - 0.015 - 0.02;
/// The ball centre's `|y|` at contact with a wall.
const WALL: f64 = 0.75 - 0.02;
const HOLD: usize = 0;
const UP: usize = 1;
const DOWN: usize = 2;

fn rally(ball: Body) -> PaddleBallState {
    PaddleBallState {
        ball,
        paddle: 0.0,
        paddle_velocity: 0.0,
        opponent: 0.0,
        opponent_velocity: 0.0,
        serve_delay: 0,
        score: 0,
        opponent_score: 0,
        opponent_aim: 0.0,
        hit: false,
    }
}

fn pinned(state: PaddleBallState) -> PaddleBallEnv {
    let mut env = PaddleBallEnv::new(
        PaddleBallConfig::default()
            .with_seed(9)
            .with_initial_state(state),
    )
    .expect("a pinned court");
    env.reset().expect("reset");
    env
}

fn step(env: &mut PaddleBallEnv, action: usize) -> StepReturn<PaddleBallEnv> {
    env.step(PaddleBallEnv::action(vec![action]).expect("action"))
        .expect("step")
}

fn speed(body: Body) -> f64 {
    (body.vx * body.vx + body.vy * body.vy).sqrt()
}

#[test]
fn a_wall_reflects_the_ball_without_loss() {
    let ball = Body {
        x: 0.0,
        y: 0.7,
        vx: 0.5,
        vy: 1.0,
    };
    let mut env = pinned(rally(ball));
    step(&mut env, HOLD);
    let after = env.state().expect("state").ball;
    let to_wall = (WALL - ball.y) / ball.vy;
    let expected_y = WALL - ball.vy * (DT - to_wall);
    assert!((after.y - expected_y).abs() < 1e-12, "{after:?}");
    assert!((after.x - ball.vx * DT).abs() < 1e-12);
    assert_eq!((after.vx, after.vy), (0.5, -1.0));
}

#[test]
fn a_centre_return_is_flat_and_a_tip_return_steep_both_faster() {
    let params = PaddleBallParams::default();
    let reach = params.paddle_half_height + 0.02;
    for (offset, slope) in [
        (0.0, 0.0),
        (reach, 3.0_f64.sqrt()),
        (-reach, -3.0_f64.sqrt()),
    ] {
        let ball = Body {
            x: FACE - 0.01,
            y: 0.0,
            vx: 1.0,
            vy: 0.3,
        };
        let contact_y = ball.y + ball.vy * 0.01;
        let mut env = pinned(PaddleBallState {
            paddle: contact_y - offset,
            ..rally(ball)
        });
        let result = step(&mut env, HOLD);
        let after = env.state().expect("state");
        assert!(super::flag(&result.info, "hit"));
        assert!(after.ball.vx < 0.0);
        assert!((speed(after.ball) - speed(ball) * params.speed_up).abs() < 1e-12);
        assert!(
            (after.ball.vy / -after.ball.vx - slope).abs() < 1e-9,
            "offset {offset}: {:?}",
            after.ball
        );
        assert_eq!(result.reward, 0.0);
    }
}

#[test]
fn a_missed_ball_scores_for_the_opponent_and_is_served_back_at_the_agent() {
    let params = PaddleBallParams::default();
    let mut env = pinned(PaddleBallState {
        paddle: -0.5,
        ..rally(Body {
            x: 0.95,
            y: 0.5,
            vx: 2.0,
            vy: 0.0,
        })
    });
    let result = step(&mut env, HOLD);
    let after = env.state().expect("state");
    assert_eq!(result.reward, -1.0);
    assert_eq!((after.score, after.opponent_score), (0, 1));
    assert_eq!(after.ball.x, 0.0);
    assert!(after.ball.y.abs() <= 0.3);
    assert!(after.ball.vx > 0.0);
    assert!((speed(after.ball) - params.serve_speed).abs() < 1e-12);
    assert!((after.ball.vy / after.ball.vx).abs() <= 0.5);
    assert_eq!(after.serve_delay, 15);
    // The held ball does not move while the serve counts down.
    let held = after.ball;
    step(&mut env, UP);
    assert_eq!(env.state().expect("state").ball, held);
}

#[test]
fn the_match_ends_at_points_to_win_and_then_absorbs() {
    let mut env = pinned(PaddleBallState {
        paddle: -0.5,
        opponent_score: 10,
        score: 4,
        ..rally(Body {
            x: 0.95,
            y: 0.5,
            vx: 2.0,
            vy: 0.0,
        })
    });
    let result = step(&mut env, HOLD);
    assert!(result.terminated);
    assert_eq!(result.reward, -1.0);
    let finished = env.state();
    let again = step(&mut env, DOWN);
    assert!(again.terminated);
    assert_eq!(again.reward, 0.0);
    assert_eq!(env.state(), finished);
}

#[test]
fn random_play_keeps_the_court_invariants_and_a_tracker_outplays_it() {
    let params = PaddleBallParams::default();
    let limit = 0.75 - params.paddle_half_height;
    let mut returns = [0.0_f64; 2];
    for (policy, total) in returns.iter_mut().enumerate() {
        for seed in 0..3 {
            let mut env = PaddleBallEnv::new(PaddleBallConfig::default().with_seed(seed))
                .expect("environment");
            env.reset().expect("reset");
            let mut mix = Mix(seed + 17);
            for _ in 0..4_000 {
                let state = env.state().expect("state");
                let action = if policy == 0 {
                    mix.below(3)
                } else {
                    let gap = state.ball.y - state.paddle;
                    if gap > 0.02 {
                        UP
                    } else if gap < -0.02 {
                        DOWN
                    } else {
                        HOLD
                    }
                };
                let result = step(&mut env, action);
                let after = env.state().expect("state");
                assert!(
                    super::values(&result.observation)
                        .iter()
                        .all(|v| v.abs() <= 1.0)
                );
                assert!(after.paddle.abs() <= limit && after.opponent.abs() <= limit);
                assert!(after.ball.y.abs() <= WALL + 1e-12);
                assert!(speed(after.ball) <= params.max_ball_speed + 1e-9);
                // Between serves and returns the speed is constant: walls are lossless.
                if !super::flag(&result.info, "hit")
                    && result.reward == 0.0
                    && after.ball.vx.signum() == state.ball.vx.signum()
                {
                    assert!((speed(after.ball) - speed(state.ball)).abs() < 1e-9);
                }
                *total += f64::from(result.reward);
                if result.terminated {
                    assert!(after.score == 11 || after.opponent_score == 11);
                    break;
                }
            }
        }
    }
    let [random, tracker] = returns;
    assert!(random / 3.0 < -9.0, "random mean {}", random / 3.0);
    assert!(
        tracker > random + 15.0,
        "tracker {tracker} vs random {random}"
    );
}
