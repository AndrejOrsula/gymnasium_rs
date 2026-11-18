//! The air-hockey row through its public step: the closed-form friction glide, end-wall and goal
//! rules, serves to the conceding side, possession fouls, and the halves' confinement.

use gymnasium_core::{Env, StepReturn};
use gymnasium_envs::{AirHockeyConfig, AirHockeyEnv, AirHockeyParams, AirHockeyState, Body};

use super::Mix;

const SUBSTEP: f64 = 1.0 / 120.0;

fn at(x: f64, y: f64, vx: f64, vy: f64) -> Body {
    Body { x, y, vx, vy }
}

fn home() -> AirHockeyState {
    AirHockeyState {
        mallet: at(0.8, 0.0, 0.0, 0.0),
        opponent: at(-0.8, 0.0, 0.0, 0.0),
        puck: at(0.3, 0.2, 0.9, -0.3),
        possession: 0,
        score: 0,
        opponent_score: 0,
        touched: false,
    }
}

fn pinned(state: AirHockeyState) -> AirHockeyEnv {
    let mut env = AirHockeyEnv::new(
        AirHockeyConfig::default()
            .with_seed(5)
            .with_initial_state(state),
    )
    .expect("a pinned table");
    env.reset().expect("reset");
    env
}

fn idle(env: &mut AirHockeyEnv) -> StepReturn<AirHockeyEnv> {
    env.step(AirHockeyEnv::action(vec![0.0, 0.0]).expect("action"))
        .expect("step")
}

#[test]
fn a_free_puck_glides_by_the_friction_law() {
    let params = AirHockeyParams::default();
    let start = home();
    let mut env = pinned(start);
    let step = idle(&mut env);
    let after = env.state().expect("state");
    let keep = 1.0 - params.puck_friction * SUBSTEP;
    // Four substeps: v_k = v keep^k, and the puck moves h v_k after each decay.
    let travel = SUBSTEP * (keep + keep.powi(2) + keep.powi(3) + keep.powi(4));
    let expected = at(
        start.puck.x + start.puck.vx * travel,
        start.puck.y + start.puck.vy * travel,
        start.puck.vx * keep.powi(4),
        start.puck.vy * keep.powi(4),
    );
    for (got, want) in [
        (after.puck.x, expected.x),
        (after.puck.y, expected.y),
        (after.puck.vx, expected.vx),
        (after.puck.vy, expected.vy),
    ] {
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    }
    assert_eq!(
        after.mallet, start.mallet,
        "an idle mallet at rest stays put"
    );
    assert_eq!(step.reward, 0.0);
    assert!(!super::flag(&step.info, "touched"));
    assert_eq!(after.possession, 1);
}

#[test]
fn an_end_wall_outside_the_mouth_returns_the_restitution_share() {
    let params = AirHockeyParams::default();
    let mut env = pinned(AirHockeyState {
        puck: at(0.95, 0.35, 2.0, 0.0),
        ..home()
    });
    idle(&mut env);
    let after = env.state().expect("state").puck;
    let keep = 1.0 - params.puck_friction * SUBSTEP;
    assert!(after.x < 0.97);
    let expected = -2.0 * keep.powi(4) * params.wall_restitution;
    assert!((after.vx - expected).abs() < 1e-12, "{after:?}");
}

#[test]
fn a_goal_scores_and_serves_the_conceding_side_at_rest() {
    for (puck, mallet, opponent, reward, scores, served_x) in [
        (
            at(0.97, 0.05, 3.0, 0.0),
            at(0.5, -0.4, 0.0, 0.0),
            at(-0.8, 0.0, 0.0, 0.0),
            -1.0,
            (0, 1),
            0.5,
        ),
        (
            at(-0.97, 0.05, -3.0, 0.0),
            at(0.8, 0.0, 0.0, 0.0),
            at(-0.5, 0.4, 0.0, 0.0),
            1.0,
            (1, 0),
            -0.5,
        ),
    ] {
        let mut env = pinned(AirHockeyState {
            puck,
            mallet,
            opponent,
            ..home()
        });
        let step = idle(&mut env);
        let after = env.state().expect("state");
        assert_eq!(step.reward, reward);
        assert_eq!((after.score, after.opponent_score), scores);
        assert_eq!(
            (
                super::int(&step.info, "score"),
                super::int(&step.info, "opponent_score")
            ),
            (i64::from(scores.0), i64::from(scores.1))
        );
        assert_eq!(
            (after.puck.x, after.puck.vx, after.puck.vy),
            (served_x, 0.0, 0.0)
        );
        assert!(after.puck.y.abs() <= 0.25);
        assert_eq!(
            (after.mallet, after.opponent),
            (at(0.8, 0.0, 0.0, 0.0), at(-0.8, 0.0, 0.0, 0.0))
        );
        assert_eq!(after.possession, 0);
        assert!(!step.terminated);
    }
}

#[test]
fn a_possession_foul_serves_the_puck_to_the_other_side() {
    let params = AirHockeyParams::default();
    let limit = (params.possession_limit * 30.0).round() as u32;
    let mut env = pinned(AirHockeyState {
        puck: at(0.4, 0.3, 0.0, 0.0),
        possession: limit - 1,
        ..home()
    });
    let step = idle(&mut env);
    let after = env.state().expect("state");
    assert_eq!(step.reward, 0.0);
    assert_eq!((after.score, after.opponent_score), (0, 0));
    assert_eq!(
        (after.puck.x, after.puck.vx, after.puck.vy),
        (-0.5, 0.0, 0.0)
    );
    assert_eq!(after.possession, 0);
}

#[test]
fn the_match_ends_at_points_to_win_and_then_absorbs() {
    let mut env = pinned(AirHockeyState {
        puck: at(-0.97, 0.05, -3.0, 0.0),
        opponent: at(-0.5, 0.4, 0.0, 0.0),
        score: 6,
        opponent_score: 3,
        ..home()
    });
    let step = idle(&mut env);
    assert!(step.terminated);
    assert_eq!(step.reward, 1.0);
    let finished = env.state().expect("state");
    let again = idle(&mut env);
    assert!(again.terminated);
    assert_eq!(again.reward, 0.0);
    assert_eq!(env.state(), Some(finished));
}

#[test]
fn random_play_keeps_every_body_in_bounds_and_scores_add_up() {
    let params = AirHockeyParams::default();
    let mut matches_won_by_opponent = 0;
    for seed in 0..4 {
        let mut env =
            AirHockeyEnv::new(AirHockeyConfig::default().with_seed(seed)).expect("environment");
        env.reset().expect("reset");
        let mut mix = Mix(seed + 3);
        let mut total = 0.0;
        for _ in 0..3_600 {
            let step = env
                .step(AirHockeyEnv::action(vec![mix.signed(), mix.signed()]).expect("action"))
                .expect("step");
            let state = env.state().expect("state");
            assert!(
                super::values(&step.observation)
                    .iter()
                    .all(|v| v.abs() <= 1.0)
            );
            for (body, dir) in [(state.mallet, 1.0), (state.opponent, -1.0)] {
                assert!((0.05..=0.95).contains(&(body.x * dir)), "{body:?}");
                assert!(body.y.abs() <= 0.45 + 1e-12, "{body:?}");
                assert!(
                    (body.vx * body.vx + body.vy * body.vy).sqrt() <= params.mallet_speed + 1e-9
                );
            }
            assert!(state.puck.x.abs() < 1.0 && state.puck.y.abs() <= 0.47 + 1e-12);
            assert!([-1.0, 0.0, 1.0].contains(&step.reward));
            total += f64::from(step.reward);
            assert_eq!(
                total,
                f64::from(state.score) - f64::from(state.opponent_score)
            );
            if step.terminated {
                assert!(state.score == 7 || state.opponent_score == 7);
                matches_won_by_opponent += u32::from(state.opponent_score == 7);
                break;
            }
        }
    }
    assert!(matches_won_by_opponent >= 3, "{matches_won_by_opponent}");
}
