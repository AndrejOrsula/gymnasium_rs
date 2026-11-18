//! The shepherd and hidden-lander rows through their public step: a scripted herder pens sheep
//! that an idle dog never does, the reward sums to the penned fraction, and a PD controller that
//! never sees the hidden factors lands most episodes while free fall always crashes.

use gymnasium_core::Env;
use gymnasium_envs::device_tasks::{hidden_lander, shepherd};
use gymnasium_envs::{
    HiddenLanderConfig, HiddenLanderEnv, HiddenLanderState, ShepherdConfig, ShepherdEnv,
    ShepherdState,
};
use std::f32::consts::{PI, TAU};

/// Herd from behind: stand on the far side of the flock's free centroid from the pen and walk
/// towards the pen, sweeping wide of stragglers.
fn herd(row: &[f32]) -> [f32; 2] {
    use shepherd::{DOG_X, DOG_Y, FLOCK, PEN_X, PEN_Y, SHEEP, SHEEP_WIDTH};
    let (mut cx, mut cy, mut free) = (0.0_f32, 0.0_f32, 0.0_f32);
    for s in 0..SHEEP {
        let base = FLOCK + s * SHEEP_WIDTH;
        if row[base + 4] < 0.5 {
            cx += row[base];
            cy += row[base + 1];
            free += 1.0;
        }
    }
    if free == 0.0 {
        return [0.0, 0.0];
    }
    let (cx, cy) = (cx / free, cy / free);
    // The free sheep farthest from the centroid sets how far behind to stand.
    let (px, py) = (row[PEN_X] - cx, row[PEN_Y] - cy);
    let norm = (px * px + py * py).sqrt().max(1e-3);
    let (ux, uy) = (px / norm, py / norm);
    let (gx, gy) = (cx - 4.0 * ux, cy - 4.0 * uy);
    let (dx, dy) = (gx - row[DOG_X], gy - row[DOG_Y]);
    let distance = (dx * dx + dy * dy).sqrt().max(1e-3);
    if distance > 1.0 {
        // Circle round the flock rather than through it.
        let (ox, oy) = (row[DOG_X] - cx, row[DOG_Y] - cy);
        let through = ox * ux + oy * uy > -1.0 && (ox * ox + oy * oy).sqrt() < 4.5;
        if through {
            return [
                -uy.signum() * ux.abs().max(0.3),
                ux.signum() * uy.abs().max(0.3),
            ];
        }
        [dx / distance, dy / distance]
    } else {
        [ux * 0.6, uy * 0.6]
    }
}

#[test]
fn a_herding_dog_pens_sheep_that_an_idle_dog_never_does() {
    let (mut idle_penned, mut herded) = (0.0_f32, 0.0_f32);
    for key in [1_u32, 2, 3, 4, 5] {
        let config = || ShepherdConfig::default().with_initial_state(ShepherdState::spawned(key));
        let mut idle = ShepherdEnv::new(config()).expect("field");
        idle.reset().expect("reset");
        for _ in 0..300 {
            idle.step(ShepherdEnv::action(vec![0.0, 0.0]).expect("action"))
                .expect("step");
        }
        idle_penned += idle.state().expect("state").values[shepherd::PENNED];
        let mut env = ShepherdEnv::new(config()).expect("field");
        env.reset().expect("reset");
        let mut total = 0.0_f32;
        for _ in 0..600 {
            let row = env.state().expect("state").values;
            let step = env
                .step(ShepherdEnv::action(herd(&row).to_vec()).expect("action"))
                .expect("step");
            assert!(
                super::values(&step.observation)
                    .iter()
                    .all(|v| v.abs() <= 1.0)
            );
            total += step.reward;
            if step.terminated {
                break;
            }
        }
        let penned = env.state().expect("state").values[shepherd::PENNED];
        assert!((total - penned / shepherd::SHEEP as f32).abs() < 1e-5);
        herded += penned;
    }
    assert_eq!(idle_penned, 0.0);
    assert!(
        herded >= 5.0 * 10.0,
        "the scripted dog penned {herded} sheep over five episodes"
    );
}

/// Hover-and-descend PD control on the observation alone: steer the horizontal velocity towards
/// the pad through the tilt, and the descent rate through the throttle.
fn land(observation: &[f32]) -> [f32; 2] {
    let (offset, height) = (observation[0] * 15.0, (observation[1] + 1.0) * 10.0);
    let (vx, vy) = (observation[2] * 5.0, observation[3] * 5.0);
    let (sin, spin) = (observation[4], observation[6] * 5.0);
    let angle = sin.asin();
    let wanted_vx = (-0.4 * offset).clamp(-2.0, 2.0);
    let limit = if height < 1.5 { 0.25 } else { 0.6 };
    // A positive tilt accelerates towards -x.
    let target_angle = (1.0 * (vx - wanted_vx)).clamp(-limit, limit);
    let torque = (3.0 * (target_angle - angle) - 1.5 * spin).clamp(-1.0, 1.0);
    let wanted_vy = if offset.abs() > 2.0 {
        0.0
    } else {
        -(0.3 + 0.3 * height).min(2.0)
    };
    let throttle = (0.5 + 1.2 * (wanted_vy - vy)).clamp(0.0, 1.0);
    [throttle * 2.0 - 1.0, torque]
}

#[test]
fn a_pd_controller_lands_most_hidden_craft_and_free_fall_never_does() {
    let (mut landed, mut crashed_falling) = (0, 0);
    let keys: Vec<u32> = (0..20).map(|k| 1_000 + 37 * k).collect();
    for &key in &keys {
        let config =
            || HiddenLanderConfig::default().with_initial_state(HiddenLanderState::spawned(key));
        let mut env = HiddenLanderEnv::new(config()).expect("lander");
        let mut observation = super::values(&env.reset().expect("reset").observation);
        for _ in 0..500 {
            let step = env
                .step(HiddenLanderEnv::action(land(&observation).to_vec()).expect("action"))
                .expect("step");
            observation = super::values(&step.observation);
            if step.terminated {
                break;
            }
        }
        landed += usize::from(env.state().expect("state").values[hidden_lander::OUTCOME] > 0.5);
        let mut falling = HiddenLanderEnv::new(config()).expect("lander");
        falling.reset().expect("reset");
        for _ in 0..500 {
            let step = falling
                .step(HiddenLanderEnv::action(vec![-1.0, 0.0]).expect("action"))
                .expect("step");
            if step.terminated {
                crashed_falling += usize::from(step.reward < -0.5);
                break;
            }
        }
    }
    assert_eq!(crashed_falling, keys.len());
    assert!(
        landed * 2 >= keys.len(),
        "landed {landed} of {}",
        keys.len()
    );
}

#[test]
fn pinned_tilts_one_wrap_cannot_normalize_are_refused() {
    let pinned = |slot: usize, value: f32| {
        let mut state = HiddenLanderState::spawned(5);
        state.values[slot] = value;
        HiddenLanderEnv::new(HiddenLanderConfig::default().with_initial_state(state))
            .and_then(|mut env| env.reset().map(|_| ()))
    };
    let turns = |count: f32| count * TAU;
    assert!(pinned(hidden_lander::ANGLE, turns(2.0)).is_err());
    assert!(pinned(hidden_lander::ANGLE, -turns(2.0)).is_err());
    assert!(pinned(hidden_lander::SPIN, 1.0e6).is_err());
    assert!(pinned(hidden_lander::ANGLE, turns(1.0)).is_ok());

    // The bound spans tilt plus one step of spin: each term counts, and the limit itself is valid.
    let both = |angle: f32, spin: f32| {
        let mut state = HiddenLanderState::spawned(5);
        state.values[hidden_lander::ANGLE] = angle;
        state.values[hidden_lander::SPIN] = spin;
        HiddenLanderEnv::new(HiddenLanderConfig::default().with_initial_state(state))
            .and_then(|mut env| env.reset().map(|_| ()))
    };
    let limit = PI + TAU;
    assert!(both(limit, 0.0).is_ok());
    assert!(both(limit, 1.0).is_err());
    assert!(both(limit - 1.0, 1.0).is_ok());
}
