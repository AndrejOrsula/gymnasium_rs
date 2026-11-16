//! Observation-only heuristics for the additional catalog families.

use super::Parameter;
use crate::legal::LegalActions;

pub(super) fn schema(env: &str) -> Option<&'static [Parameter]> {
    match env {
        "tsp" => Some(&[Parameter {
            name: "horizontal_weight",
            label: "Horizontal distance weight",
            description: "Weight of horizontal distance when choosing the next city.",
            default: 1.0,
            min: 0.5,
            max: 2.0,
            step: 0.1,
        }]),
        "fourinarow" => Some(&[Parameter {
            name: "preferred_column",
            label: "Preferred column",
            description: "Preferred column (zero-based) when no win or block is available.",
            default: 3.0,
            min: 0.0,
            max: 6.0,
            step: 1.0,
        }]),
        "hiddenlander" => Some(&[Parameter {
            name: "descent_gain",
            label: "Descent velocity gain",
            description: "Correct vertical speed using the observed height and velocity.",
            default: 2.0,
            min: 1.0,
            max: 4.0,
            step: 0.1,
        }]),
        "shepherd" => Some(&[Parameter {
            name: "stand_off",
            label: "Dog stand-off distance",
            description: "Distance behind the furthest unpenned sheep, in field units.",
            default: 2.0,
            min: 1.0,
            max: 4.0,
            step: 0.1,
        }]),
        "maze" => Some(&[Parameter {
            name: "clearance",
            label: "Forward clearance",
            description: "Turn away from walls closer than this image-derived tile distance.",
            default: 0.65,
            min: 0.4,
            max: 1.0,
            step: 0.05,
        }]),
        "wildfire" => Some(&[Parameter {
            name: "safety_radius",
            label: "Fire safety radius",
            description: "Clear fresh fuel only this many cells away from visible fire.",
            default: 3.0,
            min: 2.0,
            max: 8.0,
            step: 1.0,
        }]),
        _ => None,
    }
}

pub(super) fn act(env: &str, obs: &[f32], values: &[f32], action: &mut Vec<f32>) -> bool {
    if env == "wildfire" && obs.len() == 3072 {
        action.push(super::pixels::wildfire(obs, values[0] as usize));
        return true;
    }
    if env == "shepherd" && obs.len() == 103 {
        shepherd(obs, values[0], action);
        return true;
    }
    if env == "hiddenlander" && obs.len() == 7 {
        hidden_lander(obs, values[0], action);
        return true;
    }
    if env == "fourinarow" && obs.len() == 91 {
        return four_in_a_row(obs, values[0] as usize, action);
    }
    if env != "tsp" || obs.len() != 100 {
        return false;
    }
    let Some(legal) = LegalActions::from_observation(env, obs) else {
        return false;
    };
    let Some(current) = obs[60..80].iter().position(|value| *value > 0.5) else {
        return false;
    };
    let next = legal.iter(20).min_by(|a, b| {
        let distance = |city: usize| {
            values[0] * (obs[city] - obs[current]).powi(2)
                + (obs[20 + city] - obs[20 + current]).powi(2)
        };
        distance(*a).total_cmp(&distance(*b))
    });
    if let Some(next) = next {
        action.push(next as f32);
        true
    } else {
        false
    }
}

fn four_in_a_row(obs: &[f32], preferred: usize, action: &mut Vec<f32>) -> bool {
    let Some(legal) = LegalActions::from_observation("fourinarow", obs) else {
        return false;
    };
    let landing = |column: usize| {
        (0..6)
            .rev()
            .map(|row| row * 7 + column)
            .find(|cell| obs[*cell] < 0.5 && obs[42 + *cell] < 0.5)
    };
    let wins = |column: usize, offset: usize| {
        let Some(cell) = landing(column) else {
            return false;
        };
        let row = i32::try_from(cell / 7).expect("board has six rows");
        let col = i32::try_from(column).expect("board has seven columns");
        [(1, 0), (0, 1), (1, 1), (1, -1)].iter().any(|&(dr, dc)| {
            let count = |sign: i32| {
                (1..4)
                    .take_while(|distance| {
                        let r = row + sign * dr * distance;
                        let c = col + sign * dc * distance;
                        (0..6).contains(&r)
                            && (0..7).contains(&c)
                            && obs[offset + (r * 7 + c) as usize] > 0.5
                    })
                    .count()
            };
            1 + count(1) + count(-1) >= 4
        })
    };
    let choice = legal
        .iter(7)
        .find(|column| wins(*column, 0))
        .or_else(|| legal.iter(7).find(|column| wins(*column, 42)))
        .or_else(|| {
            legal
                .iter(7)
                .min_by_key(|column| column.abs_diff(preferred))
        });
    if let Some(choice) = choice {
        action.push(choice as f32);
        true
    } else {
        false
    }
}

fn hidden_lander(obs: &[f32], descent_gain: f32, action: &mut Vec<f32>) {
    let x = 15.0 * obs[0];
    let height = 10.0 * (obs[1] + 1.0);
    let vx = 5.0 * obs[2];
    let vy = 5.0 * obs[3];
    let angle = obs[4].atan2(obs[5]);
    let spin = 5.0 * obs[6];
    // Positive tilt accelerates left. Aim into the offset and damp horizontal drift.
    let target_angle = (0.22 * x + 0.65 * vx).clamp(-0.5, 0.5);
    let torque = (6.0 * (target_angle - angle) - 3.0 * spin).clamp(-1.0, 1.0);
    let target_vy = -0.5 - (0.2 * height).clamp(0.0, 1.0);
    // Nominal gravity and thrust, with velocity feedback compensating the hidden factors.
    let throttle =
        ((2.0 + descent_gain * (target_vy - vy)) / (5.4 * angle.cos().max(0.5))).clamp(0.0, 1.0);
    action.extend([2.0 * throttle - 1.0, torque]);
}

fn shepherd(obs: &[f32], stand_off: f32, action: &mut Vec<f32>) {
    let distance = |sheep: &&[f32; 2]| (sheep[0] - obs[4]).hypot(sheep[1] - obs[5]);
    // Sheep inside the visible pen are already penned; the observation exposes no flags.
    let target = obs[6..102]
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|sheep| distance(sheep) > 0.25)
        .max_by(|a, b| distance(a).total_cmp(&distance(b)));
    let Some(sheep) = target else {
        action.extend([0.0, 0.0]);
        return;
    };
    let dx = sheep[0] - obs[4];
    let dy = sheep[1] - obs[5];
    let length = dx.hypot(dy).max(0.001);
    let x = sheep[0] + 0.1 * stand_off * dx / length;
    let y = sheep[1] + 0.1 * stand_off * dy / length;
    action.extend([
        ((x - obs[0]) * 20.0).clamp(-1.0, 1.0),
        ((y - obs[1]) * 20.0).clamp(-1.0, 1.0),
    ]);
}
