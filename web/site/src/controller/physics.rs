//! Parametric hand-written controllers for the native physics environments.
//!
//! These are bounded demonstrations, not optimal controllers. Coefficient order is part of the
//! editable-policy payload and must stay stable once wired into the controller.

use super::Parameter;

const SWING_UP: &[Parameter] = &[
    Parameter {
        name: "pump_gain",
        label: "Energy pump",
        description: "Force while adding swing energy.",
        default: 1.0,
        min: 0.1,
        max: 2.0,
        step: 0.05,
    },
    Parameter {
        name: "capture_cos",
        label: "Capture window",
        description: "Begin upright balance above this cosine.",
        default: 0.82,
        min: 0.5,
        max: 0.98,
        step: 0.01,
    },
    Parameter {
        name: "angle_gain",
        label: "Angle correction",
        description: "Force response to pole angle near upright.",
        default: 2.8,
        min: 0.2,
        max: 4.0,
        step: 0.1,
    },
    Parameter {
        name: "rate_gain",
        label: "Rate damping",
        description: "Force response to pole angular speed near upright.",
        default: 0.7,
        min: 0.05,
        max: 1.5,
        step: 0.05,
    },
    Parameter {
        name: "center_gain",
        label: "Cart centering",
        description: "Reduce cart drift during the balance phase.",
        default: 0.2,
        min: 0.0,
        max: 4.0,
        step: 0.1,
    },
];

const LANDER: &[Parameter] = &[
    Parameter {
        name: "lateral_position",
        label: "Lateral position",
        description: "Tilt toward the pad using horizontal offset.",
        default: 0.24,
        min: 0.05,
        max: 0.8,
        step: 0.02,
    },
    Parameter {
        name: "lateral_velocity",
        label: "Lateral braking",
        description: "Tilt against horizontal drift.",
        default: 0.42,
        min: 0.05,
        max: 1.2,
        step: 0.02,
    },
    Parameter {
        name: "attitude_gain",
        label: "Attitude correction",
        description: "Torque response to desired-angle error.",
        default: 1.8,
        min: 0.3,
        max: 4.0,
        step: 0.1,
    },
    Parameter {
        name: "spin_damping",
        label: "Spin damping",
        description: "Torque response against angular speed.",
        default: 0.65,
        min: 0.05,
        max: 2.0,
        step: 0.05,
    },
    Parameter {
        name: "landing_speed",
        label: "Landing speed",
        description: "Preferred vertical speed near the pad.",
        default: 0.75,
        min: 0.2,
        max: 1.5,
        step: 0.05,
    },
];

const REACHER: &[Parameter] = &[
    Parameter {
        name: "shoulder_gain",
        label: "Shoulder gain",
        description: "Shoulder response to inverse-kinematic angle error.",
        default: 3.0,
        min: 0.5,
        max: 8.0,
        step: 0.1,
    },
    Parameter {
        name: "elbow_gain",
        label: "Elbow gain",
        description: "Elbow response to inverse-kinematic angle error.",
        default: 3.5,
        min: 0.5,
        max: 8.0,
        step: 0.1,
    },
    Parameter {
        name: "shoulder_damping",
        label: "Shoulder damping",
        description: "Damping of shoulder angular velocity.",
        default: 0.9,
        min: 0.1,
        max: 3.0,
        step: 0.05,
    },
    Parameter {
        name: "elbow_damping",
        label: "Elbow damping",
        description: "Damping of elbow angular velocity.",
        default: 0.7,
        min: 0.1,
        max: 3.0,
        step: 0.05,
    },
    Parameter {
        name: "elbow_branch",
        label: "Elbow branch",
        description: "Choose the positive or negative inverse-kinematic bend.",
        default: 0.9,
        min: -1.0,
        max: 1.0,
        step: 0.1,
    },
];

const PUSHER: &[Parameter] = &[
    Parameter {
        name: "approach_gap",
        label: "Approach gap",
        description: "Stand this far behind the puck before pushing.",
        default: 0.1,
        min: 0.02,
        max: 0.8,
        step: 0.02,
    },
    Parameter {
        name: "position_gain",
        label: "Position gain",
        description: "Drive toward the approach or push point.",
        default: 1.7,
        min: 0.3,
        max: 5.0,
        step: 0.1,
    },
    Parameter {
        name: "velocity_damping",
        label: "Velocity damping",
        description: "Brake pusher motion near the selected point.",
        default: 1.3,
        min: 0.1,
        max: 4.0,
        step: 0.1,
    },
    Parameter {
        name: "push_distance",
        label: "Push distance",
        description: "How close to the puck before switching to a push.",
        default: 0.86,
        min: 0.72,
        max: 1.6,
        step: 0.02,
    },
];

// The classic elbow sign pump does not reach the suite's overhead target in its 10 s episode.
const SUITE_ACROBOT: &[Parameter] = &[
    Parameter {
        name: "energy_gain",
        label: "Energy pump",
        description: "Energy feedback through the actuated elbow.",
        default: 0.85,
        min: 0.05,
        max: 2.0,
        step: 0.05,
    },
    Parameter {
        name: "elbow_gain",
        label: "Elbow alignment",
        description: "Pull the elbow toward a straight arm while pumping.",
        default: 0.7,
        min: 0.5,
        max: 12.0,
        step: 0.1,
    },
    Parameter {
        name: "elbow_damping",
        label: "Elbow damping",
        description: "Brake the elbow's relative angular speed.",
        default: 0.2,
        min: 0.1,
        max: 4.0,
        step: 0.05,
    },
    Parameter {
        name: "target_energy",
        label: "Target energy",
        description: "Energy supplied to reach the upright capture region.",
        default: 19.25,
        min: 19.0,
        max: 30.0,
        step: 0.05,
    },
];

// InvertedPendulum's gear-100 cart needs continuous, relatively small forces.
const INVERTED_PENDULUM: &[Parameter] = &[
    Parameter {
        name: "position_gain",
        label: "Cart centering",
        description: "Cart feedback during upright balance.",
        default: 0.1,
        min: 0.0,
        max: 1.0,
        step: 0.01,
    },
    Parameter {
        name: "velocity_gain",
        label: "Cart velocity",
        description: "Cart velocity feedback during balance.",
        default: 0.2,
        min: 0.0,
        max: 2.0,
        step: 0.01,
    },
    Parameter {
        name: "angle_gain",
        label: "Pole angle",
        description: "Force toward the falling pole.",
        default: 2.8,
        min: 0.1,
        max: 10.0,
        step: 0.1,
    },
    Parameter {
        name: "rate_gain",
        label: "Pole rate",
        description: "Force response to pole angular speed.",
        default: 0.7,
        min: 0.01,
        max: 3.0,
        step: 0.01,
    },
];

/// Ordered coefficient descriptors for a supported physics heuristic.
pub(super) fn schema(env: &str) -> Option<&'static [Parameter]> {
    match env {
        "cartpoleswingup"
        | "cartpolebalance"
        | "cartpolebalancesparse"
        | "suiteswingup"
        | "suiteswingupsparse" => Some(SWING_UP),
        "lander" | "landercontinuous" => Some(LANDER),
        "reacher" | "reachereasy" | "reacherhard" => Some(REACHER),
        "pendulumswingup" => super::dispatch::schema("pendulum"),
        "acrobotswingup" | "acrobotswingupsparse" => Some(SUITE_ACROBOT),
        "invertedpendulum" => Some(INVERTED_PENDULUM),
        "pusher" => Some(PUSHER),
        _ => None,
    }
}

/// Replace `action` with the bounded action for a supported physics environment.
/// The caller validates coefficient bounds; this function still rejects malformed/non-finite data.
#[must_use]
pub(super) fn act(env: &str, obs: &[f32], values: &[f32], action: &mut Vec<f32>) -> bool {
    action.clear();
    if obs.iter().any(|v| !v.is_finite()) || values.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let success = match env {
        "cartpolebalance" | "cartpolebalancesparse" | "suiteswingup" | "suiteswingupsparse" => {
            act_suite_cartpole(obs, values, action)
        }
        "pendulumswingup" => act_suite_pendulum(obs, values, action),
        "acrobotswingup" | "acrobotswingupsparse" => act_suite_acrobot(obs, values, action),
        "reachereasy" | "reacherhard" => act_suite_reacher(obs, values, action),
        "invertedpendulum" => act_inverted_pendulum(obs, values, action),
        "cartpoleswingup" if obs.len() == 5 && values.len() == SWING_UP.len() => {
            let [x, x_dot, cos, sin, theta_dot] = [obs[0], obs[1], obs[2], obs[3], obs[4]];
            let [pump_gain, capture_cos, angle_gain, rate_gain, center_gain] =
                [values[0], values[1], values[2], values[3], values[4]];
            if (cos.hypot(sin) - 1.0).abs() > 2.0e-3 {
                return false;
            }
            let theta = sin.atan2(cos);
            let drive = if cos >= capture_cos {
                // First lean toward the origin: upright balance needs positive cart feedback.
                angle_gain * theta + rate_gain * theta_dot + center_gain * x + 0.25 * x_dot
            } else {
                let energy = 0.5 * theta_dot * theta_dot + 19.6 * cos;
                let pump = (19.6 - energy) * theta_dot * -cos;
                // Stronger cart confinement keeps the swing inside the classic row's finite rail.
                pump_gain * (pump / (0.25 + pump.abs())) - 5.0 * center_gain * x - 0.45 * x_dot
            };
            action.push(drive.clamp(-1.0, 1.0));
            true
        }
        "lander" if obs.len() == 9 && values.len() == LANDER.len() => {
            let [_throttle, torque] = lander_controls(obs, values);
            // Native discrete actions: 0 coast, 1 negative torque, 2 main engine, 3 positive torque.
            let selected = if torque.abs() > 0.16 {
                if torque < 0.0 { 1.0 } else { 3.0 }
            } else if obs[3] < landing_target_velocity(obs[1], values[4]) - (0.1 + 0.45 * values[4])
            {
                2.0
            } else {
                0.0
            };
            action.push(selected);
            true
        }
        "landercontinuous" if obs.len() == 9 && values.len() == LANDER.len() => {
            let [throttle, torque] = lander_controls(obs, values);
            action.extend([throttle, torque]);
            true
        }
        "reacher" if obs.len() == 14 && values.len() == REACHER.len() => {
            let [s_gain, e_gain, s_damp, e_damp, branch] =
                [values[0], values[1], values[2], values[3], values[4]];
            let (s_target, e_target) = reacher_ik(obs[12], obs[13], branch);
            let shoulder =
                (s_gain * angle_delta(s_target, obs[2]) - s_damp * obs[5]).clamp(-1.0, 1.0);
            let elbow = (e_gain * angle_delta(e_target, angle_delta(obs[8], obs[2]))
                - e_damp * (obs[11] - obs[5]))
                .clamp(-1.0, 1.0);
            action.extend([shoulder, elbow]);
            true
        }
        "pusher" if obs.len() == 10 && values.len() == PUSHER.len() => {
            let [gap, position_gain, damping, push_distance] =
                [values[0], values[1], values[2], values[3]];
            let (px, py, vx, vy, bx, by, bvx, bvy, tx, ty) = (
                obs[0], obs[1], obs[2], obs[3], obs[4], obs[5], obs[6], obs[7], obs[8], obs[9],
            );
            let to_goal_x = tx - bx;
            let to_goal_y = ty - by;
            let distance = to_goal_x.hypot(to_goal_y).max(1.0e-5);
            let mut dx = to_goal_x / distance;
            let mut dy = to_goal_y / distance;
            let puck_speed_toward_goal = bvx * dx + bvy * dy;
            let desired_puck_speed = (2.0 * distance).sqrt().min(1.2);
            if distance < 1.5 && puck_speed_toward_goal > desired_puck_speed {
                // Get in front of a fast puck and apply a braking push before it crosses the pad.
                dx = -dx;
                dy = -dy;
            }
            let puck_gap = (px - bx).hypot(py - by);
            let (gx, gy) = if puck_gap <= push_distance {
                (bx + dx * (0.70 + gap), by + dy * (0.70 + gap))
            } else {
                (bx - dx * (0.70 + gap), by - dy * (0.70 + gap))
            };
            // Keep the pusher's center inside the wall faces (±4.53 m) with a small margin.
            let gx = gx.clamp(-4.35, 4.35);
            let gy = gy.clamp(-4.35, 4.35);
            let puck_feed = if puck_gap <= push_distance { 0.12 } else { 0.0 };
            action.extend([
                (position_gain * (gx - px) - damping * vx + puck_feed * bvx).clamp(-1.0, 1.0),
                (position_gain * (gy - py) - damping * vy + puck_feed * bvy).clamp(-1.0, 1.0),
            ]);
            true
        }
        _ => false,
    };
    if success && action.iter().all(|value| value.is_finite()) {
        true
    } else {
        action.clear();
        false
    }
}

/// Adapt the suite's observation order to the shared classic swing-up controller.
fn act_suite_cartpole(obs: &[f32], values: &[f32], action: &mut Vec<f32>) -> bool {
    let &[x, cos, sin, x_dot, theta_dot] = obs else {
        return false;
    };
    act(
        "cartpoleswingup",
        &[x, x_dot, cos, sin, theta_dot],
        values,
        action,
    )
}

fn act_suite_pendulum(obs: &[f32], values: &[f32], action: &mut Vec<f32>) -> bool {
    let &[cos, sin, rate] = obs else {
        return false;
    };
    if values.len() != 4 || !unit_orientation(cos, sin) {
        return false;
    }
    // Match the classic controller's dimensionless energy: g/l is 19.62 here,
    // versus 15 in the classic row. Its ±2 torque becomes this row's ±1 control.
    let rate = rate * (15.0_f32 / 19.62).sqrt();
    action.push(0.5 * super::dispatch::pendulum(cos, sin, rate, values));
    true
}

fn act_inverted_pendulum(obs: &[f32], values: &[f32], action: &mut Vec<f32>) -> bool {
    let &[x, angle, velocity, rate] = obs else {
        return false;
    };
    if values.len() != INVERTED_PENDULUM.len() {
        return false;
    }
    let drive = values[0] * x + values[1] * velocity + values[2] * angle + values[3] * rate;
    if !drive.is_finite() {
        return false;
    }
    action.push(drive.clamp(-3.0, 3.0));
    true
}

fn act_suite_acrobot(obs: &[f32], values: &[f32], action: &mut Vec<f32>) -> bool {
    let &[s1, s2, c1, c2, w1, w2] = obs else {
        return false;
    };
    if values.len() != SUITE_ACROBOT.len() || !unit_orientation(c1, s1) || !unit_orientation(c2, s2)
    {
        return false;
    }
    let q1 = s1.atan2(c1);
    let q2 = angle_delta(s2.atan2(c2), q1);
    let cos = q2.cos();
    // Energy shaping for the two 1 kg, 1 m suite links: upright potential is 19.62 J.
    // The capsule inertias are approximately 1/12 kg m². Align and damp the elbow
    // while pumping energy; a local balance law catches slow passes near upright.
    let m11 = 5.0 / 3.0 + cos;
    let m12 = 1.0 / 3.0 + 0.5 * cos;
    let m22 = 1.0 / 3.0;
    let energy =
        0.5 * (m11 * w1 * w1 + 2.0 * m12 * w1 * w2 + m22 * w2 * w2) + 9.81 * (1.5 * c1 + 0.5 * c2);
    let torque = if c1 > 0.8 && c2 > 0.8 && w1.abs() < 3.0 && w2.abs() < 6.0 {
        // Local LQR feedback for the default model's upright linearization (gear 2).
        243.0 * q1 + 62.7 * q2 + 89.1 * w1 + 26.5 * w2
    } else {
        values[0] * (values[3] - energy) * w2 - values[1] * q2 - values[2] * w2
    };
    if !torque.is_finite() {
        return false;
    }
    action.push(torque.clamp(-1.0, 1.0));
    true
}

fn unit_orientation(cos: f32, sin: f32) -> bool {
    (cos.hypot(sin) - 1.0).abs() <= 2.0e-3
}

fn act_suite_reacher(obs: &[f32], values: &[f32], action: &mut Vec<f32>) -> bool {
    let &[shoulder, wrist, dx, dy, shoulder_rate, wrist_rate] = obs else {
        return false;
    };
    // Both fingertip lever arms are 0.12 m. The existing IK law uses two 0.5 m arms.
    let lower = shoulder + wrist;
    let tx = (0.12 * shoulder.cos() + 0.12 * lower.cos() + dx) / 0.24;
    let ty = (0.12 * shoulder.sin() + 0.12 * lower.sin() + dy) / 0.24;
    act(
        "reacher",
        &[
            0.0,
            0.0,
            shoulder,
            0.0,
            0.0,
            shoulder_rate,
            0.0,
            0.0,
            lower,
            0.0,
            0.0,
            shoulder_rate + wrist_rate,
            tx,
            ty,
        ],
        values,
        action,
    )
}

fn lander_controls(obs: &[f32], values: &[f32]) -> [f32; 2] {
    let [x, height, vx, vy, sin, cos, omega] =
        [obs[0], obs[1], obs[2], obs[3], obs[4], obs[5], obs[6]];
    let [
        position_gain,
        velocity_gain,
        attitude_gain,
        spin_damping,
        landing_speed,
    ] = [values[0], values[1], values[2], values[3], values[4]];
    let target_angle = (position_gain * x + velocity_gain * vx).clamp(-0.55, 0.55);
    let angle = sin.atan2(cos);
    let torque =
        (attitude_gain * angle_delta(target_angle, angle) - spin_damping * omega).clamp(-1.0, 1.0);
    // Allow a faster descent while high, then brake well before the native 2 m/s impact limit.
    let target_vy = landing_target_velocity(height, landing_speed);
    // The native hull and fixtures produce about 57 m/s² per unit throttle; use the
    // measured default thrust-to-weight ratio for hover and braking.
    let throttle = ((9.81 + 2.2 * (target_vy - vy)) / 57.0).clamp(0.0, 1.0);
    [throttle, torque]
}

fn landing_target_velocity(height: f32, landing_speed: f32) -> f32 {
    -landing_speed.min((height.max(0.0) * 0.5).sqrt() * 0.55)
}

fn reacher_ik(tx: f32, ty: f32, branch: f32) -> (f32, f32) {
    const L: f32 = 0.5;
    let radius = tx.hypot(ty).clamp(1.0e-4, 2.0 * L - 1.0e-4);
    let direction = ty.atan2(tx);
    let cosine = ((radius * radius + L * L - L * L) / (2.0 * radius * L)).clamp(-1.0, 1.0);
    let bend = cosine.acos() * if branch < 0.0 { -1.0 } else { 1.0 };
    let shoulder = direction - bend;
    let elbow_world = direction + bend;
    (shoulder, angle_delta(elbow_world, shoulder))
}

fn angle_delta(target: f32, current: f32) -> f32 {
    (target - current + std::f32::consts::PI).rem_euclid(2.0 * std::f32::consts::PI)
        - std::f32::consts::PI
}

#[cfg(test)]
mod tests {
    use super::*;
    use gymnasium::envs::classic_control::{
        CartPoleSwingUpConfig, CartPoleSwingUpEnv, CartPoleSwingUpState,
    };
    use gymnasium::envs::physics::lander::LANDER_MAX_EPISODE_STEPS;
    use gymnasium::envs::physics::{
        LanderConfig, LanderContinuousConfig, LanderContinuousEnv, LanderEnv, LanderState,
        PusherConfig, PusherEnv, PusherState, ReacherConfig, ReacherEnv, ReacherState,
    };
    use gymnasium::{Env, InfoValue};

    // End-of-episode reward measures holding, rather than one lucky target crossing.
    // The underactuated acrobot instead measures target visits across the whole swing-up.
    macro_rules! expansion_success {
        ($env:ty, $config:ty, $short:literal, $dim:literal, $bound:literal, $bar:literal, $whole:literal) => {{
            let short = $short;
            let bar = $bar;
            for seed in [3, 7, 19] {
                let mut scores = [0.0; 2];
                for (random, score) in scores.iter_mut().enumerate() {
                    let mut env = <$env>::new(<$config>::default().with_seed(seed)).unwrap();
                    let mut obs = env.reset().unwrap().observation;
                    let mut rng = crate::rng::SplitMix64::for_actions(seed);
                    let mut memory = super::super::Memory::default();
                    let mut scratch = super::super::Scratch::default();
                    let mut action = Vec::new();
                    for step in 0..1000 {
                        if random == 1 {
                            action = (0..$dim)
                                .map(|_| (2.0 * rng.unit() as f32 - 1.0) * $bound)
                                .collect();
                        } else {
                            assert!(
                                super::super::act(
                                    $short,
                                    obs.as_slice().unwrap(),
                                    &mut memory,
                                    &mut scratch,
                                    &mut action
                                ),
                                "{short}: missing heuristic"
                            );
                            assert_eq!(action.len(), $dim);
                            assert!(action.iter().all(|v| v.is_finite() && v.abs() <= $bound));
                        }
                        let next = env.step(<$env>::action(&action).unwrap()).unwrap();
                        obs = next.observation;
                        if $whole || step >= 800 {
                            *score += f64::from(next.reward);
                        }
                        if next.terminated {
                            break;
                        }
                    }
                    *score /= if $whole { 1000.0 } else { 200.0 };
                }
                println!(
                    "{short} seed={seed}: heuristic={:.6} random={:.6} bar={bar}",
                    scores[0], scores[1]
                );
                assert!(
                    scores[0] >= $bar,
                    "{short} seed={seed}: heuristic {} below {bar}",
                    scores[0]
                );
                assert!(
                    scores[1] < $bar,
                    "{short} seed={seed}: random {} passes {bar}",
                    scores[1]
                );
            }
        }};
    }

    #[test]
    fn expansion_pendulum_heuristic_succeeds() {
        expansion_success!(
            gymnasium::envs::control_suite::PendulumSwingupEnv,
            gymnasium::envs::control_suite::PendulumSwingupConfig,
            "pendulumswingup",
            1,
            1.0,
            0.8,
            false
        );
    }

    #[test]
    fn expansion_acrobot_heuristic_succeeds() {
        expansion_success!(
            gymnasium::envs::control_suite::AcrobotSwingupEnv,
            gymnasium::envs::control_suite::AcrobotSwingupConfig,
            "acrobotswingup",
            1,
            1.0,
            0.1,
            true
        );
    }

    #[test]
    fn expansion_acrobot_sparse_heuristic_succeeds() {
        expansion_success!(
            gymnasium::envs::control_suite::AcrobotSwingupSparseEnv,
            gymnasium::envs::control_suite::AcrobotSwingupSparseConfig,
            "acrobotswingupsparse",
            1,
            1.0,
            0.01,
            true
        );
    }

    #[test]
    fn expansion_point_mass_heuristic_succeeds() {
        expansion_success!(
            gymnasium::envs::control_suite::PointMassEasyEnv,
            gymnasium::envs::control_suite::PointMassEasyConfig,
            "pointmasseasy",
            2,
            1.0,
            0.9,
            false
        );
    }

    #[test]
    fn expansion_reacher_easy_heuristic_succeeds() {
        expansion_success!(
            gymnasium::envs::control_suite::ReacherEasyEnv,
            gymnasium::envs::control_suite::ReacherEasyConfig,
            "reachereasy",
            2,
            1.0,
            0.9,
            false
        );
    }

    #[test]
    fn expansion_reacher_hard_heuristic_succeeds() {
        expansion_success!(
            gymnasium::envs::control_suite::ReacherHardEnv,
            gymnasium::envs::control_suite::ReacherHardConfig,
            "reacherhard",
            2,
            1.0,
            0.9,
            false
        );
    }

    #[test]
    fn expansion_inverted_pendulum_heuristic_succeeds() {
        expansion_success!(
            gymnasium::envs::physics::InvertedPendulumEnv,
            gymnasium::envs::physics::InvertedPendulumConfig,
            "invertedpendulum",
            1,
            3.0,
            0.95,
            false
        );
    }

    #[test]
    fn schemas_are_bounded_and_have_the_expected_ordered_shapes() {
        for (env, size) in [
            ("cartpoleswingup", 5),
            ("cartpolebalance", 5),
            ("cartpolebalancesparse", 5),
            ("suiteswingup", 5),
            ("suiteswingupsparse", 5),
            ("lander", 5),
            ("landercontinuous", 5),
            ("reacher", 5),
            ("pusher", 4),
        ] {
            let schema = schema(env).unwrap();
            assert_eq!(schema.len(), size);
            for parameter in schema {
                assert!(parameter.min.is_finite() && parameter.max.is_finite());
                assert!(parameter.min < parameter.default && parameter.default < parameter.max);
                assert!(parameter.step > 0.0 && parameter.step.is_finite());
            }
        }
        assert!(schema("unknown").is_none());
    }

    #[test]
    fn laws_follow_physical_signs_and_keep_actions_in_bounds() {
        let mut action = Vec::new();
        assert!(act(
            "cartpoleswingup",
            &[0.0, 0.0, -1.0, 0.0, 0.2],
            &[1.0, 0.82, 1.4, 0.35, 1.0],
            &mut action
        ));
        assert!(
            action[0] > 0.0,
            "at the bottom a positive swing rate pumps with positive cart force"
        );
        assert!(act(
            "landercontinuous",
            &[0.0, 4.0, 0.0, -0.5, 0.0, 1.0, 0.0, 0.0, 0.0],
            &[0.24, 0.42, 1.8, 0.65, 0.75],
            &mut action
        ));
        assert!(action[0] > 0.0 && action[0] <= 1.0);
        assert!(action[1].abs() <= f32::EPSILON);
        assert!(act(
            "lander",
            &[1.0, 3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            &[0.24, 0.42, 1.8, 0.65, 0.75],
            &mut action
        ));
        assert_eq!(
            action,
            [3.0],
            "positive x needs positive lean to thrust left toward the pad"
        );
        for (x, vx, expected) in [
            (1.0, 0.0, 3.0),
            (-1.0, 0.0, 1.0),
            (0.0, 1.0, 3.0),
            (0.0, -1.0, 1.0),
        ] {
            assert!(act(
                "lander",
                &[x, 3.0, vx, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                &[0.24, 0.42, 1.8, 0.65, 0.75],
                &mut action
            ));
            assert_eq!(action, [expected], "lateral error x={x}, vx={vx}");
        }
        for (sin_angle, expected) in [(0.2, 1.0), (-0.2, 3.0)] {
            assert!(act(
                "lander",
                &[0.0, 3.0, 0.0, 0.0, sin_angle, 0.98, 0.0, 0.0, 0.0],
                &[0.24, 0.42, 1.8, 0.65, 0.75],
                &mut action
            ));
            assert_eq!(
                action,
                [expected],
                "attitude correction for sin(angle)={sin_angle}"
            );
        }
        assert!(act(
            "reacher",
            &[
                0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.1
            ],
            &[3.0, 3.5, 0.9, 0.7, 1.0],
            &mut action
        ));
        assert_eq!(action.len(), 2);
        assert!(action.iter().all(|v| (-1.0..=1.0).contains(v)));
        assert!(act(
            "pusher",
            &[0.0, 0.0, 0.0, 0.0, 1.8, 0.0, 0.0, 0.0, 3.0, 0.0],
            &[0.18, 1.7, 1.3, 0.86],
            &mut action
        ));
        assert!(
            action[0] > 0.0 && action[1].abs() < 1.0e-6,
            "pusher approaches directly behind the puck"
        );
    }

    #[test]
    fn malformed_inputs_fail_with_an_empty_action() {
        let mut action = vec![42.0];
        assert!(!act("reacher", &[0.0; 14], &[0.0; 4], &mut action));
        assert_eq!(action, [] as [f32; 0]);
        assert!(!act("pusher", &[f32::NAN; 10], &[0.0; 4], &mut action));
        assert_eq!(action, [] as [f32; 0]);
        assert!(!act("lander", &[0.0; 8], &[0.0; 5], &mut action));
        assert_eq!(action, [] as [f32; 0]);
    }

    #[test]
    fn finite_extreme_observations_fail_with_an_empty_action() {
        let mut action = vec![42.0];
        assert!(!act(
            "pusher",
            &[0.0, 0.0, 0.0, 0.0, -f32::MAX, 0.0, 0.0, 0.0, f32::MAX, 0.0,],
            &[0.18, 1.7, 1.3, 0.86],
            &mut action,
        ));
        assert_eq!(action, [] as [f32; 0]);
        for short in ["pendulum", "pendulumswingup"] {
            let mut memory = super::super::Memory::default();
            let mut scratch = super::super::Scratch::default();
            for cos in [-1.0, 1.0] {
                assert!(
                    !super::super::act(
                        short,
                        &[cos, 0.0, f32::MAX],
                        &mut memory,
                        &mut scratch,
                        &mut action
                    ),
                    "{short}: overflowing energy or hold feedback must fail"
                );
                assert!(action.is_empty());
            }
        }
    }

    #[test]
    fn each_parameter_changes_its_decision_term() {
        let mut action = Vec::new();
        let mut base = [1.0, 0.82, 1.4, 0.35, 0.16];
        for i in 0..base.len() {
            let swing_obs = if i == 0 {
                [0.0, 0.0, -1.0, 0.0, 0.02]
            } else if i == 1 {
                [0.0, 0.0, 0.85, 0.5268, 0.2]
            } else {
                // Keep hold actions below saturation so coefficient effects stay observable.
                [0.1, 0.1, 0.9799, 0.2, 0.4]
            };
            let old = base[i];
            assert!(act("cartpoleswingup", &swing_obs, &base, &mut action));
            let original = action[0];
            base[i] = (old + 0.1).min(SWING_UP[i].max);
            assert!(act("cartpoleswingup", &swing_obs, &base, &mut action));
            assert!(
                (action[0] - original).abs() > f32::EPSILON,
                "swing-up parameter {} is inert",
                SWING_UP[i].name
            );
            base[i] = old;
        }

        let mut base = [0.24, 0.42, 1.8, 0.65, 0.75];
        let obs = [1.0, 10.0, 0.2, 0.0, 0.1, 0.995, 0.2, 0.0, 0.0];
        assert!(act("landercontinuous", &obs, &base, &mut action));
        let original = action.clone();
        for i in 0..base.len() {
            let old = base[i];
            base[i] = (old + 0.1).min(LANDER[i].max);
            assert!(act("landercontinuous", &obs, &base, &mut action));
            assert_ne!(
                action, original,
                "lander parameter {} is inert",
                LANDER[i].name
            );
            base[i] = old;
        }

        let mut base = [3.0, 3.5, 0.9, 0.7, 0.9];
        let (s_target, e_target) = reacher_ik(0.2, 0.1, base[4]);
        let s_angle = s_target - 0.1;
        let obs = [
            0.25,
            0.0,
            s_angle,
            0.0,
            0.0,
            0.03,
            0.5,
            0.0,
            s_angle + e_target - 0.1,
            0.0,
            0.0,
            0.02,
            0.2,
            0.1,
        ];
        assert!(act("reacher", &obs, &base, &mut action));
        let original = action.clone();
        for i in 0..base.len() {
            let old = base[i];
            base[i] = if i == 4 {
                -1.0
            } else {
                (old + 0.1).min(REACHER[i].max)
            };
            assert!(act("reacher", &obs, &base, &mut action));
            assert_ne!(
                action, original,
                "reacher parameter {} is inert",
                REACHER[i].name
            );
            base[i] = old;
        }

        let mut base = [0.18, 1.7, 1.3, 0.86];
        let obs = [0.2, 0.0, 0.2, -0.15, 1.1, 0.0, 0.05, 0.03, 3.0, 0.0];
        assert!(act("pusher", &obs, &base, &mut action));
        let original = action.clone();
        for i in 0..base.len() {
            let old = base[i];
            base[i] = (old + 0.1).min(PUSHER[i].max);
            assert!(act("pusher", &obs, &base, &mut action));
            assert_ne!(
                action, original,
                "pusher parameter {} is inert",
                PUSHER[i].name
            );
            base[i] = old;
        }
    }

    #[test]
    fn control_suite_cartpole_adapter_preserves_actions_and_refuses_malformed_observations() {
        let values: Vec<_> = SWING_UP.iter().map(|parameter| parameter.default).collect();
        for short in [
            "cartpolebalance",
            "cartpolebalancesparse",
            "suiteswingup",
            "suiteswingupsparse",
        ] {
            for classic in [[0.1, -0.2, 1.0, 0.0, -0.4], [-0.1, 0.3, -0.8, -0.6, 0.7]] {
                let [x, x_dot, cos, sin, theta_dot] = classic;
                let suite = [x, cos, sin, x_dot, theta_dot];
                let mut expected = Vec::new();
                let mut actual = Vec::new();
                assert!(act("cartpoleswingup", &classic, &values, &mut expected));
                assert!(act(short, &suite, &values, &mut actual));
                assert_eq!(actual, expected, "{short}");
            }
            for malformed in [&[0.0; 4][..], &[0.0; 5][..], &[f32::NAN; 5][..]] {
                let mut action = vec![42.0];
                assert!(!act(short, malformed, &values, &mut action));
                assert!(action.is_empty(), "{short}");
            }
        }
    }

    fn suite_cartpole_success<V: gymnasium::envs::control_suite::CartpoleTask>(short: &str) {
        use gymnasium::envs::control_suite::{CartpoleEnv, CartpoleSwingupConfig};

        for seed in [3, 7, 19] {
            let mut env = CartpoleEnv::<V>::new(CartpoleSwingupConfig::default().with_seed(seed))
                .expect("seeded suite cartpole");
            let mut obs = env.reset().unwrap().observation;
            let mut memory = super::super::Memory::default();
            let mut scratch = super::super::Scratch::default();
            let mut action = Vec::new();
            let mut final_upright_steps = 0;
            let mut final_reward = 0.0;
            for step in 0..1000 {
                assert!(
                    super::super::act(
                        short,
                        obs.as_slice_memory_order().unwrap(),
                        &mut memory,
                        &mut scratch,
                        &mut action,
                    ),
                    "{short} seed={seed}: heuristic rejected observation"
                );
                assert_eq!(action.len(), 1);
                assert!((-1.0..=1.0).contains(&action[0]));
                let next = env
                    .step(CartpoleEnv::<V>::action(action[0]).unwrap())
                    .unwrap();
                assert!(!next.terminated);
                obs = next.observation;
                if step >= 800 {
                    let state = obs.as_slice_memory_order().unwrap();
                    final_upright_steps += usize::from(state[1] >= 0.995 && state[0].abs() <= 0.25);
                    final_reward += next.reward;
                }
            }
            assert!(
                final_upright_steps >= 180,
                "{short} seed={seed}: only {final_upright_steps}/200 final steps upright and centered"
            );
            assert!(
                final_reward >= 180.0,
                "{short} seed={seed}: final reward {final_reward}/200"
            );
        }
    }

    #[test]
    fn control_suite_cartpole_balance_heuristic_succeeds() {
        suite_cartpole_success::<gymnasium::envs::control_suite::cartpole::Balance>(
            "cartpolebalance",
        );
    }

    #[test]
    fn control_suite_cartpole_balance_sparse_heuristic_succeeds() {
        suite_cartpole_success::<gymnasium::envs::control_suite::cartpole::BalanceSparse>(
            "cartpolebalancesparse",
        );
    }

    #[test]
    fn control_suite_cartpole_swingup_heuristic_succeeds() {
        suite_cartpole_success::<gymnasium::envs::control_suite::cartpole::Swingup>("suiteswingup");
    }

    #[test]
    fn control_suite_cartpole_swingup_sparse_heuristic_succeeds() {
        suite_cartpole_success::<gymnasium::envs::control_suite::cartpole::SwingupSparse>(
            "suiteswingupsparse",
        );
    }

    #[test]
    fn seeded_native_swingup_moves_toward_upright() {
        let mut action = Vec::new();

        let swing_state = CartPoleSwingUpState::new(0.0, 0.0, std::f64::consts::PI - 0.05, 0.02);
        let mut swing = CartPoleSwingUpEnv::new(
            CartPoleSwingUpConfig::default()
                .with_seed(7)
                .with_initial_state(swing_state),
        )
        .expect("seeded CartPoleSwingUp construction succeeds");
        let mut obs: [f32; 5] = swing
            .reset()
            .expect("seeded CartPoleSwingUp reset succeeds")
            .observation
            .as_slice_memory_order()
            .expect("CartPoleSwingUp reset observation is contiguous")
            .try_into()
            .expect("CartPoleSwingUp reset observation has five values");
        let mut highest_cos = obs[2];
        let mut final_upright_steps = 0;
        let mut final_reward = 0.0;
        for step in 0..500 {
            assert!(act(
                "cartpoleswingup",
                &obs,
                SWING_UP
                    .iter()
                    .map(|p| p.default)
                    .collect::<Vec<_>>()
                    .as_slice(),
                &mut action
            ));
            let next = swing
                .step(CartPoleSwingUpEnv::action(action[0]).expect("controller action is in range"))
                .expect("seeded CartPoleSwingUp step succeeds");
            obs = next
                .observation
                .as_slice_memory_order()
                .expect("CartPoleSwingUp step observation is contiguous")
                .try_into()
                .expect("CartPoleSwingUp step observation has five values");
            highest_cos = highest_cos.max(obs[2]);
            if step >= 300 {
                final_upright_steps += usize::from(obs[2] >= 0.995 && obs[0].abs() <= 0.25);
                final_reward += next.reward;
            }
            if next.terminated {
                break;
            }
        }
        assert!(
            highest_cos > 0.6,
            "swing-up never approached upright: max cos={highest_cos}"
        );
        assert!(
            final_upright_steps >= 180,
            "classic swing-up held only {final_upright_steps}/200 final steps"
        );
        assert!(
            final_reward >= 180.0,
            "classic swing-up final reward {final_reward}/200"
        );
    }

    #[test]
    fn seeded_native_reacher_moves_tip_toward_target() {
        let mut action = Vec::new();
        let reach_state = ReacherState::new(0.0, 0.0, 0.0, 0.0, 0.2, 0.1);
        let mut reacher = ReacherEnv::new(
            ReacherConfig::default()
                .with_seed(11)
                .with_initial_state(reach_state),
        )
        .unwrap();
        let mut obs: [f32; 14] = reacher
            .reset()
            .unwrap()
            .observation
            .as_slice_memory_order()
            .unwrap()
            .try_into()
            .unwrap();
        let tip_distance = |o: &[f32; 14]| {
            (o[6] + 0.25 * o[8].cos() - o[12]).hypot(o[7] + 0.25 * o[8].sin() - o[13])
        };
        let initial_distance = tip_distance(&obs);
        let coefficients: Vec<_> = REACHER.iter().map(|p| p.default).collect();
        for _ in 0..160 {
            assert!(act("reacher", &obs, &coefficients, &mut action));
            let next = reacher
                .step(ReacherEnv::action(action[0], action[1]).unwrap())
                .unwrap();
            obs = next
                .observation
                .as_slice_memory_order()
                .unwrap()
                .try_into()
                .unwrap();
        }
        assert!(
            tip_distance(&obs) < initial_distance * 0.75,
            "Reacher distance {initial_distance} -> {}",
            tip_distance(&obs)
        );
    }

    #[test]
    fn seeded_native_pusher_moves_puck_toward_target() {
        let mut action = Vec::new();
        let push_state = PusherState::new([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0, 0.0]);
        let mut pusher = PusherEnv::new(
            PusherConfig::default()
                .with_seed(13)
                .with_initial_state(push_state),
        )
        .unwrap();
        let mut obs: [f32; 10] = pusher
            .reset()
            .unwrap()
            .observation
            .as_slice_memory_order()
            .unwrap()
            .try_into()
            .unwrap();
        let initial_distance = (obs[4] - obs[8]).hypot(obs[5] - obs[9]);
        let coefficients: Vec<_> = PUSHER.iter().map(|p| p.default).collect();
        for _ in 0..250 {
            assert!(act("pusher", &obs, &coefficients, &mut action));
            let next = pusher
                .step(PusherEnv::action(action[0], action[1]).unwrap())
                .unwrap();
            obs = next
                .observation
                .as_slice_memory_order()
                .unwrap()
                .try_into()
                .unwrap();
        }
        let final_distance = (obs[4] - obs[8]).hypot(obs[5] - obs[9]);
        assert!(
            final_distance < initial_distance * 0.6,
            "Pusher distance {initial_distance} -> {final_distance}"
        );
        assert!(
            obs[0].abs() <= 4.53 && obs[1].abs() <= 4.53,
            "pusher left its legal center bounds: ({}, {})",
            obs[0],
            obs[1]
        );
    }

    #[test]
    fn seeded_native_continuous_lander_lands_safely() {
        let mut action = Vec::new();
        let lander_state = LanderState::new(0.0, 4.0, 0.0, 0.0, 0.0, 0.0);
        let mut lander_env = LanderContinuousEnv::new(
            LanderContinuousConfig::default()
                .with_seed(17)
                .with_initial_state(lander_state),
        )
        .unwrap();
        let mut obs: [f32; 9] = lander_env
            .reset()
            .unwrap()
            .observation
            .as_slice_memory_order()
            .unwrap()
            .try_into()
            .unwrap();
        let coefficients: Vec<_> = LANDER.iter().map(|p| p.default).collect();
        let mut min_height = obs[1];
        let mut max_impact_speed = 0.0_f32;
        let mut safely_landed = false;
        for _ in 0..500 {
            assert!(act("landercontinuous", &obs, &coefficients, &mut action));
            let next = lander_env
                .step(LanderContinuousEnv::action(action[0], action[1]).unwrap())
                .unwrap();
            obs = next
                .observation
                .as_slice_memory_order()
                .unwrap()
                .try_into()
                .unwrap();
            min_height = min_height.min(obs[1]);
            max_impact_speed = max_impact_speed.max(obs[3].abs());
            safely_landed |= matches!(
                next.info.get("termination_reason"),
                Some(InfoValue::String(reason)) if reason == "landed"
            );
            if next.terminated {
                break;
            }
        }
        assert!(
            min_height < 0.5,
            "lander did not descend to the pad: min height={min_height}"
        );
        assert!(
            safely_landed,
            "continuous lander did not settle safely: obs={obs:?}"
        );
        assert!(
            max_impact_speed <= 2.0,
            "successful landing exceeded native impact limit"
        );
    }

    #[test]
    fn seeded_native_discrete_lander_descends_to_pad() {
        let mut action = Vec::new();
        let lander_state = LanderState::new(0.0, 4.0, 0.0, 0.0, 0.0, 0.0);
        let coefficients: Vec<_> = LANDER.iter().map(|p| p.default).collect();
        let mut discrete = LanderEnv::new(
            LanderConfig::default()
                .with_seed(19)
                .with_initial_state(lander_state),
        )
        .unwrap();
        let mut obs: [f32; 9] = discrete
            .reset()
            .unwrap()
            .observation
            .as_slice_memory_order()
            .unwrap()
            .try_into()
            .unwrap();
        for _ in 0..300 {
            assert!(act("lander", &obs, &coefficients, &mut action));
            let next = discrete
                .step(LanderEnv::action(action[0] as usize).unwrap())
                .unwrap();
            obs = next
                .observation
                .as_slice_memory_order()
                .unwrap()
                .try_into()
                .unwrap();
            if next.terminated {
                break;
            }
        }
        assert!(obs.iter().all(|v| v.is_finite()));
        assert!(
            obs[1] < lander_state.height as f32,
            "discrete lander did not descend toward the pad: height={}",
            obs[1]
        );
    }

    fn run_discrete_landing_episode(
        env: &mut LanderEnv,
        coefficients: &[f32],
    ) -> (String, u64, f32, [f32; 7]) {
        let mut action = Vec::new();
        let mut obs: [f32; 9] = env
            .reset()
            .unwrap()
            .observation
            .as_slice_memory_order()
            .unwrap()
            .try_into()
            .unwrap();
        let mut min_height = obs[1];
        for step in 0..LANDER_MAX_EPISODE_STEPS {
            assert!(act("lander", &obs, coefficients, &mut action));
            let next = env
                .step(LanderEnv::action(action[0] as usize).unwrap())
                .unwrap();
            obs = next
                .observation
                .as_slice_memory_order()
                .unwrap()
                .try_into()
                .unwrap();
            min_height = min_height.min(obs[1]);
            if next.terminated || next.truncated {
                let reason = match next.info.get("termination_reason") {
                    Some(InfoValue::String(reason)) => reason.clone(),
                    _ => "unknown".to_owned(),
                };
                return (
                    reason,
                    step + 1,
                    min_height,
                    [obs[0], obs[1], obs[2], obs[3], obs[4], obs[5], obs[6]],
                );
            }
        }
        unreachable!("native lander episode limit must terminate or truncate")
    }

    fn run_continuous_landing_episode(
        env: &mut LanderContinuousEnv,
        coefficients: &[f32],
    ) -> (String, u64, f32, [f32; 7]) {
        let mut action = Vec::new();
        let mut obs: [f32; 9] = env
            .reset()
            .unwrap()
            .observation
            .as_slice_memory_order()
            .unwrap()
            .try_into()
            .unwrap();
        let mut min_height = obs[1];
        for step in 0..LANDER_MAX_EPISODE_STEPS {
            assert!(act("landercontinuous", &obs, coefficients, &mut action));
            let next = env
                .step(LanderContinuousEnv::action(action[0], action[1]).unwrap())
                .unwrap();
            obs = next
                .observation
                .as_slice_memory_order()
                .unwrap()
                .try_into()
                .unwrap();
            min_height = min_height.min(obs[1]);
            if next.terminated || next.truncated {
                let reason = match next.info.get("termination_reason") {
                    Some(InfoValue::String(reason)) => reason.clone(),
                    _ => "unknown".to_owned(),
                };
                return (
                    reason,
                    step + 1,
                    min_height,
                    [obs[0], obs[1], obs[2], obs[3], obs[4], obs[5], obs[6]],
                );
            }
        }
        unreachable!("native lander episode limit must terminate or truncate")
    }

    #[test]
    fn reported_seeded_lander_episodes_land_safely_within_native_horizon() {
        let coefficients: Vec<_> = LANDER.iter().map(|p| p.default).collect();
        let mut discrete = LanderEnv::new(LanderConfig::default().with_seed(4104)).unwrap();
        let mut continuous =
            LanderContinuousEnv::new(LanderContinuousConfig::default().with_seed(4105)).unwrap();
        let mut discrete_failures = Vec::new();
        let mut continuous_failures = Vec::new();
        let mut longest_episode = 0;
        for _ in 0..11 {
            let (reason, steps, min_height, final_state) =
                run_discrete_landing_episode(&mut discrete, &coefficients);
            longest_episode = longest_episode.max(steps);
            if reason != "landed" {
                discrete_failures.push((reason, min_height, final_state));
            }
            let (reason, steps, min_height, final_state) =
                run_continuous_landing_episode(&mut continuous, &coefficients);
            longest_episode = longest_episode.max(steps);
            if reason != "landed" {
                continuous_failures.push((reason, min_height, final_state));
            }
        }
        assert!(
            discrete_failures.is_empty(),
            "discrete seed 4104: {discrete_failures:?}"
        );
        assert!(
            continuous_failures.is_empty(),
            "continuous seed 4105: {continuous_failures:?}"
        );
        eprintln!("reported seeded Lander max episode steps: {longest_episode}");
        assert!(longest_episode <= LANDER_MAX_EPISODE_STEPS);
    }

    #[test]
    fn ordinary_seeded_discrete_lander_episodes_land_safely_within_native_horizon() {
        let coefficients: Vec<_> = LANDER.iter().map(|p| p.default).collect();
        let mut failures = Vec::new();
        let mut longest_episode = 0;
        for seed in 0..10 {
            let mut env = LanderEnv::new(LanderConfig::default().with_seed(seed)).unwrap();
            let (reason, steps, min_height, final_state) =
                run_discrete_landing_episode(&mut env, &coefficients);
            longest_episode = longest_episode.max(steps);
            if reason != "landed" {
                failures.push((seed, reason, min_height, final_state));
            }
        }
        assert!(
            failures.is_empty(),
            "ordinary discrete seeds 0..9: {failures:?}"
        );
        eprintln!("ordinary discrete Lander max episode steps: {longest_episode}");
        assert!(longest_episode <= LANDER_MAX_EPISODE_STEPS);
    }

    #[test]
    fn ordinary_seeded_continuous_lander_episodes_land_safely_within_native_horizon() {
        let coefficients: Vec<_> = LANDER.iter().map(|p| p.default).collect();
        let mut failures = Vec::new();
        let mut longest_episode = 0;
        for seed in 0..10 {
            let mut env =
                LanderContinuousEnv::new(LanderContinuousConfig::default().with_seed(seed))
                    .unwrap();
            let (reason, steps, min_height, final_state) =
                run_continuous_landing_episode(&mut env, &coefficients);
            longest_episode = longest_episode.max(steps);
            if reason != "landed" {
                failures.push((seed, reason, min_height, final_state));
            }
        }
        assert!(
            failures.is_empty(),
            "ordinary continuous seeds 0..9: {failures:?}"
        );
        eprintln!("ordinary continuous Lander max episode steps: {longest_episode}");
        assert!(longest_episode <= LANDER_MAX_EPISODE_STEPS);
    }

    #[test]
    fn native_lander_oracle_establishes_torque_and_thrust_directions() {
        let run = |state, throttle, torque| {
            let mut env = LanderContinuousEnv::new(
                LanderContinuousConfig::default().with_initial_state(state),
            )
            .unwrap();
            env.reset().unwrap();
            env.step(LanderContinuousEnv::action(throttle, torque).unwrap())
                .unwrap()
                .observation
                .as_slice_memory_order()
                .unwrap()
                .try_into()
                .unwrap()
        };
        let positive_torque: [f32; 9] =
            run(LanderState::new(0.0, 5.0, 0.0, 0.0, 0.0, 0.0), 0.0, 1.0);
        let negative_torque: [f32; 9] =
            run(LanderState::new(0.0, 5.0, 0.0, 0.0, 0.0, 0.0), 0.0, -1.0);
        assert!(positive_torque[4] > 0.0 && negative_torque[4] < 0.0);

        let positive_angle: [f32; 9] =
            run(LanderState::new(0.0, 5.0, 0.0, 0.0, 0.2, 0.0), 1.0, 0.0);
        let negative_angle: [f32; 9] =
            run(LanderState::new(0.0, 5.0, 0.0, 0.0, -0.2, 0.0), 1.0, 0.0);
        assert!(
            positive_angle[0] < 0.0,
            "positive angle points engine thrust left"
        );
        assert!(
            negative_angle[0] > 0.0,
            "negative angle points engine thrust right"
        );
    }
}
