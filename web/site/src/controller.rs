//! Hand-written demo controllers, one per catalog row.
//!
//! These are small textbook heuristics (a linear balance law, energy pumping, a PD law) tuned for
//! the default parameters so the page has something purposeful to show before anyone trains
//! anything. They are not learned policies and make no optimality claim; learning belongs to
//! Oniro, whose playground the site embeds separately.

/// Action for `env`'s observation, or `None` when the observation does not match the layout.
pub fn act(env: &str, obs: &[f32]) -> Option<Vec<f32>> {
    match (env, obs) {
        ("cartpole", &[x, x_dot, theta, theta_dot]) => {
            Some(vec![cart_pole(x, x_dot, theta, theta_dot)])
        }
        ("mountaincar", &[_, velocity]) => Some(vec![if velocity >= 0.0 { 2.0 } else { 0.0 }]),
        ("mountaincarcontinuous", &[_, velocity]) => {
            Some(vec![if velocity >= 0.0 { 1.0 } else { -1.0 }])
        }
        ("acrobot", &[_, _, _, _, dtheta1, _]) => Some(vec![acrobot(dtheta1)]),
        ("pendulum", &[cos, sin, theta_dot]) => Some(vec![pendulum(cos, sin, theta_dot)]),
        ("pointmass", &[x, y, vx, vy]) => Some(vec![point_mass(x, vx), point_mass(y, vy)]),
        _ => None,
    }
}

/// Push towards the side the pole is falling, with weak cart-centering terms.
fn cart_pole(x: f32, x_dot: f32, theta: f32, theta_dot: f32) -> f32 {
    let drive = 0.05 * x + 0.3 * x_dot + 10.0 * theta + 1.5 * theta_dot;
    if drive > 0.0 { 1.0 } else { 0.0 }
}

/// Pump energy by torquing the elbow against the shoulder's swing (action 0 is -1, 2 is +1).
fn acrobot(dtheta1: f32) -> f32 {
    if dtheta1 > 0.0 { 0.0 } else { 2.0 }
}

/// Energy-shaping swing-up, then a PD hold near the top (theta = 0 is upright). With the default
/// gravity 10, length 1 and mass 1 the dynamics are `theta'' = 15 sin(theta) + 3 u`.
fn pendulum(cos: f32, sin: f32, theta_dot: f32) -> f32 {
    const MAX_TORQUE: f32 = 2.0;
    let theta = sin.atan2(cos);
    if cos > 0.9 {
        return (-(10.0 * theta + 2.0 * theta_dot)).clamp(-MAX_TORQUE, MAX_TORQUE);
    }
    let energy = 0.5 * theta_dot * theta_dot + 15.0 * cos;
    let pump = (15.0 - energy) * theta_dot;
    if pump >= 0.0 { MAX_TORQUE } else { -MAX_TORQUE }
}

/// Critically damped PD pull towards the origin on one axis.
fn point_mass(position: f32, velocity: f32) -> f32 {
    (-(2.0 * position + 1.5 * velocity)).clamp(-1.0, 1.0)
}
