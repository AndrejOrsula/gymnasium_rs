use super::config::{Config, Parameter};
use super::flappy;
use super::flappy::{
    FLAPPY_FRAME, FLAPPY_MARGIN, FLAPPY_SEARCH_BUDGET, FailedStates, FlappyMemory, FlappyTurn,
};
use super::{physics, toy};

/// A lane's controller state, carried across its steps and cleared when its episode resets. Steps
/// another policy chooses still reach it through [`follow`], so the controller can take over in
/// the middle of an episode. Only controllers that cannot act on one observation keep any.
#[derive(Clone, Debug, Default)]
pub enum Memory {
    #[default]
    Empty,
    Flappy(FlappyMemory),
}

impl Memory {
    pub fn clear(&mut self) {
        *self = Self::Empty;
    }

    /// Forget what was fitted to the old parameters after a parameter write, keeping what the
    /// frames have shown.
    pub fn retune(&mut self) {
        if let Self::Flappy(state) = self {
            state.retune();
        }
    }
}

/// Working storage for controller decisions, shared by a swarm's lanes: each decision starts it
/// afresh, so one allocation serves every lane instead of one per lane.
#[derive(Debug, Default)]
pub struct Scratch {
    /// Flappy search states that failed, or were cut off once the search budget ran out.
    pub(super) failed: FailedStates,
}

/// Whether `env` has a controller.
pub fn covers(env: &str) -> bool {
    schema(env).is_some()
}

/// Ordered heuristic settings for an environment.
pub fn schema(env: &str) -> Option<&'static [Parameter]> {
    match env {
        "cartpole" => Some(CARTPOLE),
        "mountaincar" => Some(MOUNTAIN_CAR),
        "acrobot" => Some(ACROBOT),
        "pendulum" => Some(PENDULUM),
        "pointmass" | "pointmasseasy" => Some(POINT_MASS),
        "flappy" => Some(FLAPPY),
        "mountaincarcontinuous" => Some(MOUNTAIN_CAR_CONTINUOUS),
        _ => toy::schema(env).or_else(|| physics::schema(env)),
    }
}

const CARTPOLE: &[Parameter] = &[
    Parameter {
        name: "position_gain",
        label: "Position gain",
        description: "Cart centering strength.",
        default: 0.05,
        min: 0.0,
        max: 0.5,
        step: 0.01,
    },
    Parameter {
        name: "velocity_gain",
        label: "Velocity gain",
        description: "Cart braking strength.",
        default: 0.3,
        min: 0.0,
        max: 2.0,
        step: 0.05,
    },
    Parameter {
        name: "angle_gain",
        label: "Angle gain",
        description: "Pole balance strength.",
        default: 10.0,
        min: 1.0,
        max: 20.0,
        step: 0.5,
    },
    Parameter {
        name: "angular_velocity_gain",
        label: "Angular velocity gain",
        description: "Pole rotation damping.",
        default: 1.5,
        min: 0.0,
        max: 5.0,
        step: 0.1,
    },
];
const MOUNTAIN_CAR: &[Parameter] = &[Parameter {
    name: "velocity_threshold",
    label: "Velocity threshold",
    description: "Switch drive direction around this velocity.",
    default: 0.0,
    min: -0.01,
    max: 0.01,
    step: 0.001,
}];
const ACROBOT: &[Parameter] = &[Parameter {
    name: "shoulder_velocity_threshold",
    label: "Velocity threshold",
    description: "Switch the elbow pump around this shoulder speed.",
    default: 0.0,
    min: -0.2,
    max: 0.2,
    step: 0.01,
}];
const PENDULUM: &[Parameter] = &[
    Parameter {
        name: "capture_cosine",
        label: "Capture cosine",
        description: "Enter the upright hold law above this cosine.",
        default: 0.9,
        min: 0.5,
        max: 0.99,
        step: 0.01,
    },
    Parameter {
        name: "hold_angle_gain",
        label: "Hold angle gain",
        description: "Correct angular displacement in the upright hold.",
        default: 10.0,
        min: 1.0,
        max: 20.0,
        step: 0.5,
    },
    Parameter {
        name: "hold_velocity_gain",
        label: "Hold velocity gain",
        description: "Damp angular motion in the upright hold.",
        default: 2.0,
        min: 0.0,
        max: 8.0,
        step: 0.1,
    },
    Parameter {
        name: "target_energy",
        label: "Target energy",
        description: "Energy target for swing-up pumping.",
        default: 15.0,
        min: 5.0,
        max: 25.0,
        step: 0.5,
    },
];
const POINT_MASS: &[Parameter] = &[
    Parameter {
        name: "position_gain",
        label: "Position gain",
        description: "Pull strength toward the origin.",
        default: 2.0,
        min: 0.0,
        max: 5.0,
        step: 0.1,
    },
    Parameter {
        name: "velocity_gain",
        label: "Velocity gain",
        description: "Damping strength near the origin.",
        default: 1.5,
        min: 0.0,
        max: 5.0,
        step: 0.1,
    },
];
const FLAPPY: &[Parameter] = &[
    Parameter {
        name: "safety_margin",
        label: "Safety margin",
        description: "Keep this many rows from the ceiling and floor.",
        default: 0.5,
        min: 0.0,
        max: 2.0,
        step: 0.25,
    },
    Parameter {
        name: "search_budget",
        label: "Search budget",
        description: "Maximum search states expanded per decision.",
        default: 4096.0,
        min: 256.0,
        max: 16384.0,
        step: 256.0,
    },
];
const MOUNTAIN_CAR_CONTINUOUS: &[Parameter] = &[
    Parameter {
        name: "effort_amplitude",
        label: "Effort amplitude",
        description: "Magnitude of the energy-pumping effort.",
        default: 1.0,
        min: 0.1,
        max: 1.0,
        step: 0.05,
    },
    Parameter {
        name: "velocity_deadband",
        label: "Velocity deadband",
        description: "Use the uphill direction when speed is below this value.",
        default: 0.0,
        min: 0.0,
        max: 0.02,
        step: 0.001,
    },
];

/// Replace `action` with the controller's action for `env`'s observation and return true, or
/// return false, leaving `action` empty, when the observation does not match the layout.
#[must_use]
pub fn act(
    env: &str,
    obs: &[f32],
    memory: &mut Memory,
    scratch: &mut Scratch,
    action: &mut Vec<f32>,
) -> bool {
    let Some(settings) = schema(env) else {
        action.clear();
        return false;
    };
    let mut defaults = [0.0; 64];
    if settings.len() > defaults.len() {
        action.clear();
        return false;
    }
    for (value, parameter) in defaults.iter_mut().zip(settings) {
        *value = parameter.default;
    }
    act_with_values(
        env,
        obs,
        &defaults[..settings.len()],
        None,
        memory,
        scratch,
        action,
    )
}

/// Replace `action` with the configured controller's action. Invalid observations or a
/// configuration for another environment return false and leave `action` empty.
#[must_use]
pub fn act_configured(
    env: &str,
    obs: &[f32],
    config: &Config,
    memory: &mut Memory,
    scratch: &mut Scratch,
    action: &mut Vec<f32>,
) -> bool {
    if config.env != env || obs.iter().any(|value| !value.is_finite()) {
        action.clear();
        return false;
    }
    act_with_values(
        env,
        obs,
        config.values(),
        config.toy_plan.as_ref(),
        memory,
        scratch,
        action,
    )
}

fn act_with_values(
    env: &str,
    obs: &[f32],
    values: &[f32],
    toy_plan: Option<&toy::Prepared>,
    memory: &mut Memory,
    scratch: &mut Scratch,
    action: &mut Vec<f32>,
) -> bool {
    action.clear();
    if obs.iter().any(|value| !value.is_finite()) {
        return false;
    }
    let success = match (env, obs) {
        ("cartpole", &[x, x_dot, theta, theta_dot]) => {
            action.push(cart_pole(x, x_dot, theta, theta_dot, values));
            true
        }
        ("mountaincar", &[_, velocity]) => {
            action.push(if velocity >= values[0] { 2.0 } else { 0.0 });
            true
        }
        ("mountaincarcontinuous", &[position, velocity]) => {
            action.push(mountain_car_continuous(position, velocity, values));
            true
        }
        ("acrobot", &[_, _, _, _, dtheta1, _]) => {
            action.push(acrobot(dtheta1, values));
            true
        }
        ("pendulum", &[cos, sin, theta_dot]) => {
            action.push(pendulum(cos, sin, theta_dot, values));
            true
        }
        ("pointmass" | "pointmasseasy", &[x, y, vx, vy]) => {
            match (point_mass(x, vx, values), point_mass(y, vy, values)) {
                (Some(x), Some(y)) => {
                    action.extend([x, y]);
                    true
                }
                _ => false,
            }
        }
        ("flappy", frame) if frame.len() == FLAPPY_FRAME * FLAPPY_FRAME => {
            action.push(flappy::flappy(
                frame,
                memory,
                FlappyTurn::Plan(scratch),
                values,
            ));
            true
        }
        ("frozenlake" | "cliffwalking" | "taxi" | "blackjack" | "gridworld", _) => {
            if let Some(plan) = toy_plan {
                toy::act_prepared(env, obs, plan, action)
            } else {
                toy::act(env, obs, values, action)
            }
        }
        (
            "cartpoleswingup"
            | "cartpolebalance"
            | "cartpolebalancesparse"
            | "suiteswingup"
            | "suiteswingupsparse"
            | "pendulumswingup"
            | "acrobotswingup"
            | "acrobotswingupsparse"
            | "reachereasy"
            | "reacherhard"
            | "invertedpendulum"
            | "lander"
            | "landercontinuous"
            | "reacher"
            | "pusher",
            _,
        ) => physics::act(env, obs, values, action),
        _ => false,
    };
    if success && action.iter().all(|value| value.is_finite()) {
        true
    } else {
        action.clear();
        false
    }
}

/// Fold a step whose `action` another policy chose (the visitor, random play) into
/// `memory`, as if the controller had chosen it.
pub fn follow(env: &str, obs: &[f32], action: &[f32], memory: &mut Memory) {
    if env == "flappy" && obs.len() == FLAPPY_FRAME * FLAPPY_FRAME {
        let flap = action.first().is_some_and(|&value| value >= 0.5);
        let _ = flappy::flappy(
            obs,
            memory,
            FlappyTurn::Chosen(flap),
            &[FLAPPY_MARGIN, FLAPPY_SEARCH_BUDGET as f32],
        );
    }
}

/// Push towards the side the pole is falling, with weak cart-centering terms.
fn cart_pole(x: f32, x_dot: f32, theta: f32, theta_dot: f32, values: &[f32]) -> f32 {
    let drive = values[0] * x + values[1] * x_dot + values[2] * theta + values[3] * theta_dot;
    if drive > 0.0 { 1.0 } else { 0.0 }
}

/// Pump energy by torquing the elbow against the shoulder's swing (action 0 is -1, 2 is +1).
fn acrobot(dtheta1: f32, values: &[f32]) -> f32 {
    if dtheta1 > values[0] { 0.0 } else { 2.0 }
}

/// Energy-shaping swing-up, then a PD hold near the top (theta = 0 is upright). With the default
/// gravity 10, length 1 and mass 1 the dynamics are `theta'' = 15 sin(theta) + 3 u`.
pub(super) fn pendulum(cos: f32, sin: f32, theta_dot: f32, values: &[f32]) -> f32 {
    const MAX_TORQUE: f32 = 2.0;
    let theta = sin.atan2(cos);
    if cos > values[0] {
        let drive = -(values[1] * theta + values[2] * theta_dot);
        return if drive.is_finite() {
            drive.clamp(-MAX_TORQUE, MAX_TORQUE)
        } else {
            f32::NAN
        };
    }
    let energy = 0.5 * theta_dot * theta_dot + 15.0 * cos;
    let pump = (values[3] - energy) * theta_dot;
    // Dispatch rejects this sentinel and clears the action before any lane steps.
    // Saturation must not turn an overflowing control calculation into an admitted action.
    if !energy.is_finite() || !pump.is_finite() {
        return f32::NAN;
    }
    if pump >= 0.0 { MAX_TORQUE } else { -MAX_TORQUE }
}

/// Underdamped PD pull towards the origin on one axis, clamped to the action bound.
fn point_mass(position: f32, velocity: f32, values: &[f32]) -> Option<f32> {
    let action = -(values[0] * position + values[1] * velocity);
    action.is_finite().then(|| action.clamp(-1.0, 1.0))
}

fn mountain_car_continuous(position: f32, velocity: f32, values: &[f32]) -> f32 {
    let direction = if velocity.abs() > values[1] {
        velocity.signum()
    } else if (3.0 * position).cos() >= 0.0 {
        -1.0
    } else {
        1.0
    };
    direction * values[0]
}
