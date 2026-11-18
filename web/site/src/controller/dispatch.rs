use super::config::{Config, Parameter};
use super::flappy::{
    FLAPPY_FRAME, FLAPPY_MARGIN, FLAPPY_SEARCH_BUDGET, FailedStates, FlappyMemory, FlappyTurn,
};
use super::pixels::MazeMemory;
use super::toy::Prepared;
use super::{catalog, flappy, physics, pixels, toy};

/// A lane's controller state, carried across its steps and cleared when its episode resets. Steps
/// another policy chooses still reach it through [`follow`], so the controller can take over in
/// the middle of an episode. Only controllers that cannot act on one observation keep any.
#[derive(Clone, Debug, Default)]
pub enum Memory {
    /// No controller state needs to persist between decisions.
    #[default]
    Empty,
    /// State retained by the Flappy controller across frames.
    Flappy(FlappyMemory),
    /// Exploration state derived from maze images and the actions already taken.
    Maze(MazeMemory),
}

impl Memory {
    /// Clear any state retained from the current episode.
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
#[must_use]
pub fn covers(env: &str) -> bool {
    schema(env).is_some()
}

/// Ordered heuristic settings for an environment.
#[must_use]
pub fn schema(env: &str) -> Option<&'static [Parameter]> {
    match env {
        "mountaincar" => Some(MOUNTAIN_CAR_CONTINUOUS),
        "pendulum" => Some(PENDULUM),
        "pointmass" => Some(POINT_MASS),
        "flappy" => Some(FLAPPY),
        _ => toy::schema(env)
            .or_else(|| physics::schema(env))
            .or_else(|| catalog::schema(env)),
    }
}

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
    toy_plan: Option<&Prepared>,
    memory: &mut Memory,
    scratch: &mut Scratch,
    action: &mut Vec<f32>,
) -> bool {
    action.clear();
    if obs.iter().any(|value| !value.is_finite()) {
        return false;
    }
    let success = match (env, obs) {
        ("mountaincar", &[position, velocity]) => {
            action.push(mountain_car_continuous(position, velocity, values));
            true
        }
        ("pendulum", &[cos, sin, theta_dot]) => {
            action.push(pendulum(cos, sin, theta_dot, values));
            true
        }
        ("pointmass", &[x, y, vx, vy]) => {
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
        ("taxi" | "blackjack" | "gridworld", _) => {
            if let Some(plan) = toy_plan {
                toy::act_prepared(env, obs, plan, action)
            } else {
                toy::act(env, obs, values, action)
            }
        }
        ("cartpole" | "acrobot" | "lander" | "reacher" | "pusher", _) => {
            physics::act(env, obs, values, action)
        }
        ("maze", frame) if frame.len() == 3072 => {
            action.push(pixels::maze(frame, memory, values[0]));
            true
        }
        _ => catalog::act(env, obs, values, action),
    };
    if success && action.iter().all(|value| value.is_finite()) {
        true
    } else {
        action.clear();
        false
    }
}

/// Fold a step whose `action` another policy chose (the visitor, random play) into
/// `memory`. Flappy observes it; maze navigation discards commanded odometry and re-anchors
/// from the next image on takeover.
pub fn follow(env: &str, obs: &[f32], action: &[f32], memory: &mut Memory) {
    if env == "maze" && obs.len() == 3072 {
        pixels::follow_maze(memory);
    }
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
