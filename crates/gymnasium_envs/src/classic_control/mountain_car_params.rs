//! The one owner of MountainCar's physics, reset distribution, and declared bounds.
//!
//! The discrete twin of [`super::mountain_car_continuous_params`]. It differs in two published
//! values, the goal position (`0.5` here, `0.45` there) and the force model (a fixed impulse per
//! action rather than a continuous power), so the two owners are deliberately separate rather
//! than one shared type with conditional fields.

use gymnasium_core::{GymnasiumError, GymnasiumResult, ParamMutability, Scale};

use super::params_spec::{self, params_spec};

pub(crate) const DEFAULT_MIN_POSITION: f64 = -1.2;
pub(crate) const DEFAULT_MAX_POSITION: f64 = 0.6;
pub(crate) const DEFAULT_MAX_SPEED: f64 = 0.07;
pub(crate) const DEFAULT_GOAL_POSITION: f64 = 0.5;
pub(crate) const DEFAULT_FORCE: f64 = 0.001;
pub(crate) const DEFAULT_GRAVITY: f64 = 0.0025;
pub(crate) const DEFAULT_RESET_LOW: f64 = -0.6;
pub(crate) const DEFAULT_RESET_HIGH: f64 = -0.4;

params_spec! {
    /// MountainCar's parameters.
    pub struct MountainCarParams {
        /// Impulse each non-neutral action applies.
        force: f64 [IDX_FORCE] = field(DEFAULT_FORCE, (1.0e-9, 1.0))
            .with_default_range(0.0005, 0.005)
            .with_scale(Scale::Log)
            .with_doc("impulse each non-neutral action applies"),
        /// Hill gravity coefficient.
        gravity: f64 [IDX_GRAVITY] = field(DEFAULT_GRAVITY, (0.0, 1.0))
            .with_default_range(0.001, 0.005)
            .with_doc("hill gravity coefficient"),
        /// Position at or beyond which the episode can terminate.
        goal_position: f64 [IDX_GOAL_POSITION] = field(
            DEFAULT_GOAL_POSITION,
            (DEFAULT_MIN_POSITION, DEFAULT_MAX_POSITION),
        )
            .with_default_range(0.3, 0.55)
            .with_doc("position at or beyond which the episode can terminate"),
        /// Minimum velocity required, alongside the goal position, to terminate.
        goal_velocity: f64 [IDX_GOAL_VELOCITY] = field(
            0.0,
            (-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED),
        )
            .with_default_range(0.0, 0.03)
            .with_doc("minimum velocity required, alongside the goal position, to terminate"),
        /// Lower end of the uniform initial-position draw.
        reset_low: f64 [IDX_RESET_LOW] = field(
            DEFAULT_RESET_LOW,
            (DEFAULT_MIN_POSITION, DEFAULT_MAX_POSITION),
        )
            .with_default_range(-0.7, -0.55)
            .with_doc("lower end of the uniform initial-position draw"),
        /// Upper end of that draw.
        reset_high: f64 [IDX_RESET_HIGH] = field(
            DEFAULT_RESET_HIGH,
            (DEFAULT_MIN_POSITION, DEFAULT_MAX_POSITION),
        )
            .with_default_range(-0.5, -0.3)
            .with_doc("upper end of the uniform initial-position draw"),
        /// Track's left wall; also the observation-space lower bound.
        min_position: f64 [IDX_MIN_POSITION] = field(DEFAULT_MIN_POSITION, (-1.0e3, 0.0))
            .with_mutability(ParamMutability::Static)
            .with_default_range(-2.0, -1.0)
            .with_doc("track's left wall; also the observation-space lower bound"),
        /// Track's right wall; also the observation-space upper bound.
        max_position: f64 [IDX_MAX_POSITION] = field(DEFAULT_MAX_POSITION, (0.0, 1.0e3))
            .with_mutability(ParamMutability::Static)
            .with_default_range(0.5, 1.0)
            .with_doc("track's right wall; also the observation-space upper bound"),
        /// Velocity clamp; also the observation-space bound.
        max_speed: f64 [IDX_MAX_SPEED] = field(DEFAULT_MAX_SPEED, (1.0e-6, 1.0e3))
            .with_mutability(ParamMutability::Static)
            .with_default_range(0.05, 0.1)
            .with_doc("velocity clamp; also the observation-space bound"),
    }

    /// Number of `f32` slots one lane occupies in the device parameter buffer.
    count MOUNTAIN_CAR_PARAM_COUNT;

    /// MountainCar's declared schema, in flat-vector order.
    schema MOUNTAIN_CAR_PARAM_SCHEMA;

    /// MountainCar's declared level schema: what an environment designer proposes, the
    /// searchable parameters followed by one field per initial-state component.
    level MOUNTAIN_CAR_LEVEL_SCHEMA = [
        force, gravity, goal_position, goal_velocity, reset_low, reset_high;
        init_position = field(DEFAULT_RESET_LOW, (DEFAULT_MIN_POSITION, DEFAULT_MAX_POSITION))
            .with_default_range(DEFAULT_RESET_LOW, DEFAULT_RESET_HIGH)
            .with_doc("initial position along the valley"),
        init_velocity = field(0.0, (-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED))
            .with_default_range(-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED)
            .with_doc("initial velocity"),
    ];

    validate cross_field_rules;
}

impl MountainCarParams {
    /// The cross-field rules `validate` runs: the track rules both MountainCar twins share.
    fn cross_field_rules(&self) -> GymnasiumResult<()> {
        TrackRules {
            reset_low: self.reset_low,
            reset_high: self.reset_high,
            min_position: self.min_position,
            max_position: self.max_position,
            goal_position: self.goal_position,
            goal_velocity: self.goal_velocity,
            max_speed: self.max_speed,
        }
        .check("MountainCar")
    }
}

/// The track fields both MountainCar twins publish, and the cross-field rules over them.
///
/// The discrete and continuous owners stay separate types (their goals and force models differ),
/// but their track rules and messages are one contract, so they are stated once here.
pub(crate) struct TrackRules {
    pub(crate) reset_low: f64,
    pub(crate) reset_high: f64,
    pub(crate) min_position: f64,
    pub(crate) max_position: f64,
    pub(crate) goal_position: f64,
    pub(crate) goal_velocity: f64,
    pub(crate) max_speed: f64,
}

impl TrackRules {
    /// Check the track rules in reporting order, naming `env` in every message.
    pub(crate) fn check(&self, env: &str) -> GymnasiumResult<()> {
        // The draw is `[low, high)`, so equal bounds are an empty range, not a point mass.
        params_spec::ensure_below(
            env,
            ("reset_low", self.reset_low),
            ("reset_high", self.reset_high),
        )?;
        params_spec::ensure_below(
            env,
            ("min_position", self.min_position),
            ("max_position", self.max_position),
        )?;
        // A draw outside the track would put the first observation outside the declared space.
        if self.reset_low < self.min_position || self.reset_high > self.max_position {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "{env} reset range [{}, {}) must stay inside the track [{}, {}]",
                self.reset_low, self.reset_high, self.min_position, self.max_position
            )));
        }
        // Position is clamped to `max_position` before the terminal predicate is evaluated.
        if self.goal_position > self.max_position {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "{env} goal_position ({}) is unreachable above the track maximum ({})",
                self.goal_position, self.max_position
            )));
        }
        if self.goal_velocity.abs() > self.max_speed {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "{env} goal_velocity ({}) is unreachable: it exceeds max_speed ({})",
                self.goal_velocity, self.max_speed
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use gymnasium_core::EnvParams;

    use super::super::mountain_car_continuous_params::MountainCarContinuousParams;
    use super::*;

    #[test]
    fn defaults_match_the_gymnasium_reference_values() {
        let params = MountainCarParams::defaults();
        assert_eq!(params.force, 0.001);
        assert_eq!(params.gravity, 0.0025);
        assert_eq!(params.goal_position, 0.5);
        assert_eq!(params.goal_velocity, 0.0);
        assert_eq!(params.reset_low, -0.6);
        assert_eq!(params.reset_high, -0.4);
        assert_eq!(params.min_position, -1.2);
        assert_eq!(params.max_position, 0.6);
        assert_eq!(params.max_speed, 0.07);
    }

    /// The discrete and continuous variants really do differ in the goal, which is why they have
    /// separate owners rather than one shared type.
    #[test]
    fn the_goal_differs_from_the_continuous_variant() {
        assert_eq!(MountainCarParams::defaults().goal_position, 0.5);
        assert_eq!(MountainCarContinuousParams::defaults().goal_position, 0.45);
    }

    #[test]
    fn a_goal_above_a_custom_track_is_rejected() {
        let mut params = MountainCarParams {
            max_position: 0.4,
            goal_position: 0.4,
            ..MountainCarParams::default()
        };
        assert!(params.validate().is_ok(), "the right wall is reachable");
        params.goal_position = 0.5;
        let error = params.validate().unwrap_err().to_string();
        assert!(
            error.contains("goal_position") && error.contains("unreachable"),
            "{error}"
        );
    }
}
