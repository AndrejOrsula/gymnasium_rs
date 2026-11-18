//! The one owner of MountainCarContinuous's physics, reset distribution, and declared bounds.
//!
//! See [`super::pendulum_params`] for the mutability rule this follows. Here it leaves four
//! fields static: the two position limits and the speed clamp are the observation space's bounds,
//! and the action limits are the action space's.
//!
//! `goal_position` and `goal_velocity` are dynamic even though they change termination, because
//! termination is not a space: an agent's buffers and its policy head are unaffected by moving
//! the goal, which is exactly what a curriculum wants to move.

use gymnasium_core::{GymnasiumResult, ParamMutability, Scale};

use super::mountain_car_params::TrackRules;
use super::params_spec::{self, params_spec};

pub(crate) const DEFAULT_MIN_POSITION: f64 = -1.2;
pub(crate) const DEFAULT_MAX_POSITION: f64 = 0.6;
pub(crate) const DEFAULT_MAX_SPEED: f64 = 0.07;
pub(crate) const DEFAULT_GOAL_POSITION: f64 = 0.45;
pub(crate) const DEFAULT_POWER: f64 = 0.0015;
pub(crate) const DEFAULT_GRAVITY: f64 = 0.0025;
pub(crate) const DEFAULT_MIN_ACTION: f32 = -1.0;
pub(crate) const DEFAULT_MAX_ACTION: f32 = 1.0;
pub(crate) const DEFAULT_RESET_LOW: f64 = -0.6;
pub(crate) const DEFAULT_RESET_HIGH: f64 = -0.4;

params_spec! {
    /// MountainCarContinuous's parameters.
    pub struct MountainCarContinuousParams {
        /// Engine power per unit of applied force.
        power: f64 [IDX_POWER] = field(DEFAULT_POWER, (1.0e-9, 1.0))
            .with_default_range(0.0005, 0.005)
            .with_scale(Scale::Log)
            .with_doc("engine power per unit of applied force"),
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
        /// Inclusive-exclusive `[low, high)` range the initial position is drawn from.
        reset_low: f64 [IDX_RESET_LOW] = field(
            DEFAULT_RESET_LOW,
            (DEFAULT_MIN_POSITION, DEFAULT_MAX_POSITION),
        )
            .with_default_range(-0.7, -0.55)
            .with_doc("lower end of the uniform initial-position draw"),
        /// Upper end of the initial-position draw.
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
        /// Action-space lower bound.
        min_action: f64 [IDX_MIN_ACTION] = field(DEFAULT_MIN_ACTION as f64, (-1.0e3, 0.0))
            .with_mutability(ParamMutability::Static)
            .with_default_range(-2.0, -1.0)
            .with_doc("action-space lower bound"),
        /// Action-space upper bound.
        max_action: f64 [IDX_MAX_ACTION] = field(DEFAULT_MAX_ACTION as f64, (0.0, 1.0e3))
            .with_mutability(ParamMutability::Static)
            .with_default_range(1.0, 2.0)
            .with_doc("action-space upper bound"),
    }

    /// Number of `f32` slots one lane occupies in the device parameter buffer.
    count MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT;

    /// MountainCarContinuous's declared schema, in flat-vector order.
    schema MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA;

    /// MountainCarContinuous's declared level schema: what an environment designer proposes,
    /// the searchable parameters followed by one field per initial-state component.
    level MOUNTAIN_CAR_CONTINUOUS_LEVEL_SCHEMA = [
        power, gravity, goal_position, goal_velocity, reset_low, reset_high;
        init_position = field(DEFAULT_RESET_LOW, (DEFAULT_MIN_POSITION, DEFAULT_MAX_POSITION))
            .with_default_range(DEFAULT_RESET_LOW, DEFAULT_RESET_HIGH)
            .with_doc("initial position along the valley"),
        init_velocity = field(0.0, (-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED))
            .with_default_range(-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED)
            .with_doc("initial velocity"),
    ];

    validate cross_field_rules;
}

impl MountainCarContinuousParams {
    /// The cross-field rules `validate` runs: the shared track rules, then the action bounds.
    fn cross_field_rules(&self) -> GymnasiumResult<()> {
        const ENV: &str = "MountainCarContinuous";
        TrackRules {
            reset_low: self.reset_low,
            reset_high: self.reset_high,
            min_position: self.min_position,
            max_position: self.max_position,
            goal_position: self.goal_position,
            goal_velocity: self.goal_velocity,
            max_speed: self.max_speed,
        }
        .check(ENV)?;
        params_spec::ensure_below(
            ENV,
            ("min_action", self.min_action),
            ("max_action", self.max_action),
        )
    }

    /// The action bounds in the `f32` precision the action space uses.
    #[must_use]
    pub fn action_bounds_f32(&self) -> (f32, f32) {
        (self.min_action as f32, self.max_action as f32)
    }
}

#[cfg(test)]
mod tests {
    use gymnasium_core::EnvParams;

    use super::*;

    #[test]
    fn defaults_match_the_gymnasium_reference_values() {
        let params = MountainCarContinuousParams::defaults();
        assert_eq!(params.power, 0.0015);
        assert_eq!(params.gravity, 0.0025);
        assert_eq!(params.goal_position, 0.45);
        assert_eq!(params.goal_velocity, 0.0);
        assert_eq!(params.reset_low, -0.6);
        assert_eq!(params.reset_high, -0.4);
        assert_eq!(params.min_position, -1.2);
        assert_eq!(params.max_position, 0.6);
        assert_eq!(params.max_speed, 0.07);
        assert_eq!(params.action_bounds_f32(), (-1.0_f32, 1.0_f32));
    }

    #[test]
    fn the_space_bounds_are_static_and_the_goal_is_not() {
        for name in [
            "min_position",
            "max_position",
            "max_speed",
            "min_action",
            "max_action",
        ] {
            assert_eq!(
                MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA
                    .field(name)
                    .expect("static schema contains each listed field")
                    .mutability,
                ParamMutability::Static,
                "{name} is a published space bound"
            );
        }
        // Moving the goal changes termination, not a space, so a curriculum may move it freely.
        for name in ["goal_position", "goal_velocity", "power", "gravity"] {
            assert!(
                MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA
                    .field(name)
                    .expect("dynamic schema contains each listed field")
                    .mutability
                    .is_dynamic()
            );
        }
    }

    #[test]
    fn an_inverted_or_off_track_reset_range_is_rejected() {
        let mut params = MountainCarContinuousParams::defaults();
        params.reset_low = -0.3;
        assert!(params.validate().is_err(), "inverted range must be refused");

        let mut params = MountainCarContinuousParams::defaults();
        params.reset_low = -1.5;
        assert!(
            MountainCarContinuousParams::from_values_checked(&params.to_values()).is_err(),
            "a draw outside the track must be refused"
        );
    }

    #[test]
    fn an_unreachable_goal_velocity_is_rejected() {
        // The clamp itself is attainable, so it is the boundary and must be accepted.
        let mut params = MountainCarContinuousParams::defaults();
        params.goal_velocity = DEFAULT_MAX_SPEED;
        assert!(params.validate().is_ok(), "the clamp itself is reachable");
        assert!(MountainCarContinuousParams::from_values_checked(&params.to_values()).is_ok());

        // Anything past it can never be reached, so the episode could never terminate. The
        // per-field domain catches this at the default clamp, and `validate` catches it when the
        // clamp itself was widened at construction.
        params.goal_velocity = DEFAULT_MAX_SPEED * 2.0;
        assert!(
            MountainCarContinuousParams::from_values_checked(&params.to_values()).is_err(),
            "a goal velocity beyond the clamp must be refused"
        );

        let mut widened = MountainCarContinuousParams::defaults();
        widened.max_speed = 1.0;
        widened.goal_velocity = 0.5;
        assert!(widened.validate().is_ok());
        widened.goal_velocity = 2.0;
        assert!(
            widened.validate().is_err(),
            "validate must catch it even when the clamp was widened"
        );
    }

    #[test]
    fn a_goal_above_a_custom_track_is_rejected() {
        let mut params = MountainCarContinuousParams {
            max_position: 0.4,
            goal_position: 0.4,
            ..MountainCarContinuousParams::default()
        };
        assert!(params.validate().is_ok(), "the right wall is reachable");
        params.goal_position = 0.45;
        let error = params
            .validate()
            .expect_err("goal above custom track must be rejected")
            .to_string();
        assert!(
            error.contains("goal_position") && error.contains("unreachable"),
            "{error}"
        );
    }

    /// Pins the exact `f32` device values of the defaults. If a default moves,
    /// this fails before any GPU agreement test does, and says which number moved.
    #[test]
    fn the_f32_casts_equal_the_literals_the_resident_kernel_baked() {
        let device = MountainCarContinuousParams::defaults().to_f32_values();
        assert_eq!(device[IDX_POWER], 0.0015_f32);
        assert_eq!(device[IDX_GRAVITY], 0.0025_f32);
        assert_eq!(device[IDX_GOAL_POSITION], 0.45_f32);
        assert_eq!(device[IDX_GOAL_VELOCITY], 0.0_f32);
        assert_eq!(device[IDX_RESET_LOW], -0.6_f32);
        assert_eq!(device[IDX_RESET_HIGH], -0.4_f32);
        assert_eq!(device[IDX_MIN_POSITION], -1.2_f32);
        assert_eq!(device[IDX_MAX_POSITION], 0.6_f32);
        assert_eq!(device[IDX_MAX_SPEED], 0.07_f32);
        assert_eq!(device[IDX_MIN_ACTION], -1.0_f32);
        assert_eq!(device[IDX_MAX_ACTION], 1.0_f32);
    }
}
