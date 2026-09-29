//! The one owner of MountainCarContinuous's physics, reset distribution, and declared bounds.
//!
//! See [`super::pendulum_params`] for the mutability rule this follows. Here it leaves four
//! fields static: the two position limits and the speed clamp are the observation space's bounds,
//! and the action limits are the action space's.
//!
//! `goal_position` and `goal_velocity` are dynamic even though they change termination, because
//! termination is not a space: an agent's buffers and its policy head are unaffected by moving
//! the goal, which is exactly what a curriculum wants to move.

use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, ParamField, ParamKind, ParamMutability,
    ParamSchema, Scale,
};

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

/// MountainCarContinuous's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MountainCarContinuousParams {
    /// Engine power per unit of applied force.
    pub power: f64,
    /// Hill gravity coefficient.
    pub gravity: f64,
    /// Position at or beyond which the episode can terminate.
    pub goal_position: f64,
    /// Minimum velocity required, alongside the goal position, to terminate.
    pub goal_velocity: f64,
    /// Inclusive-exclusive `[low, high)` range the initial position is drawn from.
    pub reset_low: f64,
    /// Upper end of the initial-position draw.
    pub reset_high: f64,
    /// Track's left wall; also the observation-space lower bound.
    pub min_position: f64,
    /// Track's right wall; also the observation-space upper bound.
    pub max_position: f64,
    /// Velocity clamp; also the observation-space bound.
    pub max_speed: f64,
    /// Action-space lower bound.
    pub min_action: f64,
    /// Action-space upper bound.
    pub max_action: f64,
}

const FIELDS: &[ParamField] = &[
    ParamField::new("power", ParamKind::F64, DEFAULT_POWER, (1.0e-9, 1.0))
        .with_default_range(0.0005, 0.005)
        .with_scale(Scale::Log)
        .with_doc("engine power per unit of applied force"),
    ParamField::new("gravity", ParamKind::F64, DEFAULT_GRAVITY, (0.0, 1.0))
        .with_default_range(0.001, 0.005)
        .with_doc("hill gravity coefficient"),
    ParamField::new(
        "goal_position",
        ParamKind::F64,
        DEFAULT_GOAL_POSITION,
        (DEFAULT_MIN_POSITION, DEFAULT_MAX_POSITION),
    )
    .with_default_range(0.3, 0.55)
    .with_doc("position at or beyond which the episode can terminate"),
    ParamField::new(
        "goal_velocity",
        ParamKind::F64,
        0.0,
        (-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED),
    )
    .with_default_range(0.0, 0.03)
    .with_doc("minimum velocity required, alongside the goal position, to terminate"),
    ParamField::new(
        "reset_low",
        ParamKind::F64,
        DEFAULT_RESET_LOW,
        (DEFAULT_MIN_POSITION, DEFAULT_MAX_POSITION),
    )
    .with_default_range(-0.7, -0.55)
    .with_doc("lower end of the uniform initial-position draw"),
    ParamField::new(
        "reset_high",
        ParamKind::F64,
        DEFAULT_RESET_HIGH,
        (DEFAULT_MIN_POSITION, DEFAULT_MAX_POSITION),
    )
    .with_default_range(-0.5, -0.3)
    .with_doc("upper end of the uniform initial-position draw"),
    ParamField::new(
        "min_position",
        ParamKind::F64,
        DEFAULT_MIN_POSITION,
        (-1.0e3, 0.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(-2.0, -1.0)
    .with_doc("track's left wall; also the observation-space lower bound"),
    ParamField::new(
        "max_position",
        ParamKind::F64,
        DEFAULT_MAX_POSITION,
        (0.0, 1.0e3),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(0.5, 1.0)
    .with_doc("track's right wall; also the observation-space upper bound"),
    ParamField::new(
        "max_speed",
        ParamKind::F64,
        DEFAULT_MAX_SPEED,
        (1.0e-6, 1.0e3),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(0.05, 0.1)
    .with_doc("velocity clamp; also the observation-space bound"),
    ParamField::new(
        "min_action",
        ParamKind::F64,
        DEFAULT_MIN_ACTION as f64,
        (-1.0e3, 0.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(-2.0, -1.0)
    .with_doc("action-space lower bound"),
    ParamField::new(
        "max_action",
        ParamKind::F64,
        DEFAULT_MAX_ACTION as f64,
        (0.0, 1.0e3),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(1.0, 2.0)
    .with_doc("action-space upper bound"),
];

/// Index of each field in the flat vector and in the per-lane device parameter buffer.
///
/// The resident kernel reads `params[lane * MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT + k]`, so these
/// indices are a device-side contract, not an implementation detail.
pub const IDX_POWER: usize = 0;
/// See [`IDX_POWER`].
pub const IDX_GRAVITY: usize = 1;
/// See [`IDX_POWER`].
pub const IDX_GOAL_POSITION: usize = 2;
/// See [`IDX_POWER`].
pub const IDX_GOAL_VELOCITY: usize = 3;
/// See [`IDX_POWER`].
pub const IDX_RESET_LOW: usize = 4;
/// See [`IDX_POWER`].
pub const IDX_RESET_HIGH: usize = 5;
/// See [`IDX_POWER`].
pub const IDX_MIN_POSITION: usize = 6;
/// See [`IDX_POWER`].
pub const IDX_MAX_POSITION: usize = 7;
/// See [`IDX_POWER`].
pub const IDX_MAX_SPEED: usize = 8;
/// See [`IDX_POWER`].
pub const IDX_MIN_ACTION: usize = 9;
/// See [`IDX_POWER`].
pub const IDX_MAX_ACTION: usize = 10;

/// Number of `f32` slots one lane occupies in the device parameter buffer.
pub const MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT: usize = 11;

/// MountainCarContinuous's declared schema, in flat-vector order.
pub const MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA: ParamSchema = ParamSchema::new(FIELDS);

/// MountainCarContinuous's level fields: the searchable parameters, then one field per initial-state component.
///
/// The parameter half is written as `FIELDS[..]` rather than re-declared, so the two schemas
/// cannot drift: there is one declaration of each field and the level schema borrows it.
const LEVEL_FIELDS: &[ParamField] = &[
    FIELDS[IDX_POWER],
    FIELDS[IDX_GRAVITY],
    FIELDS[IDX_GOAL_POSITION],
    FIELDS[IDX_GOAL_VELOCITY],
    FIELDS[IDX_RESET_LOW],
    FIELDS[IDX_RESET_HIGH],
    ParamField::new(
        "init_position",
        ParamKind::F64,
        DEFAULT_RESET_LOW,
        (DEFAULT_MIN_POSITION, DEFAULT_MAX_POSITION),
    )
    .with_default_range(DEFAULT_RESET_LOW, DEFAULT_RESET_HIGH)
    .with_doc("initial position along the valley"),
    ParamField::new(
        "init_velocity",
        ParamKind::F64,
        0.0,
        (-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED),
    )
    .with_default_range(-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED)
    .with_doc("initial velocity"),
];

/// MountainCarContinuous's declared level schema: what an environment designer proposes.
pub const MOUNTAIN_CAR_CONTINUOUS_LEVEL_SCHEMA: ParamSchema = ParamSchema::new(LEVEL_FIELDS);

impl Default for MountainCarContinuousParams {
    fn default() -> Self {
        Self {
            power: DEFAULT_POWER,
            gravity: DEFAULT_GRAVITY,
            goal_position: DEFAULT_GOAL_POSITION,
            goal_velocity: 0.0,
            reset_low: DEFAULT_RESET_LOW,
            reset_high: DEFAULT_RESET_HIGH,
            min_position: DEFAULT_MIN_POSITION,
            max_position: DEFAULT_MAX_POSITION,
            max_speed: DEFAULT_MAX_SPEED,
            min_action: DEFAULT_MIN_ACTION as f64,
            max_action: DEFAULT_MAX_ACTION as f64,
        }
    }
}

impl EnvParams for MountainCarContinuousParams {
    fn schema() -> ParamSchema {
        MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA
    }

    fn level_schema() -> ParamSchema {
        MOUNTAIN_CAR_CONTINUOUS_LEVEL_SCHEMA
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.power,
            self.gravity,
            self.goal_position,
            self.goal_velocity,
            self.reset_low,
            self.reset_high,
            self.min_position,
            self.max_position,
            self.max_speed,
            self.min_action,
            self.max_action,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            power: values[0],
            gravity: values[1],
            goal_position: values[2],
            goal_velocity: values[3],
            reset_low: values[4],
            reset_high: values[5],
            min_position: values[6],
            max_position: values[7],
            max_speed: values[8],
            min_action: values[9],
            max_action: values[10],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        // The draw is `[low, high)`, so equal bounds are an empty range, not a point mass.
        if self.reset_low >= self.reset_high {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCarContinuous reset_low ({}) must be strictly below reset_high ({})",
                self.reset_low, self.reset_high
            )));
        }
        if self.min_position >= self.max_position {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCarContinuous min_position ({}) must be strictly below max_position ({})",
                self.min_position, self.max_position
            )));
        }
        // A draw outside the track would put the first observation outside the declared space.
        if self.reset_low < self.min_position || self.reset_high > self.max_position {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCarContinuous reset range [{}, {}) must stay inside the track [{}, {}]",
                self.reset_low, self.reset_high, self.min_position, self.max_position
            )));
        }
        // Position is clamped to `max_position` before the terminal predicate is evaluated.
        if self.goal_position > self.max_position {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCarContinuous goal_position ({}) is unreachable above the track maximum ({})",
                self.goal_position, self.max_position
            )));
        }
        if self.goal_velocity.abs() > self.max_speed {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCarContinuous goal_velocity ({}) is unreachable: it exceeds max_speed ({})",
                self.goal_velocity, self.max_speed
            )));
        }
        if self.min_action >= self.max_action {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCarContinuous min_action ({}) must be strictly below max_action ({})",
                self.min_action, self.max_action
            )));
        }
        Ok(())
    }
}

impl MountainCarContinuousParams {
    /// The action bounds in the `f32` precision the action space uses.
    #[must_use]
    pub fn action_bounds_f32(&self) -> (f32, f32) {
        (self.min_action as f32, self.max_action as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_is_well_formed() {
        MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA
            .validate_schema()
            .expect("MountainCarContinuous schema is well formed");
    }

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
                    .unwrap()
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
                    .unwrap()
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
        let error = params.validate().unwrap_err().to_string();
        assert!(
            error.contains("goal_position") && error.contains("unreachable"),
            "{error}"
        );
    }

    #[test]
    fn every_corner_of_the_default_randomization_box_is_valid() {
        let schema = MountainCarContinuousParams::schema();
        let low: Vec<f64> = schema
            .fields()
            .iter()
            .map(|field| field.default_range.0)
            .collect();
        let high: Vec<f64> = schema
            .fields()
            .iter()
            .map(|field| field.default_range.1)
            .collect();
        for corner in [low, high] {
            MountainCarContinuousParams::from_values_checked(&corner)
                .expect("every corner of the default randomization box must be valid");
        }
    }

    /// The resident kernel indexes the device buffer by these constants, so a reordering of the
    /// schema that left them alone would silently feed the kernel the wrong field.
    #[test]
    fn the_index_table_matches_the_schema_declaration_order() {
        let expected = [
            (IDX_POWER, "power"),
            (IDX_GRAVITY, "gravity"),
            (IDX_GOAL_POSITION, "goal_position"),
            (IDX_GOAL_VELOCITY, "goal_velocity"),
            (IDX_RESET_LOW, "reset_low"),
            (IDX_RESET_HIGH, "reset_high"),
            (IDX_MIN_POSITION, "min_position"),
            (IDX_MAX_POSITION, "max_position"),
            (IDX_MAX_SPEED, "max_speed"),
            (IDX_MIN_ACTION, "min_action"),
            (IDX_MAX_ACTION, "max_action"),
        ];
        assert_eq!(
            MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA.fields().len(),
            MOUNTAIN_CAR_CONTINUOUS_PARAM_COUNT
        );
        for (index, name) in expected {
            assert_eq!(
                MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA.fields()[index].name,
                name
            );
            assert_eq!(
                MOUNTAIN_CAR_CONTINUOUS_PARAM_SCHEMA.index_of(name),
                Some(index)
            );
        }
    }

    /// The exact `f32` values the resident kernel used to bake as literals. If a default moves,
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
