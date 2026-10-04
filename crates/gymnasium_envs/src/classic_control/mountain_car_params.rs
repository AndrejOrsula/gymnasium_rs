//! The one owner of MountainCar's physics, reset distribution, and declared bounds.
//!
//! The discrete twin of [`super::mountain_car_continuous_params`]. It differs in two published
//! values, the goal position (`0.5` here, `0.45` there) and the force model (a fixed impulse per
//! action rather than a continuous power), so the two owners are deliberately separate rather
//! than one shared type with conditional fields.

use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, ParamField, ParamKind, ParamMutability,
    ParamSchema, Scale,
};

pub(crate) const DEFAULT_MIN_POSITION: f64 = -1.2;
pub(crate) const DEFAULT_MAX_POSITION: f64 = 0.6;
pub(crate) const DEFAULT_MAX_SPEED: f64 = 0.07;
pub(crate) const DEFAULT_GOAL_POSITION: f64 = 0.5;
pub(crate) const DEFAULT_FORCE: f64 = 0.001;
pub(crate) const DEFAULT_GRAVITY: f64 = 0.0025;
pub(crate) const DEFAULT_RESET_LOW: f64 = -0.6;
pub(crate) const DEFAULT_RESET_HIGH: f64 = -0.4;

/// MountainCar's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MountainCarParams {
    /// Impulse each non-neutral action applies.
    pub force: f64,
    /// Hill gravity coefficient.
    pub gravity: f64,
    /// Position at or beyond which the episode can terminate.
    pub goal_position: f64,
    /// Minimum velocity required, alongside the goal position, to terminate.
    pub goal_velocity: f64,
    /// Lower end of the uniform initial-position draw.
    pub reset_low: f64,
    /// Upper end of that draw.
    pub reset_high: f64,
    /// Track's left wall; also the observation-space lower bound.
    pub min_position: f64,
    /// Track's right wall; also the observation-space upper bound.
    pub max_position: f64,
    /// Velocity clamp; also the observation-space bound.
    pub max_speed: f64,
}

const FIELDS: &[ParamField] = &[
    ParamField::new("force", ParamKind::F64, DEFAULT_FORCE, (1.0e-9, 1.0))
        .with_default_range(0.0005, 0.005)
        .with_scale(Scale::Log)
        .with_doc("impulse each non-neutral action applies"),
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
];

/// MountainCar's declared schema, in flat-vector order.
/// Index of each field in the flat vector, so the level schema below can borrow a declaration
/// rather than repeat it.
pub const IDX_FORCE: usize = 0;
/// See [`IDX_FORCE`].
pub const IDX_GRAVITY: usize = 1;
/// See [`IDX_FORCE`].
pub const IDX_GOAL_POSITION: usize = 2;
/// See [`IDX_FORCE`].
pub const IDX_GOAL_VELOCITY: usize = 3;
/// See [`IDX_FORCE`].
pub const IDX_RESET_LOW: usize = 4;
/// See [`IDX_FORCE`].
pub const IDX_RESET_HIGH: usize = 5;
/// See [`IDX_FORCE`].
pub const IDX_MIN_POSITION: usize = 6;
/// See [`IDX_FORCE`].
pub const IDX_MAX_POSITION: usize = 7;
/// See [`IDX_FORCE`].
pub const IDX_MAX_SPEED: usize = 8;

/// Number of `f32` slots one lane occupies in the device parameter buffer.
pub const MOUNTAIN_CAR_PARAM_COUNT: usize = 9;

pub const MOUNTAIN_CAR_PARAM_SCHEMA: ParamSchema = ParamSchema::new(FIELDS);

/// MountainCar's level fields: the searchable parameters, then one field per initial-state component.
///
/// The parameter half is written as `FIELDS[..]` rather than re-declared, so the two schemas
/// cannot drift: there is one declaration of each field and the level schema borrows it.
const LEVEL_FIELDS: &[ParamField] = &[
    FIELDS[IDX_FORCE],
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

/// MountainCar's declared level schema: what an environment designer proposes.
pub const MOUNTAIN_CAR_LEVEL_SCHEMA: ParamSchema = ParamSchema::new(LEVEL_FIELDS);

impl Default for MountainCarParams {
    fn default() -> Self {
        Self {
            force: DEFAULT_FORCE,
            gravity: DEFAULT_GRAVITY,
            goal_position: DEFAULT_GOAL_POSITION,
            goal_velocity: 0.0,
            reset_low: DEFAULT_RESET_LOW,
            reset_high: DEFAULT_RESET_HIGH,
            min_position: DEFAULT_MIN_POSITION,
            max_position: DEFAULT_MAX_POSITION,
            max_speed: DEFAULT_MAX_SPEED,
        }
    }
}

impl EnvParams for MountainCarParams {
    fn schema() -> ParamSchema {
        MOUNTAIN_CAR_PARAM_SCHEMA
    }

    fn level_schema() -> ParamSchema {
        MOUNTAIN_CAR_LEVEL_SCHEMA
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.force,
            self.gravity,
            self.goal_position,
            self.goal_velocity,
            self.reset_low,
            self.reset_high,
            self.min_position,
            self.max_position,
            self.max_speed,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            force: values[IDX_FORCE],
            gravity: values[IDX_GRAVITY],
            goal_position: values[IDX_GOAL_POSITION],
            goal_velocity: values[IDX_GOAL_VELOCITY],
            reset_low: values[IDX_RESET_LOW],
            reset_high: values[IDX_RESET_HIGH],
            min_position: values[IDX_MIN_POSITION],
            max_position: values[IDX_MAX_POSITION],
            max_speed: values[IDX_MAX_SPEED],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        if self.reset_low >= self.reset_high {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCar reset_low ({}) must be strictly below reset_high ({})",
                self.reset_low, self.reset_high
            )));
        }
        if self.min_position >= self.max_position {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCar min_position ({}) must be strictly below max_position ({})",
                self.min_position, self.max_position
            )));
        }
        if self.reset_low < self.min_position || self.reset_high > self.max_position {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCar reset range [{}, {}) must stay inside the track [{}, {}]",
                self.reset_low, self.reset_high, self.min_position, self.max_position
            )));
        }
        // Position is clamped to `max_position` before the terminal predicate is evaluated.
        if self.goal_position > self.max_position {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCar goal_position ({}) is unreachable above the track maximum ({})",
                self.goal_position, self.max_position
            )));
        }
        if self.goal_velocity.abs() > self.max_speed {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "MountainCar goal_velocity ({}) is unreachable: it exceeds max_speed ({})",
                self.goal_velocity, self.max_speed
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    super::super::contract::params_contract_tests!(
        MountainCarParams,
        "MountainCar",
        index_table: [
            (IDX_FORCE, "force"),
            (IDX_GRAVITY, "gravity"),
            (IDX_GOAL_POSITION, "goal_position"),
            (IDX_GOAL_VELOCITY, "goal_velocity"),
            (IDX_RESET_LOW, "reset_low"),
            (IDX_RESET_HIGH, "reset_high"),
            (IDX_MIN_POSITION, "min_position"),
            (IDX_MAX_POSITION, "max_position"),
            (IDX_MAX_SPEED, "max_speed"),
        ],
        count: MOUNTAIN_CAR_PARAM_COUNT,
    );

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
        assert_eq!(
            super::super::mountain_car_continuous_params::MountainCarContinuousParams::defaults()
                .goal_position,
            0.45
        );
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
