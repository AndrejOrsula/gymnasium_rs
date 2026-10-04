//! The one owner of Acrobot's physics, reset distribution, and declared bounds.
//!
//! See [`super::pendulum_params`] for the mutability rule. Acrobot leaves three fields static:
//! `dt` sets the published decision interval and the two velocity limits are observation-space
//! bounds. `torque_magnitude` is dynamic: it changes the effect of a discrete action without
//! changing the action space `{0, 1, 2}`.
//!
//! `link_length_2` is absent on purpose. The reference never reads it: the second link's dynamics
//! enter only through its centre-of-mass position and moment of inertia, so a field for it would
//! be a number nothing consumes, and a randomizer that moved it would appear to do nothing.

use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, ParamField, ParamKind, ParamMutability,
    ParamSchema, Scale,
};

use super::contract::MAGNITUDE_MAX;

use std::f64::consts::PI;

pub(crate) const DEFAULT_DT: f64 = 0.2;
pub(crate) const DEFAULT_LINK_LENGTH_1: f64 = 1.0;
pub(crate) const DEFAULT_LINK_MASS_1: f64 = 1.0;
pub(crate) const DEFAULT_LINK_MASS_2: f64 = 1.0;
pub(crate) const DEFAULT_LINK_COM_POS_1: f64 = 0.5;
pub(crate) const DEFAULT_LINK_COM_POS_2: f64 = 0.5;
pub(crate) const DEFAULT_LINK_MOI: f64 = 1.0;
pub(crate) const DEFAULT_GRAVITY: f64 = 9.8;
pub(crate) const DEFAULT_MAX_VEL_1: f64 = 4.0 * PI;
pub(crate) const DEFAULT_MAX_VEL_2: f64 = 9.0 * PI;
pub(crate) const DEFAULT_TORQUE_MAGNITUDE: f64 = 1.0;
pub(crate) const DEFAULT_RESET_BOUND: f64 = 0.1;

/// Acrobot's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcrobotParams {
    /// Length of the first link.
    pub link_length_1: f64,
    /// Mass of the first link.
    pub link_mass_1: f64,
    /// Mass of the second link.
    pub link_mass_2: f64,
    /// Centre-of-mass position along the first link.
    pub link_com_pos_1: f64,
    /// Centre-of-mass position along the second link.
    pub link_com_pos_2: f64,
    /// Moment of inertia shared by both links.
    pub link_moi: f64,
    /// Gravitational acceleration.
    pub gravity: f64,
    /// Half-width of the uniform draw applied to all four state components.
    pub reset_bound: f64,
    /// Integration step; also the published decision interval, so it is fixed at construction.
    pub dt: f64,
    /// First joint's velocity limit; also an observation-space bound.
    pub max_vel_1: f64,
    /// Second joint's velocity limit; also an observation-space bound.
    pub max_vel_2: f64,
    /// Magnitude of the torque the two non-neutral actions apply.
    pub torque_magnitude: f64,
}

const FIELDS: &[ParamField] = &[
    ParamField::new(
        "link_length_1",
        ParamKind::F64,
        DEFAULT_LINK_LENGTH_1,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_default_range(0.5, 2.0)
    .with_scale(Scale::Log)
    .with_doc("length of the first link"),
    ParamField::new(
        "link_mass_1",
        ParamKind::F64,
        DEFAULT_LINK_MASS_1,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_default_range(0.5, 2.0)
    .with_scale(Scale::Log)
    .with_doc("mass of the first link"),
    ParamField::new(
        "link_mass_2",
        ParamKind::F64,
        DEFAULT_LINK_MASS_2,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_default_range(0.5, 2.0)
    .with_scale(Scale::Log)
    .with_doc("mass of the second link"),
    ParamField::new(
        "link_com_pos_1",
        ParamKind::F64,
        DEFAULT_LINK_COM_POS_1,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_default_range(0.25, 1.0)
    .with_doc("centre-of-mass position along the first link"),
    ParamField::new(
        "link_com_pos_2",
        ParamKind::F64,
        DEFAULT_LINK_COM_POS_2,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_default_range(0.25, 1.0)
    .with_doc("centre-of-mass position along the second link"),
    ParamField::new(
        "link_moi",
        ParamKind::F64,
        DEFAULT_LINK_MOI,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_default_range(0.5, 2.0)
    .with_scale(Scale::Log)
    .with_doc("moment of inertia shared by both links"),
    ParamField::new(
        "gravity",
        ParamKind::F64,
        DEFAULT_GRAVITY,
        (0.0, MAGNITUDE_MAX),
    )
    .with_aliases(&["g"])
    .with_default_range(5.0, 15.0)
    .with_doc("gravitational acceleration"),
    ParamField::new(
        "reset_bound",
        ParamKind::F64,
        DEFAULT_RESET_BOUND,
        (0.0, PI),
    )
    .with_default_range(0.01, 0.5)
    .with_doc("half-width of the uniform draw applied to all four state components"),
    ParamField::new("dt", ParamKind::F64, DEFAULT_DT, (1.0e-6, 10.0))
        .with_mutability(ParamMutability::Static)
        .with_default_range(0.05, 0.5)
        .with_doc("integration step; published as the decision interval"),
    ParamField::new(
        "max_vel_1",
        ParamKind::F64,
        DEFAULT_MAX_VEL_1,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(PI, 8.0 * PI)
    .with_doc("first joint's velocity limit; also an observation-space bound"),
    ParamField::new(
        "max_vel_2",
        ParamKind::F64,
        DEFAULT_MAX_VEL_2,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(PI, 18.0 * PI)
    .with_doc("second joint's velocity limit; also an observation-space bound"),
    ParamField::new(
        "torque_magnitude",
        ParamKind::F64,
        DEFAULT_TORQUE_MAGNITUDE,
        (0.0, MAGNITUDE_MAX),
    )
    .with_default_range(0.5, 2.0)
    .with_doc(
        "magnitude of the torque the two non-neutral actions apply; dynamic because the action \
         space is the discrete set {0, 1, 2} whatever the torque behind each choice is",
    ),
];

/// Acrobot's declared schema, in flat-vector order.
pub const ACROBOT_PARAM_SCHEMA: ParamSchema = ParamSchema::new(FIELDS);

/// Index of each field in the flat vector, so the level schema below can borrow a declaration
/// rather than repeat it.
pub const IDX_LINK_LENGTH_1: usize = 0;
/// See [`IDX_LINK_LENGTH_1`].
pub const IDX_LINK_MASS_1: usize = 1;
/// See [`IDX_LINK_LENGTH_1`].
pub const IDX_LINK_MASS_2: usize = 2;
/// See [`IDX_LINK_LENGTH_1`].
pub const IDX_LINK_COM_POS_1: usize = 3;
/// See [`IDX_LINK_LENGTH_1`].
pub const IDX_LINK_COM_POS_2: usize = 4;
/// See [`IDX_LINK_LENGTH_1`].
pub const IDX_LINK_MOI: usize = 5;
/// See [`IDX_LINK_LENGTH_1`].
pub const IDX_GRAVITY: usize = 6;
/// See [`IDX_LINK_LENGTH_1`].
pub const IDX_RESET_BOUND: usize = 7;
/// See [`IDX_LINK_LENGTH_1`].
pub const IDX_DT: usize = 8;
/// See [`IDX_LINK_LENGTH_1`].
pub const IDX_MAX_VEL_1: usize = 9;
/// See [`IDX_LINK_LENGTH_1`].
pub const IDX_MAX_VEL_2: usize = 10;
/// See [`IDX_LINK_LENGTH_1`].
pub const IDX_TORQUE_MAGNITUDE: usize = 11;

/// Number of `f32` slots one lane occupies in the device parameter buffer.
pub const ACROBOT_PARAM_COUNT: usize = 12;

/// Acrobot's level fields: the searchable parameters, then one field per initial-state component.
///
/// The parameter half is written as `FIELDS[..]` rather than re-declared, so the two schemas
/// cannot drift: there is one declaration of each field and the level schema borrows it.
const LEVEL_FIELDS: &[ParamField] = &[
    FIELDS[IDX_LINK_LENGTH_1],
    FIELDS[IDX_LINK_MASS_1],
    FIELDS[IDX_LINK_MASS_2],
    FIELDS[IDX_LINK_COM_POS_1],
    FIELDS[IDX_LINK_COM_POS_2],
    FIELDS[IDX_LINK_MOI],
    FIELDS[IDX_GRAVITY],
    FIELDS[IDX_RESET_BOUND],
    FIELDS[IDX_TORQUE_MAGNITUDE],
    // Both angles wrap, so the level domain is the one full turn a designer can choose from.
    ParamField::new("init_theta1", ParamKind::F64, 0.0, (-PI, PI))
        .with_default_range(-DEFAULT_RESET_BOUND, DEFAULT_RESET_BOUND)
        .with_doc("initial angle of the first link"),
    ParamField::new("init_theta2", ParamKind::F64, 0.0, (-PI, PI))
        .with_default_range(-DEFAULT_RESET_BOUND, DEFAULT_RESET_BOUND)
        .with_doc("initial angle of the second link, relative to the first"),
    ParamField::new(
        "init_dtheta1",
        ParamKind::F64,
        0.0,
        (-DEFAULT_MAX_VEL_1, DEFAULT_MAX_VEL_1),
    )
    .with_default_range(-DEFAULT_RESET_BOUND, DEFAULT_RESET_BOUND)
    .with_doc("initial angular velocity of the first joint"),
    ParamField::new(
        "init_dtheta2",
        ParamKind::F64,
        0.0,
        (-DEFAULT_MAX_VEL_2, DEFAULT_MAX_VEL_2),
    )
    .with_default_range(-DEFAULT_RESET_BOUND, DEFAULT_RESET_BOUND)
    .with_doc("initial angular velocity of the second joint"),
];

/// Acrobot's declared level schema: what an environment designer proposes.
pub const ACROBOT_LEVEL_SCHEMA: ParamSchema = ParamSchema::new(LEVEL_FIELDS);

impl Default for AcrobotParams {
    fn default() -> Self {
        Self {
            link_length_1: DEFAULT_LINK_LENGTH_1,
            link_mass_1: DEFAULT_LINK_MASS_1,
            link_mass_2: DEFAULT_LINK_MASS_2,
            link_com_pos_1: DEFAULT_LINK_COM_POS_1,
            link_com_pos_2: DEFAULT_LINK_COM_POS_2,
            link_moi: DEFAULT_LINK_MOI,
            gravity: DEFAULT_GRAVITY,
            reset_bound: DEFAULT_RESET_BOUND,
            dt: DEFAULT_DT,
            max_vel_1: DEFAULT_MAX_VEL_1,
            max_vel_2: DEFAULT_MAX_VEL_2,
            torque_magnitude: DEFAULT_TORQUE_MAGNITUDE,
        }
    }
}

impl EnvParams for AcrobotParams {
    fn schema() -> ParamSchema {
        ACROBOT_PARAM_SCHEMA
    }

    fn level_schema() -> ParamSchema {
        ACROBOT_LEVEL_SCHEMA
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.link_length_1,
            self.link_mass_1,
            self.link_mass_2,
            self.link_com_pos_1,
            self.link_com_pos_2,
            self.link_moi,
            self.gravity,
            self.reset_bound,
            self.dt,
            self.max_vel_1,
            self.max_vel_2,
            self.torque_magnitude,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            link_length_1: values[IDX_LINK_LENGTH_1],
            link_mass_1: values[IDX_LINK_MASS_1],
            link_mass_2: values[IDX_LINK_MASS_2],
            link_com_pos_1: values[IDX_LINK_COM_POS_1],
            link_com_pos_2: values[IDX_LINK_COM_POS_2],
            link_moi: values[IDX_LINK_MOI],
            gravity: values[IDX_GRAVITY],
            reset_bound: values[IDX_RESET_BOUND],
            dt: values[IDX_DT],
            max_vel_1: values[IDX_MAX_VEL_1],
            max_vel_2: values[IDX_MAX_VEL_2],
            torque_magnitude: values[IDX_TORQUE_MAGNITUDE],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        // The same draw seeds both angles and both angular velocities, so it must fit inside the
        // tighter velocity limit or a reset could start outside the declared observation space.
        let tightest_velocity_limit = self.max_vel_1.min(self.max_vel_2);
        if self.reset_bound > tightest_velocity_limit {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "Acrobot reset_bound ({}) must fit inside the tighter velocity limit ({}), or a \
                 reset could start outside the declared observation space",
                self.reset_bound, tightest_velocity_limit
            )));
        }
        Ok(())
    }
}

impl AcrobotParams {
    /// The three torques the discrete actions apply, in action order.
    #[must_use]
    pub fn available_torques(&self) -> [f64; 3] {
        [-self.torque_magnitude, 0.0, self.torque_magnitude]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    super::super::contract::params_contract_tests!(
        AcrobotParams,
        "Acrobot",
        index_table: [
            (IDX_LINK_LENGTH_1, "link_length_1"),
            (IDX_LINK_MASS_1, "link_mass_1"),
            (IDX_LINK_MASS_2, "link_mass_2"),
            (IDX_LINK_COM_POS_1, "link_com_pos_1"),
            (IDX_LINK_COM_POS_2, "link_com_pos_2"),
            (IDX_LINK_MOI, "link_moi"),
            (IDX_GRAVITY, "gravity"),
            (IDX_RESET_BOUND, "reset_bound"),
            (IDX_DT, "dt"),
            (IDX_MAX_VEL_1, "max_vel_1"),
            (IDX_MAX_VEL_2, "max_vel_2"),
            (IDX_TORQUE_MAGNITUDE, "torque_magnitude"),
        ],
        count: ACROBOT_PARAM_COUNT,
    );

    #[test]
    fn defaults_match_the_gymnasium_reference_values() {
        let params = AcrobotParams::defaults();
        assert_eq!(params.dt, 0.2);
        assert_eq!(params.link_length_1, 1.0);
        assert_eq!(params.link_mass_1, 1.0);
        assert_eq!(params.link_mass_2, 1.0);
        assert_eq!(params.link_com_pos_1, 0.5);
        assert_eq!(params.link_com_pos_2, 0.5);
        assert_eq!(params.link_moi, 1.0);
        assert_eq!(params.gravity, 9.8);
        assert_eq!(params.max_vel_1, 4.0 * PI);
        assert_eq!(params.max_vel_2, 9.0 * PI);
        assert_eq!(params.reset_bound, 0.1);
        assert_eq!(params.available_torques(), [-1.0, 0.0, 1.0]);
    }

    /// The torque table is derived, so a randomizer that widened the magnitude would move both
    /// non-neutral actions together and leave the neutral one alone.
    #[test]
    fn the_torque_table_follows_its_magnitude() {
        let mut params = AcrobotParams::defaults();
        params.torque_magnitude = 3.0;
        assert_eq!(params.available_torques(), [-3.0, 0.0, 3.0]);
    }
}
