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

use gymnasium_core::{GymnasiumError, GymnasiumResult, ParamMutability, Scale};

use super::contract::MAGNITUDE_MAX;
use super::params_spec::params_spec;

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

params_spec! {
    /// Acrobot's parameters.
    pub struct AcrobotParams {
        /// Length of the first link.
        link_length_1: f64 [IDX_LINK_LENGTH_1] = field(
            DEFAULT_LINK_LENGTH_1,
            (1.0e-6, MAGNITUDE_MAX),
        )
            .with_default_range(0.5, 2.0)
            .with_scale(Scale::Log)
            .with_doc("length of the first link"),
        /// Mass of the first link.
        link_mass_1: f64 [IDX_LINK_MASS_1] = field(DEFAULT_LINK_MASS_1, (1.0e-6, MAGNITUDE_MAX))
            .with_default_range(0.5, 2.0)
            .with_scale(Scale::Log)
            .with_doc("mass of the first link"),
        /// Mass of the second link.
        link_mass_2: f64 [IDX_LINK_MASS_2] = field(DEFAULT_LINK_MASS_2, (1.0e-6, MAGNITUDE_MAX))
            .with_default_range(0.5, 2.0)
            .with_scale(Scale::Log)
            .with_doc("mass of the second link"),
        /// Centre-of-mass position along the first link.
        link_com_pos_1: f64 [IDX_LINK_COM_POS_1] = field(
            DEFAULT_LINK_COM_POS_1,
            (1.0e-6, MAGNITUDE_MAX),
        )
            .with_default_range(0.25, 1.0)
            .with_doc("centre-of-mass position along the first link"),
        /// Centre-of-mass position along the second link.
        link_com_pos_2: f64 [IDX_LINK_COM_POS_2] = field(
            DEFAULT_LINK_COM_POS_2,
            (1.0e-6, MAGNITUDE_MAX),
        )
            .with_default_range(0.25, 1.0)
            .with_doc("centre-of-mass position along the second link"),
        /// Moment of inertia shared by both links.
        link_moi: f64 [IDX_LINK_MOI] = field(DEFAULT_LINK_MOI, (1.0e-6, MAGNITUDE_MAX))
            .with_default_range(0.5, 2.0)
            .with_scale(Scale::Log)
            .with_doc("moment of inertia shared by both links"),
        /// Gravitational acceleration.
        gravity: f64 [IDX_GRAVITY] = field(DEFAULT_GRAVITY, (0.0, MAGNITUDE_MAX))
            .with_aliases(&["g"])
            .with_default_range(5.0, 15.0)
            .with_doc("gravitational acceleration"),
        /// Half-width of the uniform draw applied to all four state components.
        reset_bound: f64 [IDX_RESET_BOUND] = field(DEFAULT_RESET_BOUND, (0.0, PI))
            .with_default_range(0.01, 0.5)
            .with_doc("half-width of the uniform draw applied to all four state components"),
        /// Integration step; also the published decision interval, so it is fixed at construction.
        dt: f64 [IDX_DT] = field(DEFAULT_DT, (1.0e-6, 10.0))
            .with_mutability(ParamMutability::Static)
            .with_default_range(0.05, 0.5)
            .with_doc("integration step; published as the decision interval"),
        /// First joint's velocity limit; also an observation-space bound.
        max_vel_1: f64 [IDX_MAX_VEL_1] = field(DEFAULT_MAX_VEL_1, (1.0e-6, MAGNITUDE_MAX))
            .with_mutability(ParamMutability::Static)
            .with_default_range(PI, 8.0 * PI)
            .with_doc("first joint's velocity limit; also an observation-space bound"),
        /// Second joint's velocity limit; also an observation-space bound.
        max_vel_2: f64 [IDX_MAX_VEL_2] = field(DEFAULT_MAX_VEL_2, (1.0e-6, MAGNITUDE_MAX))
            .with_mutability(ParamMutability::Static)
            .with_default_range(PI, 18.0 * PI)
            .with_doc("second joint's velocity limit; also an observation-space bound"),
        /// Magnitude of the torque the two non-neutral actions apply.
        torque_magnitude: f64 [IDX_TORQUE_MAGNITUDE] = field(
            DEFAULT_TORQUE_MAGNITUDE,
            (0.0, MAGNITUDE_MAX),
        )
            .with_default_range(0.5, 2.0)
            .with_doc(
                "magnitude of the torque the two non-neutral actions apply; dynamic because the \
                 action space is the discrete set {0, 1, 2} whatever the torque behind each \
                 choice is",
            ),
    }

    /// Number of `f32` slots one lane occupies in the device parameter buffer.
    count ACROBOT_PARAM_COUNT;

    /// Acrobot's declared schema, in flat-vector order.
    schema ACROBOT_PARAM_SCHEMA;

    /// Acrobot's declared level schema: what an environment designer proposes, the
    /// searchable parameters followed by one field per initial-state component.
    level ACROBOT_LEVEL_SCHEMA = [
        link_length_1,
        link_mass_1,
        link_mass_2,
        link_com_pos_1,
        link_com_pos_2,
        link_moi,
        gravity,
        reset_bound,
        torque_magnitude;
        // Both angles wrap, so the level domain is the one full turn a designer can choose from.
        init_theta1 = field(0.0, (-PI, PI))
            .with_default_range(-DEFAULT_RESET_BOUND, DEFAULT_RESET_BOUND)
            .with_doc("initial angle of the first link"),
        init_theta2 = field(0.0, (-PI, PI))
            .with_default_range(-DEFAULT_RESET_BOUND, DEFAULT_RESET_BOUND)
            .with_doc("initial angle of the second link, relative to the first"),
        init_dtheta1 = field(0.0, (-DEFAULT_MAX_VEL_1, DEFAULT_MAX_VEL_1))
            .with_default_range(-DEFAULT_RESET_BOUND, DEFAULT_RESET_BOUND)
            .with_doc("initial angular velocity of the first joint"),
        init_dtheta2 = field(0.0, (-DEFAULT_MAX_VEL_2, DEFAULT_MAX_VEL_2))
            .with_default_range(-DEFAULT_RESET_BOUND, DEFAULT_RESET_BOUND)
            .with_doc("initial angular velocity of the second joint"),
    ];

    validate cross_field_rules;
}

impl AcrobotParams {
    /// The cross-field rule `validate` runs.
    fn cross_field_rules(&self) -> GymnasiumResult<()> {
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

    /// The three torques the discrete actions apply, in action order.
    #[must_use]
    pub fn available_torques(&self) -> [f64; 3] {
        [-self.torque_magnitude, 0.0, self.torque_magnitude]
    }
}

#[cfg(test)]
mod tests {
    use gymnasium_core::EnvParams;

    use super::*;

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
