//! The one owner of Pendulum's physics, reset distribution, and declared bounds; the host
//! environment, resident kernel and scene renderer all read it.
//!
//! # What is `Dynamic` and what is `Static`
//!
//! A field is `Dynamic` exactly when changing it leaves the action space, the observation space,
//! every tensor shape, the registered `EnvSpec`, and the render frame rate unchanged. For
//! Pendulum that makes the physics and the reset distribution dynamic, and leaves three fields
//! static:
//!
//! - `dt` sets the decision interval published in the `EnvSpec`.
//! - `max_torque` is the action space's bound.
//! - `max_speed` is the third element's observation-space bound.
//!
//! `max_episode_steps` is deliberately absent. It belongs to the `EnvSpec` and is applied by the
//! registry's time-limit wrapper; carrying it here as well would recreate exactly the two-owner
//! problem this module exists to remove.

use std::f64::consts::PI;

use gymnasium_core::{GymnasiumError, GymnasiumResult, ParamMutability, Scale};

use super::contract::MAGNITUDE_MAX;
use super::params_spec::params_spec;

/// Gymnasium-parity defaults, kept as named constants so the schema and the struct cannot drift.
pub(crate) const DEFAULT_DT: f64 = 0.05;
pub(crate) const DEFAULT_MASS: f64 = 1.0;
pub(crate) const DEFAULT_LENGTH: f64 = 1.0;
pub(crate) const DEFAULT_GRAVITY: f64 = 10.0;
pub(crate) const DEFAULT_MAX_SPEED: f64 = 8.0;
pub(crate) const DEFAULT_MAX_TORQUE: f32 = 2.0;
pub(crate) const DEFAULT_RESET_THETA_BOUND: f64 = PI;
pub(crate) const DEFAULT_RESET_THETADOT_BOUND: f64 = 1.0;

params_spec! {
    /// Pendulum's parameters.
    pub struct PendulumParams {
        /// Gravitational acceleration; Gymnasium's `g` make-argument.
        gravity: f64 [IDX_GRAVITY] = field(DEFAULT_GRAVITY, (0.0, MAGNITUDE_MAX))
            .with_aliases(&["g"])
            .with_default_range(5.0, 15.0)
            .with_doc("gravitational acceleration"),
        /// Bob mass; Gymnasium's `m`.
        mass: f64 [IDX_MASS] = field(DEFAULT_MASS, (1.0e-6, MAGNITUDE_MAX))
            .with_aliases(&["m"])
            .with_default_range(0.5, 2.0)
            .with_scale(Scale::Log)
            .with_doc("bob mass"),
        /// Rod length; Gymnasium's `l`.
        length: f64 [IDX_LENGTH] = field(DEFAULT_LENGTH, (1.0e-6, MAGNITUDE_MAX))
            .with_aliases(&["l"])
            .with_default_range(0.5, 2.0)
            .with_scale(Scale::Log)
            .with_doc("rod length"),
        /// Half-width of the uniform initial-angle draw.
        reset_theta_bound: f64 [IDX_RESET_THETA_BOUND] = field(
            DEFAULT_RESET_THETA_BOUND,
            (0.0, MAGNITUDE_MAX),
        )
            .with_default_range(0.1, PI)
            .with_doc("half-width of the uniform initial-angle draw"),
        /// Half-width of the uniform initial-angular-velocity draw.
        reset_thetadot_bound: f64 [IDX_RESET_THETADOT_BOUND] = field(
            DEFAULT_RESET_THETADOT_BOUND,
            (0.0, DEFAULT_MAX_SPEED),
        )
            .with_default_range(0.1, 2.0)
            .with_doc("half-width of the uniform initial-angular-velocity draw"),
        /// Integration step; also the published decision interval, so it is fixed at construction.
        dt: f64 [IDX_DT] = field(DEFAULT_DT, (1.0e-6, 1.0))
            .with_mutability(ParamMutability::Static)
            .with_default_range(0.01, 0.1)
            .with_doc("integration step; published as the decision interval"),
        /// Angular-velocity clamp; also the observation-space bound, so it is fixed at
        /// construction.
        max_speed: f64 [IDX_MAX_SPEED] = field(DEFAULT_MAX_SPEED, (1.0e-6, MAGNITUDE_MAX))
            .with_mutability(ParamMutability::Static)
            .with_default_range(4.0, 16.0)
            .with_doc("angular-velocity clamp; also the observation-space bound"),
        /// Torque clamp; also the action-space bound, so it is fixed at construction.
        max_torque: f64 [IDX_MAX_TORQUE] = field(DEFAULT_MAX_TORQUE as f64, (1.0e-6, MAGNITUDE_MAX))
            .with_mutability(ParamMutability::Static)
            .with_default_range(1.0, 4.0)
            .with_doc("torque clamp; also the action-space bound"),
    }

    /// Number of `f32` slots one lane occupies in the device parameter buffer.
    count PENDULUM_PARAM_COUNT;

    /// Pendulum's declared schema, in the canonical order of the flat parameter vector.
    schema PENDULUM_PARAM_SCHEMA;

    /// Pendulum's declared level schema: what an environment designer proposes, the
    /// searchable parameters followed by one field per initial-state component.
    level PENDULUM_LEVEL_SCHEMA = [
        gravity, mass, length, reset_theta_bound, reset_thetadot_bound;
        // The angle is unbounded in the environment (it wraps), so the level domain is the one
        // full turn a designer can meaningfully choose from.
        init_theta = field(0.0, (-PI, PI))
            .with_default_range(-PI, PI)
            .with_doc("initial angle, measured from upright"),
        init_thetadot = field(0.0, (-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED))
            .with_default_range(-DEFAULT_RESET_THETADOT_BOUND, DEFAULT_RESET_THETADOT_BOUND)
            .with_doc("initial angular velocity"),
    ];

    validate cross_field_rules;
}

impl PendulumParams {
    /// The cross-field rule `validate` runs.
    fn cross_field_rules(&self) -> GymnasiumResult<()> {
        // The initial angular velocity is drawn from
        // `[-reset_thetadot_bound, reset_thetadot_bound]` and the observation space declares
        // `[-max_speed, max_speed]`, so a reset bound above the clamp would produce a first
        // observation outside the space the environment publishes. No per-field domain can
        // express this, because it relates two fields.
        if self.reset_thetadot_bound > self.max_speed {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "Pendulum reset_thetadot_bound ({}) must not exceed max_speed ({}), or the first \
                 observation would fall outside the declared observation space",
                self.reset_thetadot_bound, self.max_speed
            )));
        }
        Ok(())
    }

    /// The torque clamp in the `f32` precision the action space and the reference use.
    #[must_use]
    pub fn max_torque_f32(&self) -> f32 {
        self.max_torque as f32
    }

    /// The angular-velocity clamp in the `f32` precision the observation space uses.
    #[must_use]
    pub fn max_speed_f32(&self) -> f32 {
        self.max_speed as f32
    }
}

#[cfg(test)]
mod tests {
    use gymnasium_core::EnvParams;
    use std::f32::consts as f32_consts;

    use super::*;

    /// The defaults are pinned as literals, not derived from the struct, so a change to either
    /// side of the owner has to be made deliberately in both.
    #[test]
    fn defaults_match_the_gymnasium_reference_values() {
        let params = PendulumParams::defaults();
        assert_eq!(params.gravity, 10.0);
        assert_eq!(params.mass, 1.0);
        assert_eq!(params.length, 1.0);
        assert_eq!(params.reset_theta_bound, PI);
        assert_eq!(params.reset_thetadot_bound, 1.0);
        assert_eq!(params.dt, 0.05);
        assert_eq!(params.max_speed, 8.0);
        assert_eq!(params.max_torque, 2.0);
        assert_eq!(params.max_torque_f32(), 2.0_f32);
        assert_eq!(params.max_speed_f32(), 8.0_f32);
    }

    #[test]
    fn the_action_and_observation_bounds_are_static() {
        for name in ["dt", "max_speed", "max_torque"] {
            assert_eq!(
                PENDULUM_PARAM_SCHEMA
                    .field(name)
                    .expect("Pendulum schema field must be declared")
                    .mutability,
                ParamMutability::Static,
                "{name} changes a published space or spec"
            );
        }
        for name in [
            "gravity",
            "mass",
            "length",
            "reset_theta_bound",
            "reset_thetadot_bound",
        ] {
            assert!(
                PENDULUM_PARAM_SCHEMA
                    .field(name)
                    .expect("Pendulum schema field must be declared")
                    .mutability
                    .is_dynamic(),
                "{name} changes no published space"
            );
        }
    }

    /// Pins the exact `f32` device values of the defaults. If a default moves,
    /// this fails before any GPU agreement test does, and says which number moved.
    #[test]
    fn the_f32_casts_equal_the_literals_the_resident_kernel_baked() {
        let device = PendulumParams::defaults().to_f32_values();
        assert_eq!(device[IDX_GRAVITY], 10.0_f32);
        assert_eq!(device[IDX_MASS], 1.0_f32);
        assert_eq!(device[IDX_LENGTH], 1.0_f32);
        // The kernel baked `3.14159265f32`, which is exactly this cast of π.
        assert_eq!(device[IDX_RESET_THETA_BOUND], f32_consts::PI);
        assert_eq!(device[IDX_RESET_THETADOT_BOUND], 1.0_f32);
        assert_eq!(device[IDX_DT], 0.05_f32);
        assert_eq!(device[IDX_MAX_SPEED], 8.0_f32);
        assert_eq!(device[IDX_MAX_TORQUE], 2.0_f32);
    }

    #[test]
    fn gymnasium_argument_names_resolve_as_aliases() {
        for (alias, canonical) in [("g", "gravity"), ("m", "mass"), ("l", "length")] {
            assert_eq!(
                PENDULUM_PARAM_SCHEMA.field(alias).map(|field| field.name),
                Some(canonical)
            );
        }
    }

    #[test]
    fn a_reset_bound_above_the_speed_clamp_is_rejected() {
        let mut params = PendulumParams::defaults();
        params.reset_thetadot_bound = 9.0;
        assert!(params.validate().is_err());
        assert!(PendulumParams::from_values_checked(&params.to_values()).is_err());
    }
}
