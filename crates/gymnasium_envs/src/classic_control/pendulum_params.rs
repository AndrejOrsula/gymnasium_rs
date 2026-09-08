//! The one owner of Pendulum's physics, reset distribution, and declared bounds.
//!
//! Before this module the same numbers lived in three places: private `const` items in the host
//! environment, `f32` literals baked into the resident kernel, and normalization ranges in the
//! scene renderer. Nothing forced them to agree. They now have a single owner, and every consumer
//! reads it.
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

use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, ParamField, ParamKind, ParamMutability,
    ParamSchema, Scale,
};

/// Gymnasium-parity defaults, kept as named constants so the schema and the struct cannot drift.
pub(crate) const DEFAULT_DT: f64 = 0.05;
pub(crate) const DEFAULT_MASS: f64 = 1.0;
pub(crate) const DEFAULT_LENGTH: f64 = 1.0;
pub(crate) const DEFAULT_GRAVITY: f64 = 10.0;
pub(crate) const DEFAULT_MAX_SPEED: f64 = 8.0;
pub(crate) const DEFAULT_MAX_TORQUE: f32 = 2.0;
pub(crate) const DEFAULT_RESET_THETA_BOUND: f64 = PI;
pub(crate) const DEFAULT_RESET_THETADOT_BOUND: f64 = 1.0;

/// Hard domain shared by the physics magnitudes.
///
/// The bound is wide rather than physical on purpose: an environment-design loop is allowed to
/// ask for a pendulum nobody would build, and the schema's job is to reject values that are not
/// numbers, not values that are unusual. It is finite because an optimiser needs a finite range
/// to search and because a non-finite parameter would silently poison every later step.
const MAGNITUDE_MAX: f64 = 1.0e6;

/// Pendulum's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PendulumParams {
    /// Gravitational acceleration; Gymnasium's `g` make-argument.
    pub gravity: f64,
    /// Bob mass; Gymnasium's `m`.
    pub mass: f64,
    /// Rod length; Gymnasium's `l`.
    pub length: f64,
    /// Half-width of the uniform initial-angle draw.
    pub reset_theta_bound: f64,
    /// Half-width of the uniform initial-angular-velocity draw.
    pub reset_thetadot_bound: f64,
    /// Integration step; also the published decision interval, so it is fixed at construction.
    pub dt: f64,
    /// Angular-velocity clamp; also the observation-space bound, so it is fixed at construction.
    pub max_speed: f64,
    /// Torque clamp; also the action-space bound, so it is fixed at construction.
    pub max_torque: f64,
}

const FIELDS: &[ParamField] = &[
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
        "mass",
        ParamKind::F64,
        DEFAULT_MASS,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_aliases(&["m"])
    .with_default_range(0.5, 2.0)
    .with_scale(Scale::Log)
    .with_doc("bob mass"),
    ParamField::new(
        "length",
        ParamKind::F64,
        DEFAULT_LENGTH,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_aliases(&["l"])
    .with_default_range(0.5, 2.0)
    .with_scale(Scale::Log)
    .with_doc("rod length"),
    ParamField::new(
        "reset_theta_bound",
        ParamKind::F64,
        DEFAULT_RESET_THETA_BOUND,
        (0.0, MAGNITUDE_MAX),
    )
    .with_default_range(0.1, PI)
    .with_doc("half-width of the uniform initial-angle draw"),
    ParamField::new(
        "reset_thetadot_bound",
        ParamKind::F64,
        DEFAULT_RESET_THETADOT_BOUND,
        (0.0, DEFAULT_MAX_SPEED),
    )
    .with_default_range(0.1, 2.0)
    .with_doc("half-width of the uniform initial-angular-velocity draw"),
    ParamField::new("dt", ParamKind::F64, DEFAULT_DT, (1.0e-6, 1.0))
        .with_mutability(ParamMutability::Static)
        .with_default_range(0.01, 0.1)
        .with_doc("integration step; published as the decision interval"),
    ParamField::new(
        "max_speed",
        ParamKind::F64,
        DEFAULT_MAX_SPEED,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(4.0, 16.0)
    .with_doc("angular-velocity clamp; also the observation-space bound"),
    ParamField::new(
        "max_torque",
        ParamKind::F64,
        DEFAULT_MAX_TORQUE as f64,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(1.0, 4.0)
    .with_doc("torque clamp; also the action-space bound"),
];

/// Index of each field in the flat vector and in the per-lane device parameter buffer.
///
/// The resident kernel reads `params[lane * PENDULUM_PARAM_COUNT + k]`, so these indices are a
/// device-side contract, not an implementation detail.
/// `the_index_table_matches_the_schema_declaration_order` pins them against the schema.
pub const IDX_GRAVITY: usize = 0;
/// See [`IDX_GRAVITY`].
pub const IDX_MASS: usize = 1;
/// See [`IDX_GRAVITY`].
pub const IDX_LENGTH: usize = 2;
/// See [`IDX_GRAVITY`].
pub const IDX_RESET_THETA_BOUND: usize = 3;
/// See [`IDX_GRAVITY`].
pub const IDX_RESET_THETADOT_BOUND: usize = 4;
/// See [`IDX_GRAVITY`].
pub const IDX_DT: usize = 5;
/// See [`IDX_GRAVITY`].
pub const IDX_MAX_SPEED: usize = 6;
/// See [`IDX_GRAVITY`].
pub const IDX_MAX_TORQUE: usize = 7;

/// Number of `f32` slots one lane occupies in the device parameter buffer.
pub const PENDULUM_PARAM_COUNT: usize = 8;

/// Pendulum's declared schema, in the canonical order of the flat parameter vector.
pub const PENDULUM_PARAM_SCHEMA: ParamSchema = ParamSchema::new(FIELDS);

/// Pendulum's level fields: the searchable parameters, then one field per initial-state component.
///
/// The parameter half is written as `FIELDS[..]` rather than re-declared, so the two schemas
/// cannot drift: there is one declaration of each field and the level schema borrows it.
const LEVEL_FIELDS: &[ParamField] = &[
    FIELDS[IDX_GRAVITY],
    FIELDS[IDX_MASS],
    FIELDS[IDX_LENGTH],
    FIELDS[IDX_RESET_THETA_BOUND],
    FIELDS[IDX_RESET_THETADOT_BOUND],
    // The angle is unbounded in the environment (it wraps), so the level domain is the one
    // full turn a designer can meaningfully choose from.
    ParamField::new("init_theta", ParamKind::F64, 0.0, (-PI, PI))
        .with_default_range(-PI, PI)
        .with_doc("initial angle, measured from upright"),
    ParamField::new(
        "init_thetadot",
        ParamKind::F64,
        0.0,
        (-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED),
    )
    .with_default_range(-DEFAULT_RESET_THETADOT_BOUND, DEFAULT_RESET_THETADOT_BOUND)
    .with_doc("initial angular velocity"),
];

/// Pendulum's declared level schema: what an environment designer proposes.
pub const PENDULUM_LEVEL_SCHEMA: ParamSchema = ParamSchema::new(LEVEL_FIELDS);

impl Default for PendulumParams {
    fn default() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY,
            mass: DEFAULT_MASS,
            length: DEFAULT_LENGTH,
            reset_theta_bound: DEFAULT_RESET_THETA_BOUND,
            reset_thetadot_bound: DEFAULT_RESET_THETADOT_BOUND,
            dt: DEFAULT_DT,
            max_speed: DEFAULT_MAX_SPEED,
            max_torque: DEFAULT_MAX_TORQUE as f64,
        }
    }
}

impl EnvParams for PendulumParams {
    fn schema() -> ParamSchema {
        PENDULUM_PARAM_SCHEMA
    }

    fn level_schema() -> ParamSchema {
        PENDULUM_LEVEL_SCHEMA
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.gravity,
            self.mass,
            self.length,
            self.reset_theta_bound,
            self.reset_thetadot_bound,
            self.dt,
            self.max_speed,
            self.max_torque,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            gravity: values[0],
            mass: values[1],
            length: values[2],
            reset_theta_bound: values[3],
            reset_thetadot_bound: values[4],
            dt: values[5],
            max_speed: values[6],
            max_torque: values[7],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        // The initial angular velocity is drawn from `[-reset_thetadot_bound, reset_thetadot_bound]`
        // and the observation space declares `[-max_speed, max_speed]`, so a reset bound above the
        // clamp would produce a first observation outside the space the environment publishes.
        // No per-field domain can express this, because it relates two fields.
        if self.reset_thetadot_bound > self.max_speed {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "Pendulum reset_thetadot_bound ({}) must not exceed max_speed ({}), or the first \
                 observation would fall outside the declared observation space",
                self.reset_thetadot_bound, self.max_speed
            )));
        }
        Ok(())
    }
}

impl PendulumParams {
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
    use super::*;

    #[test]
    fn schema_is_well_formed() {
        PENDULUM_PARAM_SCHEMA
            .validate_schema()
            .expect("Pendulum schema is well formed");
    }

    /// The defaults are pinned as literals, not derived from the struct, so a change to either
    /// side of the owner has to be made deliberately in both.
    #[test]
    fn defaults_match_the_gymnasium_reference_values() {
        let params = PendulumParams::defaults();
        assert_eq!(params.gravity, 10.0);
        assert_eq!(params.mass, 1.0);
        assert_eq!(params.length, 1.0);
        assert_eq!(params.reset_theta_bound, std::f64::consts::PI);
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
                PENDULUM_PARAM_SCHEMA.field(name).unwrap().mutability,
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
                    .unwrap()
                    .mutability
                    .is_dynamic(),
                "{name} changes no published space"
            );
        }
    }

    /// The resident kernel indexes the device buffer by these constants, so a reordering of the
    /// schema that left them alone would silently feed the kernel the wrong field.
    #[test]
    fn the_index_table_matches_the_schema_declaration_order() {
        let expected = [
            (IDX_GRAVITY, "gravity"),
            (IDX_MASS, "mass"),
            (IDX_LENGTH, "length"),
            (IDX_RESET_THETA_BOUND, "reset_theta_bound"),
            (IDX_RESET_THETADOT_BOUND, "reset_thetadot_bound"),
            (IDX_DT, "dt"),
            (IDX_MAX_SPEED, "max_speed"),
            (IDX_MAX_TORQUE, "max_torque"),
        ];
        assert_eq!(PENDULUM_PARAM_SCHEMA.fields().len(), PENDULUM_PARAM_COUNT);
        for (index, name) in expected {
            assert_eq!(PENDULUM_PARAM_SCHEMA.fields()[index].name, name);
            assert_eq!(PENDULUM_PARAM_SCHEMA.index_of(name), Some(index));
        }
    }

    /// The exact `f32` values the resident kernel used to bake as literals. If a default moves,
    /// this fails before any GPU agreement test does, and says which number moved.
    #[test]
    fn the_f32_casts_equal_the_literals_the_resident_kernel_baked() {
        let device = PendulumParams::defaults().to_f32_values();
        assert_eq!(device[IDX_GRAVITY], 10.0_f32);
        assert_eq!(device[IDX_MASS], 1.0_f32);
        assert_eq!(device[IDX_LENGTH], 1.0_f32);
        // The kernel baked `3.14159265f32`, which is exactly this cast of π.
        assert_eq!(device[IDX_RESET_THETA_BOUND], std::f32::consts::PI);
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

    #[test]
    fn every_corner_of_the_default_randomization_box_is_valid() {
        // A sampler told to draw from the declared default ranges must never produce a level the
        // environment then refuses; that would make randomization silently lossy.
        let schema = PendulumParams::schema();
        let mut low = Vec::new();
        let mut high = Vec::new();
        for field in schema.fields() {
            low.push(field.default_range.0);
            high.push(field.default_range.1);
        }
        for corner in [low, high] {
            PendulumParams::from_values_checked(&corner)
                .expect("every corner of the default randomization box must be valid");
        }
    }
}
