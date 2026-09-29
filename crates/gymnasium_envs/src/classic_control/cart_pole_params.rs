//! The one owner of CartPole's physics, reset distribution, and declared bounds.
//!
//! See [`super::pendulum_params`] for the mutability rule. CartPole leaves three fields static:
//! `tau` sets the published decision interval, and the two thresholds set the observation space's
//! bounds (the space declares twice each threshold, so a terminating state is still representable).
//!
//! `sutton_barto_reward` is dynamic. It changes which numbers the reward takes, not the shape or
//! dtype of anything, so it fits the rule; the declared reward range already covers the union of
//! both regimes. Flipping it mid-episode is legal and semantically odd, which is documented rather
//! than guarded.
//!
//! `total_mass` and `polemass_length` are not fields. They are exact functions of `mass_cart`,
//! `mass_pole`, and `length`, and storing them would let a caller set an inconsistent triple.

use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, ParamField, ParamKind, ParamMutability,
    ParamSchema, Scale,
};

pub(crate) const DEFAULT_GRAVITY: f64 = 9.8;
pub(crate) const DEFAULT_MASS_CART: f64 = 1.0;
pub(crate) const DEFAULT_MASS_POLE: f64 = 0.1;
pub(crate) const DEFAULT_LENGTH: f64 = 0.5;
pub(crate) const DEFAULT_FORCE_MAG: f64 = 10.0;
pub(crate) const DEFAULT_TAU: f64 = 0.02;
pub(crate) const DEFAULT_THETA_THRESHOLD_RADIANS: f64 = 12.0 * 2.0 * std::f64::consts::PI / 360.0;
pub(crate) const DEFAULT_X_THRESHOLD: f64 = 2.4;
pub(crate) const DEFAULT_RESET_LOW: f64 = -0.05;
pub(crate) const DEFAULT_RESET_HIGH: f64 = 0.05;

const MAGNITUDE_MAX: f64 = 1.0e6;

/// Finite level bound for the two velocity components of an initial state.
///
/// The environment only requires them to be finite, which is not a range an optimiser can search.
/// This is a documented choice for the LEVEL schema alone: wide enough that no reachable start
/// state is excluded, narrow enough to be a usable search bound.
const VELOCITY_LEVEL_MAX: f64 = 10.0;

/// CartPole's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartPoleParams {
    /// Gravitational acceleration.
    pub gravity: f64,
    /// Cart mass.
    pub mass_cart: f64,
    /// Pole mass.
    pub mass_pole: f64,
    /// HALF the pole's length, matching the reference's `length` attribute.
    pub length: f64,
    /// Magnitude of the force each action applies.
    pub force_mag: f64,
    /// Lower end of the uniform draw applied to all four state components.
    pub reset_low: f64,
    /// Upper end of that draw.
    pub reset_high: f64,
    /// Emit the Sutton and Barto reward convention (`-1` on failure) instead of `+1` per step.
    pub sutton_barto_reward: bool,
    /// Integration step; also the published decision interval, so it is fixed at construction.
    pub tau: f64,
    /// Cart-position failure threshold; the observation space declares twice this.
    pub x_threshold: f64,
    /// Pole-angle failure threshold in radians; the observation space declares twice this.
    pub theta_threshold_radians: f64,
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
        "mass_cart",
        ParamKind::F64,
        DEFAULT_MASS_CART,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_aliases(&["masscart"])
    .with_default_range(0.5, 2.0)
    .with_scale(Scale::Log)
    .with_doc("cart mass"),
    ParamField::new(
        "mass_pole",
        ParamKind::F64,
        DEFAULT_MASS_POLE,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_aliases(&["masspole"])
    .with_default_range(0.05, 0.5)
    .with_scale(Scale::Log)
    .with_doc("pole mass"),
    ParamField::new(
        "length",
        ParamKind::F64,
        DEFAULT_LENGTH,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_default_range(0.25, 1.0)
    .with_scale(Scale::Log)
    .with_doc("half the pole's length, matching the reference attribute"),
    ParamField::new(
        "force_mag",
        ParamKind::F64,
        DEFAULT_FORCE_MAG,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_default_range(5.0, 20.0)
    .with_scale(Scale::Log)
    .with_doc("magnitude of the force each action applies"),
    ParamField::new(
        "reset_low",
        ParamKind::F64,
        DEFAULT_RESET_LOW,
        (-MAGNITUDE_MAX, MAGNITUDE_MAX),
    )
    // Bounded by the smallest theta threshold a sampler may draw (0.1 rad), so that every
    // corner of the declared randomization box is a level this environment accepts.
    .with_default_range(-0.09, -0.01)
    .with_doc("lower end of the uniform draw applied to all four state components"),
    ParamField::new(
        "reset_high",
        ParamKind::F64,
        DEFAULT_RESET_HIGH,
        (-MAGNITUDE_MAX, MAGNITUDE_MAX),
    )
    .with_default_range(0.01, 0.09)
    .with_doc("upper end of the uniform reset draw"),
    ParamField::new("sutton_barto_reward", ParamKind::Bool, 0.0, (0.0, 1.0))
        .with_doc("emit the Sutton and Barto reward convention instead of +1 per step"),
    ParamField::new("tau", ParamKind::F64, DEFAULT_TAU, (1.0e-6, 1.0))
        .with_mutability(ParamMutability::Static)
        .with_default_range(0.01, 0.05)
        .with_doc("integration step; published as the decision interval"),
    ParamField::new(
        "x_threshold",
        ParamKind::F64,
        DEFAULT_X_THRESHOLD,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(1.0, 5.0)
    .with_doc("cart-position failure threshold; the observation space declares twice this"),
    ParamField::new(
        "theta_threshold_radians",
        ParamKind::F64,
        DEFAULT_THETA_THRESHOLD_RADIANS,
        (1.0e-6, std::f64::consts::PI),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(0.1, 0.5)
    .with_doc("pole-angle failure threshold; the observation space declares twice this"),
];

/// Index of each field in the flat vector and in the per-lane device parameter buffer.
///
/// The CubeCL kernels read `params[lane * CART_POLE_PARAM_COUNT + k]`, so these indices are a
/// device-side contract, not an implementation detail. `total_mass` and `polemass_length` are
/// deliberately absent: they are exact functions of the mass and length fields, and a kernel
/// derives them from the slots below rather than reading a fifth mass number that could disagree.
pub const IDX_GRAVITY: usize = 0;
/// See [`IDX_GRAVITY`].
pub const IDX_MASS_CART: usize = 1;
/// See [`IDX_GRAVITY`].
pub const IDX_MASS_POLE: usize = 2;
/// See [`IDX_GRAVITY`].
pub const IDX_LENGTH: usize = 3;
/// See [`IDX_GRAVITY`].
pub const IDX_FORCE_MAG: usize = 4;
/// See [`IDX_GRAVITY`].
pub const IDX_RESET_LOW: usize = 5;
/// See [`IDX_GRAVITY`].
pub const IDX_RESET_HIGH: usize = 6;
/// See [`IDX_GRAVITY`]. Carries `0.0` or `1.0`, the `f64` transport of the boolean field.
pub const IDX_SUTTON_BARTO_REWARD: usize = 7;
/// See [`IDX_GRAVITY`].
pub const IDX_TAU: usize = 8;
/// See [`IDX_GRAVITY`].
pub const IDX_X_THRESHOLD: usize = 9;
/// See [`IDX_GRAVITY`].
pub const IDX_THETA_THRESHOLD_RADIANS: usize = 10;

/// Number of `f32` slots one lane occupies in the device parameter buffer.
pub const CART_POLE_PARAM_COUNT: usize = 11;

/// CartPole's declared schema, in flat-vector order.
pub const CART_POLE_PARAM_SCHEMA: ParamSchema = ParamSchema::new(FIELDS);

/// CartPole's level fields: the searchable parameters, then one field per initial-state component.
///
/// The parameter half is written as `FIELDS[..]` rather than re-declared, so the two schemas
/// cannot drift: there is one declaration of each field and the level schema borrows it.
const LEVEL_FIELDS: &[ParamField] = &[
    FIELDS[IDX_GRAVITY],
    FIELDS[IDX_MASS_CART],
    FIELDS[IDX_MASS_POLE],
    FIELDS[IDX_LENGTH],
    FIELDS[IDX_FORCE_MAG],
    FIELDS[IDX_RESET_LOW],
    FIELDS[IDX_RESET_HIGH],
    ParamField::new(
        "init_x",
        ParamKind::F64,
        0.0,
        (-DEFAULT_X_THRESHOLD, DEFAULT_X_THRESHOLD),
    )
    .with_default_range(DEFAULT_RESET_LOW, DEFAULT_RESET_HIGH)
    .with_doc("initial cart position"),
    // The two velocities are only required to be finite by the environment, so the level domain
    // is a documented finite range a designer can search rather than an unusable infinity.
    ParamField::new(
        "init_x_dot",
        ParamKind::F64,
        0.0,
        (-VELOCITY_LEVEL_MAX, VELOCITY_LEVEL_MAX),
    )
    .with_default_range(DEFAULT_RESET_LOW, DEFAULT_RESET_HIGH)
    .with_doc("initial cart velocity"),
    ParamField::new(
        "init_theta",
        ParamKind::F64,
        0.0,
        (
            -DEFAULT_THETA_THRESHOLD_RADIANS,
            DEFAULT_THETA_THRESHOLD_RADIANS,
        ),
    )
    .with_default_range(DEFAULT_RESET_LOW, DEFAULT_RESET_HIGH)
    .with_doc("initial pole angle"),
    ParamField::new(
        "init_theta_dot",
        ParamKind::F64,
        0.0,
        (-VELOCITY_LEVEL_MAX, VELOCITY_LEVEL_MAX),
    )
    .with_default_range(DEFAULT_RESET_LOW, DEFAULT_RESET_HIGH)
    .with_doc("initial pole angular velocity"),
];

/// CartPole's declared level schema: what an environment designer proposes.
pub const CART_POLE_LEVEL_SCHEMA: ParamSchema = ParamSchema::new(LEVEL_FIELDS);

impl Default for CartPoleParams {
    fn default() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY,
            mass_cart: DEFAULT_MASS_CART,
            mass_pole: DEFAULT_MASS_POLE,
            length: DEFAULT_LENGTH,
            force_mag: DEFAULT_FORCE_MAG,
            reset_low: DEFAULT_RESET_LOW,
            reset_high: DEFAULT_RESET_HIGH,
            sutton_barto_reward: false,
            tau: DEFAULT_TAU,
            x_threshold: DEFAULT_X_THRESHOLD,
            theta_threshold_radians: DEFAULT_THETA_THRESHOLD_RADIANS,
        }
    }
}

impl EnvParams for CartPoleParams {
    fn schema() -> ParamSchema {
        CART_POLE_PARAM_SCHEMA
    }

    fn level_schema() -> ParamSchema {
        CART_POLE_LEVEL_SCHEMA
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.gravity,
            self.mass_cart,
            self.mass_pole,
            self.length,
            self.force_mag,
            self.reset_low,
            self.reset_high,
            f64::from(u8::from(self.sutton_barto_reward)),
            self.tau,
            self.x_threshold,
            self.theta_threshold_radians,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            gravity: values[0],
            mass_cart: values[1],
            mass_pole: values[2],
            length: values[3],
            force_mag: values[4],
            reset_low: values[5],
            reset_high: values[6],
            sutton_barto_reward: values[7] != 0.0,
            tau: values[8],
            x_threshold: values[9],
            theta_threshold_radians: values[10],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        if self.reset_low >= self.reset_high {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "CartPole reset_low ({}) must be strictly below reset_high ({})",
                self.reset_low, self.reset_high
            )));
        }
        // The same draw seeds all four components, so it must fit inside BOTH thresholds or the
        // environment could reset into an already-terminal state.
        let bound = self.reset_low.abs().max(self.reset_high.abs());
        if bound > self.x_threshold || bound > self.theta_threshold_radians {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "CartPole reset range [{}, {}) must fit inside both failure thresholds \
                 (x {}, theta {}), or a reset could start in a terminal state",
                self.reset_low, self.reset_high, self.x_threshold, self.theta_threshold_radians
            )));
        }
        Ok(())
    }
}

impl CartPoleParams {
    /// Total system mass, derived so the two masses cannot disagree with it.
    #[must_use]
    pub fn total_mass(&self) -> f64 {
        self.mass_cart + self.mass_pole
    }

    /// The reference's `polemass_length`, derived for the same reason.
    #[must_use]
    pub fn polemass_length(&self) -> f64 {
        self.mass_pole * self.length
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_is_well_formed() {
        CART_POLE_PARAM_SCHEMA
            .validate_schema()
            .expect("CartPole schema is well formed");
    }

    #[test]
    fn defaults_match_the_gymnasium_reference_values() {
        let params = CartPoleParams::defaults();
        assert_eq!(params.gravity, 9.8);
        assert_eq!(params.mass_cart, 1.0);
        assert_eq!(params.mass_pole, 0.1);
        assert_eq!(params.length, 0.5);
        assert_eq!(params.force_mag, 10.0);
        assert_eq!(params.tau, 0.02);
        assert_eq!(params.x_threshold, 2.4);
        assert_eq!(params.reset_low, -0.05);
        assert_eq!(params.reset_high, 0.05);
        assert!(!params.sutton_barto_reward);
        assert_eq!(params.total_mass(), 1.1);
        assert_eq!(params.polemass_length(), 0.1 * 0.5);
        assert_eq!(
            params.theta_threshold_radians,
            12.0 * 2.0 * std::f64::consts::PI / 360.0
        );
    }

    /// The derived quantities must follow the fields they are derived from, which is the whole
    /// reason they are not stored.
    #[test]
    fn derived_masses_follow_their_inputs() {
        let mut params = CartPoleParams::defaults();
        params.mass_pole = 0.4;
        params.length = 2.0;
        assert_eq!(params.total_mass(), 1.4);
        assert_eq!(params.polemass_length(), 0.8);
    }

    #[test]
    fn the_reward_convention_is_dynamic_and_the_spec_bounds_are_static() {
        assert!(
            CART_POLE_PARAM_SCHEMA
                .field("sutton_barto_reward")
                .unwrap()
                .mutability
                .is_dynamic()
        );
        for name in ["tau", "x_threshold", "theta_threshold_radians"] {
            assert_eq!(
                CART_POLE_PARAM_SCHEMA.field(name).unwrap().mutability,
                ParamMutability::Static
            );
        }
    }

    #[test]
    fn a_reset_range_that_could_start_terminal_is_rejected() {
        let mut params = CartPoleParams::defaults();
        params.reset_low = -0.5;
        params.reset_high = 0.5;
        assert!(
            params.validate().is_err(),
            "0.5 rad exceeds the 12-degree pole threshold"
        );
    }

    #[test]
    fn the_boolean_field_round_trips_through_the_flat_vector() {
        let mut params = CartPoleParams::defaults();
        params.sutton_barto_reward = true;
        let restored = CartPoleParams::from_values_checked(&params.to_values()).unwrap();
        assert!(restored.sutton_barto_reward);
        assert_eq!(restored, params);
    }

    #[test]
    fn every_corner_of_the_default_randomization_box_is_valid() {
        let schema = CartPoleParams::schema();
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
            CartPoleParams::from_values_checked(&corner)
                .expect("every corner of the default randomization box must be valid");
        }
    }

    /// The CubeCL kernels index the device buffer by these constants, so a reordering of the
    /// schema that left them alone would silently feed every kernel the wrong field.
    #[test]
    fn the_index_table_matches_the_schema_declaration_order() {
        let expected = [
            (IDX_GRAVITY, "gravity"),
            (IDX_MASS_CART, "mass_cart"),
            (IDX_MASS_POLE, "mass_pole"),
            (IDX_LENGTH, "length"),
            (IDX_FORCE_MAG, "force_mag"),
            (IDX_RESET_LOW, "reset_low"),
            (IDX_RESET_HIGH, "reset_high"),
            (IDX_SUTTON_BARTO_REWARD, "sutton_barto_reward"),
            (IDX_TAU, "tau"),
            (IDX_X_THRESHOLD, "x_threshold"),
            (IDX_THETA_THRESHOLD_RADIANS, "theta_threshold_radians"),
        ];
        assert_eq!(CART_POLE_PARAM_SCHEMA.fields().len(), CART_POLE_PARAM_COUNT);
        for (index, name) in expected {
            assert_eq!(CART_POLE_PARAM_SCHEMA.fields()[index].name, name);
            assert_eq!(CART_POLE_PARAM_SCHEMA.index_of(name), Some(index));
        }
    }

    /// The exact `f32` values the CubeCL kernels used to bake as literals, including the two
    /// derived quantities. If a default moves, this fails before any GPU agreement test does,
    /// and says which number moved.
    #[test]
    fn the_f32_casts_equal_the_literals_the_kernels_baked() {
        let params = CartPoleParams::defaults();
        let device = params.to_f32_values();
        assert_eq!(device[IDX_GRAVITY], 9.8_f32);
        assert_eq!(device[IDX_MASS_CART], 1.0_f32);
        assert_eq!(device[IDX_MASS_POLE], 0.1_f32);
        assert_eq!(device[IDX_LENGTH], 0.5_f32);
        assert_eq!(device[IDX_FORCE_MAG], 10.0_f32);
        assert_eq!(device[IDX_RESET_LOW], -0.05_f32);
        assert_eq!(device[IDX_RESET_HIGH], 0.05_f32);
        assert_eq!(device[IDX_SUTTON_BARTO_REWARD], 0.0_f32);
        assert_eq!(device[IDX_TAU], 0.02_f32);
        assert_eq!(device[IDX_X_THRESHOLD], 2.4_f32);
        // The kernels baked a hand-typed `0.2094395f32`, which is 2e-8 below the `f32` cast of
        // the exact 12-degree threshold this owner holds. Reading the buffer moves the resident
        // termination boundary by that amount, far inside the documented GPU tolerance and below
        // the resolution of any reachable state, and it removes a second, less precise owner.
        assert_eq!(device[IDX_THETA_THRESHOLD_RADIANS], 0.209_439_52_f32);
        assert!((device[IDX_THETA_THRESHOLD_RADIANS] - 0.2094395_f32).abs() < 1.0e-7);

        // The two derived quantities the kernels compute from the slots above, in the `f32` the
        // device works in. They agree with the `f64` host derivation to `f32` precision, which is
        // the whole contract: the device never reads a fifth mass number that could disagree.
        assert_eq!(device[IDX_MASS_CART] + device[IDX_MASS_POLE], 1.1_f32);
        assert_eq!(device[IDX_MASS_POLE] * device[IDX_LENGTH], 0.05_f32);
        assert!(
            (f64::from(device[IDX_MASS_CART] + device[IDX_MASS_POLE]) - params.total_mass()).abs()
                < 1.0e-7
        );
        assert!(
            (f64::from(device[IDX_MASS_POLE] * device[IDX_LENGTH]) - params.polemass_length())
                .abs()
                < 1.0e-7
        );
    }
}
