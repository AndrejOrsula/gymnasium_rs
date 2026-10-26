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

use gymnasium_core::{GymnasiumError, GymnasiumResult, ParamMutability, Scale};

use super::contract::MAGNITUDE_MAX;
use super::params_spec::{ensure_below, params_spec};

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

/// Finite level bound for the two velocity components of an initial state.
///
/// The environment only requires them to be finite, which is not a range an optimiser can search.
/// This is a documented choice for the LEVEL schema alone: wide enough that no reachable start
/// state is excluded, narrow enough to be a usable search bound.
const VELOCITY_LEVEL_MAX: f64 = 10.0;

params_spec! {
    /// CartPole's parameters.
    pub struct CartPoleParams {
        /// Gravitational acceleration.
        gravity: f64 [IDX_GRAVITY] = field(DEFAULT_GRAVITY, (0.0, MAGNITUDE_MAX))
            .with_aliases(&["g"])
            .with_default_range(5.0, 15.0)
            .with_doc("gravitational acceleration"),
        /// Cart mass.
        mass_cart: f64 [IDX_MASS_CART] = field(DEFAULT_MASS_CART, (1.0e-6, MAGNITUDE_MAX))
            .with_aliases(&["masscart"])
            .with_default_range(0.5, 2.0)
            .with_scale(Scale::Log)
            .with_doc("cart mass"),
        /// Pole mass.
        mass_pole: f64 [IDX_MASS_POLE] = field(DEFAULT_MASS_POLE, (1.0e-6, MAGNITUDE_MAX))
            .with_aliases(&["masspole"])
            .with_default_range(0.05, 0.5)
            .with_scale(Scale::Log)
            .with_doc("pole mass"),
        /// HALF the pole's length, matching the reference's `length` attribute.
        length: f64 [IDX_LENGTH] = field(DEFAULT_LENGTH, (1.0e-6, MAGNITUDE_MAX))
            .with_default_range(0.25, 1.0)
            .with_scale(Scale::Log)
            .with_doc("half the pole's length, matching the reference attribute"),
        /// Magnitude of the force each action applies.
        force_mag: f64 [IDX_FORCE_MAG] = field(DEFAULT_FORCE_MAG, (1.0e-6, MAGNITUDE_MAX))
            .with_default_range(5.0, 20.0)
            .with_scale(Scale::Log)
            .with_doc("magnitude of the force each action applies"),
        /// Lower end of the uniform draw applied to all four state components.
        reset_low: f64 [IDX_RESET_LOW] = field(
            DEFAULT_RESET_LOW,
            (-MAGNITUDE_MAX, MAGNITUDE_MAX),
        )
            // Bounded by the smallest theta threshold a sampler may draw (0.1 rad), so that every
            // corner of the declared randomization box is a level this environment accepts.
            .with_default_range(-0.09, -0.01)
            .with_doc("lower end of the uniform draw applied to all four state components"),
        /// Upper end of that draw.
        reset_high: f64 [IDX_RESET_HIGH] = field(
            DEFAULT_RESET_HIGH,
            (-MAGNITUDE_MAX, MAGNITUDE_MAX),
        )
            .with_default_range(0.01, 0.09)
            .with_doc("upper end of the uniform reset draw"),
        /// Emit the Sutton and Barto reward convention (`-1` on failure) instead of `+1` per step.
        ///
        /// Its device slot carries `0.0` or `1.0`, the `f64` transport of the boolean field.
        sutton_barto_reward: bool [IDX_SUTTON_BARTO_REWARD] = field(0.0, (0.0, 1.0))
            .with_doc("emit the Sutton and Barto reward convention instead of +1 per step"),
        /// Integration step; also the published decision interval, so it is fixed at construction.
        tau: f64 [IDX_TAU] = field(DEFAULT_TAU, (1.0e-6, 1.0))
            .with_mutability(ParamMutability::Static)
            .with_default_range(0.01, 0.05)
            .with_doc("integration step; published as the decision interval"),
        /// Cart-position failure threshold; the observation space declares twice this.
        x_threshold: f64 [IDX_X_THRESHOLD] = field(DEFAULT_X_THRESHOLD, (1.0e-6, MAGNITUDE_MAX))
            .with_mutability(ParamMutability::Static)
            .with_default_range(1.0, 5.0)
            .with_doc("cart-position failure threshold; the observation space declares twice this"),
        /// Pole-angle failure threshold in radians; the observation space declares twice this.
        theta_threshold_radians: f64 [IDX_THETA_THRESHOLD_RADIANS] = field(
            DEFAULT_THETA_THRESHOLD_RADIANS,
            (1.0e-6, std::f64::consts::PI),
        )
            .with_mutability(ParamMutability::Static)
            .with_default_range(0.1, 0.5)
            .with_doc("pole-angle failure threshold; the observation space declares twice this"),
    }

    /// Number of `f32` slots one lane occupies in the device parameter buffer.
    ///
    /// `total_mass` and `polemass_length` deliberately have no slot: they are exact functions of
    /// the mass and length fields, and a kernel derives them from those slots rather than reading
    /// a fifth mass number that could disagree.
    count CART_POLE_PARAM_COUNT;

    /// CartPole's declared schema, in flat-vector order.
    schema CART_POLE_PARAM_SCHEMA;

    /// CartPole's declared level schema: what an environment designer proposes, the searchable
    /// parameters followed by one field per initial-state component.
    level CART_POLE_LEVEL_SCHEMA = [
        gravity, mass_cart, mass_pole, length, force_mag, reset_low, reset_high;
        init_x = field(0.0, (-DEFAULT_X_THRESHOLD, DEFAULT_X_THRESHOLD))
            .with_default_range(DEFAULT_RESET_LOW, DEFAULT_RESET_HIGH)
            .with_doc("initial cart position"),
        // The two velocities are only required to be finite by the environment, so the level
        // domain is a documented finite range a designer can search rather than an unusable
        // infinity.
        init_x_dot = field(0.0, (-VELOCITY_LEVEL_MAX, VELOCITY_LEVEL_MAX))
            .with_default_range(DEFAULT_RESET_LOW, DEFAULT_RESET_HIGH)
            .with_doc("initial cart velocity"),
        init_theta = field(
            0.0,
            (-DEFAULT_THETA_THRESHOLD_RADIANS, DEFAULT_THETA_THRESHOLD_RADIANS),
        )
            .with_default_range(DEFAULT_RESET_LOW, DEFAULT_RESET_HIGH)
            .with_doc("initial pole angle"),
        init_theta_dot = field(0.0, (-VELOCITY_LEVEL_MAX, VELOCITY_LEVEL_MAX))
            .with_default_range(DEFAULT_RESET_LOW, DEFAULT_RESET_HIGH)
            .with_doc("initial pole angular velocity"),
    ];

    validate cross_field_rules;
}

impl CartPoleParams {
    /// The cross-field rules `validate` runs, in reporting order.
    fn cross_field_rules(&self) -> GymnasiumResult<()> {
        ensure_below(
            "CartPole",
            ("reset_low", self.reset_low),
            ("reset_high", self.reset_high),
        )?;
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
    use gymnasium_core::EnvParams;

    use super::*;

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
                .expect("sutton_barto_reward is part of the CartPole schema")
                .mutability
                .is_dynamic()
        );
        for name in ["tau", "x_threshold", "theta_threshold_radians"] {
            assert_eq!(
                CART_POLE_PARAM_SCHEMA
                    .field(name)
                    .expect("checked parameter name is part of the CartPole schema")
                    .mutability,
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
        let restored = CartPoleParams::from_values_checked(&params.to_values())
            .expect("valid CartPole parameters round-trip through the checked layout");
        assert!(restored.sutton_barto_reward);
        assert_eq!(restored, params);
    }

    /// Pins the exact `f32` device values of the defaults, including the two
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
