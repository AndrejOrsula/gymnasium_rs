//! The one owner of PointMass's physics, reset distribution, and declared bounds.
//!
//! PointMass is the workspace's own environment rather than a Gymnasium port, and it exists to
//! exercise a multi-dimensional action space with DIFFERENT bounds per dimension. Those bounds
//! are therefore static, like every other published space bound.

use gymnasium_core::{GymnasiumError, GymnasiumResult, ParamMutability, Scale};

use super::contract::MAGNITUDE_MAX;
use super::params_spec::{self, params_spec};

pub(crate) const DEFAULT_ARENA_BOUND: f64 = 3.0;
pub(crate) const DEFAULT_MAX_SPEED: f64 = 5.0;
pub(crate) const DEFAULT_DT: f64 = 0.05;
pub(crate) const DEFAULT_DRAG: f64 = 0.1;
pub(crate) const DEFAULT_ACTION_COST: f64 = 0.05;
pub(crate) const DEFAULT_ACTION_LOW: [f32; 2] = [-1.0, -2.0];
pub(crate) const DEFAULT_ACTION_HIGH: [f32; 2] = [1.0, 2.0];
pub(crate) const DEFAULT_RESET_RADIUS_LOW: f64 = 1.5;
pub(crate) const DEFAULT_RESET_RADIUS_HIGH: f64 = 2.5;

params_spec! {
    /// PointMass's parameters.
    pub struct PointMassParams {
        /// Linear drag coefficient in `v' = v + a*dt - drag*v*dt`.
        drag: f64 [IDX_DRAG] = field(DEFAULT_DRAG, (0.0, 100.0))
            .with_default_range(0.01, 0.5)
            .with_doc("linear drag coefficient"),
        /// Weight of the squared-thrust penalty in the reward.
        action_cost: f64 [IDX_ACTION_COST] = field(DEFAULT_ACTION_COST, (0.0, 100.0))
            .with_mutability(ParamMutability::Static)
            .with_default_range(0.01, 0.2)
            .with_doc(
                "weight of the squared-thrust penalty in the reward; static because the published \
                 reward range is derived from it",
            ),
        /// Inner radius of the ring the initial position is drawn from.
        reset_radius_low: f64 [IDX_RESET_RADIUS_LOW] = field(
            DEFAULT_RESET_RADIUS_LOW,
            (0.0, DEFAULT_ARENA_BOUND),
        )
            .with_default_range(0.5, 1.5)
            .with_doc("inner radius of the ring the initial position is drawn from"),
        /// Outer radius of that ring.
        reset_radius_high: f64 [IDX_RESET_RADIUS_HIGH] = field(
            DEFAULT_RESET_RADIUS_HIGH,
            (0.0, DEFAULT_ARENA_BOUND),
        )
            .with_default_range(2.0, 3.0)
            .with_doc("outer radius of that ring"),
        /// Half-width of the square arena; also the observation-space position bound.
        arena_bound: f64 [IDX_ARENA_BOUND] = field(DEFAULT_ARENA_BOUND, (1.0e-6, MAGNITUDE_MAX))
            .with_mutability(ParamMutability::Static)
            // The smallest arena a sampler may draw must still contain the largest reset ring it
            // may draw, so that every corner of the declared randomization box is a level this
            // environment accepts.
            .with_default_range(3.0, 10.0)
            .with_scale(Scale::Log)
            .with_doc("half-width of the square arena; also the observation-space position bound"),
        /// Per-component velocity clamp; also the observation-space velocity bound.
        max_speed: f64 [IDX_MAX_SPEED] = field(DEFAULT_MAX_SPEED, (1.0e-6, MAGNITUDE_MAX))
            .with_mutability(ParamMutability::Static)
            .with_default_range(1.0, 10.0)
            .with_scale(Scale::Log)
            .with_doc("per-component velocity clamp; also the observation-space velocity bound"),
        /// Integration step; also the published decision interval.
        dt: f64 [IDX_DT] = field(DEFAULT_DT, (1.0e-6, 1.0))
            .with_mutability(ParamMutability::Static)
            .with_default_range(0.01, 0.1)
            .with_doc("integration step; published as the decision interval"),
        /// Action-space lower bound for the x thrust.
        action_low_x: f64 [IDX_ACTION_LOW_X] = field(
            DEFAULT_ACTION_LOW[0] as f64,
            (-MAGNITUDE_MAX, 0.0),
        )
            .with_mutability(ParamMutability::Static)
            .with_default_range(-2.0, -1.0)
            .with_doc("action-space lower bound for the x thrust"),
        /// Action-space lower bound for the y thrust.
        action_low_y: f64 [IDX_ACTION_LOW_Y] = field(
            DEFAULT_ACTION_LOW[1] as f64,
            (-MAGNITUDE_MAX, 0.0),
        )
            .with_mutability(ParamMutability::Static)
            .with_default_range(-3.0, -2.0)
            .with_doc("action-space lower bound for the y thrust"),
        /// Action-space upper bound for the x thrust.
        action_high_x: f64 [IDX_ACTION_HIGH_X] = field(
            DEFAULT_ACTION_HIGH[0] as f64,
            (0.0, MAGNITUDE_MAX),
        )
            .with_mutability(ParamMutability::Static)
            .with_default_range(1.0, 2.0)
            .with_doc("action-space upper bound for the x thrust"),
        /// Action-space upper bound for the y thrust.
        action_high_y: f64 [IDX_ACTION_HIGH_Y] = field(
            DEFAULT_ACTION_HIGH[1] as f64,
            (0.0, MAGNITUDE_MAX),
        )
            .with_mutability(ParamMutability::Static)
            .with_default_range(2.0, 3.0)
            .with_doc("action-space upper bound for the y thrust"),
    }

    /// Number of `f32` slots one lane occupies in the device parameter buffer.
    count POINT_MASS_PARAM_COUNT;

    /// PointMass's declared schema, in flat-vector order.
    schema POINT_MASS_PARAM_SCHEMA;

    /// PointMass's declared level schema: what an environment designer proposes, the
    /// searchable parameters followed by one field per initial-state component.
    ///
    /// The schema is type-level, so its initial-state bounds are those of the default arena
    /// (`±3`) and speed limit (`±5`); it cannot follow an `arena_bound` or `max_speed` chosen at
    /// construction. `validate_reset_candidate` checks a candidate against the instance's own
    /// bounds, so a search over a non-default instance must stay inside that instance's arena.
    level POINT_MASS_LEVEL_SCHEMA = [
        drag, reset_radius_low, reset_radius_high;
        init_x = field(0.0, (-DEFAULT_ARENA_BOUND, DEFAULT_ARENA_BOUND))
            .with_default_range(-DEFAULT_RESET_RADIUS_HIGH, DEFAULT_RESET_RADIUS_HIGH)
            .with_doc("initial x position"),
        init_y = field(0.0, (-DEFAULT_ARENA_BOUND, DEFAULT_ARENA_BOUND))
            .with_default_range(-DEFAULT_RESET_RADIUS_HIGH, DEFAULT_RESET_RADIUS_HIGH)
            .with_doc("initial y position"),
        init_vx = field(0.0, (-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED))
            .with_default_range(-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED)
            .with_doc("initial x velocity"),
        init_vy = field(0.0, (-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED))
            .with_default_range(-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED)
            .with_doc("initial y velocity"),
    ];

    validate cross_field_rules;
}

impl PointMassParams {
    /// The cross-field rules `validate` runs, in reporting order.
    fn cross_field_rules(&self) -> GymnasiumResult<()> {
        params_spec::ensure_below(
            "PointMass",
            ("reset_radius_low", self.reset_radius_low),
            ("reset_radius_high", self.reset_radius_high),
        )?;
        // The draw places the point on a ring of that radius, so a ring outside the arena would
        // reset outside the declared observation space.
        if self.reset_radius_high > self.arena_bound {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "PointMass reset_radius_high ({}) must stay inside the arena ({})",
                self.reset_radius_high, self.arena_bound
            )));
        }
        if self.action_low_x >= self.action_high_x || self.action_low_y >= self.action_high_y {
            return Err(GymnasiumError::InvalidConfigError(
                "PointMass action bounds must be ordered per dimension".to_string(),
            ));
        }
        Ok(())
    }

    /// The per-dimension action bounds in the `f32` precision the action space uses.
    #[must_use]
    pub fn action_bounds_f32(&self) -> ([f32; 2], [f32; 2]) {
        (
            [self.action_low_x as f32, self.action_low_y as f32],
            [self.action_high_x as f32, self.action_high_y as f32],
        )
    }
}

#[cfg(test)]
mod tests {
    use gymnasium_core::EnvParams;

    use super::*;

    #[test]
    fn defaults_match_the_shipped_values() {
        let params = PointMassParams::defaults();
        assert_eq!(params.drag, 0.1);
        assert_eq!(params.action_cost, 0.05);
        assert_eq!(params.reset_radius_low, 1.5);
        assert_eq!(params.reset_radius_high, 2.5);
        assert_eq!(params.arena_bound, 3.0);
        assert_eq!(params.max_speed, 5.0);
        assert_eq!(params.dt, 0.05);
        assert_eq!(
            params.action_bounds_f32(),
            ([-1.0_f32, -2.0_f32], [1.0_f32, 2.0_f32])
        );
    }

    /// The per-dimension asymmetry is the whole reason this environment exists, so it is pinned.
    #[test]
    fn the_action_bounds_differ_per_dimension() {
        let (low, high) = PointMassParams::defaults().action_bounds_f32();
        assert_ne!(low[0], low[1]);
        assert_ne!(high[0], high[1]);
    }

    #[test]
    fn a_reset_ring_outside_the_arena_is_rejected() {
        let mut params = PointMassParams::defaults();
        params.reset_radius_high = 2.9;
        assert!(params.validate().is_ok());
        params.arena_bound = 2.0;
        assert!(params.validate().is_err());
    }

    /// Pins the exact `f32` device values of the defaults. If a default moves,
    /// this fails before any GPU agreement test does, and says which number moved.
    #[test]
    fn the_f32_casts_equal_the_literals_the_resident_kernel_baked() {
        let device = PointMassParams::defaults().to_f32_values();
        assert_eq!(device[IDX_DRAG], 0.1_f32);
        assert_eq!(device[IDX_ACTION_COST], 0.05_f32);
        assert_eq!(device[IDX_RESET_RADIUS_LOW], 1.5_f32);
        assert_eq!(device[IDX_RESET_RADIUS_HIGH], 2.5_f32);
        assert_eq!(device[IDX_ARENA_BOUND], 3.0_f32);
        assert_eq!(device[IDX_MAX_SPEED], 5.0_f32);
        assert_eq!(device[IDX_DT], 0.05_f32);
        assert_eq!(device[IDX_ACTION_LOW_X], -1.0_f32);
        assert_eq!(device[IDX_ACTION_LOW_Y], -2.0_f32);
        assert_eq!(device[IDX_ACTION_HIGH_X], 1.0_f32);
        assert_eq!(device[IDX_ACTION_HIGH_Y], 2.0_f32);
    }
}
