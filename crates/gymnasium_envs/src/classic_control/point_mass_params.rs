//! The one owner of PointMass's physics, reset distribution, and declared bounds.
//!
//! PointMass is the workspace's own environment rather than a Gymnasium port, and it exists to
//! exercise a multi-dimensional action space with DIFFERENT bounds per dimension. Those bounds
//! are therefore static, like every other published space bound.

use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, ParamField, ParamKind, ParamMutability,
    ParamSchema, Scale,
};

pub(crate) const DEFAULT_ARENA_BOUND: f64 = 3.0;
pub(crate) const DEFAULT_MAX_SPEED: f64 = 5.0;
pub(crate) const DEFAULT_DT: f64 = 0.05;
pub(crate) const DEFAULT_DRAG: f64 = 0.1;
pub(crate) const DEFAULT_ACTION_COST: f64 = 0.05;
pub(crate) const DEFAULT_ACTION_LOW: [f32; 2] = [-1.0, -2.0];
pub(crate) const DEFAULT_ACTION_HIGH: [f32; 2] = [1.0, 2.0];
pub(crate) const DEFAULT_RESET_RADIUS_LOW: f64 = 1.5;
pub(crate) const DEFAULT_RESET_RADIUS_HIGH: f64 = 2.5;

/// PointMass's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointMassParams {
    /// Linear drag coefficient in `v' = v + a*dt - drag*v*dt`.
    pub drag: f64,
    /// Weight of the squared-thrust penalty in the reward.
    pub action_cost: f64,
    /// Inner radius of the ring the initial position is drawn from.
    pub reset_radius_low: f64,
    /// Outer radius of that ring.
    pub reset_radius_high: f64,
    /// Half-width of the square arena; also the observation-space position bound.
    pub arena_bound: f64,
    /// Per-component velocity clamp; also the observation-space velocity bound.
    pub max_speed: f64,
    /// Integration step; also the published decision interval.
    pub dt: f64,
    /// Action-space lower bound for the x thrust.
    pub action_low_x: f64,
    /// Action-space lower bound for the y thrust.
    pub action_low_y: f64,
    /// Action-space upper bound for the x thrust.
    pub action_high_x: f64,
    /// Action-space upper bound for the y thrust.
    pub action_high_y: f64,
}

const FIELDS: &[ParamField] = &[
    ParamField::new("drag", ParamKind::F64, DEFAULT_DRAG, (0.0, 100.0))
        .with_default_range(0.01, 0.5)
        .with_doc("linear drag coefficient"),
    ParamField::new(
        "action_cost",
        ParamKind::F64,
        DEFAULT_ACTION_COST,
        (0.0, 100.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(0.01, 0.2)
    .with_doc(
        "weight of the squared-thrust penalty in the reward; static because the published \
         reward range is derived from it",
    ),
    ParamField::new(
        "reset_radius_low",
        ParamKind::F64,
        DEFAULT_RESET_RADIUS_LOW,
        (0.0, DEFAULT_ARENA_BOUND),
    )
    .with_default_range(0.5, 1.5)
    .with_doc("inner radius of the ring the initial position is drawn from"),
    ParamField::new(
        "reset_radius_high",
        ParamKind::F64,
        DEFAULT_RESET_RADIUS_HIGH,
        (0.0, DEFAULT_ARENA_BOUND),
    )
    .with_default_range(2.0, 3.0)
    .with_doc("outer radius of that ring"),
    ParamField::new(
        "arena_bound",
        ParamKind::F64,
        DEFAULT_ARENA_BOUND,
        (1.0e-6, 1.0e6),
    )
    .with_mutability(ParamMutability::Static)
    // The smallest arena a sampler may draw must still contain the largest reset ring it may
    // draw, so that every corner of the declared randomization box is a level this environment
    // accepts.
    .with_default_range(3.0, 10.0)
    .with_scale(Scale::Log)
    .with_doc("half-width of the square arena; also the observation-space position bound"),
    ParamField::new(
        "max_speed",
        ParamKind::F64,
        DEFAULT_MAX_SPEED,
        (1.0e-6, 1.0e6),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(1.0, 10.0)
    .with_scale(Scale::Log)
    .with_doc("per-component velocity clamp; also the observation-space velocity bound"),
    ParamField::new("dt", ParamKind::F64, DEFAULT_DT, (1.0e-6, 1.0))
        .with_mutability(ParamMutability::Static)
        .with_default_range(0.01, 0.1)
        .with_doc("integration step; published as the decision interval"),
    ParamField::new(
        "action_low_x",
        ParamKind::F64,
        DEFAULT_ACTION_LOW[0] as f64,
        (-1.0e6, 0.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(-2.0, -1.0)
    .with_doc("action-space lower bound for the x thrust"),
    ParamField::new(
        "action_low_y",
        ParamKind::F64,
        DEFAULT_ACTION_LOW[1] as f64,
        (-1.0e6, 0.0),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(-3.0, -2.0)
    .with_doc("action-space lower bound for the y thrust"),
    ParamField::new(
        "action_high_x",
        ParamKind::F64,
        DEFAULT_ACTION_HIGH[0] as f64,
        (0.0, 1.0e6),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(1.0, 2.0)
    .with_doc("action-space upper bound for the x thrust"),
    ParamField::new(
        "action_high_y",
        ParamKind::F64,
        DEFAULT_ACTION_HIGH[1] as f64,
        (0.0, 1.0e6),
    )
    .with_mutability(ParamMutability::Static)
    .with_default_range(2.0, 3.0)
    .with_doc("action-space upper bound for the y thrust"),
];

/// Index of each field in the flat vector and in the per-lane device parameter buffer.
///
/// The resident kernel reads `params[lane * POINT_MASS_PARAM_COUNT + k]`, so these indices are a
/// device-side contract, not an implementation detail.
pub const IDX_DRAG: usize = 0;
/// See [`IDX_DRAG`].
pub const IDX_ACTION_COST: usize = 1;
/// See [`IDX_DRAG`].
pub const IDX_RESET_RADIUS_LOW: usize = 2;
/// See [`IDX_DRAG`].
pub const IDX_RESET_RADIUS_HIGH: usize = 3;
/// See [`IDX_DRAG`].
pub const IDX_ARENA_BOUND: usize = 4;
/// See [`IDX_DRAG`].
pub const IDX_MAX_SPEED: usize = 5;
/// See [`IDX_DRAG`].
pub const IDX_DT: usize = 6;
/// See [`IDX_DRAG`].
pub const IDX_ACTION_LOW_X: usize = 7;
/// See [`IDX_DRAG`].
pub const IDX_ACTION_LOW_Y: usize = 8;
/// See [`IDX_DRAG`].
pub const IDX_ACTION_HIGH_X: usize = 9;
/// See [`IDX_DRAG`].
pub const IDX_ACTION_HIGH_Y: usize = 10;

/// Number of `f32` slots one lane occupies in the device parameter buffer.
pub const POINT_MASS_PARAM_COUNT: usize = 11;

/// PointMass's declared schema, in flat-vector order.
pub const POINT_MASS_PARAM_SCHEMA: ParamSchema = ParamSchema::new(FIELDS);

/// PointMass's level fields: the searchable parameters, then one field per initial-state component.
///
/// The parameter half is written as `FIELDS[..]` rather than re-declared, so the two schemas
/// cannot drift: there is one declaration of each field and the level schema borrows it.
const LEVEL_FIELDS: &[ParamField] = &[
    FIELDS[IDX_DRAG],
    FIELDS[IDX_RESET_RADIUS_LOW],
    FIELDS[IDX_RESET_RADIUS_HIGH],
    ParamField::new(
        "init_x",
        ParamKind::F64,
        0.0,
        (-DEFAULT_ARENA_BOUND, DEFAULT_ARENA_BOUND),
    )
    .with_default_range(-DEFAULT_RESET_RADIUS_HIGH, DEFAULT_RESET_RADIUS_HIGH)
    .with_doc("initial x position"),
    ParamField::new(
        "init_y",
        ParamKind::F64,
        0.0,
        (-DEFAULT_ARENA_BOUND, DEFAULT_ARENA_BOUND),
    )
    .with_default_range(-DEFAULT_RESET_RADIUS_HIGH, DEFAULT_RESET_RADIUS_HIGH)
    .with_doc("initial y position"),
    ParamField::new(
        "init_vx",
        ParamKind::F64,
        0.0,
        (-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED),
    )
    .with_default_range(-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED)
    .with_doc("initial x velocity"),
    ParamField::new(
        "init_vy",
        ParamKind::F64,
        0.0,
        (-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED),
    )
    .with_default_range(-DEFAULT_MAX_SPEED, DEFAULT_MAX_SPEED)
    .with_doc("initial y velocity"),
];

/// PointMass's declared level schema: what an environment designer proposes.
///
/// The schema is type-level, so its initial-state bounds are those of the default arena
/// (`±3`) and speed limit (`±5`); it cannot follow an `arena_bound` or `max_speed` chosen at
/// construction. `validate_reset_candidate` checks a candidate against the instance's own
/// bounds, so a search over a non-default instance must stay inside that instance's arena.
pub const POINT_MASS_LEVEL_SCHEMA: ParamSchema = ParamSchema::new(LEVEL_FIELDS);

impl Default for PointMassParams {
    fn default() -> Self {
        Self {
            drag: DEFAULT_DRAG,
            action_cost: DEFAULT_ACTION_COST,
            reset_radius_low: DEFAULT_RESET_RADIUS_LOW,
            reset_radius_high: DEFAULT_RESET_RADIUS_HIGH,
            arena_bound: DEFAULT_ARENA_BOUND,
            max_speed: DEFAULT_MAX_SPEED,
            dt: DEFAULT_DT,
            action_low_x: DEFAULT_ACTION_LOW[0] as f64,
            action_low_y: DEFAULT_ACTION_LOW[1] as f64,
            action_high_x: DEFAULT_ACTION_HIGH[0] as f64,
            action_high_y: DEFAULT_ACTION_HIGH[1] as f64,
        }
    }
}

impl EnvParams for PointMassParams {
    fn schema() -> ParamSchema {
        POINT_MASS_PARAM_SCHEMA
    }

    fn level_schema() -> ParamSchema {
        POINT_MASS_LEVEL_SCHEMA
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.drag,
            self.action_cost,
            self.reset_radius_low,
            self.reset_radius_high,
            self.arena_bound,
            self.max_speed,
            self.dt,
            self.action_low_x,
            self.action_low_y,
            self.action_high_x,
            self.action_high_y,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            drag: values[0],
            action_cost: values[1],
            reset_radius_low: values[2],
            reset_radius_high: values[3],
            arena_bound: values[4],
            max_speed: values[5],
            dt: values[6],
            action_low_x: values[7],
            action_low_y: values[8],
            action_high_x: values[9],
            action_high_y: values[10],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        if self.reset_radius_low >= self.reset_radius_high {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "PointMass reset_radius_low ({}) must be strictly below reset_radius_high ({})",
                self.reset_radius_low, self.reset_radius_high
            )));
        }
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
}

impl PointMassParams {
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
    use super::*;

    #[test]
    fn schema_is_well_formed() {
        POINT_MASS_PARAM_SCHEMA
            .validate_schema()
            .expect("PointMass schema is well formed");
    }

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

    #[test]
    fn every_corner_of_the_default_randomization_box_is_valid() {
        let schema = PointMassParams::schema();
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
            PointMassParams::from_values_checked(&corner)
                .expect("every corner of the default randomization box must be valid");
        }
    }

    /// The resident kernel indexes the device buffer by these constants, so a reordering of the
    /// schema that left them alone would silently feed the kernel the wrong field.
    #[test]
    fn the_index_table_matches_the_schema_declaration_order() {
        let expected = [
            (IDX_DRAG, "drag"),
            (IDX_ACTION_COST, "action_cost"),
            (IDX_RESET_RADIUS_LOW, "reset_radius_low"),
            (IDX_RESET_RADIUS_HIGH, "reset_radius_high"),
            (IDX_ARENA_BOUND, "arena_bound"),
            (IDX_MAX_SPEED, "max_speed"),
            (IDX_DT, "dt"),
            (IDX_ACTION_LOW_X, "action_low_x"),
            (IDX_ACTION_LOW_Y, "action_low_y"),
            (IDX_ACTION_HIGH_X, "action_high_x"),
            (IDX_ACTION_HIGH_Y, "action_high_y"),
        ];
        assert_eq!(
            POINT_MASS_PARAM_SCHEMA.fields().len(),
            POINT_MASS_PARAM_COUNT
        );
        for (index, name) in expected {
            assert_eq!(POINT_MASS_PARAM_SCHEMA.fields()[index].name, name);
            assert_eq!(POINT_MASS_PARAM_SCHEMA.index_of(name), Some(index));
        }
    }

    /// The exact `f32` values the resident kernel used to bake as literals. If a default moves,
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
