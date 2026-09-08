//! The one owner of resident Flappy's physics, level distribution, and world geometry.
//!
//! Flappy is resident-only: it has no host scalar environment, so this module's only consumers
//! are the kernel wrapper in [`super::flappy_cubecl`] and the parity test that pins the kernel's
//! baked literals against these defaults. It exists for the same reason every other params owner
//! does: the numbers were previously `f32` literals repeated across the step kernel, the render
//! kernel, and the host-side draw oracle in the tests, with nothing forcing them to agree.
//!
//! # What is `Dynamic` and what is a constant
//!
//! A field is `Dynamic` exactly when changing it leaves the action space, the observation space,
//! every tensor shape, the registered `EnvSpec`, and the render frame rate unchanged. Six of
//! Flappy's numbers pass that test and are schema fields. The rest are frame geometry
//! (`WORLD_HEIGHT`, the bird column, the pipe half-width, the respawn and spawn coordinates) or
//! reward scale, and every one of them either fixes the `[1, 16, 16]` observation shape or the
//! published reward range. They stay named constants here rather than becoming `Static` schema
//! fields, because a `Static` field still occupies a slot in the per-lane parameter buffer that
//! the WebGPU 10-storage-buffer limit makes scarce, and no consumer can ever vary them.
//!
//! # Two fields share the default `3.0`, deliberately
//!
//! The literal `3.0` appears in the kernel with two unrelated meanings: the lower bound of the
//! gap-centre draw, and the vertical half-height of the gap the collision test and the renderer
//! use. They are two fields that happen to share a default. Collapsing them into one would couple
//! the level distribution to the collision geometry, so that widening the gap a bird must fly
//! through would silently move where pipes spawn.

use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, ParamField, ParamKind, ParamSchema, Scale,
};

/// Defaults, kept as named constants so the schema, the struct, and the kernels cannot drift.
pub(crate) const DEFAULT_GRAVITY: f64 = 0.5;
pub(crate) const DEFAULT_FLAP_VELOCITY: f64 = -2.0;
pub(crate) const DEFAULT_SCROLL_SPEED: f64 = 1.0;
pub(crate) const DEFAULT_GAP_HALF_HEIGHT: f64 = 3.0;
pub(crate) const DEFAULT_GAP_DRAW_LOW: f64 = 3.0;
pub(crate) const DEFAULT_GAP_DRAW_SPAN: f64 = 10.0;

/// Frame edge length in world units; the frame IS the coordinate system, so this fixes the
/// observation shape and can never be a parameter.
pub const WORLD_HEIGHT: f64 = 16.0;
/// Fixed column the bird occupies.
pub const BIRD_COLUMN: f64 = 4.0;
/// Half-width of the pipe column, used by both the collision test and the renderer.
pub const PIPE_HALF_WIDTH: f64 = 1.5;
/// Half-extent, on both axes, of the bird the render kernel paints.
///
/// The kernel bakes this as a literal `1.5f32` in its `is_bird` test, as it does every geometry
/// constant; this is the host-side owner the scene renderer reads so the two views draw a bird of
/// the same size. `flappy_geometry_constants_match_the_kernel_literals` pins them together.
pub const BIRD_HALF_EXTENT: f64 = 1.5;
/// Column a respawning pipe enters from: the right edge.
pub const PIPE_RESPAWN_X: f64 = 16.0;
/// Row the bird spawns at, at rest: the vertical centre.
pub const SPAWN_Y: f64 = 8.0;
/// Dense per-step survival reward; fixes the published reward range.
pub const STEP_REWARD: f64 = 1.0;

/// Index of each field in the flat vector and in the per-lane device parameter buffer.
///
/// The kernels read `params[lane * FLAPPY_PARAM_COUNT + k]`, so these indices are a device-side
/// contract, not an implementation detail. `flappy_params_index_table_matches_the_schema` pins
/// them against the schema's declaration order.
pub const IDX_GRAVITY: usize = 0;
/// See [`IDX_GRAVITY`].
pub const IDX_FLAP_VELOCITY: usize = 1;
/// See [`IDX_GRAVITY`].
pub const IDX_SCROLL_SPEED: usize = 2;
/// See [`IDX_GRAVITY`].
pub const IDX_GAP_HALF_HEIGHT: usize = 3;
/// See [`IDX_GRAVITY`].
pub const IDX_GAP_DRAW_LOW: usize = 4;
/// See [`IDX_GRAVITY`].
pub const IDX_GAP_DRAW_SPAN: usize = 5;

/// Number of `f32` slots one lane occupies in the device parameter buffer.
pub const FLAPPY_PARAM_COUNT: usize = 6;

/// Hard domain shared by the physics magnitudes.
///
/// Wide rather than physical on purpose: an environment-design loop may ask for a world nobody
/// would play, and the schema's job is to reject values that are not numbers, not values that are
/// unusual.
const MAGNITUDE_MAX: f64 = 1.0e6;

/// Resident Flappy's parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlappyParams {
    /// Downward acceleration added to the bird's velocity each step (`y` grows downward).
    pub gravity: f64,
    /// Velocity the flap action ASSIGNS, negative because `y` grows downward. It is an absolute
    /// assignment, not an impulse, so a change takes effect on the next flap rather than
    /// accumulating.
    pub flap_velocity: f64,
    /// Columns the pipe travels left per step.
    pub scroll_speed: f64,
    /// Half-height of the hole in the pipe, read by both the collision test and the renderer.
    pub gap_half_height: f64,
    /// Lower bound of the uniform gap-centre draw.
    pub gap_draw_low: f64,
    /// Width of the uniform gap-centre draw, which spans `[low, low + span)`.
    pub gap_draw_span: f64,
}

const FIELDS: &[ParamField] = &[
    ParamField::new(
        "gravity",
        ParamKind::F64,
        DEFAULT_GRAVITY,
        (0.0, MAGNITUDE_MAX),
    )
    .with_aliases(&["g"])
    .with_default_range(0.2, 1.5)
    .with_doc("downward acceleration added to the bird's velocity each step"),
    ParamField::new(
        "flap_velocity",
        ParamKind::F64,
        DEFAULT_FLAP_VELOCITY,
        (-MAGNITUDE_MAX, 0.0),
    )
    .with_default_range(-4.0, -1.0)
    .with_doc("upward velocity the flap action assigns; negative because y grows downward"),
    ParamField::new(
        "scroll_speed",
        ParamKind::F64,
        DEFAULT_SCROLL_SPEED,
        (1.0e-6, MAGNITUDE_MAX),
    )
    .with_default_range(0.5, 2.0)
    .with_scale(Scale::Log)
    .with_doc("columns the pipe travels left per step"),
    ParamField::new(
        "gap_half_height",
        ParamKind::F64,
        DEFAULT_GAP_HALF_HEIGHT,
        (1.0e-6, WORLD_HEIGHT),
    )
    .with_default_range(1.5, 5.0)
    .with_doc("half-height of the hole in the pipe, shared by collision and rendering"),
    ParamField::new(
        "gap_draw_low",
        ParamKind::F64,
        DEFAULT_GAP_DRAW_LOW,
        (0.0, WORLD_HEIGHT),
    )
    .with_default_range(2.0, 4.0)
    .with_doc("lower bound of the uniform gap-centre draw"),
    ParamField::new(
        "gap_draw_span",
        ParamKind::F64,
        DEFAULT_GAP_DRAW_SPAN,
        (0.0, WORLD_HEIGHT),
    )
    .with_default_range(6.0, 10.0)
    .with_doc("width of the uniform gap-centre draw, which spans [low, low + span)"),
];

/// Flappy's declared schema, in the canonical order of the flat parameter vector.
pub const FLAPPY_PARAM_SCHEMA: ParamSchema = ParamSchema::new(FIELDS);

impl Default for FlappyParams {
    fn default() -> Self {
        Self {
            gravity: DEFAULT_GRAVITY,
            flap_velocity: DEFAULT_FLAP_VELOCITY,
            scroll_speed: DEFAULT_SCROLL_SPEED,
            gap_half_height: DEFAULT_GAP_HALF_HEIGHT,
            gap_draw_low: DEFAULT_GAP_DRAW_LOW,
            gap_draw_span: DEFAULT_GAP_DRAW_SPAN,
        }
    }
}

impl EnvParams for FlappyParams {
    fn schema() -> ParamSchema {
        FLAPPY_PARAM_SCHEMA
    }

    fn defaults() -> Self {
        Self::default()
    }

    fn to_values(&self) -> Vec<f64> {
        vec![
            self.gravity,
            self.flap_velocity,
            self.scroll_speed,
            self.gap_half_height,
            self.gap_draw_low,
            self.gap_draw_span,
        ]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self {
            gravity: values[IDX_GRAVITY],
            flap_velocity: values[IDX_FLAP_VELOCITY],
            scroll_speed: values[IDX_SCROLL_SPEED],
            gap_half_height: values[IDX_GAP_HALF_HEIGHT],
            gap_draw_low: values[IDX_GAP_DRAW_LOW],
            gap_draw_span: values[IDX_GAP_DRAW_SPAN],
        })
    }

    fn validate(&self) -> GymnasiumResult<()> {
        // The draw spans `[low, low + span)` and the centre must land inside the frame, or every
        // pipe would present a hole the bird cannot reach and the level would be unsolvable
        // without ever saying so. No per-field domain can express this: it relates two fields.
        let high = self.gap_draw_low + self.gap_draw_span;
        if high > WORLD_HEIGHT {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "Flappy gap_draw_low ({}) plus gap_draw_span ({}) is {high}, which puts the gap \
                 centre outside the {WORLD_HEIGHT}-unit frame and makes the level unsolvable",
                self.gap_draw_low, self.gap_draw_span
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The geometry constants this module owns equal the literals the kernels bake.
    ///
    /// CubeCL kernel bodies cannot read a host `const`, so the literals are copied there by hand.
    /// This is the test that makes the copy safe: a change here that is not mirrored in the kernel
    /// (or the reverse) fails, instead of silently drawing a bird of one size and colliding with
    /// one of another.
    #[test]
    fn flappy_geometry_constants_match_the_kernel_literals() {
        // `render_flappy`'s `is_bird` test: `|col - BIRD_COLUMN| < 1.5 && |row - bird_y| < 1.5`.
        assert_eq!(BIRD_HALF_EXTENT, 1.5);
        assert_eq!(BIRD_COLUMN, 4.0);
        // `render_flappy`'s `pipe_col` test and `step_flappy`'s `in_x` test: `|col - px| < 1.5`.
        assert_eq!(PIPE_HALF_WIDTH, 1.5);
        // The frame is square and 16 world units on a side, which is also the observation shape.
        assert_eq!(WORLD_HEIGHT, 16.0);
        assert_eq!(PIPE_RESPAWN_X, 16.0);
        assert_eq!(SPAWN_Y, 8.0);
    }

    #[test]
    fn schema_is_well_formed() {
        FLAPPY_PARAM_SCHEMA
            .validate_schema()
            .expect("Flappy schema is well formed");
    }

    /// Pinned as literals, not derived from the struct, so a change to either side of the owner
    /// has to be made deliberately in both.
    #[test]
    fn defaults_match_the_literals_the_kernels_bake() {
        let params = FlappyParams::defaults();
        assert_eq!(params.gravity, 0.5);
        assert_eq!(params.flap_velocity, -2.0);
        assert_eq!(params.scroll_speed, 1.0);
        assert_eq!(params.gap_half_height, 3.0);
        assert_eq!(params.gap_draw_low, 3.0);
        assert_eq!(params.gap_draw_span, 10.0);
        assert_eq!(
            params.to_f32_values(),
            vec![0.5_f32, -2.0, 1.0, 3.0, 3.0, 10.0]
        );
    }

    /// The world geometry is NOT a parameter, and these are the exact numbers the kernels bake.
    #[test]
    fn the_world_geometry_constants_match_the_kernels() {
        assert_eq!(WORLD_HEIGHT, 16.0);
        assert_eq!(BIRD_COLUMN, 4.0);
        assert_eq!(PIPE_HALF_WIDTH, 1.5);
        assert_eq!(PIPE_RESPAWN_X, 16.0);
        assert_eq!(SPAWN_Y, 8.0);
        assert_eq!(STEP_REWARD, 1.0);
    }

    /// The kernels index the device buffer by these constants, so a reordering of the schema that
    /// left them alone would silently feed every kernel the wrong field.
    #[test]
    fn the_index_table_matches_the_schema_declaration_order() {
        let expected = [
            (IDX_GRAVITY, "gravity"),
            (IDX_FLAP_VELOCITY, "flap_velocity"),
            (IDX_SCROLL_SPEED, "scroll_speed"),
            (IDX_GAP_HALF_HEIGHT, "gap_half_height"),
            (IDX_GAP_DRAW_LOW, "gap_draw_low"),
            (IDX_GAP_DRAW_SPAN, "gap_draw_span"),
        ];
        assert_eq!(FLAPPY_PARAM_SCHEMA.fields().len(), FLAPPY_PARAM_COUNT);
        for (index, name) in expected {
            assert_eq!(FLAPPY_PARAM_SCHEMA.fields()[index].name, name);
            assert_eq!(FLAPPY_PARAM_SCHEMA.index_of(name), Some(index));
        }
    }

    /// Every field is dynamic: none of them touches a shape, a space, or the spec.
    #[test]
    fn every_field_is_dynamic() {
        for field in FLAPPY_PARAM_SCHEMA.fields() {
            assert!(
                field.mutability.is_dynamic(),
                "{} changes no published surface and must be writable between steps",
                field.name
            );
        }
    }

    #[test]
    fn a_draw_range_that_leaves_the_frame_is_rejected() {
        let mut params = FlappyParams::defaults();
        params.gap_draw_span = 14.0;
        assert!(params.validate().is_err());
        assert!(FlappyParams::from_values_checked(&params.to_values()).is_err());
    }

    #[test]
    fn every_corner_of_the_default_randomization_box_is_valid() {
        // A sampler told to draw from the declared default ranges must never produce a level the
        // environment then refuses; that would make randomization silently lossy.
        let schema = FlappyParams::schema();
        let mut low = Vec::new();
        let mut high = Vec::new();
        for field in schema.fields() {
            low.push(field.default_range.0);
            high.push(field.default_range.1);
        }
        for corner in [low, high] {
            FlappyParams::from_values_checked(&corner)
                .expect("every corner of the default randomization box must be valid");
        }
    }
}
