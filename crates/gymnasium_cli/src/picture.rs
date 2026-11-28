//! Terminal picture options shared by `view` and `watch`: the `--pixels` and `--color` values
//! become the TUI's [`PixelMode`] and [`ColorMode`], and `--render rgb` rasterizes vector scenes
//! into RGB frames that the TUI image widget draws.

#[cfg(any(feature = "dataset", feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
use gymnasium::{GymnasiumResult, RenderFrame, Scene};
use gymnasium_tui::{ColorMode, PixelMode};

use crate::args::{ViewColor, ViewPixels};

/// Height of a rasterized scene in pixels, the classic-control `rgb_array` frame height.
#[cfg(any(feature = "dataset", feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
pub(crate) const SCENE_RASTER_HEIGHT: usize = 400;

#[must_use]
pub(crate) const fn pixel_mode(value: Option<ViewPixels>) -> PixelMode {
    let Some(value) = value else {
        return PixelMode::Auto;
    };
    match value {
        ViewPixels::Auto => PixelMode::Auto,
        ViewPixels::HalfBlock => PixelMode::HalfBlock,
        ViewPixels::Braille => PixelMode::Braille,
        ViewPixels::Ascii => PixelMode::Ascii,
        ViewPixels::Octant => PixelMode::Octant,
    }
}

/// Automatic colour is detected only for interactive runs, so headless output stays
/// deterministic.
#[must_use]
pub(crate) fn color_mode(value: Option<ViewColor>, interactive: bool) -> ColorMode {
    match value.unwrap_or_default() {
        ViewColor::Auto if interactive => ColorMode::detect(),
        ViewColor::Auto | ViewColor::Truecolor => ColorMode::TrueColor,
        ViewColor::Indexed => ColorMode::Indexed,
        ViewColor::Ansi16 => ColorMode::Ansi16,
        ViewColor::Mono => ColorMode::Monochrome,
    }
}

/// Rasterizes a scene [`SCENE_RASTER_HEIGHT`] pixels high on black, keeping its aspect ratio (a
/// non-finite or non-positive ratio is square).
///
/// Used by `watch --render rgb` and resident `view --render rgb`; host environments rasterize
/// their own frames.
#[cfg(any(feature = "dataset", feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
pub(crate) fn rasterize_scene(scene: &Scene) -> GymnasiumResult<RenderFrame> {
    let aspect = if scene.aspect_ratio.is_finite() && scene.aspect_ratio > 0.0 {
        f64::from(scene.aspect_ratio)
    } else {
        1.0
    };
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "positive finite aspect is rounded and clamped to at least 1; an oversized cast saturates and the rasterizer rejects overflowing dimensions"
    )]
    let width = (aspect * SCENE_RASTER_HEIGHT as f64).round().max(1.0) as usize;
    scene.rasterize(width, SCENE_RASTER_HEIGHT, [0, 0, 0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picture_options_map_cli_modes_for_headless_and_interactive() {
        assert_eq!(pixel_mode(None), PixelMode::Auto);
        assert_eq!(pixel_mode(Some(ViewPixels::Auto)), PixelMode::Auto);
        assert_eq!(
            pixel_mode(Some(ViewPixels::HalfBlock)),
            PixelMode::HalfBlock
        );
        assert_eq!(pixel_mode(Some(ViewPixels::Braille)), PixelMode::Braille);
        assert_eq!(pixel_mode(Some(ViewPixels::Ascii)), PixelMode::Ascii);
        assert_eq!(pixel_mode(Some(ViewPixels::Octant)), PixelMode::Octant);
        assert_eq!(color_mode(None, false), ColorMode::TrueColor);
        assert_eq!(
            color_mode(Some(ViewColor::Auto), false),
            ColorMode::TrueColor
        );
        assert_eq!(color_mode(Some(ViewColor::Auto), true), ColorMode::detect());
        assert_eq!(
            color_mode(Some(ViewColor::Truecolor), false),
            ColorMode::TrueColor
        );
        assert_eq!(
            color_mode(Some(ViewColor::Indexed), false),
            ColorMode::Indexed
        );
        assert_eq!(
            color_mode(Some(ViewColor::Ansi16), false),
            ColorMode::Ansi16
        );
        assert_eq!(
            color_mode(Some(ViewColor::Mono), false),
            ColorMode::Monochrome
        );
    }

    #[test]
    #[cfg(any(feature = "dataset", feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
    fn scenes_rasterize_at_the_frame_height_with_their_aspect_ratio() {
        let frame = |aspect_ratio| {
            let RenderFrame::RgbArray { width, height, .. } = rasterize_scene(&Scene {
                primitives: Vec::new(),
                aspect_ratio,
            })
            .expect("valid scene must rasterize") else {
                panic!("rasterized scenes are RGB frames");
            };
            (width, height)
        };
        assert_eq!(frame(1.5), (600, SCENE_RASTER_HEIGHT));
        assert_eq!(frame(f32::NAN), (400, SCENE_RASTER_HEIGHT));
        assert_eq!(frame(-2.0), (400, SCENE_RASTER_HEIGHT));
        assert!(
            rasterize_scene(&Scene {
                primitives: Vec::new(),
                aspect_ratio: f32::MAX,
            })
            .is_err()
        );
    }
}
