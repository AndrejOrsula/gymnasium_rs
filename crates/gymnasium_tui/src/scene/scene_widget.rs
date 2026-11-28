use super::primitives::{self, SceneShape};
use super::raster::RasterTransform;
use crate::{ImageView, ImageWidget, PixelMode, rendering};
use gymnasium::Scene;
use ratatui_core::buffer::Buffer;
use ratatui_core::layout::Rect;
use ratatui_core::style::Style;
use ratatui_core::symbols::Marker;
use ratatui_core::widgets::Widget;
use ratatui_widgets::canvas::Canvas;
use std::env;

/// Pseudo-pixel marker used to rasterize a scene.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SceneMarker {
    /// Widely supported 2×4 Braille pseudo-pixels.
    #[default]
    Braille,
    /// One horizontal pixel and two vertical pixels per terminal cell.
    HalfBlock,
    /// Dense 2×4 Unicode 16 pseudo-pixels.
    Octant,
}

impl SceneMarker {
    pub(super) const fn pseudo_pixels_per_cell(self) -> (usize, usize) {
        match self {
            Self::Braille | Self::Octant => (2, 4),
            Self::HalfBlock => (1, 2),
        }
    }
}

impl From<SceneMarker> for Marker {
    fn from(value: SceneMarker) -> Self {
        match value {
            SceneMarker::Braille => Self::Braille,
            SceneMarker::HalfBlock => Self::HalfBlock,
            SceneMarker::Octant => Self::Octant,
        }
    }
}

/// Color representation used by [`SceneWidget`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum ColorMode {
    /// Emit 24-bit terminal colors.
    #[default]
    TrueColor,
    /// Quantize colors to the fixed xterm palette entries 16–255.
    Indexed,
    /// Quantize colors to the sixteen basic ANSI colors.
    Ansi16,
    /// Emit no explicit foreground or background colors.
    Monochrome,
}

impl ColorMode {
    /// Detects color support from terminal environment values.
    ///
    /// A non-empty `NO_COLOR` takes precedence, following <https://no-color.org>;
    /// `TERM=dumb` is also monochrome. `COLORTERM=truecolor` or `24bit` selects
    /// truecolor; a `TERM` ending in `-direct` also selects truecolor, and a
    /// `TERM` containing `256color` selects the indexed palette. Other set
    /// terminals use ANSI 16; an absent or empty `TERM` uses monochrome.
    #[must_use]
    pub fn from_env_values(
        colorterm: Option<&str>,
        term: Option<&str>,
        no_color: Option<&str>,
    ) -> Self {
        if no_color.is_some_and(|value| !value.is_empty()) {
            return Self::Monochrome;
        }
        if term.is_some_and(|value| value.eq_ignore_ascii_case("dumb")) {
            return Self::Monochrome;
        }
        if colorterm.is_some_and(|value| {
            value.eq_ignore_ascii_case("truecolor") || value.eq_ignore_ascii_case("24bit")
        }) || term.is_some_and(|value| value.to_ascii_lowercase().ends_with("-direct"))
        {
            return Self::TrueColor;
        }
        if term.is_some_and(|value| value.to_ascii_lowercase().contains("256color")) {
            return Self::Indexed;
        }
        if term.is_some_and(|value| !value.is_empty()) {
            Self::Ansi16
        } else {
            Self::Monochrome
        }
    }

    /// Detects terminal color support from `COLORTERM`, `TERM`, and `NO_COLOR`.
    #[must_use]
    pub fn detect() -> Self {
        let var = |name| env::var_os(name).map(|value| value.to_string_lossy().into_owned());
        Self::from_env_values(
            var("COLORTERM").as_deref(),
            var("TERM").as_deref(),
            var("NO_COLOR").as_deref(),
        )
    }
}

/// Rendering options for a [`SceneWidget`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SceneOptions {
    /// Pseudo-pixel marker.
    pub marker: SceneMarker,
    /// Color representation.
    pub color_mode: ColorMode,
    /// RGB background used both for letterboxing and straight-alpha compositing.
    pub background: [u8; 3],
}

impl SceneOptions {
    /// Selects the pseudo-pixel marker.
    #[must_use]
    pub const fn marker(mut self, marker: SceneMarker) -> Self {
        self.marker = marker;
        self
    }

    /// Selects the terminal color representation.
    #[must_use]
    pub const fn color_mode(mut self, color_mode: ColorMode) -> Self {
        self.color_mode = color_mode;
        self
    }

    /// Selects the RGB compositing and letterbox background.
    #[must_use]
    pub const fn background(mut self, background: [u8; 3]) -> Self {
        self.background = background;
        self
    }
}

impl Default for SceneOptions {
    fn default() -> Self {
        Self {
            marker: SceneMarker::Braille,
            color_mode: ColorMode::TrueColor,
            background: [0, 0, 0],
        }
    }
}

/// A borrowed normalized vector scene rendered into a Ratatui buffer.
///
/// Scene space is normalized to `[-1, 1]`, with the origin at the center and +y upward. The
/// renderer letterboxes the full requested area, even when the buffer clips it. Invalid aspect
/// ratios use 1.0.
/// It skips non-finite coordinates or dimensions, transparent primitives, non-positive
/// dimensions, and polygons with fewer than three points.
#[derive(Clone, Copy, Debug)]
pub struct SceneWidget<'scene> {
    scene: &'scene Scene,
    options: SceneOptions,
    pixel_mode: PixelMode,
}

impl<'scene> SceneWidget<'scene> {
    /// Creates a widget with conservative Braille and truecolor defaults.
    #[must_use]
    pub const fn new(scene: &'scene Scene) -> Self {
        Self {
            scene,
            options: SceneOptions {
                marker: SceneMarker::Braille,
                color_mode: ColorMode::TrueColor,
                background: [0, 0, 0],
            },
            pixel_mode: PixelMode::Auto,
        }
    }

    /// Replaces all rendering options.
    #[must_use]
    pub const fn options(mut self, options: SceneOptions) -> Self {
        self.options = options;
        self
    }

    /// Selects the pseudo-pixel marker.
    #[must_use]
    pub const fn marker(mut self, marker: SceneMarker) -> Self {
        self.options.marker = marker;
        self
    }

    /// Selects the terminal color representation.
    #[must_use]
    pub const fn color_mode(mut self, color_mode: ColorMode) -> Self {
        self.options.color_mode = color_mode;
        self
    }

    /// Selects the RGB compositing and letterbox background.
    #[must_use]
    pub const fn background(mut self, background: [u8; 3]) -> Self {
        self.options.background = background;
        self
    }

    /// Selects how the scene becomes terminal pixels, as [`ImageWidget`] does for images.
    ///
    /// `HalfBlock` and `Braille` choose the marker; `Ascii` and `Octant` rasterize the scene
    /// with [`Scene::rasterize`] (two raster rows per cell for `Ascii`, 2×4 pixels per cell for
    /// `Octant`, so the aspect ratio stays square) and draw it with [`ImageWidget`]; `Auto`,
    /// the default, keeps the configured [`SceneMarker`].
    #[must_use]
    pub const fn pixel_mode(mut self, mode: PixelMode) -> Self {
        self.pixel_mode = mode;
        self
    }

    fn render_raster(&self, area: Rect, buf: &mut Buffer, mode: PixelMode) {
        // The raster covers the whole requested area so a partial overlap keeps the full
        // letterbox; nothing is rasterized when no cell is visible.
        let visible = area.intersection(*buf.area());
        if visible.is_empty() {
            return;
        }
        let (columns, rows) = if mode == PixelMode::Octant {
            (2, 4)
        } else {
            (1, 2)
        };
        let raster = self.scene.rasterize(
            usize::from(area.width).saturating_mul(columns),
            usize::from(area.height).saturating_mul(rows),
            self.options.background,
        );
        if let Some(image) = raster
            .as_ref()
            .ok()
            .and_then(|frame| ImageView::try_from_render_frame(frame).ok())
        {
            ImageWidget::new(image)
                .pixel_mode(mode)
                .color_mode(self.options.color_mode)
                .preserve_aspect(false)
                .render(area, buf);
        } else {
            // An unallocatable raster leaves a blank area rather than stale cells.
            rendering::clear_area(visible, buf);
        }
    }
}

impl Widget for &SceneWidget<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.is_empty() {
            return;
        }
        let mut options = self.options;
        match self.pixel_mode {
            PixelMode::HalfBlock => options.marker = SceneMarker::HalfBlock,
            PixelMode::Braille => options.marker = SceneMarker::Braille,
            PixelMode::Ascii | PixelMode::Octant => {
                return self.render_raster(area, buf, self.pixel_mode);
            }
            PixelMode::Auto => {}
        }
        let visible = area.intersection(*buf.area());
        if visible.is_empty() {
            return;
        }

        let background = super::terminal_color(options.background, options.color_mode);
        rendering::clear_area(visible, buf);
        buf.set_style(visible, Style::new().bg(background));
        let draw_area = primitives::letterboxed_area(area, self.scene.aspect_ratio);
        let visible_draw_area = draw_area.intersection(*buf.area());
        if visible_draw_area.is_empty() {
            return;
        }
        let raster = RasterTransform::new(draw_area, visible_draw_area, options.marker);

        let scene = self.scene;
        Canvas::default()
            .x_bounds([-1.0, 1.0])
            .y_bounds([-1.0, 1.0])
            .marker(options.marker.into())
            .background_color(background)
            .paint(move |context| {
                for primitive in &scene.primitives {
                    let shape = SceneShape {
                        primitive,
                        options: &options,
                        raster,
                    };
                    if shape.is_drawable() {
                        context.draw(&shape);
                        // A layer keeps each primitive's colour. Without colour, one
                        // shared layer lets later shapes add coverage to a cell
                        // instead of replacing its earlier dots or half blocks.
                        if options.color_mode != ColorMode::Monochrome {
                            context.layer();
                        }
                    }
                }
            })
            .render(visible_draw_area, buf);
    }
}
