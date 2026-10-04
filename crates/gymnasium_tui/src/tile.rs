//! Bordered environment tiles for text, vector-scene, and RGB-frame content.

use core::fmt;

use gymnasium::{RenderFrame, Scene};
use ratatui_core::{
    buffer::Buffer,
    layout::Rect,
    style::{Color, Modifier, Style},
    widgets::Widget,
};
use ratatui_widgets::{block::Block, borders::Borders, paragraph::Paragraph};

#[cfg(feature = "graphics")]
use crate::GraphicsFrameState;
use crate::{
    ColorMode, FrameWidget, ImageView, ImageWidget, PixelMode, SceneMarker, SceneOptions,
    SceneWidget, rendering::clear_area,
};

/// Borrowed content rendered inside an [`EnvTile`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum TileContent<'a> {
    /// Plain terminal text.
    Text(&'a str),
    /// A normalized vector scene.
    Scene(&'a Scene),
    /// A packed RGB render frame.
    Frame(&'a RenderFrame),
    /// A validated packed RGB8 or Gray8 image.
    Image(ImageView<'a>),
    /// An image protocol state drawn over the portable image fallback.
    #[cfg(feature = "graphics")]
    GraphicsImage {
        image: ImageView<'a>,
        state: &'a GraphicsFrameState,
    },
}

impl TileContent<'_> {
    pub(crate) fn scene_aspect_ratio(self) -> Option<f32> {
        match self {
            Self::Text(_) => None,
            Self::Scene(scene) => Some(scene.aspect_ratio),
            Self::Frame(frame) => FrameWidget::try_new(frame)
                .ok()
                .map(|widget| widget.aspect_ratio()),
            Self::Image(image) => Some(image.dimensions().0 as f32 / image.dimensions().1 as f32),
            #[cfg(feature = "graphics")]
            Self::GraphicsImage { image, .. } => {
                Some(image.dimensions().0 as f32 / image.dimensions().1 as f32)
            }
        }
    }
}

/// Structured per-environment values shown in a tile's one-line footer.
///
/// `terminated` and `truncated` remain separate so a consumer never has to
/// reconstruct episode outcome from a combined "done" flag.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TileStatus {
    /// Reward produced by the latest environment step.
    pub reward: f64,
    /// Number of environment steps completed in the current episode.
    pub step: u64,
    /// Accumulated return for the current episode.
    pub episode_return: f64,
    /// Whether the environment reached its terminal condition.
    pub terminated: bool,
    /// Whether the episode ended because of an external truncation limit.
    pub truncated: bool,
}

impl TileStatus {
    /// Creates a complete structured status value.
    #[must_use]
    pub const fn new(
        reward: f64,
        step: u64,
        episode_return: f64,
        terminated: bool,
        truncated: bool,
    ) -> Self {
        Self {
            reward,
            step,
            episode_return,
            terminated,
            truncated,
        }
    }
}

impl fmt::Display for TileStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "r={:.3} step={} return={:.3} term={} trunc={}",
            self.reward, self.step, self.episode_return, self.terminated, self.truncated
        )
    }
}

/// A bordered environment view with optional focus and status presentation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvTile<'a> {
    title: &'a str,
    content: TileContent<'a>,
    focused: bool,
    status: Option<TileStatus>,
    pixel_mode: PixelMode,
    color_mode: ColorMode,
}

impl<'a> EnvTile<'a> {
    /// Creates a tile around borrowed text, scene, or frame content.
    #[must_use]
    pub const fn new(title: &'a str, content: TileContent<'a>) -> Self {
        Self {
            title,
            content,
            focused: false,
            status: None,
            pixel_mode: PixelMode::Auto,
            color_mode: ColorMode::TrueColor,
        }
    }

    /// Creates a text tile.
    #[must_use]
    pub const fn text(title: &'a str, text: &'a str) -> Self {
        Self::new(title, TileContent::Text(text))
    }

    /// Creates a vector-scene tile.
    #[must_use]
    pub const fn scene(title: &'a str, scene: &'a Scene) -> Self {
        Self::new(title, TileContent::Scene(scene))
    }

    /// Creates a packed RGB frame tile.
    #[must_use]
    pub const fn frame(title: &'a str, frame: &'a RenderFrame) -> Self {
        Self::new(title, TileContent::Frame(frame))
    }

    /// Creates an image tile from a validated RGB8 or Gray8 view.
    #[must_use]
    pub const fn image(title: &'a str, image: ImageView<'a>) -> Self {
        Self::new(title, TileContent::Image(image))
    }

    /// Selects how this tile turns pictures into terminal cells.
    ///
    /// Images and frames use the [`ImageWidget`] mode directly. Scenes map
    /// `HalfBlock` and `Braille` to the matching [`crate::SceneMarker`],
    /// rasterize to an image for `Ascii`, and keep their Braille default for
    /// `Auto`.
    #[must_use]
    pub const fn pixel_mode(mut self, mode: PixelMode) -> Self {
        self.pixel_mode = mode;
        self
    }

    /// Selects the terminal color representation for scene, frame and image
    /// content.
    #[must_use]
    pub const fn color_mode(mut self, mode: ColorMode) -> Self {
        self.color_mode = mode;
        self
    }

    /// Creates an image tile with optional terminal-protocol output and a
    /// portable image fallback for errors or inactive workers.
    #[cfg(feature = "graphics")]
    #[must_use]
    pub const fn graphics_image(
        title: &'a str,
        image: ImageView<'a>,
        state: &'a GraphicsFrameState,
    ) -> Self {
        Self::new(title, TileContent::GraphicsImage { image, state })
    }

    /// Sets the tile's intrinsic focus state.
    #[must_use]
    pub const fn focused(mut self, focused: bool) -> Self {
        self.focused = focused;
        self
    }

    /// Attaches a structured one-line status footer.
    #[must_use]
    pub const fn status(mut self, status: TileStatus) -> Self {
        self.status = Some(status);
        self
    }

    /// Replaces the optional status footer.
    #[must_use]
    pub const fn maybe_status(mut self, status: Option<TileStatus>) -> Self {
        self.status = status;
        self
    }

    /// Returns the tile title.
    #[must_use]
    pub const fn title(&self) -> &str {
        self.title
    }

    /// Returns the borrowed tile content.
    #[must_use]
    pub const fn content(&self) -> TileContent<'a> {
        self.content
    }

    /// Reports the tile's intrinsic focus state.
    #[must_use]
    pub const fn is_focused(&self) -> bool {
        self.focused
    }

    /// Returns the structured status footer, when present.
    #[must_use]
    pub const fn tile_status(&self) -> Option<TileStatus> {
        self.status
    }

    pub(crate) fn render_with_focus(&self, area: Rect, buf: &mut Buffer, focused: bool) {
        self.render_with_image_options(area, buf, focused, None, None);
    }

    pub(crate) fn render_with_image_options(
        &self,
        area: Rect,
        buf: &mut Buffer,
        focused: bool,
        pixel_mode: Option<PixelMode>,
        color_mode: Option<ColorMode>,
    ) {
        let area = area.intersection(*buf.area());
        if area.is_empty() {
            return;
        }

        clear_area(area, buf);

        let focus_style = if focused {
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        let block = Block::default()
            .title(self.title)
            .title_style(focus_style)
            .borders(Borders::ALL)
            .border_style(focus_style);
        let (content_area, status_area) = split_inner(block.inner(area), self.status.is_some());
        let pixel_mode = pixel_mode.unwrap_or(self.pixel_mode);
        let colors = color_mode.unwrap_or(self.color_mode);
        (&block).render(area, buf);

        match self.content {
            TileContent::Text(text) => Paragraph::new(text).render(content_area, buf),
            TileContent::Scene(scene) => render_scene(scene, content_area, buf, pixel_mode, colors),
            // Frames keep FrameWidget's stretch-to-fit sampling; the grid
            // already sizes tiles by aspect ratio.
            TileContent::Frame(frame) => {
                if let Ok(image) = ImageView::try_from_render_frame(frame) {
                    ImageWidget::new(image)
                        .pixel_mode(pixel_mode)
                        .color_mode(colors)
                        .preserve_aspect(false)
                        .render(content_area, buf);
                }
            }
            TileContent::Image(image) => ImageWidget::new(image)
                .pixel_mode(pixel_mode)
                .color_mode(colors)
                .render(content_area, buf),
            // The portable image is drawn first so a failed or stopped
            // protocol worker still leaves a picture in the tile.
            #[cfg(feature = "graphics")]
            TileContent::GraphicsImage { image, state } => {
                ImageWidget::new(image)
                    .pixel_mode(pixel_mode)
                    .color_mode(colors)
                    .render(content_area, buf);
                if state.is_active() && state.last_error().is_none() {
                    state.render(content_area, buf);
                }
            }
        }

        if let (Some(status), Some(status_area)) = (self.status, status_area) {
            Paragraph::new(status.to_string())
                .style(Style::default().fg(Color::DarkGray))
                .render(status_area, buf);
        }
    }
}

fn render_scene(
    scene: &Scene,
    area: Rect,
    buf: &mut Buffer,
    pixel_mode: PixelMode,
    colors: ColorMode,
) {
    let marker = match pixel_mode {
        PixelMode::HalfBlock => SceneMarker::HalfBlock,
        PixelMode::Ascii => {
            // A terminal cell is about twice as tall as it is wide, so two
            // raster rows per cell keep the scene's aspect ratio square.
            let options = SceneOptions::default();
            let raster = scene.rasterize(
                usize::from(area.width),
                usize::from(area.height).saturating_mul(2),
                options.background,
            );
            if let Some(image) = raster
                .as_ref()
                .ok()
                .and_then(|frame| ImageView::try_from_render_frame(frame).ok())
            {
                ImageWidget::new(image)
                    .pixel_mode(PixelMode::Ascii)
                    .color_mode(colors)
                    .preserve_aspect(false)
                    .render(area, buf);
            }
            return;
        }
        _ => SceneMarker::Braille,
    };
    SceneWidget::new(scene)
        .marker(marker)
        .color_mode(colors)
        .render(area, buf);
}

pub(crate) fn tile_content_area(area: Rect, has_status: bool) -> Rect {
    let inner = Block::default().borders(Borders::ALL).inner(area);
    split_inner(inner, has_status).0
}

fn split_inner(inner: Rect, has_status: bool) -> (Rect, Option<Rect>) {
    if has_status && !inner.is_empty() {
        (
            Rect::new(
                inner.x,
                inner.y,
                inner.width,
                inner.height.saturating_sub(1),
            ),
            Some(Rect::new(
                inner.x,
                inner.bottom().saturating_sub(1),
                inner.width,
                1,
            )),
        )
    } else {
        (inner, None)
    }
}

impl Widget for &EnvTile<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        self.render_with_focus(area, buf, self.focused);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gymnasium::Primitive;

    fn glyphs(buffer: &Buffer) -> String {
        let area = *buffer.area();
        let mut output = String::new();
        for y in area.top()..area.bottom() {
            if y != area.top() {
                output.push('\n');
            }
            for x in area.left()..area.right() {
                output.push_str(buffer[(x, y)].symbol());
            }
        }
        output
    }

    fn example_scene() -> Scene {
        Scene {
            primitives: vec![Primitive::Rect {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 1.0,
                color: [0, 255, 0, 255],
            }],
            aspect_ratio: 1.0,
        }
    }

    #[test]
    fn tile_constructors_preserve_borrowed_content_and_status() {
        let scene = example_scene();
        let frame = RenderFrame::rgb_array(vec![1, 2, 3], 1, 1).unwrap();
        let status = TileStatus::new(1.25, 7, 4.5, true, false);
        let text = EnvTile::text("text", "observation").status(status);
        let vector = EnvTile::scene("scene", &scene).focused(true);
        let pixels = EnvTile::frame("frame", &frame);

        assert_eq!(text.title(), "text");
        assert_eq!(text.content(), TileContent::Text("observation"));
        assert_eq!(text.tile_status(), Some(status));
        assert!(!text.is_focused());
        assert_eq!(vector.content(), TileContent::Scene(&scene));
        assert!(vector.is_focused());
        assert_eq!(pixels.content(), TileContent::Frame(&frame));
    }

    #[test]
    fn tile_focus_styles_border_and_title_without_changing_content() {
        let area = Rect::new(0, 0, 12, 4);
        let mut plain = Buffer::empty(area);
        let mut focused = Buffer::empty(area);
        EnvTile::text("env", "same").render(area, &mut plain);
        EnvTile::text("env", "same")
            .focused(true)
            .render(area, &mut focused);

        assert_eq!(plain[(0, 0)].fg, Color::Reset);
        assert_eq!(focused[(0, 0)].fg, Color::Yellow);
        assert!(focused[(0, 0)].modifier.contains(Modifier::BOLD));
        assert_eq!(plain[(1, 1)].symbol(), focused[(1, 1)].symbol());
    }

    #[test]
    fn tile_status_keeps_termination_and_truncation_independent() {
        let render = |status| {
            let area = Rect::new(0, 0, 78, 4);
            let mut buffer = Buffer::empty(area);
            EnvTile::text("env", "obs")
                .status(status)
                .render(area, &mut buffer);
            glyphs(&buffer)
        };

        let terminated = render(TileStatus::new(1.0, 10, 9.0, true, false));
        let truncated = render(TileStatus::new(-1.0, 11, 8.0, false, true));
        let both = render(TileStatus::new(0.0, 12, 8.0, true, true));

        assert!(terminated.contains("term=true trunc=false"));
        assert!(truncated.contains("term=false trunc=true"));
        assert!(both.contains("term=true trunc=true"));
    }

    #[test]
    fn tile_scene_and_text_render_into_independent_content_areas() {
        let scene = example_scene();
        let area = Rect::new(0, 0, 16, 6);
        let mut text = Buffer::empty(area);
        let mut vector = Buffer::empty(area);

        EnvTile::text("text", "hello").render(area, &mut text);
        EnvTile::scene("scene", &scene).render(area, &mut vector);

        assert!(glyphs(&text).contains("hello"));
        assert!(
            vector.content().iter().any(|cell| cell.symbol() != " "
                && !["┌", "─", "┐", "│", "└", "┘"].contains(&cell.symbol()))
        );
    }

    #[test]
    fn tile_frame_uses_portable_half_blocks_and_contributes_aspect_ratio() {
        let frame = RenderFrame::rgb_array(
            vec![
                255, 0, 0, 0, 255, 0, // upper row
                0, 0, 255, 255, 255, 255, // lower row
            ],
            2,
            2,
        )
        .unwrap();
        let tile = EnvTile::frame("pixels", &frame);
        let area = Rect::new(4, 6, 4, 3);
        let mut buffer = Buffer::empty(area);

        (&tile).render(area, &mut buffer);

        assert_eq!(tile.content().scene_aspect_ratio(), Some(1.0));
        assert_eq!(buffer[(5, 7)].symbol(), "▀");
        assert_eq!(buffer[(5, 7)].fg, Color::Rgb(255, 0, 0));
        assert_eq!(buffer[(5, 7)].bg, Color::Rgb(0, 0, 255));
        assert_eq!(buffer[(6, 7)].fg, Color::Rgb(0, 255, 0));
        assert_eq!(buffer[(6, 7)].bg, Color::Rgb(255, 255, 255));
    }

    #[test]
    fn tile_renders_grayscale_image_with_configured_pixel_and_color_modes() {
        let image = ImageView::gray8(&[0, 255], 2, 1).unwrap();
        let tile = EnvTile::image("gray", image)
            .pixel_mode(PixelMode::Ascii)
            .color_mode(ColorMode::Monochrome);
        let area = Rect::new(0, 0, 8, 4);
        let mut buffer = Buffer::empty(area);

        tile.render(area, &mut buffer);

        assert!(glyphs(&buffer).contains(" @"));
        assert!(buffer.content().iter().all(|cell| cell.fg == Color::Reset));
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn graphics_tile_keeps_portable_pixels_when_protocol_session_closes() {
        use ratatui_image::picker::Picker;

        let frame = RenderFrame::rgb_array(vec![255, 10, 20], 1, 1).unwrap();
        let session = crate::graphics::GraphicsSession::new(Picker::halfblocks());
        let state = session.context().frame_state(&frame).unwrap();
        drop(session);
        let image = ImageView::try_from_render_frame(&frame).unwrap();
        let tile = EnvTile::graphics_image("protocol", image, &state)
            .pixel_mode(PixelMode::HalfBlock)
            .color_mode(ColorMode::TrueColor);
        let area = Rect::new(0, 0, 5, 3);
        let mut buffer = Buffer::empty(area);

        tile.render(area, &mut buffer);

        assert_eq!(buffer[(2, 1)].symbol(), "▀");
        assert_eq!(buffer[(2, 1)].fg, Color::Rgb(255, 10, 20));
        assert_eq!(buffer[(2, 1)].bg, Color::Rgb(255, 10, 20));
    }

    #[test]
    fn tile_pixel_modes_switch_frame_and_scene_rendering() {
        let frame = RenderFrame::rgb_array(vec![255; 2 * 4 * 3], 2, 4).unwrap();
        let area = Rect::new(0, 0, 6, 4);
        let mut buffer = Buffer::empty(area);
        EnvTile::frame("frame", &frame)
            .pixel_mode(PixelMode::Braille)
            .render(area, &mut buffer);
        assert!(glyphs(&buffer).contains('⣿'));

        let scene = Scene {
            primitives: vec![Primitive::Rect {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: 2.0,
                color: [255, 255, 255, 255],
            }],
            aspect_ratio: 1.0,
        };
        let area = Rect::new(0, 0, 10, 6);
        let mut buffer = Buffer::empty(area);
        let tiles = [EnvTile::scene("scene", &scene)];
        crate::EnvGrid::new(&tiles)
            .pixel_mode(PixelMode::Ascii)
            .color_mode(ColorMode::Monochrome)
            .render(area, &mut buffer);
        assert!(glyphs(&buffer).contains('@'));
        assert!(buffer.content().iter().all(|cell| cell.fg == Color::Reset));
    }

    #[test]
    fn ascii_scenes_keep_one_pixel_horizontal_lines() {
        // A hairline covers one rasterized row; ASCII cells span two rows, so
        // either row must show, whichever of them the line lands on.
        for y in [-0.05, 0.0, 0.05, 0.1, 0.15] {
            let scene = Scene {
                primitives: vec![Primitive::Line {
                    x1: -1.0,
                    y1: y,
                    x2: 1.0,
                    y2: y,
                    width: 0.01,
                    color: [255, 255, 255, 255],
                }],
                aspect_ratio: 2.0,
            };
            let area = Rect::new(0, 0, 40, 10);
            let mut buffer = Buffer::empty(area);
            EnvTile::scene("scene", &scene)
                .pixel_mode(PixelMode::Ascii)
                .render(area, &mut buffer);
            assert!(
                glyphs(&buffer)
                    .chars()
                    .any(|glyph| ".:-=+*#%@".contains(glyph)),
                "y={y}: {}",
                glyphs(&buffer)
            );
        }
    }

    #[test]
    fn monochrome_half_block_scenes_merge_overlapping_coverage() {
        let scene = Scene {
            primitives: vec![
                Primitive::Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 2.0,
                    height: 2.0,
                    color: [255, 255, 255, 255],
                },
                // One half-block row: the top half of the first cell row.
                Primitive::Rect {
                    x: 0.0,
                    y: 0.875,
                    width: 2.0,
                    height: 0.25,
                    color: [255, 0, 0, 255],
                },
            ],
            aspect_ratio: 1.0,
        };
        let area = Rect::new(0, 0, 8, 4);
        let mut buffer = Buffer::empty(area);
        crate::SceneWidget::new(&scene)
            .marker(crate::SceneMarker::HalfBlock)
            .color_mode(ColorMode::Monochrome)
            .render(area, &mut buffer);
        // The later rect covers only the top half; the full rect beneath stays lit.
        assert!(buffer.content().iter().all(|cell| cell.symbol() == "█"));
    }

    #[test]
    fn malformed_frame_tile_is_blank_and_never_panics() {
        let malformed = RenderFrame::RgbArray {
            data: vec![1, 2],
            width: 1,
            height: 1,
        };
        let zero_height = RenderFrame::RgbArray {
            data: Vec::new(),
            width: 1,
            height: 0,
        };
        let zero_width = RenderFrame::RgbArray {
            data: Vec::new(),
            width: 0,
            height: 1,
        };
        let area = Rect::new(0, 0, 5, 3);
        let mut buffer = Buffer::empty(area);

        EnvTile::frame("bad", &malformed).render(area, &mut buffer);

        assert_eq!(TileContent::Frame(&malformed).scene_aspect_ratio(), None);
        assert_eq!(TileContent::Frame(&zero_height).scene_aspect_ratio(), None);
        assert_eq!(TileContent::Frame(&zero_width).scene_aspect_ratio(), None);
        assert_eq!(buffer[(1, 1)].symbol(), " ");
    }

    #[test]
    fn tile_zero_tiny_and_partial_overlap_areas_do_not_panic() {
        let tile = EnvTile::text("tiny", "content").status(TileStatus::default());
        let mut zero = Buffer::empty(Rect::new(0, 0, 0, 0));
        (&tile).render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut zero);

        let tiny_area = Rect::new(7, 9, 1, 1);
        let mut tiny = Buffer::empty(tiny_area);
        (&tile).render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut tiny);
        assert_eq!(tiny.content().len(), 1);

        let overlap_area = Rect::new(10, 20, 3, 2);
        let mut overlap = Buffer::empty(overlap_area);
        (&tile).render(Rect::new(11, 19, u16::MAX, 2), &mut overlap);
        assert_eq!(overlap.content().len(), 6);
    }

    #[test]
    fn tile_status_reserves_a_footer_only_for_nonempty_inner_area() {
        let narrow = Rect::new(10, 20, 2, 10);
        assert_eq!(
            tile_content_area(narrow, true),
            tile_content_area(narrow, false)
        );
        assert_eq!(tile_content_area(narrow, true), Rect::new(11, 21, 0, 8));

        let usable = Rect::new(10, 20, 3, 10);
        assert_eq!(tile_content_area(usable, false), Rect::new(11, 21, 1, 8));
        assert_eq!(tile_content_area(usable, true), Rect::new(11, 21, 1, 7));
    }
}
