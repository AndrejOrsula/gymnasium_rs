//! Validated packed-image views and terminal pixel widgets.

use std::array;

use gymnasium::RenderFrame;
use ratatui_core::buffer::Buffer;
use ratatui_core::layout::Rect;
use ratatui_core::symbols::pixel::OCTANTS;
use ratatui_core::widgets::Widget;
use thiserror::Error;

use crate::{ColorMode, frame, rendering, scene};

/// A borrowed packed RGB8 or Gray8 image.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ImageView<'pixels> {
    pixels: Pixels<'pixels>,
    width: u32,
    height: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Pixels<'pixels> {
    Rgb8(&'pixels [u8]),
    Gray8(&'pixels [u8]),
}

impl<'pixels> ImageView<'pixels> {
    /// Validates a packed row-major RGB8 image.
    ///
    /// # Errors
    ///
    /// Returns [`ImageViewError::ZeroDimensions`] if `width` or `height` is
    /// zero, [`ImageViewError::DimensionOverflow`] if `width * height * 3`
    /// overflows `usize`, [`ImageViewError::UnsupportedDimensions`] if either
    /// dimension exceeds `u32::MAX`, or [`ImageViewError::LengthMismatch`] if
    /// `data.len()` is not exactly `width * height * 3`.
    pub fn rgb8(data: &'pixels [u8], width: usize, height: usize) -> Result<Self, ImageViewError> {
        Self::new(Pixels::Rgb8(data), width, height, 3)
    }

    /// Validates a packed row-major Gray8 image.
    ///
    /// # Errors
    ///
    /// Returns [`ImageViewError::ZeroDimensions`] if `width` or `height` is
    /// zero, [`ImageViewError::DimensionOverflow`] if `width * height`
    /// overflows `usize`, [`ImageViewError::UnsupportedDimensions`] if either
    /// dimension exceeds `u32::MAX`, or [`ImageViewError::LengthMismatch`] if
    /// `data.len()` is not exactly `width * height`.
    pub fn gray8(data: &'pixels [u8], width: usize, height: usize) -> Result<Self, ImageViewError> {
        Self::new(Pixels::Gray8(data), width, height, 1)
    }

    /// Validates and borrows an RGB render frame.
    ///
    /// # Errors
    ///
    /// Returns [`ImageViewError::WrongVariant`] for [`RenderFrame::None`] and
    /// [`RenderFrame::Text`]; for [`RenderFrame::RgbArray`] it returns the same
    /// errors as [`Self::rgb8`].
    pub fn try_from_render_frame(frame: &'pixels RenderFrame) -> Result<Self, ImageViewError> {
        match frame {
            RenderFrame::RgbArray {
                data,
                width,
                height,
            } => Self::rgb8(data, *width, *height),
            RenderFrame::None => Err(ImageViewError::WrongVariant { actual: "None" }),
            RenderFrame::Text(_) => Err(ImageViewError::WrongVariant { actual: "Text" }),
        }
    }

    /// Converts normalized float pixels into owned Gray8 storage.
    /// Values clamp to `[0, 1]`, round to the nearest byte, and NaN becomes 0.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::gray8`], with `values.len()` checked
    /// against `width * height`.
    pub fn gray8_from_f32(
        values: &[f32],
        width: usize,
        height: usize,
    ) -> Result<Gray8Image, ImageViewError> {
        if width == 0 || height == 0 {
            return Err(ImageViewError::ZeroDimensions { width, height });
        }
        let count = width
            .checked_mul(height)
            .ok_or(ImageViewError::DimensionOverflow { width, height })?;
        let width_u32 = u32::try_from(width)
            .map_err(|_| ImageViewError::UnsupportedDimensions { width, height })?;
        let height_u32 = u32::try_from(height)
            .map_err(|_| ImageViewError::UnsupportedDimensions { width, height })?;
        if values.len() != count {
            return Err(ImageViewError::LengthMismatch {
                expected: count,
                actual: values.len(),
            });
        }
        let data = values
            .iter()
            .map(|value| {
                if value.is_nan() {
                    0
                } else {
                    (value.clamp(0.0, 1.0) * 255.0).round() as u8
                }
            })
            .collect();
        Ok(Gray8Image {
            data,
            width: width_u32,
            height: height_u32,
        })
    }

    /// Returns `(width, height)`.
    #[must_use]
    pub const fn dimensions(self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn new(
        pixels: Pixels<'pixels>,
        width: usize,
        height: usize,
        channels: usize,
    ) -> Result<Self, ImageViewError> {
        if width == 0 || height == 0 {
            return Err(ImageViewError::ZeroDimensions { width, height });
        }
        let expected = width
            .checked_mul(height)
            .and_then(|count| count.checked_mul(channels))
            .ok_or(ImageViewError::DimensionOverflow { width, height })?;
        let width_u32 = u32::try_from(width)
            .map_err(|_| ImageViewError::UnsupportedDimensions { width, height })?;
        let height_u32 = u32::try_from(height)
            .map_err(|_| ImageViewError::UnsupportedDimensions { width, height })?;
        let data = match pixels {
            Pixels::Rgb8(data) | Pixels::Gray8(data) => data,
        };
        if data.len() != expected {
            return Err(ImageViewError::LengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            pixels,
            width: width_u32,
            height: height_u32,
        })
    }

    fn rgb(self, x: u32, y: u32) -> [u8; 3] {
        let pixel = (y as usize) * (self.width as usize) + x as usize;
        match self.pixels {
            Pixels::Rgb8(data) => {
                let index = pixel * 3;
                [data[index], data[index + 1], data[index + 2]]
            }
            Pixels::Gray8(data) => [data[pixel]; 3],
        }
    }
}

/// Owned Gray8 pixels converted from normalized float values.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Gray8Image {
    data: Vec<u8>,
    width: u32,
    height: u32,
}

impl Gray8Image {
    /// Borrows this image as a validated view.
    #[must_use]
    pub fn view(&self) -> ImageView<'_> {
        ImageView {
            pixels: Pixels::Gray8(&self.data),
            width: self.width,
            height: self.height,
        }
    }
    /// Returns packed grayscale bytes.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }
}

/// Image rendering algorithm. `Auto` chooses color half-blocks or mono Braille.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum PixelMode {
    /// Selects a mode from the terminal color capability.
    #[default]
    Auto,
    /// Renders two vertical pixels in each terminal cell.
    HalfBlock,
    /// Encodes pixels as Braille dots.
    Braille,
    /// Renders 2×4 pixels in each terminal cell with Unicode 16 octant blocks,
    /// splitting each cell's pixels between a foreground and a background color.
    Octant,
    /// Renders luminance using ASCII characters.
    Ascii,
}

/// A validated image rendered with terminal cells.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ImageWidget<'image> {
    image: ImageView<'image>,
    pixel_mode: PixelMode,
    color_mode: ColorMode,
    preserve_aspect: bool,
}

impl<'image> ImageWidget<'image> {
    /// Creates a widget with automatic pixel mode and truecolor output.
    ///
    /// Applications that should adapt to the terminal pass
    /// [`ColorMode::detect`] to [`Self::color_mode`].
    #[must_use]
    pub const fn new(image: ImageView<'image>) -> Self {
        Self {
            image,
            pixel_mode: PixelMode::Auto,
            color_mode: ColorMode::TrueColor,
            preserve_aspect: true,
        }
    }
    /// Sets pixel rendering mode.
    #[must_use]
    pub const fn pixel_mode(mut self, mode: PixelMode) -> Self {
        self.pixel_mode = mode;
        self
    }
    /// Sets terminal color representation.
    #[must_use]
    pub const fn color_mode(mut self, mode: ColorMode) -> Self {
        self.color_mode = mode;
        self
    }
    /// Enables or disables aspect-preserving letterboxing.
    #[must_use]
    pub const fn preserve_aspect(mut self, preserve: bool) -> Self {
        self.preserve_aspect = preserve;
        self
    }
    fn effective_mode(self) -> PixelMode {
        match self.pixel_mode {
            PixelMode::Auto if self.color_mode == ColorMode::Monochrome => PixelMode::Braille,
            PixelMode::Auto => PixelMode::HalfBlock,
            mode => mode,
        }
    }
}

impl Widget for &ImageWidget<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let visible = area.intersection(*buf.area());
        if visible.is_empty() {
            return;
        }
        rendering::clear_area(visible, buf);
        let mode = self.effective_mode();
        let draw = if self.preserve_aspect {
            image_area(area, self.image, mode)
        } else {
            area
        };
        let visible_draw = draw.intersection(*buf.area());
        if visible_draw.is_empty() {
            return;
        }
        match mode {
            PixelMode::HalfBlock | PixelMode::Auto => {
                render_half(self.image, draw, visible_draw, buf, self.color_mode);
            }
            PixelMode::Braille => {
                render_braille(self.image, draw, visible_draw, buf, self.color_mode);
            }
            PixelMode::Octant => {
                render_octant(self.image, draw, visible_draw, buf, self.color_mode);
            }
            PixelMode::Ascii => {
                render_ascii(self.image, draw, visible_draw, buf, self.color_mode);
            }
        }
    }
}

fn image_area(area: Rect, image: ImageView<'_>, mode: PixelMode) -> Rect {
    if area.is_empty() {
        return area;
    }
    let (xs, ys) = match mode {
        // ASCII takes one sample per cell; a terminal cell is about twice as tall as wide.
        PixelMode::HalfBlock | PixelMode::Auto | PixelMode::Ascii => (1.0_f64, 2.0),
        PixelMode::Braille | PixelMode::Octant => (2.0, 4.0),
    };
    // Width-to-height ratio in cells: each cell spans `xs` by `ys` source pixels.
    let aspect = f64::from(image.width) * ys / (f64::from(image.height) * xs);
    let target = f64::from(area.width) / f64::from(area.height);
    if target > aspect {
        let width = ((f64::from(area.height) * aspect).floor().max(1.0) as u16).min(area.width);
        Rect::new(
            area.x.saturating_add(area.width.saturating_sub(width) / 2),
            area.y,
            width,
            area.height,
        )
    } else {
        let height = ((f64::from(area.width) / aspect).floor().max(1.0) as u16).min(area.height);
        Rect::new(
            area.x,
            area.y
                .saturating_add(area.height.saturating_sub(height) / 2),
            area.width,
            height,
        )
    }
}

fn sample(
    image: ImageView<'_>,
    area: Rect,
    x: u16,
    y: u16,
    sub: (u32, u32),
    scale: (u32, u32),
) -> [u8; 3] {
    let tx = u32::from(x - area.x) * scale.0 + sub.0;
    let ty = u32::from(y - area.y) * scale.1 + sub.1;
    image.rgb(
        frame::nearest_source_index(tx, u32::from(area.width) * scale.0, image.width),
        frame::nearest_source_index(ty, u32::from(area.height) * scale.1, image.height),
    )
}

fn render_half(
    image: ImageView<'_>,
    area: Rect,
    visible: Rect,
    buf: &mut Buffer,
    colors: ColorMode,
) {
    for y in visible.top()..visible.bottom() {
        for x in visible.left()..visible.right() {
            let upper = sample(image, area, x, y, (0, 0), (1, 2));
            let lower = sample(image, area, x, y, (0, 1), (1, 2));
            let cell = &mut buf[(x, y)];
            if colors == ColorMode::Monochrome {
                // Without colours a half block can only be lit or dark.
                let lit = |rgb| luminance(rgb) >= 128.0;
                cell.set_symbol(match (lit(upper), lit(lower)) {
                    (false, false) => " ",
                    (true, false) => "▀",
                    (false, true) => "▄",
                    (true, true) => "█",
                });
                continue;
            }
            cell.set_symbol("▀")
                .set_fg(scene::terminal_color(upper, colors))
                .set_bg(scene::terminal_color(lower, colors));
        }
    }
}

const DOTS: [[u8; 2]; 4] = [[1, 8], [2, 16], [4, 32], [64, 128]];
const BAYER: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
const RAMP: &str = " .:-=+*#%@";
fn luminance(rgb: [u8; 3]) -> f32 {
    0.2126 * f32::from(rgb[0]) + 0.7152 * f32::from(rgb[1]) + 0.0722 * f32::from(rgb[2])
}

fn render_braille(
    image: ImageView<'_>,
    area: Rect,
    visible: Rect,
    buf: &mut Buffer,
    colors: ColorMode,
) {
    for y in visible.top()..visible.bottom() {
        for x in visible.left()..visible.right() {
            let (mut bits, mut count) = (0_u8, 0_u32);
            let mut sum = [0_u32; 3];
            for sy in 0..4 {
                for sx in 0..2 {
                    let rgb = sample(image, area, x, y, (sx, sy), (2, 4));
                    let bx = ((u32::from(x - area.x) * 2 + sx) % 4) as usize;
                    let by = ((u32::from(y - area.y) * 4 + sy) % 4) as usize;
                    if luminance(rgb) >= (f32::from(BAYER[by][bx]) + 0.5) * (255.0 / 16.0) {
                        bits |= DOTS[sy as usize][sx as usize];
                        for i in 0..3 {
                            sum[i] += u32::from(rgb[i]);
                        }
                        count += 1;
                    }
                }
            }
            let cell = &mut buf[(x, y)];
            let dot = char::from_u32(0x2800 + u32::from(bits)).unwrap_or(' ');
            cell.set_symbol(dot.encode_utf8(&mut [0; 4]));
            if count > 0 && colors != ColorMode::Monochrome {
                cell.set_fg(scene::terminal_color(
                    sum.map(|v| (v / count) as u8),
                    colors,
                ));
            }
        }
    }
}

fn squared_distance(a: [u8; 3], b: [u8; 3]) -> u32 {
    a.iter()
        .zip(b)
        .map(|(&a, b)| u32::from(a.abs_diff(b)).pow(2))
        .sum()
}

/// Splits a cell's 2×4 samples into two colors: the bits of the pixels nearer the first
/// of the two most distant samples, and the mean color of each group.
fn octant_cell(samples: &[[u8; 3]; 8]) -> (u8, [u8; 3], [u8; 3]) {
    let (mut first, mut second, mut spread) = (0, 0, 0);
    for i in 0..samples.len() {
        for j in i + 1..samples.len() {
            let distance = squared_distance(samples[i], samples[j]);
            if distance > spread {
                (first, second, spread) = (i, j, distance);
            }
        }
    }
    let (mut bits, mut sums, mut counts) = (0_u8, [[0_u32; 3]; 2], [0_u32; 2]);
    for (index, &rgb) in samples.iter().enumerate() {
        let group = usize::from(
            squared_distance(rgb, samples[second]) < squared_distance(rgb, samples[first]),
        );
        if group == 0 {
            bits |= 1 << index;
        }
        counts[group] += 1;
        for channel in 0..3 {
            sums[group][channel] += u32::from(rgb[channel]);
        }
    }
    // A uniform cell has no second group; its background repeats the foreground.
    let mean = |group: usize| -> [u8; 3] {
        let group = if counts[group] == 0 { 0 } else { group };
        sums[group].map(|sum| (sum / counts[group]) as u8)
    };
    (bits, mean(0), mean(1))
}

fn render_octant(
    image: ImageView<'_>,
    area: Rect,
    visible: Rect,
    buf: &mut Buffer,
    colors: ColorMode,
) {
    for y in visible.top()..visible.bottom() {
        for x in visible.left()..visible.right() {
            // Row-major sample order matches the bit order of `OCTANTS`.
            let samples: [[u8; 3]; 8] = array::from_fn(|i| {
                sample(image, area, x, y, ((i % 2) as u32, (i / 2) as u32), (2, 4))
            });
            let cell = &mut buf[(x, y)];
            if colors == ColorMode::Monochrome {
                let bits = samples
                    .iter()
                    .enumerate()
                    .filter(|(_, rgb)| luminance(**rgb) >= 128.0)
                    .fold(0_u8, |bits, (index, _)| bits | 1 << index);
                let symbol = OCTANTS[usize::from(bits)];
                cell.set_symbol(symbol.encode_utf8(&mut [0; 4]));
                continue;
            }
            let (bits, foreground, background) = octant_cell(&samples);
            let symbol = OCTANTS[usize::from(bits)];
            cell.set_symbol(symbol.encode_utf8(&mut [0; 4]))
                .set_fg(scene::terminal_color(foreground, colors))
                .set_bg(scene::terminal_color(background, colors));
        }
    }
}

fn render_ascii(
    image: ImageView<'_>,
    area: Rect,
    visible: Rect,
    buf: &mut Buffer,
    colors: ColorMode,
) {
    for y in visible.top()..visible.bottom() {
        for x in visible.left()..visible.right() {
            // A cell spans two source rows; averaging both keeps one-row
            // features visible.
            let upper = sample(image, area, x, y, (0, 0), (1, 2));
            let lower = sample(image, area, x, y, (0, 1), (1, 2));
            let rgb: [u8; 3] = array::from_fn(|i| upper[i].midpoint(lower[i]));
            let index = ((luminance(rgb) / 255.0) * (RAMP.len() - 1) as f32).round() as usize;
            let cell = &mut buf[(x, y)];
            cell.set_symbol(&RAMP[index..=index]);
            if colors != ColorMode::Monochrome {
                cell.set_fg(scene::terminal_color(rgb, colors));
            }
        }
    }
}

/// A failure while constructing a borrowed image.
#[must_use]
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum ImageViewError {
    /// The frame was not RGB.
    #[error("image requires RenderFrame::RgbArray, got {actual}")]
    WrongVariant {
        /// Name of the render-frame variant that was supplied.
        actual: &'static str,
    },
    /// A dimension was zero.
    #[error("image dimensions must be non-zero, got {width}x{height}")]
    ZeroDimensions {
        /// Supplied image width in pixels.
        width: usize,
        /// Supplied image height in pixels.
        height: usize,
    },
    /// Dimension arithmetic overflowed.
    #[error("image dimensions overflow packed byte length: {width}x{height}")]
    DimensionOverflow {
        /// Supplied image width in pixels.
        width: usize,
        /// Supplied image height in pixels.
        height: usize,
    },
    /// A dimension exceeds the supported coordinate range.
    #[error("image dimensions exceed supported size: {width}x{height}")]
    UnsupportedDimensions {
        /// Supplied image width in pixels.
        width: usize,
        /// Supplied image height in pixels.
        height: usize,
    },
    /// Packed storage length does not match the dimensions.
    #[error("image byte length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Required packed byte count for the image dimensions and format.
        expected: usize,
        /// Number of bytes in the supplied image data.
        actual: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui_core::style::Color;
    fn render(widget: &ImageWidget<'_>, area: Rect) -> Buffer {
        let mut b = Buffer::empty(area);
        widget.render(area, &mut b);
        b
    }
    #[test]
    fn validates_rgb_gray_and_frame_views() {
        assert_eq!(
            ImageView::rgb8(&[1, 2, 3], 1, 1)
                .expect("one-pixel RGB data should form a valid image view")
                .dimensions(),
            (1, 1)
        );
        assert_eq!(
            ImageView::gray8(&[7], 1, 1)
                .expect("one-pixel grayscale data should form a valid image view")
                .dimensions(),
            (1, 1)
        );
        assert_eq!(
            ImageView::rgb8(&[], 1, 1),
            Err(ImageViewError::LengthMismatch {
                expected: 3,
                actual: 0
            })
        );
        assert!(matches!(
            ImageView::gray8(&[], 0, 1),
            Err(ImageViewError::ZeroDimensions { .. })
        ));
        assert_eq!(
            ImageView::try_from_render_frame(&RenderFrame::None),
            Err(ImageViewError::WrongVariant { actual: "None" })
        );
    }
    #[test]
    fn gray_conversion_clamps_rounds_and_maps_nan_to_black() {
        let g = ImageView::gray8_from_f32(&[-1.0, 0.5, 2.0, f32::NAN], 2, 2)
            .expect("four normalized grayscale values should form a valid image");
        assert_eq!(g.data(), [0, 128, 255, 0]);
        assert_eq!(g.view().dimensions(), (2, 2));
    }
    #[test]
    fn half_block_sampling_matches_framewidget_colors() {
        let bytes = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        let v = ImageView::rgb8(&bytes, 2, 2)
            .expect("packed RGB bytes should match the declared 2x2 image dimensions");
        let b = render(
            &ImageWidget::new(v)
                .pixel_mode(PixelMode::HalfBlock)
                .color_mode(ColorMode::TrueColor)
                .preserve_aspect(false),
            Rect::new(0, 0, 2, 1),
        );
        assert_eq!(
            (b[(0, 0)].symbol(), b[(0, 0)].fg, b[(0, 0)].bg),
            ("▀", Color::Rgb(255, 0, 0), Color::Rgb(0, 0, 255))
        );
        assert_eq!(
            (b[(1, 0)].fg, b[(1, 0)].bg),
            (Color::Rgb(0, 255, 0), Color::Rgb(255, 255, 255))
        );
    }
    #[test]
    fn monochrome_half_blocks_threshold_each_half() {
        let v = ImageView::gray8(&[255, 0, 0, 255, 255, 255, 0, 0], 4, 2)
            .expect("packed grayscale bytes should match the declared 4x2 image dimensions");
        let b = render(
            &ImageWidget::new(v)
                .pixel_mode(PixelMode::HalfBlock)
                .color_mode(ColorMode::Monochrome)
                .preserve_aspect(false),
            Rect::new(0, 0, 4, 1),
        );
        let symbols: Vec<_> = (0..4).map(|x| b[(x, 0)].symbol()).collect();
        assert_eq!(symbols, ["█", "▄", " ", "▀"]);
        assert!(b.content().iter().all(|cell| cell.fg == Color::Reset));
    }

    #[test]
    fn square_images_fit_square_on_two_to_one_cells() {
        let v = ImageView::gray8(&[255; 16], 4, 4)
            .expect("white grayscale bytes should match the declared 4x4 image dimensions");
        for (mode, columns) in [
            (PixelMode::HalfBlock, 20),
            (PixelMode::Braille, 20),
            (PixelMode::Ascii, 20),
            (PixelMode::Octant, 20),
        ] {
            let b = render(
                &ImageWidget::new(v).pixel_mode(mode),
                Rect::new(0, 0, 40, 10),
            );
            let lit = (0..40).filter(|&x| b[(x, 5)].symbol() != " ").count();
            assert_eq!(lit, columns, "{mode:?}");
        }
    }

    #[test]
    fn braille_dither_and_mono_have_expected_cells() {
        let white = ImageView::gray8(&[255; 8], 2, 4)
            .expect("white grayscale bytes should match the declared 2x4 image dimensions");
        let b = render(
            &ImageWidget::new(white)
                .pixel_mode(PixelMode::Braille)
                .color_mode(ColorMode::TrueColor)
                .preserve_aspect(false),
            Rect::new(0, 0, 1, 1),
        );
        assert_eq!(b[(0, 0)].symbol(), "⣿");
        assert_eq!(b[(0, 0)].fg, Color::Rgb(255, 255, 255));
        let black = ImageView::gray8(&[0; 8], 2, 4)
            .expect("black grayscale bytes should match the declared 2x4 image dimensions");
        let b = render(
            &ImageWidget::new(black)
                .pixel_mode(PixelMode::Braille)
                .color_mode(ColorMode::Monochrome)
                .preserve_aspect(false),
            Rect::new(0, 0, 1, 1),
        );
        assert_eq!(b[(0, 0)].symbol(), "⠀");
        assert_eq!(b[(0, 0)].fg, Color::Reset);
    }
    #[test]
    fn octant_cells_split_pixels_between_two_colors() {
        // Left column red, right column blue: a left half block, red on blue.
        let bytes = [[255, 0, 0], [0, 0, 255]].repeat(4).concat();
        let v = ImageView::rgb8(&bytes, 2, 4)
            .expect("packed RGB bytes should match the declared 2x4 image dimensions");
        let b = render(
            &ImageWidget::new(v)
                .pixel_mode(PixelMode::Octant)
                .color_mode(ColorMode::TrueColor)
                .preserve_aspect(false),
            Rect::new(0, 0, 1, 1),
        );
        assert_eq!(
            (b[(0, 0)].symbol(), b[(0, 0)].fg, b[(0, 0)].bg),
            ("▌", Color::Rgb(255, 0, 0), Color::Rgb(0, 0, 255))
        );

        // One bright pixel in the bottom-right corner; the rest average to one color.
        let mut gray = [10_u8, 20, 30, 40, 50, 60, 70, 255];
        let v = ImageView::gray8(&gray, 2, 4)
            .expect("grayscale bytes should match the declared 2x4 image dimensions");
        let b = render(
            &ImageWidget::new(v)
                .pixel_mode(PixelMode::Octant)
                .color_mode(ColorMode::TrueColor)
                .preserve_aspect(false),
            Rect::new(0, 0, 1, 1),
        );
        assert_eq!(b[(0, 0)].symbol(), OCTANTS[0b0111_1111].to_string());
        assert_eq!(
            (b[(0, 0)].fg, b[(0, 0)].bg),
            (Color::Rgb(40, 40, 40), Color::Rgb(255, 255, 255))
        );

        // A uniform cell is a full block whose background matches.
        gray = [90; 8];
        let v = ImageView::gray8(&gray, 2, 4)
            .expect("grayscale bytes should match the declared 2x4 image dimensions");
        let b = render(
            &ImageWidget::new(v)
                .pixel_mode(PixelMode::Octant)
                .preserve_aspect(false),
            Rect::new(0, 0, 1, 1),
        );
        assert_eq!(
            (b[(0, 0)].symbol(), b[(0, 0)].fg, b[(0, 0)].bg),
            ("█", Color::Rgb(90, 90, 90), Color::Rgb(90, 90, 90))
        );
    }
    #[test]
    fn monochrome_octants_threshold_each_pixel() {
        let v = ImageView::gray8(&[255, 0, 0, 255, 255, 255, 0, 0], 2, 4)
            .expect("grayscale bytes should match the declared 2x4 image dimensions");
        let b = render(
            &ImageWidget::new(v)
                .pixel_mode(PixelMode::Octant)
                .color_mode(ColorMode::Monochrome)
                .preserve_aspect(false),
            Rect::new(0, 0, 1, 1),
        );
        assert_eq!(b[(0, 0)].symbol(), OCTANTS[0b0011_1001].to_string());
        assert_eq!((b[(0, 0)].fg, b[(0, 0)].bg), (Color::Reset, Color::Reset));
    }
    #[test]
    fn ascii_mono_has_grayscale_ramp_without_color() {
        let v = ImageView::gray8(&[0, 255], 2, 1)
            .expect("grayscale bytes should match the declared 2x1 image dimensions");
        let b = render(
            &ImageWidget::new(v)
                .pixel_mode(PixelMode::Ascii)
                .color_mode(ColorMode::Monochrome)
                .preserve_aspect(false),
            Rect::new(0, 0, 2, 1),
        );
        assert_eq!((b[(0, 0)].symbol(), b[(1, 0)].symbol()), (" ", "@"));
        assert_eq!(b[(1, 0)].fg, Color::Reset);
    }
    #[test]
    fn auto_mono_selects_braille_and_image_fits_aspect() {
        let v = ImageView::gray8(&[255; 8], 2, 4)
            .expect("white grayscale bytes should match the declared 2x4 image dimensions");
        let auto = render(
            &ImageWidget::new(v).color_mode(ColorMode::Monochrome),
            Rect::new(0, 0, 2, 2),
        );
        let dots = render(
            &ImageWidget::new(v)
                .pixel_mode(PixelMode::Braille)
                .color_mode(ColorMode::Monochrome),
            Rect::new(0, 0, 2, 2),
        );
        assert_eq!(auto, dots);
        let fit = render(
            &ImageWidget::new(v)
                .pixel_mode(PixelMode::HalfBlock)
                .color_mode(ColorMode::TrueColor),
            Rect::new(0, 0, 20, 10),
        );
        assert_eq!(fit[(0, 0)].symbol(), " ");
        assert_eq!(fit[(9, 0)].symbol(), "▀");
    }
    #[test]
    fn terminal_color_detection_precedence_and_ansi16() {
        assert_eq!(
            ColorMode::from_env_values(Some("24bit"), Some("xterm-256color"), None),
            ColorMode::TrueColor
        );
        assert_eq!(
            ColorMode::from_env_values(None, Some("xterm-256color"), None),
            ColorMode::Indexed
        );
        assert_eq!(
            ColorMode::from_env_values(None, Some("vt100"), None),
            ColorMode::Ansi16
        );
        assert_eq!(
            ColorMode::from_env_values(None, Some("dumb"), None),
            ColorMode::Monochrome
        );
        assert_eq!(
            ColorMode::from_env_values(Some("truecolor"), Some("xterm"), Some("1")),
            ColorMode::Monochrome
        );
        assert_eq!(
            ColorMode::from_env_values(Some("truecolor"), Some("xterm"), Some("")),
            ColorMode::TrueColor
        );
        assert_eq!(
            ColorMode::from_env_values(None, None, None),
            ColorMode::Monochrome
        );
        assert_eq!(
            ColorMode::from_env_values(None, Some(""), None),
            ColorMode::Monochrome
        );
        assert_eq!(
            scene::terminal_color([255, 0, 0], ColorMode::Ansi16),
            Color::LightRed
        );
    }
}
