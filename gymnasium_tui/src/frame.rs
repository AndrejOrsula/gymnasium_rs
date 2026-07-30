//! Portable rendering for packed RGB environment frames.

use gymnasium::RenderFrame;
use image::{ImageBuffer, Rgb};
use ratatui_core::{buffer::Buffer, layout::Rect, style::Color, widgets::Widget};
use thiserror::Error;

/// A validated, borrowed RGB frame rendered with terminal half blocks.
///
/// Each terminal cell represents two resized source pixels. The upper pixel is
/// stored in the foreground color, the lower pixel in the background color,
/// and the cell symbol is `▀`. When the requested area only partially overlaps
/// the target buffer, visible cells crop the full requested resize instead of
/// rescaling the source into the intersection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FrameWidget<'a> {
    data: &'a [u8],
    width: u32,
    height: u32,
}

impl<'a> FrameWidget<'a> {
    /// Validates and borrows an RGB render frame.
    ///
    /// # Errors
    ///
    /// Returns an error for non-RGB variants, zero or unsupported dimensions,
    /// dimension arithmetic overflow, or an incorrect packed byte length.
    pub fn try_new(frame: &'a RenderFrame) -> Result<Self, FrameWidgetError> {
        let RenderFrame::RgbArray {
            data,
            width,
            height,
        } = frame
        else {
            return Err(FrameWidgetError::WrongVariant {
                actual: match frame {
                    RenderFrame::None => "None",
                    RenderFrame::Text(_) => "Text",
                    RenderFrame::RgbArray { .. } => unreachable!(),
                },
            });
        };

        let expected = width
            .checked_mul(*height)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or(FrameWidgetError::DimensionOverflow {
                width: *width,
                height: *height,
            })?;

        if *width == 0 || *height == 0 {
            return Err(FrameWidgetError::ZeroDimensions {
                width: *width,
                height: *height,
            });
        }

        let source_width = *width;
        let source_height = *height;
        let width =
            u32::try_from(source_width).map_err(|_| FrameWidgetError::UnsupportedDimensions {
                width: source_width,
                height: source_height,
            })?;
        let height =
            u32::try_from(source_height).map_err(|_| FrameWidgetError::UnsupportedDimensions {
                width: source_width,
                height: source_height,
            })?;
        if data.len() != expected {
            return Err(FrameWidgetError::LengthMismatch {
                expected,
                actual: data.len(),
            });
        }

        Ok(Self {
            data,
            width,
            height,
        })
    }

    /// Returns the validated source dimensions as `(width, height)`.
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns the validated source width divided by its height.
    #[must_use]
    pub fn aspect_ratio(&self) -> f32 {
        self.width as f32 / self.height as f32
    }
}

impl Widget for &FrameWidget<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.is_empty() {
            return;
        }

        let target_width = u32::from(area.width);
        let Some(target_height) = u32::from(area.height).checked_mul(2) else {
            return;
        };
        let visible = area.intersection(*buf.area());
        if visible.is_empty() {
            return;
        }
        let Some(source) = ImageBuffer::<Rgb<u8>, _>::from_raw(self.width, self.height, self.data)
        else {
            return;
        };

        for y in visible.top()..visible.bottom() {
            let target_upper_y = u32::from(y - area.y) * 2;
            let target_lower_y = target_upper_y + 1;
            let source_upper_y = nearest_source_index(target_upper_y, target_height, self.height);
            let source_lower_y = nearest_source_index(target_lower_y, target_height, self.height);
            for x in visible.left()..visible.right() {
                let target_x = u32::from(x - area.x);
                let source_x = nearest_source_index(target_x, target_width, self.width);
                let upper = source.get_pixel(source_x, source_upper_y).0;
                let lower = source.get_pixel(source_x, source_lower_y).0;
                let cell = &mut buf[(x, y)];
                cell.reset();
                cell.set_symbol("▀")
                    .set_fg(Color::Rgb(upper[0], upper[1], upper[2]))
                    .set_bg(Color::Rgb(lower[0], lower[1], lower[2]));
            }
        }
    }
}

fn nearest_source_index(target: u32, target_len: u32, source_len: u32) -> u32 {
    let numerator = (u64::from(target) * 2 + 1) * u64::from(source_len);
    let denominator = u64::from(target_len) * 2;
    u32::try_from(numerator / denominator)
        .unwrap_or(u32::MAX)
        .min(source_len - 1)
}

/// Validation failure while constructing a [`FrameWidget`].
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum FrameWidgetError {
    /// The supplied frame was not an RGB array.
    #[error("FrameWidget requires RenderFrame::RgbArray, got {actual}")]
    WrongVariant { actual: &'static str },
    /// At least one source dimension was zero.
    #[error("RGB frame dimensions must be non-zero, got {width}x{height}")]
    ZeroDimensions { width: usize, height: usize },
    /// Computing `width * height * 3` overflowed `usize`.
    #[error("RGB frame dimensions overflow packed byte length: {width}x{height}x3")]
    DimensionOverflow { width: usize, height: usize },
    /// The packed data did not contain exactly three bytes per pixel.
    #[error("RGB frame byte length mismatch: expected {expected}, got {actual}")]
    LengthMismatch { expected: usize, actual: usize },
    /// The validated dimensions cannot be represented by the image backend.
    #[error("RGB frame dimensions exceed the supported image size: {width}x{height}")]
    UnsupportedDimensions { width: usize, height: usize },
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui_core::style::Modifier;

    fn rgb(data: Vec<u8>, width: usize, height: usize) -> RenderFrame {
        RenderFrame::RgbArray {
            data,
            width,
            height,
        }
    }

    fn filled_buffer(area: Rect) -> Buffer {
        let mut buffer = Buffer::empty(area);
        for cell in &mut buffer.content {
            cell.set_symbol("x")
                .set_fg(Color::Yellow)
                .set_bg(Color::Blue);
            cell.modifier = Modifier::BOLD;
        }
        buffer
    }

    #[test]
    fn rejects_none_and_text_variants() {
        assert_eq!(
            FrameWidget::try_new(&RenderFrame::None).unwrap_err(),
            FrameWidgetError::WrongVariant { actual: "None" }
        );
        assert_eq!(
            FrameWidget::try_new(&RenderFrame::text("ansi")).unwrap_err(),
            FrameWidgetError::WrongVariant { actual: "Text" }
        );
    }

    #[test]
    fn rejects_zero_dimensions_before_rendering() {
        assert_eq!(
            FrameWidget::try_new(&rgb(Vec::new(), 0, 1)).unwrap_err(),
            FrameWidgetError::ZeroDimensions {
                width: 0,
                height: 1
            }
        );
        assert_eq!(
            FrameWidget::try_new(&rgb(Vec::new(), 1, 0)).unwrap_err(),
            FrameWidgetError::ZeroDimensions {
                width: 1,
                height: 0
            }
        );
    }

    #[test]
    fn rejects_dimension_overflow_and_exact_length_mismatch() {
        assert_eq!(
            FrameWidget::try_new(&rgb(Vec::new(), usize::MAX, 2)).unwrap_err(),
            FrameWidgetError::DimensionOverflow {
                width: usize::MAX,
                height: 2
            }
        );
        assert_eq!(
            FrameWidget::try_new(&rgb(vec![0; 5], 2, 1)).unwrap_err(),
            FrameWidgetError::LengthMismatch {
                expected: 6,
                actual: 5
            }
        );
        assert_eq!(
            FrameWidget::try_new(&rgb(vec![0; 7], 2, 1)).unwrap_err(),
            FrameWidgetError::LengthMismatch {
                expected: 6,
                actual: 7
            }
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn rejects_dimensions_unsupported_by_image_before_length_mismatch() {
        let width = u32::MAX as usize + 1;
        assert_eq!(
            FrameWidget::try_new(&rgb(Vec::new(), width, 1)).unwrap_err(),
            FrameWidgetError::UnsupportedDimensions { width, height: 1 }
        );
    }

    #[test]
    fn preserves_dimensions_and_aspect_ratio() {
        let frame = rgb(vec![0; 6 * 4 * 3], 6, 4);
        let widget = FrameWidget::try_new(&frame).unwrap();
        assert_eq!(widget.dimensions(), (6, 4));
        assert_eq!(widget.aspect_ratio(), 1.5);
    }

    #[test]
    fn renders_exact_half_block_symbols_and_top_bottom_colors() {
        let frame = rgb(
            vec![
                255, 0, 0, // upper left: red
                0, 255, 0, // upper right: green
                0, 0, 255, // lower left: blue
                255, 255, 255, // lower right: white
            ],
            2,
            2,
        );
        let widget = FrameWidget::try_new(&frame).unwrap();
        let area = Rect::new(3, 5, 2, 1);
        let mut buffer = filled_buffer(area);

        (&widget).render(area, &mut buffer);

        assert_eq!(buffer[(3, 5)].symbol(), "▀");
        assert_eq!(buffer[(3, 5)].fg, Color::Rgb(255, 0, 0));
        assert_eq!(buffer[(3, 5)].bg, Color::Rgb(0, 0, 255));
        assert_eq!(buffer[(3, 5)].modifier, Modifier::empty());
        assert_eq!(buffer[(4, 5)].symbol(), "▀");
        assert_eq!(buffer[(4, 5)].fg, Color::Rgb(0, 255, 0));
        assert_eq!(buffer[(4, 5)].bg, Color::Rgb(255, 255, 255));
    }

    #[test]
    fn nearest_resize_is_deterministic_for_tiny_source() {
        let frame = rgb(vec![12, 34, 56], 1, 1);
        let widget = FrameWidget::try_new(&frame).unwrap();
        let area = Rect::new(0, 0, 3, 2);
        let mut buffer = Buffer::empty(area);

        (&widget).render(area, &mut buffer);

        for cell in buffer.content() {
            assert_eq!(cell.symbol(), "▀");
            assert_eq!(cell.fg, Color::Rgb(12, 34, 56));
            assert_eq!(cell.bg, Color::Rgb(12, 34, 56));
        }
    }

    #[test]
    fn nearest_resize_preserves_nonuniform_pixels_when_dimensions_change() {
        let frame = rgb(
            vec![
                255, 0, 0, // upper left: red
                0, 255, 0, // upper right: green
                0, 0, 255, // lower left: blue
                255, 255, 255, // lower right: white
            ],
            2,
            2,
        );
        let widget = FrameWidget::try_new(&frame).unwrap();
        let area = Rect::new(0, 0, 4, 1);
        let mut buffer = Buffer::empty(area);

        (&widget).render(area, &mut buffer);

        let expected = [
            (Color::Rgb(255, 0, 0), Color::Rgb(0, 0, 255)),
            (Color::Rgb(255, 0, 0), Color::Rgb(0, 0, 255)),
            (Color::Rgb(0, 255, 0), Color::Rgb(255, 255, 255)),
            (Color::Rgb(0, 255, 0), Color::Rgb(255, 255, 255)),
        ];
        for (x, (foreground, background)) in expected.into_iter().enumerate() {
            let cell = &buffer[(u16::try_from(x).unwrap(), 0)];
            assert_eq!(cell.symbol(), "▀");
            assert_eq!(cell.fg, foreground);
            assert_eq!(cell.bg, background);
        }
    }

    #[test]
    fn zero_target_is_a_no_op_on_reused_buffer() {
        let frame = rgb(vec![1, 2, 3], 1, 1);
        let widget = FrameWidget::try_new(&frame).unwrap();
        let area = Rect::new(4, 6, 3, 2);
        let before = filled_buffer(area);
        let mut after = before.clone();

        (&widget).render(Rect::new(5, 7, 0, 1), &mut after);
        (&widget).render(Rect::new(5, 7, 1, 0), &mut after);

        assert_eq!(after, before);
    }

    #[test]
    fn respects_offsets_and_only_resets_the_intersection() {
        let frame = rgb(vec![10, 20, 30], 1, 1);
        let widget = FrameWidget::try_new(&frame).unwrap();
        let buffer_area = Rect::new(10, 20, 3, 2);
        let mut buffer = filled_buffer(buffer_area);

        (&widget).render(Rect::new(11, 21, 4, 3), &mut buffer);

        for y in buffer_area.top()..buffer_area.bottom() {
            for x in buffer_area.left()..buffer_area.right() {
                let cell = &buffer[(x, y)];
                if y == 21 && x >= 11 {
                    assert_eq!(cell.symbol(), "▀");
                    assert_eq!(cell.fg, Color::Rgb(10, 20, 30));
                    assert_eq!(cell.bg, Color::Rgb(10, 20, 30));
                    assert_eq!(cell.modifier, Modifier::empty());
                } else {
                    assert_eq!(cell.symbol(), "x");
                    assert_eq!(cell.fg, Color::Yellow);
                    assert_eq!(cell.bg, Color::Blue);
                    assert!(cell.modifier.contains(Modifier::BOLD));
                }
            }
        }
    }

    #[test]
    fn partial_overlap_crops_the_full_requested_resize() {
        let frame = rgb(
            [10_u8, 20, 30, 40, 50, 60, 70, 80]
                .into_iter()
                .flat_map(|red| [red, 0, 0])
                .collect(),
            2,
            4,
        );
        let widget = FrameWidget::try_new(&frame).unwrap();
        let requested = Rect::new(0, 0, 2, 2);
        let mut buffer = Buffer::empty(Rect::new(1, 1, 1, 1));

        (&widget).render(requested, &mut buffer);

        assert_eq!(buffer[(1, 1)].symbol(), "▀");
        assert_eq!(buffer[(1, 1)].fg, Color::Rgb(60, 0, 0));
        assert_eq!(buffer[(1, 1)].bg, Color::Rgb(80, 0, 0));
    }

    #[test]
    fn extreme_requested_area_is_sampled_without_full_resize() {
        let frame = rgb(vec![90, 80, 70], 1, 1);
        let widget = FrameWidget::try_new(&frame).unwrap();
        let area = Rect::new(7, 9, 1, 1);
        let mut buffer = Buffer::empty(area);

        (&widget).render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut buffer);

        assert_eq!(buffer[(7, 9)].symbol(), "▀");
        assert_eq!(buffer[(7, 9)].fg, Color::Rgb(90, 80, 70));
        assert_eq!(buffer[(7, 9)].bg, Color::Rgb(90, 80, 70));
    }
}
