//! Backend-independent Ratatui primitives used by terminal-runner app
//! implementations.
//!
//! This intentional re-export lets downstream renderers implement the runner
//! contract without depending directly on Ratatui or relying on transitive
//! dependencies.

pub use ratatui_core::buffer::{Buffer, Cell};
pub use ratatui_core::layout::Rect;
pub use ratatui_core::widgets::Widget;

/// Resets every cell of `area` that lies inside `buf` to a blank default cell.
///
/// Widgets that own an area clear it first, so a reused buffer never shows
/// glyphs or styles from a previous frame through cells the new frame skips.
/// The area is clipped to the buffer, so callers may pass any rectangle.
pub fn clear_area(area: Rect, buf: &mut Buffer) {
    let area = area.intersection(*buf.area());
    for y in area.top()..area.bottom() {
        for x in area.left()..area.right() {
            buf[(x, y)].reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use ratatui_core::style::{Color, Style};

    use super::*;

    #[test]
    fn clear_area_resets_only_the_buffer_part_of_the_area() {
        let mut buf = Buffer::with_lines(["abc", "def"]);
        buf.set_style(*buf.area(), Style::new().bg(Color::Red));

        clear_area(Rect::new(1, 1, 10, 10), &mut buf);

        let mut expected = Buffer::with_lines(["abc", "d  "]);
        expected.set_style(Rect::new(0, 0, 3, 1), Style::new().bg(Color::Red));
        expected.set_style(Rect::new(0, 1, 1, 1), Style::new().bg(Color::Red));
        assert_eq!(buf, expected);
    }
}
