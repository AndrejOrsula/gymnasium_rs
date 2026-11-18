use crate::formatting;
use gymnasium_tui::rendering::{Buffer, Rect};

pub(super) use gymnasium_tui::rendering::clear_area;

pub(super) fn content_below(area: Rect, lines: u16) -> Rect {
    let skipped = lines.min(area.height);
    Rect::new(
        area.x,
        area.y.saturating_add(skipped),
        area.width,
        area.height.saturating_sub(skipped),
    )
}

pub(super) fn write_line(buffer: &mut Buffer, area: Rect, row: u16, text: &str) {
    let area = area.intersection(*buffer.area());
    if row >= area.height {
        return;
    }
    let y = area.y.saturating_add(row);
    let text = formatting::escape_terminal_text(text);
    buffer.set_line(area.x, y, &text.as_str().into(), area.width);
}

#[cfg(test)]
mod tests {
    use super::*;
    use gymnasium_tui::headless;

    #[test]
    fn watch_header_preserves_graphemes_and_wide_cell_boundaries() {
        let area = Rect::new(5, 7, 10, 2);
        let mut buffer = Buffer::empty(area);
        write_line(&mut buffer, area, 0, "A中e\u{301}界Z");
        assert_eq!(buffer[(5, 7)].symbol(), "A");
        assert_eq!(buffer[(6, 7)].symbol(), "中");
        assert_eq!(buffer[(7, 7)].symbol(), " ");
        assert_eq!(buffer[(8, 7)].symbol(), "e\u{301}");
        assert_eq!(buffer[(9, 7)].symbol(), "界");
        assert_eq!(buffer[(10, 7)].symbol(), " ");
        assert_eq!(buffer[(11, 7)].symbol(), "Z");
        write_line(&mut buffer, Rect::new(5, 8, 3, 1), 0, "ab界");
        assert_eq!(buffer[(5, 8)].symbol(), "a");
        assert_eq!(buffer[(6, 8)].symbol(), "b");
        assert_eq!(buffer[(7, 8)].symbol(), " ");
        assert_eq!(buffer[(8, 8)].symbol(), " ");
        outln!(
            "CAPTURE unicode_header\n{}END_CAPTURE",
            headless::buffer_to_string(&buffer)
        );
    }
}
