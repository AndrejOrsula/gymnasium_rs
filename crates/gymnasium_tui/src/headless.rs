//! Deterministic headless text-grid rendering for CLI output and fixtures.

use ratatui_core::buffer::{Buffer, CellWidth};
use ratatui_core::layout::Rect;
use ratatui_core::style::{Color, Modifier, Style};
use ratatui_core::widgets::Widget;
use ratatui_widgets::block::Block;
use ratatui_widgets::borders::Borders;
use ratatui_widgets::paragraph::Paragraph;

use crate::{EnvGrid, grid};

/// Borrowed text tile rendered by [`render_text_grid`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HeadlessTextTile<'text> {
    /// Tile title rendered in its border.
    pub title: &'text str,
    /// Tile body text rendered in its content area.
    pub text: &'text str,
    /// Whether the renderer applies the focused tile style.
    pub focused: bool,
}

impl<'text> HeadlessTextTile<'text> {
    /// Creates a tile with focus styling disabled.
    #[must_use]
    pub const fn new(title: &'text str, text: &'text str) -> Self {
        Self {
            title,
            text,
            focused: false,
        }
    }

    /// Sets whether the renderer applies focus styling to this tile.
    #[must_use]
    pub const fn focused(mut self, focused: bool) -> Self {
        self.focused = focused;
        self
    }
}

/// Renders the legacy text-grid geometry and returns its trimmed UTF-8 frame.
///
/// This intentionally preserves the pre-migration CLI byte contract while the
/// interactive viewer moves to the richer aspect-aware grid.
#[must_use]
pub fn render_text_grid(tiles: &[HeadlessTextTile<'_>], width: u16, height: u16) -> String {
    let area = Rect::new(0, 0, width, height);
    let mut buffer = Buffer::empty(area);
    render_legacy_grid(tiles, area, &mut buffer);
    buffer_to_string(&buffer)
}

/// Renders a borrowed environment grid into deterministic trimmed UTF-8 text.
#[must_use]
pub fn render_env_grid(grid: &EnvGrid<'_>, width: u16, height: u16) -> String {
    let area = Rect::new(0, 0, width, height);
    let mut buffer = Buffer::empty(area);
    grid.render(area, &mut buffer);
    buffer_to_string(&buffer)
}

/// Converts a Ratatui buffer to newline-terminated, right-trimmed text.
/// Hidden continuation cells after wide glyphs are omitted.
#[must_use]
pub fn buffer_to_string(buffer: &Buffer) -> String {
    let area = *buffer.area();
    let mut lines = Vec::with_capacity(usize::from(area.height));

    for y in area.top()..area.bottom() {
        let mut line = String::new();
        let mut continuation_cells = 0;
        for x in area.left()..area.right() {
            if continuation_cells > 0 {
                continuation_cells -= 1;
                continue;
            }
            let symbol = buffer.cell((x, y)).map_or(" ", |cell| cell.symbol());
            line.push_str(symbol);
            // A single byte already occupies this cell, including low-level
            // control symbols that this serializer has always left unchanged.
            continuation_cells = if symbol.len() == 1 {
                0
            } else {
                symbol.cell_width().saturating_sub(1)
            };
        }
        lines.push(line.trim_end().to_string());
    }

    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    format!("{}\n", lines.join("\n"))
}

fn render_legacy_grid(tiles: &[HeadlessTextTile<'_>], area: Rect, buf: &mut Buffer) {
    if tiles.is_empty() || area.is_empty() {
        return;
    }

    let columns = grid::ceil_sqrt(tiles.len())
        .min(usize::from(u16::MAX))
        .max(1);
    let rows = tiles.len().div_ceil(columns);
    let columns_u16 = u16::try_from(columns).unwrap_or(u16::MAX);
    let rows_u16 = u16::try_from(rows).unwrap_or(u16::MAX);
    let cell_width = (area.width / columns_u16).max(1);
    let cell_height = (area.height / rows_u16).max(1);

    for (index, tile) in tiles.iter().enumerate() {
        let column = index % columns;
        let row = index / columns;
        let Ok(column) = u16::try_from(column) else {
            break;
        };
        let Ok(row) = u16::try_from(row) else {
            break;
        };
        let x_offset = column.saturating_mul(cell_width);
        let y_offset = row.saturating_mul(cell_height);
        let x = area.x.saturating_add(x_offset);
        let y = area.y.saturating_add(y_offset);
        let tile_width = if column.saturating_add(1) == columns_u16 {
            area.width.saturating_sub(x_offset)
        } else {
            cell_width.min(area.width.saturating_sub(x_offset))
        };
        let tile_height = if row.saturating_add(1) == rows_u16 {
            area.height.saturating_sub(y_offset)
        } else {
            cell_height.min(area.height.saturating_sub(y_offset))
        };
        let tile_area = Rect::new(x, y, tile_width, tile_height).intersection(*buf.area());
        if tile_area.is_empty() {
            continue;
        }

        let style = if tile.focused {
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        Paragraph::new(tile.text)
            .block(
                Block::default()
                    .title(tile.title)
                    .borders(Borders::ALL)
                    .border_style(style),
            )
            .render(tile_area, buf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EnvTile;

    #[test]
    fn headless_text_grid_preserves_legacy_sqrt_geometry() {
        let tiles = [
            HeadlessTextTile::new("zero", "0"),
            HeadlessTextTile::new("one", "1").focused(true),
            HeadlessTextTile::new("two", "2"),
            HeadlessTextTile::new("three", "3"),
        ];
        let frame = render_text_grid(&tiles, 20, 8);

        assert_eq!(frame.lines().count(), 8);
        assert!(
            frame
                .lines()
                .next()
                .expect("frame has a first rendered line")
                .contains("zero")
        );
        assert!(
            frame
                .lines()
                .next()
                .expect("frame has a first rendered line")
                .contains("one")
        );
        assert!(
            frame
                .lines()
                .nth(4)
                .expect("frame has a fifth rendered line")
                .contains("two")
        );
    }

    #[test]
    fn five_tile_headless_grid_keeps_legacy_three_by_two_geometry() {
        let tiles = [
            HeadlessTextTile::new("zero", "0"),
            HeadlessTextTile::new("one", "1"),
            HeadlessTextTile::new("two", "2"),
            HeadlessTextTile::new("three", "3"),
            HeadlessTextTile::new("four", "4"),
        ];
        let frame = render_text_grid(&tiles, 30, 8);
        let lines = frame.lines().collect::<Vec<_>>();

        assert!(lines[0].contains("zero"));
        assert!(lines[0].contains("one"));
        assert!(lines[0].contains("two"));
        assert!(lines[4].contains("three"));
        assert!(lines[4].contains("four"));
    }

    #[test]
    fn headless_buffer_conversion_handles_zero_and_trailing_space() {
        assert_eq!(render_text_grid(&[], 0, 0), "\n");

        let mut buffer = Buffer::empty(Rect::new(0, 0, 4, 2));
        buffer[(0, 0)].set_symbol("x");
        assert_eq!(buffer_to_string(&buffer), "x\n");

        buffer[(0, 0)].set_symbol("\u{1b}");
        buffer[(1, 0)].set_symbol("x");
        assert_eq!(buffer_to_string(&buffer), "\u{1b}x\n");
    }

    #[test]
    fn headless_export_preserves_unicode_display_columns() {
        for text in ["A中e\u{301}界Z", "ｶﾞa", "👩‍💻x"] {
            let area = Rect::new(7, 9, 10, 2);
            let mut buffer = Buffer::empty(area);
            buffer.set_stringn(
                area.x,
                area.y,
                text,
                usize::from(area.width),
                Style::default(),
            );
            buffer.set_stringn(area.x, area.y + 1, "ab界", 3, Style::default());
            assert_eq!(buffer_to_string(&buffer), format!("{text}\nab\n"));
        }
    }

    #[test]
    fn borrowed_grid_handles_zero_and_tiny_areas() {
        let tiles = [EnvTile::text("tile", "value")];
        let grid = EnvGrid::new(&tiles);

        assert_eq!(render_env_grid(&grid, 0, 0), "\n");
        assert_eq!(render_env_grid(&grid, 1, 1).lines().count(), 1);
    }

    #[test]
    fn borrowed_grid_can_be_reused_deterministically() {
        let tiles = [
            EnvTile::text("zero", "first"),
            EnvTile::text("one", "second").focused(true),
        ];
        let grid = EnvGrid::new(&tiles);

        let first = render_env_grid(&grid, 24, 6);
        let second = render_env_grid(&grid, 24, 6);

        assert_eq!(first, second);
        assert_eq!(grid.tiles(), &tiles);
    }

    #[test]
    fn legacy_grid_assigns_non_divisible_width_remainder_to_last_column() {
        let tiles = [
            HeadlessTextTile::new("zero", "0"),
            HeadlessTextTile::new("one", "1"),
            HeadlessTextTile::new("two", "2"),
            HeadlessTextTile::new("three", "3"),
            HeadlessTextTile::new("four", "4"),
        ];
        let frame = render_text_grid(&tiles, 80, 8);
        let top = frame
            .lines()
            .next()
            .expect("nonempty rendered frame has a top line")
            .chars()
            .collect::<Vec<_>>();

        assert_eq!(top.len(), 80);
        assert_eq!((top[25], top[26]), ('┐', '┌'));
        assert_eq!((top[51], top[52]), ('┐', '┌'));
        assert_eq!(top[79], '┐');
    }
}
