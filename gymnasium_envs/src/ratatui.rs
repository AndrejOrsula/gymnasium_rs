use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Color, Modifier, Style},
    widgets::{Block, Borders, Paragraph, Widget},
};

#[cfg(feature = "ndarray")]
use crate::NativeTextFrame;

/// A focused environment tile for terminal viewers.
#[derive(Clone, Debug)]
pub struct EnvTile<'a> {
    pub title: &'a str,
    pub text: &'a str,
    pub focused: bool,
}

impl<'a> EnvTile<'a> {
    #[must_use]
    pub const fn new(title: &'a str, text: &'a str) -> Self {
        Self {
            title,
            text,
            focused: false,
        }
    }

    #[must_use]
    pub const fn focused(mut self, focused: bool) -> Self {
        self.focused = focused;
        self
    }
}

impl Widget for EnvTile<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let style = if self.focused {
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        Paragraph::new(self.text)
            .block(
                Block::default()
                    .title(self.title)
                    .borders(Borders::ALL)
                    .border_style(style),
            )
            .render(area, buf);
    }
}

/// A compact grid widget that can display multiple environment text frames.
#[derive(Clone, Debug)]
pub struct EnvGrid<'a> {
    tiles: Vec<EnvTile<'a>>,
    focused_index: Option<usize>,
}

impl<'a> EnvGrid<'a> {
    #[must_use]
    pub fn new(tiles: impl IntoIterator<Item = EnvTile<'a>>) -> Self {
        Self {
            tiles: tiles.into_iter().collect(),
            focused_index: None,
        }
    }

    #[cfg(feature = "ndarray")]
    #[must_use]
    pub fn from_native_text_frames(frames: &'a [NativeTextFrame]) -> Self {
        Self::new(
            frames
                .iter()
                .map(|frame| EnvTile::new(frame.title(), frame.text()).focused(frame.focused())),
        )
    }

    #[must_use]
    pub const fn focused_index(mut self, index: Option<usize>) -> Self {
        self.focused_index = index;
        self
    }
}

impl Widget for EnvGrid<'_> {
    fn render(mut self, area: Rect, buf: &mut Buffer) {
        if self.tiles.is_empty() || area.width == 0 || area.height == 0 {
            return;
        }

        let columns = (self.tiles.len() as f64).sqrt().ceil() as u16;
        let rows = (self.tiles.len() as u16).div_ceil(columns);
        let cell_width = (area.width / columns).max(1);
        let cell_height = (area.height / rows).max(1);

        for (index, mut tile) in self.tiles.drain(..).enumerate() {
            let column = index as u16 % columns;
            let row = index as u16 / columns;
            let x = area.x + column * cell_width;
            let y = area.y + row * cell_height;
            let width = if column + 1 == columns {
                area.width.saturating_sub(column * cell_width)
            } else {
                cell_width
            };
            let height = if row + 1 == rows {
                area.height.saturating_sub(row * cell_height)
            } else {
                cell_height
            };

            tile.focused = self.focused_index == Some(index) || tile.focused;
            tile.render(Rect::new(x, y, width, height), buf);
        }
    }
}
