//! Deterministic, aspect-aware layout for borrowed environment tiles.

use core::cmp::Ordering;

use ratatui_core::{buffer::Buffer, layout::Rect, widgets::Widget};

use crate::{ColorMode, EnvTile, PixelMode, rendering::clear_area, tile::tile_content_area};

/// A reusable grid of borrowed environment tiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnvGrid<'a> {
    tiles: &'a [EnvTile<'a>],
    focused_index: Option<usize>,
    zoom_to_focused: bool,
    pixel_mode: Option<PixelMode>,
    color_mode: Option<ColorMode>,
}

impl<'a> EnvGrid<'a> {
    /// Borrows tiles for deterministic, allocation-free repeated rendering.
    #[must_use]
    pub const fn new(tiles: &'a [EnvTile<'a>]) -> Self {
        Self {
            tiles,
            focused_index: None,
            zoom_to_focused: false,
            pixel_mode: None,
            color_mode: None,
        }
    }

    /// Selects the tile that receives focus styling.
    ///
    /// An index outside the tile collection selects nothing. If zoom is also
    /// enabled, that invalid selection falls back to the complete grid.
    #[must_use]
    pub const fn focused_index(mut self, index: Option<usize>) -> Self {
        self.focused_index = index;
        self
    }

    /// Enables or disables rendering only the valid focused tile.
    #[must_use]
    pub const fn zoom_to_focused(mut self, enabled: bool) -> Self {
        self.zoom_to_focused = enabled;
        self
    }

    /// Overrides pixel rendering for every scene, frame and image tile in this grid.
    #[must_use]
    pub const fn pixel_mode(mut self, mode: PixelMode) -> Self {
        self.pixel_mode = Some(mode);
        self
    }

    /// Overrides color representation for every scene, frame and image tile in this grid.
    #[must_use]
    pub const fn color_mode(mut self, mode: ColorMode) -> Self {
        self.color_mode = Some(mode);
        self
    }

    /// Returns all tiles without consuming them.
    #[must_use]
    pub fn tiles(&self) -> &[EnvTile<'a>] {
        self.tiles
    }

    /// Returns the requested focused index, including an invalid request.
    #[must_use]
    pub const fn requested_focus(&self) -> Option<usize> {
        self.focused_index
    }

    /// Reports whether zoom-to-focused was requested.
    #[must_use]
    pub const fn is_zoom_to_focused(&self) -> bool {
        self.zoom_to_focused
    }

    fn effective_focus(&self) -> Option<usize> {
        match self.focused_index {
            Some(index) => (index < self.tiles.len()).then_some(index),
            None => self.tiles.iter().position(EnvTile::is_focused),
        }
    }
}

impl Widget for &EnvGrid<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let area = area.intersection(*buf.area());
        if area.is_empty() {
            return;
        }
        clear_area(area, buf);

        let effective_focus = self.effective_focus();
        if self.zoom_to_focused
            && let Some(index) = effective_focus
        {
            self.tiles[index].render_with_image_options(
                area,
                buf,
                true,
                self.pixel_mode,
                self.color_mode,
            );
            return;
        }

        let visible = visible_range(self.tiles.len(), area, effective_focus);
        let visible_tiles = &self.tiles[visible.clone()];
        let Some(shape) = choose_layout(visible_tiles, area) else {
            return;
        };
        for (visible_index, tile) in visible_tiles.iter().enumerate() {
            let index = visible.start.saturating_add(visible_index);
            let column = visible_index % shape.columns;
            let row = visible_index / shape.columns;
            let tile_area = grid_cell(area, shape, column, row);
            if tile_area.is_empty() {
                continue;
            }
            let focused = match self.focused_index {
                Some(_) => effective_focus == Some(index),
                None => tile.is_focused(),
            };
            tile.render_with_image_options(
                tile_area,
                buf,
                focused,
                self.pixel_mode,
                self.color_mode,
            );
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct GridShape {
    columns: usize,
    rows: usize,
}

fn choose_layout(tiles: &[EnvTile<'_>], area: Rect) -> Option<GridShape> {
    let tile_count = tiles.len();
    if tile_count == 0 {
        return None;
    }

    let raw_baseline_columns = ceil_sqrt(tile_count);
    if area.is_empty() {
        return Some(GridShape {
            columns: raw_baseline_columns,
            rows: tile_count.div_ceil(raw_baseline_columns),
        });
    }

    let max_columns = tile_count.min(usize::from(area.width));
    let min_columns = tile_count
        .div_ceil(usize::from(area.height))
        .min(max_columns);
    let baseline_columns = raw_baseline_columns.clamp(min_columns, max_columns);
    let baseline = GridShape {
        columns: baseline_columns,
        rows: tile_count.div_ceil(baseline_columns),
    };

    if !tiles
        .iter()
        .any(|tile| tile.content().scene_aspect_ratio().is_some())
    {
        return Some(baseline);
    }
    let mut best = baseline;
    let mut best_score = layout_aspect_error(area, baseline, tiles);

    // Normal terminal widths are searched globally. Extreme synthetic widths
    // use a bounded coarse pass followed by exhaustive local refinement.
    const EXHAUSTIVE_CANDIDATE_SPAN: usize = 4_096;
    let candidate_span = max_columns.saturating_sub(min_columns);
    if candidate_span <= EXHAUSTIVE_CANDIDATE_SPAN {
        for columns in min_columns..=max_columns {
            consider_layout(
                area,
                tiles,
                tile_count,
                columns,
                baseline_columns,
                &mut best,
                &mut best_score,
            );
        }
    } else {
        let candidate_step = candidate_span.div_ceil(256).max(1);
        let mut columns = min_columns;
        loop {
            consider_layout(
                area,
                tiles,
                tile_count,
                columns,
                baseline_columns,
                &mut best,
                &mut best_score,
            );
            if columns == max_columns {
                break;
            }
            columns = columns.saturating_add(candidate_step).min(max_columns);
        }

        let coarse_best = best.columns;
        let local_start = coarse_best.saturating_sub(candidate_step).max(min_columns);
        let local_end = coarse_best.saturating_add(candidate_step).min(max_columns);
        for columns in local_start..=local_end {
            consider_layout(
                area,
                tiles,
                tile_count,
                columns,
                baseline_columns,
                &mut best,
                &mut best_score,
            );
        }
    }
    Some(best)
}

fn consider_layout(
    area: Rect,
    tiles: &[EnvTile<'_>],
    tile_count: usize,
    columns: usize,
    baseline_columns: usize,
    best: &mut GridShape,
    best_score: &mut f64,
) {
    let candidate = GridShape {
        columns,
        rows: tile_count.div_ceil(columns),
    };
    let score = layout_aspect_error(area, candidate, tiles);
    let closer_to_baseline =
        columns.abs_diff(baseline_columns) < best.columns.abs_diff(baseline_columns);
    if score.total_cmp(best_score) == Ordering::Less
        || (score.total_cmp(best_score) == Ordering::Equal
            && (closer_to_baseline
                || (columns.abs_diff(baseline_columns) == best.columns.abs_diff(baseline_columns)
                    && columns < best.columns)))
    {
        *best = candidate;
        *best_score = score;
    }
}

fn visible_range(
    tile_count: usize,
    area: Rect,
    focused_index: Option<usize>,
) -> core::ops::Range<usize> {
    let capacity = usize::from(area.width)
        .saturating_mul(usize::from(area.height))
        .max(1);
    let visible_count = tile_count.min(capacity);
    if visible_count == 0 {
        return 0..0;
    }

    let last_start = tile_count.saturating_sub(visible_count);
    let start = focused_index
        .filter(|&index| index < tile_count)
        .map_or(0, |index| {
            (index / visible_count)
                .saturating_mul(visible_count)
                .min(last_start)
        });
    start..start.saturating_add(visible_count).min(tile_count)
}

fn layout_aspect_error(area: Rect, shape: GridShape, tiles: &[EnvTile<'_>]) -> f64 {
    const UNUSABLE_CONTENT_PENALTY: f64 = 1_000_000.0;

    let mut total = 0.0;
    let mut scene_count = 0_u32;
    for (index, tile) in tiles.iter().enumerate() {
        let Some(aspect) = tile.content().scene_aspect_ratio() else {
            continue;
        };
        let aspect = if aspect.is_finite() && aspect > 0.0 {
            f64::from(aspect)
        } else {
            1.0
        };
        let cell = grid_cell(area, shape, index % shape.columns, index / shape.columns);
        let content = tile_content_area(cell, tile.tile_status().is_some());
        let content_width = content.width;
        let content_height = content.height;
        total += if content_width == 0 || content_height == 0 {
            UNUSABLE_CONTENT_PENALTY
                + f64::from(2_u16.saturating_sub(content_width))
                + f64::from(1_u16.saturating_sub(content_height))
        } else {
            let content_aspect = f64::from(content_width) / f64::from(content_height);
            (content_aspect / (2.0 * aspect)).ln().abs()
        };
        scene_count = scene_count.saturating_add(1);
    }
    total / f64::from(scene_count.max(1))
}

fn ceil_sqrt(value: usize) -> usize {
    if value <= 1 {
        return value;
    }

    let mut low = 1;
    let mut high = value;
    while low < high {
        let middle = low + (high - low) / 2;
        if middle >= value.div_ceil(middle) {
            high = middle;
        } else {
            low = middle.saturating_add(1);
        }
    }
    low
}

fn grid_cell(area: Rect, shape: GridShape, column: usize, row: usize) -> Rect {
    let left = partition_offset(area.width, column, shape.columns);
    let right = partition_offset(area.width, column.saturating_add(1), shape.columns);
    let top = partition_offset(area.height, row, shape.rows);
    let bottom = partition_offset(area.height, row.saturating_add(1), shape.rows);

    Rect::new(
        area.x.saturating_add(left),
        area.y.saturating_add(top),
        right.saturating_sub(left),
        bottom.saturating_sub(top),
    )
}

fn partition_offset(total: u16, index: usize, parts: usize) -> u16 {
    if parts == 0 {
        return 0;
    }
    let bounded_index = index.min(parts);
    let index = u128::try_from(bounded_index).unwrap_or(u128::MAX);
    let parts = u128::try_from(parts).unwrap_or(u128::MAX);
    let offset = u128::from(total).saturating_mul(index) / parts;
    u16::try_from(offset).unwrap_or(total).min(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TileStatus;
    use gymnasium::{Primitive, Scene};
    use ratatui_core::style::{Color, Modifier, Style};

    fn scene(aspect_ratio: f32, color: [u8; 4]) -> Scene {
        Scene {
            primitives: vec![
                Primitive::Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1.4,
                    height: 0.7,
                    color,
                },
                Primitive::Circle {
                    x: 0.0,
                    y: 0.0,
                    radius: 0.2,
                    color: [255, 255, 255, 255],
                },
            ],
            aspect_ratio,
        }
    }

    fn render(grid: &EnvGrid<'_>, width: u16, height: u16) -> Buffer {
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        grid.render(area, &mut buffer);
        buffer
    }

    fn glyphs(buffer: &Buffer) -> String {
        let area = *buffer.area();
        let mut output = String::new();
        for y in area.top()..area.bottom() {
            if y != area.top() {
                output.push('\n');
            }
            let mut line = String::new();
            for x in area.left()..area.right() {
                line.push_str(buffer[(x, y)].symbol());
            }
            // Repository hooks strip trailing whitespace from committed
            // snapshots, so rendered lines must be compared without padding.
            output.push_str(line.trim_end());
        }
        output
    }

    #[test]
    fn grid_snapshots_cover_text_scene_mixed_focus_and_zoom() {
        let wide = scene(2.0, [255, 0, 0, 255]);
        let square = scene(1.0, [0, 255, 0, 255]);
        let tall = scene(0.5, [0, 0, 255, 255]);

        let text_tiles = [
            EnvTile::text("CartPole", "x=0.10 theta=-0.02"),
            EnvTile::text("MountainCar", "position=-0.50 velocity=0.01"),
            EnvTile::text("Acrobot", "angles=[0.1, -0.2]"),
            EnvTile::text("worker-3", "reset pending")
                .status(TileStatus::new(1.0, 12, 9.5, false, true)),
        ];
        let text = EnvGrid::new(&text_tiles);
        insta::assert_snapshot!("text_grid", glyphs(&render(&text, 64, 12)));

        let scene_tiles = [
            EnvTile::scene("wide", &wide),
            EnvTile::scene("square", &square),
            EnvTile::scene("tall", &tall),
        ];
        let scenes = EnvGrid::new(&scene_tiles);
        insta::assert_snapshot!("scene_grid", glyphs(&render(&scenes, 60, 12)));

        let mixed_tiles = [
            EnvTile::text("text-a", "observation A"),
            EnvTile::scene("scene", &square),
            EnvTile::text("text-b", "observation B"),
        ];
        let mixed = EnvGrid::new(&mixed_tiles);
        insta::assert_snapshot!("mixed_grid", glyphs(&render(&mixed, 60, 12)));

        let focused_tiles = [
            EnvTile::text("zero", "0"),
            EnvTile::scene("one", &wide),
            EnvTile::text("two", "2"),
            EnvTile::scene("three", &square),
        ];
        let focused = EnvGrid::new(&focused_tiles).focused_index(Some(1));
        insta::assert_snapshot!("focused_grid", glyphs(&render(&focused, 64, 12)));

        let zoomed = focused.zoom_to_focused(true);
        insta::assert_snapshot!("zoomed_grid", glyphs(&render(&zoomed, 64, 12)));
    }

    #[test]
    fn grid_repeated_render_is_equal_and_does_not_consume_tiles() {
        let tiles = [
            EnvTile::text("one", "first"),
            EnvTile::text("two", "second"),
            EnvTile::text("three", "third"),
        ];
        let grid = EnvGrid::new(&tiles);
        let first = render(&grid, 30, 8);
        let second = render(&grid, 30, 8);

        assert_eq!(first, second);
        assert_eq!(grid.tiles().len(), 3);

        let area = Rect::new(0, 0, 30, 8);
        let mut reused = Buffer::empty(area);
        for cell in &mut reused.content {
            cell.set_symbol("X");
            cell.set_style(
                Style::default()
                    .fg(Color::Magenta)
                    .add_modifier(Modifier::BOLD),
            );
        }
        grid.render(area, &mut reused);
        assert_eq!(reused, first);
    }

    #[test]
    fn grid_invalid_focus_and_invalid_zoom_fall_back_to_full_grid() {
        let intrinsic_tiles = [
            EnvTile::text("one", "1").focused(true),
            EnvTile::text("two", "2"),
            EnvTile::text("three", "3"),
        ];
        let unfocused_tiles = [
            EnvTile::text("one", "1"),
            EnvTile::text("two", "2"),
            EnvTile::text("three", "3"),
        ];
        let baseline = EnvGrid::new(&unfocused_tiles);
        let invalid = EnvGrid::new(&intrinsic_tiles)
            .focused_index(Some(usize::MAX))
            .zoom_to_focused(true);

        assert_eq!(render(&baseline, 30, 8), render(&invalid, 30, 8));
        assert_eq!(invalid.requested_focus(), Some(usize::MAX));
    }

    #[test]
    fn grid_zoom_without_explicit_focus_uses_first_intrinsic_focus() {
        let tiles = [
            EnvTile::text("zero", "0"),
            EnvTile::text("one", "1").focused(true),
            EnvTile::text("two", "2").focused(true),
        ];
        let zoomed = EnvGrid::new(&tiles).zoom_to_focused(true);
        let actual = render(&zoomed, 30, 6);

        let area = Rect::new(0, 0, 30, 6);
        let mut expected = Buffer::empty(area);
        EnvTile::text("one", "1")
            .focused(true)
            .render(area, &mut expected);
        assert_eq!(actual, expected);
    }

    #[test]
    fn grid_explicit_focus_overrides_intrinsic_focus_without_mutating_tiles() {
        let tiles = [
            EnvTile::text("zero", "0").focused(true),
            EnvTile::text("one", "1"),
            EnvTile::text("two", "2").focused(true),
        ];

        let intrinsic = render(&EnvGrid::new(&tiles), 30, 8);
        assert_eq!(intrinsic[(0, 0)].fg, Color::Yellow);
        assert_eq!(intrinsic[(15, 0)].fg, Color::Reset);
        assert_eq!(intrinsic[(0, 4)].fg, Color::Yellow);

        let explicit = render(&EnvGrid::new(&tiles).focused_index(Some(1)), 30, 8);
        assert_eq!(explicit[(0, 0)].fg, Color::Reset);
        assert_eq!(explicit[(15, 0)].fg, Color::Yellow);
        assert_eq!(explicit[(0, 4)].fg, Color::Reset);
        assert!(explicit[(15, 0)].modifier.contains(Modifier::BOLD));

        let invalid = render(&EnvGrid::new(&tiles).focused_index(Some(usize::MAX)), 30, 8);
        assert_eq!(invalid[(0, 0)].fg, Color::Reset);
        assert_eq!(invalid[(15, 0)].fg, Color::Reset);
        assert_eq!(invalid[(0, 4)].fg, Color::Reset);
        assert!(tiles[0].is_focused());
        assert!(tiles[2].is_focused());
    }

    #[test]
    fn grid_empty_zero_tiny_partial_and_overfull_areas_do_not_panic() {
        let empty_tiles: [EnvTile<'_>; 0] = [];
        let empty = EnvGrid::new(&empty_tiles);
        let area = Rect::new(4, 5, 2, 2);
        let mut empty_buffer = Buffer::empty(area);
        empty.render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut empty_buffer);
        assert!(
            empty_buffer
                .content()
                .iter()
                .all(|cell| cell.symbol() == " ")
        );

        let one_tile = [EnvTile::text("one", "content")];
        let one = EnvGrid::new(&one_tile);
        let mut zero = Buffer::empty(Rect::new(0, 0, 0, 0));
        one.render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut zero);

        let mut tiny = Buffer::empty(Rect::new(7, 9, 1, 1));
        one.render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut tiny);
        assert_eq!(tiny.content().len(), 1);

        let mut partial = Buffer::empty(Rect::new(100, 200, 3, 2));
        one.render(Rect::new(101, 199, u16::MAX, 3), &mut partial);
        assert_eq!(partial.content().len(), 6);

        let many = (0..128)
            .map(|_| EnvTile::text("tile", "x"))
            .collect::<Vec<_>>();
        let many = EnvGrid::new(&many).focused_index(Some(127));
        let mut single_cell = Buffer::empty(Rect::new(0, 0, 1, 1));
        many.render(*single_cell.area(), &mut single_cell);
        assert_eq!(single_cell.content().len(), 1);
        assert_eq!(single_cell[(0, 0)].fg, Color::Yellow);
        assert!(single_cell[(0, 0)].modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn grid_layout_helpers_are_checked_and_deterministic() {
        assert_eq!(ceil_sqrt(0), 0);
        assert_eq!(ceil_sqrt(1), 1);
        assert_eq!(ceil_sqrt(2), 2);
        assert_eq!(ceil_sqrt(4), 2);
        assert_eq!(ceil_sqrt(5), 3);
        assert_eq!(ceil_sqrt(usize::MAX), 1_usize << (usize::BITS / 2));

        assert_eq!(partition_offset(u16::MAX, 0, usize::MAX), 0);
        assert_eq!(partition_offset(u16::MAX, usize::MAX, usize::MAX), u16::MAX);
        assert_eq!(partition_offset(9, 1, 3), 3);
        assert_eq!(partition_offset(9, 2, 3), 6);
        assert_eq!(
            visible_range(128, Rect::new(0, 0, 1, 1), Some(127)),
            127..128
        );
        assert_eq!(visible_range(10, Rect::new(0, 0, 2, 2), Some(9)), 6..10);
        assert_eq!(visible_range(10, Rect::new(0, 0, 2, 2), None), 0..4);

        let shape = GridShape {
            columns: 3,
            rows: 2,
        };
        let area = Rect::new(10, 20, 7, 5);
        assert_eq!(grid_cell(area, shape, 0, 0), Rect::new(10, 20, 2, 2));
        assert_eq!(grid_cell(area, shape, 1, 0), Rect::new(12, 20, 2, 2));
        assert_eq!(grid_cell(area, shape, 2, 1), Rect::new(14, 22, 3, 3));

        let vertical = vec![EnvTile::text("text", "x"); 10];
        assert_eq!(
            choose_layout(&vertical, Rect::new(0, 0, 1, 10)),
            Some(GridShape {
                columns: 1,
                rows: 10
            })
        );
        assert_eq!(
            choose_layout(&vertical, Rect::new(0, 0, 10, 1)),
            Some(GridShape {
                columns: 10,
                rows: 1
            })
        );
        assert_eq!(
            choose_layout(&vertical, Rect::new(0, 0, 1, 1)),
            Some(GridShape {
                columns: 1,
                rows: 10
            })
        );
    }

    #[test]
    fn grid_text_uses_sqrt_baseline_and_scenes_select_aspect_aware_shape() {
        let text = vec![EnvTile::text("text", "x"); 5];
        assert_eq!(
            choose_layout(&text, Rect::new(0, 0, 80, 24)),
            Some(GridShape {
                columns: 3,
                rows: 2
            })
        );

        let scenes = [
            scene(1.0, [255, 0, 0, 255]),
            scene(1.0, [0, 255, 0, 255]),
            scene(1.0, [0, 0, 255, 255]),
            scene(f32::NAN, [255, 255, 0, 255]),
        ];
        let tiles = scenes
            .iter()
            .map(|scene| EnvTile::scene("scene", scene))
            .collect::<Vec<_>>();
        assert_eq!(
            choose_layout(&tiles, Rect::new(0, 0, 80, 24)),
            Some(GridShape {
                columns: 3,
                rows: 2
            })
        );
    }

    #[test]
    fn grid_aspect_score_uses_each_scene_inner_area_and_status_footer() {
        let square = scene(1.0, [255, 0, 0, 255]);
        let plain = [EnvTile::scene("plain", &square)];
        let status = [
            EnvTile::scene("status", &square).status(TileStatus::new(0.0, 0, 0.0, false, false))
        ];
        let area = Rect::new(0, 0, 20, 10);
        let shape = GridShape {
            columns: 1,
            rows: 1,
        };

        let plain_score = layout_aspect_error(area, shape, &plain);
        let status_score = layout_aspect_error(area, shape, &status);
        let expected_plain = ((18.0_f64 / 8.0) / 2.0).ln().abs();
        let expected_status = ((18.0_f64 / 7.0) / 2.0).ln().abs();
        assert!((plain_score - expected_plain).abs() < f64::EPSILON);
        assert!((status_score - expected_status).abs() < f64::EPSILON);
        assert!(status_score > plain_score);

        let too_narrow = Rect::new(0, 0, 2, 10);
        assert_eq!(
            layout_aspect_error(too_narrow, shape, &plain),
            layout_aspect_error(too_narrow, shape, &status)
        );
        assert_eq!(
            tile_content_area(too_narrow, false),
            tile_content_area(too_narrow, true)
        );
    }

    #[test]
    fn grid_aspect_search_finds_global_optimum_beyond_old_stride_boundary() {
        let narrow = scene(0.2, [255, 0, 0, 255]);
        let tiles = vec![EnvTile::scene("narrow", &narrow); 300];
        assert_eq!(
            choose_layout(&tiles, Rect::new(0, 0, 300, 80)),
            Some(GridShape {
                columns: 49,
                rows: 7
            })
        );
    }
}
