//! PRIVATE scene-shape geometry-and-clipping owner: the per-primitive drawability policy and
//! primitive→rasterizer dispatch (`SceneShape`), stroke-aware source-space line clipping
//! (`ClipBounds`/`clip_line_segment`), and the aspect-preserving terminal-cell letterbox
//! (`letterboxed_area`).

use gymnasium::Primitive;
use ratatui_core::layout::Rect;
use ratatui_widgets::canvas::{Painter, Shape};

use super::SceneOptions;
use super::color::scene_color;
use super::raster::{RasterSpace, RasterTransform, raster_polygon, raster_rect};

/// Orphan-safe adapter between gymnasium primitives and Ratatui's canvas.
pub(super) struct SceneShape<'scene_inputs> {
    pub(super) primitive: &'scene_inputs Primitive,
    pub(super) options: &'scene_inputs SceneOptions,
    pub(super) raster: RasterTransform,
}

impl SceneShape<'_> {
    pub(super) fn is_drawable(&self) -> bool {
        let finite = |values: &[f32]| values.iter().all(|value| value.is_finite());
        match self.primitive {
            Primitive::Line {
                x1,
                y1,
                x2,
                y2,
                width,
                color,
            } => color[3] != 0 && *width > 0.0 && finite(&[*x1, *y1, *x2, *y2, *width]),
            Primitive::Circle {
                x,
                y,
                radius,
                color,
            } => color[3] != 0 && *radius > 0.0 && finite(&[*x, *y, *radius]),
            Primitive::Rect {
                x,
                y,
                width,
                height,
                color,
            } => {
                color[3] != 0 && *width > 0.0 && *height > 0.0 && finite(&[*x, *y, *width, *height])
            }
            Primitive::Polygon { points, color } => {
                color[3] != 0
                    && points.len() >= 3
                    && points.iter().all(|(x, y)| x.is_finite() && y.is_finite())
            }
        }
    }
}

impl Shape for SceneShape<'_> {
    fn draw(&self, painter: &mut Painter<'_, '_>) {
        let Some(space) = RasterSpace::from_painter(painter, self.raster) else {
            return;
        };
        let rgba = match self.primitive {
            Primitive::Line { color, .. }
            | Primitive::Circle { color, .. }
            | Primitive::Rect { color, .. }
            | Primitive::Polygon { color, .. } => *color,
        };
        let color = scene_color(rgba, self.options.background, self.options.color_mode);

        match self.primitive {
            Primitive::Line {
                x1,
                y1,
                x2,
                y2,
                width,
                ..
            } => {
                let radius = (f64::from(*width) * space.horizontal_scale() / 2.0).max(0.5);
                let source_radius_x = if space.horizontal_scale() > 0.0 {
                    radius / space.horizontal_scale()
                } else {
                    0.0
                };
                let source_radius_y = if space.vertical_scale() > 0.0 {
                    radius / space.vertical_scale()
                } else {
                    0.0
                };
                let bounds = ClipBounds {
                    left: space.left - source_radius_x,
                    right: space.right + source_radius_x,
                    bottom: space.bottom - source_radius_y,
                    top: space.top + source_radius_y,
                };
                let Some((start, end)) = clip_line_segment(
                    (f64::from(*x1), f64::from(*y1)),
                    (f64::from(*x2), f64::from(*y2)),
                    bounds,
                ) else {
                    return;
                };
                space.grid().stroke_segment(
                    space.map(start.0, start.1),
                    space.map(end.0, end.1),
                    radius,
                    |x, y| painter.paint(x, y, color),
                );
            }
            Primitive::Circle { x, y, radius, .. } => {
                space.grid().fill_disc(
                    space.map(f64::from(*x), f64::from(*y)),
                    (f64::from(*radius) * space.horizontal_scale()).max(0.5),
                    |x, y| painter.paint(x, y, color),
                );
            }
            Primitive::Rect {
                x,
                y,
                width,
                height,
                ..
            } => {
                let center = space.map(f64::from(*x), f64::from(*y));
                let half_width = (f64::from(*width) * space.horizontal_scale() / 2.0).max(0.5);
                let half_height = (f64::from(*height) * space.vertical_scale() / 2.0).max(0.5);
                raster_rect(painter, space, center, half_width, half_height, color);
            }
            Primitive::Polygon { points, .. } => {
                let points = points
                    .iter()
                    .map(|&(x, y)| space.map(f64::from(x), f64::from(y)))
                    .collect::<Vec<_>>();
                raster_polygon(painter, space, &points, color);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ClipBounds {
    left: f64,
    right: f64,
    bottom: f64,
    top: f64,
}

impl ClipBounds {
    fn contains(self, point: (f64, f64)) -> bool {
        point.0 >= self.left
            && point.0 <= self.right
            && point.1 >= self.bottom
            && point.1 <= self.top
    }
}

fn clip_line_segment(
    start: (f64, f64),
    end: (f64, f64),
    bounds: ClipBounds,
) -> Option<((f64, f64), (f64, f64))> {
    if ![
        start.0,
        start.1,
        end.0,
        end.1,
        bounds.left,
        bounds.right,
        bounds.bottom,
        bounds.top,
    ]
    .into_iter()
    .all(f64::is_finite)
        || bounds.left > bounds.right
        || bounds.bottom > bounds.top
    {
        return None;
    }

    let mut candidates = [(0.0, 0.0); 6];
    let mut candidate_count = 0;
    let mut add_candidate = |point: (f64, f64)| {
        let between = |value: f64, a: f64, b: f64| {
            let tolerance = 1.0e-12 * (1.0 + value.abs());
            value >= a.min(b) - tolerance && value <= a.max(b) + tolerance
        };
        let bounds_tolerance = 1.0e-12
            * (1.0
                + bounds
                    .left
                    .abs()
                    .max(bounds.right.abs())
                    .max(bounds.bottom.abs())
                    .max(bounds.top.abs()));
        if point.0.is_finite()
            && point.1.is_finite()
            && point.0 >= bounds.left - bounds_tolerance
            && point.0 <= bounds.right + bounds_tolerance
            && point.1 >= bounds.bottom - bounds_tolerance
            && point.1 <= bounds.top + bounds_tolerance
            && between(point.0, start.0, end.0)
            && between(point.1, start.1, end.1)
        {
            let point = (
                point.0.clamp(bounds.left, bounds.right),
                point.1.clamp(bounds.bottom, bounds.top),
            );
            if !candidates[..candidate_count].iter().any(|&(x, y)| {
                (x - point.0).abs() <= bounds_tolerance && (y - point.1).abs() <= bounds_tolerance
            }) {
                candidates[candidate_count] = point;
                candidate_count += 1;
            }
        }
    };

    if bounds.contains(start) {
        add_candidate(start);
    }
    if bounds.contains(end) {
        add_candidate(end);
    }

    // Use the implicit line equation. Products of finite f32 source coordinates
    // need at most 48 significand bits, so ordinary f64 products retain them
    // exactly. Keep both products unfused so equal huge terms cancel identically.
    let a = start.1 - end.1;
    let b = end.0 - start.0;
    let c = start.0 * end.1 - end.0 * start.1;
    if a == 0.0 && b == 0.0 {
        return bounds.contains(start).then_some((start, start));
    }
    if b != 0.0 {
        for x in [bounds.left, bounds.right] {
            add_candidate((x, -(a.mul_add(x, c)) / b));
        }
    }
    if a != 0.0 {
        for y in [bounds.bottom, bounds.top] {
            add_candidate((-(b.mul_add(y, c)) / a, y));
        }
    }

    match &candidates[..candidate_count] {
        [] => None,
        [point] => Some((*point, *point)),
        _ => {
            let mut furthest = (0, 1, -1.0);
            for first in 0..candidate_count {
                for second in (first + 1)..candidate_count {
                    let dx = candidates[first].0 - candidates[second].0;
                    let dy = candidates[first].1 - candidates[second].1;
                    let distance = dx.mul_add(dx, dy * dy);
                    if distance > furthest.2 {
                        furthest = (first, second, distance);
                    }
                }
            }
            Some((candidates[furthest.0], candidates[furthest.1]))
        }
    }
}

#[must_use]
pub(super) fn letterboxed_area(area: Rect, aspect_ratio: f32) -> Rect {
    if area.is_empty() {
        return area;
    }
    let aspect_ratio = if aspect_ratio.is_finite() && aspect_ratio > 0.0 {
        f64::from(aspect_ratio)
    } else {
        1.0
    };
    let target_cell_ratio = 2.0 * aspect_ratio;
    let available_ratio = f64::from(area.width) / f64::from(area.height);

    if available_ratio > target_cell_ratio {
        let width =
            ((f64::from(area.height) * target_cell_ratio).floor() as u16).clamp(1, area.width);
        Rect::new(
            area.x + (area.width - width) / 2,
            area.y,
            width,
            area.height,
        )
    } else {
        let height =
            ((f64::from(area.width) / target_cell_ratio).floor() as u16).clamp(1, area.height);
        Rect::new(
            area.x,
            area.y + (area.height - height) / 2,
            area.width,
            height,
        )
    }
}
