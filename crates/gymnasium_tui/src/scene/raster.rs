//! PRIVATE rasterization-engine owner: the requested-area marker-grid transform
//! (`RasterTransform`) that keeps partial-overlap renders identical to full renders, the
//! painter pseudo-pixel space every draw clips against (`RasterSpace`), and the
//! line/circle/rect/polygon scan conversion into painted cells.

use ratatui_core::layout::Rect;
use ratatui_core::style::Color;
use ratatui_widgets::canvas::Painter;

use super::SceneMarker;

#[derive(Clone, Copy, Debug)]
pub(super) struct RasterTransform {
    full_max_x: usize,
    full_max_y: usize,
    offset_x: usize,
    offset_y: usize,
}

impl RasterTransform {
    pub(super) fn new(full: Rect, visible: Rect, marker: SceneMarker) -> Self {
        let (horizontal_resolution, vertical_resolution) = marker.pseudo_pixels_per_cell();
        Self {
            full_max_x: usize::from(full.width) * horizontal_resolution - 1,
            full_max_y: usize::from(full.height) * vertical_resolution - 1,
            offset_x: usize::from(visible.left() - full.left()) * horizontal_resolution,
            offset_y: usize::from(visible.top() - full.top()) * vertical_resolution,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RasterSpace {
    pub(super) left: f64,
    pub(super) right: f64,
    pub(super) bottom: f64,
    pub(super) top: f64,
    horizontal_scale: f64,
    vertical_scale: f64,
    offset_x: f64,
    offset_y: f64,
    max_x: usize,
    max_y: usize,
}

impl RasterSpace {
    pub(super) fn from_painter(
        painter: &Painter<'_, '_>,
        transform: RasterTransform,
    ) -> Option<Self> {
        let (x_bounds, y_bounds) = painter.bounds();
        let [left, right] = *x_bounds;
        let [bottom, top] = *y_bounds;
        if ![left, right, bottom, top].into_iter().all(f64::is_finite)
            || right <= left
            || top <= bottom
        {
            return None;
        }
        let (max_x, max_y) = painter.get_point(right, bottom)?;
        let horizontal_scale = transform.full_max_x as f64 / 2.0;
        let vertical_scale = transform.full_max_y as f64 / 2.0;
        let offset_x = transform.offset_x as f64;
        let offset_y = transform.offset_y as f64;
        let (left, right) = if horizontal_scale > 0.0 {
            (
                -1.0 + offset_x / horizontal_scale,
                -1.0 + (offset_x + max_x as f64) / horizontal_scale,
            )
        } else {
            (-1.0, 1.0)
        };
        let (bottom, top) = if vertical_scale > 0.0 {
            (
                1.0 - (offset_y + max_y as f64) / vertical_scale,
                1.0 - offset_y / vertical_scale,
            )
        } else {
            (-1.0, 1.0)
        };
        Some(Self {
            left,
            right,
            bottom,
            top,
            horizontal_scale,
            vertical_scale,
            offset_x,
            offset_y,
            max_x,
            max_y,
        })
    }

    pub(super) fn map(self, x: f64, y: f64) -> (f64, f64) {
        (
            (x + 1.0) * self.horizontal_scale - self.offset_x,
            (1.0 - y) * self.vertical_scale - self.offset_y,
        )
    }

    pub(super) fn horizontal_scale(self) -> f64 {
        self.horizontal_scale
    }

    pub(super) fn vertical_scale(self) -> f64 {
        self.vertical_scale
    }

    fn clipped_range(self, low: f64, high: f64, x_axis: bool) -> Option<(usize, usize)> {
        if !low.is_finite() || !high.is_finite() || low > high {
            return None;
        }
        let max = if x_axis { self.max_x } else { self.max_y };
        let start = low.floor().max(0.0).min(max as f64) as usize;
        let end = high.ceil().max(0.0).min(max as f64) as usize;
        (start <= end && high >= 0.0 && low <= max as f64).then_some((start, end))
    }
}

pub(super) fn raster_line(
    painter: &mut Painter<'_, '_>,
    space: RasterSpace,
    start: (f64, f64),
    end: (f64, f64),
    radius: f64,
    color: Color,
) {
    let Some((x_start, x_end)) = space.clipped_range(
        start.0.min(end.0) - radius,
        start.0.max(end.0) + radius,
        true,
    ) else {
        return;
    };
    let Some((y_start, y_end)) = space.clipped_range(
        start.1.min(end.1) - radius,
        start.1.max(end.1) + radius,
        false,
    ) else {
        return;
    };
    let dx = end.0 - start.0;
    let dy = end.1 - start.1;
    let length_squared = dx.mul_add(dx, dy * dy);
    let radius_squared = radius * radius;

    for y in y_start..=y_end {
        for x in x_start..=x_end {
            let px = x as f64;
            let py = y as f64;
            let t = if length_squared > 0.0 {
                ((px - start.0).mul_add(dx, (py - start.1) * dy) / length_squared).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let closest_x = start.0 + t * dx;
            let closest_y = start.1 + t * dy;
            let distance_x = px - closest_x;
            let distance_y = py - closest_y;
            if distance_x.mul_add(distance_x, distance_y * distance_y) <= radius_squared {
                painter.paint(x, y, color);
            }
        }
    }
}

pub(super) fn raster_circle(
    painter: &mut Painter<'_, '_>,
    space: RasterSpace,
    center: (f64, f64),
    radius: f64,
    color: Color,
) {
    let Some((x_start, x_end)) = space.clipped_range(center.0 - radius, center.0 + radius, true)
    else {
        return;
    };
    let Some((y_start, y_end)) = space.clipped_range(center.1 - radius, center.1 + radius, false)
    else {
        return;
    };
    let radius_squared = radius * radius;
    for y in y_start..=y_end {
        for x in x_start..=x_end {
            let dx = x as f64 - center.0;
            let dy = y as f64 - center.1;
            if dx.mul_add(dx, dy * dy) <= radius_squared {
                painter.paint(x, y, color);
            }
        }
    }
}

pub(super) fn raster_rect(
    painter: &mut Painter<'_, '_>,
    space: RasterSpace,
    center: (f64, f64),
    half_width: f64,
    half_height: f64,
    color: Color,
) {
    let Some((x_start, x_end)) =
        integer_fill_range(center.0 - half_width, center.0 + half_width, space.max_x)
    else {
        return;
    };
    let Some((y_start, y_end)) =
        integer_fill_range(center.1 - half_height, center.1 + half_height, space.max_y)
    else {
        return;
    };
    for y in y_start..=y_end {
        for x in x_start..=x_end {
            painter.paint(x, y, color);
        }
    }
}

pub(super) fn raster_polygon(
    painter: &mut Painter<'_, '_>,
    space: RasterSpace,
    points: &[(f64, f64)],
    color: Color,
) {
    for span in polygon_scanline_spans(points, space.max_x, space.max_y) {
        for x in span.x_start..=span.x_end {
            painter.paint(x, span.y, color);
        }
    }

    for (&start, &end) in points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .take(points.len())
    {
        raster_line(painter, space, start, end, 0.5, color);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ScanlineSpan {
    pub(super) y: usize,
    pub(super) x_start: usize,
    pub(super) x_end: usize,
}

pub(super) fn polygon_scanline_spans(
    points: &[(f64, f64)],
    max_x: usize,
    max_y: usize,
) -> Vec<ScanlineSpan> {
    if points.len() < 3 || !points.iter().all(|(x, y)| x.is_finite() && y.is_finite()) {
        return Vec::new();
    }

    // One pass for both bounds; the previous form walked every point twice.
    let Some((minimum_y, maximum_y)) =
        points
            .iter()
            .map(|point| point.1)
            .fold(None::<(f64, f64)>, |bounds, y| match bounds {
                None => Some((y, y)),
                Some((minimum, maximum)) => Some((
                    if f64::total_cmp(&y, &minimum).is_lt() {
                        y
                    } else {
                        minimum
                    },
                    if f64::total_cmp(&y, &maximum).is_gt() {
                        y
                    } else {
                        maximum
                    },
                )),
            })
    else {
        return Vec::new();
    };
    let Some((y_start, y_end)) = integer_fill_range(minimum_y, maximum_y, max_y) else {
        return Vec::new();
    };

    // Convex shapes emit one span per scanline row, so the row count is the
    // common-case size. Concave shapes can emit several per row and simply grow
    // past it; this is a starting hint, not a bound.
    let mut spans = Vec::with_capacity(y_end.saturating_sub(y_start).saturating_add(1));
    let mut intersections = Vec::with_capacity(points.len());
    for y in y_start..=y_end {
        let scan_y = y as f64;
        intersections.clear();
        // Index the wrap-around edge directly instead of rebuilding a
        // zip/cycle/take iterator chain for every scanline.
        for edge in 0..points.len() {
            let (x1, y1) = points[edge];
            let (x2, y2) = points[(edge + 1) % points.len()];
            if (y1 <= scan_y && scan_y < y2) || (y2 <= scan_y && scan_y < y1) {
                let intersection = x1 + (scan_y - y1) * (x2 - x1) / (y2 - y1);
                if intersection.is_finite() {
                    intersections.push(intersection);
                }
            }
        }
        intersections.sort_by(f64::total_cmp);
        for pair in intersections.as_chunks::<2>().0 {
            if let Some((x_start, x_end)) = integer_fill_range(pair[0], pair[1], max_x) {
                spans.push(ScanlineSpan { y, x_start, x_end });
            }
        }
    }
    spans
}

fn integer_fill_range(low: f64, high: f64, max: usize) -> Option<(usize, usize)> {
    if !low.is_finite() || !high.is_finite() || low > high {
        return None;
    }
    if high < 0.0 || low > max as f64 {
        return None;
    }
    let start = low.ceil().max(0.0).min(max as f64) as usize;
    let end = high.floor().max(0.0).min(max as f64) as usize;
    (start <= end).then_some((start, end))
}
