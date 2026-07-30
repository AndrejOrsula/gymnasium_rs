//! Pure Ratatui rendering for normalized [`gymnasium::Scene`] values.

use gymnasium::{Primitive, Scene};
use ratatui_core::{buffer::Buffer, layout::Rect, style::Color, symbols::Marker, widgets::Widget};
use ratatui_widgets::canvas::{Canvas, Painter, Shape};

/// Pseudo-pixel marker used to rasterize a scene.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SceneMarker {
    /// Widely supported 2×4 Braille pseudo-pixels.
    #[default]
    Braille,
    /// One horizontal pixel and two vertical pixels per terminal cell.
    HalfBlock,
    /// Dense 2×4 Unicode 16 pseudo-pixels.
    Octant,
}

impl SceneMarker {
    const fn pseudo_pixels_per_cell(self) -> (usize, usize) {
        match self {
            Self::Braille | Self::Octant => (2, 4),
            Self::HalfBlock => (1, 2),
        }
    }
}

impl From<SceneMarker> for Marker {
    fn from(value: SceneMarker) -> Self {
        match value {
            SceneMarker::Braille => Self::Braille,
            SceneMarker::HalfBlock => Self::HalfBlock,
            SceneMarker::Octant => Self::Octant,
        }
    }
}

/// Color representation used by [`SceneWidget`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ColorMode {
    /// Emit 24-bit terminal colors.
    #[default]
    TrueColor,
    /// Quantize colors to the fixed xterm palette entries 16–255.
    Indexed,
}

/// Rendering options for a [`SceneWidget`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SceneOptions {
    /// Pseudo-pixel marker.
    pub marker: SceneMarker,
    /// Color representation.
    pub color_mode: ColorMode,
    /// RGB background used both for letterboxing and straight-alpha compositing.
    pub background: [u8; 3],
}

impl SceneOptions {
    /// Selects the pseudo-pixel marker.
    #[must_use]
    pub const fn marker(mut self, marker: SceneMarker) -> Self {
        self.marker = marker;
        self
    }

    /// Selects the terminal color representation.
    #[must_use]
    pub const fn color_mode(mut self, color_mode: ColorMode) -> Self {
        self.color_mode = color_mode;
        self
    }

    /// Selects the RGB compositing and letterbox background.
    #[must_use]
    pub const fn background(mut self, background: [u8; 3]) -> Self {
        self.background = background;
        self
    }
}

impl Default for SceneOptions {
    fn default() -> Self {
        Self {
            marker: SceneMarker::Braille,
            color_mode: ColorMode::TrueColor,
            background: [0, 0, 0],
        }
    }
}

/// A borrowed normalized vector scene rendered into a Ratatui buffer.
///
/// Partial buffer overlap preserves the full requested letterbox and
/// marker-grid transform, then clips work to the visible cells.
#[derive(Clone, Copy, Debug)]
pub struct SceneWidget<'a> {
    scene: &'a Scene,
    options: SceneOptions,
}

impl<'a> SceneWidget<'a> {
    /// Creates a widget with conservative Braille and truecolor defaults.
    #[must_use]
    pub const fn new(scene: &'a Scene) -> Self {
        Self {
            scene,
            options: SceneOptions {
                marker: SceneMarker::Braille,
                color_mode: ColorMode::TrueColor,
                background: [0, 0, 0],
            },
        }
    }

    /// Replaces all rendering options.
    #[must_use]
    pub const fn options(mut self, options: SceneOptions) -> Self {
        self.options = options;
        self
    }

    /// Selects the pseudo-pixel marker.
    #[must_use]
    pub const fn marker(mut self, marker: SceneMarker) -> Self {
        self.options.marker = marker;
        self
    }

    /// Selects the terminal color representation.
    #[must_use]
    pub const fn color_mode(mut self, color_mode: ColorMode) -> Self {
        self.options.color_mode = color_mode;
        self
    }

    /// Selects the RGB compositing and letterbox background.
    #[must_use]
    pub const fn background(mut self, background: [u8; 3]) -> Self {
        self.options.background = background;
        self
    }
}

impl Widget for &SceneWidget<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.is_empty() {
            return;
        }
        let visible = area.intersection(*buf.area());
        if visible.is_empty() {
            return;
        }

        let background = terminal_color(self.options.background, self.options.color_mode);
        for y in visible.top()..visible.bottom() {
            for x in visible.left()..visible.right() {
                buf[(x, y)].reset();
                buf[(x, y)].set_bg(background);
            }
        }
        let draw_area = letterboxed_area(area, self.scene.aspect_ratio);
        let visible_draw_area = draw_area.intersection(*buf.area());
        if visible_draw_area.is_empty() {
            return;
        }
        let raster = RasterTransform::new(draw_area, visible_draw_area, self.options.marker);

        let scene = self.scene;
        let options = self.options;
        Canvas::default()
            .x_bounds([-1.0, 1.0])
            .y_bounds([-1.0, 1.0])
            .marker(options.marker.into())
            .background_color(background)
            .paint(move |context| {
                for primitive in &scene.primitives {
                    let shape = SceneShape {
                        primitive,
                        options: &options,
                        raster,
                    };
                    if shape.is_drawable() {
                        context.draw(&shape);
                        context.layer();
                    }
                }
            })
            .render(visible_draw_area, buf);
    }
}

/// Orphan-safe adapter between gymnasium primitives and Ratatui's canvas.
struct SceneShape<'a> {
    primitive: &'a Primitive,
    options: &'a SceneOptions,
    raster: RasterTransform,
}

impl SceneShape<'_> {
    fn is_drawable(&self) -> bool {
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
                let start = space.map(start.0, start.1);
                let end = space.map(end.0, end.1);
                raster_line(painter, space, start, end, radius, color);
            }
            Primitive::Circle { x, y, radius, .. } => {
                let center = space.map(f64::from(*x), f64::from(*y));
                let radius = (f64::from(*radius) * space.horizontal_scale()).max(0.5);
                raster_circle(painter, space, center, radius, color);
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

    let mut candidates: Vec<(f64, f64)> = Vec::with_capacity(6);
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
            if !candidates.iter().any(|&(x, y)| {
                (x - point.0).abs() <= bounds_tolerance && (y - point.1).abs() <= bounds_tolerance
            }) {
                candidates.push(point);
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

    match candidates.as_slice() {
        [] => None,
        [point] => Some((*point, *point)),
        _ => {
            let mut furthest = (0, 1, -1.0);
            for first in 0..candidates.len() {
                for second in (first + 1)..candidates.len() {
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

#[derive(Clone, Copy, Debug)]
struct RasterTransform {
    full_max_x: usize,
    full_max_y: usize,
    offset_x: usize,
    offset_y: usize,
}

impl RasterTransform {
    fn new(full: Rect, visible: Rect, marker: SceneMarker) -> Self {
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
struct RasterSpace {
    left: f64,
    right: f64,
    bottom: f64,
    top: f64,
    horizontal_scale: f64,
    vertical_scale: f64,
    offset_x: f64,
    offset_y: f64,
    max_x: usize,
    max_y: usize,
}

impl RasterSpace {
    fn from_painter(painter: &Painter<'_, '_>, transform: RasterTransform) -> Option<Self> {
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

    fn map(self, x: f64, y: f64) -> (f64, f64) {
        (
            (x + 1.0) * self.horizontal_scale - self.offset_x,
            (1.0 - y) * self.vertical_scale - self.offset_y,
        )
    }

    fn horizontal_scale(self) -> f64 {
        self.horizontal_scale
    }

    fn vertical_scale(self) -> f64 {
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

fn raster_line(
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

fn raster_circle(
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

fn raster_rect(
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

fn raster_polygon(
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
struct ScanlineSpan {
    y: usize,
    x_start: usize,
    x_end: usize,
}

fn polygon_scanline_spans(points: &[(f64, f64)], max_x: usize, max_y: usize) -> Vec<ScanlineSpan> {
    if points.len() < 3 || !points.iter().all(|(x, y)| x.is_finite() && y.is_finite()) {
        return Vec::new();
    }

    let Some((minimum_y, maximum_y)) = points
        .iter()
        .map(|point| point.1)
        .min_by(f64::total_cmp)
        .zip(points.iter().map(|point| point.1).max_by(f64::total_cmp))
    else {
        return Vec::new();
    };
    let Some((y_start, y_end)) = integer_fill_range(minimum_y, maximum_y, max_y) else {
        return Vec::new();
    };

    let mut spans = Vec::new();
    let mut intersections = Vec::with_capacity(points.len());
    for y in y_start..=y_end {
        let scan_y = y as f64;
        intersections.clear();
        for (&(x1, y1), &(x2, y2)) in points
            .iter()
            .zip(points.iter().cycle().skip(1))
            .take(points.len())
        {
            if (y1 <= scan_y && scan_y < y2) || (y2 <= scan_y && scan_y < y1) {
                let intersection = x1 + (scan_y - y1) * (x2 - x1) / (y2 - y1);
                if intersection.is_finite() {
                    intersections.push(intersection);
                }
            }
        }
        intersections.sort_by(f64::total_cmp);
        for pair in intersections.chunks_exact(2) {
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

fn letterboxed_area(area: Rect, aspect_ratio: f32) -> Rect {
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

fn scene_color(rgba: [u8; 4], background: [u8; 3], mode: ColorMode) -> Color {
    let alpha = u16::from(rgba[3]);
    let blend = |source: u8, backdrop: u8| {
        ((u16::from(source) * alpha + u16::from(backdrop) * (255 - alpha) + 127) / 255) as u8
    };
    terminal_color(
        [
            blend(rgba[0], background[0]),
            blend(rgba[1], background[1]),
            blend(rgba[2], background[2]),
        ],
        mode,
    )
}

fn terminal_color(rgb: [u8; 3], mode: ColorMode) -> Color {
    match mode {
        ColorMode::TrueColor => Color::Rgb(rgb[0], rgb[1], rgb[2]),
        ColorMode::Indexed => Color::Indexed(nearest_xterm(rgb)),
    }
}

fn nearest_xterm(rgb: [u8; 3]) -> u8 {
    const CUBE: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let mut best = (u32::MAX, 16);
    for index in 16..=255 {
        let candidate = if index < 232 {
            let offset = index - 16;
            [
                CUBE[usize::from(offset / 36)],
                CUBE[usize::from((offset / 6) % 6)],
                CUBE[usize::from(offset % 6)],
            ]
        } else {
            let gray = 8 + 10 * (index - 232);
            [gray; 3]
        };
        let distance = rgb
            .into_iter()
            .zip(candidate)
            .map(|(a, b)| u32::from(a.abs_diff(b)).pow(2))
            .sum();
        if distance < best.0 {
            best = (distance, index);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui_core::style::{Modifier, Style};

    fn scene(primitives: Vec<Primitive>, aspect_ratio: f32) -> Scene {
        Scene {
            primitives,
            aspect_ratio,
        }
    }

    fn rect(color: [u8; 4]) -> Primitive {
        Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 2.0,
            height: 2.0,
            color,
        }
    }

    fn render(scene: &Scene, width: u16, height: u16, options: SceneOptions) -> Buffer {
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        SceneWidget::new(scene)
            .options(options)
            .render(area, &mut buffer);
        buffer
    }

    #[cfg(feature = "envs")]
    fn glyphs(buffer: &Buffer, width: u16, height: u16) -> String {
        let mut output = String::new();
        for y in 0..height {
            if y != 0 {
                output.push('\n');
            }
            for x in 0..width {
                output.push_str(buffer[(x, y)].symbol());
            }
        }
        output
    }

    fn visible_cell_count(buffer: &Buffer) -> usize {
        buffer
            .content()
            .iter()
            .filter(|cell| cell.symbol() != " ")
            .count()
    }

    fn first_visible_cell(buffer: &Buffer) -> &ratatui_core::buffer::Cell {
        buffer
            .content()
            .iter()
            .find(|cell| cell.symbol() != " ")
            .expect("scene should paint at least one cell")
    }

    fn sentinel_buffer(area: Rect) -> Buffer {
        let mut buffer = Buffer::empty(area);
        for cell in &mut buffer.content {
            cell.set_symbol("X");
            cell.set_style(
                Style::default()
                    .fg(Color::Yellow)
                    .bg(Color::Magenta)
                    .add_modifier(Modifier::BOLD),
            );
        }
        buffer
    }

    fn assert_sentinel(cell: &ratatui_core::buffer::Cell) {
        assert_eq!(cell.symbol(), "X");
        assert_eq!(cell.fg, Color::Yellow);
        assert_eq!(cell.bg, Color::Magenta);
        assert!(cell.modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn scene_defaults_are_explicit_and_stable() {
        assert_eq!(
            SceneOptions::default(),
            SceneOptions {
                marker: SceneMarker::Braille,
                color_mode: ColorMode::TrueColor,
                background: [0, 0, 0],
            }
        );
        assert_eq!(SceneMarker::default(), SceneMarker::Braille);
        assert_eq!(ColorMode::default(), ColorMode::TrueColor);
    }

    #[test]
    fn scene_letterbox_uses_terminal_cell_geometry_and_centers() {
        assert_eq!(
            letterboxed_area(Rect::new(10, 20, 100, 20), 1.0),
            Rect::new(40, 20, 40, 20)
        );
        assert_eq!(
            letterboxed_area(Rect::new(10, 20, 100, 20), 1.5),
            Rect::new(30, 20, 60, 20)
        );
        assert_eq!(
            letterboxed_area(Rect::new(10, 20, 100, 20), 2.0),
            Rect::new(20, 20, 80, 20)
        );
        assert_eq!(
            letterboxed_area(Rect::new(10, 20, 40, 20), 2.0),
            Rect::new(10, 25, 40, 10)
        );
    }

    #[test]
    fn scene_letterbox_falls_back_for_invalid_aspects_and_keeps_tiny_areas() {
        let area = Rect::new(3, 4, 20, 10);
        let fallback = letterboxed_area(area, 1.0);
        assert_eq!(letterboxed_area(area, 0.0), fallback);
        assert_eq!(letterboxed_area(area, -1.0), fallback);
        assert_eq!(letterboxed_area(area, f32::NAN), fallback);
        assert_eq!(letterboxed_area(area, f32::INFINITY), fallback);
        assert_eq!(
            letterboxed_area(Rect::new(3, 4, 1, 1), f32::MAX),
            Rect::new(3, 4, 1, 1)
        );
        assert!(letterboxed_area(Rect::new(3, 4, 0, 1), 1.0).is_empty());
    }

    #[test]
    fn scene_rgba_composites_over_configured_background() {
        let background = [20, 40, 60];
        let options = SceneOptions::default()
            .marker(SceneMarker::HalfBlock)
            .background(background);

        let opaque = scene(vec![rect([220, 140, 60, 255])], 1.0);
        assert_eq!(
            first_visible_cell(&render(&opaque, 4, 2, options)).fg,
            Color::Rgb(220, 140, 60)
        );

        let translucent = scene(vec![rect([220, 140, 60, 128])], 1.0);
        assert_eq!(
            first_visible_cell(&render(&translucent, 4, 2, options)).fg,
            Color::Rgb(120, 90, 60)
        );

        let transparent = scene(vec![rect([220, 140, 60, 0])], 1.0);
        let transparent_buffer = render(&transparent, 4, 2, options);
        assert_eq!(visible_cell_count(&transparent_buffer), 0);
        assert!(transparent_buffer
            .content()
            .iter()
            .all(|cell| cell.bg == Color::Rgb(20, 40, 60)));
    }

    #[test]
    fn scene_indexed_color_uses_only_fixed_xterm_entries() {
        assert_eq!(nearest_xterm([0, 0, 0]), 16);
        assert_eq!(nearest_xterm([255, 255, 255]), 231);
        assert_eq!(nearest_xterm([255, 0, 0]), 196);
        assert_eq!(nearest_xterm([128, 128, 128]), 244);

        let indexed = scene(vec![rect([128, 128, 128, 255])], 1.0);
        let buffer = render(
            &indexed,
            4,
            2,
            SceneOptions::default()
                .marker(SceneMarker::HalfBlock)
                .color_mode(ColorMode::Indexed),
        );
        assert_eq!(first_visible_cell(&buffer).fg, Color::Indexed(244));
        assert!(buffer
            .content()
            .iter()
            .all(|cell| matches!(cell.bg, Color::Indexed(index) if index >= 16)));
    }

    #[test]
    fn scene_braille_layers_resolve_topmost_primitive_per_cell() {
        let first = Primitive::Circle {
            x: -1.0,
            y: 1.0,
            radius: 0.01,
            color: [255, 0, 0, 255],
        };
        let second = Primitive::Circle {
            x: 1.0,
            y: -1.0,
            radius: 0.01,
            color: [0, 0, 255, 255],
        };
        let transparent_second = Primitive::Circle {
            x: 1.0,
            y: -1.0,
            radius: 0.01,
            color: [0, 0, 255, 0],
        };

        let first_buffer = render(
            &scene(vec![first.clone()], 0.5),
            1,
            1,
            SceneOptions::default(),
        );
        let second_buffer = render(
            &scene(vec![second.clone()], 0.5),
            1,
            1,
            SceneOptions::default(),
        );
        let layered = render(
            &scene(vec![first.clone(), second], 0.5),
            1,
            1,
            SceneOptions::default(),
        );
        assert_ne!(
            first_buffer[(0, 0)].symbol(),
            second_buffer[(0, 0)].symbol()
        );
        assert_eq!(layered[(0, 0)].symbol(), second_buffer[(0, 0)].symbol());
        assert_eq!(layered[(0, 0)].fg, Color::Rgb(0, 0, 255));

        let transparent_layer = render(
            &scene(vec![first, transparent_second], 0.5),
            1,
            1,
            SceneOptions::default(),
        );
        assert_eq!(
            transparent_layer[(0, 0)].symbol(),
            first_buffer[(0, 0)].symbol()
        );
        assert_eq!(transparent_layer[(0, 0)].fg, Color::Rgb(255, 0, 0));
    }

    #[test]
    fn scene_line_width_changes_rasterized_occupancy() {
        let line = |width| Primitive::Line {
            x1: -0.8,
            y1: 0.0,
            x2: 0.8,
            y2: 0.0,
            width,
            color: [255, 255, 255, 255],
        };
        let options = SceneOptions::default().marker(SceneMarker::Braille);
        let thin = render(&scene(vec![line(0.01)], 1.0), 24, 12, options);
        let thick = render(&scene(vec![line(0.5)], 1.0), 24, 12, options);
        assert!(visible_cell_count(&thick) > visible_cell_count(&thin));
    }

    #[test]
    fn scene_huge_finite_line_clips_like_viewport_sized_line() {
        let line = |x1, x2| Primitive::Line {
            x1,
            y1: 0.0,
            x2,
            y2: 0.0,
            width: 0.05,
            color: [255, 255, 255, 255],
        };
        let options = SceneOptions::default().marker(SceneMarker::Braille);
        let normal = render(&scene(vec![line(-1.0, 1.0)], 1.0), 40, 20, options);
        let huge = render(
            &scene(vec![line(-f32::MAX, f32::MAX)], 1.0),
            40,
            20,
            options,
        );

        assert_eq!(huge.content(), normal.content());
        assert!(visible_cell_count(&huge) >= 40);

        let normal_diagonal = render(
            &scene(
                vec![Primitive::Line {
                    x1: -1.0,
                    y1: -1.0,
                    x2: 1.0,
                    y2: 1.0,
                    width: 0.05,
                    color: [255, 255, 255, 255],
                }],
                1.0,
            ),
            40,
            20,
            options,
        );
        let huge_diagonal = render(
            &scene(
                vec![Primitive::Line {
                    x1: -f32::MAX,
                    y1: -f32::MAX,
                    x2: f32::MAX,
                    y2: f32::MAX,
                    width: 0.05,
                    color: [255, 255, 255, 255],
                }],
                1.0,
            ),
            40,
            20,
            options,
        );
        let normal_count = visible_cell_count(&normal_diagonal);
        let huge_count = visible_cell_count(&huge_diagonal);
        assert!(
            normal_count.abs_diff(huge_count) <= 4,
            "normal={normal_count}, huge={huge_count}"
        );
        assert!(huge_count >= normal_count / 2);
    }

    #[test]
    fn scene_line_clipping_includes_stroke_overlap() {
        let overlapping_stroke = scene(
            vec![Primitive::Line {
                x1: -1.0,
                y1: 1.15,
                x2: 1.0,
                y2: 1.15,
                width: 0.4,
                color: [255, 255, 255, 255],
            }],
            1.0,
        );
        let buffer = render(
            &overlapping_stroke,
            40,
            20,
            SceneOptions::default().marker(SceneMarker::Braille),
        );
        assert!(visible_cell_count(&buffer) > 0);
    }

    #[test]
    fn scene_other_huge_finite_primitives_remain_bounded() {
        let huge = scene(
            vec![
                Primitive::Circle {
                    x: f32::MAX,
                    y: 0.0,
                    radius: f32::MAX,
                    color: [255, 0, 0, 255],
                },
                Primitive::Rect {
                    x: -f32::MAX,
                    y: 0.0,
                    width: f32::MAX,
                    height: f32::MAX,
                    color: [0, 255, 0, 255],
                },
                Primitive::Polygon {
                    points: vec![
                        (-f32::MAX, -f32::MAX),
                        (f32::MAX, -f32::MAX),
                        (0.0, f32::MAX),
                    ],
                    color: [0, 0, 255, 255],
                },
            ],
            1.0,
        );
        for marker in [
            SceneMarker::Braille,
            SceneMarker::HalfBlock,
            SceneMarker::Octant,
        ] {
            let rendered = render(&huge, 3, 2, SceneOptions::default().marker(marker));
            assert_eq!(rendered.content().len(), 6);
        }
    }

    #[test]
    fn scene_polygon_scanline_spans_preserve_concavity_without_a_painter() {
        let concave = [
            (1.0, 9.0),
            (18.0, 9.0),
            (18.0, 1.0),
            (13.0, 1.0),
            (13.0, 6.0),
            (6.0, 6.0),
            (6.0, 1.0),
            (1.0, 1.0),
        ];
        let spans = polygon_scanline_spans(&concave, 19, 9);
        let notch_row = spans
            .iter()
            .copied()
            .filter(|span| span.y == 2)
            .collect::<Vec<_>>();
        assert_eq!(
            notch_row,
            vec![
                ScanlineSpan {
                    y: 2,
                    x_start: 1,
                    x_end: 6,
                },
                ScanlineSpan {
                    y: 2,
                    x_start: 13,
                    x_end: 18,
                },
            ]
        );
        assert_eq!(
            spans
                .iter()
                .copied()
                .filter(|span| span.y == 7)
                .collect::<Vec<_>>(),
            vec![ScanlineSpan {
                y: 7,
                x_start: 1,
                x_end: 18,
            }]
        );
    }

    #[test]
    fn scene_polygon_scanline_spans_reject_degenerate_inputs() {
        assert!(polygon_scanline_spans(&[], 9, 9).is_empty());
        assert!(polygon_scanline_spans(&[(0.0, 0.0), (1.0, 1.0)], 9, 9).is_empty());
        assert!(
            polygon_scanline_spans(&[(0.0, 0.0), (f64::NAN, 1.0), (1.0, 0.0)], 9, 9).is_empty()
        );
        assert!(polygon_scanline_spans(&[(1.0, 2.0), (5.0, 2.0), (9.0, 2.0)], 9, 9).is_empty());
    }

    #[test]
    fn scene_even_odd_fill_preserves_a_concave_notch() {
        let concave = Primitive::Polygon {
            points: vec![
                (-0.9, -0.9),
                (0.9, -0.9),
                (0.9, 0.9),
                (0.35, 0.9),
                (0.35, -0.2),
                (-0.35, -0.2),
                (-0.35, 0.9),
                (-0.9, 0.9),
            ],
            color: [255, 255, 255, 255],
        };
        let buffer = render(
            &scene(vec![concave], 1.0),
            20,
            10,
            SceneOptions::default().marker(SceneMarker::HalfBlock),
        );

        assert_ne!(buffer[(3, 2)].symbol(), " ", "left arm must be filled");
        assert_eq!(buffer[(9, 2)].symbol(), " ", "notch must remain empty");
        assert_ne!(buffer[(9, 8)].symbol(), " ", "base must be filled");
    }

    #[test]
    fn scene_clips_every_marker_before_painting() {
        let primitives = vec![
            Primitive::Line {
                x1: -10.0,
                y1: -5.0,
                x2: 10.0,
                y2: 5.0,
                width: 0.4,
                color: [255, 0, 0, 255],
            },
            Primitive::Circle {
                x: 2.0,
                y: 0.0,
                radius: 2.0,
                color: [0, 255, 0, 255],
            },
            Primitive::Rect {
                x: 10.0,
                y: 10.0,
                width: 30.0,
                height: 30.0,
                color: [0, 0, 255, 255],
            },
            Primitive::Polygon {
                points: vec![(-20.0, -20.0), (20.0, -20.0), (0.0, 20.0)],
                color: [255, 255, 0, 255],
            },
        ];
        for marker in [
            SceneMarker::Braille,
            SceneMarker::HalfBlock,
            SceneMarker::Octant,
        ] {
            let buffer = render(
                &scene(primitives.clone(), 1.0),
                3,
                2,
                SceneOptions::default().marker(marker),
            );
            assert!(visible_cell_count(&buffer) > 0, "{marker:?}");

            let tiny = render(
                &scene(primitives.clone(), 1.0),
                1,
                1,
                SceneOptions::default().marker(marker),
            );
            assert_eq!(tiny.content().len(), 1);
        }
    }

    #[test]
    fn scene_skips_malformed_geometry_without_panicking() {
        let malformed = scene(
            vec![
                Primitive::Line {
                    x1: f32::NAN,
                    y1: 0.0,
                    x2: 1.0,
                    y2: 1.0,
                    width: 0.1,
                    color: [255, 0, 0, 255],
                },
                Primitive::Line {
                    x1: 0.0,
                    y1: 0.0,
                    x2: 1.0,
                    y2: 1.0,
                    width: -1.0,
                    color: [255, 0, 0, 255],
                },
                Primitive::Circle {
                    x: 0.0,
                    y: f32::INFINITY,
                    radius: 1.0,
                    color: [0, 255, 0, 255],
                },
                Primitive::Rect {
                    x: 0.0,
                    y: 0.0,
                    width: 1.0,
                    height: 0.0,
                    color: [0, 0, 255, 255],
                },
                Primitive::Polygon {
                    points: vec![(0.0, 0.0), (1.0, 1.0)],
                    color: [255, 255, 0, 255],
                },
                Primitive::Polygon {
                    points: vec![(0.0, 0.0), (1.0, f32::NAN), (-1.0, 0.0)],
                    color: [255, 255, 0, 255],
                },
            ],
            f32::NAN,
        );
        let buffer = render(
            &malformed,
            4,
            2,
            SceneOptions::default().marker(SceneMarker::HalfBlock),
        );
        assert_eq!(visible_cell_count(&buffer), 0);

        let empty_area = Rect::new(0, 0, 0, 0);
        let mut empty_buffer = Buffer::empty(empty_area);
        SceneWidget::new(&malformed).render(empty_area, &mut empty_buffer);
        assert!(empty_buffer.content().is_empty());
    }

    #[test]
    fn scene_outer_letterbox_is_filled_with_background() {
        let background = [12, 34, 56];
        let rendered = render(
            &scene(vec![rect([255, 255, 255, 255])], 1.0),
            10,
            10,
            SceneOptions::default().background(background),
        );
        assert!(rendered
            .content()
            .iter()
            .all(|cell| cell.bg == Color::Rgb(12, 34, 56)));
        assert_eq!(rendered[(0, 0)].symbol(), " ");
        assert_ne!(rendered[(0, 4)].symbol(), " ");
    }

    #[test]
    fn scene_clears_only_its_owned_offset_subrect() {
        let buffer_area = Rect::new(10, 20, 6, 4);
        let owned = Rect::new(11, 21, 3, 2);
        let background = [12, 34, 56];
        let empty = scene(Vec::new(), 1.0);
        let mut buffer = sentinel_buffer(buffer_area);

        SceneWidget::new(&empty)
            .background(background)
            .render(owned, &mut buffer);

        for y in buffer_area.top()..buffer_area.bottom() {
            for x in buffer_area.left()..buffer_area.right() {
                let cell = &buffer[(x, y)];
                if owned.contains((x, y).into()) {
                    assert_eq!(cell.symbol(), " ");
                    assert_eq!(cell.fg, Color::Reset);
                    assert_eq!(cell.bg, Color::Rgb(12, 34, 56));
                    assert_eq!(cell.modifier, Modifier::empty());
                } else {
                    assert_sentinel(cell);
                }
            }
        }
    }

    #[test]
    fn scene_clips_partially_overlapping_requested_area_to_buffer() {
        let buffer_area = Rect::new(0, 0, 6, 4);
        let requested = Rect::new(5, 3, 3, 2);
        let owned = requested.intersection(buffer_area);
        assert_eq!(owned, Rect::new(5, 3, 1, 1));

        let mut buffer = sentinel_buffer(buffer_area);
        let filled = scene(vec![rect([255, 255, 255, 255])], 0.5);
        SceneWidget::new(&filled)
            .background([12, 34, 56])
            .render(requested, &mut buffer);

        for y in buffer_area.top()..buffer_area.bottom() {
            for x in buffer_area.left()..buffer_area.right() {
                if owned.contains((x, y).into()) {
                    assert_ne!(buffer[(x, y)].symbol(), "X");
                    assert_eq!(buffer[(x, y)].bg, Color::Rgb(12, 34, 56));
                } else {
                    assert_sentinel(&buffer[(x, y)]);
                }
            }
        }
    }

    #[test]
    fn partial_overlap_preserves_full_requested_scene_transform() {
        let requested = Rect::new(2, 3, 8, 4);
        let visible = Rect::new(6, 5, 4, 2);
        let asymmetric = scene(
            vec![Primitive::Rect {
                x: 0.5,
                y: -0.5,
                width: 0.1,
                height: 0.1,
                color: [255, 255, 255, 255],
            }],
            1.0,
        );
        for marker in [
            SceneMarker::Braille,
            SceneMarker::HalfBlock,
            SceneMarker::Octant,
        ] {
            let mut full = Buffer::empty(requested);
            SceneWidget::new(&asymmetric)
                .marker(marker)
                .render(requested, &mut full);
            let mut cropped = Buffer::empty(visible);
            SceneWidget::new(&asymmetric)
                .marker(marker)
                .render(requested, &mut cropped);

            let mut visible_content = 0;
            for y in visible.top()..visible.bottom() {
                for x in visible.left()..visible.right() {
                    visible_content += usize::from(full[(x, y)].symbol() != " ");
                    assert_eq!(cropped[(x, y)], full[(x, y)], "{marker:?} cell ({x}, {y})");
                }
            }
            assert!(
                visible_content > 0,
                "{marker:?} fixture must exercise content"
            );
        }
    }

    #[test]
    fn every_marker_crop_matches_full_mixed_geometry_render() {
        let requested = Rect::new(2, 3, 6, 4);
        let mixed = scene(
            vec![
                Primitive::Line {
                    x1: -0.9,
                    y1: 0.8,
                    x2: 0.85,
                    y2: -0.75,
                    width: 0.18,
                    color: [255, 0, 0, 255],
                },
                Primitive::Circle {
                    x: 0.45,
                    y: 0.35,
                    radius: 0.32,
                    color: [0, 255, 0, 255],
                },
                Primitive::Rect {
                    x: -0.4,
                    y: -0.45,
                    width: 0.55,
                    height: 0.4,
                    color: [0, 0, 255, 255],
                },
                Primitive::Polygon {
                    points: vec![(-0.8, 0.1), (-0.1, 0.65), (0.15, -0.2), (-0.55, -0.1)],
                    color: [255, 255, 0, 255],
                },
            ],
            1.0,
        );

        for marker in [
            SceneMarker::Braille,
            SceneMarker::HalfBlock,
            SceneMarker::Octant,
        ] {
            let widget = SceneWidget::new(&mixed).marker(marker);
            let mut full = Buffer::empty(requested);
            widget.render(requested, &mut full);

            for x_offset in 0..requested.width {
                for y_offset in 0..requested.height {
                    for width in 1..=requested.width - x_offset {
                        for height in 1..=requested.height - y_offset {
                            let visible = Rect::new(
                                requested.x + x_offset,
                                requested.y + y_offset,
                                width,
                                height,
                            );
                            let mut cropped = Buffer::empty(visible);
                            widget.render(requested, &mut cropped);
                            for y in visible.top()..visible.bottom() {
                                for x in visible.left()..visible.right() {
                                    assert_eq!(
                                        cropped[(x, y)],
                                        full[(x, y)],
                                        "{marker:?} crop {visible:?}, cell ({x}, {y})"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn half_block_one_column_crop_preserves_full_grid_pixel() {
        let requested = Rect::new(2, 3, 8, 4);
        let visible = Rect::new(8, 5, 1, 1);
        let layered = scene(
            vec![
                Primitive::Rect {
                    x: 0.75,
                    y: -0.5,
                    width: 0.1,
                    height: 0.1,
                    color: [0, 255, 0, 255],
                },
                Primitive::Rect {
                    x: -0.75,
                    y: -0.5,
                    width: 0.1,
                    height: 0.1,
                    color: [255, 0, 0, 255],
                },
            ],
            1.0,
        );
        let widget = SceneWidget::new(&layered).marker(SceneMarker::HalfBlock);
        let mut full = Buffer::empty(requested);
        widget.render(requested, &mut full);
        let mut cropped = Buffer::empty(visible);
        widget.render(requested, &mut cropped);

        assert_ne!(full[(visible.x, visible.y)].symbol(), " ");
        assert_eq!(
            cropped[(visible.x, visible.y)],
            full[(visible.x, visible.y)]
        );
    }

    #[cfg(feature = "envs")]
    fn snapshot_scene(name: &str, scene: &Scene, width: u16, height: u16) {
        let rendered = render(scene, width, height, SceneOptions::default());
        let glyphs = glyphs(&rendered, width, height).replace(' ', "·");
        insta::assert_snapshot!(format!("{name}_{width}x{height}"), glyphs);
    }

    #[cfg(feature = "envs")]
    #[test]
    fn scene_snapshots_cover_all_classic_control_scenes_at_two_sizes() {
        use gymnasium::{
            backend::TensorLike,
            envs::classic_control::{
                AcrobotConfig, AcrobotEnv, CartPoleConfig, CartPoleEnv, MountainCarConfig,
                MountainCarContinuousConfig, MountainCarContinuousEnv, MountainCarEnv,
                PendulumConfig, PendulumEnv,
            },
            Env,
        };

        macro_rules! snapshot_seeded_reset {
            ($env:ty, $config:ty, $name:literal, $seed:expr) => {{
                let mut env = <$env>::new(<$config>::default().with_seed($seed))
                    .expect("seeded config must construct");
                let reset = env.reset().expect("seeded env must reset");
                let observation = reset
                    .observation
                    .to_vec()
                    .expect("reset observation must transfer to host");
                let scene = gymnasium::envs::classic_control::scene_from_obs($name, &observation)
                    .expect("reset observation must produce a scene");
                snapshot_scene($name, &scene, 40, 12);
                snapshot_scene($name, &scene, 80, 24);
            }};
        }

        snapshot_seeded_reset!(CartPoleEnv, CartPoleConfig, "cartpole", 0xC0FF_EE01);
        snapshot_seeded_reset!(PendulumEnv, PendulumConfig, "pendulum", 0xC0FF_EE02);
        snapshot_seeded_reset!(
            MountainCarEnv,
            MountainCarConfig,
            "mountaincar",
            0xC0FF_EE03
        );
        snapshot_seeded_reset!(
            MountainCarContinuousEnv,
            MountainCarContinuousConfig,
            "mountaincarcontinuous",
            0xC0FF_EE04
        );
        snapshot_seeded_reset!(AcrobotEnv, AcrobotConfig, "acrobot", 0xC0FF_EE05);
    }
}
