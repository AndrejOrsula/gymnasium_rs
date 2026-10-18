//! Deterministic, presentation-independent rasterization for normalized scenes.

use super::render::{Primitive, RenderFrame, Scene};
use crate::{GymnasiumError, Result};

pub(super) fn rasterize(
    scene: &Scene,
    width: usize,
    height: usize,
    background: [u8; 3],
) -> Result<RenderFrame> {
    if width == 0 || height == 0 {
        return Err(GymnasiumError::ValueError(
            "scene raster dimensions must be nonzero".to_owned(),
        ));
    }
    let byte_len = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| GymnasiumError::ValueError("scene raster dimensions overflow".to_owned()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(byte_len).map_err(|_| {
        GymnasiumError::ValueError("scene raster buffer size is not allocatable".to_owned())
    })?;
    data.resize(byte_len, 0);
    for pixel in data.as_chunks_mut::<3>().0 {
        pixel.copy_from_slice(&background);
    }

    let (left, top, view_width, view_height) = letterbox(width, height, scene.aspect_ratio);
    if view_width == 0 || view_height == 0 {
        return Ok(RenderFrame::RgbArray {
            data,
            width,
            height,
        });
    }
    let sx = view_width as f64 / 2.0;
    let sy = view_height as f64 / 2.0;
    for primitive in &scene.primitives {
        match primitive {
            Primitive::Line {
                x1,
                y1,
                x2,
                y2,
                width: line_width,
                color,
            } if color[3] != 0
                && finite(&[*x1, *y1, *x2, *y2, *line_width])
                && *line_width > 0.0 =>
            {
                let radius = (*line_width as f64 * sx / 2.0).max(0.5);
                // Clip in scene units first, as the terminal widget does: mapping
                // huge endpoints to pixels would lose the precision the distance
                // test needs.
                let Some((start, end)) = clip_segment(
                    (*x1 as f64, *y1 as f64),
                    (*x2 as f64, *y2 as f64),
                    (1.0 + radius / sx, 1.0 + radius / sy),
                ) else {
                    continue;
                };
                draw_line(
                    &mut data,
                    width,
                    height,
                    map_point(start, left, top, sx, sy),
                    map_point(end, left, top, sx, sy),
                    radius,
                    *color,
                );
            }
            Primitive::Circle {
                x,
                y,
                radius,
                color,
            } if color[3] != 0 && finite(&[*x, *y, *radius]) && *radius > 0.0 => {
                let center = map_point((*x as f64, *y as f64), left, top, sx, sy);
                draw_circle(
                    &mut data,
                    width,
                    height,
                    center,
                    (*radius as f64 * sx).max(0.5),
                    *color,
                );
            }
            Primitive::Rect {
                x,
                y,
                width: rect_width,
                height: rect_height,
                color,
            } if color[3] != 0
                && finite(&[*x, *y, *rect_width, *rect_height])
                && *rect_width > 0.0
                && *rect_height > 0.0 =>
            {
                let center = map_point((*x as f64, *y as f64), left, top, sx, sy);
                draw_rect(
                    &mut data,
                    width,
                    height,
                    center,
                    (*rect_width as f64 * sx / 2.0).max(0.5),
                    (*rect_height as f64 * sy / 2.0).max(0.5),
                    *color,
                );
            }
            Primitive::Polygon { points, color }
                if color[3] != 0
                    && points.len() >= 3
                    && points.iter().all(|(x, y)| x.is_finite() && y.is_finite()) =>
            {
                let points = points
                    .iter()
                    .map(|&(x, y)| map_point((x as f64, y as f64), left, top, sx, sy))
                    .collect::<Vec<_>>();
                draw_polygon(&mut data, width, height, &points, *color);
            }
            _ => {}
        }
    }
    Ok(RenderFrame::RgbArray {
        data,
        width,
        height,
    })
}

/// Clips a segment to the box `[-half.0, half.0] x [-half.1, half.1]`.
///
/// Crossings use the implicit line equation, which keeps axis-aligned lines
/// exact however far their endpoints lie outside the box.
fn clip_segment(
    start: (f64, f64),
    end: (f64, f64),
    half: (f64, f64),
) -> Option<((f64, f64), (f64, f64))> {
    let inside = |(x, y): (f64, f64)| x.abs() <= half.0 && y.abs() <= half.1;
    if inside(start) && inside(end) {
        return Some((start, end));
    }
    let within = |value: f64, a: f64, b: f64| value >= a.min(b) && value <= a.max(b);
    let a = start.1 - end.1;
    let b = end.0 - start.0;
    let c = start.0 * end.1 - end.0 * start.1;
    let mut points = [(0.0, 0.0); 6];
    let mut point_count = 0;
    for point in [start, end].into_iter().filter(|&point| inside(point)) {
        points[point_count] = point;
        point_count += 1;
    }
    if b != 0.0 {
        for x in [-half.0, half.0] {
            let y = -(a * x + c) / b;
            if within(x, start.0, end.0) && within(y, start.1, end.1) && y.abs() <= half.1 {
                points[point_count] = (x, y);
                point_count += 1;
            }
        }
    }
    if a != 0.0 {
        for y in [-half.1, half.1] {
            let x = -(b * y + c) / a;
            if within(x, start.0, end.0) && within(y, start.1, end.1) && x.abs() <= half.0 {
                points[point_count] = (x, y);
                point_count += 1;
            }
        }
    }
    let points = &points[..point_count];
    let first = *points.first()?;
    let distance = |p: (f64, f64), q: (f64, f64)| (p.0 - q.0).powi(2) + (p.1 - q.1).powi(2);
    let mut best = (first, first, 0.0);
    for (index, &p) in points.iter().enumerate() {
        for &q in &points[index + 1..] {
            if distance(p, q) > best.2 {
                best = (p, q, distance(p, q));
            }
        }
    }
    Some((best.0, best.1))
}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}

fn letterbox(width: usize, height: usize, aspect_ratio: f32) -> (usize, usize, usize, usize) {
    let aspect = if aspect_ratio.is_finite() && aspect_ratio > 0.0 {
        f64::from(aspect_ratio)
    } else {
        1.0
    };
    if width as f64 / height as f64 > aspect {
        let inner_width = ((height as f64 * aspect).floor() as usize).clamp(1, width);
        ((width - inner_width) / 2, 0, inner_width, height)
    } else {
        let inner_height = ((width as f64 / aspect).floor() as usize).clamp(1, height);
        (0, (height - inner_height) / 2, width, inner_height)
    }
}

fn map_point((x, y): (f64, f64), left: usize, top: usize, sx: f64, sy: f64) -> (f64, f64) {
    (left as f64 + (x + 1.0) * sx, top as f64 + (1.0 - y) * sy)
}

fn composite(data: &mut [u8], width: usize, x: usize, y: usize, color: [u8; 4]) {
    let alpha = u32::from(color[3]);
    if alpha == 0 {
        return;
    }
    let index = (y * width + x) * 3;
    if alpha == 255 {
        data[index..index + 3].copy_from_slice(&color[..3]);
        return;
    }
    for channel in 0..3 {
        let source = u32::from(color[channel]);
        let backdrop = u32::from(data[index + channel]);
        data[index + channel] = ((source * alpha + backdrop * (255 - alpha) + 127) / 255) as u8;
    }
}

fn bounds(low: f64, high: f64, limit: usize) -> Option<(usize, usize)> {
    if !low.is_finite() || !high.is_finite() || low > high || high < 0.0 || low > limit as f64 {
        return None;
    }
    let start = low.floor().max(0.0).min((limit - 1) as f64) as usize;
    let end = high.ceil().min((limit - 1) as f64) as usize;
    (start <= end).then_some((start, end))
}

fn draw_line(
    data: &mut [u8],
    width: usize,
    height: usize,
    start: (f64, f64),
    end: (f64, f64),
    radius: f64,
    color: [u8; 4],
) {
    let Some((x0, x1)) = bounds(
        start.0.min(end.0) - radius,
        start.0.max(end.0) + radius,
        width,
    ) else {
        return;
    };
    let Some((y0, y1)) = bounds(
        start.1.min(end.1) - radius,
        start.1.max(end.1) + radius,
        height,
    ) else {
        return;
    };
    let radius_sq = radius * radius;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let pixel = (x as f64 + 0.5, y as f64 + 0.5);
            if segment_distance_sq(pixel, start, end) <= radius_sq {
                composite(data, width, x, y, color);
            }
        }
    }
}

/// Squared distance from `point` to the closed segment `start`..`end`.
fn segment_distance_sq(point: (f64, f64), start: (f64, f64), end: (f64, f64)) -> f64 {
    let dx = end.0 - start.0;
    let dy = end.1 - start.1;
    let length_sq = dx.mul_add(dx, dy * dy);
    let t = if length_sq > 0.0 {
        ((point.0 - start.0).mul_add(dx, (point.1 - start.1) * dy) / length_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ex = point.0 - (start.0 + t * dx);
    let ey = point.1 - (start.1 + t * dy);
    ex.mul_add(ex, ey * ey)
}

fn draw_circle(
    data: &mut [u8],
    width: usize,
    height: usize,
    center: (f64, f64),
    radius: f64,
    color: [u8; 4],
) {
    let Some((x0, x1)) = bounds(center.0 - radius, center.0 + radius, width) else {
        return;
    };
    let Some((y0, y1)) = bounds(center.1 - radius, center.1 + radius, height) else {
        return;
    };
    let radius_sq = radius * radius;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = x as f64 + 0.5 - center.0;
            let dy = y as f64 + 0.5 - center.1;
            if dx.mul_add(dx, dy * dy) <= radius_sq {
                composite(data, width, x, y, color);
            }
        }
    }
}

fn draw_rect(
    data: &mut [u8],
    width: usize,
    height: usize,
    center: (f64, f64),
    half_width: f64,
    half_height: f64,
    color: [u8; 4],
) {
    let Some((x0, x1)) = bounds(center.0 - half_width, center.0 + half_width, width) else {
        return;
    };
    let Some((y0, y1)) = bounds(center.1 - half_height, center.1 + half_height, height) else {
        return;
    };
    for y in y0..=y1 {
        for x in x0..=x1 {
            let px = x as f64 + 0.5;
            let py = y as f64 + 0.5;
            if (px - center.0).abs() <= half_width && (py - center.1).abs() <= half_height {
                composite(data, width, x, y, color);
            }
        }
    }
}

fn draw_polygon(
    data: &mut [u8],
    width: usize,
    height: usize,
    points: &[(f64, f64)],
    color: [u8; 4],
) {
    // Like the terminal scene widget, the outline is covered half a pixel wide
    // so slivers thinner than a pixel stay visible. Each pixel composites once,
    // so translucent polygons keep a uniform tone.
    const OUTLINE: f64 = 0.5;
    let min_y = points.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let max_y = points.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    let Some((y0, y1)) = bounds(min_y - OUTLINE, max_y + OUTLINE, height) else {
        return;
    };
    let min_x = points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let max_x = points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let Some((x0, x1)) = bounds(min_x - OUTLINE, max_x + OUTLINE, width) else {
        return;
    };
    for y in y0..=y1 {
        for x in x0..=x1 {
            let pixel = (x as f64 + 0.5, y as f64 + 0.5);
            let on_outline = || {
                points.iter().enumerate().any(|(index, &start)| {
                    let end = points[(index + 1) % points.len()];
                    segment_distance_sq(pixel, start, end) <= OUTLINE * OUTLINE
                })
            };
            if even_odd_contains(points, pixel) || on_outline() {
                composite(data, width, x, y, color);
            }
        }
    }
}

fn even_odd_contains(points: &[(f64, f64)], (x, y): (f64, f64)) -> bool {
    let mut inside = false;
    for index in 0..points.len() {
        let (x1, y1) = points[index];
        let (x2, y2) = points[(index + 1) % points.len()];
        if (y1 > y) != (y2 > y) && x < (x2 - x1) * (y - y1) / (y2 - y1) + x1 {
            inside = !inside;
        }
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(primitives: Vec<Primitive>, aspect_ratio: f32) -> Scene {
        Scene {
            primitives,
            aspect_ratio,
        }
    }

    fn pixels(frame: RenderFrame) -> Vec<u8> {
        let RenderFrame::RgbArray { data, .. } = frame else {
            panic!("rasterizer returns RGB frames");
        };
        data
    }

    fn solid(color: [u8; 4]) -> Primitive {
        Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 2.0,
            height: 2.0,
            color,
        }
    }

    #[test]
    fn scene_raster_dimensions_and_row_major_length_are_preserved() {
        let RenderFrame::RgbArray {
            data,
            width,
            height,
        } = scene(Vec::new(), 1.0).rasterize(3, 2, [7, 8, 9]).unwrap()
        else {
            panic!("expected RGB frame");
        };
        assert_eq!((width, height, data.len()), (3, 2, 18));
        assert_eq!(data, [7, 8, 9].repeat(6));
    }

    #[test]
    fn scene_raster_letterboxes_to_aspect_ratio() {
        let frame = pixels(
            scene(vec![solid([1, 2, 3, 255])], 1.0)
                .rasterize(6, 2, [9, 8, 7])
                .unwrap(),
        );
        assert_eq!(&frame[0..3], &[9, 8, 7]);
        assert_eq!(&frame[3..6], &[9, 8, 7]);
        assert_eq!(&frame[6..9], &[1, 2, 3]);
        assert_eq!(&frame[9..12], &[1, 2, 3]);
        assert_eq!(&frame[15..18], &[9, 8, 7]);
        assert_eq!(
            pixels(
                scene(vec![solid([1, 2, 3, 255])], f32::NAN)
                    .rasterize(6, 2, [9, 8, 7])
                    .unwrap()
            ),
            frame
        );
    }

    #[test]
    fn scene_raster_draws_each_primitive_at_pixel_centers() {
        let cases = [
            Primitive::Line {
                x1: -1.0,
                y1: 0.0,
                x2: 1.0,
                y2: 0.0,
                width: 0.5,
                color: [1, 2, 3, 255],
            },
            Primitive::Circle {
                x: 0.0,
                y: 0.0,
                radius: 0.4,
                color: [1, 2, 3, 255],
            },
            Primitive::Rect {
                x: 0.0,
                y: 0.0,
                width: 0.6,
                height: 0.6,
                color: [1, 2, 3, 255],
            },
            Primitive::Polygon {
                points: vec![(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)],
                color: [1, 2, 3, 255],
            },
        ];
        for primitive in cases {
            let frame = pixels(
                scene(vec![primitive], 1.0)
                    .rasterize(8, 8, [0, 0, 0])
                    .unwrap(),
            );
            assert!(frame.as_chunks::<3>().0.contains(&[1, 2, 3]));
        }
    }

    #[test]
    fn scene_raster_fills_concave_polygon_using_even_odd_rule() {
        let polygon = Primitive::Polygon {
            points: vec![
                (-0.8, -0.8),
                (0.8, -0.8),
                (0.8, 0.8),
                (0.3, 0.8),
                (0.3, -0.3),
                (-0.3, -0.3),
                (-0.3, 0.8),
                (-0.8, 0.8),
            ],
            color: [255, 0, 0, 255],
        };
        let frame = pixels(
            scene(vec![polygon], 1.0)
                .rasterize(10, 10, [0, 0, 0])
                .unwrap(),
        );
        assert_eq!(&frame[(2 * 10 + 5) * 3..(2 * 10 + 5) * 3 + 3], &[0, 0, 0]);
        assert_eq!(&frame[(7 * 10 + 1) * 3..(7 * 10 + 1) * 3 + 3], &[255, 0, 0]);
        assert_eq!(&frame[(7 * 10 + 8) * 3..(7 * 10 + 8) * 3 + 3], &[255, 0, 0]);
    }

    #[test]
    fn scene_raster_composites_straight_alpha_back_to_front() {
        let frame = pixels(
            scene(vec![solid([220, 140, 60, 128])], 1.0)
                .rasterize(2, 2, [20, 40, 60])
                .unwrap(),
        );
        assert_eq!(&frame[..3], &[120, 90, 60]);
        let layered = pixels(
            scene(vec![solid([255, 0, 0, 255]), solid([0, 0, 255, 128])], 1.0)
                .rasterize(1, 1, [0, 0, 0])
                .unwrap(),
        );
        assert_eq!(layered, [127, 0, 128]);
    }

    #[test]
    fn scene_raster_keeps_sliver_polygons_and_composites_outline_once() {
        let sliver = Primitive::Polygon {
            points: vec![(-0.8, 0.0), (0.8, 0.0), (0.8, 0.01)],
            color: [255, 0, 0, 255],
        };
        let frame = pixels(
            scene(vec![sliver], 1.0)
                .rasterize(10, 10, [0, 0, 0])
                .unwrap(),
        );
        assert!(frame.as_chunks::<3>().0.contains(&[255, 0, 0]));

        let translucent = Primitive::Polygon {
            points: vec![(-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6)],
            color: [220, 140, 60, 128],
        };
        let frame = pixels(
            scene(vec![translucent], 1.0)
                .rasterize(10, 10, [20, 40, 60])
                .unwrap(),
        );
        assert!(
            frame
                .as_chunks::<3>()
                .0
                .iter()
                .all(|&pixel| pixel == [20, 40, 60] || pixel == [120, 90, 60])
        );
    }

    #[test]
    fn scene_raster_skips_transparent_and_non_finite_primitives() {
        let skipped = vec![
            Primitive::Rect {
                x: 0.0,
                y: 0.0,
                width: 2.0,
                height: 2.0,
                color: [255, 255, 255, 0],
            },
            Primitive::Line {
                x1: f32::NAN,
                y1: 0.0,
                x2: 1.0,
                y2: 0.0,
                width: 1.0,
                color: [255, 255, 255, 255],
            },
            Primitive::Circle {
                x: f32::INFINITY,
                y: 0.0,
                radius: 0.5,
                color: [255, 255, 255, 255],
            },
            Primitive::Rect {
                x: 0.0,
                y: f32::NAN,
                width: 1.0,
                height: 1.0,
                color: [255, 255, 255, 255],
            },
            Primitive::Rect {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 1.0,
                color: [255, 255, 255, 255],
            },
            Primitive::Circle {
                x: 0.0,
                y: 0.0,
                radius: -1.0,
                color: [255, 255, 255, 255],
            },
            Primitive::Line {
                x1: 0.0,
                y1: 0.0,
                x2: 1.0,
                y2: 0.0,
                width: 0.0,
                color: [255, 255, 255, 255],
            },
            Primitive::Polygon {
                points: vec![(0.0, 0.0), (f32::NAN, 1.0), (1.0, 0.0)],
                color: [255, 255, 255, 255],
            },
            Primitive::Polygon {
                points: vec![(0.0, 0.0), (1.0, 1.0)],
                color: [255, 255, 255, 255],
            },
        ];
        let frame = pixels(scene(skipped, 1.0).rasterize(4, 4, [1, 2, 3]).unwrap());
        assert_eq!(frame, [1, 2, 3].repeat(16));
    }

    fn lit(frame: &[u8], width: usize) -> Vec<(usize, usize)> {
        frame
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .filter(|&(_, &pixel)| pixel != [0, 0, 0])
            .map(|(index, _)| (index % width, index / width))
            .collect()
    }

    #[test]
    fn scene_raster_sizes_follow_the_terminal_scale_rules() {
        let line = Primitive::Line {
            x1: -0.5,
            y1: 0.0,
            x2: 0.5,
            y2: 0.0,
            width: 0.4,
            color: [9, 9, 9, 255],
        };
        // 0.4 units wide on a 10x10 frame is a 2 px line around y = 5.
        let covered = lit(
            &pixels(scene(vec![line], 1.0).rasterize(10, 10, [0; 3]).unwrap()),
            10,
        );
        assert!(covered.iter().all(|&(_, y)| y == 4 || y == 5));
        assert!(covered.contains(&(5, 4)) && covered.contains(&(5, 5)));

        let rect = Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 0.4,
            color: [9, 9, 9, 255],
        };
        // Width scales horizontally and height vertically: 20x4 px on a 2:1 frame.
        let covered = lit(
            &pixels(scene(vec![rect], 2.0).rasterize(40, 20, [0; 3]).unwrap()),
            40,
        );
        assert_eq!(covered.len(), 20 * 4);

        let circle = Primitive::Circle {
            x: 0.0,
            y: 0.0,
            radius: 0.2,
            color: [9, 9, 9, 255],
        };
        // The radius scales horizontally: 4 px on a 40-px-wide view.
        let covered = lit(
            &pixels(scene(vec![circle], 2.0).rasterize(40, 20, [0; 3]).unwrap()),
            40,
        );
        let span = |axis: fn(&(usize, usize)) -> usize| {
            covered.iter().map(axis).max().unwrap() - covered.iter().map(axis).min().unwrap() + 1
        };
        assert_eq!((span(|p| p.0), span(|p| p.1)), (8, 8));
    }

    #[test]
    fn scene_raster_letterboxes_tall_frames_vertically() {
        let frame = pixels(
            scene(vec![solid([1, 2, 3, 255])], 1.0)
                .rasterize(2, 6, [9, 8, 7])
                .unwrap(),
        );
        let rows: Vec<_> = frame
            .as_chunks::<6>()
            .0
            .iter()
            .map(|row| row[..3].to_vec())
            .collect();
        assert_eq!(
            rows,
            [
                [9, 8, 7],
                [9, 8, 7],
                [1, 2, 3],
                [1, 2, 3],
                [9, 8, 7],
                [9, 8, 7]
            ]
        );
    }

    #[test]
    fn scene_raster_clips_lines_with_far_endpoints() {
        let line = Primitive::Line {
            x1: -1e20,
            y1: 0.0,
            x2: 1e20,
            y2: 0.0,
            width: 0.1,
            color: [9, 9, 9, 255],
        };
        let covered = lit(
            &pixels(scene(vec![line], 1.0).rasterize(10, 10, [0; 3]).unwrap()),
            10,
        );
        assert!((0..10).all(|x| covered.contains(&(x, 4)) || covered.contains(&(x, 5))));
        let outside = Primitive::Line {
            x1: -3.0,
            y1: 2.0,
            x2: 3.0,
            y2: 2.0,
            width: 0.1,
            color: [9, 9, 9, 255],
        };
        assert_eq!(
            pixels_of(scene(vec![outside], 1.0)),
            pixels_of(scene(Vec::new(), 1.0))
        );
    }

    fn pixels_of(scene: Scene) -> Vec<u8> {
        pixels(scene.rasterize(10, 10, [0; 3]).unwrap())
    }

    #[test]
    fn scene_raster_rejects_zero_and_overflow_dimensions() {
        let scene = scene(Vec::new(), 1.0);
        assert!(matches!(
            scene.rasterize(0, 1, [0; 3]),
            Err(GymnasiumError::ValueError(_))
        ));
        assert!(matches!(
            scene.rasterize(usize::MAX, 1, [0; 3]),
            Err(GymnasiumError::ValueError(_))
        ));
        assert!(matches!(
            scene.rasterize(usize::MAX, usize::MAX, [0; 3]),
            Err(GymnasiumError::ValueError(_))
        ));
    }
}
