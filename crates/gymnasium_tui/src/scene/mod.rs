//! Pure Ratatui rendering for normalized [`gymnasium::Scene`] values.
//!
//! The public scene surface is re-exported here from `scene_widget`, preserving its existing
//! paths; each private rendering concern has ONE owner below:
//!
//! # Private seam map
//!
//! - `primitives` — scene-shape geometry and clipping: the per-primitive drawability policy
//!   (`SceneShape::is_drawable` rejects non-finite/degenerate inputs once, before any painter
//!   work), primitive→rasterizer dispatch, stroke-aware source-space line clipping
//!   (`clip_line_segment`), and the aspect-preserving terminal-cell letterbox
//!   (`letterboxed_area`).
//! - `raster` — the rasterization engine: the requested-area marker-grid transform
//!   (`RasterTransform`) that keeps partial-overlap renders identical to full renders, the
//!   painter pseudo-pixel space (`RasterSpace`) every draw clips against, and the rect/polygon
//!   scan conversion (`polygon_scanline_spans`, `integer_fill_range`). Lines, circles and
//!   polygon outlines go through the core [`gymnasium::env::RasterGrid`] (`RasterSpace::grid`),
//!   the coverage rule [`gymnasium::Scene::rasterize`] also uses.
//! - `scene_widget` — public marker, color, options and widget API with its Ratatui adapter.
//! - `color` — terminal color policy: straight-alpha compositing over the configured
//!   background (`scene_color`) and truecolor, xterm-256, ANSI-16 or monochrome emission
//!   (`terminal_color`, `nearest_xterm`, `nearest_ansi16`).
//!
//! `tests` stays in this module so the committed insta snapshots keep their
//! `gymnasium_tui__scene__tests__*` file names.

mod color;
mod primitives;
mod raster;
mod scene_widget;

pub(crate) use color::terminal_color;
pub use scene_widget::{ColorMode, SceneMarker, SceneOptions, SceneWidget};

#[cfg(test)]
use gymnasium::Scene;
#[cfg(test)]
use ratatui_core::buffer::Buffer;
#[cfg(test)]
use ratatui_core::layout::Rect;
#[cfg(test)]
use ratatui_core::widgets::Widget;

#[cfg(test)]
use color::nearest_xterm;
#[cfg(test)]
use gymnasium::Primitive;
#[cfg(test)]
use raster::{ScanlineSpan, polygon_scanline_spans};
#[cfg(test)]
use ratatui_core::style::Color;

#[cfg(test)]
mod tests {
    use super::primitives::letterboxed_area;
    use super::*;
    use crate::PixelMode;
    use ratatui_core::style::Modifier;
    use ratatui_core::style::Style;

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
    fn pixel_mode_selects_the_marker_or_an_ascii_raster() {
        let scene = scene(
            vec![Primitive::Circle {
                x: 0.0,
                y: 0.0,
                radius: 0.6,
                color: [255, 255, 255, 255],
            }],
            1.0,
        );
        let area = Rect::new(0, 0, 12, 6);
        let draw = |widget: SceneWidget<'_>| {
            let mut buffer = Buffer::empty(area);
            (&widget).render(area, &mut buffer);
            buffer
        };

        let automatic = draw(SceneWidget::new(&scene));
        assert_eq!(
            automatic,
            draw(SceneWidget::new(&scene).pixel_mode(PixelMode::Braille))
        );
        assert_eq!(
            draw(SceneWidget::new(&scene).pixel_mode(PixelMode::HalfBlock)),
            draw(SceneWidget::new(&scene).marker(SceneMarker::HalfBlock))
        );
        // Auto keeps an explicitly configured marker.
        assert_eq!(
            draw(
                SceneWidget::new(&scene)
                    .marker(SceneMarker::HalfBlock)
                    .pixel_mode(PixelMode::Auto)
            ),
            draw(SceneWidget::new(&scene).marker(SceneMarker::HalfBlock))
        );

        let ascii = draw(
            SceneWidget::new(&scene)
                .pixel_mode(PixelMode::Ascii)
                .color_mode(ColorMode::Monochrome),
        );
        let symbols: String = ascii
            .content()
            .iter()
            .map(ratatui_core::buffer::Cell::symbol)
            .collect();
        assert!(
            symbols.is_ascii(),
            "ASCII mode drew non-ASCII cells: {symbols:?}"
        );
        assert!(
            symbols.trim().len() > 1,
            "ASCII mode drew nothing: {symbols:?}"
        );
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
        assert!(
            transparent_buffer
                .content()
                .iter()
                .all(|cell| cell.bg == Color::Rgb(20, 40, 60))
        );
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
        assert!(
            buffer
                .content()
                .iter()
                .all(|cell| matches!(cell.bg, Color::Indexed(index) if index >= 16))
        );
    }

    #[test]
    fn scene_ansi16_and_monochrome_modes_use_terminal_palette_and_defaults() {
        let scene = scene(vec![rect([255, 0, 0, 255])], 1.0);
        let ansi = render(
            &scene,
            4,
            2,
            SceneOptions::default()
                .marker(SceneMarker::HalfBlock)
                .color_mode(ColorMode::Ansi16),
        );
        assert_eq!(first_visible_cell(&ansi).fg, Color::LightRed);

        let mono = render(
            &scene,
            4,
            2,
            SceneOptions::default()
                .marker(SceneMarker::HalfBlock)
                .color_mode(ColorMode::Monochrome),
        );
        assert!(
            mono.content()
                .iter()
                .all(|cell| { cell.fg == Color::Reset && cell.bg == Color::Reset })
        );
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

        // A partially visible requested area shifts the source-space clipping
        // bounds. Compare it with the same part of the full render so clipped
        // line endpoints remain independent of the fixed candidate array's
        // unused slots.
        let translated_bounds = scene(
            vec![Primitive::Line {
                x1: -2.0,
                y1: 0.0,
                x2: 2.0,
                y2: 0.0,
                width: 0.05,
                color: [255, 255, 255, 255],
            }],
            1.0,
        );
        let requested = Rect::new(2, 3, 8, 4);
        let visible = Rect::new(9, 3, 1, 4);
        let widget = SceneWidget::new(&translated_bounds).marker(SceneMarker::Braille);
        let mut full = Buffer::empty(requested);
        widget.render(requested, &mut full);
        let mut cropped = Buffer::empty(visible);
        widget.render(requested, &mut cropped);
        assert!(visible_cell_count(&cropped) > 0);
        for y in visible.top()..visible.bottom() {
            for x in visible.left()..visible.right() {
                assert_eq!(cropped[(x, y)], full[(x, y)], "cell ({x}, {y})");
            }
        }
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
        let none: [ScanlineSpan; 0] = [];
        assert_eq!(polygon_scanline_spans(&[], 9, 9), none);
        assert_eq!(
            polygon_scanline_spans(&[(0.0, 0.0), (1.0, 1.0)], 9, 9),
            none
        );
        assert_eq!(
            polygon_scanline_spans(&[(0.0, 0.0), (f64::NAN, 1.0), (1.0, 0.0)], 9, 9),
            none
        );
        assert_eq!(
            polygon_scanline_spans(&[(1.0, 2.0), (5.0, 2.0), (9.0, 2.0)], 9, 9),
            none
        );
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
        assert_eq!(empty_buffer.content(), []);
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
        assert!(
            rendered
                .content()
                .iter()
                .all(|cell| cell.bg == Color::Rgb(12, 34, 56))
        );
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
        // The committed snapshots predate the scene.rs → scene/mod.rs split and live next to
        // the OLD file location (`src/snapshots/`). insta derives the snapshot directory from
        // the source FILE path (the `scene::tests` module path only names the files), so pin
        // the pre-split directory instead of moving the .snap files.
        insta::with_settings!({snapshot_path => "../snapshots"}, {
            insta::assert_snapshot!(format!("{name}_{width}x{height}"), glyphs);
        });
    }

    #[cfg(feature = "envs")]
    #[test]
    fn scene_snapshots_cover_all_classic_control_scenes_at_two_sizes() {
        use gymnasium::Env;
        use gymnasium::backend::TensorLike;
        use gymnasium::envs::classic_control::{
            AcrobotConfig, AcrobotEnv, CartPoleConfig, CartPoleEnv, MountainCarConfig,
            MountainCarContinuousConfig, MountainCarContinuousEnv, MountainCarEnv, PendulumConfig,
            PendulumEnv, PointMassConfig, PointMassEnv,
        };

        macro_rules! snapshot_seeded_reset {
            ($env:ty, $config:ty, $name:literal, $seed:expr_2021) => {{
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
        snapshot_seeded_reset!(PointMassEnv, PointMassConfig, "pointmass", 0xC0FF_EE06);
    }
}
