//! Pixel parity for the thick-line and disc scan conversion shared by the RGB frame
//! rasterizer ([`Scene::rasterize`], byte sink) and the terminal [`SceneWidget`] (canvas
//! painter sink).
//!
//! Each case renders alone through both sinks at several sizes and markers; the digests are
//! the outputs of the two independent pre-seam implementations, so any change to coverage,
//! clipping or compositing shows up as a mismatch.

use gymnasium::{Primitive, RenderFrame, Scene};
use gymnasium_tui::{ImageViewError, SceneMarker, SceneWidget, TileVisualError};
use ratatui_core::buffer::Buffer;
use ratatui_core::layout::Rect;

#[test]
fn public_image_errors_are_copy() {
    fn assert_copy<T: Copy>() {}

    assert_copy::<ImageViewError>();
    assert_copy::<TileVisualError>();
}

#[cfg(feature = "graphics")]
#[test]
fn public_graphics_frame_state_is_eq() {
    fn assert_eq<T: Eq>() {}

    assert_eq::<gymnasium_tui::GraphicsFrameState>();
}

const ASPECT_RATIO: f32 = 1.25;
const BACKGROUND: [u8; 3] = [12, 16, 20];

/// Render configurations, in digest column order.
const CONFIGS: [&str; 6] = [
    "rgb 41x29",
    "rgb 17x23",
    "braille 31x13",
    "half-block 31x13",
    "octant 23x9",
    "braille 31x13 cropped to 14x7 at (9, 4)",
];

/// FNV-1a digests of each case's output under [`CONFIGS`], captured from the pre-seam code.
const EXPECTED: [(&str, [u64; 6]); 20] = [
    (
        "inside_horizontal",
        [
            0x9d69b8623ff80c15,
            0x4a0453c51e44e067,
            0x79f425deef61575f,
            0x00e044f0d70902e4,
            0x5e47a6b6843c90fc,
            0x345d61e5075414c1,
        ],
    ),
    (
        "inside_diagonal",
        [
            0x7c13c931f5829d43,
            0xf07d2fef80661d39,
            0xf1af3d61aaafa258,
            0x8e0aec4575df3e05,
            0x553432aa50179d0b,
            0x655fbc1a48ef461f,
        ],
    ),
    (
        "steep_thick",
        [
            0xf6cde871232cba45,
            0x26038c852095cca7,
            0x33902c0bdee8e836,
            0xcedda0544294827c,
            0x65e2b28e7fd19fcc,
            0x45275637c34d1e40,
        ],
    ),
    (
        "thick_short",
        [
            0xd57fc08f9785aae3,
            0xf97a3611490235ad,
            0x59fefdaac8fe0f20,
            0xba695298657f4a6a,
            0x17e1998ed612ca6b,
            0x7661540e94fd11ea,
        ],
    ),
    (
        "degenerate_point",
        [
            0x33bed9b8914db583,
            0x84af8a5a2c1b0607,
            0x2cee8ec27803f061,
            0x437ac7ad032c7bce,
            0x4705be92ec289e63,
            0x3229bfddac32955c,
        ],
    ),
    (
        "degenerate_hairline",
        [
            0xd354fe52443ef137,
            0x9952ca3179fa28cd,
            0x72ce4095ea2c8f09,
            0xb60c031478a0bc53,
            0xf9cefecd6966d696,
            0x5561421a5e8784fd,
        ],
    ),
    (
        "hairline_diagonal",
        [
            0x165f58504fd94d95,
            0xdad0b95796fa7091,
            0x4067212f86ebedbb,
            0xec794d0213b2c116,
            0x983a8d9886af8c02,
            0x43a8570b061ebf5d,
        ],
    ),
    (
        "clipped_both_ends",
        [
            0x9812f231ecb7044b,
            0x4d2c579aaa0e9dbd,
            0xabec1d20650f64f2,
            0xb88ffc6bc8117b56,
            0x88949346d8a6b642,
            0xd0bb0df24638c874,
        ],
    ),
    (
        "clipped_one_end",
        [
            0x718275b50bd3b0d5,
            0x1822fc7afbd05c81,
            0x44f41cba0fbd80ce,
            0x24ab5dd681adda08,
            0x5da3ef940745c294,
            0xd31131742edc3ff0,
        ],
    ),
    (
        "vertical_through",
        [
            0xa1b173387b3ce5cb,
            0x6b311c5f9da365ad,
            0xbc00af2f3ade499a,
            0x145152564354304a,
            0xbe9f2924f06aa853,
            0xf038a554c081eacc,
        ],
    ),
    (
        "right_edge",
        [
            0x635f2bcf28566033,
            0xe13a159f5054e437,
            0x0151030df3224de6,
            0x65f97e3cd338e472,
            0xb82ed0ce31b92082,
            0x5561421a5e8784fd,
        ],
    ),
    (
        "corner_stub",
        [
            0xa952e6dce146ed0f,
            0x0b8760a658e4b5ed,
            0x7e26bb366a0e493e,
            0xb2e8a7fdfa917d22,
            0x9cd31b0e814b0384,
            0x5561421a5e8784fd,
        ],
    ),
    (
        "stroke_overlap_only",
        [
            0xa7caa5e490500cc3,
            0x4c8e9815c12a9f21,
            0x3998279a254b9f7b,
            0xa8c428624a88805d,
            0x85509af6557cb85c,
            0x5561421a5e8784fd,
        ],
    ),
    (
        "outside",
        [
            0x427c7edcd9d39743,
            0xb31dcf10422684e1,
            0x6986f1892f64e4ea,
            0x6986f1892f64e4ea,
            0xf9cefecd6966d696,
            0x5561421a5e8784fd,
        ],
    ),
    (
        "far_endpoints",
        [
            0x24b1c9a6333a51d3,
            0x1d2e2c8de4b442e7,
            0x2f627128d8f25ec6,
            0x2a892399e9e4c614,
            0x05e3c372da28ba3a,
            0xf8b2c361b77f8e81,
        ],
    ),
    (
        "max_diagonal",
        [
            0x7472ad5cd2ea85db,
            0x42d13c740e6098dd,
            0x583f489c2bce5d8a,
            0x94ce77d26861dc92,
            0x4e299163ce04ef4c,
            0xb93b2da54821726b,
        ],
    ),
    (
        "translucent_cross",
        [
            0xc1db6207eaf07f17,
            0x221b45ee84e197d4,
            0xa27e4cd835451fbb,
            0xc7aa4002602d4b8c,
            0x89e58fc43a1812ae,
            0x915e7ef575d5212b,
        ],
    ),
    (
        "discs",
        [
            0x6d200f940a73a27e,
            0x2eefdb7e0544a191,
            0xea46fc783e4fc017,
            0xc1d0f84851a1c247,
            0xb1cdbd4434424cda,
            0xd31a1560aa26d47d,
        ],
    ),
    (
        "polygon_outlines",
        [
            0x7e62cc5249696066,
            0x351999d61e1bb0f5,
            0x55384b61b6dfe65c,
            0x1c6e2c6c0d66fafc,
            0x7defe94fa92c968c,
            0xa3d98255ee5acf0b,
        ],
    ),
    (
        "rects",
        [
            0x554a06497db5d33b,
            0x38ece0d4eddd5019,
            0x61fac4ee1186a7a3,
            0xbf4bbaf9f9774f2c,
            0xec482ad5c76c218e,
            0x67996458dac9056d,
        ],
    ),
];

fn line(start: (f32, f32), end: (f32, f32), width: f32, color: [u8; 4]) -> Primitive {
    Primitive::Line {
        x1: start.0,
        y1: start.1,
        x2: end.0,
        y2: end.1,
        width,
        color,
    }
}

fn circle(center: (f32, f32), radius: f32, color: [u8; 4]) -> Primitive {
    Primitive::Circle {
        x: center.0,
        y: center.1,
        radius,
        color,
    }
}

fn cases() -> Vec<(&'static str, Vec<Primitive>)> {
    const ORANGE: [u8; 4] = [230, 80, 40, 255];
    const CYAN: [u8; 4] = [40, 210, 230, 255];
    vec![
        (
            "inside_horizontal",
            vec![line((-0.55, 0.2), (0.6, 0.2), 0.1, ORANGE)],
        ),
        (
            "inside_diagonal",
            vec![line((-0.7, -0.6), (0.5, 0.8), 0.05, CYAN)],
        ),
        (
            "steep_thick",
            vec![line((0.1, -0.9), (0.3, 0.9), 0.2, ORANGE)],
        ),
        (
            "thick_short",
            vec![line((-0.4, -0.3), (0.4, 0.3), 0.6, CYAN)],
        ),
        (
            "degenerate_point",
            vec![line((0.25, -0.25), (0.25, -0.25), 0.3, ORANGE)],
        ),
        (
            "degenerate_hairline",
            vec![line((-0.33, 0.41), (-0.33, 0.41), 0.001, CYAN)],
        ),
        (
            "hairline_diagonal",
            vec![line((-0.9, 0.9), (0.85, -0.7), 1e-4, ORANGE)],
        ),
        (
            "clipped_both_ends",
            vec![line((-3.0, -0.5), (2.5, 0.75), 0.1, CYAN)],
        ),
        (
            "clipped_one_end",
            vec![line((0.0, 0.0), (5.0, 3.0), 0.15, ORANGE)],
        ),
        (
            "vertical_through",
            vec![line((0.5, -2.0), (0.5, 2.0), 0.08, CYAN)],
        ),
        (
            "right_edge",
            vec![line((1.0, -1.0), (1.0, 1.0), 0.1, ORANGE)],
        ),
        (
            "corner_stub",
            vec![line((-1.2, -1.2), (-0.9, -1.05), 0.3, CYAN)],
        ),
        (
            "stroke_overlap_only",
            vec![line((-1.0, 1.15), (1.0, 1.15), 0.4, ORANGE)],
        ),
        ("outside", vec![line((-3.0, 2.0), (3.0, 2.0), 0.1, CYAN)]),
        (
            "far_endpoints",
            vec![line((-1e20, 0.1), (1e20, -0.1), 0.05, ORANGE)],
        ),
        (
            "max_diagonal",
            vec![line(
                (-f32::MAX, -f32::MAX),
                (f32::MAX, f32::MAX),
                0.05,
                CYAN,
            )],
        ),
        (
            "translucent_cross",
            vec![
                line((-0.8, -0.8), (0.8, 0.8), 0.25, [40, 200, 90, 128]),
                line((-0.8, 0.8), (0.8, -0.8), 0.25, [200, 40, 180, 128]),
            ],
        ),
        (
            "discs",
            vec![
                circle((0.2, -0.1), 0.3, ORANGE),
                circle((-0.6, 0.6), 0.001, CYAN),
                circle((0.95, 0.0), 0.4, [90, 90, 250, 160]),
                circle((-1.3, -0.2), 0.45, CYAN),
            ],
        ),
        (
            "polygon_outlines",
            vec![
                Primitive::Polygon {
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
                },
                Primitive::Polygon {
                    points: vec![(-0.9, 0.9), (0.9, 0.85), (0.9, 0.86)],
                    color: CYAN,
                },
            ],
        ),
        (
            "rects",
            vec![
                Primitive::Rect {
                    x: 0.1,
                    y: -0.2,
                    width: 0.7,
                    height: 0.35,
                    color: ORANGE,
                },
                Primitive::Rect {
                    x: 0.9,
                    y: 0.9,
                    width: 0.01,
                    height: 0.5,
                    color: [200, 200, 40, 128],
                },
            ],
        ),
    ]
}

/// 64-bit FNV-1a, stable across platforms and toolchains.
#[derive(Clone, Copy)]
struct Fnv1a(u64);

impl Fnv1a {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

fn rgb_digest(scene: &Scene, width: usize, height: usize) -> u64 {
    let RenderFrame::RgbArray {
        data,
        width: frame_width,
        height: frame_height,
    } = scene
        .rasterize(width, height, BACKGROUND)
        .expect("valid raster dimensions produce an RGB frame")
    else {
        panic!("the scene rasterizer returns RGB frames");
    };
    assert_eq!((frame_width, frame_height), (width, height));
    let mut hash = Fnv1a::new();
    hash.write(&(width as u64).to_le_bytes());
    hash.write(&(height as u64).to_le_bytes());
    hash.write(&data);
    hash.0
}

fn cell_digest(scene: &Scene, marker: SceneMarker, requested: Rect, visible: Rect) -> u64 {
    use ratatui_core::widgets::Widget;

    let mut buffer = Buffer::empty(visible);
    SceneWidget::new(scene)
        .marker(marker)
        .background(BACKGROUND)
        .render(requested, &mut buffer);
    let mut hash = Fnv1a::new();
    for value in [visible.x, visible.y, visible.width, visible.height] {
        hash.write(&value.to_le_bytes());
    }
    for cell in buffer.content() {
        hash.write(cell.symbol().as_bytes());
        hash.write(&[0x1f]);
        hash.write(format!("{:?}/{:?}", cell.fg, cell.bg).as_bytes());
        hash.write(&cell.modifier.bits().to_le_bytes());
        hash.write(&[0x1e]);
    }
    hash.0
}

fn digests(primitives: Vec<Primitive>) -> [u64; 6] {
    let scene = Scene {
        primitives,
        aspect_ratio: ASPECT_RATIO,
    };
    let full = Rect::new(0, 0, 31, 13);
    [
        rgb_digest(&scene, 41, 29),
        rgb_digest(&scene, 17, 23),
        cell_digest(&scene, SceneMarker::Braille, full, full),
        cell_digest(&scene, SceneMarker::HalfBlock, full, full),
        cell_digest(
            &scene,
            SceneMarker::Octant,
            Rect::new(0, 0, 23, 9),
            Rect::new(0, 0, 23, 9),
        ),
        cell_digest(&scene, SceneMarker::Braille, full, Rect::new(9, 4, 14, 7)),
    ]
}

#[test]
fn scene_lines_and_discs_render_identically_through_both_sinks() {
    use std::fmt::Write as _;

    let actual: Vec<_> = cases()
        .into_iter()
        .map(|(name, primitives)| (name, digests(primitives)))
        .collect();
    let mut mismatches = Vec::new();
    for (index, (name, digests)) in actual.iter().enumerate() {
        match EXPECTED.get(index) {
            Some((expected_name, expected)) if expected_name == name => {
                for (column, config) in CONFIGS.iter().enumerate() {
                    if digests[column] != expected[column] {
                        mismatches.push(format!("{name} [{config}]"));
                    }
                }
            }
            _ => mismatches.push(format!("{name} [no expected row]")),
        }
    }
    if EXPECTED.len() != actual.len() {
        mismatches.push(format!(
            "{} expected rows for {} cases",
            EXPECTED.len(),
            actual.len()
        ));
    }
    let mut table = String::new();
    for (name, digests) in &actual {
        let digests = digests
            .iter()
            .map(|digest| format!("{digest:#018x}"))
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(table, "    (\"{name}\", [{digests}]),")
            .expect("writing a digest row to a String succeeds");
    }
    assert!(
        mismatches.is_empty(),
        "scene raster output changed for: {}.\nPixel output is a contract; only replace EXPECTED \
         after reviewing the rendered difference. Current digests:\n{table}",
        mismatches.join("; ")
    );
}
