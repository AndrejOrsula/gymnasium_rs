//! PRIVATE terminal-color-policy owner: straight-alpha compositing over the configured
//! background (`scene_color`) and truecolor, xterm-256, ANSI-16 or monochrome emission
//! (`terminal_color`, `nearest_xterm`, `nearest_ansi16`).

use ratatui_core::style::Color;

use super::ColorMode;

#[must_use]
pub(crate) fn scene_color(rgba: [u8; 4], background: [u8; 3], mode: ColorMode) -> Color {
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

#[must_use]
pub(crate) fn terminal_color(rgb: [u8; 3], mode: ColorMode) -> Color {
    match mode {
        ColorMode::TrueColor => Color::Rgb(rgb[0], rgb[1], rgb[2]),
        ColorMode::Indexed => Color::Indexed(nearest_xterm(rgb)),
        ColorMode::Ansi16 => ANSI16[usize::from(nearest_ansi16(rgb))],
        ColorMode::Monochrome => Color::Reset,
    }
}

/// The basic ANSI colours in SGR order, emitted as named colours (SGR 30–37 and 90–97) so
/// terminals without indexed-colour support still show them.
const ANSI16: [Color; 16] = [
    Color::Black,
    Color::Red,
    Color::Green,
    Color::Yellow,
    Color::Blue,
    Color::Magenta,
    Color::Cyan,
    Color::Gray,
    Color::DarkGray,
    Color::LightRed,
    Color::LightGreen,
    Color::LightYellow,
    Color::LightBlue,
    Color::LightMagenta,
    Color::LightCyan,
    Color::White,
];

#[must_use]
fn nearest_ansi16(rgb: [u8; 3]) -> u8 {
    const COLORS: [[u8; 3]; 16] = [
        [0, 0, 0],
        [128, 0, 0],
        [0, 128, 0],
        [128, 128, 0],
        [0, 0, 128],
        [128, 0, 128],
        [0, 128, 128],
        [192, 192, 192],
        [128, 128, 128],
        [255, 0, 0],
        [0, 255, 0],
        [255, 255, 0],
        [0, 0, 255],
        [255, 0, 255],
        [0, 255, 255],
        [255, 255, 255],
    ];
    COLORS
        .iter()
        .enumerate()
        .min_by_key(|(_, candidate)| {
            rgb.into_iter()
                .zip(candidate.iter().copied())
                .map(|(a, b)| u32::from(a.abs_diff(b)).pow(2))
                .sum::<u32>()
        })
        .map_or(0, |(index, _)| u8::try_from(index).unwrap_or(0))
}

#[must_use]
pub(super) fn nearest_xterm(rgb: [u8; 3]) -> u8 {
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
