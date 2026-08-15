//! PRIVATE terminal-color-policy owner: straight-alpha compositing over the configured
//! background (`scene_color`) and truecolor-versus-fixed-xterm-palette emission
//! (`terminal_color`/`nearest_xterm`).

use ratatui_core::style::Color;

use super::ColorMode;

pub(super) fn scene_color(rgba: [u8; 4], background: [u8; 3], mode: ColorMode) -> Color {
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

pub(super) fn terminal_color(rgb: [u8; 3], mode: ColorMode) -> Color {
    match mode {
        ColorMode::TrueColor => Color::Rgb(rgb[0], rgb[1], rgb[2]),
        ColorMode::Indexed => Color::Indexed(nearest_xterm(rgb)),
    }
}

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
