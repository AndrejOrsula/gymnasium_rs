//! RGB observation scene rendering.

use gymnasium_core::{Primitive, Scene};

/// Draw a `[3, h, w]` RGB observation in `[0, 1]` as a scene of `h · w` cells, row zero at the
/// top, filling a frame of aspect `w / h`.
#[must_use]
pub fn rgb_scene(observation: &[f32], h: usize, w: usize) -> Option<Scene> {
    if observation.len() != 3 * h * w {
        return None;
    }
    let aspect = w as f32 / h as f32;
    let (cell_w, cell_h) = (2.0 / w as f32, 2.0 / h as f32);
    let mut primitives = Vec::with_capacity(h * w);
    for row in 0..h {
        for col in 0..w {
            let at = |channel: usize| {
                (observation[channel * h * w + row * w + col].clamp(0.0, 1.0) * 255.0).round() as u8
            };
            primitives.push(Primitive::Rect {
                x: -1.0 + cell_w * (col as f32 + 0.5),
                y: 1.0 - cell_h * (row as f32 + 0.5),
                // A hair wider than the cell so neighbours leave no seam.
                width: cell_w * 1.01,
                height: cell_h * 1.01,
                color: [at(0), at(1), at(2), 255],
            });
        }
    }
    Some(Scene {
        primitives,
        aspect_ratio: aspect,
    })
}
