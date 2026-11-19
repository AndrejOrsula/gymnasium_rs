//! RGB observation scene rendering.

use gymnasium_core::{Primitive, Scene};

/// Draw a `[3, h, w]` RGB observation in `[0, 1]` as a scene of `h · w` cells, row zero at the
/// top, filling a frame of aspect `w / h`.
///
/// Returns `None` when either dimension is zero or `observation` does not hold `3 · h · w`
/// values.
#[must_use]
pub fn rgb_scene(observation: &[f32], h: usize, w: usize) -> Option<Scene> {
    if h == 0 || w == 0 {
        return None;
    }
    let expected_len = h.checked_mul(w)?.checked_mul(3)?;
    if observation.len() != expected_len {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_and_mismatched_observations() {
        assert!(rgb_scene(&[], 0, 0).is_none(), "0x0 has no aspect ratio");
        assert!(rgb_scene(&[], 0, 4).is_none(), "zero rows");
        assert!(rgb_scene(&[], 4, 0).is_none(), "zero columns");
        assert!(rgb_scene(&[0.0; 5], 1, 2).is_none(), "five values for 1x2");
        assert!(
            rgb_scene(&[], usize::MAX, 2).is_none(),
            "overflowing size must not wrap to a match"
        );
    }

    #[test]
    fn draws_one_cell_per_pixel_with_the_frame_aspect() {
        let scene = rgb_scene(&[0.0; 6], 1, 2).expect("1x2 observation with six values");
        assert_eq!(scene.primitives.len(), 2);
        assert!((scene.aspect_ratio - 2.0).abs() < f32::EPSILON);
    }
}
