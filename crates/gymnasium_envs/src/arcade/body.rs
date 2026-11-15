//! Shared planar bodies, reset draws and scene geometry.

use rand::rngs::StdRng;

/// One body's planar position and velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    /// Horizontal position in the game's coordinate units.
    pub x: f64,
    /// Vertical position in the game's coordinate units.
    pub y: f64,
    /// Horizontal velocity in coordinate units per second.
    pub vx: f64,
    /// Vertical velocity in coordinate units per second.
    pub vy: f64,
}

impl Body {
    pub(crate) const fn at(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            vx: 0.0,
            vy: 0.0,
        }
    }

    /// This body seen from the side whose direction is `dir` (`1` right, `-1` left).
    pub(crate) fn seen_from(self, dir: f64) -> [f64; 4] {
        [self.x * dir, self.y, self.vx * dir, self.vy]
    }

    pub(crate) fn finite(self) -> bool {
        [self.x, self.y, self.vx, self.vy]
            .iter()
            .all(|value| value.is_finite())
    }

    pub(crate) fn speed(self) -> f64 {
        (self.vx * self.vx + self.vy * self.vy).sqrt()
    }
}

/// A uniform draw in `[0, 1)`.
pub(crate) fn uniform(rng: &mut StdRng) -> f64 {
    use rand::RngExt;

    rng.random_range(0.0..1.0)
}

/// A uniform draw in `[low, high)`.
pub(crate) fn uniform_in(rng: &mut StdRng, low: f64, high: f64) -> f64 {
    low + (high - low) * uniform(rng)
}

/// A count reset field: a non-negative integral value, or `u32::MAX` (which every row's
/// validation refuses) for any other.
pub(crate) fn count(value: f64) -> u32 {
    if value.fract() == 0.0 && (0.0..f64::from(u32::MAX)).contains(&value) {
        value as u32
    } else {
        u32::MAX
    }
}

/// `segments + 1` points of an elliptical arc (radii in frame units per axis) counter-clockwise
/// from `start` over `sweep` radians, for scenes only.
pub(crate) fn arc_points(
    centre: (f32, f32),
    radius: (f32, f32),
    start: f32,
    sweep: f32,
    segments: usize,
) -> Vec<(f32, f32)> {
    let step = sweep / segments as f32;
    (0..=segments)
        .map(|index| {
            let angle = start + step * index as f32;
            (
                centre.0 + radius.0 * angle.cos(),
                centre.1 + radius.1 * angle.sin(),
            )
        })
        .collect()
}
