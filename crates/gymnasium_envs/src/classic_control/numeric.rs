//! Numeric observation helpers shared by classic-control environments.

use std::hint;

use gymnasium_core::GymnasiumResult;

use super::Observation;

/// `x**2` as numpy evaluates it on a float64 scalar: a libm `pow` call, which is not always
/// the correctly rounded `x * x` (numpy arrays square by multiplication; scalars do not).
/// The opaque exponent keeps LLVM from folding the call into a multiplication.
#[must_use]
pub(crate) fn scalar_square(x: f64) -> f64 {
    x.powf(hint::black_box(2.0))
}

/// `(sin x, cos x)` as two separate libm calls, as the reference makes them. Optimized builds
/// otherwise fuse the pair into one `sincos` call, which glibc does not round identically.
#[must_use]
pub(crate) fn separate_sin_cos(x: f64) -> (f64, f64) {
    (x.sin(), hint::black_box(x).cos())
}

/// Narrow `values` into `out` exactly as [`observation`] narrows them.
pub(crate) fn write_f64_observation<const N: usize>(out: &mut [f32], values: [f64; N]) {
    for (slot, value) in out.iter_mut().zip(values) {
        *slot = value as f32;
    }
}

pub(crate) fn observation(values: impl IntoIterator<Item = f64>) -> GymnasiumResult<Observation> {
    use gymnasium_core::backend::TensorLike;

    let values = values
        .into_iter()
        .map(|value| value as f32)
        .collect::<Vec<_>>();
    TensorLike::from_shape_vec(&[values.len()], values)
}
