//! DeepMind Control Suite's smooth reward shaping, `dm_control.utils.rewards.tolerance`.
//!
//! The math is generic over [`Transcendental`] so each caller keeps its family's rule: the
//! Rapier rows use `libm` (identical across architectures), the analytic rows std math, and no
//! row's numbers depend on which features are enabled.

/// The transcendental functions [`tolerance`] needs.
pub(crate) trait Transcendental {
    fn exp(x: f64) -> f64;
    fn sqrt(x: f64) -> f64;
    fn ln(x: f64) -> f64;
}

/// Platform std math, for the analytic rows.
pub(crate) struct StdMath;

impl Transcendental for StdMath {
    fn exp(x: f64) -> f64 {
        x.exp()
    }
    fn sqrt(x: f64) -> f64 {
        x.sqrt()
    }
    fn ln(x: f64) -> f64 {
        x.ln()
    }
}

/// `libm`, for the Rapier rows' trace paths.
#[cfg(feature = "rapier")]
pub(crate) struct LibmMath;

#[cfg(feature = "rapier")]
impl Transcendental for LibmMath {
    fn exp(x: f64) -> f64 {
        libm::exp(x)
    }
    fn sqrt(x: f64) -> f64 {
        libm::sqrt(x)
    }
    fn ln(x: f64) -> f64 {
        libm::log(x)
    }
}

/// The shape of the fall-off outside the bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sigmoid {
    Gaussian,
    #[allow(
        dead_code,
        reason = "only the Rapier rows shape linearly; the analytic rows build without them"
    )]
    Linear,
    Quadratic,
    #[allow(
        dead_code,
        reason = "only the Rapier-gated swimmer rows use the long tail"
    )]
    LongTail,
}

/// `1` inside `bounds`, falling to `value_at_margin` at `margin` beyond them along `sigmoid`
/// (to zero beyond `margin` for the linear and quadratic shapes); a zero margin is a step.
pub(crate) fn tolerance<M: Transcendental>(
    x: f64,
    (lower, upper): (f64, f64),
    margin: f64,
    sigmoid: Sigmoid,
    value_at_margin: f64,
) -> f64 {
    if (lower..=upper).contains(&x) {
        return 1.0;
    }
    if margin <= 0.0 {
        return 0.0;
    }
    let distance = if x < lower { lower - x } else { x - upper } / margin;
    match sigmoid {
        Sigmoid::Gaussian => {
            let scale = M::sqrt(-2.0 * M::ln(value_at_margin));
            M::exp(-0.5 * (distance * scale) * (distance * scale))
        }
        Sigmoid::Linear => {
            let scaled = distance * (1.0 - value_at_margin);
            if scaled.abs() < 1.0 {
                1.0 - scaled
            } else {
                0.0
            }
        }
        Sigmoid::Quadratic => {
            let scaled = distance * M::sqrt(1.0 - value_at_margin);
            if scaled.abs() < 1.0 {
                1.0 - scaled * scaled
            } else {
                0.0
            }
        }
        Sigmoid::LongTail => {
            let scaled = distance * M::sqrt(1.0 / value_at_margin - 1.0);
            1.0 / (scaled * scaled + 1.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tolerance_matches_dm_control_at_bounds_margins_and_beyond() {
        let t = |x, sigmoid, vam| tolerance::<StdMath>(x, (0.0, 1.0), 2.0, sigmoid, vam);
        assert_eq!(t(0.5, Sigmoid::Gaussian, 0.1), 1.0);
        assert!((t(3.0, Sigmoid::Gaussian, 0.1) - 0.1).abs() < 1.0e-12);
        assert!((t(-2.0, Sigmoid::Gaussian, 0.1) - 0.1).abs() < 1.0e-12);
        assert!((t(2.0, Sigmoid::Linear, 0.0) - 0.5).abs() < 1.0e-12);
        assert_eq!(t(3.0, Sigmoid::Linear, 0.0), 0.0);
        assert!((t(3.0, Sigmoid::Linear, 0.5) - 0.5).abs() < 1.0e-12);
        assert!((t(2.0, Sigmoid::Quadratic, 0.0) - 0.75).abs() < 1.0e-12);
        assert_eq!(t(4.0, Sigmoid::Quadratic, 0.0), 0.0);
        assert!((t(3.0, Sigmoid::LongTail, 0.1) - 0.1).abs() < 1.0e-12);
        // 1 / ((2 * 3)^2 + 1) two margins out.
        assert!((t(5.0, Sigmoid::LongTail, 0.1) - 1.0 / 37.0).abs() < 1.0e-12);
        assert_eq!(
            tolerance::<StdMath>(1.5, (0.0, 1.0), 0.0, Sigmoid::Gaussian, 0.1),
            0.0
        );
    }
}
