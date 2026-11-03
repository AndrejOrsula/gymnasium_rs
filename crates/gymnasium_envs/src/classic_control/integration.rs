//! Fixed-step numerics shared by the host-only continuous-control rows (DoubleCartPole, BallBeam,
//! FurutaPendulum and Quadrotor2D): a classic fourth-order Runge-Kutta step over a fixed-size
//! state, the canonical angle wrap, the symmetric reset draw, and the fixed-width action decoder.
//!
//! Every helper is deterministic and allocation-free so the scalar environment and its host batch
//! lanes evaluate exactly the same arithmetic in the same order.

use gymnasium_core::{GymnasiumError, GymnasiumResult};
use rand::rngs::StdRng;

use super::ContinuousAction;

/// One classic RK4 step of size `h` for `dy/dt = f(y)`.
#[must_use]
pub(crate) fn rk4_step<const N: usize>(
    state: [f64; N],
    h: f64,
    f: impl Fn(&[f64; N]) -> [f64; N],
) -> [f64; N] {
    let shifted = |base: &[f64; N], slope: &[f64; N], scale: f64| {
        let mut out = *base;
        for (value, rate) in out.iter_mut().zip(slope) {
            *value += scale * rate;
        }
        out
    };
    let k1 = f(&state);
    let k2 = f(&shifted(&state, &k1, h * 0.5));
    let k3 = f(&shifted(&state, &k2, h * 0.5));
    let k4 = f(&shifted(&state, &k3, h));
    let mut next = state;
    for (index, value) in next.iter_mut().enumerate() {
        *value += h * (k1[index] + 2.0 * k2[index] + 2.0 * k3[index] + k4[index]) / 6.0;
    }
    next
}

/// Wrap an angle into the canonical half-open interval `[-pi, pi)`.
#[must_use]
pub(crate) fn wrap_angle(theta: f64) -> f64 {
    use std::f64::consts::PI;

    (theta + PI).rem_euclid(2.0 * PI) - PI
}

/// One uniform draw from `[-bound, bound)`, or exactly zero (and no draw) when `bound` is zero.
pub(crate) fn draw_symmetric(rng: &mut StdRng, bound: f64) -> f64 {
    draw_between(rng, -bound, bound)
}

/// One uniform draw from `[low, high)`, or exactly `low` (and no draw) when the range is empty.
pub(crate) fn draw_between(rng: &mut StdRng, low: f64, high: f64) -> f64 {
    use rand::RngExt;

    if high > low {
        rng.random_range(low..high)
    } else {
        low
    }
}

/// One standard normal draw by Box-Muller from two uniform draws.
pub(crate) fn standard_normal(rng: &mut StdRng) -> f64 {
    use rand::RngExt;

    let u1: f64 = rng.random_range(f64::MIN_POSITIVE..1.0);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Extract an `N`-element continuous action in logical order. Validates shape, contiguity and
/// finiteness, NOT bounds: like the other continuous rows, out-of-bounds values are clipped by
/// the step.
pub(crate) fn extract_vector_action<const N: usize>(
    action: &ContinuousAction,
    env_name: &str,
) -> GymnasiumResult<[f32; N]> {
    if action.shape() != [N] {
        return Err(GymnasiumError::ValueError(format!(
            "{env_name} action must have shape [{N}], got {:?}",
            action.shape(),
        )));
    }
    if action.as_slice_memory_order().is_none() {
        return Err(GymnasiumError::ValueError(format!(
            "{env_name} action must be contiguous",
        )));
    }
    let mut values = [0.0_f32; N];
    for (index, slot) in values.iter_mut().enumerate() {
        // Index logically: a reversed view is contiguous, but its memory order is reversed.
        *slot = action[[index].as_slice()];
        if !slot.is_finite() {
            return Err(GymnasiumError::ValueError(format!(
                "{env_name} action must be finite, got {slot} at dimension {index}",
            )));
        }
    }
    Ok(values)
}

/// Refuse a stepped state with a value that does not survive narrowing to an `f32` observation.
pub(crate) fn ensure_observable_state(
    env_name: &str,
    fields: &[(&str, f64)],
) -> GymnasiumResult<()> {
    for (field, value) in fields {
        if !(*value as f32).is_finite() {
            return Err(GymnasiumError::EnvLifecycleError(format!(
                "{env_name} step produced a non-finite {field} value"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rk4_integrates_a_harmonic_oscillator_to_fourth_order() {
        // y'' = -y from (1, 0): after t = 1 the exact state is (cos 1, -sin 1).
        let mut state = [1.0, 0.0];
        let steps = 100;
        let h = 1.0 / f64::from(steps);
        for _ in 0..steps {
            state = rk4_step(state, h, |y| [y[1], -y[0]]);
        }
        assert!((state[0] - 1.0_f64.cos()).abs() < 1.0e-9);
        assert!((state[1] + 1.0_f64.sin()).abs() < 1.0e-9);
    }

    #[test]
    fn wrap_angle_is_half_open_and_periodic() {
        use std::f64::consts::PI;

        assert_eq!(wrap_angle(PI), -PI);
        assert_eq!(wrap_angle(-PI), -PI);
        assert!((wrap_angle(3.0 * PI / 2.0) + PI / 2.0).abs() < 1.0e-12);
        assert_eq!(wrap_angle(0.25), 0.25);
    }

    #[test]
    fn empty_ranges_draw_nothing() {
        use rand::SeedableRng;

        let mut rng = StdRng::seed_from_u64(3);
        let mut twin = StdRng::seed_from_u64(3);
        assert_eq!(draw_symmetric(&mut rng, 0.0), 0.0);
        assert_eq!(draw_between(&mut rng, 2.0, 2.0), 2.0);
        // Neither call consumed a draw, so the streams still agree.
        assert_eq!(
            draw_symmetric(&mut rng, 1.0),
            draw_symmetric(&mut twin, 1.0)
        );
    }

    #[test]
    fn vector_actions_reject_shape_and_non_finite_values() {
        use gymnasium_core::backend::TensorLike;

        let good: ContinuousAction =
            TensorLike::from_shape_vec(&[2], vec![0.5, -0.25]).expect("two-element action");
        assert_eq!(
            extract_vector_action::<2>(&good, "Test").unwrap(),
            [0.5, -0.25]
        );
        assert!(extract_vector_action::<1>(&good, "Test").is_err());
        let bad: ContinuousAction =
            TensorLike::from_shape_vec(&[2], vec![0.5, f32::NAN]).expect("two-element action");
        assert!(extract_vector_action::<2>(&bad, "Test").is_err());
        let reversed = good.slice_move(ndarray::s![..;-1]).into_dyn();
        assert_eq!(
            extract_vector_action::<2>(&reversed, "Test").unwrap(),
            [-0.25, 0.5]
        );
    }
}
