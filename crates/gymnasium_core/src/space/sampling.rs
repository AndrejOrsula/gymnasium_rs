use crate::{GymnasiumError, Result};
use rand::rngs::StdRng;

/// Absolute tolerance of the probability-sum check, matching `np.isclose`'s default `atol`.
const PROBABILITY_SUM_ATOL: f64 = 1e-8;
/// Relative tolerance of the probability-sum check, matching `np.isclose`'s default `rtol`.
const PROBABILITY_SUM_RTOL: f64 = 1e-5;

/// Validate a probability vector exactly as [`sample_probability`] would, without drawing.
///
/// Entries must be finite and lie in `[0, 1]`, and their sum must equal one within
/// Python Gymnasium's `np.isclose(sum, 1)` tolerance (`1e-8 + 1e-5`).
pub(crate) fn validate_probability(probabilities: &[f64], expected: usize) -> Result<()> {
    if probabilities.len() != expected {
        return Err(GymnasiumError::ValueError(format!(
            "probability length must be {expected}, got {}",
            probabilities.len()
        )));
    }
    if probabilities
        .iter()
        .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
    {
        return Err(GymnasiumError::ValueError(
            "probabilities must be finite values in [0, 1]".into(),
        ));
    }
    let sum: f64 = probabilities.iter().sum();
    if (sum - 1.0).abs() > PROBABILITY_SUM_ATOL + PROBABILITY_SUM_RTOL {
        return Err(GymnasiumError::ValueError(format!(
            "probabilities must sum to one within 1e-8 + 1e-5 (np.isclose), got {sum}"
        )));
    }
    Ok(())
}

/// Choose from a normalized probability vector, rejecting malformed inputs and
/// never returning a zero-probability entry.
pub(crate) fn sample_probability(
    probabilities: &[f64],
    expected: usize,
    rng: &mut StdRng,
) -> Result<usize> {
    validate_probability(probabilities, expected)?;
    Ok(draw_probability(probabilities, rng))
}

/// Draw from a probability vector already accepted by [`validate_probability`].
///
/// Draws only when more than one entry has positive weight. The draw is scaled by the actual
/// sum, so a sum inside the tolerance but not exactly one never biases toward the last entry.
pub(crate) fn draw_probability(probabilities: &[f64], rng: &mut StdRng) -> usize {
    use rand::RngExt;
    let mut positive = probabilities
        .iter()
        .enumerate()
        .filter(|(_, probability)| **probability > 0.0);
    let Some((only, _)) = positive.next() else {
        unreachable!("validated probabilities sum to one, so one entry is positive")
    };
    if positive.next().is_none() {
        return only;
    }
    let sum: f64 = probabilities.iter().sum();
    let mut draw = rng.random_range(0.0..sum);
    let mut last_positive = only;
    for (index, &probability) in probabilities.iter().enumerate() {
        if probability > 0.0 {
            last_positive = index;
            if draw < probability {
                return index;
            }
            draw -= probability;
        }
    }
    // Rounding in the running subtraction can leave `draw` just above the final weight.
    last_positive
}

/// Return an index selected uniformly from enabled entries, or zero for an
/// empty mask. Uses no allocation and draws only when multiple choices exist.
pub(crate) fn sample_mask(mask: &[bool], rng: &mut StdRng) -> usize {
    use rand::RngExt;
    let count = mask.iter().filter(|allowed| **allowed).count();
    if count < 2 {
        return mask.iter().position(|allowed| *allowed).unwrap_or(0);
    }
    let mut selected = rng.random_range(0..count);
    for (index, allowed) in mask.iter().enumerate() {
        if *allowed {
            if selected == 0 {
                return index;
            }
            selected -= 1;
        }
    }
    unreachable!("selected mask index is below the enabled count")
}
